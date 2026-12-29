// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
// Replica task dispatch shared by forward and backward native entries.
#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_byte_tensor_list.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"
#include "runtime/worker_kernel.h"
#include "common/mega_moe/invocation_protocol.h"
#include "common/mega_moe/adapters/arch_traits.h"
#if HMC_INDEXED_SCALED
#include "common/mega_moe/replica_transport.h"
#ifdef __DAV_CUBE__
#include "common/mega_moe/adapters/arch35/gmm/mxfp8_worker.h"
#else
#include "common/mega_moe/adapters/arch35/quantization/replica_quant.h"
#include "common/mega_moe/adapters/arch35/replica_gradient.h"
#include "common/mega_moe/gradient_band_producer.h"
#include "common/mega_moe/home_prefix.h"
#include "common/mega_moe/contracts/mx_row_wave.h"
#endif
#elif !defined(__DAV_CUBE__)
#include "common/mega_moe/adapters/arch22/replica_gradient.h"
#endif
#ifndef __DAV_CUBE__
#include "common/mega_moe/indexed_prefetch.h"
#endif

namespace MulticoreRuntime {
class MxReplicaWorker : public KernelWorkerBase<MxReplicaWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                           MulticoreMoE::InvocationProtocol, true> {
 public:
  static constexpr uint32_t EVENT_IDX = MulticoreMx::MX_BUFFER_LIMIT + 1;
  static constexpr uint32_t DIAGNOSTIC_IDX = EVENT_IDX + 1;
  static constexpr uint32_t TILING_IDX = DIAGNOSTIC_IDX + 1;

  __aicore__ inline void PrefetchMxWeights() {
#if !defined(__DAV_CUBE__)
    const auto launch = reinterpret_cast<const __gm__ MulticoreMx::MxLaunchDescriptor *>(input_list[TILING_IDX]);
    MulticoreMx::PrefetchMxReplicaWeights(input_list, launch, worker_id_);
#endif
  }

  __aicore__ inline void ReturnMxGradients() {
#if !defined(__DAV_CUBE__)
    auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor *>(input_list[TILING_IDX]);
    const bool indexed = launch->version != MulticoreMx::MX_REPLICA_VERSION;
    const auto return_position = indexed ? MulticoreMx::kIndexedBackwardReturnPort : MulticoreMx::kMxBackwardReturnPort;
    if (!indexed && !MulticoreMx::HasMxReplicaTail(MulticoreMx::MxReplicaOperandCount(launch), return_position)) return;
    auto team = kQueueReturn ? MulticoreMx::MxGradientWorker(worker_id_)
                             : MulticoreMx::MappedGradientWorker(worker_id_, vector_num);
    if (team.id >= kTeamCapacity || team.lane >= MulticoreMx::kMxReplicaHelpers) return;
    const auto queues = MulticoreMx::GetMxReplicaQueues(indexed);
    if (team.lane >= queues.lanes) return;
    const uint64_t words = launch->buffer_bytes[return_position] / sizeof(uint64_t);
    const auto table = reinterpret_cast<__gm__ const uint64_t *>(input_list[return_position]);
    ValidateGradientPair(launch, table, words);
    const auto down = table + table[1], up = table + table[2];
    AssignGradientTeams(down, launch->ep, launch->experts / launch->ep - down[2], team);
    if (team.id >= team.count) return;
    const bool handoff = team.count > 1 &&
        launch->buffer_bytes[return_position - 3] == sizeof(MulticoreMx::MxWeightReady);
    if (handoff && kQueueReturn) HandoffWeightQps(down, up, team);
    // Both projections use the same edges. Each helper finishes its W2 reads
    // before W13; W13's final ACK therefore releases both guest banks.
    ReturnMxProjection(table + table[1], table[2] - table[1], launch->ep,
                       launch->experts / launch->ep, false, team, queues);
    ReturnMxProjection(table + table[2], words - table[2], launch->ep,
                       launch->experts / launch->ep, true, team, queues);
#endif
  }

#if HMC_INDEXED_SCALED
#ifndef __DAV_CUBE__
  static constexpr uint32_t kHomeOutput = 1U << 29;
  static constexpr uint32_t kPeerDrain = 1U << 26;

  // Scalar and unstriped writes use QP0. The scratch is consumed when the WQE is posted.
  // GM sources are private to this call and live through the final quiet.
  struct CombinePost {
    static constexpr bool kDeferred = true;
    template <typename T>
    __aicore__ static inline void Issue(GM_ADDR dst, GM_ADDR src, int64_t count, int32_t peer,
                                       MulticoreMoE::replica::plane::TransferEngine engine) {
      namespace device = hyper_multicore::shmem::cann::device;
      uint64_t addr, size;
      device::query_mte_resources(peer, addr, size);
      if (engine != MulticoreMoE::replica::plane::TransferEngine::Udma || size < ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE ||
          count <= 0 || count > (1U << 28) / sizeof(T)) {
        AscendC::Trap();
        return;
      }
      auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(addr);
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst, src, scratch, static_cast<uint32_t>(count * sizeof(T)), peer, 0, 0);
    }
  };

  __aicore__ inline bool ValidCombinePorts(const TaskDesc &task, uint32_t size_port, uint64_t offset) {
    return task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL && task.num_inputs == 4 &&
           task.inputs[1].data_type == 2 && task.inputs[3].input_position == size_port &&
           (size_port == 15 || size_port == 16) &&
           task.inputs[0].input_position == size_port - 2 && task.inputs[2].input_position == size_port - 1 &&
           task.inputs[1].input_position == size_port - 4 && task.outputs[0].input_position == size_port - 3 &&
           task.inputs[0].base_ptr_offset == offset && task.inputs[2].base_ptr_offset == offset;
  }

  __aicore__ inline bool ValidHomeBuffers(const __gm__ MulticoreMx::MxLaunchDescriptor *launch, int64_t local) {
    const uint64_t offsets = launch->experts * sizeof(int64_t);
    return launch->buffer_bytes[6] >= local * sizeof(int64_t) && launch->buffer_bytes[13] >= offsets &&
           launch->buffer_bytes[14] >= offsets && launch->buffer_bytes[15] >= launch->experts * sizeof(int32_t);
  }

  __aicore__ inline bool ValidHomeCombine(const TaskDesc &task, const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    const int64_t experts = launch->experts, local = experts / launch->ep, width = launch->hidden;
    const uint64_t index = task.inputs[3].base_ptr_offset;
    const uint32_t tail = task.extra_value_0 ^ kHomeOutput;
    const int64_t peer = task.task_index / local, slot = task.task_index % local;
    const auto engine = static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
    return !(engine != plane::TransferEngine::Udma ||
        GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS ||
        task.num_outputs != 1 || task.task_split_num != experts || width <= 0 ||
        index >= static_cast<uint64_t>(experts) || index != task.task_index || peer == launch->rank ||
        slot == local - 1 || !ValidCombinePorts(task, 15, index) || !ValidHomeBuffers(launch, local) ||
        task.trigger_event >= runtime_event_capacity || tail >= runtime_event_capacity ||
        tail == task.dependent_event);
  }

  __aicore__ inline bool ValidHomeRange(const __gm__ MulticoreMx::MxLaunchDescriptor *launch, int64_t src,
                                       int64_t dst, int64_t begin, int64_t end, int64_t count, int64_t width) {
    const int64_t limit = INT64_MAX / sizeof(bfloat16_t) - count;
    return !(src < 0 || dst < 0 || src > limit || dst > limit || src % width || dst % width ||
        begin < 0 || end < begin || src / width < begin || (src + count) / width > end ||
        end > static_cast<int64_t>(launch->buffer_bytes[11] / sizeof(bfloat16_t)) / width ||
        dst + count > static_cast<int64_t>(launch->buffer_bytes[12] / sizeof(bfloat16_t)));
  }

  // Forward Combine only. The worker has already acquired the first Down
  // fence. A remote may own zero rows, one contiguous half or a crossing
  // span. Retain one sender and publish exactly one credit after both puts.
  template <class Put = MulticoreMoE::replica::CompletePut>
  __aicore__ inline void CombineHomeRows(const TaskDesc &task, __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    const int64_t experts = launch->experts, local = experts / launch->ep, width = launch->hidden;
    const uint64_t index = task.inputs[3].base_ptr_offset;
    const uint32_t tail = task.extra_value_0 ^ kHomeOutput;
    const int64_t peer = task.task_index / local, slot = task.task_index % local;
    const auto engine = static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
    if (!ValidHomeCombine(task, launch)) {
      AscendC::Trap();
      return;
    }
    const int64_t count = reinterpret_cast<__gm__ int32_t *>(input_list[15])[index];
    if (count < 0 || count % width || count / width > task.task_split_value) {
      AscendC::Trap();
      return;
    }
    if (count > 0) {
      const int64_t src = reinterpret_cast<__gm__ int64_t *>(input_list[14])[index];
      const int64_t dst = reinterpret_cast<__gm__ int64_t *>(input_list[13])[index];
      const auto ends = reinterpret_cast<const __gm__ int64_t *>(input_list[6]);
      const int64_t begin = slot == 0 ? 0 : ends[slot - 1], end = ends[slot];
      if (!ValidHomeRange(launch, src, dst, begin, end, count, width)) {
        AscendC::Trap();
        return;
      }
      const int64_t cut = (begin + MulticoreMx::MxRowWaveCut(end - begin)) * width;
      const int64_t head = cut <= src ? 0 : (cut - src < count ? cut - src : count);
      auto target = input_list[12] + dst * sizeof(bfloat16_t);
      auto source = input_list[11] + src * sizeof(bfloat16_t);
      if (head) MulticoreMoE::replica::TransferPayload<bfloat16_t, Put>(task, input_list, target, source, 0, head,
                                                        src, dst, width, peer, engine);
      if (head < count) {
        WaitForDependency(tail, 5);
        const int64_t bytes = head * sizeof(bfloat16_t);
        MulticoreMoE::replica::TransferPayload<bfloat16_t, Put>(task, input_list, target + bytes, source + bytes, head,
                                                  count - head, src, dst, width, peer, engine);
      }
    }
    if constexpr (!Put::kDeferred) {
      plane::signal(reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX]) + task.trigger_event,
                    1, plane::SignalOp::Add, peer);
    }
  }

  __aicore__ inline bool ValidPeerCombine(const TaskDesc &task, const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                         uint32_t slots, uint32_t peer, bool final) {
    const uint32_t experts = launch->experts;
    const uint32_t size_port = task.inputs[3].input_position;
    const uint64_t offset = task.inputs[3].base_ptr_offset;
    return !(experts != slots * launch->ep || peer >= launch->ep || peer == launch->rank ||
        !MulticoreMx::MxUdmaPeer(peer) || task.num_outputs < 1 || task.task_split_num != experts ||
        !ValidCombinePorts(task, size_port, offset) ||
        (final ? (offset != experts + peer || task.task_index % slots != slots - 1) : offset != task.task_index) ||
        task.trigger_event >= runtime_event_capacity);
  }

  __aicore__ inline void IssueCombine(TaskDesc &task, __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    if (launch->ep <= 0 || launch->experts < launch->ep) {
      AscendC::Trap();
      return;
    }
    const uint32_t slots = launch->experts / launch->ep;
    const uint32_t peer = task.task_index / slots;
    const uint32_t experts = launch->experts;
    const uint32_t size_port = task.inputs[3].input_position;
    const uint64_t offset = task.inputs[3].base_ptr_offset;
    const bool final = offset >= experts;
    const bool home = !final && task.task_index % slots != slots - 1;
    task.extra_value_0 ^= kPeerDrain;
    if (!ValidPeerCombine(task, launch, slots, peer, final)) {
      AscendC::Trap();
      return;
    }
    const bool striped = (task.extra_value_1 & (1U << 7)) != 0;
    if (striped && (!(task.extra_value_1 & (1U << 9)) || plane::udma_qp_count() <= 5)) AscendC::Trap();
    if (size_port == 15 && home) {
      if (!(task.extra_value_0 & kHomeOutput)) AscendC::Trap();
      CombineHomeRows<CombinePost>(task, launch);
      return;
    }
    if (task.extra_value_0 != 0) AscendC::Trap();
    MulticoreMoE::replica::ExecuteTransfer<bfloat16_t, false, CombinePost>(
        task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX]);
    // The last guest record owes all slot and band credits even if its own range is
    // empty. The receiver does not consume any part before termination.
    if (final) {
      aclshmemx_udma_qp_quiet(peer, 0);
      if (striped) aclshmemx_udma_qp_quiet(peer, 5);
      plane::signal(reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX]) + task.trigger_event,
                    slots + 1, plane::SignalOp::Add, peer);
    }
  }

  __aicore__ inline bool ValidTransferOffsets(const TaskDesc &task,
                                              const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                              uint64_t offset, uint64_t entries) {
    return !(offset >= launch->experts &&
        (task.num_inputs != 4 || offset >= entries ||
         task.inputs[0].base_ptr_offset != offset || task.inputs[2].base_ptr_offset != offset ||
         launch->buffer_bytes[task.inputs[0].input_position] < entries * sizeof(int64_t) ||
         launch->buffer_bytes[task.inputs[2].input_position] < entries * sizeof(int64_t) ||
         launch->buffer_bytes[task.inputs[3].input_position] < entries * sizeof(int32_t)));
  }

  __aicore__ inline bool ValidIncomingSizes(const TaskDesc &task, const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                           uint32_t port, uint64_t entries) {
    const uint32_t routed = MulticoreMx::MxReplicaOperandCount(launch);
    const bool forward = MulticoreMx::HasMxReplicaTail(routed, MulticoreMx::kMxForwardWeightPort);
    return !((!forward && !MulticoreMx::HasMxReplicaTail(routed, MulticoreMx::kMxBackwardReturnPort)) ||
        port != (forward ? 15U : 16U) || port >= launch->buffer_count ||
        task.inputs[3].input_position != 4 || launch->buffer_bytes[port] < entries * sizeof(int32_t));
  }

  __aicore__ inline void ExecuteReplicaTransfer(TaskDesc &task, __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    GM_ADDR incoming = nullptr;
    const uint64_t offset = task.inputs[3].base_ptr_offset;
    const uint64_t entries = launch->experts + (offset >= launch->experts ? launch->ep : 0);
    if (!ValidTransferOffsets(task, launch, offset, entries)) {
      AscendC::Trap();
      return;
    }
    const uint32_t port = task.extra_value_0;
    constexpr uint32_t kPacketRowOffsets = 1U << 5;
    if (port & kPeerDrain) {
      IssueCombine(task, launch);
      return;
    }
    if (port & kHomeOutput) {
      CombineHomeRows(task, launch);
      return;
    }
    if (port & MulticoreMoE::replica::kHomePrefix) {
      if (task.inputs[1].data_type == 1) {
        const int64_t width = MulticoreMx::replica::MxSourcePacketWidth(launch->hidden);
        MulticoreMoE::replica::DispatchHomePrefix<uint8_t>(task, input_list, input_list[EVENT_IDX], launch, width,
                                                 (task.extra_value_1 & kPacketRowOffsets) ? width : 1);
      } else {
        MulticoreMoE::replica::DispatchHomePrefix<bfloat16_t>(task, input_list, input_list[EVENT_IDX], launch,
                                                    launch->hidden, 1);
      }
      return;
    }
    if (port != 0) {
      if (!ValidIncomingSizes(task, launch, port, entries)) {
        AscendC::Trap();
        return;
      }
      incoming = input_list[port];
    }
    if (task.inputs[1].data_type == 1) {
      if (task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL) AscendC::Trap();
      const int64_t packet_width = MulticoreMx::replica::MxSourcePacketWidth(launch->hidden);
      // Mirrors the packed Dispatch flags in the MX Python graph.
      constexpr uint32_t kPacketEmptyCredits = 1U << 6;
      const bool fold_empty = task.extra_value_1 & kPacketEmptyCredits;
      if (task.extra_value_1 & kPacketRowOffsets) {
        MulticoreMoE::replica::ExecuteTransfer<uint8_t, true>(
            task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty, incoming);
      } else {
        MulticoreMoE::replica::ExecuteTransfer<uint8_t>(
            task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty, incoming);
      }
    } else {
      MulticoreMoE::replica::ExecuteTransfer<bfloat16_t>(
          task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], 0, false, incoming);
    }
  }
#endif

  __aicore__ inline void ValidateTaskPorts(const TaskDesc &task, uint32_t buffer_count) {
    if (task.num_inputs > 4 || task.num_outputs > 4) AscendC::Trap();
    for (uint32_t i = 0; i < task.num_inputs; ++i)
      if (task.inputs[i].input_position >= buffer_count) AscendC::Trap();
    for (uint32_t i = 0; i < task.num_outputs; ++i)
      if (task.outputs[i].input_position >= buffer_count) AscendC::Trap();
  }

  __aicore__ inline void ExecuteComputeKernel(TaskDesc task) {
    auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(input_list[TILING_IDX]);
    ValidateTaskPorts(task, launch->buffer_count);
    switch (task.task_type) {
      case TaskType::TASK_TERMINATE:
      case TaskType::TASK_BEGIN_TASK_GRAPH: break;
#ifdef __DAV_CUBE__
      case TaskType::TASK_MX_GMM: MulticoreMx::ExecuteMxGmmTask(task, input_list, launch); break;
      case TaskType::TASK_MX_BMM: MulticoreMx::ExecuteMxBmmTask(task, input_list, launch); break;
      case TaskType::TASK_MX_BMM_PARTIAL: MulticoreMx::ExecuteMxStreamKTask(task, input_list, launch); break;
#else
      case TaskType::TASK_MX_BMM_REDUCE: MulticoreMx::ExecuteMxStreamKTask(task, input_list, launch); break;
      case TaskType::TASK_MX_QUANT:
      case TaskType::TASK_MX_SWIGLU_QUANT:
      case TaskType::TASK_MX_SWIGLU_GRAD_QUANT:
        // Dense and replica records use distinct quantization descriptor layouts.
        if (launch->replica_operands && task.inputs[0].input_position >= launch->replica_operands)
          MulticoreMx::ExecuteMxQuantTask(task, input_list, launch);
        else
          MulticoreMx::replica::ExecuteMxQuantTask(task, input_list, launch);
        break;
      case TaskType::TASK_SHMEM_PUT_MEM_SIGNAL:
      case TaskType::TASK_SHMEM_GET_MEM:
        ExecuteReplicaTransfer(task, launch);
        break;
#endif
      default: AscendC::Trap();
    }
  }

#endif

 private:
#if !defined(__DAV_CUBE__)
  struct GradientEdge {
    uint32_t peer, slot, home_expert, event;
  };

  __aicore__ inline bool SameGradientTargets(const __gm__ uint64_t *down, const __gm__ uint64_t *up) {
    return down[1] == up[1] && down[2] && down[2] == up[2] && down[10] && down[10] == up[10] &&
           (down[11] == MulticoreMx::kMxMaxGradientTeams || down[11] == kTeamCapacity) && down[11] == up[11];
  }

  __aicore__ inline void ValidateGradientPair(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                             const __gm__ uint64_t *table, uint64_t words) {
    if (words < 35 || table[0] != 3 ||
        table[1] != 3 || table[2] < 19 || table[2] > words - 16) {
      AscendC::Trap();
    }
    const auto down = table + table[1], up = table + table[2];
    if (down[0] != MulticoreMx::kMxGroupedGradientRecord || up[0] != down[0] ||
        !SameGradientTargets(down, up) || launch->ep == 0 || launch->experts / launch->ep <= down[2]) AscendC::Trap();
  }

  __aicore__ inline void HandoffWeightQps(const __gm__ uint64_t *down, const __gm__ uint64_t *up,
                                        MulticoreMx::MxGradientTeam team) {
    // Prefetch and return use the same queue on every peer. Team zero has
    // already drained both weight projections in PrefetchMxWeights().
    // Its W2 completion slots are otherwise unused with the joint ACK.
    // The later W13 done value is also a valid witness for a late reader.
    if (down[9] == 0 || down[9] % kReplicaFlagLineBytes || down[9] != up[9] ||
        !down[3] || down[3] >= INT32_MAX || up[3] != down[3] + 1) AscendC::Trap();
    const uint64_t fence = down[9] + team.lane * kReplicaFlagLineBytes;
    if (team.id == 0) {
      PublishReplicaEpoch(reinterpret_cast<GM_ADDR>(fence), down[3]);
    } else {
      WaitReplicaEpoch(fence, down[3]);
    }
  }

  __aicore__ inline GradientEdge ReadGradientEdge(const __gm__ uint64_t *record, uint32_t index,
                                                  uint32_t ep, uint32_t home, bool incoming) {
    const uint32_t rank = record[1], slots = record[2];
    const uint32_t target = incoming ? rank : index / slots;
    const uint32_t slot = incoming ? index : index % slots;
    const auto copies = reinterpret_cast<const __gm__ int32_t *>(record[10]);
    const int32_t expert = copies[target * slots + slot];
    if (expert == -1) return {ep, 0, 0, 0};
    if (expert < 0 || expert >= home * ep || expert / home == target) AscendC::Trap();
    const uint32_t owner = expert / home, home_expert = expert % home;
    if (incoming) {
      return {owner, slot, home_expert, static_cast<uint32_t>(record[16 + home + slot])};
    }
    if (owner != rank) return {ep, 0, 0, 0};
    return {target, slot, home_expert, static_cast<uint32_t>(record[16 + home_expert])};
  }

  __aicore__ inline void AssignGradientTeams(const __gm__ uint64_t *record, uint32_t ep, uint32_t home,
                                             MulticoreMx::MxGradientTeam &team) {
    // No host readback. Large expert sets keep the ordered single-team path.
    if (home > 64) return;
    const auto copies = reinterpret_cast<const __gm__ int32_t *>(record[10]);
    MulticoreMx::MxGradientTargets targets;
    const uint32_t slots = record[2];
    for (uint32_t i = 0; i < ep * slots; ++i) {
      const int32_t expert = copies[i];
      if (expert < 0 || expert / home != record[1]) continue;
      // Queue-backed readers from one peer must stay on one ordered team.
      // Mapped reads are independent across all slots. Assign by home expert
      // so that repeated contributions retain their original FP32 order.
      if (kQueueReturn && (i + 1) % slots != 0) return;
      targets.Add(expert % home);
    }
    if constexpr (kQueueReturn) {
      targets.Assign(team, vector_num);
    } else {
      targets.AssignMapped(team, vector_num, record[11]);
    }
  }

  __aicore__ inline bool EmptyHomeExpert(uint32_t expert) {
    const auto ends = reinterpret_cast<const __gm__ int64_t *>(input_list[MulticoreMx::kMxBackwardGroupsPort]);
    return ends[expert] == (expert == 0 ? 0 : ends[expert - 1]);
  }

  // The mapped provider reads remote FP32 tiles directly. Only the queue
  // provider has two GM staging banks and a per-peer list of helper queues.
  static constexpr bool kQueueReturn = IndexedArch::kQueueReturn;
  static constexpr uint32_t kTeamCapacity =
      kQueueReturn ? MulticoreMx::kMxMaxGradientTeams : MulticoreMx::kMappedGradientTeams;

  __aicore__ inline uint32_t ProjectionChunk(const __gm__ uint64_t *record, uint64_t words, uint32_t ep,
                                             uint32_t local_experts, uint32_t teams) {
    constexpr uint32_t helpers = MulticoreMx::kMxReplicaHelpers;
    const uint32_t rank = record[1], epoch = record[3];
    const uint64_t elements = record[4];
    const uint64_t qp_offset = 16 + local_experts;
    if (rank >= ep || epoch == 0 || elements == 0 || record[14] != helpers ||
        record[15] != qp_offset || words != qp_offset + (kQueueReturn ? ep * helpers : 0)) {
      AscendC::Trap();
    }
    // ValidateGradientPair has already checked the shared slots and copy table.
    if constexpr (!kQueueReturn) {
      if (record[12] || record[13]) AscendC::Trap();
      return 0;
    }
    // Keep the staging banks and logical stripes independent of the physical queue count.
    const uint32_t banks = teams == 3 ? 4 : teams;
    if (record[13] == 0 || record[13] > (1U << 19) || record[13] % (8 * banks)) AscendC::Trap();
    return record[13] / banks;
  }

  __aicore__ inline void AcknowledgeGradients(const __gm__ uint64_t *record, uint32_t ep, uint32_t home,
                                             MulticoreMx::MxGradientTeam team, GM_ADDR done, uint32_t lanes) {
    const uint32_t rank = record[1], slots = record[2], epoch = record[3], worker = team.lane;
    const uint64_t incoming_count = slots, owned_count = ep * slots;
    const auto ack = reinterpret_cast<GM_ADDR>(record[8]);
    PublishReplicaEpoch(done + worker * kReplicaFlagLineBytes, epoch);
    if (worker == 0) {
      for (uint32_t i = 0; i < lanes; ++i) {
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(done) + i * kReplicaFlagLineBytes, epoch);
      }
      // Readers of different guests do not wait for each other to release the banks.
      uint32_t ordinal = 0;
      for (uint32_t i = 0; i < owned_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, false);
        if (edge.peer == ep || !MulticoreMx::MxGradientAssigned(team, edge.home_expert, ordinal++)) continue;
        aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ack +
            (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
      }
      if (team.id != 0) return;
      for (uint32_t i = 0; i < incoming_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, true);
        if (edge.peer == ep) continue;
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(ack) + (edge.peer * slots + edge.slot) * kReplicaFlagLineBytes,
                         epoch);
      }
    }
  }

  __aicore__ inline void PublishProducers(__gm__ const uint64_t *record, uint32_t ep, uint32_t home,
                                           GM_ADDR ready) {
    const uint32_t rank = record[1], slots = record[2], epoch = record[3];
    for (uint32_t i = 0; i < slots; ++i) {
      const auto edge = ReadGradientEdge(record, i, ep, home, true);
      if (edge.peer == ep) continue;
      WaitForDependency(edge.event, 5);
      aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ready +
          (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
    }
  }

  __aicore__ inline void ReturnMxProjection(__gm__ const uint64_t *record, uint64_t words, uint32_t ep,
                                           uint32_t local_experts, bool acknowledge,
                                           MulticoreMx::MxGradientTeam team, MulticoreMx::MxReplicaQueues queues) {
    const uint32_t chunk = ProjectionChunk(record, words, ep, local_experts, team.count);
    constexpr uint32_t helpers = MulticoreMx::kMxReplicaHelpers;
    const uint32_t slots = record[2], epoch = record[3], worker = team.lane;
    const uint64_t elements = record[4];
    const uint64_t owned_count = ep * slots;
    const uint64_t qp_offset = 16 + local_experts;
    const auto output = reinterpret_cast<GM_ADDR>(record[5]);
    const auto guest = reinterpret_cast<GM_ADDR>(record[6]);
    const auto ready = reinterpret_cast<GM_ADDR>(record[7]);
    const auto done = reinterpret_cast<GM_ADDR>(record[9]) + team.id * helpers * kReplicaFlagLineBytes;
    const auto scratch = kQueueReturn ?
        reinterpret_cast<GM_ADDR>(record[12]) + team.id * helpers * 2 * chunk * sizeof(float) : nullptr;
    const uint32_t home = local_experts - slots;
    // Publish local producers before waiting for any remote producer or ACK.
    if (team.id == 0 && worker == 0) PublishProducers(record, ep, home, ready);
    uint32_t ordinal = 0;
    for (uint32_t i = 0; i < owned_count; ++i) {
      const auto edge = ReadGradientEdge(record, i, ep, home, false);
      if (edge.peer == ep || !MulticoreMx::MxGradientAssigned(team, edge.home_expert, ordinal++)) continue;
      // Only bounded TN has already zeroed the empty home outputs on this stream.
      // Its prezeroed K=0 task never touches the output, even when still queued.
      if (!EmptyHomeExpert(edge.home_expert)) WaitForDependency(edge.event, 5);
      WaitReplicaEpoch(reinterpret_cast<uint64_t>(ready) + (edge.peer * slots + edge.slot) * kReplicaFlagLineBytes,
                       epoch);
      auto dst = output + edge.home_expert * elements * sizeof(float);
      auto src = guest + edge.slot * elements * sizeof(float);
      for (uint32_t part = worker; part < helpers; part += queues.lanes) {
        const uint32_t qp = kQueueReturn ? record[qp_offset + edge.peer * helpers + part] : 0;
        if (kQueueReturn && qp != worker + queues.first) AscendC::Trap();
#if HMC_INDEXED_QUEUE_RETURN
        IndexedArch::ReplicaGradient::Reduce(dst, src, elements, edge.peer, part, helpers, scratch, chunk, qp);
#else
        IndexedArch::ReplicaGradient::Reduce(dst, src, elements, edge.peer, part, helpers);
#endif
      }
    }
    if (acknowledge) AcknowledgeGradients(record, ep, home, team, done, queues.lanes);
  }
#endif
};
}  // namespace MulticoreRuntime

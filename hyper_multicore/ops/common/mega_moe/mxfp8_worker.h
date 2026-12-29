// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
// MXFP8 task dispatch shared by forward and backward native entries.
#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define HMC_MX_ORDERED_SHARED_GATHER
#endif
#include "common/mega_moe/contracts/mx_gmm_descriptor.h"
#include "common/mega_moe/contracts/mx_slot_order.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_byte_tensor_list.h"
#include "runtime/worker_kernel.h"
#include "common/mega_moe/invocation_protocol.h"
#include "common/mega_moe/transport_task.h"
#ifdef __DAV_CUBE__
#include "common/mega_moe/adapters/arch35/gmm/mxfp8_worker.h"
#include "common/mega_moe/adapters/arch35/bmm/mxfp8_worker.h"
#else
#include "common/mega_moe/adapters/arch35/quantization/dual_axis_mxfp8_worker.h"
#include "common/mega_moe/adapters/arch35/backward_epilogue.h"
#ifdef HMC_MX_INDEXED_FORWARD
#include "common/mega_moe/adapters/arch35/token_unpermute.h"
#ifdef HMC_MX_ORDERED_SHARED_GATHER
#include "common/mega_moe/adapters/arch35/token_gradient.h"
#endif
#include "common/mega_moe/fused_route.h"
#include "common/mega_moe/indexed_replica_route.h"
#endif
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
#include "common/mega_moe/adapters/arch35/quantization/mxfp8_quant_x_row.h"
#include "common/mega_moe/indexed_dispatch.h"
#endif
#endif

#include "common/mega_moe/adapters/arch35/bmm/streamk_worker.h"
#include "common/mega_moe/mx_token_wave_state.h"

#include "common/mega_moe/mx_replica_worker.h"
#include "common/mega_moe/indexed_queue_view.h"

namespace MulticoreRuntime {
class MxTaskWorker : public KernelWorkerBase<MxTaskWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                           MulticoreMoE::InvocationProtocol> {
 public:
  static constexpr uint32_t EVENT_IDX = MulticoreMx::MX_BUFFER_LIMIT + 1;
  static constexpr uint32_t DIAGNOSTIC_IDX = EVENT_IDX + 1;
  static constexpr uint32_t TILING_IDX = DIAGNOSTIC_IDX + 1;

#ifdef HMC_MX_INDEXED_FORWARD
  // The ready mask limits on-stack sorting. Wider plans use the original queue.
  static constexpr int kSlotCapacity = MulticoreMx::MX_SORTED_SLOTS;
  __aicore__ inline int FlowSlots() { return Launch()->experts / Launch()->ep; }
  __aicore__ inline int FlowHome() { return Launch()->replica_operands; }

  __aicore__ __attribute__((always_inline)) inline bool HasSortableSlots() {
    const auto launch = Launch();
    return launch->ep > 1 && launch->experts % launch->ep == 0 && launch->route_event &&
           FlowHome() > 0 && FlowHome() < FlowSlots() && FlowSlots() <= kSlotCapacity;
  }
#endif

#ifdef HMC_MX_INDEXED_BACKWARD
  // Only the backward phase has a complete plan at launch. Forward starts
  // shared work while the route is still being computed.
  __aicore__ inline bool SelectReplicaQueues() {
    const auto launch = Launch();
    const auto header = reinterpret_cast<__gm__ RuntimeHeader *>(runtimeConfigPtr);
    const auto version = header->extension_version;
    if (!launch->replica_operands || (version != kIndexedHomeQueues && version != kIndexedSingleGuest)) return false;
    const auto usage = InspectGuests(launch, input_list);
    if (usage == GuestUsage::Full || (usage == GuestUsage::Last && version == kIndexedHomeQueues)) return false;
    if (!explicit_queues_) AscendC::Trap();
    uint64_t bytes = launch->runtime_bytes;
    queue_config_ = SelectGuestView(runtimeConfigPtr, header, bytes, usage);
    ValidateHomeQueues(queue_config_, bytes, runtime_task_capacity, runtime_event_capacity, vector_num,
                       CurrentWorkerIndex());
    auto triggers = reinterpret_cast<__gm__ int32_t *>(queue_config_ + sizeof(RuntimeHeader));
    all_event_num_triggers.SetGlobalBuffer(triggers, runtime_event_capacity);
    auto cube = triggers + runtime_event_capacity;
    cube_task_indexs.SetGlobalBuffer(cube, runtime_task_capacity);
    vector_task_indexs.SetGlobalBuffer(cube + runtime_task_capacity, runtime_task_capacity);
    home_only_ = usage == GuestUsage::Empty;
    return home_only_;
  }
#endif

#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  // Keep this mixed entry inline. Only the vector implementation prepares source rows.
  __aicore__ inline void PrepareTasks(const ReadyHandshakeMeta &meta, bool has_ready, DeviceDiagnosticMode mode,
                                      CycleTraceRecorder &recorder) {
    const auto launch = Launch();
#ifdef HMC_MX_INDEXED_BACKWARD
    const bool quantize = MulticoreMx::IsQuantizedBackward(launch->version);
#else
    const bool quantize = launch->version == MulticoreMx::MX_INDEXED_MXFP8_PUSH_VERSION ||
                          launch->version == MulticoreMx::MX_INDEXED_MXFP8_DISPATCH_VERSION;
#endif
    if (!quantize && !launch->replay_ready && !launch->route_event) {
#if defined(HMC_MX_INDEXED_BACKWARD) && !defined(__DAV_CUBE__)
      PrefetchBackwardReplicaWeights();
#endif
      if (has_ready) WaitForDeviceReady(meta);
      return;
    }
#ifndef __DAV_CUBE__
    const bool profile = isTaskProfileMode(mode) || mode == DeviceDiagnosticMode::WAVE_PROFILE;
    const bool math = worker_id_ % VECTOR_WORKER_STRIDE == 0;
#ifdef HMC_MX_INDEXED_BACKWARD
    if (math && launch->replay_ready) PrepareIndexedReplay(profile, recorder);
#endif
    if (quantize && !launch->source_quant_event) AscendC::Trap();
    if (math && !launch->shared_x_event) {
      PrefetchIndexedWeights();
      return;
    }
    PrepareDispatch(meta, has_ready, profile, recorder);
#endif
  }

#ifndef __DAV_CUBE__
  __aicore__ inline void PrefetchIndexedWeights() {
#ifdef HMC_MX_INDEXED_FORWARD
      PrefetchForwardReplicaWeights();
#elif defined(HMC_MX_INDEXED_BACKWARD)
      PrefetchBackwardReplicaWeights();
#endif
  }

#ifdef HMC_MX_INDEXED_BACKWARD
  __aicore__ inline void PrepareIndexedReplay(bool profile, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    const uint64_t start = profile ? recorder.Now() : 0;
    MulticoreMx::PrepareReplayRows(input_list, launch, worker_id_ / VECTOR_WORKER_STRIDE, core_num);
    if (profile) recorder.Record(0x10014, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    TriggerEvent(launch->replay_ready);
  }
#endif

  __aicore__ inline void PublishSharedRows(uint32_t event) { TriggerEvent(event); }

  __aicore__ inline void QuantizeDispatch(bool overlap_ready, bool profile, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if (launch->source_quant_event + ATOMIC_ADD_VALUE_LEN > runtime_event_capacity) AscendC::Trap();
    const bool shared = launch->shared_x_event != 0;
    const uint32_t lane = shared ? worker_id_ - (overlap_ready && worker_id_ > ReadyLeader())
                                 : worker_id_ / VECTOR_WORKER_STRIDE - overlap_ready;
    const uint32_t workers = (shared ? vector_num : core_num) - overlap_ready;
    const uint64_t start = profile ? recorder.Now() : 0;
    MulticoreMx::QuantizeSourceRows(input_list, launch, lane, workers, *this);
    if (profile) recorder.Record(MulticoreMx::IsQuantizedBackward(launch->version) ? 0x10012 : 0x1000E,
                                 PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    TriggerEvent(launch->source_quant_event);
  }

  __aicore__ inline void WaitForSourceRows(bool profile, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if (launch->source_quant_event) {
      const uint64_t start = profile ? recorder.Now() : 0;
      WaitForDependency(launch->source_quant_event);
      if (profile) {
        const auto stage = MulticoreMx::IsQuantizedBackward(launch->version) ? 0x10013 : 0x10011;
        recorder.Record(stage, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
      }
    }
    // Pull publishes both sources together. Push waits for X only on replay tasks.
    if (launch->replay_ready && !MulticoreMx::IsIndexedPush(launch->version)) WaitForDependency(launch->replay_ready);
  }

  __aicore__ inline bool CanOverlapReady(bool has_ready, bool push, uint32_t local_ready) {
    const auto launch = Launch();
    return (launch->route_event || (local_ready && push)) && has_ready && core_num > 1;
  }

  __aicore__ inline void PrepareDispatch(const ReadyHandshakeMeta &meta, bool has_ready, bool profile,
                                         CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    const bool push = MulticoreMx::IsIndexedPush(launch->version);
    const bool leader = worker_id_ == ReadyLeader();
    const uint32_t local_ready = launch->source_quant_event;
    const bool overlap_ready = CanOverlapReady(has_ready, push, local_ready);
    const bool early_leader = overlap_ready && leader;
    // Push exposes its receive counters before local source quantization finishes.
    if (early_leader) {
      ProfileDeviceReady(meta, true, profile, recorder);
    } else if (local_ready) {
      QuantizeDispatch(overlap_ready, profile, recorder);
      if (worker_id_ % VECTOR_WORKER_STRIDE == 0) {
        PrefetchIndexedWeights();
        return;
      }
    }
#ifdef HMC_MX_INDEXED_FORWARD
    if (launch->route_event) {
      PrepareRoute(overlap_ready, profile, recorder);
      // Remote Pull already joined the quantizers before notifying peers.
      if (push || launch->ep == 1) WaitForSourceRows(profile, recorder);
      return;
    }
#endif
    if (push || leader || !has_ready) WaitForSourceRows(profile, recorder);
    if (has_ready && !early_leader) ProfileDeviceReady(meta, leader, profile, recorder);
  }
#endif
#endif

#if defined(HMC_MX_INDEXED_BACKWARD) && !defined(__DAV_CUBE__)
  // Backward indexed Push reserves QP2..QP5 exclusively for even math AIVs 0, 2, 4, 6
  // when udma_qp_count() > 5. Run after PrepareReplayRows() and QuantizeDispatch() so
  // replay_ready and source_quant_event fire without waiting on remote weight puts.
  // When udma_qp_count() <= 5, RunMegaMoeMxfp8 runs prefetch serially before Process().
  __aicore__ inline void PrefetchBackwardReplicaWeights() {
    const auto launch = Launch();
    if (home_only_ || !launch->replica_operands || launch->route_event) return;
    if (worker_id_ % VECTOR_WORKER_STRIDE != 0 ||
        worker_id_ / VECTOR_WORKER_STRIDE >= MulticoreMx::kMxReplicaHelpers) return;
    if (hyper_multicore::shmem::cann::device::udma_qp_count() <= 5) return;
    MulticoreMx::PrefetchMxReplicaWeights(input_list, launch, worker_id_, true);
  }
#endif

#if defined(HMC_MX_INDEXED_FORWARD) && !defined(__DAV_CUBE__)
  __aicore__ inline void JoinRoute(uint32_t event) {
    PipeBarrier<PIPE_ALL>();
    TriggerEvent(event);
    WaitForDependency(event, 1);
  }

  __aicore__ inline void PreparePullRecords(const MulticoreMx::route::LocalRoute &local, bool profile,
                                            CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    const auto event = launch->route_event;
    const int lanes = core_num;
    const int lane = local.lane;
    JoinRoute(event + 4);
    if (launch->source_quant_event) {
      WaitForSourceRows(profile, recorder);
      const uint32_t rows = local.slots / local.topk;
      const uint32_t step = (rows + lanes - 1) / lanes;
      MulticoreMx::PackSourceScales(input_list, launch, MulticoreMx::PackedPullScaleSlot(launch),
                                     input_list[launch->buffer_count - 1], rows, lane * step, step);
      JoinRoute(event + 5);
    }
  }

  __aicore__ inline void CheckRouteEvents(bool overlap_ready) {
    const auto launch = Launch();
    if (launch->ep > 1 && !overlap_ready) AscendC::Trap();
    const uint32_t last = launch->replica_operands ? 6 : 3;
    if (launch->route_event + last + ATOMIC_ADD_VALUE_LEN > runtime_event_capacity) AscendC::Trap();
  }

  // Forward indexed Push reserves QP2..QP5 exclusively for even math AIVs 0, 2, 4, 6.
  // Wait only for Decide() (event + 4) so odd comm AIVs proceed straight to Dispatch.
  __aicore__ inline void PrefetchForwardReplicaWeights() {
    const auto launch = Launch();
    if (!launch->route_event || !launch->replica_operands) return;
    if (worker_id_ / VECTOR_WORKER_STRIDE >= MulticoreMx::kMxReplicaHelpers) return;
    WaitForDependency(launch->route_event + 4, 1);
    const auto totals = reinterpret_cast<__gm__ int32_t *>(
        MulticoreMx::route::IndexedReplicaRoute::DecisionFlags(launch, input_list[36]));
    if (AscendC::ReadGmByPassDCache(totals + 1) == 0) return;
    MulticoreMx::PrefetchMxReplicaWeights(input_list, launch, worker_id_);
  }

  __aicore__ inline void PrepareReplicaRoute(MulticoreMx::route::CountExchange &exchange,
      MulticoreMx::route::LocalRoute &local, int lane, int lanes) {
    const auto launch = Launch();
    const auto event = launch->route_event;
    MulticoreMx::route::IndexedReplicaRoute plan(launch, input_list, exchange);
    plan.Reduce(lane, lanes);
    JoinRoute(event + 3);
    if (!lane) plan.Decide();
    else plan.PrepareQuotas(lane, lanes);
    JoinRoute(event + 4);
    plan.Render(lane, lanes);
    JoinRoute(event + 5);
    plan.OffsetsFor(local, lane, lanes);
    JoinRoute(event + 6);
  }

  // Compact only the activation prefix. The shared FIFO and the secondary
  // ready window retain their original indices relative to the prefix end.
  struct ActivationQueue {
    ReadyExecution &base;
    uint32_t split;
    uint32_t size = 0;
    uint8_t offsets[UINT8_MAX];
    __aicore__ inline TaskId TaskAt(uint32_t index) {
      return base.TaskAt(index < size ? base.view.begin + offsets[index] : split + (index - size));
    }
    __aicore__ inline bool IsReady(TaskId task) { return base.IsReady(task); }
    __aicore__ inline void Execute(TaskId task) { base.Execute(task); }
    __aicore__ inline void Wait(TaskId task) { base.Wait(task); }
  };

  __aicore__ inline bool CompactActivations(const WorkerQueue &view, uint32_t split, DeviceDiagnosticMode mode,
                                            CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if (!HasSortableSlots() || !MulticoreMx::IsForwardPush(launch->version) ||
        !(launch->route_mask & MulticoreMx::MX_SORT_FWD_CUBE) || launch->cube_count != core_num ||
        view.stride != 1 || view.begin >= split || split - view.begin > UINT8_MAX ||
        launch->buffer_bytes[6] < FlowSlots() * sizeof(int64_t) ||
        mode == DeviceDiagnosticMode::TASK_TENSOR_DUMP) return false;
    // Leave unexpanded graphs on the normal ready queue. Validate the entire
    // prefix before publishing any of its completion events.
    bool has_waves = false;
    for (uint32_t pos = view.begin; pos < split; ++pos) {
      TaskDesc task;
      LoadTaskDescriptor(GetTaskIndex(pos), task);
      if (task.task_type != TaskType::TASK_MX_SWIGLU_QUANT || task.num_inputs < 2 ||
          task.inputs[1].input_position != 6 ||
          task.trigger_event == EVENT_INVALID_ID || !task.task_split_num ||
          task.task_split_num % FlowSlots() || task.task_index >= task.task_split_num) return false;
      const uint32_t wave = (task.extra_value_1 >> 8) & 0xffU;
      const uint32_t waves = (task.extra_value_1 >> 16) & 0xffU;
      if (!wave && !waves) continue;
      if (!wave || wave > waves || waves < 2 || waves > MulticoreMx::MX_GMM_WAVE_MAX) return false;
      has_waves = true;
    }
    if (!has_waves) return false;
    const uint32_t index = CurrentWorkerIndex();
    const auto layout = getQueueLayout(queue_config_);
    const uint32_t depth = layout >= PRIORITY_WORKER_QUEUES ? getWorkerQueueField(queue_config_, index, 1) : 1;
    const uint32_t fifo = layout == FIFO_CANDIDATE_WORKER_QUEUES
        ? view.end - getWorkerQueueField(queue_config_, index, 2) : 0;
    ReadyExecution base{*this, mode, recorder, view};
    ActivationQueue queue{base, split};
    WaitForDependency(launch->route_event + 6, 1);
    AscendC::GlobalTensor<int64_t> groups;
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(input_list[6]), FlowSlots());
    groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    int64_t rows[kSlotCapacity];
    int64_t prev = 0;
    for (int s = 0; s < FlowSlots(); ++s) {
      AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(groups[s]);
      const int64_t end = groups.GetValue(s);
      if (end < prev) AscendC::Trap();
      rows[s] = end - prev;
      prev = end;
    }
    for (uint32_t pos = view.begin; pos < split; ++pos) {
      TaskDesc task;
      LoadTaskDescriptor(GetTaskIndex(pos), task);
      const uint32_t slot = task.task_index / (task.task_split_num / FlowSlots());
      const uint32_t wave = ((task.extra_value_1 >> 8) & 0xffU) - 1U;
      const uint32_t waves = (task.extra_value_1 >> 16) & 0xffU;
      if (MulticoreMx::MxInactiveSuffix(rows[slot], wave, waves, core_num)) {
        // A fallback Cube still expects the original no-data notification.
        TriggerEvent(task.trigger_event);
      } else {
        queue.offsets[queue.size++] = static_cast<uint8_t>(pos - view.begin);
      }
    }
    RunWorkerQueue(queue, 0, queue.size + (view.end - split), 1, view.ready_depth, queue.size, depth, fifo);
    return true;
  }

  __aicore__ inline void ComputeSlotOrder(GM_ADDR wire, int pitch, uint32_t target_rank, uint8_t order[kSlotCapacity],
                                         bool empty_first = true) {
    const int stride = hyper_multicore::moe_route::Aligned(FlowSlots());
    AscendC::LocalTensor<int32_t> data(AscendC::TPosition::VECCALC, 0, Launch()->ep * stride);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    hyper_multicore::moe_route::LoadReplicaColumns(
        data, wire, 3 + static_cast<int32_t>(target_rank) * FlowSlots(), Launch()->ep, pitch, FlowSlots());
    const auto raw = reinterpret_cast<const __ubuf__ int32_t *>(data.GetPhyAddr());
    int32_t tot[kSlotCapacity];
    for (int s = 0; s < FlowSlots(); ++s) {
      int32_t sum = 0;
      for (int src = 0; src < Launch()->ep; ++src) {
        sum += raw[src * stride + s];
      }
      tot[s] = sum > 0 ? sum : 0;
    }
    if (empty_first) {
      MulticoreMx::OrderDispatchSlots(tot, FlowHome(), FlowSlots(), order);
    } else {
      MulticoreMx::OrderCombineSlots(tot, FlowSlots(), order);
    }
  }

  __aicore__ inline bool SortedDispatchEnabled(const WorkerQueue &view, uint32_t split) {
    const auto launch = Launch();
    return HasSortableSlots() &&
           static_cast<uint64_t>(launch->ep) * kSlotCapacity * sizeof(int32_t) <= MulticoreMx::MX_ROUTE_UB_BYTES &&
           view.stride == 1 && view.begin < split &&
           worker_id_ % VECTOR_WORKER_STRIDE == 1;
  }

  __aicore__ inline bool SortableTransfer(const TaskDesc &desc, bool dispatch) {
    constexpr uint32_t paired = static_cast<uint32_t>(ShmemTransferOptions::PAIR_LEADER) |
                                static_cast<uint32_t>(ShmemTransferOptions::PAIR_FOLLOWER);
    if (desc.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL || (desc.extra_value_1 & paired)) return false;
    const bool combine = desc.outputs[0].input_position == MulticoreMx::MX_FORWARD_COMBINE_OUTPUT;
    return dispatch ? !combine && desc.dependent_event == 0 : combine;
  }

  struct SlotRuns {
    uint32_t start[kSlotCapacity] = {};
    uint8_t length[kSlotCapacity] = {};
    uint8_t order[kSlotCapacity] = {};
    uint32_t count = 0;
    uint32_t end = 0;
  };

  // Fragments for one peer/slot share their dependency and completion event.
  __aicore__ inline uint32_t TransferRunLength(const TaskDesc &head, uint32_t cursor, uint32_t split,
                                               bool dispatch) {
    const uint32_t total = head.task_split_num;
    const auto experts = Launch()->experts;
    if (!SortableTransfer(head, dispatch) || !total || total % experts || head.task_index >= total) return 0;
    const uint32_t parts = total / experts;
    if (parts > split - cursor || parts > UINT8_MAX || head.task_index % parts) return 0;
    for (uint32_t i = 1; i < parts; ++i) {
      TaskDesc next;
      LoadTaskDescriptor(GetTaskIndex(cursor + i), next);
      if (!SortableTransfer(next, dispatch) || next.task_split_num != total ||
          next.task_index != head.task_index + i || next.dependent_event != head.dependent_event ||
          next.trigger_event != head.trigger_event) return 0;
    }
    return parts;
  }

  // The only legal second run is a local copy immediately after its matching
  // remote Combine. Never fold two remote sends into the same readiness test.
  __aicore__ inline bool CanAppendLocalRun(const SlotRuns &out, const TaskDesc &head, uint32_t slot,
                                        uint32_t cursor, uint32_t parts) {
    const uint32_t prior = out.length[slot];
    if (prior + parts > UINT8_MAX || out.start[slot] + prior != cursor) return false;
    TaskDesc remote;
    LoadTaskDescriptor(GetTaskIndex(out.start[slot]), remote);
    return remote.dependent_event == head.dependent_event && remote.trigger_event == head.trigger_event &&
           remote.task_split_num == head.task_split_num && remote.task_index / parts / FlowSlots() != Launch()->rank;
  }

  __aicore__ inline bool IsCombineTerminator(const TaskDesc &head, bool dispatch, uint32_t cursor,
                                              uint32_t split) {
    return !dispatch && cursor + 1 == split && head.task_type == TaskType::TASK_TERMINATE;
  }

  // Validate the entire prefix before issuing a send. Paired PUTs, mixed
  // dependencies and interleaved runs retain the original queue order.
  __aicore__ inline bool IndexPushRuns(SlotRuns &out, uint32_t begin, uint32_t split,
                                      bool dispatch, uint32_t &peer) {
    const uint32_t width = FlowSlots();
    uint32_t cursor = begin;
    while (cursor < split && (!dispatch || out.count < width)) {
      TaskDesc head;
      LoadTaskDescriptor(GetTaskIndex(cursor), head);
      if (IsCombineTerminator(head, dispatch, cursor, split)) break;
      const uint32_t parts = TransferRunLength(head, cursor, split, dispatch);
      if (!parts) return false;
      const uint32_t edge = head.task_index / parts, target = edge / width, slot = edge % width;
      if (dispatch && !out.count) peer = target;
      const bool local_copy = !dispatch && target == Launch()->rank;
      if (target != peer && !local_copy) return false;
      if (out.length[slot]) {
        if (!local_copy || !CanAppendLocalRun(out, head, slot, cursor, parts)) return false;
      } else {
        out.order[out.count++] = static_cast<uint8_t>(slot);
        out.start[slot] = cursor;
      }
      out.length[slot] += static_cast<uint8_t>(parts);
      cursor += parts;
    }
    out.end = cursor;
    return dispatch ? out.count == width : out.count > 0;
  }

  __aicore__ inline void RunCombineSlots(const SlotRuns &slots, const uint8_t *cmb_order, DeviceDiagnosticMode mode,
                                        CycleTraceRecorder &recorder) {
    TaskId slot_head_tid[kSlotCapacity] = {};
    uint16_t done_mask = 0;
    int remaining = 0;
    for (int s = 0; s < FlowSlots(); ++s) {
      if (slots.length[s] == 0) {
        done_mask |= static_cast<uint16_t>(1U << s);
      } else {
        slot_head_tid[s] = GetTaskIndex(slots.start[s]);
        ++remaining;
      }
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr int64_t kPollCycles = SYSTEM_CYCLES_PER_US;
#else
    constexpr int64_t kPollCycles = EVENT_REFRESH_TIME_UNIT_CYCLES;
#endif
    while (remaining > 0) {
      bool progressed = false;
      for (int i = 0; i < FlowSlots(); ++i) {
        const uint8_t s = cmb_order[i];
        if (done_mask & static_cast<uint16_t>(1U << s)) continue;
        if (IsQueuedTaskReady(slot_head_tid[s])) {
          for (uint32_t k = 0; k < slots.length[s]; ++k) {
            ExecuteTask(GetTaskIndex(slots.start[s] + k), mode, recorder);
          }
          done_mask |= static_cast<uint16_t>(1U << s);
          --remaining;
          progressed = true;
          break;
        }
      }
      if (!progressed) {
        const int64_t until = AscendC::GetSystemCycle() + kPollCycles;
        while (AscendC::GetSystemCycle() < until) {}
      }
    }
  }

  __aicore__ __attribute__((always_inline)) inline uint32_t RunCustomQueuePrefix(
      const WorkerQueue &view, uint32_t split, DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if (worker_id_ % VECTOR_WORKER_STRIDE == 0) {
      return CompactActivations(view, split, mode, recorder) ? view.end : view.begin;
    }
    const bool sort_dsp = (launch->route_mask & MulticoreMx::MX_SORT_FWD_DISPATCH) != 0;
    const bool sort_cmb = (launch->route_mask & MulticoreMx::MX_SORT_FWD_COMBINE) != 0;
    if ((!sort_dsp && !sort_cmb) || !SortedDispatchEnabled(view, split)) return view.begin;
    SlotRuns sends;
    uint32_t peer = 0;
    if (!IndexPushRuns(sends, view.begin, split, true, peer)) return view.begin;
    int pitch = 0;
    GM_ADDR wire = MulticoreMx::route::IndexedReplicaRoute::WireTable(launch, input_list[36], pitch);
    if (sort_dsp) ComputeSlotOrder(wire, pitch, peer, sends.order, true);
    for (uint32_t i = 0; i < sends.count; ++i) {
      const uint32_t slot = sends.order[i];
      for (uint32_t f = 0; f < sends.length[slot]; ++f)
        ExecuteTask(GetTaskIndex(sends.start[slot] + f), mode, recorder);
    }
    SlotRuns returns;
    if (!sort_cmb || !IndexPushRuns(returns, sends.end, split, false, peer)) return sends.end;
    ComputeSlotOrder(wire, pitch, launch->rank, returns.order, false);
    RunCombineSlots(returns, returns.order, mode, recorder);
    return returns.end;
  }

  __aicore__ __attribute__((noinline)) void PrepareRoute(bool overlap_ready, bool profile,
                                                        CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    CheckRouteEvents(overlap_ready);
    const auto event = launch->route_event;
    const int lanes = core_num;
    // Reserve the last logical lane for the physical Ready leader (AIV 1).
    const int lane = (worker_id_ / VECTOR_WORKER_STRIDE + lanes - 1) % lanes;
    MulticoreMx::route::CountExchange exchange(launch, input_list[EVENT_IDX]);
    exchange.CheckStorage(launch->event_bytes, runtime_event_capacity);
    MulticoreMx::route::LocalRoute local(input_list, launch, lane, lanes);
    const bool pull = local.ranges != nullptr;
    if (event + (pull ? 6 : 3) + ATOMIC_ADD_VALUE_LEN > runtime_event_capacity) AscendC::Trap();
    auto ready = reinterpret_cast<MulticoreMx::route::Global>(input_list[EVENT_IDX]) + runtime_event_capacity;
    uint64_t start = profile ? recorder.Now() : 0;
    local.Count();
    JoinRoute(event);
    local.Scan(launch->route_mask);
    JoinRoute(event + 1);
    if (profile) recorder.Record(0x10015, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    start = profile ? recorder.Now() : 0;
    const int generation = exchange.ep == 1 ? 0 : exchange.Generation(ready);
    // Use the same rank-relative QP owner as transport_queues, even though
    // the histogram's logical lanes exclude the Ready leader.
    const int owner = worker_id_ / VECTOR_WORKER_STRIDE;
    // The symmetric table keeps its physical pitch, but IDs and counts are logical.
    exchange.experts = local.experts;
    exchange.Publish(local.args[MulticoreMx::ROUTE_HEADER], owner, lanes, generation, pull);
    local.Pack();
    if (pull) {
      PreparePullRecords(local, profile, recorder);
      exchange.Notify(owner, lanes, generation);
    }
    if (profile) recorder.Record(0x10016, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    start = profile ? recorder.Now() : 0;
    exchange.Wait(owner, lanes, generation);
    if (profile) recorder.Record(0x10017, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    start = profile ? recorder.Now() : 0;
    JoinRoute(event + 2);
    if (profile) recorder.Record(0x10019, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    start = profile ? recorder.Now() : 0;
    if (launch->replica_operands) {
      PrepareReplicaRoute(exchange, local, lane, lanes);
    } else {
      exchange.Build(local.args[MulticoreMx::ROUTE_OFFSETS], local.args[MulticoreMx::ROUTE_SIZES], launch,
                     local.slots / local.topk, lane, lanes, local.ranges);
      JoinRoute(event + 3);
      if (pull) {
        if (lane == 0)
          hyper_multicore::moe_route::BuildIndexStaging(local.ranges, launch->ep, launch->route_receive_bound);
        JoinRoute(event + 6);
      }
    }
    if (profile) recorder.Record(0x10018, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
  }

  __aicore__ inline __attribute__((noinline)) void AddSharedOutputInPlace(
      GM_ADDR output, GM_ADDR shared_out, int64_t first, int64_t length, int64_t hidden,
      uint32_t ub_bytes) {
    if (length <= 0 || hidden <= 0) return;
    const uint64_t begin = static_cast<uint64_t>(first) * static_cast<uint64_t>(hidden);
    const uint64_t elems = static_cast<uint64_t>(length) * static_cast<uint64_t>(hidden);
    MulticoreMx::AddResidualBf16InPlace(output, shared_out, begin, begin + elems, ub_bytes);
  }

  __aicore__ inline bool TryGatherSharedRows(uint32_t order, uint32_t output, uint64_t rows,
                                           int64_t first, int64_t length) {
#ifdef HMC_MX_ORDERED_SHARED_GATHER
    using MulticoreMx::MX_FORWARD_COMBINE_OUTPUT;
    const auto launch = Launch();
    const uint32_t other = (launch->shared_output_fuse & 0xFFU) - 1U;
    const uint32_t event = launch->shared_output_fuse >> 8;
    const uint64_t top_k = launch->unpermute_top_k;
    if (launch->version != MulticoreMx::MX_INDEXED_MXFP8_PUSH_VERSION || !launch->route_event ||
        !event || event >= runtime_event_capacity ||
        !MulticoreMx::Restore::CanGatherOrderedShared(launch, input_list, rows, top_k,
            MX_FORWARD_COMBINE_OUTPUT, order, other, output) || !IsEventReady(event)) {
      return false;
    }
    // A late shared producer can overlap the original unpermute. Keep its dependency barrier.
    WaitForDependency(event, 1);
    const MulticoreMx::Restore::TokenRange range{static_cast<uint32_t>(launch->hidden), static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(rows * top_k), static_cast<uint32_t>(first), static_cast<uint32_t>(length)};
    MulticoreMx::Restore::Gather<true, true>(input_list[MX_FORWARD_COMBINE_OUTPUT], input_list[order],
                                             input_list[other], input_list[output], range);
    return true;
#else
    return false;
#endif
  }

  __aicore__ inline bool FinishOrderedRows(uint32_t mapping, uint32_t output, uint64_t rows,
                                          int64_t first, int64_t length) {
    const auto launch = Launch();
    const auto input = input_list[MulticoreMx::MX_FORWARD_COMBINE_OUTPUT];
    const uint64_t hidden = launch->hidden, top_k = launch->unpermute_top_k;
    const uint64_t token_bytes = hidden * sizeof(bfloat16_t);
    const auto span = launch->reduction_span;
    const auto order = mapping - 1 - (launch->route_event ? MulticoreMx::ROUTE_OPERANDS : 0);
    if (!TryGatherSharedRows(order, output, rows, first, length)) {
      MulticoreMx::UnpermuteTokensExpertOrder(input, input_list[order], input_list[output], rows,
                                             hidden, top_k, launch->unpermute_ub_bytes, first, length, span);
      if (launch->shared_output_fuse != 0) {
        const uint32_t shared_slot = (launch->shared_output_fuse & 0xFFU) - 1U;
        const uint32_t shared_event = launch->shared_output_fuse >> 8;
        if (shared_slot >= launch->buffer_count || shared_event >= runtime_event_capacity ||
            launch->buffer_bytes[shared_slot] != rows * token_bytes) {
          AscendC::Trap();
          return false;
        }
        WaitForDependency(shared_event, 1);
        AddSharedOutputInPlace(input_list[output], input_list[shared_slot], first, length, hidden,
                               launch->unpermute_ub_bytes);
      }
    }
    return true;
  }

  __aicore__ __attribute__((noinline)) void ProcessEpilogue(DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    using MulticoreMx::ForwardIndexedOperands;
    using MulticoreMx::MX_FORWARD_COMBINE_OUTPUT;
    using MulticoreMx::MxOperatorOperandCount;
    using MulticoreMx::PackedPullScaleOperands;
    using MulticoreMx::TileTokenUnpermute;
    using MulticoreMx::UnpermuteTokens;
    const auto launch = Launch();
    if (launch->unpermute_event == 0 || !IsActiveVectorWorker()) return;
    const uint32_t indexed_operands = ForwardIndexedOperands(launch->version) + PackedPullScaleOperands(launch);
    const uint32_t operands = MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
    const uint32_t mapping = operands - indexed_operands - 2;
    const uint32_t output = mapping + 1;
    const uint64_t top_k = launch->unpermute_top_k;
    const uint64_t row_bytes = top_k * sizeof(int32_t);
    const uint64_t rows = launch->buffer_bytes[mapping] / row_bytes;
    const uint64_t hidden = launch->hidden;
    const uint64_t token_bytes = hidden * sizeof(bfloat16_t);
    if (launch->unpermute_event >= runtime_event_capacity ||
        launch->buffer_bytes[mapping] % row_bytes != 0 ||
        rows > static_cast<uint64_t>(launch->local_tokens) ||
        launch->buffer_bytes[output] != rows * token_bytes ||
        launch->buffer_bytes[MX_FORWARD_COMBINE_OUTPUT] / token_bytes < rows * top_k) AscendC::Trap();
    if (rows == 0) return;
    const auto span = launch->reduction_span;
    const auto blocks = TileTokenUnpermute(rows, hidden, top_k, vector_num, span != 0);
    if (worker_id_ >= blocks.count) return;
    WaitForDependency(launch->unpermute_event, 1);
    const bool profile = isTaskProfileMode(mode);
    const bool sparse = mode == DeviceDiagnosticMode::WAVE_PROFILE;
    const uint64_t start = profile ? recorder.Now() : (sparse ? recorder.Stamp() : 0);
    const auto input = input_list[MX_FORWARD_COMBINE_OUTPUT];
    if (span) {
      const int64_t first = worker_id_ * blocks.factor;
      const int64_t length = worker_id_ + 1 == blocks.count ? rows - first : blocks.factor;
      if (!FinishOrderedRows(mapping, output, rows, first, length)) return;
    } else {
      UnpermuteTokens(input, input_list[mapping], input_list[output], rows, hidden, top_k,
                      launch->unpermute_ub_bytes, blocks);
    }
    const uint32_t stage = span ? 0x1001A : 0x1000D;
    if (profile) {
      recorder.Record(stage, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Now());
    } else if (sparse) {
      recorder.RecordSparse(stage, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID, start, recorder.Stamp());
    }
  }
#endif

#if defined(HMC_MX_INDEXED_FORWARD) && defined(__DAV_CUBE__)
  static constexpr uint32_t kSortedWaves = MulticoreMx::MX_GMM_WAVE_MAX;

  struct SortedProjection {
    TaskId tasks[kSlotCapacity][kSortedWaves] = {};
    uint8_t count[kSlotCapacity] = {};
    uint8_t done[kSlotCapacity] = {};
    bool ready[kSlotCapacity] = {};
    uint64_t flags = 0;
  };

  struct SortedCube {
    SortedProjection up;
    SortedProjection down;
    TaskId shared_up = 0;
    TaskId shared_down = 0;
    bool shared_done = true;
    uint64_t epoch = 0;
    int64_t rows[kSlotCapacity] = {};
    uint8_t order[kSlotCapacity] = {};
  };

  __aicore__ inline bool FindSharedCube(const WorkerQueue &view, uint32_t split, SortedCube &cube) {
    if (view.end == split) return true;
    if (view.end - split != 2) return false;
    cube.shared_up = GetTaskIndex(split);
    cube.shared_down = GetTaskIndex(split + 1);
    TaskDesc up, down;
    LoadTaskDescriptor(cube.shared_up, up);
    LoadTaskDescriptor(cube.shared_down, down);
    cube.shared_done = false;
    return up.task_type == TaskType::TASK_MX_BMM && down.task_type == TaskType::TASK_MX_BMM;
  }

  __aicore__ inline bool IndexCubeProjections(const WorkerQueue &view, uint32_t split, SortedCube &cube) {
    for (uint32_t idx = view.begin; idx < split; ++idx) {
      const TaskId tid = GetTaskIndex(idx);
      TaskDesc task;
      LoadTaskDescriptor(tid, task);
      if (task.task_type != TaskType::TASK_MX_GMM) return false;
      const uint32_t slot = (task.task_index / core_num) % FlowSlots();
      const uint32_t pos = task.inputs[1].input_position;
      if (pos == 5U || pos == 29U) {
        if (cube.up.count[slot] >= kSortedWaves) return false;
        cube.up.tasks[slot][cube.up.count[slot]++] = tid;
      } else if (pos == 9U || pos == 31U) {
        if (cube.down.count[slot] >= kSortedWaves) return false;
        cube.down.tasks[slot][cube.down.count[slot]++] = tid;
      } else {
        return false;
      }
    }
    return true;
  }

  __aicore__ inline bool BindCubeWeights(SortedCube &cube) {
    const auto launch = Launch();
    if (launch->buffer_bytes[MulticoreMx::kIndexedForwardWeightPort] != sizeof(MulticoreMx::MxWeightReady)) {
      return false;
    }
    const auto info = reinterpret_cast<const __gm__ MulticoreMx::MxWeightReady *>(
        input_list[MulticoreMx::kIndexedForwardWeightPort]);
    cube.epoch = info->epoch;
    cube.up.flags = info->ready[0];
    cube.down.flags = info->ready[1];
    return cube.epoch > 0 && cube.epoch <= INT32_MAX && info->home == FlowHome() &&
           info->slots == FlowSlots() - FlowHome() && cube.up.flags != 0 && cube.down.flags != 0;
  }

  __aicore__ inline void WaitSortedPoll() {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr int64_t kPollCycles = SYSTEM_CYCLES_PER_US;
#else
    constexpr int64_t kPollCycles = EVENT_REFRESH_TIME_UNIT_CYCLES;
#endif
    const int64_t until = AscendC::GetSystemCycle() + kPollCycles;
    while (AscendC::GetSystemCycle() < until) {}
  }

  __aicore__ inline void PrepareSortedCube(SortedCube &cube, DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if (!cube.shared_done) ExecuteTask(cube.shared_up, mode, recorder);
    while (!IsEventReady(launch->route_event + 6)) {
      if (!cube.shared_done && IsQueuedTaskReady(cube.shared_down)) {
        ExecuteTask(cube.shared_down, mode, recorder);
        cube.shared_done = true;
      } else {
        WaitSortedPoll();
      }
    }
    OrderCubeSlots(cube.rows, cube.order);
  }

  __aicore__ inline void OrderCubeSlots(int64_t *rows, uint8_t *cube_order) {
    AscendC::GlobalTensor<int64_t> groups;
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(input_list[6]), FlowSlots());
    int64_t prev = 0;
    for (int s = 0; s < FlowSlots(); ++s) {
      AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(groups[s]);
      const int64_t cur = groups.GetValue(s);
      rows[s] = cur > prev ? cur - prev : 0;
      prev = cur;
    }
    int out_len = 0;
    uint8_t non_empty[kSlotCapacity];
    int n_ne = 0;
    for (int s = 0; s < FlowSlots(); ++s) {
      if (rows[s] == 0) cube_order[out_len++] = static_cast<uint8_t>(s);
      else non_empty[n_ne++] = static_cast<uint8_t>(s);
    }
    MulticoreMx::OrderSlotsByRows(non_empty, n_ne, rows, false);
    for (int i = 0; i < n_ne; ++i) cube_order[out_len++] = non_empty[i];
  }

  __aicore__ inline TaskId ReadyProjection(SortedProjection &projection, uint8_t slot, const SortedCube &cube) {
    const uint8_t next = projection.done[slot];
    if (next >= projection.count[slot]) return UINT32_MAX;
    const TaskId tid = projection.tasks[slot][next];
    if (!IsQueuedTaskReady(tid)) return UINT32_MAX;
    if (slot < FlowHome() || cube.rows[slot] == 0) return tid;
    const uint8_t guest = slot - FlowHome();
    if (!projection.ready[guest]) {
      projection.ready[guest] = MulticoreMx::IsMxWeightPartsReady(projection.flags, guest, cube.epoch);
    }
    return projection.ready[guest] ? tid : UINT32_MAX;
  }

  __aicore__ inline TaskId PickCubeTask(SortedCube &cube, uint8_t &slot, bool &down, bool &shared) {
    shared = !cube.shared_done && IsQueuedTaskReady(cube.shared_down);
    if (shared) return cube.shared_down;
    for (int i = 0; i < FlowSlots(); ++i) {
      slot = cube.order[i];
      TaskId tid = ReadyProjection(cube.down, slot, cube);
      if (tid != UINT32_MAX) {
        down = true;
        return tid;
      }
      tid = ReadyProjection(cube.up, slot, cube);
      if (tid != UINT32_MAX) {
        down = false;
        return tid;
      }
    }
    return UINT32_MAX;
  }

  __aicore__ inline uint32_t TrimProjection(SortedProjection &projection, int s, int64_t rows) {
    const uint32_t waves = projection.count[s];
    const uint32_t active = MulticoreMx::MxActiveRowWaves(rows, waves, core_num);
    if (active >= waves) return 0;
    // Check each candidate descriptor before retiring anything. Never treat
    // a repeated ordinary projection as a wave just because its slot is small.
    uint32_t triggers[kSortedWaves];
    for (uint32_t i = active; i < waves; ++i) {
      TaskDesc task;
      LoadTaskDescriptor(projection.tasks[s][i], task);
      const uint32_t port = task.inputs[3].input_position;
      if (port >= Launch()->buffer_count || task.trigger_event == EVENT_INVALID_ID ||
          task.extra_value_0 >= Launch()->buffer_bytes[port] / sizeof(MulticoreMx::MxGmmDescriptor)) return 0;
      auto desc = reinterpret_cast<const __gm__ MulticoreMx::MxGmmDescriptor *>(input_list[port]) + task.extra_value_0;
      if (desc->version != MulticoreMx::MX_GMM_WAVE_VERSION ||
          MulticoreMx::DecodeMxGmmWaveCount(desc->flags) != waves ||
          MulticoreMx::DecodeMxGmmWaveIndex(desc->flags) != i ||
          !MulticoreMx::MxInactiveSuffix(rows, i, waves, core_num)) return 0;
      triggers[i] = task.trigger_event;
    }
    for (uint32_t i = active; i < waves; ++i) TriggerEvent(triggers[i]);
    projection.count[s] = static_cast<uint8_t>(active);
    return waves - active;
  }

  __aicore__ inline void RunSortedCube(SortedCube &cube, uint32_t count, DeviceDiagnosticMode mode,
                                      CycleTraceRecorder &recorder) {
    uint32_t remaining = count + (cube.shared_done ? 0U : 1U);
    uint64_t idle_start = 0;
    while (remaining > 0) {
      uint8_t slot = 0;
      bool down = false, shared = false;
      const TaskId pick = PickCubeTask(cube, slot, down, shared);
      if (pick == UINT32_MAX) {
        if (isTaskProfileMode(mode) && idle_start == 0) idle_start = recorder.Now();
        WaitSortedPoll();
        continue;
      }
      if (isTaskProfileMode(mode) && idle_start != 0) {
        TaskDesc desc;
        getTaskDesc(runtimeConfigPtr, &desc, pick);
        recorder.Record(0x10008, pick, desc.task_index, getTaskProfileOwnerId(runtimeConfigPtr, pick),
                        idle_start, recorder.Now());
        idle_start = 0;
      }
      ExecuteTask(pick, mode, recorder);
      if (shared) cube.shared_done = true;
      else if (down) ++cube.down.done[slot];
      else ++cube.up.done[slot];
      --remaining;
    }
  }

  __aicore__ __attribute__((always_inline)) inline uint32_t RunCustomQueuePrefix(
      const WorkerQueue &view, uint32_t split, DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    const auto launch = Launch();
    if ((launch->route_mask & MulticoreMx::MX_SORT_FWD_CUBE) == 0 ||
        !HasSortableSlots() || !core_num || launch->cube_count != core_num ||
        launch->buffer_bytes[6] < FlowSlots() * sizeof(int64_t) || view.stride != 1 || view.begin >= split) {
      return view.begin;
    }
    SortedCube cube;
    if (!FindSharedCube(view, split, cube) || !IndexCubeProjections(view, split, cube) || !BindCubeWeights(cube)) {
      return view.begin;
    }
    PrepareSortedCube(cube, mode, recorder);
    uint32_t count = split - view.begin;
    if (mode != DeviceDiagnosticMode::TASK_TENSOR_DUMP) {
      for (int s = 0; s < FlowSlots(); ++s) {
        count -= TrimProjection(cube.up, s, cube.rows[s]);
        count -= TrimProjection(cube.down, s, cube.rows[s]);
      }
    }
    RunSortedCube(cube, count, mode, recorder);
    return view.end;
  }
#endif

  template <bool Backward>
  __aicore__ inline void ProcessTokenWave(const MulticoreMx::TokenWavePlan &plan, GM_ADDR scratch,
                                         const __gm__ uint32_t *dispatch_table) {
    const auto launch = Launch();
    wave_buffer_count_ = launch->buffer_count;
    wave_quantized_dy_ = Backward && MulticoreMx::IsQuantizedBackward(launch->version);
    if (launch->cube_count != core_num) AscendC::Trap();
    TaskDesc task;
    LoadWaveGmmTask(plan.first_gmm_task, task);
    const auto group_slot = task.inputs[2].input_position;
    const uint32_t experts = launch->experts / launch->ep;
    if (launch->buffer_bytes[group_slot] < experts * sizeof(int64_t)) AscendC::Trap();
    auto group_list = reinterpret_cast<__gm__ int64_t*>(input_list[group_slot]);
    MulticoreMx::TokenWaveState state(plan, reinterpret_cast<__gm__ uint32_t*>(scratch), group_list,
                                      experts, core_num, launch->ep);
    ReadyHandshakeMeta handshake;
    const bool has_ready = LoadReadyHandshakeMeta(&handshake);
    pull_protocol_ = handshake.completion_event != 0;
    CycleTraceRecorder recorder;
    const auto mode = getDiagnosticMode(runtimeConfigPtr);
    const bool sparse = mode == DeviceDiagnosticMode::WAVE_PROFILE;
    if (isTaskProfileMode(mode) || sparse) {
      recorder.Init(worker_id_, input_list[DIAGNOSTIC_IDX], getAicProfileRecordCapacity(runtimeConfigPtr),
                    getAivProfileRecordCapacity(runtimeConfigPtr), getCubeWorkerCapacity(runtimeConfigPtr),
                    sparse || mode == DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT);
      wave_trace_.Bind(recorder, runtimeConfigPtr, sparse);
    }
    PrepareTasks(handshake, has_ready, mode, recorder);
#ifdef __DAV_CUBE__
    state.Init(worker_id_ == 0);
    auto shared = LoadWaveSharedQueue(worker_id_);
    RunWaveCube<Backward>(state, launch, group_slot, shared, mode, recorder);
    FinishWaveSharedQueue(shared, mode, recorder);
    if (sparse) recorder.Flush();
#else
    state.Init(false);
    RunWaveVector<Backward>(state, dispatch_table, handshake, mode, recorder);
#if defined(HMC_MX_INDEXED_FORWARD)
    if (!Backward) ProcessEpilogue(mode, recorder);
#endif
    if (wave_trace_.Recorder() != nullptr) recorder.Flush();
#endif
  }

  // Keep a single dispatch body across the ready, prefix and fallback queue loops.
  // Mixed kernels link AIC and AIV in one ELF. Their dispatch bodies use
  // different instructions and must not resolve to the same weak symbol.
#ifdef __DAV_CUBE__
  template <bool CubeDispatch = true>
#else
  template <bool CubeDispatch = false>
#endif
  __aicore__ __attribute__((noinline)) void ExecuteTaskKernel(const TaskDesc &task, TaskId task_id, uint32_t owner_id,
                                          CycleTraceRecorder *recorder) {
    const auto launch = Launch();
    CheckTaskOperands(task, launch->buffer_count);
    switch (task.task_type) {
      case TaskType::TASK_TERMINATE:
      case TaskType::TASK_BEGIN_TASK_GRAPH: break;
#ifdef __DAV_CUBE__
      case TaskType::TASK_MX_GMM: MulticoreMx::ExecuteMxGmmTask(task, input_list, launch); break;
      case TaskType::TASK_MX_BMM:
        MulticoreMx::ExecuteMxBmmTask(task, input_list, launch); break;
      case TaskType::TASK_MX_BMM_PARTIAL:
        MulticoreMx::ExecuteMxStreamKTask(task, input_list, launch); break;
#else
      case TaskType::TASK_MX_RESTORE_DX: RestoreInputGradient(task, launch); break;
      case TaskType::TASK_MX_WRITE_WEIGHT_GRAD: WriteWeightGradient(task, launch); break;
      case TaskType::TASK_MX_BMM_REDUCE:
        MulticoreMx::ExecuteMxStreamKTask(task, input_list, launch); break;
      case TaskType::TASK_MX_QUANT:
      case TaskType::TASK_MX_SWIGLU_QUANT:
      case TaskType::TASK_MX_SWIGLU_GRAD_QUANT:
        MulticoreMx::ExecuteMxQuantTask(task, input_list, launch); break;
      case TaskType::TASK_SHMEM_PUT_MEM_SIGNAL:
      case TaskType::TASK_SHMEM_GET_MEM: {
        ExecuteExpertTransfer(task, task_id, owner_id, launch, recorder);
        break;
      }
#endif
      default: AscendC::Trap();
    }
  }

 private:
#ifndef __DAV_CUBE__
  __aicore__ inline void ExecuteExpertTransfer(const TaskDesc &task, TaskId task_id, uint32_t owner_id,
        const __gm__ MulticoreMx::MxLaunchDescriptor *launch, CycleTraceRecorder *recorder) {
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    if (task.task_type == TaskType::TASK_SHMEM_GET_MEM && UsesIndexedDispatch(launch)) {
      const auto route = MulticoreMoE::ResolveTransferRoute(task, input_list[TILING_IDX]);
      const auto slice = MulticoreMoE::ResolveTransfer(task, input_list, route);
      const bool replay = task.extra_value_0 == MulticoreMx::MX_INDEXED_INPUT_REPLAY;
      ExecuteIndexedGet(task, slice, launch, replay, {recorder, task_id, task.task_index, owner_id});
      return;
    }
#endif
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    const bool push_forward = MulticoreMx::IsForwardPush(launch->version);
    const bool push_backward = launch->version == MulticoreMx::MX_INDEXED_BACKWARD_PUSH_VERSION ||
        launch->version == MulticoreMx::MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION;
    if ((push_forward || push_backward) && task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL &&
        task.outputs[0].input_position != (push_forward ? MulticoreMx::MX_FORWARD_COMBINE_OUTPUT :
                                                               MulticoreMx::MX_BACKWARD_COMBINE_OUTPUT)) {
      MulticoreMx::RunIndexedPush(task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX],
                                 launch, worker_id_);
      return;
    }
#if defined(HMC_MX_INDEXED_FORWARD)
    if (push_forward && task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL &&
        (task.extra_value_0 & kWaveCombineFlag)) {
      ExecuteWaveCombine(task, launch);
      return;
    }
#endif
#endif
    MulticoreMoE::ExecuteTransfer<bfloat16_t>(task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX]);
  }

#if defined(HMC_MX_INDEXED_FORWARD)
  static constexpr uint32_t kWaveCombineFlag = 1U << 31;

  __aicore__ inline bool ValidCombineSlice(const MulticoreMoE::TransferSlice &slice) {
    return !slice.pull && slice.first % slice.hidden == 0 && slice.count % slice.hidden == 0 &&
           slice.source >= 0 && slice.destination >= 0 && slice.source % slice.hidden == 0 &&
           slice.destination % slice.hidden == 0;
  }

  __aicore__ inline bool ValidCombineWaves(const TaskDesc &task, uint32_t start, uint32_t count) {
    return count >= 2 && count <= MulticoreMx::MX_GMM_WAVE_MAX && start + count <= runtime_event_capacity &&
           MulticoreRuntime::GetShmemPairRole(task) == 0;
  }

  __aicore__ inline void ExecuteWaveCombine(const TaskDesc &task,
                                            const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    const uint32_t wave_count = (task.extra_value_0 >> 24) & 0xFU;
    const uint32_t down_wave_base = task.extra_value_0 & 0xFFFFFFU;
    if (!ValidCombineWaves(task, down_wave_base, wave_count)) {
      AscendC::Trap();
      return;
    }
    const auto route = MulticoreMoE::ResolveTransferRoute(task, input_list[TILING_IDX]);
    const auto slice = MulticoreMoE::ResolveTransfer(task, input_list, route);
    if (slice.count > 0) {
      if (!ValidCombineSlice(slice)) {
        AscendC::Trap();
        return;
      }
      const int64_t local_experts = route.experts / route.ep;
      const int64_t slot = (task.task_index / route.fragments) % local_experts;
      AscendC::GlobalTensor<int64_t> groups;
      groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(input_list[6]));
      groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
      const int64_t slot_begin = slot == 0 ? 0 : groups.GetValue(slot - 1);
      const int64_t slot_end = groups.GetValue(slot);
      const int64_t src_row_begin = (slice.source + static_cast<int64_t>(slice.first)) / slice.hidden;
      const int64_t src_row_end = src_row_begin + slice.count / slice.hidden;
      if (slot_end < slot_begin || src_row_begin < slot_begin || src_row_end > slot_end) {
        AscendC::Trap();
        return;
      }
      const uint64_t slot_rows = static_cast<uint64_t>(slot_end - slot_begin);
      for (uint32_t w = 0; w < wave_count; ++w) {
        uint64_t rel_b = 0, rel_e = 0;
        MulticoreMx::MxRowWaveSlice(slot_rows, w, wave_count, launch->cube_count, rel_b, rel_e);
        const int64_t wb = slot_begin + static_cast<int64_t>(rel_b);
        const int64_t we = slot_begin + static_cast<int64_t>(rel_e);
        const int64_t lo = src_row_begin > wb ? src_row_begin : wb;
        const int64_t hi = src_row_end < we ? src_row_end : we;
        if (lo >= hi) continue;
        // Wave 0 was already waited via task.dependent_event.
        if (w > 0) WaitForDependency(down_wave_base + w, 1);
        const uint64_t sub_first = slice.first + static_cast<uint64_t>(lo - src_row_begin) * slice.hidden;
        const int64_t sub_count = (hi - lo) * slice.hidden;
        auto dst = input_list[task.outputs[0].input_position] + (slice.destination + sub_first) * sizeof(bfloat16_t);
        auto src = input_list[task.inputs[1].input_position] + (slice.source + sub_first) * sizeof(bfloat16_t);
        MulticoreMoE::CompleteTokenPayload<bfloat16_t>(task, dst, src, sub_count, slice.peer, slice.engine, false);
        MulticoreMoE::TransferProbability(task, input_list, sub_first, sub_count, slice.source, slice.destination,
                                          slice.hidden, slice.peer, slice.engine, false);
      }
    }
    plane::signal(reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX]) + task.trigger_event,
                  1, plane::SignalOp::Add, slice.peer);
  }
#endif

  __aicore__ inline bool UsesIndexedDispatch(const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
#if defined(HMC_MX_INDEXED_FORWARD)
    return launch->version == MulticoreMx::MX_INDEXED_DISPATCH_VERSION ||
           launch->version == MulticoreMx::MX_INDEXED_MXFP8_DISPATCH_VERSION;
#elif defined(HMC_MX_INDEXED_BACKWARD)
    return launch->version == MulticoreMx::MX_INDEXED_BACKWARD_VERSION ||
           launch->version == MulticoreMx::MX_INDEXED_MXFP8_BACKWARD_VERSION;
#else
    return false;
#endif
  }

#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  __aicore__ inline void ExecuteIndexedGet(const TaskDesc &task, const MulticoreMoE::TransferSlice &slice,
                                          const __gm__ MulticoreMx::MxLaunchDescriptor *launch, bool replay,
                                          const MulticoreMx::DispatchIndexTrace &trace) {
#if defined(HMC_MX_INDEXED_FORWARD)
    MulticoreMx::RunIndexedDispatch(task, input_list, slice, launch, worker_id_, indices_prefetched_, trace);
#else
    MulticoreMx::RunIndexedBackwardGet(task, input_list, slice, launch, replay);
#endif
  }
#endif
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  __aicore__ inline void ProfileDeviceReady(const ReadyHandshakeMeta &meta, bool leader, bool profile,
                                           CycleTraceRecorder &recorder) {
    const uint64_t start = profile ? recorder.Now() : 0;
    WaitForDeviceReady(meta);
    if (profile) recorder.Record(leader ? 0x1000F : 0x10010, PROFILE_TASK_INVALID_ID, 0,
                                 PROFILE_DESC_INVALID_ID, start, recorder.Now());
  }
#endif
  __aicore__ inline void RestoreInputGradient(
      const TaskDesc &task, const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    if (task.extra_value_0 != EVENT_INVALID_ID) WaitForDependency(task.extra_value_0);
    MulticoreMx::RestoreTokenGradient(task, input_list, launch);
  }

  __aicore__ inline void WriteWeightGradient(
      const TaskDesc &task, const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    const auto target = task.outputs[0].input_position;
    if (launch->buffer_bytes[target] == 0) return;
    for (uint32_t offset = 1; offset < task.extra_value_1; ++offset) {
      WaitForDependency(task.extra_value_0 + offset);
    }
    const auto mask_slot = task.inputs[1].input_position;
    const uint32_t mask = *reinterpret_cast<__gm__ uint32_t *>(input_list[mask_slot]);
    auto destination = input_list[target];
    MulticoreMx::TransformGradient<float>(
        input_list[task.inputs[0].input_position], destination,
        (mask & task.task_split_value) ? destination : nullptr,
        static_cast<uint64_t>(task.task_index) * MulticoreMx::kGradChunk,
        launch->buffer_bytes[target] / sizeof(float),
        static_cast<uint64_t>(task.task_split_num) * MulticoreMx::kGradChunk);
  }
#endif

  using WaveState = MulticoreMx::TokenWaveState;
  using WaveStage = MulticoreMx::WaveStage;
  using TileEvent = MulticoreMx::TileEvent;
  using QuantInput = MulticoreMx::QuantInput;
  using FixRing = MulticoreMx::TokenWaveFixRing;
  using WavePacket = MulticoreMx::WavePacket;
  using WaveReadyCursor = MulticoreMx::WaveReadyCursor;
  using RowRange = MulticoreMx::RowRange;
  using TokenTile = MulticoreMx::TokenTile;
  static constexpr uint32_t kVectorReadyWindow = 24;
  static constexpr uint32_t kCubeReadyWindow = 12;
  static_assert(kVectorReadyWindow <= WaveReadyCursor::width && kCubeReadyWindow <= WaveReadyCursor::width);

  struct WaveSharedQueue {
    WorkerQueue queue;
    uint32_t tail_end{0};
    uint32_t depth{0};
    WaveReadyCursor early;

    __aicore__ inline uint32_t FirstEarly() const { return tail_end + early.head * queue.stride; }
    __aicore__ inline bool HasEarlyTask() const { return FirstEarly() < queue.end; }
  };

  __aicore__ inline WaveSharedQueue LoadWaveSharedQueue(uint32_t worker) {
    const auto queue = getWorkerQueue(runtimeConfigPtr, worker);
    const auto split = getQueueLayout(runtimeConfigPtr) >= SPLIT_WORKER_QUEUES
        ? getWorkerQueueField(runtimeConfigPtr, worker, 0) : queue.end;
    const uint32_t depth = getQueueLayout(runtimeConfigPtr) >= PRIORITY_WORKER_QUEUES
        ? getWorkerQueueField(runtimeConfigPtr, worker, 1) : 1;
    return {queue, split, depth, {}};
  }

  __aicore__ inline uint32_t ReadySharedEntry(const WaveSharedQueue &shared) {
    auto entry = shared.FirstEarly();
    for (uint32_t offset = 0; offset < shared.depth && entry < shared.queue.end;
         ++offset, entry += shared.queue.stride) {
      if (!shared.early.IsIssued(offset) && IsQueuedTaskReady(GetTaskIndex(entry))) return entry;
    }
    return UINT32_MAX;
  }

  __aicore__ inline void RunEarlySharedTask(WaveSharedQueue &shared, uint32_t entry, DeviceDiagnosticMode mode,
                                            CycleTraceRecorder &recorder, uint64_t idle_start = 0) {
    const auto id = GetTaskIndex(entry);
    if (idle_start != 0) {
      TaskDesc task;
      LoadTaskDescriptor(id, task);
      wave_trace_.Interval(id, task.task_index, idle_start, recorder.Stamp(), CYCLE_TRACE_READY_QUEUE_WAIT);
    }
    ExecuteTask<true>(id, mode, recorder);
    shared.early.Mark((entry - shared.FirstEarly()) / shared.queue.stride);
    shared.early.Advance();
  }

  __aicore__ inline void FinishWaveSharedQueue(WaveSharedQueue &shared, DeviceDiagnosticMode mode,
                                               CycleTraceRecorder &recorder, TaskId completed = UINT32_MAX) {
    while (shared.HasEarlyTask()) RunEarlySharedTask(shared, shared.FirstEarly(), mode, recorder);
    for (uint32_t entry = shared.queue.begin; entry < shared.tail_end; entry += shared.queue.stride) {
      const auto id = GetTaskIndex(entry);
      if (id != completed) ExecuteTask<true>(id, mode, recorder);
    }
  }

  __aicore__ inline const __gm__ MulticoreMx::MxLaunchDescriptor *Launch() const {
    return reinterpret_cast<const __gm__ MulticoreMx::MxLaunchDescriptor *>(input_list[TILING_IDX]);
  }

  __aicore__ static inline void CheckTaskOperands(const TaskDesc &task, uint32_t buffer_count) {
    if (!MulticoreMx::AreMxTaskOperandsValid(task, buffer_count)) AscendC::Trap();
  }

  template <uint32_t Inputs, uint32_t Outputs>
  __aicore__ inline void CheckWaveOperands(const TaskDesc &task) {
    if (task.num_inputs != Inputs || task.num_outputs != Outputs ||
        !MulticoreMx::AreMxOperandSlotsValid(task, wave_buffer_count_, Inputs, Outputs)) AscendC::Trap();
  }

  __aicore__ inline void LoadWaveGmmTask(uint32_t id, TaskDesc &task) {
    LoadTaskDescriptor(id, task);
    if (task.task_type != TaskType::TASK_MX_GMM) AscendC::Trap();
    CheckWaveOperands<4, 1>(task);
  }

  __aicore__ inline uint32_t WaveColumns(uint32_t first_task, uint32_t base_m) {
    const auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(input_list[TILING_IDX]);
    TaskDesc task;
    LoadWaveGmmTask(first_task, task);
    const auto slot = task.inputs[3].input_position;
    MulticoreMx::CheckMxRange(static_cast<uint64_t>(task.extra_value_0) * sizeof(MulticoreMx::MxGmmDescriptor),
                             sizeof(MulticoreMx::MxGmmDescriptor), launch->buffer_bytes[slot]);
    auto record = reinterpret_cast<__gm__ MulticoreMx::MxGmmDescriptor*>(
        input_list[slot]) + task.extra_value_0;
    if (record->base_m != base_m || record->base_n == 0 || record->n == 0) AscendC::Trap();
    return MulticoreMx::PartitionCount(record->n, record->base_n);
  }

  __aicore__ inline uint32_t WaveBlocks(WaveState &state, RowRange rows, uint32_t columns) {
    return MulticoreMx::PartitionCount(rows.end - rows.begin, state.plan.base_m) * columns;
  }

#ifdef __DAV_CUBE__
  enum class WaveSelection { Rows, Weights, All };

  __aicore__ inline bool WaveGroupReady(WaveState &state, WaveStage stage, uint32_t group) {
    if (stage == WaveStage::FIRST_GMM || stage == WaveStage::LAST_GMM) {
      const auto ready = stage == WaveStage::FIRST_GMM ? TileEvent::QUANT : TileEvent::ACTIVATION;
      return state.Read(group, ready) == core_num;
    }
    // The restore stage allocates one consecutive completion event per expert.
    const uint32_t restored = stage == WaveStage::DW2 ? wave_activation_event_ : wave_input_event_;
    if (restored != EVENT_INVALID_ID && !IsEventReady(restored + group)) return false;
    if (stage == WaveStage::DW2 && wave_dy_column_event_ != EVENT_INVALID_ID)
      return IsEventReady(wave_dy_column_event_ + group);
    const auto ready = stage == WaveStage::DW2 ? TileEvent::QUANT : TileEvent::ACTIVATION;
    const auto tiles = state.ExpertTiles(group);
    for (uint32_t tile = tiles.begin; tile < tiles.end; ++tile) {
      if (state.Read(tile, ready) != core_num) return false;
    }
    return true;
  }

  __aicore__ inline WavePacket FindWave(WaveState &state, WaveStage stage, WaveReadyCursor &cursor,
                                       uint32_t window) {
    const bool weight = stage == WaveStage::DW2 || stage == WaveStage::DW1;
    const uint32_t groups = weight ? state.experts : state.tiles;
    WavePacket packet{static_cast<uint32_t>(stage), {}, 0};
    const uint32_t maximum = weight ? 1 : MulticoreMx::MX_TOKEN_WAVE_GROUPS;
    const uint32_t limit = weight ? WaveReadyCursor::width : window;
    const uint32_t end = groups - cursor.head < limit ? groups - cursor.head : limit;
    for (uint32_t offset = 0; offset < end && packet.size < maximum; ++offset) {
      const uint32_t group = cursor.head + offset;
      if (!cursor.IsIssued(offset) && WaveGroupReady(state, stage, group)) {
        cursor.Mark(offset);
        packet.groups[packet.size++] = group;
      }
    }
    cursor.Advance();
    return packet;
  }

  __aicore__ inline bool PublishWave(WaveState &state, uint32_t &published, uint32_t &remaining,
                                    MulticoreMx::TokenWaveRowOrder &order, WaveReadyCursor (&cursors)[4],
                                    uint32_t window, WaveSelection selection) {
    WavePacket packet{0, {}, remaining == 0 ? UINT32_MAX : 0};
    if (remaining != 0) {
      const uint32_t start = selection == WaveSelection::Weights ? 2 : 0;
      const uint32_t end = selection != WaveSelection::Rows && state.plan.dw2_task != UINT32_MAX ? 4 : 2;
      const uint32_t preferred = order.FirstStage(cursors[0].head);
      for (uint32_t i = start; i < end; ++i) {
        const uint32_t stage = i < 2 ? (i ^ preferred) : i;
        packet = FindWave(state, static_cast<WaveStage>(stage), cursors[stage], window);
        if (packet.size != 0) break;
      }
      if (packet.size == 0) return false;
      remaining -= packet.size;
      if (packet.stage < 2) order.Submitted(packet.stage);
    }
    state.Publish(published++, packet);
    return true;
  }

  __aicore__ inline WavePacket ReadyLocalWeight(WaveState &state, const WaveReadyCursor (&done)[2]) {
    for (uint32_t i = 0; i < 2; ++i) {
      const uint32_t expert = done[i].head;
      const uint32_t stage = static_cast<uint32_t>(WaveStage::DW2) + i;
      if (expert < state.experts && WaveGroupReady(state, static_cast<WaveStage>(stage), expert))
        return {stage, {expert}, 1};
    }
    return {0, {}, 0};
  }

  __aicore__ inline void WaitForWaveOperands() {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
  }

  template <class Batch>
  __aicore__ inline uint32_t RunCubeTile(const MulticoreMx::MxGmmRowBinding &binding, const TokenTile &tile,
                                        uint32_t logical, Batch *batch) {
    auto r = binding.geometry;
    const auto rows = MulticoreMx::RowPartition(tile.rows, r.base_m, logical / binding.columns);
    r.m = rows.end - rows.begin;
    const uint32_t row_block = (rows.begin - tile.expert_start) / r.base_m;
    r.cube_index = MulticoreMx::WaveColumn(logical % binding.columns, row_block, binding.columns, core_num);
    const auto buffers = binding.Slice(tile.expert, rows.begin);
    if (batch != nullptr) {
      batch->Run(r, buffers);
    } else {
      // Keep every logical column participating in the general tail scheduler.
      r.cube_count = binding.columns;
      MulticoreMx::ExecuteMxGmm(r, buffers.x, buffers.w, buffers.x_scale, buffers.w_scale, buffers.y);
    }
    return r.cube_index;
  }

  template <class Batch>
  __aicore__ inline bool RunRowWave(WaveState &state, const MulticoreMx::MxGmmRowBinding &binding,
                                   const WavePacket &wave, const TokenTile *tiles, uint32_t first, FixRing &ring,
                                   uint32_t &start_lane, Batch *batch, uint64_t &idle_start, uint64_t ready_at) {
    bool active = false;
    for (uint32_t i = 0; i < wave.size; ++i) {
      const uint32_t group = wave.groups[i];
      const auto &tile = tiles[i];
      const uint32_t blocks = WaveBlocks(state, tile.rows, binding.columns);
      const uint32_t lane = (worker_id_ + core_num - start_lane) % core_num;
      for (uint32_t logical = lane; logical < blocks; logical += core_num) {
        const uint64_t start = wave_trace_.Sparse() ? 0 : wave_trace_.Start();
        const uint32_t column = RunCubeTile(binding, tile, logical, batch);
        if (wave_trace_.RecordsTasks()) {
          // Keep the graph template ID and record the logical N column separately.
          const uint32_t block = logical / binding.columns;
          const uint32_t id = first + tile.expert * core_num + column % core_num;
          wave_trace_.Recorder()->Record(MulticoreMx::CYCLE_TRACE_TILE_COLUMN_BLOCK, id, (group << 1) | block,
                                         column, start, wave_trace_.Recorder()->Now());
          if (idle_start != 0) {
            wave_trace_.Interval(id, group, idle_start, ready_at, MulticoreMx::CYCLE_TRACE_TILE_READY_WAIT);
            idle_start = 0;
          }
        }
        ring.Submit(group);
        active = true;
      }
      start_lane = (start_lane + blocks) % core_num;
    }
    return active;
  }

  __aicore__ inline bool BindWaveTiles(WaveState &state, const WavePacket &wave, TokenTile *tiles) {
    bool full_blocks = true;
    for (uint32_t i = 0; i < wave.size; ++i) {
      tiles[i] = state.Tile(wave.groups[i]);
      const auto rows = tiles[i].rows;
      full_blocks = full_blocks && (rows.end - rows.begin) % state.plan.base_m == 0;
    }
    return full_blocks;
  }

  template <class Batch>
  __aicore__ inline void PublishNextCubeWave(WaveState &state, WaveSharedQueue &shared, Batch &batch,
      bool allow_shared, uint32_t &published, uint32_t &remaining, MulticoreMx::TokenWaveRowOrder &order,
      WaveReadyCursor (&cursors)[4], DeviceDiagnosticMode mode, CycleTraceRecorder &recorder, uint64_t &idle_start) {
    for (uint32_t attempt = 0;; ++attempt) {
      const uint32_t window = attempt % 8 == 7 ? kVectorReadyWindow : kCubeReadyWindow;
      const bool try_shared = allow_shared && shared.HasEarlyTask();
      if (try_shared) {
        if (PublishWave(state, published, remaining, order, cursors, window, WaveSelection::Rows)) break;
        const auto id = ReadySharedEntry(shared);
        if (id != UINT32_MAX) {
          batch.Finish();
          RunEarlySharedTask(shared, id, mode, recorder, idle_start);
          idle_start = 0;
          continue;
        }
      }
      const auto selection = try_shared ? WaveSelection::Weights : WaveSelection::All;
      if (PublishWave(state, published, remaining, order, cursors, window, selection)) break;
      if (wave_trace_.RecordsTasks() && idle_start == 0) idle_start = CycleTraceRecorder::Stamp();
    }
  }

  template <bool Backward, class Batch>
  __aicore__ inline WavePacket WaitForCubeWaveOrShared(WaveState &state, WaveSharedQueue &shared, Batch &batch,
      bool allow_shared, uint32_t &ordinal, WaveReadyCursor (&local_weights)[2], DeviceDiagnosticMode mode,
      CycleTraceRecorder &recorder, uint64_t &idle_start) {
    WavePacket wave{};
    bool try_weight = Backward && (local_weights[0].head < state.experts || local_weights[1].head < state.experts);
    while (try_weight || (allow_shared && shared.HasEarlyTask())) {
      wave = state.ReadWave(ordinal, false);
      if (wave.size != 0) {
        ++ordinal;
        break;
      }
      const auto id = allow_shared ? ReadySharedEntry(shared) : UINT32_MAX;
      if (id != UINT32_MAX) {
        batch.Finish();
        RunEarlySharedTask(shared, id, mode, recorder, idle_start);
        idle_start = 0;
        continue;
      }
      if constexpr (Backward) {
        if (try_weight) wave = ReadyLocalWeight(state, local_weights);
        try_weight = false;
        if (wave.size != 0) break;
      }
      if (wave_trace_.RecordsTasks() && idle_start == 0) idle_start = CycleTraceRecorder::Stamp();
    }
    return wave;
  }

  template <class Batch>
  __aicore__ inline void ExecuteWaveWeight(WavePacket wave, uint32_t task_start, Batch &batch,
      WaveReadyCursor *local_weights, const __gm__ MulticoreMx::MxLaunchDescriptor *launch, uint64_t ready_at,
      uint64_t &idle_start) {
    auto &done = local_weights[wave.stage - static_cast<uint32_t>(WaveStage::DW2)];
    const uint32_t expert = wave.groups[0];
    // A locally executed slice is also present in the published stream.
    // Consume its packet without executing the slice or crediting it twice.
    if (expert < done.head || done.IsIssued(expert - done.head)) return;
    WaitForWaveOperands();
    batch.Finish();
    TaskDesc task;
    const uint32_t id = task_start + expert * core_num + worker_id_;
    LoadWaveGmmTask(id, task);
    const uint64_t start = wave_trace_.Start();
    MulticoreMx::ExecuteMxGmmTask(task, input_list, launch);
    if (!wave_trace_.Sparse()) wave_trace_.FinishTask(id, task.task_index, start);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (task.trigger_event != EVENT_INVALID_ID) TriggerEvent(task.trigger_event);
    done.Mark(expert - done.head);
    done.Advance();
    if (wave_trace_.Sparse())
      wave_trace_.Recorder()->RecordSparse(MulticoreMx::CYCLE_TRACE_EXPERT_TASK_COMPLETE, id, task.task_index,
                                           task.profile_owner_id, start, CycleTraceRecorder::Stamp());
    if (idle_start != 0) {
      wave_trace_.Interval(id, task.task_index, idle_start, ready_at, CYCLE_TRACE_READY_QUEUE_WAIT);
      idle_start = 0;
    }
  }

  template <class Batch>
  __aicore__ inline void ExecuteWaveRows(WaveState &state, WavePacket wave, uint32_t wave_id,
      uint32_t task_start, const MulticoreMx::MxGmmRowBinding &binding, FixRing &ring, Batch &batch,
      uint32_t &start_lane, uint64_t &idle_start, uint64_t ready_at) {
    // Order the operand loads after this lane observes the wave's readiness.
    WaitForWaveOperands();
    const uint64_t wave_start = wave_trace_.Sparse() ? CycleTraceRecorder::Stamp() : 0;
    uint64_t wave_end = 0;
    bool active;
    TokenTile tiles[MulticoreMx::MX_TOKEN_WAVE_GROUPS];
    if (BindWaveTiles(state, wave, tiles)) {
      batch.BeginWave(wave.stage);
      active = RunRowWave(state, binding, wave, tiles, task_start, ring, start_lane, &batch,
                          idle_start, ready_at);
    } else {
      batch.Finish();
      active = RunRowWave<Batch>(state, binding, wave, tiles, task_start, ring, start_lane, nullptr,
                                 idle_start, ready_at);
    }
    if (wave_trace_.Sparse()) wave_end = CycleTraceRecorder::Stamp();
    if (active && wave_trace_.Sparse())
      wave_trace_.Recorder()->RecordSparse(MulticoreMx::CYCLE_TRACE_WAVE_SUBMIT, task_start, wave_id, wave.size,
                                           wave_start, wave_end);
  }

  template <bool Backward>
  __aicore__ inline void InitWaveCubeOrder(WaveState &state, MulticoreMx::TokenWaveRowOrder &order) {
    if constexpr (Backward) {
      wave_activation_event_ = WaveTaskEvent(state.plan.restore_activation_task);
      wave_input_event_ = WaveTaskEvent(state.plan.restore_input_quant);
      if (wave_quantized_dy_) wave_dy_column_event_ = WaveTaskEvent(state.plan.quant_task);
    } else if (worker_id_ == 0 && state.experts > 1) {
      // Build an Up lead when data is available. At the tail, release ready
      // Down work before taking more Up work from the final nonempty expert.
      order.warmup = 2;
      for (uint32_t expert = state.experts; expert != 0; --expert) {
        const auto tiles = state.ExpertTiles(expert - 1);
        if (tiles.begin == tiles.end) continue;
        order.tail_begin = tiles.begin;
        break;
      }
    }
  }

  __aicore__ inline WavePacket WaitForPublishedWave(WaveState &state, uint32_t &ordinal, uint64_t &idle_start) {
    if (wave_trace_.RecordsTasks() && idle_start == 0 && !state.WavePublished(ordinal)) {
      idle_start = CycleTraceRecorder::Stamp();
    }
    return state.ReadWave(ordinal++);
  }

  template <bool Backward>
  __aicore__ inline void RunWaveCube(WaveState &state, const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                     uint32_t group_slot, WaveSharedQueue &shared, DeviceDiagnosticMode mode,
                                     CycleTraceRecorder &recorder) {
    using LayoutB = AscendC::Std::conditional_t<Backward, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using Batch = MulticoreMx::MxGmmWaveBatch<LayoutB>;
    const uint32_t tasks[] = {state.plan.first_gmm_task, state.plan.last_gmm_task,
                              state.plan.dw2_task, state.plan.dw1_task};
    const auto layout = Backward ? MulticoreMx::MxLayout::NT : MulticoreMx::MxLayout::NN;
    const uint32_t rows = state.ExpertRows(state.experts - 1).end;
    MulticoreMx::MxGmmRowBinding bindings[2];
    for (uint32_t stage = 0; stage < 2; ++stage) {
      TaskDesc task;
      LoadWaveGmmTask(tasks[stage], task);
      bindings[stage] = MulticoreMx::BindMxGmmRows(task, input_list, launch, group_slot,
                                                  state.plan.base_m, rows, state.experts, layout);
    }
    FixRing first_ring(state, WaveStage::FIRST_GMM, worker_id_);
    FixRing last_ring(state, WaveStage::LAST_GMM, worker_id_);
    MulticoreMx::TokenWaveRowOrder order;
    InitWaveCubeOrder<Backward>(state, order);
    uint32_t remaining = 2 * state.tiles + (tasks[2] == UINT32_MAX ? 0 : 2 * state.experts);
    WaveReadyCursor cursors[4]{};
    WaveReadyCursor local_weights[2]{};
    uint32_t published = 0;
    uint32_t start_lane = 0;
    uint64_t idle_start = 0;
    Batch batch;
    for (uint32_t ordinal = 0;;) {
      const uint32_t wave_id = ordinal;
      const bool allow_shared = Backward || ordinal != 0 || shared.depth > 1;
      WavePacket wave{};
      if (worker_id_ == 0 && ordinal == published) {
        PublishNextCubeWave(state, shared, batch, allow_shared, published, remaining, order, cursors,
                            mode, recorder, idle_start);
      } else if (worker_id_ != 0) {
        wave = WaitForCubeWaveOrShared<Backward>(state, shared, batch, allow_shared, ordinal, local_weights,
                                                  mode, recorder, idle_start);
      }
      if (wave.size == 0) wave = WaitForPublishedWave(state, ordinal, idle_start);
      if (wave.size == UINT32_MAX) break;
      const uint64_t ready_at = idle_start != 0 ? CycleTraceRecorder::Stamp() : 0;
      // Make the next packet, including termination, visible before AIC0 computes.
      if (worker_id_ == 0)
        PublishWave(state, published, remaining, order, cursors, kCubeReadyWindow, WaveSelection::Rows);
      const uint32_t stage = wave.stage;
      if constexpr (Backward) {
        if (stage >= 2) {
          ExecuteWaveWeight(wave, tasks[stage], batch, local_weights, launch, ready_at, idle_start);
          continue;
        }
      }
      ExecuteWaveRows(state, wave, wave_id, tasks[stage], bindings[stage],
                      stage == 0 ? first_ring : last_ring, batch, start_lane, idle_start, ready_at);
    }
    batch.Finish();
    AscendC::PipeBarrier<PIPE_ALL>();
    first_ring.Finish();
    last_ring.Finish();
  }
#else
  __aicore__ inline bool TryQuantize(WaveState &state, WaveReadyCursor &cursor, QuantInput input,
                                    uint64_t &idle_start, uint32_t restored = EVENT_INVALID_ID) {
    const uint32_t remaining = state.tiles - cursor.head;
    const uint32_t width = remaining < kVectorReadyWindow ? remaining : kVectorReadyWindow;
    if (width == 0) return false;
    const uint32_t ready = state.ReadyQuantInputs(cursor.head, width, input) & ~cursor.issued;
    if (ready == 0) return false;
    const uint32_t offset = __builtin_ctz(ready);
    const uint32_t id = cursor.head + offset;
    const auto tile = state.Tile(id);
    // Every math lane restores in expert order, so the completed experts form a prefix.
    if (restored != EVENT_INVALID_ID && !IsEventReady(restored + tile.expert)) return false;
    const uint64_t ready_at = idle_start != 0 ? CycleTraceRecorder::Stamp() : 0;
    const bool activation = input == QuantInput::FIRST_GMM;
    const uint32_t task = activation ? state.plan.activation_task : state.plan.quant_task;
    QuantizeWave(state, task, id, tile, activation ? TileEvent::ACTIVATION : TileEvent::QUANT,
                 idle_start, ready_at);
    idle_start = 0;
    cursor.Mark(offset);
    cursor.Advance();
    return true;
  }

  __aicore__ inline void QuantizeWave(WaveState &state, uint32_t first, uint32_t id, TokenTile tile,
                                     TileEvent done, uint64_t idle_start, uint64_t ready_at) {
    TaskDesc task;
    const uint32_t task_id = first + tile.expert * core_num + worker_id_ / 2;
    LoadTaskDescriptor(task_id, task);
    const bool grad = done == TileEvent::ACTIVATION && state.plan.dw2_task != UINT32_MAX;
    const auto type = done == TileEvent::QUANT ? TaskType::TASK_MX_QUANT :
        (grad ? TaskType::TASK_MX_SWIGLU_GRAD_QUANT : TaskType::TASK_MX_SWIGLU_QUANT);
    if (task.task_type != type) AscendC::Trap();
    if (grad) CheckWaveOperands<4, 4>(task);
    else CheckWaveOperands<3, 4>(task);
    if (idle_start != 0) {
      wave_trace_.Interval(task_id, id, idle_start, ready_at, MulticoreMx::CYCLE_TRACE_TILE_READY_WAIT);
    }
    const uint64_t start = wave_trace_.Start();
    MulticoreMx::ExecuteMxQuantTask(task, input_list, Launch(), tile.rows.begin - tile.expert_start,
                                   tile.rows.end - tile.rows.begin);
    wave_trace_.FinishTask(task_id, id, start, MulticoreMx::CYCLE_TRACE_TILE_QUANT);
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint64_t trigger_start = wave_trace_.RecordsTasks() ? CycleTraceRecorder::Stamp() : 0;
    state.Credit(id, done);
    if (trigger_start != 0) wave_trace_.FinishTask(task_id, id, trigger_start, MulticoreMx::CYCLE_TRACE_TILE_TRIGGER);
  }

  __aicore__ inline void ReleaseDispatchTile(WaveState &state, uint32_t tile) {
    if (state.plan.quant_task == UINT32_MAX || wave_quantized_dy_) state.Credit(tile, TileEvent::QUANT, core_num);
    else state.MarkQuantInputReady(tile, QuantInput::DISPATCH);
  }

  __aicore__ inline void PollPushRows(WaveState &state, __gm__ int32_t *credits,
                                      WaveReadyCursor &received) {
    const uint32_t remaining = state.tiles - received.head;
    const uint32_t width = remaining < kVectorReadyWindow ? remaining : kVectorReadyWindow;
    for (uint32_t offset = 0; offset < width; ++offset) {
      if (received.IsIssued(offset)) continue;
      const uint32_t id = received.head + offset;
      const auto rows = state.Tile(id).rows;
      if (AscendC::ReadGmByPassDCache(credits + id) != rows.end - rows.begin) continue;
      ReleaseDispatchTile(state, id);
      received.Mark(offset);
    }
    received.Advance();
  }

  __aicore__ inline uint32_t SelectWaveRestore(const WaveState &state, bool pair_dy_columns,
       uint32_t activation_input, uint32_t dispatch_event, uint32_t input_ready,
       uint32_t &activation_expert, uint32_t &dy_expert, uint32_t &input_expert) {
    uint32_t restore = UINT32_MAX;
    if (activation_expert < state.experts &&
        (activation_input == EVENT_INVALID_ID || IsEventReady(activation_input + activation_expert))) {
      restore = state.plan.restore_activation_task + activation_expert++ * core_num;
    } else if (!pair_dy_columns && dy_expert < state.experts && IsEventReady(dispatch_event + dy_expert)) {
      restore = state.plan.quant_task + dy_expert++ * core_num;
    } else if (input_expert < state.experts && IsEventReady(input_ready + input_expert)) {
      restore = state.plan.restore_input_quant + input_expert++ * core_num;
    }
    return restore;
  }

  __aicore__ inline void PublishReceivedColumns(WaveState &state, __gm__ int32_t *push_credits,
        WaveReadyCursor &received, uint32_t &received_experts, uint32_t dispatch_event) {
    if (push_credits != nullptr) {
      if (received.head < state.tiles) PollPushRows(state, push_credits, received);
      if (dispatch_event != EVENT_INVALID_ID) {
        while (received_experts < state.experts && state.ExpertTiles(received_experts).end <= received.head)
          TriggerEvent(dispatch_event + received_experts++);
      }
    }
  }

  __aicore__ inline uint32_t WaveInputReplayDependency(WaveState &state, uint32_t input_expert) {
    uint32_t input_ready = EVENT_INVALID_ID;
    if (input_expert < state.experts) {
      TaskDesc task;
      LoadTaskDescriptor(state.plan.restore_input_quant, task);
      input_ready = task.dependent_event;
    }
    return input_ready;
  }

  __aicore__ inline void ScheduleWaveSharedMath(WaveSharedQueue &shared, DeviceDiagnosticMode mode,
        CycleTraceRecorder &recorder, uint64_t &idle_start) {
    const auto shared_task = ReadySharedEntry(shared);
    if (shared_task != UINT32_MAX) {
      RunEarlySharedTask(shared, shared_task, mode, recorder, idle_start);
      idle_start = 0;
      return;
    }
    if (wave_trace_.RecordsTasks() && idle_start == 0) idle_start = CycleTraceRecorder::Stamp();
  }

  __aicore__ inline void RunWaveMath(WaveState &state, FixRing &ring, WaveSharedQueue &shared,
                                    __gm__ int32_t *push_credits, DeviceDiagnosticMode mode,
                                    CycleTraceRecorder &recorder) {
    WaveReadyCursor quant;
    if (state.plan.quant_task == UINT32_MAX || wave_quantized_dy_) quant.head = state.tiles;
    WaveReadyCursor received;
    uint32_t received_experts = 0;
    WaveReadyCursor activation;
    uint64_t idle_start = 0;
    uint32_t activation_expert = state.plan.restore_activation_task == UINT32_MAX ? state.experts : 0;
    const bool pair_dy_columns = wave_quantized_dy_ && activation_expert < state.experts;
    uint32_t input_expert = state.plan.restore_input_quant == UINT32_MAX ? state.experts : 0;
    uint32_t dy_expert = wave_quantized_dy_ ? 0 : state.experts;
    const uint32_t activation_input = WaveTaskDependency(state.plan.restore_activation_task);
    const uint32_t dispatch_event = WaveDispatchEvent(state);
    const uint32_t restored = activation_input == EVENT_INVALID_ID ? EVENT_INVALID_ID :
                              WaveTaskEvent(state.plan.restore_activation_task);
    const uint32_t input_ready = WaveInputReplayDependency(state, input_expert);
    while (quant.head < state.tiles || activation.head < state.tiles ||
           activation_expert < state.experts || input_expert < state.experts || dy_expert < state.experts) {
      ring.Poll();
      PublishReceivedColumns(state, push_credits, received, received_experts, dispatch_event);
      uint32_t restore = UINT32_MAX;
      // Once activation is restored locally, prioritize its ready dY columns
      // over later gradient Tiles to finish the whole-expert dW2 input.
      if (pair_dy_columns && dy_expert < activation_expert && IsEventReady(dispatch_event + dy_expert)) {
        restore = state.plan.quant_task + dy_expert++ * core_num;
      } else {
        if (TryQuantize(state, activation, QuantInput::FIRST_GMM, idle_start, restored) ||
            TryQuantize(state, quant, QuantInput::DISPATCH, idle_start)) continue;
        restore = SelectWaveRestore(state, pair_dy_columns, activation_input, dispatch_event, input_ready,
                                    activation_expert, dy_expert, input_expert);
      }
      if (restore != UINT32_MAX) {
        ExecuteTask<true>(restore + worker_id_ / 2, mode, recorder);
        idle_start = 0;
        continue;
      }
      ScheduleWaveSharedMath(shared, mode, recorder, idle_start);
    }
  }

  __aicore__ inline RowRange LocalTransferRows(const MulticoreMoE::TransferSlice &slice, RowRange expert) {
    const int64_t offset = slice.pull ? slice.destination : slice.source;
    const uint64_t start = static_cast<uint64_t>(offset) + slice.first;
    const uint64_t begin = start / slice.hidden;
    const uint64_t end = begin + slice.count / slice.hidden;
    if (offset < 0 || start % slice.hidden != 0 || slice.count % slice.hidden != 0 ||
        begin < expert.begin || end > expert.end) AscendC::Trap();
    return {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
  }

  __aicore__ inline void CreditWavePullRows(WaveState &state, uint32_t id, uint32_t task_index, RowRange rows,
        RowRange payload, uint32_t first, MulticoreMx::PartitionRange overlap) {
    if (overlap.begin < overlap.end) {
      const uint64_t trigger_start = wave_trace_.RecordsTasks() ? CycleTraceRecorder::Stamp() : 0;
      for (uint32_t slot = overlap.begin; slot < overlap.end; ++slot) {
        const auto tile = MulticoreMx::RowPartition(rows, state.plan.compute_rows, slot);
        const uint32_t tile_id = first + slot;
        const uint32_t count = MulticoreMx::IntersectingRows(tile, payload);
        if (state.Credit(tile_id, TileEvent::GET_ROWS, count) + count == tile.end - tile.begin)
          ReleaseDispatchTile(state, tile_id);
      }
      if (trigger_start != 0) wave_trace_.FinishTask(id, task_index, trigger_start, PROFILE_DESC_TRIGGER_EVENT);
    }
  }

  __aicore__ inline void RunWaveTransfer(WaveState &state, FixRing &ring, uint32_t id, const TaskDesc &task,
                                        const MulticoreMoE::TransferSlice &slice,
                                        uint32_t columns, bool replay = false) {
    using MulticoreMx::IntersectingPartitions;
    using MulticoreMx::RowPartition;
    RowRange rows{};
    RowRange payload{};
    uint32_t first = 0;
    MulticoreMx::PartitionRange overlap{};
    if (slice.count > 0 && !replay) {
      const auto expert = task.inputs[0].base_ptr_offset % state.experts;
      rows = state.ExpertRows(expert);
      first = state.ExpertTiles(expert).begin;
      payload = LocalTransferRows(slice, rows);
      overlap = IntersectingPartitions(rows, state.plan.compute_rows, payload);
    }
    if (!slice.pull && overlap.begin < overlap.end) {
      const uint64_t wait_start = wave_trace_.RecordsTasks() ? CycleTraceRecorder::Stamp() : 0;
      for (uint32_t slot = overlap.begin; slot < overlap.end; ++slot) {
        const auto blocks = WaveBlocks(state, RowPartition(rows, state.plan.compute_rows, slot), columns);
        while (state.Read(first + slot, TileEvent::LAST_GMM) < blocks) ring.Poll();
      }
      if (wait_start != 0) wave_trace_.FinishTask(id, task.task_index, wait_start, PROFILE_DESC_WAIT_DEPENDENCY);
    }
    const uint64_t start = wave_trace_.Start();
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    if (slice.pull && UsesIndexedDispatch(Launch())) {
      const auto owner = wave_trace_.Recorder() ? getTaskProfileOwnerId(runtimeConfigPtr, id) : 0;
      ExecuteIndexedGet(task, slice, Launch(), replay, {wave_trace_.Recorder(), id, task.task_index, owner});
    } else {
#endif
      MulticoreMoE::ExecuteTransfer<bfloat16_t>(task, input_list, slice, input_list[EVENT_IDX]);
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    }
#endif
    if (!wave_trace_.Sparse() || slice.count > 0) wave_trace_.FinishTask(id, task.task_index, start);
    if (slice.pull) CreditWavePullRows(state, id, task.task_index, rows, payload, first, overlap);
  }

  __aicore__ inline void PollDispatchFix(FixRing &ring) {
    for (uint32_t i = 0; i < MulticoreMx::MX_TOKEN_WAVE_FIX_SLOTS && ring.Poll(); ++i) {}
  }

  __aicore__ inline void CheckWaveTransfer(const TaskDesc &task, TaskType type) {
    const bool scalar = GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS;
    if (task.task_type != type || task.num_inputs != 4 || task.num_outputs != (scalar ? 2 : 1) ||
        (scalar && task.outputs[1].input_position >= wave_buffer_count_)) AscendC::Trap();
  }

  __aicore__ inline void RunDispatchFragment(WaveState &state, FixRing &ring, uint32_t route_index,
                                             uint32_t fragment, uint32_t elements, bool replay, bool &wait_readers) {
    const auto launch = Launch();
    const auto first = replay ? state.plan.restore_input_dispatch : state.plan.dispatch_task;
    const uint32_t id = first + route_index * state.plan.dispatch_fragments + fragment;
    TaskDesc task;
    LoadTaskDescriptor(id, task);
    CheckWaveTransfer(task, TaskType::TASK_SHMEM_GET_MEM);
    const MulticoreMoE::TransferRoute route{launch->ep, launch->experts, launch->hidden,
        state.plan.dispatch_fragments, static_cast<int32_t>(route_index / state.experts)};
    const auto slice = MulticoreMoE::ResolveTransferSlice<true>(task, input_list, route, elements, wave_buffer_count_);
    PollDispatchFix(ring);
    if (wait_readers) {
      // Retire dY readers only on a lane that writes this expert's receive rows.
      const auto tiles = state.ExpertTiles(route_index % state.experts);
      for (uint32_t tile = tiles.begin; tile < tiles.end; ++tile) {
        while (state.Read(tile, TileEvent::QUANT) != core_num) ring.Poll();
      }
      wait_readers = false;
    }
    RunWaveTransfer(state, ring, id, task, slice, 0, replay);
  }

  __aicore__ inline MulticoreMx::WaveDispatchCursor StartDispatchRoute(
      const WaveState &state, const __gm__ MulticoreMx::WaveDispatchRoute &route,
      const __gm__ int32_t *sizes, uint32_t route_count, uint64_t extent) {
    if (route.route >= route_count || route.first_fragment >= state.plan.dispatch_fragments || route.step == 0)
      AscendC::Trap();
    const int32_t elements = sizes[route.route];
    if (elements < 0) AscendC::Trap();
    const uint32_t limit = elements / extent + (elements % extent != 0);
    if (limit > state.plan.dispatch_fragments) AscendC::Trap();
    return {route.first_fragment < limit ? route.first_fragment : UINT32_MAX, limit, static_cast<uint32_t>(elements)};
  }

  __aicore__ inline void RunSingleDispatchRoute(WaveState &state, FixRing &ring,
      const __gm__ MulticoreMx::WaveDispatchRoute &route, const MulticoreMx::WaveDispatchCursor &cursor,
      bool replay, bool wait_readers) {
    const uint32_t route_index = route.route;
    const uint32_t step = route.step;
    for (uint32_t fragment = cursor.next_fragment; fragment < cursor.limit;) {
      RunDispatchFragment(state, ring, route_index, fragment, cursor.elements, replay, wait_readers);
      if (step >= cursor.limit - fragment) break;
      fragment += step;
    }
  }

  // Keep both GET passes in one compiled path.
  __aicore__ __attribute__((noinline)) void RunWaveDispatch(
      WaveState &state, FixRing &ring, const __gm__ uint32_t *worker_plan,
      const __gm__ MulticoreMx::WaveDispatchRoute *routes, uint32_t completion_event, bool replay) {
    const auto launch = Launch();
    const auto sizes = reinterpret_cast<const __gm__ int32_t *>(input_list[state.plan.dispatch_size_slot]);
    const uint64_t extent = static_cast<uint64_t>(state.plan.dispatch_split) * launch->hidden;
    const uint32_t route_count = launch->experts;
    const uint32_t capacity = MulticoreMx::WaveDispatchCursorCount(launch->ep, core_num);
    auto cursors = state.DispatchCursors(worker_id_ / 2);
    uint32_t begin = worker_plan[1];
    for (uint32_t expert = 0; expert < state.experts; ++expert) {
      const uint32_t end = worker_plan[expert + 2];
      if (end < begin || end > state.plan.dispatch_routes || end - begin > capacity) AscendC::Trap();
      if (begin == end) {
        if (completion_event != EVENT_INVALID_ID) TriggerEvent(completion_event + expert);
        continue;
      }
      bool wait_readers = replay && !wave_quantized_dy_ && !Launch()->replay_slot;
      PollDispatchFix(ring);
      if (end - begin == 1) {
        const auto cursor = StartDispatchRoute(state, routes[begin], sizes, route_count, extent);
        RunSingleDispatchRoute(state, ring, routes[begin], cursor, replay, wait_readers);
      } else {
        uint32_t next = UINT32_MAX;
        for (uint32_t i = begin; i < end; ++i) {
          const auto route = StartDispatchRoute(state, routes[i], sizes, route_count, extent);
          auto cursor = cursors + (i - begin);
          cursor->elements = route.elements;
          cursor->limit = route.limit;
          cursor->next_fragment = route.next_fragment;
          if (route.next_fragment < next) next = route.next_fragment;
        }
        while (next != UINT32_MAX) {
          const uint32_t fragment = next;
          next = UINT32_MAX;
          // Routes are in rotated peer order within a fragment. Exhausted routes have no next fragment.
          for (uint32_t i = begin; i < end; ++i) {
            auto cursor = cursors + (i - begin);
            uint32_t pending = cursor->next_fragment;
            if (pending == fragment) {
              RunDispatchFragment(state, ring, routes[i].route, fragment, cursor->elements, replay, wait_readers);
              const uint32_t step = routes[i].step;
              pending = step < cursor->limit - fragment ? fragment + step : UINT32_MAX;
              cursor->next_fragment = pending;
            }
            if (pending < next) next = pending;
          }
        }
      }
      if (completion_event != EVENT_INVALID_ID) TriggerEvent(completion_event + expert);
      begin = end;
    }
  }

#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  __aicore__ __attribute__((noinline)) void RunWavePush(const WaveState &state, FixRing &ring,
                                                       const WorkerQueue &queue, uint32_t end,
                                                       __gm__ int32_t *credits, bool replay) {
    const auto launch = Launch();
    const auto shift = replay ? state.plan.restore_input_dispatch - state.plan.dispatch_task : 0;
    for (uint32_t entry = queue.begin; entry < end; entry += queue.stride) {
      const uint32_t id = GetTaskIndex(entry) + shift;
      TaskDesc task;
      LoadTaskDescriptor(id, task);
      CheckWaveTransfer(task, TaskType::TASK_SHMEM_PUT_MEM_SIGNAL);
      PollDispatchFix(ring);
      const uint64_t start = wave_trace_.Start();
      const bool moved = MulticoreMx::RunIndexedPush(
          task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], launch, worker_id_,
          {credits, state.plan.compute_rows});
      if (moved) wave_trace_.FinishTask(id, task.task_index, start);
    }
  }
#endif

  __aicore__ inline void DrainWaveCommunication(FixRing &ring, uint32_t id, uint32_t task_index) {
    if (!IsQueuedTaskReady(id)) {
      const uint64_t wait_start = wave_trace_.RecordsTasks() ? CycleTraceRecorder::Stamp() : 0;
      do {
        ring.Poll();
      } while (!IsQueuedTaskReady(id));
      if (wait_start != 0) wave_trace_.FinishTask(id, task_index, wait_start, PROFILE_DESC_WAIT_DEPENDENCY);
    }
  }

  __aicore__ inline uint32_t RunWaveCommunication(WaveState &state, FixRing &ring, uint32_t columns,
                                                 const __gm__ uint32_t *dispatch_table,
                                                 __gm__ int32_t *push_credits) {
    const auto queue = getWorkerQueue(runtimeConfigPtr, core_num + worker_id_);
    const auto worker_plan = dispatch_table + (worker_id_ / 2) * (state.experts + 2);
    const uint32_t dispatch_end = worker_plan[0];
    if (dispatch_end < queue.begin || dispatch_end > queue.end) AscendC::Trap();
    const auto routes = reinterpret_cast<const __gm__ MulticoreMx::WaveDispatchRoute *>(
        dispatch_table + MulticoreMx::WaveDispatchQueueWords(state.experts, core_num));
    const uint32_t replay_event = WaveTaskEvent(state.plan.restore_input_dispatch);
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    if (push_credits != nullptr) {
      RunWavePush(state, ring, queue, dispatch_end, push_credits, false);
      if (replay_event != EVENT_INVALID_ID) {
        if (Launch()->replay_ready) WaitForDependency(Launch()->replay_ready);
        RunWavePush(state, ring, queue, dispatch_end, push_credits, true);
      }
    } else {
#endif
      RunWaveDispatch(state, ring, worker_plan, routes, WaveDispatchEvent(state), false);
      if (replay_event != EVENT_INVALID_ID) RunWaveDispatch(state, ring, worker_plan, routes, replay_event, true);
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
    }
#endif
    PollDispatchFix(ring);
    uint32_t released_expert = UINT32_MAX;
    for (uint32_t entry = dispatch_end; entry < queue.end; entry += queue.stride) {
      ring.Poll();
      const auto id = GetTaskIndex(entry);
      TaskDesc task;
      LoadTaskDescriptor(id, task);
      if (task.task_type == TaskType::TASK_TERMINATE) {
        DrainWaveCommunication(ring, id, task.task_index);
      } else {
        if (task.task_type == TaskType::TASK_MX_WRITE_WEIGHT_GRAD) return entry;
        CheckWaveTransfer(task, TaskType::TASK_SHMEM_PUT_MEM_SIGNAL);
        const auto route = MulticoreMoE::ResolveTransferRoute(task, input_list[TILING_IDX]);
        const auto slice = MulticoreMoE::ResolveTransfer<true>(task, input_list, route, wave_buffer_count_);
        // Only the ordinary replay source aliases the remote Combine destination.
        if (push_credits == nullptr && replay_event != EVENT_INVALID_ID &&
            slice.count > 0 && !UsesIndexedDispatch(Launch())) {
          const auto expert = task.inputs[0].base_ptr_offset % state.experts;
          if (expert != released_expert) {
            while (!IsEventReady(replay_event + expert)) ring.Poll();
            released_expert = expert;
          }
        }
        RunWaveTransfer(state, ring, id, task, slice, columns);
      }
    }
    return queue.end;
  }

  __aicore__ inline __gm__ int32_t *PushRowCredits(const WaveState &state) {
    const auto launch = Launch();
    if (!MulticoreMx::IsIndexedPush(launch->version)) return nullptr;
    // Invocation generations precede the per-call receive counters in symmetric storage.
    const uint64_t generations = launch->ep > 1 ? 2 * (launch->ep + 1) * DATA_CACHE_LINE_SIZE : 0;
    const uint64_t offset = runtime_event_capacity * sizeof(int32_t) + generations;
    if (offset + state.plan.tile_capacity * sizeof(int32_t) > launch->event_bytes) AscendC::Trap();
    return reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX] + offset);
  }

  __aicore__ inline TaskId RestoreDxBeforeWaveDrain(WaveSharedQueue &shared, FixRing &ring,
                                                       DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    for (uint32_t entry = shared.queue.begin; entry < shared.tail_end; entry += shared.queue.stride) {
      const auto id = GetTaskIndex(entry);
      if (getTaskType(runtimeConfigPtr, id) != TaskType::TASK_MX_RESTORE_DX) continue;
      // Keep polling FIX while the ordinary Combine and SharedDx dependencies become ready.
      while (!ring.Finished()) {
        if (IsQueuedTaskReady(id)) {
          ExecuteTask<true>(id, mode, recorder);
          return id;
        }
        ring.Poll();
        if (shared.depth > 1) {
          const auto ready = ReadySharedEntry(shared);
          if (ready != UINT32_MAX) RunEarlySharedTask(shared, ready, mode, recorder);
        }
      }
      break;
    }
    return UINT32_MAX;
  }

  template <bool Backward>
  __aicore__ inline void RunWaveVector(WaveState &state, const __gm__ uint32_t *dispatch_table,
                                     const ReadyHandshakeMeta &handshake, DeviceDiagnosticMode mode,
                                     CycleTraceRecorder &recorder) {
    const bool math = (worker_id_ % 2) == 0;
    const uint32_t columns = WaveColumns(math ? state.plan.first_gmm_task : state.plan.last_gmm_task,
                                         state.plan.base_m);
    FixRing ring(state, math ? WaveStage::FIRST_GMM : WaveStage::LAST_GMM, worker_id_ / 2,
                 wave_trace_.Recorder(), columns, wave_trace_.Sparse());
    const auto push_credits = PushRowCredits(state);
    const uint32_t worker = core_num + worker_id_;
    if (!math) {
      const auto first = RunWaveCommunication(state, ring, columns, dispatch_table, push_credits);
      ring.Drain();
      if (pull_protocol_) CompleteDeviceReads(handshake);
      const auto queue = getWorkerQueue(runtimeConfigPtr, worker);
      for (uint32_t entry = first; entry < queue.end; entry += queue.stride)
        ExecuteTask<true>(GetTaskIndex(entry), mode, recorder);
      return;
    }
    auto shared = LoadWaveSharedQueue(worker);
    RunWaveMath(state, ring, shared, worker_id_ == 0 ? push_credits : nullptr, mode, recorder);
    auto &tail = shared.queue;
    // The first shared quantization uses local data and can run before the ring closes.
    if (shared.tail_end == tail.end && tail.begin < tail.end) {
      const auto id = GetTaskIndex(tail.begin);
      if (!Backward || getTaskType(runtimeConfigPtr, id) != TaskType::TASK_MX_RESTORE_DX) {
        ExecuteTask<true>(id, mode, recorder);
        tail.begin += tail.stride;
      }
    }
    TaskId restored = UINT32_MAX;
    if constexpr (Backward) restored = RestoreDxBeforeWaveDrain(shared, ring, mode, recorder);
    ring.Drain();
    if (pull_protocol_) CompleteDeviceReads(handshake);
    FinishWaveSharedQueue(shared, mode, recorder, restored);
  }

  __aicore__ inline uint32_t WaveDispatchEvent(const WaveState &state) {
    return WaveTaskDependency(wave_quantized_dy_ ? state.plan.quant_task : state.plan.restore_activation_task);
  }

  __aicore__ inline uint32_t WaveTaskDependency(uint32_t task_id) {
    if (task_id == UINT32_MAX) return EVENT_INVALID_ID;
    TaskDesc task;
    LoadTaskDescriptor(task_id, task);
    return task.dependent_event;
  }
#endif
#if defined(HMC_MX_INDEXED_FORWARD) && !defined(__DAV_CUBE__)
  bool indices_prefetched_ = false;
#endif
  __aicore__ inline uint32_t WaveTaskEvent(uint32_t task_id) {
    if (task_id == UINT32_MAX) return EVENT_INVALID_ID;
    TaskDesc task;
    LoadTaskDescriptor(task_id, task);
    return task.trigger_event;
  }

  MulticoreMx::TokenWaveTrace wave_trace_;
#ifdef __DAV_CUBE__
  uint32_t wave_activation_event_ = EVENT_INVALID_ID;
  uint32_t wave_input_event_ = EVENT_INVALID_ID;
  uint32_t wave_dy_column_event_ = EVENT_INVALID_ID;
#endif
#ifdef HMC_MX_INDEXED_BACKWARD
  bool home_only_ = false;
#endif
  uint32_t wave_buffer_count_ = 0;
  bool wave_quantized_dy_ = false;
};
}  // namespace MulticoreRuntime

template <bool Backward>
__aicore__ inline void ValidateMxMoeUnpermute(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
    uint32_t operands, bool indexed, uint32_t forward_tail) {
  if (launch->unpermute_event != 0 &&
      (Backward || launch->unpermute_top_k == 0 || launch->unpermute_top_k > 512 ||
       launch->hidden <= 0 || launch->local_tokens <= 0 || launch->unpermute_ub_bytes == 0 ||
       operands < MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + 2 +
                                  (indexed ? forward_tail : 0))) AscendC::Trap();
  if (!launch->reduction_span) return;
  if (!indexed || !launch->unpermute_ub_bytes) AscendC::Trap();
  if constexpr (!Backward) {
    const uint32_t mapping = operands - forward_tail - 2;
    const uint32_t prefix = launch->route_event ? MulticoreMx::ROUTE_OPERANDS : 0;
    if (!launch->unpermute_event || mapping <= MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + prefix ||
        launch->buffer_bytes[mapping - prefix - 1] != launch->buffer_bytes[mapping]) AscendC::Trap();
  }
}

__aicore__ inline void ValidateMxMoeLayout(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
    GM_ADDR runtime, uint32_t operands, bool indexed) {
  const bool wave = launch->wave_buffer != 0;
  if (launch->magic != MulticoreMx::MX_LAUNCH_MAGIC ||
      (!indexed && launch->version != (wave ? 2U : MulticoreMx::MX_LAUNCH_VERSION)) ||
      launch->buffer_count == 0 || launch->buffer_count > MulticoreMx::MX_BUFFER_LIMIT ||
      (wave && (launch->buffer_count < 3 || operands != launch->buffer_count - 2)) ||
      !MulticoreMx::IsMxLaunchTopologyValid(launch->ep, launch->experts) ||
      !MulticoreRuntime::usesExplicitWorkerQueues(runtime)) AscendC::Trap();
}

template <bool Backward>
__aicore__ inline void ValidateMxMoeRoute(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
    uint32_t operands, uint32_t forward_tail) {
  if (launch->route_event && (Backward || launch->wave_buffer ||
      !forward_tail ||
      !launch->unpermute_event || !launch->route_receive_bound || launch->experts > INT32_MAX / 16 ||
      launch->cube_count < 2 ||
      operands < MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + forward_tail + 2 + MulticoreMx::ROUTE_OPERANDS))
    AscendC::Trap();
}

template <bool Backward>
__aicore__ inline void ValidateMxReplicaLaunch(const __gm__ MulticoreMx::MxLaunchDescriptor *launch, GM_ADDR runtime) {
  const uint32_t routed = MulticoreMx::MxReplicaOperandCount(launch);
  if (launch->replica_operands &&
      (routed >= launch->buffer_count || launch->buffer_count > MulticoreMx::MX_BUFFER_LIMIT))
    AscendC::Trap();
  const uint32_t port = Backward ? MulticoreMx::kMxBackwardReturnPort : MulticoreMx::kMxForwardWeightPort;
  if (launch->magic != MulticoreMx::MX_LAUNCH_MAGIC || launch->wave_buffer ||
      (!MulticoreMx::HasMxReplicaTail(routed, port) &&
       (launch->replica_operands || !MulticoreMx::HasMxReplicaTail(routed, Backward ? 32U : 26U))) ||
      !MulticoreMx::IsMxLaunchTopologyValid(launch->ep, launch->experts) ||
      !MulticoreRuntime::usesExplicitWorkerQueues(runtime)) AscendC::Trap();
}

template <bool Backward>
__aicore__ inline void ValidateIndexedReplicaLaunch(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                                  uint32_t operands, bool indexed) {
  if (launch->replica_operands) {
    constexpr uint32_t port = Backward ? MulticoreMx::kIndexedBackwardWeightPort :
                                        MulticoreMx::kIndexedForwardWeightPort;
    // Forward appends the optional planner, the unpermute pair and the dtype-specific Push tail.
    const uint32_t minimum = Backward ?
        MulticoreMx::kIndexedBackwardReturnPort + 1 + MulticoreMx::BackwardIndexedOperands(launch->version) :
        port + 1 + (launch->route_event ? 3 + MulticoreMx::ROUTE_OPERANDS : 0) + 2 +
            MulticoreMx::ForwardIndexedOperands(launch->version);
    if (!indexed || !MulticoreMx::IsIndexedPush(launch->version) || launch->cube_count < 4 ||
        launch->replica_operands >= launch->experts / launch->ep ||
        operands < minimum ||
        launch->buffer_bytes[port] != sizeof(MulticoreMx::MxWeightReady)) AscendC::Trap();
  }
}

template <bool Backward>
__aicore__ inline void ValidateMxMoeLaunch(const __gm__ MulticoreMx::MxLaunchDescriptor *launch, GM_ADDR runtime) {
  const uint32_t operands = MulticoreMx::MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
  const uint32_t scale_tail = MulticoreMx::PackedPullScaleOperands(launch);
  const uint32_t forward_tail = MulticoreMx::ForwardIndexedOperands(launch->version) + scale_tail;
#ifdef HMC_MX_INDEXED_FORWARD
  const bool indexed = !Backward && forward_tail != 0 &&
                       operands >= MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + forward_tail;
#elif defined(HMC_MX_INDEXED_BACKWARD)
  const uint32_t backward_tail = MulticoreMx::BackwardIndexedOperands(launch->version) + scale_tail;
  const bool indexed = Backward && backward_tail != 0 &&
      operands >= MulticoreMx::MX_PREWEIGHTED_BACKWARD_OPERANDS + backward_tail;
#else
  const bool indexed = false;
#endif
  if (launch->version == MulticoreMx::MX_REPLICA_VERSION) {
    ValidateMxReplicaLaunch<Backward>(launch, runtime);
    return;
  }
  ValidateMxMoeLayout(launch, runtime, operands, indexed);
  ValidateIndexedReplicaLaunch<Backward>(launch, operands, indexed);
  if (launch->replay_slot && (!Backward || !indexed || launch->replay_slot +
      (MulticoreMx::IsIndexedPush(launch->version) ? 5 : 7) > operands)) AscendC::Trap();
  ValidateMxMoeRoute<Backward>(launch, operands, forward_tail);
  ValidateMxMoeUnpermute<Backward>(launch, operands, indexed, forward_tail);
}

template <bool Backward>
__aicore__ inline void RunMxMoeTokenWave(MulticoreRuntime::MxTaskWorker &worker,
    const __gm__ MulticoreMx::MxLaunchDescriptor *launch, GM_ADDR *inputs) {
  using MulticoreMx::IsTokenWavePlanValid;
  using MulticoreMx::TokenWavePlan;
  using MulticoreMx::WaveDispatchQueueWords;
  using MulticoreMx::WaveDispatchRoute;
  using MulticoreMx::WaveStorage;
  const uint32_t slot = launch->wave_buffer;
  if (launch->buffer_bytes[slot] < sizeof(TokenWavePlan)) AscendC::Trap();
  auto bytes = reinterpret_cast<__gm__ uint32_t *>(inputs[slot]);
  TokenWavePlan plan{};
  auto words_out = reinterpret_cast<uint32_t *>(&plan);
  for (uint32_t i = 0; i < sizeof(TokenWavePlan) / sizeof(uint32_t); ++i) words_out[i] = bytes[i];
  const uint32_t experts = launch->experts / launch->ep;
  const uint64_t dispatch_words = WaveDispatchQueueWords(experts, launch->cube_count);
  if (!IsTokenWavePlanValid(plan) || launch->cube_count <= 0 || launch->cube_count > UINT32_MAX ||
      launch->hidden <= 0 || plan.dispatch_split == 0 ||
      (plan.dispatch_routes != 0 && plan.dispatch_fragments == 0) ||
      plan.dispatch_size_slot >= launch->buffer_count ||
      launch->buffer_bytes[plan.dispatch_size_slot] < static_cast<uint64_t>(launch->experts) * sizeof(int32_t) ||
      launch->buffer_bytes[slot] != sizeof(TokenWavePlan) + dispatch_words * sizeof(uint32_t) +
                                    static_cast<uint64_t>(plan.dispatch_routes) * sizeof(WaveDispatchRoute) ||
      launch->buffer_bytes[slot + 1] != sizeof(uint32_t) *
          WaveStorage(plan.tile_capacity, experts, launch->cube_count, launch->ep).words) AscendC::Trap();
  worker.ProcessTokenWave<Backward>(plan, inputs[slot + 1], bytes + sizeof(TokenWavePlan) / sizeof(uint32_t));
}

__aicore__ inline void LoadMxInputs(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                    GM_ADDR buffers, GM_ADDR *inputs) {
  auto words = reinterpret_cast<__gm__ uint64_t*>(buffers);
  const uint64_t offset = words[0];
  if (!MulticoreMx::IsMxByteListHeaderValid(offset, launch->buffer_count)) AscendC::Trap();
  auto pointers = words + offset / sizeof(uint64_t);
  for (uint32_t i = 0; i < launch->buffer_count; ++i) {
    if (!MulticoreMx::IsMxByteVectorShapeValid(words[1 + 2 * i], words[2 + 2 * i], launch->buffer_bytes[i]))
      AscendC::Trap();
    inputs[i] = reinterpret_cast<GM_ADDR>(pointers[i]);
  }
}

template <bool Replica>
__aicore__ inline void CheckMxPlacementDescriptor(const __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
  if ((launch->version == MulticoreMx::MX_REPLICA_VERSION) != Replica) AscendC::Trap();
  if constexpr (Replica) {
    auto descriptor = reinterpret_cast<const __gm__ MulticoreMx::MxReplicaLaunchDescriptor *>(launch);
    if (descriptor->input_count != MulticoreRuntime::MxReplicaWorker::TILING_IDX + 1) AscendC::Trap();
  }
}

__aicore__ inline bool HandleRouteAbort(__gm__ MulticoreMx::MxLaunchDescriptor *launch, GM_ADDR events,
                                       GM_ADDR runtime) {
#ifdef HMC_MX_INDEXED_FORWARD
  if (launch->version == MulticoreMx::MX_ROUTE_ABORT_VERSION) {
#ifndef __DAV_CUBE__
    if (AscendC::GetBlockIdx() == 1) MulticoreMx::route::Reject(launch, events, runtime);
#endif
    return true;
  }
#endif
  return false;
}

template <bool Backward, bool Replica>
__aicore__ inline void RunMegaMoeMxfp8(GM_ADDR buffers, GM_ADDR runtime, GM_ADDR events,
                                     GM_ADDR diagnostic, GM_ADDR launch_metadata) {
  auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(launch_metadata);
  CheckMxPlacementDescriptor<Replica>(launch);
  const bool wave = launch->wave_buffer != 0;
  if (HandleRouteAbort(launch, events, runtime)) return;
  ValidateMxMoeLaunch<Backward>(launch, runtime);
  GM_ADDR inputs[MulticoreRuntime::MxTaskWorker::TILING_IDX + 1] = {};
  LoadMxInputs(launch, buffers, inputs);
  inputs[MulticoreMx::MX_BUFFER_LIMIT] = runtime;
  inputs[MulticoreRuntime::MxTaskWorker::EVENT_IDX] = events;
  inputs[MulticoreRuntime::MxTaskWorker::DIAGNOSTIC_IDX] = diagnostic;
  inputs[MulticoreRuntime::MxTaskWorker::TILING_IDX] = launch_metadata;
  if constexpr (Replica) {
    MulticoreRuntime::MxReplicaWorker replica;
    replica.Init(AscendC::GetBlockIdx(), runtime, inputs);
    replica.PrefetchMxWeights();
    replica.Process();
    if constexpr (Backward) replica.ReturnMxGradients();
    return;
  }
  MulticoreRuntime::MxTaskWorker worker;
  worker.Init(AscendC::GetBlockIdx(), runtime, inputs);
#ifdef HMC_MX_INDEXED_BACKWARD
  const bool home_only = worker.SelectReplicaQueues();
#else
  constexpr bool home_only = false;
#endif
#ifndef __DAV_CUBE__
  if (!home_only && launch->replica_operands && !launch->route_event) {
#ifdef HMC_MX_INDEXED_BACKWARD
    if (hyper_multicore::shmem::cann::device::udma_qp_count() <= 5)
      MulticoreMx::PrefetchMxReplicaWeights(inputs, launch, AscendC::GetBlockIdx(), true);
#else
    MulticoreMx::PrefetchMxReplicaWeights(inputs, launch, AscendC::GetBlockIdx(), Backward);
#endif
  }
#endif
  if (wave) {
    RunMxMoeTokenWave<Backward>(worker, launch, inputs);
  } else {
    worker.Process();
  }
#if defined(HMC_MX_INDEXED_BACKWARD) && !defined(__DAV_CUBE__)
  // The indexed worker has drained its token queues. Replica queues stay disjoint.
  if (!home_only && launch->replica_operands) {
    MulticoreRuntime::MxReplicaWorker reader;
    reader.Init(AscendC::GetBlockIdx(), runtime, inputs);
    reader.ReturnMxGradients();
  }
#endif
}

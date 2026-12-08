// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
// MXFP8 task dispatch shared by forward and backward native entries.
#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_gmm_descriptor.h"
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
#endif
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
#include "common/mega_moe/adapters/arch35/quantization/mxfp8_quant_x_row.h"
#include "common/mega_moe/indexed_dispatch.h"
#endif
#endif

#include "common/mega_moe/adapters/arch35/bmm/streamk_worker.h"
#include "common/mega_moe/mx_token_wave_state.h"

namespace MulticoreRuntime {
class MxTaskWorker : public KernelWorkerBase<MxTaskWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                           MulticoreMoE::InvocationProtocol> {
 public:
  static constexpr uint32_t EVENT_IDX = MulticoreMx::MX_BUFFER_LIMIT + 1;
  static constexpr uint32_t DIAGNOSTIC_IDX = EVENT_IDX + 1;
  static constexpr uint32_t TILING_IDX = DIAGNOSTIC_IDX + 1;

#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
  __aicore__ inline void PrepareTasks(const ReadyHandshakeMeta &meta, bool has_ready, DeviceDiagnosticMode mode,
                                      CycleTraceRecorder &recorder) {
    using namespace MulticoreMx;
    const auto launch = Launch();
    const bool push = launch->version == MX_INDEXED_MXFP8_PUSH_VERSION ||
        launch->version == MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION;
    const bool backward = IsQuantizedBackward(launch->version);
    if (!push && !backward && launch->version != MX_INDEXED_MXFP8_DISPATCH_VERSION) {
      if (has_ready) WaitForDeviceReady(meta);
      return;
    }
#ifndef __DAV_CUBE__
    if (worker_id_ % VECTOR_WORKER_STRIDE == 0) return;
    const uint32_t local_ready = launch->source_quant_event;
    if (local_ready == 0 || local_ready + ATOMIC_ADD_VALUE_LEN > runtime_event_capacity) AscendC::Trap();
    const bool profile = isTaskProfileMode(mode);
    const bool leader = worker_id_ == ReadyLeader();
    const bool overlap_ready = push && has_ready && core_num > 1;
    if (overlap_ready && leader) {
      // Receive buffers and counters are ready independently of source quantization.
      ProfileDeviceReady(meta, true, profile, recorder);
    } else {
      const uint32_t lane = worker_id_ / VECTOR_WORKER_STRIDE - overlap_ready;
      const uint64_t start = profile ? recorder.Now() : 0;
      QuantizeSourceRows(input_list, launch, lane, core_num - overlap_ready);
      if (profile) recorder.Record(backward ? 0x10012 : 0x1000E, PROFILE_TASK_INVALID_ID, 0,
                                   PROFILE_DESC_INVALID_ID, start, recorder.Now());
      TriggerEvent(local_ready);
    }
    if (push || leader || !has_ready) {
      const uint64_t start = profile ? recorder.Now() : 0;
      WaitForDependency(local_ready);
      if (profile) recorder.Record(backward ? 0x10013 : 0x10011, PROFILE_TASK_INVALID_ID, 0,
                                   PROFILE_DESC_INVALID_ID, start, recorder.Now());
    }
    if (has_ready && !(overlap_ready && leader)) ProfileDeviceReady(meta, leader, profile, recorder);
#endif
  }
#endif

#if defined(HMC_MX_INDEXED_FORWARD) && !defined(__DAV_CUBE__)
  __aicore__ inline void ProcessEpilogue(DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    using namespace MulticoreMx;
    const auto launch = Launch();
    if (launch->unpermute_event == 0 || !IsActiveVectorWorker()) return;
    const uint32_t indexed_operands = ForwardIndexedOperands(launch->version) + PackedPullScaleOperands(launch);
    const uint32_t mapping = launch->buffer_count - indexed_operands - 2;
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
    const auto blocks = TileTokenUnpermute(rows, hidden, top_k, vector_num);
    if (worker_id_ >= blocks.count) return;
    WaitForDependency(launch->unpermute_event, 1);
    const bool profile = isTaskProfileMode(mode);
    const uint64_t start = profile ? recorder.Now() : 0;
    UnpermuteTokens(input_list[MX_FORWARD_COMBINE_OUTPUT], input_list[mapping], input_list[output],
                    rows, hidden, top_k, launch->unpermute_ub_bytes, blocks);
    if (profile) recorder.Record(0x1000D, PROFILE_TASK_INVALID_ID, 0, PROFILE_DESC_INVALID_ID,
                                 start, recorder.Now());
  }
#endif

  template <bool Backward>
  __aicore__ inline void ProcessTokenWave(const MulticoreMx::TokenWavePlan &plan, GM_ADDR scratch) {
    const auto launch = Launch();
    wave_buffer_count_ = launch->buffer_count;
    if (launch->cube_count != core_num) AscendC::Trap();
    TaskDesc task;
    LoadWaveGmmTask(plan.first_gmm_task, task);
    const auto group_slot = task.inputs[2].input_position;
    const uint32_t experts = launch->experts / launch->ep;
    if (launch->buffer_bytes[group_slot] < experts * sizeof(int64_t)) AscendC::Trap();
    auto group_list = reinterpret_cast<__gm__ int64_t*>(input_list[group_slot]);
    MulticoreMx::TokenWaveState state(plan, reinterpret_cast<__gm__ uint32_t*>(scratch), group_list,
                                      experts, core_num);
    ReadyHandshakeMeta handshake;
    if (!LoadReadyHandshakeMeta(&handshake) || handshake.completion_event == 0) AscendC::Trap();
    pull_protocol_ = true;
    WaitForDeviceReady(handshake);
    CycleTraceRecorder recorder;
    const auto mode = getDiagnosticMode(runtimeConfigPtr);
    const bool sparse = mode == DeviceDiagnosticMode::WAVE_PROFILE;
    if (isTaskProfileMode(mode) || sparse) {
      recorder.Init(worker_id_, input_list[DIAGNOSTIC_IDX], getAicProfileRecordCapacity(runtimeConfigPtr),
                    getAivProfileRecordCapacity(runtimeConfigPtr), getCubeWorkerCapacity(runtimeConfigPtr),
                    sparse || mode == DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT);
      trace_ = &recorder;
      sparse_trace_ = sparse;
    }
#ifdef __DAV_CUBE__
    state.Init(worker_id_ == 0);
    RunWaveCube<Backward>(state, launch, group_slot);
    if (sparse) recorder.Flush();
#else
    state.Init(false);
    RunWaveVector(state);
    if (sparse) recorder.Flush();
    // The vector's drained ring already joins the paired Cube before publication.
    CompleteDeviceReads(handshake);
#endif
  }

  __aicore__ inline void ExecuteTaskKernel(const TaskDesc &task, TaskId task_id, uint32_t owner_id,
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
#ifdef HMC_MX_INDEXED_FORWARD
        if (task.task_type == TaskType::TASK_SHMEM_GET_MEM &&
            (launch->version == MulticoreMx::MX_INDEXED_DISPATCH_VERSION ||
             launch->version == MulticoreMx::MX_INDEXED_MXFP8_DISPATCH_VERSION)) {
          MulticoreMx::RunIndexedDispatch(task, input_list, input_list[TILING_IDX], launch, worker_id_,
                                         indices_prefetched_, {recorder, task_id, task.task_index, owner_id});
          break;
        }
#endif
#ifdef HMC_MX_INDEXED_BACKWARD
        if (task.task_type == TaskType::TASK_SHMEM_GET_MEM &&
            (launch->version == MulticoreMx::MX_INDEXED_BACKWARD_VERSION ||
             launch->version == MulticoreMx::MX_INDEXED_MXFP8_BACKWARD_VERSION)) {
          const bool input_replay = task.extra_value_0 == MulticoreMx::MX_INDEXED_INPUT_REPLAY;
          MulticoreMx::RunIndexedBackwardGet(task, input_list, input_list[TILING_IDX], launch, input_replay);
          break;
        }
#endif
#if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
        const bool push_forward = launch->version == MulticoreMx::MX_INDEXED_MXFP8_PUSH_VERSION;
        const bool push_backward = launch->version == MulticoreMx::MX_INDEXED_BACKWARD_PUSH_VERSION ||
            launch->version == MulticoreMx::MX_INDEXED_MXFP8_BACKWARD_PUSH_VERSION;
        if ((push_forward || push_backward) && task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL &&
            task.outputs[0].input_position != (push_forward ? MulticoreMx::MX_FORWARD_COMBINE_OUTPUT :
                                                                   MulticoreMx::MX_BACKWARD_COMBINE_OUTPUT)) {
          MulticoreMx::RunIndexedPush(task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX],
                                     launch, worker_id_);
          break;
        }
#endif
        MulticoreMoE::ExecuteTransfer<bfloat16_t>(task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX]);
        break;
      }
#endif
      default: AscendC::Trap();
    }
  }

 private:
#ifndef __DAV_CUBE__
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

  __aicore__ inline uint64_t TraceStart() const {
    return trace_ == nullptr ? 0 : (sparse_trace_ ? trace_->Stamp() : trace_->Now());
  }

  __aicore__ inline void TraceTask(uint32_t task, uint32_t index, uint64_t start,
                                  uint32_t stage = PROFILE_DESC_INVALID_ID) {
    if (trace_ == nullptr) return;
    if (stage == PROFILE_DESC_INVALID_ID) stage = getTaskProfileDescId(runtimeConfigPtr, task);
    const uint32_t owner = getTaskProfileOwnerId(runtimeConfigPtr, task);
    if (sparse_trace_) trace_->RecordSparse(stage, task, index, owner, start, trace_->Stamp());
    else trace_->Record(stage, task, index, owner, start, trace_->Now());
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
  __aicore__ inline bool WaveGroupReady(WaveState &state, WaveStage stage, uint32_t group) {
    if (stage == WaveStage::FIRST_GMM || stage == WaveStage::LAST_GMM) {
      const auto ready = stage == WaveStage::FIRST_GMM ? TileEvent::QUANT : TileEvent::ACTIVATION;
      return state.Read(group, ready) == core_num;
    }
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
                                    uint32_t &preferred, WaveReadyCursor (&cursors)[4], uint32_t window,
                                    bool include_weights) {
    WavePacket packet{0, {}, UINT32_MAX};
    if (remaining != 0) {
      const uint32_t stages = include_weights && state.plan.dw2_task != UINT32_MAX ? 4 : 2;
      for (uint32_t i = 0; i < stages; ++i) {
        const uint32_t stage = i < 2 ? (i ^ preferred) : i;
        packet = FindWave(state, static_cast<WaveStage>(stage), cursors[stage], window);
        if (packet.size != 0) break;
      }
      if (packet.size == 0) return false;
      remaining -= packet.size;
      if (packet.stage < 2) preferred = packet.stage ^ 1U;
    }
    state.Publish(published++, packet);
    return true;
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
                                   uint32_t &start_lane, Batch *batch) {
    bool active = false;
    for (uint32_t i = 0; i < wave.size; ++i) {
      const uint32_t group = wave.groups[i];
      const auto &tile = tiles[i];
      const uint32_t blocks = WaveBlocks(state, tile.rows, binding.columns);
      const uint32_t lane = (worker_id_ + core_num - start_lane) % core_num;
      for (uint32_t logical = lane; logical < blocks; logical += core_num) {
        const uint64_t start = sparse_trace_ ? 0 : TraceStart();
        const uint32_t column = RunCubeTile(binding, tile, logical, batch);
        if (trace_ != nullptr && !sparse_trace_) {
          // A 512-row tile has at most two M blocks. Keep the template task ID.
          const uint32_t block = logical / binding.columns;
          TraceTask(first + tile.expert * core_num + column, (group << 1) | block, start, CYCLE_TRACE_TILE_BLOCK);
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

  template <bool Backward>
  __aicore__ inline void RunWaveCube(WaveState &state, const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                     uint32_t group_slot) {
    using LayoutB = AscendC::Std::conditional_t<Backward, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using Batch = MulticoreMx::MxGmmTileBatch<LayoutB>;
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
    uint32_t remaining = 2 * state.tiles + (tasks[2] == UINT32_MAX ? 0 : 2 * state.experts);
    uint32_t preferred = 0;
    WaveReadyCursor cursors[4]{};
    uint32_t published = 0;
    uint32_t start_lane = 0;
    for (uint32_t ordinal = 0;; ++ordinal) {
      if (worker_id_ == 0 && ordinal == published) {
        for (uint32_t attempt = 0;; ++attempt) {
          const uint32_t window = attempt % 8 == 7 ? kVectorReadyWindow : kCubeReadyWindow;
          if (PublishWave(state, published, remaining, preferred, cursors, window, true)) break;
        }
      }
      const auto wave = state.ReadWave(ordinal);
      if (wave.size == UINT32_MAX) break;
      // Keep one row wave visible while AIC0 participates in the current one.
      if (worker_id_ == 0 && remaining != 0)
        PublishWave(state, published, remaining, preferred, cursors, kCubeReadyWindow, false);
      // Order the Cube operand loads after this lane observes the wave's readiness.
      AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
      const uint32_t stage = wave.stage;
      const uint64_t wave_start = sparse_trace_ ? trace_->Stamp() : 0;
      uint64_t wave_end = 0;
      bool active = false;
      if (stage >= 2) {
        TaskDesc task;
        const uint32_t id = tasks[stage] + wave.groups[0] * core_num + worker_id_;
        LoadWaveGmmTask(id, task);
        const uint64_t start = sparse_trace_ ? 0 : TraceStart();
        MulticoreMx::ExecuteMxGmmTask(task, input_list, launch);
        if (!sparse_trace_) TraceTask(id, task.task_index, start);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (sparse_trace_) wave_end = trace_->Stamp();
        active = true;
      } else {
        auto &ring = stage == 0 ? first_ring : last_ring;
        TokenTile tiles[MulticoreMx::MX_TOKEN_WAVE_GROUPS];
        if (BindWaveTiles(state, wave, tiles)) {
          AscendC::TPipe pipe;
          Batch batch;
          active = RunRowWave(state, bindings[stage], wave, tiles, tasks[stage], ring, start_lane, &batch);
          if (sparse_trace_) wave_end = trace_->Stamp();
        } else {
          active = RunRowWave<Batch>(state, bindings[stage], wave, tiles, tasks[stage], ring, start_lane, nullptr);
          if (sparse_trace_) wave_end = trace_->Stamp();
        }
      }
      if (active && sparse_trace_)
        trace_->RecordSparse(stage < 2 ? CYCLE_TRACE_WAVE_SUBMIT : CYCLE_TRACE_WAVE_COMPLETE,
                             tasks[stage], ordinal, wave.size,
                             wave_start, wave_end);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    first_ring.Finish();
    last_ring.Finish();
  }
#else
  __aicore__ inline bool TryQuantize(WaveState &state, WaveReadyCursor &cursor, QuantInput input) {
    const uint32_t remaining = state.tiles - cursor.head;
    const uint32_t width = remaining < kVectorReadyWindow ? remaining : kVectorReadyWindow;
    if (width == 0) return false;
    const uint32_t ready = state.ReadyQuantInputs(cursor.head, width, input) & ~cursor.issued;
    if (ready == 0) return false;
    const uint32_t offset = __builtin_ctz(ready);
    const uint32_t id = cursor.head + offset;
    const bool activation = input == QuantInput::FIRST_GMM;
    const uint32_t task = activation ? state.plan.activation_task : state.plan.quant_task;
    QuantizeWave(state, task, id, state.Tile(id), activation ? TileEvent::ACTIVATION : TileEvent::QUANT);
    cursor.Mark(offset);
    cursor.Advance();
    return true;
  }

  __aicore__ inline void QuantizeWave(WaveState &state, uint32_t first, uint32_t id,
                                     TokenTile tile, TileEvent done) {
    TaskDesc task;
    const uint32_t task_id = first + tile.expert * core_num + worker_id_ / 2;
    LoadTaskDescriptor(task_id, task);
    const bool grad = done == TileEvent::ACTIVATION && state.plan.dw2_task != UINT32_MAX;
    const auto type = done == TileEvent::QUANT ? TaskType::TASK_MX_QUANT :
        (grad ? TaskType::TASK_MX_SWIGLU_GRAD_QUANT : TaskType::TASK_MX_SWIGLU_QUANT);
    if (task.task_type != type) AscendC::Trap();
    if (grad) CheckWaveOperands<4, 4>(task);
    else CheckWaveOperands<3, 4>(task);
    const uint64_t start = TraceStart();
    MulticoreMx::ExecuteMxQuantTask(task, input_list, Launch(), tile.rows.begin - tile.expert_start,
                                   tile.rows.end - tile.rows.begin);
    TraceTask(task_id, id, start);
    AscendC::PipeBarrier<PIPE_ALL>();
    state.Credit(id, done);
  }

  __aicore__ inline void RunWaveMath(WaveState &state, FixRing &ring) {
    WaveReadyCursor quant;
    WaveReadyCursor activation;
    while (quant.head < state.tiles || activation.head < state.tiles) {
      ring.Poll();
      if (!TryQuantize(state, activation, QuantInput::FIRST_GMM))
        TryQuantize(state, quant, QuantInput::DISPATCH);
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

  __aicore__ inline void RunWaveTransfer(WaveState &state, FixRing &ring, uint32_t id, TaskDesc &task,
                                        uint32_t columns) {
    using MulticoreMx::IntersectingPartitions;
    using MulticoreMx::RowPartition;
    const auto route = MulticoreMoE::ResolveTransferRoute(task, input_list[TILING_IDX]);
    const auto slice = MulticoreMoE::ResolveTransfer<true>(task, input_list, route, wave_buffer_count_);
    RowRange rows{};
    RowRange payload{};
    uint32_t first = 0;
    MulticoreMx::PartitionRange overlap{};
    if (slice.count > 0) {
      const auto expert = task.inputs[0].base_ptr_offset % state.experts;
      rows = state.ExpertRows(expert);
      first = state.ExpertTiles(expert).begin;
      payload = LocalTransferRows(slice, rows);
      overlap = IntersectingPartitions(rows, state.plan.compute_rows, payload);
    }
    if (!slice.pull) {
      for (uint32_t slot = overlap.begin; slot < overlap.end; ++slot) {
        const auto blocks = WaveBlocks(state, RowPartition(rows, state.plan.compute_rows, slot), columns);
        while (state.Read(first + slot, TileEvent::LAST_GMM) < blocks) ring.Poll();
      }
    }
    const uint64_t start = TraceStart();
    MulticoreMoE::ExecuteTransfer<bfloat16_t>(task, input_list, slice, input_list[EVENT_IDX]);
    if (!sparse_trace_ || slice.count > 0) TraceTask(id, task.task_index, start);
    if (slice.pull) {
      for (uint32_t slot = overlap.begin; slot < overlap.end; ++slot) {
        const auto tile = RowPartition(rows, state.plan.compute_rows, slot);
        const uint32_t tile_id = first + slot;
        const uint32_t count = MulticoreMx::IntersectingRows(tile, payload);
        if (state.Credit(tile_id, TileEvent::GET_ROWS, count) + count == tile.end - tile.begin)
          state.MarkQuantInputReady(tile_id, QuantInput::DISPATCH);
      }
    }
  }

  __aicore__ inline void RunWaveCommunication(WaveState &state, FixRing &ring, uint32_t columns) {
    const auto queue = getWorkerQueue(runtimeConfigPtr, core_num + worker_id_);
    for (uint32_t entry = queue.begin; entry < queue.end; entry += queue.stride) {
      ring.Poll();
      const auto id = GetTaskIndex(entry);
      TaskDesc task;
      LoadTaskDescriptor(id, task);
      if (task.task_type == TaskType::TASK_TERMINATE) {
        while (!IsQueuedTaskReady(id)) ring.Poll();
      } else {
        if ((task.task_type != TaskType::TASK_SHMEM_GET_MEM && task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL) ||
            task.num_inputs != 4 || task.num_outputs != 1)
          AscendC::Trap();
        RunWaveTransfer(state, ring, id, task, columns);
      }
    }
  }

  __aicore__ inline void RunWaveVector(WaveState &state) {
    const bool math = (worker_id_ % 2) == 0;
    const uint32_t columns = WaveColumns(math ? state.plan.first_gmm_task : state.plan.last_gmm_task,
                                         state.plan.base_m);
    FixRing ring(state, math ? WaveStage::FIRST_GMM : WaveStage::LAST_GMM, worker_id_ / 2,
                 sparse_trace_ ? trace_ : nullptr, columns);
    if (math) RunWaveMath(state, ring);
    else RunWaveCommunication(state, ring, columns);
    ring.Drain();
  }
#endif
#if defined(HMC_MX_INDEXED_FORWARD) && !defined(__DAV_CUBE__)
  bool indices_prefetched_ = false;
#endif
  CycleTraceRecorder *trace_ = nullptr;
  uint32_t wave_buffer_count_ = 0;
  bool sparse_trace_ = false;
};
}  // namespace MulticoreRuntime

template <bool Backward = false>
__aicore__ inline void RunMegaMoeMxfp8(GM_ADDR buffers, GM_ADDR runtime, GM_ADDR events,
                                     GM_ADDR diagnostic, GM_ADDR launch_metadata) {
  auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(launch_metadata);
  const bool wave = launch->version == 2 && launch->wave_buffer != 0;
  const uint32_t scale_tail = MulticoreMx::PackedPullScaleOperands(launch);
  const uint32_t forward_tail = MulticoreMx::ForwardIndexedOperands(launch->version) + scale_tail;
#ifdef HMC_MX_INDEXED_FORWARD
  const bool indexed = !Backward && forward_tail != 0 &&
                       !launch->wave_buffer &&
                       launch->buffer_count >= MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + forward_tail;
#elif defined(HMC_MX_INDEXED_BACKWARD)
  const uint32_t backward_tail = MulticoreMx::BackwardIndexedOperands(launch->version) + scale_tail;
  const bool indexed = Backward && !launch->wave_buffer && backward_tail != 0 &&
      launch->buffer_count >= MulticoreMx::MX_PREWEIGHTED_BACKWARD_OPERANDS + backward_tail;
#else
  const bool indexed = false;
#endif
  if (launch->magic != MulticoreMx::MX_LAUNCH_MAGIC ||
      (!wave && !indexed && (launch->version != 1 || launch->wave_buffer != 0)) ||
      launch->buffer_count == 0 || launch->buffer_count > MulticoreMx::MX_BUFFER_LIMIT ||
      !MulticoreMx::IsMxLaunchTopologyValid(launch->ep, launch->experts) ||
      !MulticoreRuntime::usesExplicitWorkerQueues(runtime)) AscendC::Trap();
  if (launch->unpermute_event != 0 &&
      (Backward || wave || launch->unpermute_top_k == 0 || launch->unpermute_top_k > 512 ||
       launch->hidden <= 0 || launch->local_tokens <= 0 || launch->unpermute_ub_bytes == 0 ||
       launch->buffer_count < MulticoreMx::MX_PREWEIGHTED_FORWARD_OPERANDS + 2 +
                                  (indexed ? forward_tail : 0))) AscendC::Trap();
  auto words = reinterpret_cast<__gm__ uint64_t*>(buffers);
  const uint64_t offset = words[0];
  if (!MulticoreMx::IsMxByteListHeaderValid(offset, launch->buffer_count)) AscendC::Trap();
  auto pointers = words + offset / sizeof(uint64_t);
  GM_ADDR inputs[MulticoreRuntime::MxTaskWorker::TILING_IDX + 1] = {};
  for (uint32_t i = 0; i < launch->buffer_count; ++i) {
    if (!MulticoreMx::IsMxByteVectorShapeValid(words[1 + 2 * i], words[2 + 2 * i], launch->buffer_bytes[i]))
      AscendC::Trap();
    inputs[i] = reinterpret_cast<GM_ADDR>(pointers[i]);
  }
  inputs[MulticoreMx::MX_BUFFER_LIMIT] = runtime;
  inputs[MulticoreRuntime::MxTaskWorker::EVENT_IDX] = events;
  inputs[MulticoreRuntime::MxTaskWorker::DIAGNOSTIC_IDX] = diagnostic;
  inputs[MulticoreRuntime::MxTaskWorker::TILING_IDX] = launch_metadata;
  MulticoreRuntime::MxTaskWorker worker;
  worker.Init(AscendC::GetBlockIdx(), runtime, inputs);
  if (wave) {
    using namespace MulticoreMx;
    const uint32_t slot = launch->wave_buffer;
    if (slot >= launch->buffer_count - 1 || launch->buffer_bytes[slot] != sizeof(TokenWavePlan)) AscendC::Trap();
    auto bytes = reinterpret_cast<__gm__ uint32_t *>(inputs[slot]);
    TokenWavePlan plan{};
    auto words_out = reinterpret_cast<uint32_t *>(&plan);
    for (uint32_t i = 0; i < sizeof(TokenWavePlan) / sizeof(uint32_t); ++i) words_out[i] = bytes[i];
    if (!IsTokenWavePlanValid(plan) ||
        launch->buffer_bytes[slot + 1] != sizeof(uint32_t) *
            WaveStorage(plan.tile_capacity, launch->experts / launch->ep, launch->cube_count).words) AscendC::Trap();
    worker.ProcessTokenWave<Backward>(plan, inputs[slot + 1]);
  } else {
    worker.Process();
  }
}

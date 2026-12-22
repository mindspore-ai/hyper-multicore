/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file worker_kernel.h
 * @brief Shared CRTP base class for AIC/AIV scheduling loop and event synchronization.
 *
 * Each op derives KernelWorker : KernelWorkerBase<KernelWorker> and supplies:
 *   - static constexpr uint32_t TILING_IDX  — index into input_list for tiling params
 *   - static constexpr uint32_t EVENT_IDX   — index into input_list for all_event_counters
 *   - void ExecuteComputeKernel(TaskDesc)    — op-specific task dispatch switch
 *   - static constexpr uint32_t DIAGNOSTIC_IDX — index into input_list for the shared profiling/dump buffer
 *
 * Compute kernels (ExecuteMatmul, ExecuteShmemPutMem, etc.) are NOT part of this class;
 * they belong in each op's worker_kernel.cpp.
 */

#ifndef HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_WORKER_KERNEL_H_
#define HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_WORKER_KERNEL_H_

#include "kernel_operator.h"
#include "runtime_config.hpp"
#include "runtime_storage_bounds.h"
#include "cycle_trace_recorder.h"
#include "task_tensor_dump.h"
#include "worker_ready_queue.h"


using namespace AscendC;  // NOLINT(build/namespaces)

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_CUBE__)) || \
    ((!defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510) && defined(__DAV_C220_CUBE__))
#define HMC_RUNTIME_CUBE
#endif

namespace MulticoreRuntime {

constexpr uint32_t VECTOR_WORKER_STRIDE = 2;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// GetSystemCycle uses the fixed system counter, independent of AI Core clocks.
constexpr int64_t SYSTEM_CYCLES_PER_US = 1000;
#else
constexpr int64_t EVENT_REFRESH_TIME_UNIT_CYCLES = 50;
constexpr int64_t CUBE_EVENT_REFRESH_INTERVAL_UNITS = 50;     // 2,500 system cycles.
constexpr int64_t VECTOR_EVENT_REFRESH_INTERVAL_UNITS = 150;  // 7,500 system cycles.
#endif

enum class VectorWorkerPolicy : uint32_t {
  LEGACY_ODD = 0,
  ALL = 1,
};

enum class RuntimeStorageBoundsPolicy : uint32_t {
  NATIVE_TILING = 0,
  GRAPH_OWNED = 1,
};

// Default workers have only local events; distributed operators supply a protocol.
struct LocalInvocationProtocol {
  static constexpr uint32_t CUBE_DEPENDENCY_POLL_INTERVAL_US = 50;
  static constexpr uint32_t VECTOR_DEPENDENCY_POLL_INTERVAL_US = 150;

  template <class Worker>
  __aicore__ static inline void Publish(Worker &worker, const ReadyHandshakeMeta &meta, bool completion) {
    if (!completion) worker.TriggerEvent(meta.ready_event);
  }
};

// Portless phases bind tensors once at launch and use in-kernel synchronization.
// All other workers retain full TaskDesc loading and event handling.
enum class TaskDescriptorPolicy : uint32_t { FULL, PHASE_ONLY };

template <typename Derived, VectorWorkerPolicy WorkerPolicy = VectorWorkerPolicy::LEGACY_ODD,
          RuntimeStorageBoundsPolicy StorageBoundsPolicy = RuntimeStorageBoundsPolicy::NATIVE_TILING,
          typename InvocationProtocol = LocalInvocationProtocol, bool QueueReadyInterval = false,
          TaskDescriptorPolicy DescriptorPolicy = TaskDescriptorPolicy::FULL>
class KernelWorkerBase {
  friend InvocationProtocol;

 public:
  __aicore__ inline KernelWorkerBase() {}

  static constexpr uint32_t PROFILE_DESC_WAIT_DEPENDENCY = 0x10000;
  static constexpr uint32_t PROFILE_DESC_TRIGGER_EVENT = 0x10007;
  static constexpr uint32_t PROFILE_DESC_TASK_TYPE_BASE = 0x20000;

  __aicore__ inline void Init(uint32_t worker_id, __gm__ uint8_t *runtimeConfigPtr, GM_ADDR *input_list) {
    this->worker_id_ = worker_id;
    this->runtimeConfigPtr = runtimeConfigPtr;
    this->queue_config_ = runtimeConfigPtr;

    uint64_t runtime_bytes = 0;
    uint64_t event_bytes = 0;
    uint32_t ep_size = 1;
    uint64_t local_experts = 0;
    if constexpr (StorageBoundsPolicy == RuntimeStorageBoundsPolicy::NATIVE_TILING) {
      runtime_bytes = getExtraValueFromTiling(input_list[Derived::TILING_IDX], 6);
      event_bytes = getExtraValueFromTiling(input_list[Derived::TILING_IDX], 7);
      ep_size = static_cast<uint32_t>(getExtraValueFromTiling(input_list[Derived::TILING_IDX], 1));
      local_experts = getExtraValueFromTiling(input_list[Derived::TILING_IDX], 2) / ep_size;
    } else {
      auto bounds = reinterpret_cast<__gm__ RuntimeStorageBounds *>(
        input_list[Derived::TILING_IDX] + Derived::RUNTIME_BOUNDS_OFFSET);
      runtime_bytes = bounds->runtime_config_bytes;
      event_bytes = bounds->event_counter_bytes;
    }
    if (!isRuntimeStorageValid(runtimeConfigPtr, runtime_bytes, event_bytes, ep_size, local_experts)) {
      AscendC::Trap();
    }
    this->runtime_task_capacity = getRuntimeTaskCapacity(runtimeConfigPtr);
    this->runtime_event_capacity = getRuntimeEventCapacity(runtimeConfigPtr);
#ifdef HMC_RUNTIME_CUBE
    // The worker's scratch region is fixed for the lifetime of this task graph.
    this->grouped_matmul_group_list_offset_ = getGroupedMatmulGroupListOffsetById(runtimeConfigPtr, worker_id);
#endif
    all_event_counters.SetGlobalBuffer((__gm__ int32_t *)(input_list[Derived::EVENT_IDX]), runtime_event_capacity);

    all_event_num_triggers.SetGlobalBuffer((__gm__ int32_t *)(runtimeConfigPtr + getAllEventNumTriggersOffset()),
                                           runtime_event_capacity);
    vector_task_indexs.SetGlobalBuffer(
      (__gm__ int32_t *)(runtimeConfigPtr + getVectorTaskIndexsOffset(runtimeConfigPtr)), runtime_task_capacity);
    cube_task_indexs.SetGlobalBuffer((__gm__ int32_t *)(runtimeConfigPtr + getCubeTaskIndexsOffset(runtimeConfigPtr)),
                                     runtime_task_capacity);
    atomic_add_values.SetGlobalBuffer((__gm__ int32_t *)(runtimeConfigPtr + getAtomicAddValuesOffset(runtimeConfigPtr)),
                                      ATOMIC_ADD_VALUE_LEN);

    this->input_list = input_list;
    this->task_num = getTaskNum(this->runtimeConfigPtr);
    this->vector_task_num = getTaskIndexNumByTaskType(this->runtimeConfigPtr, TaskAiCoreType::TASK_AICORE_VECTOR);
    this->cube_task_num = getTaskIndexNumByTaskType(this->runtimeConfigPtr, TaskAiCoreType::TASK_AICORE_CUBE);
    // RuntimeConfig is operator-independent; native tiling buffers are not.
    // Reading a fixed native-tiling offset here corrupts the round-robin stride
    // for operators whose sixth field is not the AIC count (for example mHC).
    this->vector_num = getNumWorkers(this->runtimeConfigPtr);
    this->core_num = this->vector_num / 2;
    explicit_queues_ = usesExplicitWorkerQueues(this->runtimeConfigPtr);
    this->active_vector_num = (WorkerPolicy == VectorWorkerPolicy::ALL || explicit_queues_)
                              ? this->vector_num : this->vector_num / 2;
  }

  __aicore__ inline void Process() {
    CycleTraceRecorder recorder;
    Process(recorder);
  }

  __aicore__ inline void Process(CycleTraceRecorder &recorder) {
    ReadyHandshakeMeta meta;
    bool has_ready = LoadReadyHandshakeMeta(&meta);
    pull_protocol_ = meta.completion_event != 0;
    const auto mode = getDiagnosticMode(this->runtimeConfigPtr);
    if constexpr (DescriptorPolicy == TaskDescriptorPolicy::PHASE_ONLY) {
      // Phase-only launches provide placeholders, never trace, handshake or explicit queue storage.
      if (mode != DeviceDiagnosticMode::DISABLED || has_ready || pull_protocol_ || explicit_queues_) {
        AscendC::Trap();
        return;
      }
    }
    if (isTaskProfileMode(mode)) {
      recorder.Init(this->worker_id_, this->input_list[Derived::DIAGNOSTIC_IDX],
                    getAicProfileRecordCapacity(this->runtimeConfigPtr),
                    getAivProfileRecordCapacity(this->runtimeConfigPtr),
                    getCubeWorkerCapacity(this->runtimeConfigPtr),
                    mode == DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT);
    }
    static_cast<Derived *>(this)->PrepareTasks(meta, has_ready, mode, recorder);
    ProcessTasks(mode, recorder);
    static_cast<Derived *>(this)->ProcessEpilogue(mode, recorder);
    if (meta.completion_event != 0) {
      CompleteDeviceReads(meta);
    }
  }

 protected:
  __aicore__ inline void PrepareTasks(const ReadyHandshakeMeta &meta, bool has_ready, DeviceDiagnosticMode,
                                      CycleTraceRecorder &) {
    if (has_ready) WaitForDeviceReady(meta);
  }

  __aicore__ inline void ProcessEpilogue(DeviceDiagnosticMode, CycleTraceRecorder &) {}

  __aicore__ inline void ExecuteTaskKernel(const TaskDesc &task, TaskId, uint32_t, CycleTraceRecorder *) {
    static_cast<Derived *>(this)->ExecuteComputeKernel(task);
  }

  // Share the compute call site across diagnostics. Replicating the entire
  // inlined task dispatcher for each mode exceeds the AIV scalar stack limit.
  __aicore__ inline void ProcessTasks(DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    if (explicit_queues_) {
      ProcessWorkerQueue(mode, recorder);
      return;
    }
#ifdef HMC_RUNTIME_CUBE
    uint32_t block_idx = this->worker_id_;
    const uint32_t count = this->cube_task_num;
    const uint32_t stride = this->core_num;
#else
    uint32_t block_idx = GetVectorScheduleIndex();
    if (block_idx == INVALID_VECTOR_SCHEDULE_INDEX) return;
    const uint32_t count = this->vector_task_num;
    const uint32_t stride = this->active_vector_num;
#endif
    for (; block_idx < count; block_idx += stride) {
      ExecuteTask(GetTaskIndex(block_idx), mode, recorder);
    }
  }

  __aicore__ inline bool IsQueuedTaskReady(TaskId task_id) {
    const uint32_t dependent = *reinterpret_cast<__gm__ uint32_t *>(runtimeConfigPtr +
      getAllTasksOffset(runtimeConfigPtr) + task_id * sizeof(TaskDesc) + offsetof(TaskDesc, dependent_event));
    if (dependent == EVENT_INVALID_ID) {
      return true;
    }
    if (dependent & EVENT_PAIR_FLAG) {
      const auto pair = LoadEventPair(dependent);
      return IsEventReady(pair->first_event) && IsEventReady(pair->second_event);
    }
    return IsEventReady(dependent);
  }

  __aicore__ inline __gm__ EventDesc *LoadEventPair(uint32_t dependent) {
    const uint32_t index = dependent & ~EVENT_PAIR_FLAG;
    if (index >= runtime_event_capacity) AscendC::Trap();
    const auto pair = getEventPair(runtimeConfigPtr, index);
    if (pair->first_event >= runtime_event_capacity || pair->second_event >= runtime_event_capacity) AscendC::Trap();
    return pair;
  }

  __aicore__ inline bool IsEventReady(uint32_t dependent) {
    if (dependent >= runtime_event_capacity) AscendC::Trap();
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
      all_event_counters[dependent]);
    return all_event_counters.GetValue(dependent) >= all_event_num_triggers.GetValue(dependent);
  }

  struct ReadyExecution {
    KernelWorkerBase &worker;
    DeviceDiagnosticMode mode;
    CycleTraceRecorder &recorder;
    WorkerQueue view;
    uint64_t idle_start = 0;
    __aicore__ inline TaskId TaskAt(uint32_t index) { return worker.GetTaskIndex(index); }
    __aicore__ inline bool IsReady(TaskId task) { return worker.IsQueuedTaskReady(task); }
    __aicore__ inline void Execute(TaskId task) {
      if (isTaskProfileMode(mode) && idle_start != 0) {
        TaskDesc desc;
        getTaskDesc(worker.runtimeConfigPtr, &desc, task);
        recorder.Record(0x10008, task, desc.task_index, getTaskProfileOwnerId(worker.runtimeConfigPtr, task),
                        idle_start, recorder.Now());
        idle_start = 0;
      }
      worker.ExecuteTask(task, mode, recorder);
    }
    __aicore__ inline void Wait(TaskId task) {
      if (view.wait_mode == 0) {
        const uint32_t dependent = *reinterpret_cast<__gm__ uint32_t *>(worker.runtimeConfigPtr +
          getAllTasksOffset(worker.runtimeConfigPtr) + task * sizeof(TaskDesc) + offsetof(TaskDesc, dependent_event));
        worker.WaitForDependency(dependent, view.poll_interval_us);
      } else {
        if (isTaskProfileMode(mode) && idle_start == 0) idle_start = recorder.Now();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        constexpr auto cycles_per_us = SYSTEM_CYCLES_PER_US;
#else
        constexpr auto cycles_per_us = EVENT_REFRESH_TIME_UNIT_CYCLES;
#endif
        const int64_t until = AscendC::GetSystemCycle() + view.poll_interval_us * cycles_per_us;
        while (AscendC::GetSystemCycle() < until) {}
      }
    }
  };

  __aicore__ inline uint32_t CurrentWorkerIndex() const {
#ifdef HMC_RUNTIME_CUBE
    const uint32_t index = this->worker_id_;
#else
    const uint32_t index = this->core_num + this->worker_id_;
#endif
    return index;
  }

  __aicore__ inline void ProcessWorkerQueue(DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    const uint32_t index = CurrentWorkerIndex();
    const WorkerQueue view = getWorkerQueue(queue_config_, index);
    ReadyExecution execution{*this, mode, recorder, view};
    const uint32_t layout = getQueueLayout(queue_config_);
    const uint32_t split = layout >= SPLIT_WORKER_QUEUES
        ? getWorkerQueueField(queue_config_, index, 0)
        : view.end;
    const uint32_t candidate_depth = layout >= PRIORITY_WORKER_QUEUES
        ? getWorkerQueueField(queue_config_, index, 1) : 1;
    const uint32_t fifo_count = layout == FIFO_CANDIDATE_WORKER_QUEUES
        ? view.end - getWorkerQueueField(queue_config_, index, 2) : 0;
    RunWorkerQueue(execution, view.begin, view.end, view.stride, view.ready_depth, split, candidate_depth, fifo_count);
  }

  __aicore__ inline bool LoadReadyHandshakeMeta(ReadyHandshakeMeta *meta) {
    getReadyHandshakeMeta(this->runtimeConfigPtr, meta);
    return meta->ready_event != 0;
  }

  __aicore__ inline void CompleteDeviceReads(const ReadyHandshakeMeta &meta) {
#ifndef HMC_RUNTIME_CUBE
    if (!IsActiveVectorWorker()) {
      return;
    }
#endif
    TriggerEvent(meta.completion_event);
#ifndef HMC_RUNTIME_CUBE
    if (this->worker_id_ == 1) {
      WaitForDependency(meta.completion_event);
      if (meta.ready_event != 0) {
        InvocationProtocol::Publish(*static_cast<Derived *>(this), meta, true);
      }
    }
#endif
  }
  __aicore__ inline void WaitForDeviceReady(const ReadyHandshakeMeta &meta) {
#ifdef HMC_RUNTIME_CUBE
    WaitForReadyEvent(meta.ready_event);
#else
    if (!IsActiveVectorWorker()) {
      return;
    }
    if (this->worker_id_ == ReadyLeader()) {
      InvocationProtocol::Publish(*static_cast<Derived *>(this), meta, false);
    }
    WaitForReadyEvent(meta.ready_event);
#endif
  }

  __aicore__ inline void WaitForReadyEvent(uint32_t event) {
    // Admission is the head dependency of a FIFO. The individual task
    // dependencies and queues with a ready window keep their own waits.
    uint32_t interval = 0;
    if constexpr (QueueReadyInterval) {
      if (explicit_queues_ && !pull_protocol_) {
        const WorkerQueue view = getWorkerQueue(this->runtimeConfigPtr, CurrentWorkerIndex());
        if (!view.ready_depth && !view.wait_mode) interval = view.poll_interval_us;
      }
    }
    WaitForDependency(event, interval);
  }

  __aicore__ inline TaskId GetTaskIndex(uint32_t task_id) {
#ifdef HMC_RUNTIME_CUBE
    return cube_task_indexs.GetValue(task_id);
#else
    return vector_task_indexs.GetValue(task_id);
#endif
  }

  __aicore__ inline uint32_t GetVectorScheduleIndex() {
    if (WorkerPolicy == VectorWorkerPolicy::ALL || explicit_queues_) {
      return this->worker_id_ < this->active_vector_num ? this->worker_id_ : INVALID_VECTOR_SCHEDULE_INDEX;
    }
    return this->worker_id_ % 2 == 0 ? INVALID_VECTOR_SCHEDULE_INDEX : this->worker_id_ / 2;
  }

  __aicore__ inline bool IsActiveVectorWorker() const {
    if (WorkerPolicy == VectorWorkerPolicy::ALL || explicit_queues_) {
      return this->worker_id_ < this->active_vector_num;
    }
    return this->worker_id_ % VECTOR_WORKER_STRIDE != 0;
  }

  __aicore__ inline uint32_t ReadyLeader() const {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    return 1;
#else
    return this->active_vector_num == this->vector_num ? 0 : 1;
#endif
  }

  __aicore__ inline void AtomicAddForAllEventCounters(uint32_t event_index) {
#if defined(HMC_RUNTIME_CUBE) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // On arch35, the device cannot publish an L1 buffer to GM; preserve the original scalar atomic completion path.
    PipeBarrier<PIPE_ALL>();
    (void)AscendC::AtomicAdd<int32_t>(this->all_event_counters.GetPhyAddr(event_index), 1);
    PipeBarrier<PIPE_ALL>();
#else
    TPipe eventPipe;
#ifdef HMC_RUNTIME_CUBE
    TBuf<AscendC::TPosition::A1> eventBuffer;
#else
    TBuf<AscendC::TPosition::VECOUT> eventBuffer;
#endif
    eventPipe.InitBuffer(eventBuffer, DISPATCH_TOKEN_UB_SIZE);
    LocalTensor<int32_t> localSet = eventBuffer.GetWithOffset<int32_t>(EXP_TOKEN_COUNT_FLAG_CNT, 0);
#ifdef HMC_RUNTIME_CUBE
    SyncFunc<AscendC::HardEvent::S_MTE2>();
    DataCopy(localSet, this->atomic_add_values, EXP_TOKEN_COUNT_FLAG_CNT);
    SyncFunc<AscendC::HardEvent::MTE2_S>();
    AscendC::SetAtomicAdd<int32_t>();
    SyncFunc<AscendC::HardEvent::S_MTE2>();
    DataCopy(this->all_event_counters[event_index], localSet, EXP_TOKEN_COUNT_FLAG_CNT);
    SyncFunc<AscendC::HardEvent::MTE2_S>();
    AscendC::SetAtomicNone();
#else
    localSet.SetValue(0, 1);
    for (int32_t i = 1; i < EXP_TOKEN_COUNT_FLAG_CNT; ++i) {
      localSet.SetValue(i, 0);
    }
    AscendC::SetAtomicAdd<int32_t>();
    SyncFunc<AscendC::HardEvent::S_MTE3>();
    DataCopy(this->all_event_counters[event_index], localSet, EXP_TOKEN_COUNT_FLAG_CNT);
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    AscendC::SetAtomicNone();
#endif
    eventBuffer.FreeTensor(localSet);
    eventPipe.Destroy();
#endif
  }

  __aicore__ inline void CaptureTaskTensors(TaskId task_id, uint32_t phase) {
    MulticoreRuntime::CaptureTaskTensors(input_list[Derived::DIAGNOSTIC_IDX], input_list, task_id, phase, worker_id_);
  }

  __aicore__ inline void LoadTaskDescriptor(TaskId task_id, TaskDesc &task_desc) {
    if (task_id >= runtime_task_capacity) {
      AscendC::Trap();
    }
    if constexpr (DescriptorPolicy == TaskDescriptorPolicy::PHASE_ONLY) {
      auto tasks = reinterpret_cast<__gm__ TaskDesc *>(runtimeConfigPtr + getAllTasksOffset(runtimeConfigPtr));
      auto phase = tasks + task_id;
      if (phase->num_inputs != 0 || phase->num_outputs != 0 ||
          phase->trigger_event != EVENT_INVALID_ID || phase->dependent_event != EVENT_INVALID_ID) {
        AscendC::Trap();
      }
      task_desc.task_type = phase->task_type;
      task_desc.task_aicore_type = phase->task_aicore_type;
      task_desc.task_index = phase->task_index;
      task_desc.dependent_event = EVENT_INVALID_ID;
      task_desc.trigger_event = EVENT_INVALID_ID;
      task_desc.dependency_poll_interval_us = 0;
      return;
    }
    getTaskDesc(this->runtimeConfigPtr, &task_desc, task_id);
    if ((task_desc.dependent_event != EVENT_INVALID_ID &&
         (task_desc.dependent_event & ~EVENT_PAIR_FLAG) >= runtime_event_capacity) ||
        (task_desc.trigger_event != EVENT_INVALID_ID &&
         static_cast<uint64_t>(task_desc.trigger_event) + ATOMIC_ADD_VALUE_LEN > runtime_event_capacity)) {
      AscendC::Trap();
    }
  }

  __aicore__ inline void RecordTaskCompletion(TaskId task_id, const TaskDesc &task_desc, uint32_t owner_id,
                                               uint64_t compute_start, bool sparse, CycleTraceRecorder &recorder) {
    const uint64_t compute_end = sparse ? recorder.Stamp() : recorder.Now();
    uint32_t desc_id = getTaskProfileDescId(this->runtimeConfigPtr, task_id);
    if (desc_id == PROFILE_DESC_INVALID_ID) {
      desc_id = PROFILE_DESC_TASK_TYPE_BASE + static_cast<uint32_t>(task_desc.task_type);
    }
    if (sparse) {
      recorder.RecordSparse(desc_id, task_id, task_desc.task_index, owner_id, compute_start, compute_end);
    } else {
      recorder.Record(desc_id, task_id, task_desc.task_index, owner_id, compute_start, compute_end);
    }
  }

  template <bool AllowSparse = false>
  __aicore__ inline void ExecuteTask(TaskId task_id, DeviceDiagnosticMode mode, CycleTraceRecorder &recorder) {
    TaskDesc task_desc;
    LoadTaskDescriptor(task_id, task_desc);
    const bool profile = isTaskProfileMode(mode);
    const bool sparse = AllowSparse && mode == DeviceDiagnosticMode::WAVE_PROFILE;
    const bool dump = mode == DeviceDiagnosticMode::TASK_TENSOR_DUMP;
    const uint32_t owner_id = (profile || sparse) ? getTaskProfileOwnerId(this->runtimeConfigPtr, task_id) : 0;
    if (task_desc.dependent_event != EVENT_INVALID_ID) {
      const uint64_t start = profile ? recorder.Now() : 0;
      WaitForDependency(task_desc.dependent_event, task_desc.dependency_poll_interval_us);
      if (profile) {
        recorder.Record(Derived::PROFILE_DESC_WAIT_DEPENDENCY, task_id, task_desc.task_index, owner_id,
                        start, recorder.Now());
      }
    }
    if (dump) CaptureTaskTensors(task_id, TASK_DUMP_PHASE_BEFORE);
    const uint64_t compute_start = sparse ? recorder.Stamp() : (profile ? recorder.Now() : 0);
    static_cast<Derived *>(this)->ExecuteTaskKernel(task_desc, task_id, owner_id, profile ? &recorder : nullptr);
    if (task_desc.task_aicore_type == TaskAiCoreType::TASK_AICORE_MIX) {
      // Clean-Exit barrier: ensure all intra-core MIX DMA/FIX/V ops retire before event publication.
      PipeBarrier<PIPE_ALL>();
    }
    if (profile || sparse) {
      RecordTaskCompletion(task_id, task_desc, owner_id, compute_start, sparse, recorder);
    }
    if (dump) {
      PipeBarrier<PIPE_ALL>();
      CaptureTaskTensors(task_id, TASK_DUMP_PHASE_AFTER);
    }
    if (task_desc.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL && task_desc.trigger_event != EVENT_INVALID_ID) {
      const uint64_t start = profile ? recorder.Now() : 0;
      TriggerEvent(task_desc.trigger_event);
      if (profile) {
        recorder.Record(Derived::PROFILE_DESC_TRIGGER_EVENT, task_id, task_desc.task_index, owner_id,
                        start, recorder.Now());
      }
    }
  }

  __aicore__ inline void WaitForDependency(uint32_t event_index, uint32_t poll_interval_us = 0) {
    uint32_t next = EVENT_INVALID_ID;
    if (event_index & EVENT_PAIR_FLAG) {
      const auto pair = LoadEventPair(event_index);
      event_index = pair->first_event;
      next = pair->second_event;
    }
    while (event_index != EVENT_INVALID_ID) {
      WaitForEvent(event_index, poll_interval_us);
      event_index = next;
      next = EVENT_INVALID_ID;
    }
  }

  __aicore__ inline void WaitForEvent(uint32_t event_index, uint32_t poll_interval_us) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#ifdef HMC_RUNTIME_CUBE
    constexpr uint32_t default_poll_interval_us = InvocationProtocol::CUBE_DEPENDENCY_POLL_INTERVAL_US;
#else
    constexpr uint32_t default_poll_interval_us = InvocationProtocol::VECTOR_DEPENDENCY_POLL_INTERVAL_US;
#endif
#else
#ifdef HMC_RUNTIME_CUBE
    const uint32_t default_poll_interval_us = pull_protocol_ ? 10 : CUBE_EVENT_REFRESH_INTERVAL_UNITS;
#else
    const uint32_t default_poll_interval_us = pull_protocol_ ? 30 : VECTOR_EVENT_REFRESH_INTERVAL_UNITS;
#endif
#endif
    if (poll_interval_us == 0) {
      poll_interval_us = default_poll_interval_us;
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr int64_t cycles_per_us = SYSTEM_CYCLES_PER_US;
#else
    constexpr int64_t cycles_per_us = EVENT_REFRESH_TIME_UNIT_CYCLES;
#endif
    int32_t needed = all_event_num_triggers.GetValue(event_index);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
      all_event_counters[event_index]);
    int32_t current = all_event_counters.GetValue(event_index);
    PipeBarrier<PIPE_ALL>();
    int64_t previous_cycle = AscendC::GetSystemCycle();
    // Sub-microsecond polling when protocol/task explicitly sets poll_interval_us == 0
    // (250 system cycles ~= 0.25 us on Ascend 950DT, keeping HBM traffic < 1% while removing 150 us sleep stalls).
    const int64_t poll_cycles = (poll_interval_us == 0)
        ? 250
        : (static_cast<int64_t>(poll_interval_us) + 1) * cycles_per_us;
    while (current < needed) {
      int64_t elapsed_cycles = AscendC::GetSystemCycle() - previous_cycle;
      if (elapsed_cycles >= poll_cycles) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
          all_event_counters[event_index]);
        current = all_event_counters.GetValue(event_index);
        previous_cycle = AscendC::GetSystemCycle();
      }
    }
  }

  __aicore__ inline void TriggerEvent(uint32_t event_index) { AtomicAddForAllEventCounters(event_index); }

  bool pull_protocol_ = false;
  uint32_t worker_id_ = 0;
  bool explicit_queues_ = false;
  uint32_t grouped_matmul_group_list_offset_ = 0;
  uint32_t task_num = 0;
  uint32_t runtime_task_capacity = 0;
  uint32_t runtime_event_capacity = 0;
  int32_t vector_task_num = 0;
  int32_t cube_task_num = 0;

  GlobalTensor<int32_t> all_event_counters;
  GlobalTensor<int32_t> all_event_num_triggers;
  GlobalTensor<int32_t> atomic_add_values;
  GlobalTensor<int32_t> vector_task_indexs;
  GlobalTensor<int32_t> cube_task_indexs;

  __gm__ uint8_t *runtimeConfigPtr;
  __gm__ uint8_t *queue_config_;
  GM_ADDR *input_list = nullptr;
  int64_t core_num = 0;
  int64_t vector_num = 0;
  uint32_t active_vector_num = 0;

  static constexpr uint32_t INVALID_VECTOR_SCHEDULE_INDEX = 0xFFFFFFFF;
};

}  // namespace MulticoreRuntime

#undef HMC_RUNTIME_CUBE
#endif  // HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_WORKER_KERNEL_H_

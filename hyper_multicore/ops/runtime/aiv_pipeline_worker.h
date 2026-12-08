/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef MULTICORE_SCHEDULER_AIV_PIPELINE_WORKER_H
#define MULTICORE_SCHEDULER_AIV_PIPELINE_WORKER_H

#include "cycle_trace_recorder.h"
#include "kernel_operator.h"
#include "runtime_config.hpp"
#include "task_tensor_dump.h"

namespace MulticoreRuntime {

// The caller has already checked that the runtime header can be read.
__aicore__ inline bool holdsCycleProfileRecords(__gm__ uint8_t *runtime, GM_ADDR diagnostic_buffer,
                                               uint64_t diagnostic_buffer_bytes) {
  if (!isCycleProfileEnabled(runtime)) {
    return true;
  }
  if (diagnostic_buffer == nullptr ||
      reinterpret_cast<uint64_t>(diagnostic_buffer) % DIAGNOSTIC_BUFFER_ALIGNMENT != 0) {
    return false;
  }
  const uint64_t core_header_bytes = sizeof(CycleTraceCoreHeader);
  const uint64_t record_bytes = sizeof(CycleTraceRecord);
  const uint64_t aic_stride = core_header_bytes + getAicProfileRecordCapacity(runtime) * record_bytes;
  const uint64_t aiv_stride = core_header_bytes + getAivProfileRecordCapacity(runtime) * record_bytes;
  return getCubeWorkerCapacity(runtime) <= diagnostic_buffer_bytes / (aic_stride + 2 * aiv_stride);
}

/**
 * @brief Broadcast one ordered AIV task sequence to every active worker.
 *
 * Derived must provide ExecuteComputeKernel(TaskType, uint32_t). The second
 * argument is the descriptor's tiling-data offset; row ownership comes from
 * worker_id and remains unchanged across the complete sequence.
 */
template <typename Derived>
class AivPipelineWorkerBase {
 public:
  /**
   * @brief Bind the worker to the vector task queue of runtime_config.
   *
   * Returns false without reading past runtime_bytes unless that length holds
   * an aligned complete header, the layout it describes ends inside runtime_bytes and
   * the runtime address space, both task counts equal stage_count, and
   * stage_count fits the task capacity. The diagnostic address and view length
   * are used to check the record span for profiling and the destination span
   * for Task capture.
   */
  __aicore__ inline bool BindQueue(uint32_t worker_id, __gm__ uint8_t *runtime_config, uint64_t runtime_bytes,
                                   uint32_t stage_count, GM_ADDR diagnostic_buffer,
                                   uint64_t diagnostic_buffer_bytes) {
    if (runtime_config == nullptr || runtime_bytes < sizeof(RuntimeHeader) ||
        reinterpret_cast<uint64_t>(runtime_config) % RUNTIME_BUFFER_ALIGNMENT != 0) {
      return false;
    }
    const uint64_t task_capacity = getRuntimeTaskCapacity(runtime_config);
    const uint64_t vector_indexs_end = getVectorTaskIndexsEnd(runtime_config);
    if (vector_indexs_end >= RUNTIME_ADDRESS_SPACE_BYTES || vector_indexs_end > runtime_bytes) {
      return false;
    }
    if (stage_count > task_capacity || getTaskNum(runtime_config) != stage_count ||
        getTaskIndexNumByTaskType(runtime_config, TaskAiCoreType::TASK_AICORE_VECTOR) !=
          static_cast<int32_t>(stage_count) ||
        !holdsCycleProfileRecords(runtime_config, diagnostic_buffer, diagnostic_buffer_bytes)) {
      return false;
    }
    worker_id_ = worker_id;
    runtime_config_ = runtime_config;
    diagnostic_buffer_ = diagnostic_buffer;
    diagnostic_buffer_bytes_ = diagnostic_buffer_bytes;
    task_capacity_ = static_cast<uint32_t>(task_capacity);
    stage_count_ = stage_count;
    task_ids_ = reinterpret_cast<__gm__ int32_t *>(
      runtime_config + static_cast<uint32_t>(vector_indexs_end - task_capacity * INT32_T_SIZE));
    return true;
  }

  __aicore__ inline void Process() {
    if (getDiagnosticMode(runtime_config_) == DeviceDiagnosticMode::DISABLED) {
      ProcessFast();
      return;
    }
    if (getDiagnosticMode(runtime_config_) == DeviceDiagnosticMode::TASK_TENSOR_DUMP) {
      ProcessTaskDump();
      return;
    }
    if (isCycleProfileEnabled(runtime_config_)) {
      ProcessProfiled();
      return;
    }
    ProcessFast();
  }

 protected:
  __aicore__ inline void ProcessTaskDump() {
    GM_ADDR parameters[Derived::DIAGNOSTIC_PARAMETER_COUNT] = {};
    static_cast<Derived *>(this)->PopulateDiagnosticInputList(parameters);
    for (uint32_t stage = 0; stage < stage_count_; ++stage) {
      const uint32_t task_id = LoadTaskId(stage);
      CaptureTaskTensors(diagnostic_buffer_, parameters, task_id, TASK_DUMP_PHASE_BEFORE, worker_id_,
                           diagnostic_buffer_bytes_);
      ExecuteTask(task_id);
      AscendC::PipeBarrier<PIPE_ALL>();
      CaptureTaskTensors(diagnostic_buffer_, parameters, task_id, TASK_DUMP_PHASE_AFTER, worker_id_,
                           diagnostic_buffer_bytes_);
    }
  }

  __aicore__ inline void ProcessFast() {
    for (uint32_t stage = 0; stage < stage_count_; ++stage) {
      const uint32_t task_id = LoadTaskId(stage);
      ExecuteTask(task_id);
    }
  }

  __aicore__ inline void ProcessProfiled() {
    CycleTraceRecorder recorder;
    recorder.Init(worker_id_, diagnostic_buffer_, getAicProfileRecordCapacity(runtime_config_),
                  getAivProfileRecordCapacity(runtime_config_), getCubeWorkerCapacity(runtime_config_),
                  getDiagnosticMode(runtime_config_) == DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT);
    for (uint32_t stage = 0; stage < stage_count_; ++stage) {
      const uint32_t task_id = LoadTaskId(stage);
      const uint64_t start_cycle = recorder.Now();
      ExecuteTask(task_id);
      const uint64_t end_cycle = recorder.Now();
      recorder.Record(getTaskProfileDescId(runtime_config_, task_id), task_id, worker_id_, worker_id_, start_cycle,
                      end_cycle);
    }
  }

  __aicore__ inline uint32_t LoadTaskId(uint32_t stage) const {
    const int32_t task_id = task_ids_[stage];
    if (task_id < 0 || static_cast<uint32_t>(task_id) >= task_capacity_) {
      AscendC::Trap();
    }
    return static_cast<uint32_t>(task_id);
  }

  __aicore__ inline void ExecuteTask(uint32_t task_id) {
    const TaskType task_type = getTaskType(runtime_config_, task_id);
    const uint32_t tiling_offset = getTaskTilingDataOffset(runtime_config_, task_id);
    static_cast<Derived *>(this)->ExecuteComputeKernel(task_type, tiling_offset);
  }

  uint32_t worker_id_ = 0;
  uint32_t task_capacity_ = 0;
  uint32_t stage_count_ = 0;
  __gm__ uint8_t *runtime_config_ = nullptr;
  __gm__ int32_t *task_ids_ = nullptr;
  GM_ADDR diagnostic_buffer_ = nullptr;
  uint64_t diagnostic_buffer_bytes_ = 0;
};

}  // namespace MulticoreRuntime

#endif  // MULTICORE_SCHEDULER_AIV_PIPELINE_WORKER_H

// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_OPS_RUNTIME_MIXED_PIPELINE_WORKER_H_
#define HYPER_MULTICORE_OPS_RUNTIME_MIXED_PIPELINE_WORKER_H_

#include "kernel_operator.h"
#include "runtime_config.hpp"
#include "worker_ready_queue.h"

namespace MulticoreRuntime {

// Ordered mixed-core pipelines synchronize inside their stages. No runtime
// event counter storage or diagnostic buffers are bound on this path.
template <typename Dispatch>
struct MixedPipelineQueue {
  GM_ADDR config;
  __gm__ int32_t *indices;
  Dispatch &dispatch;

  __aicore__ inline uint32_t TaskAt(uint32_t position) const {
    const uint32_t id = indices[position];
    if (id >= getTaskNum(config)) AscendC::Trap();
    return id;
  }

  __aicore__ inline bool IsReady(uint32_t) const { return true; }
  __aicore__ inline void Wait(uint32_t) const { AscendC::Trap(); }

  __aicore__ inline void Execute(uint32_t id) {
    auto tasks = reinterpret_cast<__gm__ TaskDesc *>(config + getAllTasksOffset(config));
    dispatch(tasks[id].task_type, tasks[id].task_index);
  }
};

__aicore__ inline void ValidateMixedPipelineConfig(GM_ADDR config, uint64_t bytes, uint32_t cores) {
  if (config == nullptr || bytes < sizeof(RuntimeHeader) || bytes >= RUNTIME_ADDRESS_SPACE_BYTES ||
      reinterpret_cast<uint64_t>(config) % RUNTIME_BUFFER_ALIGNMENT != 0) {
    AscendC::Trap();
  }
  auto header = reinterpret_cast<__gm__ RuntimeHeader *>(config);
  if (header->task_capacity % RUNTIME_CAPACITY_ALIGNMENT != 0 ||
      header->event_capacity < MIN_EVENT_CAPACITY || header->event_capacity % RUNTIME_CAPACITY_ALIGNMENT != 0 ||
      header->protocol_version > RUNTIME_PROTOCOL_VERSION || header->num_workers != 2U * cores ||
      !usesExplicitWorkerQueues(config) || header->ready_event || header->completion_event ||
      header->diagnostic_mode || !isRuntimeTailValid(config, bytes, 0, false) ||
      getTaskNum(config) > getRuntimeTaskCapacity(config) ||
      !areTaskIndexCountsValid(config, getRuntimeTaskCapacity(config))) {
    AscendC::Trap();
  }
}

// The caller defines the ordered stages. Each job has one Cube and two
// Vector lanes, with the same job index in every stage.
struct MixedPipelinePlan {
  const TaskType *stages;
  uint32_t stageCount;
  uint32_t jobs;
};

template <typename Dispatch>
__aicore__ inline void ValidateMixedPipelineStages(const MixedPipelineQueue<Dispatch> &queue, const WorkerQueue &view,
                                                  TaskAiCoreType kind, const MixedPipelinePlan &plan) {
  // Validate the local queue before entering any collective stage. A
  // well-formed queue can still belong to a different pipeline or CP mode.
  const auto tasks = reinterpret_cast<__gm__ TaskDesc *>(queue.config + getAllTasksOffset(queue.config));
  const bool vectorLane = kind == TaskAiCoreType::TASK_AICORE_VECTOR;
  uint32_t stage = 0;
  for (uint32_t pos = view.begin; pos < view.end; pos += view.stride) {
    const auto &task = tasks[queue.TaskAt(pos)];
    const uint32_t job = vectorLane ? pos / 2U : pos;
    if (task.task_aicore_type != kind || task.task_split_num != plan.jobs ||
        task.task_type != plan.stages[stage] || task.task_index != job - stage * plan.jobs) {
      AscendC::Trap();
    }
    if (plan.stageCount > 1U) ++stage;
  }
}

template <typename Dispatch>
__aicore__ inline void RunMixedPipeline(GM_ADDR config, uint64_t bytes, uint32_t cores,
                                       uint32_t worker, const MixedPipelinePlan &plan, Dispatch dispatch) {
  ValidateMixedPipelineConfig(config, bytes, cores);
  auto kind = TaskAiCoreType::TASK_AICORE_CUBE;
  uint32_t offset = getCubeTaskIndexsOffset(config);
  if ASCEND_IS_AIV {
    worker += cores;
    kind = TaskAiCoreType::TASK_AICORE_VECTOR;
    offset = getVectorTaskIndexsOffset(config);
  }
  const auto view = getWorkerQueue(config, worker);
  const uint32_t cubeJobs = getTaskIndexNumByTaskType(config, TaskAiCoreType::TASK_AICORE_CUBE);
  const uint32_t vectorJobs = getTaskIndexNumByTaskType(config, TaskAiCoreType::TASK_AICORE_VECTOR);
  if ((plan.stageCount > 1U && plan.jobs != cores) || cubeJobs == 0 ||
      cubeJobs != static_cast<uint64_t>(plan.jobs) * plan.stageCount ||
      vectorJobs != 2ULL * cubeJobs || getTaskNum(config) != 3ULL * cubeJobs) {
    AscendC::Trap();
  }
  const uint32_t count = kind == TaskAiCoreType::TASK_AICORE_CUBE ? cubeJobs : vectorJobs;
  const uint32_t lane = kind == TaskAiCoreType::TASK_AICORE_CUBE ? worker : worker - cores;
  if (view.ready_depth != 0 || view.begin != (lane < count ? lane : count) || view.end != count ||
      view.stride != (kind == TaskAiCoreType::TASK_AICORE_CUBE ? cores : 2U * cores)) {
    AscendC::Trap();
  }
  MixedPipelineQueue<Dispatch> queue{config, reinterpret_cast<__gm__ int32_t *>(config + offset), dispatch};
  ValidateMixedPipelineStages(queue, view, kind, plan);
  RunWorkerQueue(queue, view.begin, view.end, view.stride, 0);
}

}  // namespace MulticoreRuntime
#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "kernel_operator.h"
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "hmc_sdk/runtime/task_ids.h"
#include "route_pipeline.h"
#include "hmc_sdk/runtime/aiv_pipeline_worker.h"

using namespace AscendC;  // NOLINT(build/namespaces)

namespace {

constexpr uint32_t kRouteStageCount = 10;

class RoutePipelineWorker : public MulticoreRuntime::AivPipelineWorkerBase<RoutePipelineWorker> {
 public:
  __aicore__ inline void Init(__gm__ float *logits, __gm__ float *text_bias, __gm__ float *vision_bias,
                              __gm__ bool *image_mask, __gm__ float *routing_weights, __gm__ int64_t *expert_indices,
                              __gm__ float *route_scores, __gm__ float *selected_scores,
                              __gm__ float *normalization_denominator, GM_ADDR user_workspace,
                              const HyperMegaGateRouteTilingData &tiling_data, uint64_t first_row, uint32_t row_count) {
    route_.Init(logits, text_bias, vision_bias, image_mask, tiling_data.useVisionBias != 0, routing_weights,
                expert_indices, route_scores, selected_scores, normalization_denominator, user_workspace,
                tiling_data.expertCount, tiling_data.topK, tiling_data.routedScalingFactor, tiling_data.batchRows,
                tiling_data.expertAlign, tiling_data.kAlign, tiling_data.sharedTmpBytes, tiling_data.scoreAOffset,
                tiling_data.topkValuesOffset, tiling_data.indicesI32Offset, tiling_data.rowSumOffset,
                &tiling_data.topkTiling, first_row, row_count);
  }

  __aicore__ inline void ExecuteComputeKernel(MulticoreRuntime::TaskType task_type, uint32_t tiling_offset) {
    const uint32_t stage =
      static_cast<uint32_t>(task_type) - static_cast<uint32_t>(MulticoreRuntime::TaskType::TASK_GATE_SOFTPLUS);
    if (stage != tiling_offset || stage >= kRouteStageCount) {
      Trap();
    }
    switch (task_type) {
      case MulticoreRuntime::TaskType::TASK_GATE_SOFTPLUS:
        route_.Softplus();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_SQRT:
        route_.SqrtScore();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_ADD_BIAS:
        route_.AddBias();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_TOPK:
        route_.TopKScore();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_GATHER:
        route_.GatherScore();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_REDUCE_SUM:
        route_.ReduceSelected();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_ADD_EPSILON:
        route_.AddEpsilon();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_DIV:
        route_.DivideSelected();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_MUL_SCALE:
        route_.ScaleSelected();
        break;
      case MulticoreRuntime::TaskType::TASK_GATE_CAST_INDEX:
        route_.CastIndices();
        break;
      default:
        Trap();
    }
  }

  static constexpr uint32_t DIAGNOSTIC_PARAMETER_COUNT = 11;
  __aicore__ inline void PopulateDiagnosticInputList(GM_ADDR *parameters) {
    route_.PopulateDiagnosticInputList(parameters);
  }

 private:
  HyperMegaGate::RoutePipeline route_;
};

}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_gate_route(GM_ADDR logits, GM_ADDR text_bias, GM_ADDR vision_bias,
                                                            GM_ADDR image_mask, GM_ADDR runtime_config,
                                                            GM_ADDR diagnostic_buffer, GM_ADDR routing_weights,
                                                            GM_ADDR expert_indices, GM_ADDR route_scores,
                                                            GM_ADDR selected_scores, GM_ADDR normalization_denominator,
                                                            GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(tiling_data, tiling);
  const uint32_t worker_id = GetBlockIdx();
  auto *runtime = reinterpret_cast<__gm__ uint8_t *>(runtime_config);
  RoutePipelineWorker worker;
  if (worker_id >= tiling_data.activeAivWorkerCount ||
      tiling_data.activeAivWorkerCount > tiling_data.aivWorkerSlotCapacity ||
      tiling_data.stageCount != kRouteStageCount ||
      !worker.BindQueue(worker_id, runtime, tiling_data.runtimeConfigBytes, kRouteStageCount, diagnostic_buffer,
                        tiling_data.diagnosticBufferBytes) ||
      tiling_data.activeAivWorkerCount > MulticoreRuntime::getNumWorkers(runtime)) {
    Trap();
  }

  const uint64_t first_row = static_cast<uint64_t>(worker_id) * tiling_data.rowsPerWorker;
  const uint64_t remaining = first_row < static_cast<uint64_t>(tiling_data.tokenCount)
                               ? static_cast<uint64_t>(tiling_data.tokenCount) - first_row
                               : 0;
  const uint32_t row_count =
    static_cast<uint32_t>(remaining < tiling_data.rowsPerWorker ? remaining : tiling_data.rowsPerWorker);
  GM_ADDR user_workspace = GetUserWorkspace(workspace);
  if (user_workspace == nullptr) {
    Trap();
  }

  worker.Init(reinterpret_cast<__gm__ float *>(logits), reinterpret_cast<__gm__ float *>(text_bias),
              reinterpret_cast<__gm__ float *>(vision_bias), reinterpret_cast<__gm__ bool *>(image_mask),
              reinterpret_cast<__gm__ float *>(routing_weights), reinterpret_cast<__gm__ int64_t *>(expert_indices),
              reinterpret_cast<__gm__ float *>(route_scores), reinterpret_cast<__gm__ float *>(selected_scores),
              reinterpret_cast<__gm__ float *>(normalization_denominator), user_workspace, tiling_data, first_row,
              row_count);
  worker.Process();
}

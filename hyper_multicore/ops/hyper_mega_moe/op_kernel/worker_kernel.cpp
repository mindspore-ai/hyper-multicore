/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file worker_kernel.cpp
 * @brief MoE-FFN forward — op-specific compute kernels + KernelWorker specialization.
 */

#include <cstddef>

#include "kernel_operator.h"
#include "common/mega_moe/activation.h"
#include "grouped_matmul/grouped_matmul.cpp"
#include "put_mem_signal/put_mem_signal_kernel.cpp"
#include "runtime/worker_kernel.h"
#include "common/mega_moe/invocation_protocol.h"
#include "common/mega_moe/transport.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_CUBE__)
#include "common/mega_moe/adapters/arch35/gmm/bf16_worker.h"
#endif
#include "common/mega_moe/task_options.h"
#include "common/mega_moe/routing_probabilities.h"
#include "common/mega_moe/bf16_replica_prefetch.h"

#include "common/mega_moe/classic_tasks.h"

using namespace AscendC;

namespace MulticoreRuntime {

class KernelWorker : public KernelWorkerBase<KernelWorker, VectorWorkerPolicy::LEGACY_ODD,
                                              RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                              MulticoreMoE::InvocationProtocol> {
 public:
  // input_list layout for hyper_mega_moe (forward):
  //   [23] = tiling params  [24] = all_event_counters  [25] = diagnostic_buffer  [16] = gmm_workspace
  static constexpr uint32_t TILING_IDX   = 23;
  static constexpr uint32_t EVENT_IDX    = 24;
  static constexpr uint32_t DIAGNOSTIC_IDX = 25;
  static constexpr uint32_t WORKSPACE_IDX = ProbabilityLayout::FORWARD_POSITION;
  using Tasks = ClassicTasks<false>;
  friend Tasks;

  __aicore__ inline void PrepareTasks(const ReadyHandshakeMeta &meta, bool has_ready, DeviceDiagnosticMode,
                                      CycleTraceRecorder &) {
    Tasks::Prepare(*this, meta, has_ready);
  }

  __aicore__ inline void RunForward() { Tasks::Run(*this); }

  __aicore__ inline void ExecuteComputeKernel(TaskDesc task_desc) {
    Tasks::Execute(*this, task_desc);
  }

 private:
  const __gm__ MulticoreMoE::ReplicaLaunch *replica_launch_ = nullptr;
  const __gm__ MulticoreMoE::FrozenExpertBank *frozen_bank_ = nullptr;
  CycleTraceRecorder *replica_trace_ = nullptr;

  __aicore__ inline void RunActivationTile(const TaskDesc &task, int64_t row, int64_t rows,
                                           GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
    const auto params = IsSituGluTask(task) ? ReadSituParameters(tiling) : SituParameters{};
    RunMoeActivationForward(task, input, output, rows, task.outputs[0].dim[1], tiling, params);
    if (GetMegaMoeActivationWeighting(task) == MegaMoeActivationWeighting::BEFORE_FC2) {
      const auto &aux = task.outputs[task.num_outputs - 1];
      RoutingProbabilityTile<DTYPE_DISPATCH_TARGET> operation;
      operation.Forward(
          output, ProbabilityPlane(input_list[aux.input_position], aux.dim[1], ProbabilityLayout::RECEIVED) +
                      row * sizeof(float), rows, task.outputs[0].dim[1]);
    }
  }

  __aicore__ inline void ExecuteGroupedMatmul(TaskDesc task_desc) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_CUBE__)
    if constexpr (AscendC::IsSameType<DTYPE_DISPATCH_TARGET, bfloat16_t>::value) {
      GET_TILING_DATA_MEMBER(GMMTilingData, mmTilingData, task_tiling, input_list[task_desc.tiling_data_position]);
      const uint32_t projection = task_desc.inputs[1].input_position == 5 ? 0 : 1;
      MulticoreBf16::ExecuteGmmTask<>(
          task_desc, input_list, this->core_num, task_tiling, replica_launch_, projection, nullptr, replica_trace_);
      return;
    }
#endif
    Tasks::DynamicGmm(*this, task_desc);
  }

  __aicore__ inline void ExecuteDynamicGroupedMatmul(
      const TaskDesc &task_desc, GlobalTensor<int64_t> &grouped_list_tensor, int64_t expert_num_single_rank,
      uint32_t data_index, int64_t start, int64_t value, bool batched, bool single_group) {
    if (value == 0) {
      return;
    }
    const uint32_t weight = task_desc.inputs[1].input_position;
    GM_ADDR tiling_data_addr = input_list[task_desc.tiling_data_position] + 2016 * AscendC::GetBlockIdx();
    GM_ADDR grouped_list_real = Tasks::PrepareGroupedMatmulInputs(
        grouped_list_tensor, this->runtimeConfigPtr + this->grouped_matmul_group_list_offset_, tiling_data_addr,
        expert_num_single_rank, data_index, value, batched, single_group, false);

    int64_t input_0_offset = GmmRowOffset(task_desc.inputs[0], start);
    int64_t output_0_offset = GmmRowOffset(task_desc.outputs[0], start);
    const int64_t matrix_bytes = static_cast<int64_t>(task_desc.inputs[1].dim[1]) *
        task_desc.inputs[1].dim[2] * task_desc.inputs[1].data_type;
    const int64_t weight_offset = single_group ? data_index * matrix_bytes : 0;
    GM_ADDR weight_base = input_list[weight] + weight_offset;
    if (weight == 5 || weight == 9) {
      weight_base = MulticoreMoE::BankWeight(weight_base, matrix_bytes, data_index, weight == 5 ? 0 : 1,
          replica_launch_, frozen_bank_, single_group, replica_trace_, task_desc.profile_owner_id);
    }
    grouped_matmul(input_list[task_desc.inputs[0].input_position] + input_0_offset,
                   weight_base, nullptr, nullptr, nullptr,
                   nullptr, nullptr, grouped_list_real, nullptr,
                   input_list[task_desc.outputs[0].input_position] + output_0_offset, input_list[WORKSPACE_IDX],
                   tiling_data_addr, task_desc.inputs[0].transpose_flag == 1,
                   task_desc.inputs[1].transpose_flag == 1);
  }
};

}  // namespace MulticoreRuntime

extern "C" inline __aicore__ void worker_kernel(uint32_t worker_id, __gm__ uint8_t *runtimeConfigPtr,
                                                GM_ADDR *input_list) {
  MulticoreRuntime::KernelWorker worker;
  worker.Init(worker_id, runtimeConfigPtr, input_list);
  worker.RunForward();
}

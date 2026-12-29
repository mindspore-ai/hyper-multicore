/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "kda_decode_fast.h"

using namespace AscendC;  // NOLINT(build/namespaces)

#include "runtime/worker_kernel.h"

namespace {
using namespace MulticoreRuntime;
using namespace AscendC;

class KdaWorker : public KernelWorkerBase<KdaWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                           LocalInvocationProtocol, false, TaskDescriptorPolicy::PHASE_ONLY> {
 public:
  using Tiling = HyperMegaKdaDecodeTilingData;
  static constexpr uint32_t TILING_IDX = 20;
  static constexpr uint32_t EVENT_IDX = 22;
  static constexpr uint32_t DIAGNOSTIC_IDX = 21;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = offsetof(Tiling, scheduleBytes);
  const Tiling *t = nullptr;
  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    GM_ADDR *io = this->input_list;
    const uint32_t id = task.task_index;
    if (id != this->worker_id_) AscendC::Trap();
    using namespace MulticoreKdaDecode;
    if (task.task_type != TaskType::TASK_KDA_DECODE) AscendC::Trap();
    if ASCEND_IS_AIV { RunDecodeSinglePhaseAiv(id, io, t); }
    if ASCEND_IS_AIC { RunDecodeSinglePhaseAic(id, io, t); }
  }
};
}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda_decode(
    GM_ADDR q_new, GM_ADDR k_new, GM_ADDR v_new, GM_ADDR fb_new, GM_ADDR beta_new, GM_ADDR g_new,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR h_pool, GM_ADDR tail_qkv, GM_ADDR chunk_cache,
    GM_ADDR slot_indices, GM_ADDR chunk_pos, GM_ADDR token_offsets, GM_ADDR runtime_config, GM_ADDR diagnostic_buffer, GM_ADDR local_events,
    GM_ADDR o_normed_out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = GetUserWorkspace(workspace);
  GM_ADDR bindings[] = {
      q_new, k_new, v_new, fb_new, beta_new, g_new,
      w_conv_q, w_conv_k, w_conv_v,
      a_log, dt_bias, o_norm_weight,
      h_pool, tail_qkv, chunk_cache,
      slot_indices, chunk_pos, token_offsets,
      o_normed_out, userWorkspace, tiling, diagnostic_buffer, local_events};
  if (MulticoreRuntime::getNumWorkers(runtime_config) != 2U * tilingData.numCubeCores) AscendC::Trap();
  KdaWorker worker;
  worker.t = &tilingData;
  worker.Init(GetBlockIdx(), runtime_config, bindings);
  worker.Process();
}

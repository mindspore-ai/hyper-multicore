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
#include "lib/matmul_intf.h"
#include "kda_cp1_fast.h"

extern "C" __global__ __aicore__ void hyper_mega_kda(
    GM_ADDR hidden_states, GM_ADDR w_q, GM_ADDR w_k, GM_ADDR w_v,
    GM_ADDR w_fa, GM_ADDR w_fb, GM_ADDR w_b, GM_ADDR w_ga, GM_ADDR w_gb,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight, GM_ADDR w_o,
    GM_ADDR comm_send_buf, GM_ADDR comm_recv_buf,
    GM_ADDR runtime_config, GM_ADDR all_event_counters, GM_ADDR diagnostic_buffer,
    GM_ADDR bwd_cache, GM_ADDR varlen_meta, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
  GM_ADDR inputList[26] = {
      hidden_states, w_q, w_k, w_v, w_fa, w_fb, w_b, w_ga, w_gb,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight, w_o,
      comm_send_buf, comm_recv_buf, runtime_config, all_event_counters, diagnostic_buffer,
      bwd_cache, varlen_meta, out, userWorkspace, tiling};
  if (tilingData.cpSize == 1U) {
    MulticoreKda::RunCp1FastPath(AscendC::GetBlockIdx(), inputList, &tilingData);
    return;
  }
  if (tilingData.cpMode == 1U || tilingData.cpMode == 2U) {
    MulticoreKda::RunStatePassingCpFastPath(AscendC::GetBlockIdx(), inputList, &tilingData);
  }
}

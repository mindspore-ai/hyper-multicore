/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 */
#include "kernel_operator.h"
#include "kda_decode_fast.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void hyper_mega_kda_decode(
    GM_ADDR q_new, GM_ADDR k_new, GM_ADDR v_new, GM_ADDR fb_new, GM_ADDR beta_new, GM_ADDR g_new,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR h_pool, GM_ADDR tail_qkv, GM_ADDR chunk_cache,
    GM_ADDR slot_indices, GM_ADDR chunk_pos, GM_ADDR token_offsets,
    GM_ADDR o_normed_out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = GetUserWorkspace(workspace);
  GM_ADDR in[20] = {
      q_new, k_new, v_new, fb_new, beta_new, g_new,
      w_conv_q, w_conv_k, w_conv_v,
      a_log, dt_bias, o_norm_weight,
      h_pool, tail_qkv, chunk_cache,
      slot_indices, chunk_pos, token_offsets,
      o_normed_out, userWorkspace};
  MulticoreKdaDecode::RunBatchedDecodeFastPath(GetBlockIdx(), in, &tilingData);
}

/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "csrc/cached_op_api.h"

namespace {

at::Tensor &MegaKdaNpu(
    const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &cu_seqlens, const at::Tensor &chunk_indices,
    const at::Tensor &kda_tiling_table, const at::Tensor &runtime_config,
    at::Tensor &all_event_counters, at::Tensor &diagnostic_buffer,
    at::Tensor &bwd_cache,
    const at::Tensor &initial_state, const at::Tensor &conv_state,
    at::Tensor &final_state_out, at::Tensor &final_conv_out,
    at::Tensor &comm_send_buf, at::Tensor &comm_recv_buf,
    const at::Tensor &hidden_states, const at::Tensor &w_g_proj,
    at::Tensor &out,
    int64_t num_cube_cores, int64_t num_heads, int64_t seq_len,
    int64_t total_chunks, int64_t save_mode,
    int64_t seq_num, int64_t cp_size, int64_t cp_rank) {
  const c10::DeviceGuard device_guard(q_in.device());
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKda,
      q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v,
      a_log, dt_bias, o_norm_weight,
      cu_seqlens, chunk_indices,
      kda_tiling_table, runtime_config,
      all_event_counters, diagnostic_buffer, bwd_cache,
      initial_state, conv_state, final_state_out, final_conv_out,
      comm_send_buf, comm_recv_buf,
      hidden_states, w_g_proj,
      num_cube_cores, num_heads, seq_len, total_chunks, save_mode,
      seq_num, cp_size, cp_rank,
      out);
  return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "mega_kda("
      "  Tensor q_in, Tensor k_in, Tensor v_in, Tensor g_in, Tensor beta_in, Tensor(g!) g_out,"
      "  Tensor w_conv_q, Tensor w_conv_k, Tensor w_conv_v,"
      "  Tensor a_log, Tensor dt_bias, Tensor o_norm_weight,"
      "  Tensor cu_seqlens, Tensor chunk_indices,"
      "  Tensor kda_tiling_table, Tensor runtime_config,"
      "  Tensor(e!) all_event_counters, Tensor(d!) diagnostic_buffer, Tensor(c!) bwd_cache,"
      "  Tensor initial_state, Tensor conv_state,"
      "  Tensor(f!) final_state_out, Tensor(v!) final_conv_out,"
      "  Tensor(s!) comm_send_buf, Tensor(r!) comm_recv_buf,"
      "  Tensor hidden_states, Tensor w_g_proj,"
      "  Tensor(o!) out,"
      "  int num_cube_cores, int num_heads, int seq_len, int total_chunks, int save_mode,"
      "  int seq_num, int cp_size, int cp_rank"
      ") -> Tensor(o!)");
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_kda", &MegaKdaNpu);
}

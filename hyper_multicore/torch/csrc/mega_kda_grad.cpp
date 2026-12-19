/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "csrc/cached_op_api.h"

namespace {

at::Tensor &MegaKdaGradNpu(
    const at::Tensor &d_out,
    const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &cu_seqlens, const at::Tensor &chunk_indices,
    const at::Tensor &kda_tiling_table, const at::Tensor &runtime_config,
    at::Tensor &all_event_counters, at::Tensor &diagnostic_buffer,
    const at::Tensor &bwd_cache,
    const at::Tensor &dht, at::Tensor &dh0_out,
    at::Tensor &comm_send_buf, at::Tensor &comm_recv_buf,
    const at::Tensor &hidden_states, const at::Tensor &w_g_proj,
    const at::Tensor &d_y_o, const at::Tensor &o_core_in,
    at::Tensor &d_q_in, at::Tensor &d_k_in, at::Tensor &d_v_in,
    at::Tensor &d_g_in, at::Tensor &d_beta_in, at::Tensor &d_g_out,
    at::Tensor &d_w_conv_q, at::Tensor &d_w_conv_k, at::Tensor &d_w_conv_v,
    at::Tensor &d_a_log, at::Tensor &d_dt_bias, at::Tensor &d_o_norm_weight,
    at::Tensor &d_x_g, at::Tensor &d_w_g, at::Tensor &d_w_o,
    int64_t num_cube_cores, int64_t num_heads, int64_t seq_len,
    int64_t total_chunks, int64_t save_mode,
    int64_t seq_num, int64_t cp_size, int64_t cp_rank) {
  const c10::DeviceGuard device_guard(q_in.device());
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKdaGrad,
      d_out, q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v,
      a_log, dt_bias, o_norm_weight,
      cu_seqlens, chunk_indices,
      kda_tiling_table, runtime_config,
      all_event_counters, diagnostic_buffer, bwd_cache,
      dht, dh0_out, comm_send_buf, comm_recv_buf,
      hidden_states, w_g_proj, d_y_o, o_core_in,
      num_cube_cores, num_heads, seq_len, total_chunks, save_mode,
      seq_num, cp_size, cp_rank,
      d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
      d_w_conv_q, d_w_conv_k, d_w_conv_v, d_a_log, d_dt_bias, d_o_norm_weight,
      d_x_g, d_w_g, d_w_o);
  return d_q_in;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "mega_kda_grad("
      "  Tensor d_out,"
      "  Tensor q_in, Tensor k_in, Tensor v_in, Tensor g_in, Tensor beta_in, Tensor g_out,"
      "  Tensor w_conv_q, Tensor w_conv_k, Tensor w_conv_v,"
      "  Tensor a_log, Tensor dt_bias, Tensor o_norm_weight,"
      "  Tensor cu_seqlens, Tensor chunk_indices,"
      "  Tensor kda_tiling_table, Tensor runtime_config,"
      "  Tensor(e!) all_event_counters, Tensor(d!) diagnostic_buffer, Tensor bwd_cache,"
      "  Tensor dht, Tensor(z!) dh0_out,"
      "  Tensor(s!) comm_send_buf, Tensor(r!) comm_recv_buf,"
      "  Tensor hidden_states, Tensor w_g_proj,"
      "  Tensor d_y_o, Tensor o_core_in,"
      "  Tensor(q!) d_q_in, Tensor(k!) d_k_in, Tensor(v!) d_v_in,"
      "  Tensor(g!) d_g_in, Tensor(b!) d_beta_in, Tensor(o!) d_g_out,"
      "  Tensor(w0!) d_w_conv_q, Tensor(w1!) d_w_conv_k, Tensor(w2!) d_w_conv_v,"
      "  Tensor(a!) d_a_log, Tensor(t!) d_dt_bias, Tensor(n!) d_o_norm_weight,"
      "  Tensor(xg!) d_x_g, Tensor(wg!) d_w_g, Tensor(wo!) d_w_o,"
      "  int num_cube_cores, int num_heads, int seq_len, int total_chunks, int save_mode,"
      "  int seq_num, int cp_size, int cp_rank"
      ") -> Tensor(q!)");
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_kda_grad", &MegaKdaGradNpu);
}

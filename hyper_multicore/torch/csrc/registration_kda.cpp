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

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "mega_kda("
      "  Tensor q_in, Tensor k_in, Tensor v_in,"
      "  Tensor(j!) g_in, Tensor(k!) beta_in, Tensor(l!) g_out,"
      "  Tensor w_conv_q, Tensor w_conv_k, Tensor w_conv_v,"
      "  Tensor a_log, Tensor dt_bias, Tensor o_norm_weight,"
      "  Tensor(b!) comm_send_buf, Tensor(c!) comm_recv_buf,"
      "  Tensor runtime_config, Tensor(d!) all_event_counters, Tensor(e!) diagnostic_buffer,"
      "  Tensor(f!) bwd_cache,"
      "  Tensor varlen_meta, Tensor local_events,"
      "  Tensor(a!) out,"
      "  int num_heads, int head_dim, int chunk_size, int cp_size, int cp_rank,"
      "  int head_groups, int num_segs, bool has_lower_bound,"
      "  float lower_bound, float norm_eps, float scale, int cp_mode, bool save_for_bwd, bool has_varlen, bool prefix_replay,"
      "  Tensor[]? projection=None"
      ") -> Tensor(a!)");

  m.def(
      "mega_kda_grad("
      "  Tensor d_o_normed,"
      "  Tensor q_in, Tensor k_in, Tensor v_in, Tensor g_in, Tensor beta_in, Tensor g_out,"
      "  Tensor w_conv_q, Tensor w_conv_k, Tensor w_conv_v,"
      "  Tensor a_log, Tensor dt_bias, Tensor o_norm_weight,"
      "  Tensor bwd_cache, Tensor(a!) comm_send_buf, Tensor(b!) comm_recv_buf, Tensor(c!) all_event_counters,"
      "  Tensor varlen_meta, Tensor runtime_config, Tensor diagnostic, Tensor local_events,"
      "  int num_heads, int head_dim, int chunk_size, int cp_size, int cp_rank, int cp_mode,"
      "  bool has_lower_bound, float lower_bound, float norm_eps, float scale, bool has_varlen"
      ") -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");

  m.def(
      "mega_kda_decode("
      "  Tensor q_new, Tensor k_new, Tensor v_new, Tensor fb_new, Tensor beta_new, Tensor g_new,"
      "  Tensor w_conv_q, Tensor w_conv_k, Tensor w_conv_v,"
      "  Tensor a_log, Tensor dt_bias, Tensor o_norm_weight,"
      "  Tensor(a!) h_pool, Tensor(b!) tail_qkv, Tensor(c!) chunk_cache,"
      "  Tensor slot_indices, Tensor chunk_pos, Tensor token_offsets, Tensor runtime_config, Tensor diagnostic, Tensor local_events,"
      "  int num_heads, int head_dim, bool has_lower_bound,"
      "  float lower_bound, float norm_eps, float scale"
      ") -> Tensor");
}

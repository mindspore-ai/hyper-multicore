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

#include <acl/acl.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <tuple>

#include "csrc/cached_op_api.h"

namespace {

using GradOutputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                               at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

constexpr int64_t kArch2201 = 2201;
constexpr size_t kArchCacheSlots = 64;
std::array<std::atomic<int64_t>, kArchCacheSlots> g_cached_npu_arch{};

void CheckNpuArch22(const c10::Device &dev, const char *op) {
  TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1, op, ": expected NPU device, got ", dev);
  const int32_t idx = static_cast<int32_t>(dev.index());
  if (idx >= 0 && static_cast<size_t>(idx) < kArchCacheSlots) {
    const int64_t cached = g_cached_npu_arch[static_cast<size_t>(idx)].load(std::memory_order_relaxed);
    if (cached == kArch2201) {
      return;
    }
  }
  int64_t npu_arch = 0;
  constexpr auto kNpuArchAttribute = static_cast<aclrtDevAttr>(601);
  const auto status = aclrtGetDeviceInfo(idx, kNpuArchAttribute, &npu_arch);
  TORCH_CHECK(status == ACL_SUCCESS, op, ": cannot query NPU architecture for device ", idx, ": ", status);
  if (idx >= 0 && static_cast<size_t>(idx) < kArchCacheSlots) {
    g_cached_npu_arch[static_cast<size_t>(idx)].store(npu_arch, std::memory_order_relaxed);
  }
  TORCH_CHECK(npu_arch == kArch2201, op,
              ": MegaKDA operators require arch22 (Ascend 910B / 910_93), got npu_arch=", npu_arch);
}

void CheckTensorAccess(const at::Tensor &t, const c10::Device &dev, at::ScalarType dtype,
                       const char *op, const char *name) {
  TORCH_CHECK(t.device() == dev, op, ": ", name, " must be on device ", dev);
  TORCH_CHECK(t.scalar_type() == dtype, op, ": ", name, " has unexpected dtype");
  TORCH_CHECK(t.is_contiguous() && t.storage_offset() == 0, op, ": ", name,
              " must be contiguous with storage_offset == 0");
}

void CheckMinNumel(const at::Tensor &t, int64_t min_elems, const char *op, const char *name) {
  TORCH_CHECK(t.numel() >= min_elems, op, ": ", name, " numel ", t.numel(), " < required ", min_elems);
}

void CheckNoOverlapList(const at::Tensor &mutated, std::initializer_list<const at::Tensor *> others) {
  for (const auto *other : others) {
    at::assert_no_overlap(mutated, *other);
  }
}

int64_t ProjectionWidth(const char *op, int64_t num_heads, int64_t head_dim) {
  TORCH_CHECK(num_heads > 0 && num_heads <= 1024 && (num_heads & 1) == 0 && head_dim == 128, op,
              ": requires positive even num_heads <= 1024 and head_dim == 128");
  return num_heads * head_dim;
}

void CheckRows(const at::Tensor &t, int64_t rows, int64_t width, const char *op, bool allow_batch = true) {
  TORCH_CHECK(rows > 0 && rows <= std::numeric_limits<int64_t>::max() / width, op, ": invalid row count ", rows);
  TORCH_CHECK((t.dim() == 2 || (allow_batch && t.dim() == 3 && t.size(0) == 1)) &&
                  t.size(-2) == rows && t.size(-1) == width,
              op, ": expected ", rows, " rows with trailing dim ", width, ", got ", t.sizes());
}

void CheckScalars(const char *op, bool has_lower_bound, double lower_bound, double norm_eps, double scale) {
  TORCH_CHECK(!has_lower_bound || lower_bound <= 0.0, op, ": lower_bound must be non-positive");
  TORCH_CHECK(std::isfinite(lower_bound) && std::isfinite(norm_eps) && norm_eps > 0.0 &&
              std::isfinite(scale), op, ": scalar attributes must be finite (norm_eps > 0)");
}

int64_t ExtractFwdSeqLocal(const at::Tensor &q_in) {
  if (q_in.dim() == 3 && q_in.size(0) == 1 && q_in.size(1) > 0) {
    return q_in.size(1);
  }
  if (q_in.dim() == 2 && q_in.size(0) > 0) {
    return q_in.size(0);
  }
  TORCH_CHECK(false, "mega_kda: q_in must be 2D [S, H*d] or 3D [1, S, H*d] with positive S");
}

void ValidateFwdInputs(
    const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &comm_send_buf, const at::Tensor &comm_recv_buf,
    const at::Tensor &runtime_config, const at::Tensor &all_event_counters,
    const at::Tensor &diagnostic_buffer, const at::Tensor &bwd_cache,
    const at::Tensor &varlen_meta, const at::Tensor &out,
    int64_t num_heads, int64_t head_dim, int64_t cp_size, bool save_for_bwd) {
  const auto dev = q_in.device();
  for (const auto *t : {&q_in, &k_in, &v_in, &g_in, &beta_in, &g_out,
                        &w_conv_q, &w_conv_k, &w_conv_v, &o_norm_weight, &out}) {
    CheckTensorAccess(*t, dev, at::kBFloat16, "mega_kda", "bf16_tensor");
  }
  CheckTensorAccess(a_log, dev, at::kFloat, "mega_kda", "a_log");
  CheckTensorAccess(dt_bias, dev, at::kFloat, "mega_kda", "dt_bias");
  for (const auto *t : {&comm_send_buf, &comm_recv_buf, &runtime_config, &bwd_cache}) {
    CheckTensorAccess(*t, dev, at::kByte, "mega_kda", "uint8_buffer");
  }
  for (const auto *t : {&all_event_counters, &diagnostic_buffer, &varlen_meta}) {
    CheckTensorAccess(*t, dev, at::kInt, "mega_kda", "int32_buffer");
  }
  const int64_t seq_local = ExtractFwdSeqLocal(q_in);
  const int64_t proj_dim = ProjectionWidth("mega_kda", num_heads, head_dim);
  for (const auto *t : {&q_in, &k_in, &v_in, &g_in, &g_out, &out}) {
    CheckRows(*t, seq_local, proj_dim, "mega_kda");
  }
  CheckRows(beta_in, seq_local, num_heads, "mega_kda beta");
  if (cp_size > 1) {
    at::assert_no_overlap(comm_send_buf, comm_recv_buf);
    at::assert_no_overlap(comm_send_buf, all_event_counters);
    at::assert_no_overlap(comm_recv_buf, all_event_counters);
  }
  if (save_for_bwd) {
    CheckNoOverlapList(bwd_cache, {&q_in, &k_in, &v_in, &g_in, &beta_in, &g_out, &w_conv_q, &w_conv_k,
                                   &w_conv_v, &a_log, &dt_bias, &o_norm_weight, &runtime_config, &varlen_meta});
    if (cp_size > 1) {
      CheckNoOverlapList(bwd_cache, {&comm_send_buf, &comm_recv_buf, &all_event_counters});
    }
  }
  for (const auto *t : {&w_conv_q, &w_conv_k, &w_conv_v}) {
    CheckMinNumel(*t, proj_dim * 4, "mega_kda", "conv_weight");
  }
  CheckMinNumel(a_log, num_heads, "mega_kda", "a_log");
  CheckMinNumel(dt_bias, proj_dim, "mega_kda", "dt_bias");
  CheckMinNumel(o_norm_weight, head_dim, "mega_kda", "o_norm_weight");
  CheckNoOverlapList(out, {&q_in, &k_in, &v_in, &g_in, &beta_in, &g_out, &w_conv_q, &w_conv_k, &w_conv_v,
                           &a_log, &dt_bias, &o_norm_weight, &comm_send_buf, &comm_recv_buf,
                           &bwd_cache, &varlen_meta, &all_event_counters, &runtime_config});
}

void ValidateGradInputs(
    const at::Tensor &d_o_normed, const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &bwd_cache, const at::Tensor &comm_send_buf, const at::Tensor &comm_recv_buf,
    const at::Tensor &all_event_counters, const at::Tensor &varlen_meta,
    int64_t num_heads, int64_t head_dim, int64_t cp_size) {
  TORCH_CHECK(d_o_normed.dim() == 2 || (d_o_normed.dim() == 3 && d_o_normed.size(0) == 1),
              "mega_kda_grad: d_o_normed must be 2D [S, H*d] or 3D [1, S, H*d]");
  const auto dev = d_o_normed.device();
  for (const auto *t : {&d_o_normed, &q_in, &k_in, &v_in, &g_in, &beta_in, &g_out,
                        &w_conv_q, &w_conv_k, &w_conv_v, &o_norm_weight}) {
    CheckTensorAccess(*t, dev, at::kBFloat16, "mega_kda_grad", "bf16_tensor");
  }
  CheckTensorAccess(a_log, dev, at::kFloat, "mega_kda_grad", "a_log");
  CheckTensorAccess(dt_bias, dev, at::kFloat, "mega_kda_grad", "dt_bias");
  for (const auto *t : {&bwd_cache, &comm_send_buf, &comm_recv_buf}) {
    CheckTensorAccess(*t, dev, at::kByte, "mega_kda_grad", "uint8_buffer");
  }
  CheckTensorAccess(all_event_counters, dev, at::kInt, "mega_kda_grad", "all_event_counters");
  CheckTensorAccess(varlen_meta, dev, at::kInt, "mega_kda_grad", "varlen_meta");
  const int64_t s_local = (d_o_normed.dim() == 3) ? d_o_normed.size(1) : d_o_normed.size(0);
  const int64_t proj_dim = ProjectionWidth("mega_kda_grad", num_heads, head_dim);
  for (const auto *t : {&d_o_normed, &q_in, &k_in, &v_in, &g_in, &g_out}) {
    CheckRows(*t, s_local, proj_dim, "mega_kda_grad");
  }
  CheckRows(beta_in, s_local, num_heads, "mega_kda_grad beta");
  for (const auto *t : {&w_conv_q, &w_conv_k, &w_conv_v}) {
    CheckMinNumel(*t, proj_dim * 4, "mega_kda_grad", "conv_weight");
  }
  CheckMinNumel(a_log, num_heads, "mega_kda_grad", "a_log");
  CheckMinNumel(dt_bias, proj_dim, "mega_kda_grad", "dt_bias");
  CheckMinNumel(o_norm_weight, head_dim, "mega_kda_grad", "o_norm_weight");
  if (cp_size > 1) {
    at::assert_no_overlap(comm_send_buf, comm_recv_buf);
    at::assert_no_overlap(bwd_cache, all_event_counters);
    CheckNoOverlapList(comm_send_buf, {&bwd_cache, &all_event_counters});
    CheckNoOverlapList(comm_recv_buf, {&bwd_cache, &all_event_counters});
  }
}

void ValidateDecodeInputs(
    const at::Tensor &q_new, const at::Tensor &k_new, const at::Tensor &v_new,
    const at::Tensor &fb_new, const at::Tensor &beta_new, const at::Tensor &g_new,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &h_pool, const at::Tensor &tail_qkv, const at::Tensor &chunk_cache,
    const at::Tensor &slot_indices, const at::Tensor &chunk_pos, const at::Tensor &token_offsets,
    int64_t num_heads, int64_t head_dim) {
  const int64_t proj_dim = ProjectionWidth("mega_kda_decode", num_heads, head_dim);
  TORCH_CHECK(q_new.dim() == 2 && q_new.size(0) > 0 && q_new.size(1) == proj_dim,
              "mega_kda_decode: q_new must have shape [T, H*d]");
  const auto dev = q_new.device();
  for (const auto *t : {&q_new, &k_new, &v_new, &fb_new, &beta_new, &g_new,
                        &w_conv_q, &w_conv_k, &w_conv_v, &o_norm_weight, &tail_qkv}) {
    CheckTensorAccess(*t, dev, at::kBFloat16, "mega_kda_decode", "bf16_tensor");
  }
  for (const auto *t : {&a_log, &dt_bias, &h_pool, &chunk_cache}) {
    CheckTensorAccess(*t, dev, at::kFloat, "mega_kda_decode", "fp32_tensor");
  }
  for (const auto *t : {&slot_indices, &chunk_pos, &token_offsets}) {
    CheckTensorAccess(*t, dev, at::kInt, "mega_kda_decode", "int32_index");
  }
  const int64_t total_tokens = q_new.size(0);
  for (const auto *t : {&k_new, &v_new, &fb_new, &g_new}) {
    CheckRows(*t, total_tokens, proj_dim, "mega_kda_decode", false);
  }
  CheckRows(beta_new, total_tokens, num_heads, "mega_kda_decode beta", false);
  for (const auto *t : {&w_conv_q, &w_conv_k, &w_conv_v}) {
    CheckMinNumel(*t, proj_dim * 4, "mega_kda_decode", "conv_weight");
  }
  CheckMinNumel(a_log, num_heads, "mega_kda_decode", "a_log");
  CheckMinNumel(dt_bias, proj_dim, "mega_kda_decode", "dt_bias");
  CheckMinNumel(o_norm_weight, head_dim, "mega_kda_decode", "o_norm_weight");
  at::assert_no_overlap(h_pool, tail_qkv);
  at::assert_no_overlap(h_pool, chunk_cache);
  at::assert_no_overlap(tail_qkv, chunk_cache);
  for (const auto *pool_buf : {&h_pool, &tail_qkv, &chunk_cache}) {
    CheckNoOverlapList(*pool_buf, {&q_new, &k_new, &v_new, &fb_new, &beta_new, &g_new,
                                   &w_conv_q, &w_conv_k, &w_conv_v, &a_log, &dt_bias, &o_norm_weight,
                                   &slot_indices, &chunk_pos, &token_offsets});
  }
}

GradOutputs AllocateGradOutputs(const at::Tensor &d_o_normed, int64_t num_heads, int64_t head_dim) {
  TORCH_CHECK(d_o_normed.dim() == 2 || (d_o_normed.dim() == 3 && d_o_normed.size(0) == 1),
              "mega_kda_grad: d_o_normed must be 2D or [1, S, H*d]");
  const int64_t s_local = (d_o_normed.dim() == 3) ? d_o_normed.size(1) : d_o_normed.size(0);
  const int64_t proj_dim = ProjectionWidth("mega_kda_grad", num_heads, head_dim);
  CheckRows(d_o_normed, s_local, proj_dim, "mega_kda_grad");
  const auto bf16_opts = d_o_normed.options().dtype(at::kBFloat16);
  const auto fp32_opts = d_o_normed.options().dtype(at::kFloat);
  return std::make_tuple(
      at::empty({s_local, proj_dim}, bf16_opts), at::empty({s_local, proj_dim}, bf16_opts),
      at::empty({s_local, proj_dim}, bf16_opts), at::empty({s_local, proj_dim}, bf16_opts),
      at::empty({s_local, num_heads}, bf16_opts), at::empty({s_local, proj_dim}, bf16_opts),
      at::empty({3, proj_dim, 4}, fp32_opts), at::empty({num_heads}, fp32_opts),
      at::empty({proj_dim}, fp32_opts), at::empty({head_dim}, fp32_opts));
}

using Projection = c10::optional<std::vector<at::Tensor>>;

at::Tensor &MegaKdaNpu(
    const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    at::Tensor &comm_send_buf, at::Tensor &comm_recv_buf,
    const at::Tensor &runtime_config, at::Tensor &all_event_counters,
    at::Tensor &diagnostic_buffer, at::Tensor &bwd_cache, const at::Tensor &varlen_meta,
    const at::Tensor &local_events,
    at::Tensor &out, int64_t num_heads, int64_t head_dim, int64_t chunk_size, int64_t cp_size,
    int64_t cp_rank, int64_t head_groups, int64_t num_segs, bool has_lower_bound, double lower_bound,
    double norm_eps, double scale, int64_t cp_mode, bool save_for_bwd, bool has_varlen, bool prefix_replay,
    const Projection &projection) {
  CheckScalars("mega_kda", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic_buffer, 16, "mega_kda", "diagnostic_buffer");
  CheckNpuArch22(q_in.device(), "mega_kda");
  const c10::DeviceGuard device_guard(q_in.device());
  ValidateFwdInputs(q_in, k_in, v_in, g_in, beta_in, g_out,
                    w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
                    comm_send_buf, comm_recv_buf, runtime_config, all_event_counters,
                    diagnostic_buffer, bwd_cache, varlen_meta, out,
                    num_heads, head_dim, cp_size, save_for_bwd);
  CheckTensorAccess(local_events, q_in.device(), at::kInt, "hyper_mega_kda", "local_events");
  std::array<c10::optional<at::Tensor>, 6> dense{};
  if (projection.has_value()) {
    const auto &inputs = *projection;
    TORCH_CHECK(inputs.size() == 5 && cp_mode >= 0 && cp_mode <= 2 && (cp_size == 1 || cp_mode == 2),
                "mega_kda: expected hidden and four gate weights for CP1 or PrefixSum");
    const int64_t s = ExtractFwdSeqLocal(q_in);
    const int64_t width = num_heads * head_dim;
    TORCH_CHECK(s % 64 == 0 && head_dim == 128 && (num_heads == 32 || num_heads == 96), "unsupported projection shape");
    const int64_t rows[] = {s, 128, width, num_heads, width};
    const auto buffers = {&g_in, &beta_in, &g_out};
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto &x = inputs[i];
      CheckTensorAccess(x, q_in.device(), at::kBFloat16, "mega_kda", "projection");
      CheckRows(x, rows[i], i == 2 ? 128 : 4096, "mega_kda projection", false);
      CheckNoOverlapList(x, {&out, &comm_send_buf, &comm_recv_buf, &all_event_counters, &bwd_cache});
      for (const auto *buf : buffers) at::assert_no_overlap(x, *buf);
      dense[i] = x;
    }
    for (const auto *buf : buffers) {
      for (const auto *other : buffers) {
        if (buf != other) at::assert_no_overlap(*buf, *other);
      }
      CheckNoOverlapList(*buf, {&q_in, &k_in, &v_in, &w_conv_q, &w_conv_k, &w_conv_v, &a_log, &dt_bias, &o_norm_weight,
                                &runtime_config, &varlen_meta, &local_events, &out, &bwd_cache,
                                &comm_send_buf, &comm_recv_buf, &all_event_counters, &diagnostic_buffer});
    }
    dense[5] = at::empty({s, 128}, q_in.options());
  }
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKda, q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
      comm_send_buf, comm_recv_buf, runtime_config, all_event_counters,
      diagnostic_buffer, bwd_cache, varlen_meta, local_events,
      dense[0], dense[1], dense[2], dense[3], dense[4], dense[5],
      num_heads, head_dim, chunk_size, cp_size, cp_rank,
      head_groups, num_segs, has_lower_bound, lower_bound, norm_eps, scale,
      cp_mode, save_for_bwd, has_varlen, prefix_replay, out);
  return out;
}

at::Tensor &MegaKdaMeta(
    const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor & /*w_conv_q*/, const at::Tensor & /*w_conv_k*/, const at::Tensor & /*w_conv_v*/,
    const at::Tensor & /*a_log*/, const at::Tensor & /*dt_bias*/, const at::Tensor & /*o_norm_weight*/,
    at::Tensor & /*comm_send_buf*/, at::Tensor & /*comm_recv_buf*/,
    const at::Tensor & /*runtime_config*/, at::Tensor & /*all_event_counters*/,
    at::Tensor &diagnostic_buffer, at::Tensor & /*bwd_cache*/, const at::Tensor & /*varlen_meta*/,
    const at::Tensor &/*local_events*/,
    at::Tensor &out, int64_t num_heads, int64_t head_dim, int64_t /*chunk_size*/,
    int64_t /*cp_size*/, int64_t /*cp_rank*/, int64_t /*head_groups*/, int64_t /*num_segs*/,
    bool has_lower_bound, double lower_bound, double norm_eps, double scale,
    int64_t /*cp_mode*/, bool /*save_for_bwd*/, bool /*has_varlen*/, bool /*prefix_replay*/, const Projection & /*projection*/) {
  CheckScalars("mega_kda", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic_buffer, 16, "mega_kda", "diagnostic_buffer");
  const int64_t width = ProjectionWidth("mega_kda", num_heads, head_dim);
  const int64_t rows = ExtractFwdSeqLocal(q_in);
  CheckRows(out, rows, width, "mega_kda out");
  for (const auto *t : {&q_in, &k_in, &v_in, &g_in, &g_out}) {
    CheckRows(*t, rows, width, "mega_kda");
  }
  CheckRows(beta_in, rows, num_heads, "mega_kda beta");
  return out;
}

GradOutputs MegaKdaGradNpu(
    const at::Tensor &d_o_normed, const at::Tensor &q_in, const at::Tensor &k_in, const at::Tensor &v_in,
    const at::Tensor &g_in, const at::Tensor &beta_in, const at::Tensor &g_out,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    const at::Tensor &bwd_cache, at::Tensor &comm_send_buf, at::Tensor &comm_recv_buf,
    at::Tensor &all_event_counters, const at::Tensor &varlen_meta,
    const at::Tensor &runtime_config, const at::Tensor &diagnostic, const at::Tensor &local_events,
    int64_t num_heads, int64_t head_dim, int64_t chunk_size, int64_t cp_size, int64_t cp_rank,
    int64_t cp_mode, bool has_lower_bound, double lower_bound, double norm_eps, double scale,
    bool has_varlen) {
  CheckScalars("mega_kda_grad", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic, 16, "mega_kda_grad", "diagnostic_buffer");
  CheckNpuArch22(d_o_normed.device(), "mega_kda_grad");
  const c10::DeviceGuard device_guard(d_o_normed.device());
  ValidateGradInputs(d_o_normed, q_in, k_in, v_in, g_in, beta_in, g_out,
                     w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
                     bwd_cache, comm_send_buf, comm_recv_buf, all_event_counters, varlen_meta,
                     num_heads, head_dim, cp_size);
  auto outputs = AllocateGradOutputs(d_o_normed, num_heads, head_dim);
  CheckTensorAccess(runtime_config, q_in.device(), at::kByte, "hyper_mega_kda_grad", "runtime_config");
  CheckTensorAccess(diagnostic, q_in.device(), at::kInt, "hyper_mega_kda_grad", "diagnostic");
  CheckTensorAccess(local_events, q_in.device(), at::kInt, "hyper_mega_kda_grad", "local_events");
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKdaGrad, d_o_normed, q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight, bwd_cache,
      comm_send_buf, comm_recv_buf, all_event_counters, varlen_meta, runtime_config, diagnostic, local_events,
      num_heads, head_dim, chunk_size, cp_size, cp_rank, cp_mode,
      has_lower_bound, lower_bound, norm_eps, scale, has_varlen,
      std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs),
      std::get<3>(outputs), std::get<4>(outputs), std::get<5>(outputs),
      std::get<6>(outputs), std::get<7>(outputs), std::get<8>(outputs),
      std::get<9>(outputs));
  return outputs;
}

GradOutputs MegaKdaGradMeta(
    const at::Tensor &d_o_normed, const at::Tensor & q_in, const at::Tensor & k_in,
    const at::Tensor & v_in, const at::Tensor & g_in, const at::Tensor & beta_in,
    const at::Tensor & g_out, const at::Tensor & /*w_conv_q*/, const at::Tensor & /*w_conv_k*/,
    const at::Tensor & /*w_conv_v*/, const at::Tensor & /*a_log*/, const at::Tensor & /*dt_bias*/,
    const at::Tensor & /*o_norm_weight*/, const at::Tensor & /*bwd_cache*/,
    at::Tensor & /*comm_send_buf*/, at::Tensor & /*comm_recv_buf*/,
    at::Tensor & /*all_event_counters*/, const at::Tensor & /*varlen_meta*/,
    const at::Tensor &/*runtime_config*/, const at::Tensor &diagnostic, const at::Tensor &/*local_events*/,
    int64_t num_heads, int64_t head_dim, int64_t /*chunk_size*/, int64_t /*cp_size*/,
    int64_t /*cp_rank*/, int64_t /*cp_mode*/, bool has_lower_bound, double lower_bound,
    double norm_eps, double scale, bool /*has_varlen*/) {
  CheckScalars("mega_kda_grad", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic, 16, "mega_kda_grad", "diagnostic_buffer");
  const int64_t width = ProjectionWidth("mega_kda_grad", num_heads, head_dim);
  TORCH_CHECK(d_o_normed.dim() >= 2, "mega_kda_grad: expected a token matrix");
  const int64_t rows = d_o_normed.size(-2);
  for (const auto *t : {&q_in, &k_in, &v_in, &g_in, &g_out}) {
    CheckRows(*t, rows, width, "mega_kda_grad");
  }
  CheckRows(beta_in, rows, num_heads, "mega_kda_grad beta");
  return AllocateGradOutputs(d_o_normed, num_heads, head_dim);
}

at::Tensor MegaKdaDecodeNpu(
    const at::Tensor &q_new, const at::Tensor &k_new, const at::Tensor &v_new,
    const at::Tensor &fb_new, const at::Tensor &beta_new, const at::Tensor &g_new,
    const at::Tensor &w_conv_q, const at::Tensor &w_conv_k, const at::Tensor &w_conv_v,
    const at::Tensor &a_log, const at::Tensor &dt_bias, const at::Tensor &o_norm_weight,
    at::Tensor &h_pool, at::Tensor &tail_qkv, at::Tensor &chunk_cache,
    const at::Tensor &slot_indices, const at::Tensor &chunk_pos, const at::Tensor &token_offsets,
    const at::Tensor &runtime_config, const at::Tensor &diagnostic, const at::Tensor &local_events,
    int64_t num_heads, int64_t head_dim, bool has_lower_bound,
    double lower_bound, double norm_eps, double scale) {
  CheckScalars("mega_kda_decode", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic, 16, "mega_kda_decode", "diagnostic_buffer");
  CheckNpuArch22(q_new.device(), "mega_kda_decode");
  const c10::DeviceGuard device_guard(q_new.device());
  ValidateDecodeInputs(q_new, k_new, v_new, fb_new, beta_new, g_new,
                       w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
                       h_pool, tail_qkv, chunk_cache, slot_indices, chunk_pos, token_offsets,
                       num_heads, head_dim);
  auto o_normed_out = at::empty_like(q_new, at::MemoryFormat::Contiguous);
  CheckTensorAccess(runtime_config, q_new.device(), at::kByte, "hyper_mega_kda_decode", "runtime_config");
  CheckTensorAccess(diagnostic, q_new.device(), at::kInt, "hyper_mega_kda_decode", "diagnostic");
  CheckTensorAccess(local_events, q_new.device(), at::kInt, "hyper_mega_kda_decode", "local_events");
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKdaDecode, q_new, k_new, v_new, fb_new, beta_new, g_new,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
      h_pool, tail_qkv, chunk_cache, slot_indices, chunk_pos, token_offsets, runtime_config, diagnostic, local_events,
      num_heads, head_dim, has_lower_bound, lower_bound, norm_eps, scale, o_normed_out);
  return o_normed_out;
}

at::Tensor MegaKdaDecodeMeta(
    const at::Tensor &q_new, const at::Tensor &k_new, const at::Tensor &v_new,
    const at::Tensor &fb_new, const at::Tensor &beta_new, const at::Tensor &g_new,
    const at::Tensor & /*w_conv_q*/, const at::Tensor & /*w_conv_k*/, const at::Tensor & /*w_conv_v*/,
    const at::Tensor & /*a_log*/, const at::Tensor & /*dt_bias*/, const at::Tensor & /*o_norm_weight*/,
    at::Tensor & /*h_pool*/, at::Tensor & /*tail_qkv*/, at::Tensor & /*chunk_cache*/,
    const at::Tensor & /*slot_indices*/, const at::Tensor & /*chunk_pos*/, const at::Tensor & /*token_offsets*/,
    const at::Tensor &/*runtime_config*/, const at::Tensor &diagnostic, const at::Tensor &/*local_events*/,
    int64_t num_heads, int64_t head_dim, bool has_lower_bound,
    double lower_bound, double norm_eps, double scale) {
  CheckScalars("mega_kda_decode", has_lower_bound, lower_bound, norm_eps, scale);
  CheckMinNumel(diagnostic, 16, "mega_kda_decode", "diagnostic_buffer");
  const int64_t width = ProjectionWidth("mega_kda_decode", num_heads, head_dim);
  TORCH_CHECK(q_new.dim() == 2, "mega_kda_decode: q_new must be 2D");
  const int64_t rows = q_new.size(0);
  for (const auto *t : {&q_new, &k_new, &v_new, &fb_new, &g_new}) {
    CheckRows(*t, rows, width, "mega_kda_decode", false);
  }
  CheckRows(beta_new, rows, num_heads, "mega_kda_decode beta", false);
  return at::empty_like(q_new, at::MemoryFormat::Contiguous);
}

}  // namespace

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_kda", TORCH_FN(MegaKdaNpu));
  m.impl("mega_kda_grad", TORCH_FN(MegaKdaGradNpu));
  m.impl("mega_kda_decode", TORCH_FN(MegaKdaDecodeNpu));
}

TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) {
  m.impl("mega_kda", TORCH_FN(MegaKdaMeta));
  m.impl("mega_kda_grad", TORCH_FN(MegaKdaGradMeta));
  m.impl("mega_kda_decode", TORCH_FN(MegaKdaDecodeMeta));
}

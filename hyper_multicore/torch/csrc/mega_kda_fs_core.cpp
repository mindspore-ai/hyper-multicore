/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "csrc/cached_op_api.h"

namespace {

at::Tensor &MegaKdaFsCoreNpu(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &g, const at::Tensor &beta,
    const at::Tensor &a_log, const at::Tensor &dt_bias,
    const at::Tensor &cu_seqlens, const at::Tensor &chunk_indices,
    const at::Tensor &h, const at::Tensor &v_new,
    at::Tensor &gk, at::Tensor &aqk, at::Tensor &akk,
    at::Tensor &w, at::Tensor &u, at::Tensor &qg, at::Tensor &kg, at::Tensor &qg_scaled,
    const at::Tensor &aiv_in, at::Tensor &aiv_out,
    const at::Tensor &kda_tiling_table, const at::Tensor &runtime_config,
    at::Tensor &all_event_counters, at::Tensor &diagnostic_buffer,
    at::Tensor &attn_out, int64_t num_cube_cores, int64_t workspace_bytes) {
  const c10::DeviceGuard device_guard(q.device());
  HYPER_EXEC_NPU_CMD_EXT(
      aclnnHyperMegaKdaFsCore,
      q, k, v, g, beta, a_log, dt_bias, cu_seqlens, chunk_indices,
      h, v_new, gk, aqk, akk, w, u, qg, kg, qg_scaled,
      aiv_in, aiv_out, kda_tiling_table, runtime_config,
      all_event_counters, diagnostic_buffer,
      num_cube_cores, workspace_bytes, attn_out);
  return attn_out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "mega_kda_fs_core("
      "  Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,"
      "  Tensor a_log, Tensor dt_bias, Tensor cu_seqlens, Tensor chunk_indices,"
      "  Tensor h, Tensor v_new,"
      "  Tensor(g!) gk, Tensor(q!) aqk, Tensor(k!) akk,"
      "  Tensor(w!) w, Tensor(u!) u, Tensor(p!) qg, Tensor(r!) kg, Tensor(s!) qg_scaled,"
      "  Tensor aiv_in, Tensor(v!) aiv_out,"
      "  Tensor kda_tiling_table, Tensor runtime_config,"
      "  Tensor(e!) all_event_counters, Tensor(d!) diagnostic_buffer,"
      "  Tensor(a!) attn_out, int num_cube_cores, int workspace_bytes"
      ") -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_kda_fs_core", &MegaKdaFsCoreNpu);
}

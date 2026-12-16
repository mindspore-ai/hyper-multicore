/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
 *
 * PyTorch NPU adapters for HyperMegaEngram.
 */
#include <torch/library.h>
#include <tuple>
#include "csrc/cached_op_api.h"

namespace {
using SixTensorRefs = std::tuple<at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &>;
using ThreeTensorRefs = std::tuple<at::Tensor &, at::Tensor &, at::Tensor &>;

SixTensorRefs mega_engram_npu(const at::Tensor &hidden, const at::Tensor &kv, const at::Tensor &weight,
                              at::Tensor &output, at::Tensor &raw_dot, at::Tensor &dot, at::Tensor &gate,
                              at::Tensor &rstd_x, at::Tensor &rstd_k, double eps, double clamp_value) {
  HYPER_EXEC_NPU_CMD_EXT(aclnnHyperMegaEngram, hidden, kv, weight, output, raw_dot, dot, gate, rstd_x, rstd_k,
                         eps, clamp_value);
  return SixTensorRefs(output, raw_dot, dot, gate, rstd_x, rstd_k);
}

SixTensorRefs mega_engram_meta(const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor &output,
                               at::Tensor &raw_dot, at::Tensor &dot, at::Tensor &gate, at::Tensor &rstd_x,
                               at::Tensor &rstd_k, double, double) {
  return SixTensorRefs(output, raw_dot, dot, gate, rstd_x, rstd_k);
}
ThreeTensorRefs mega_engram_grad_npu(
    const at::Tensor &hidden, const at::Tensor &kv, const at::Tensor &weight, const at::Tensor &upstream,
    const at::Tensor &raw_dot, const at::Tensor &dot, const at::Tensor &gate, const at::Tensor &rstd_x,
    const at::Tensor &rstd_k, at::Tensor &grad_hidden, at::Tensor &grad_kv, at::Tensor &grad_weight,
    double eps, double clamp_value) {
  HYPER_EXEC_NPU_CMD_EXT(aclnnHyperMegaEngramGrad, hidden, kv, weight, upstream, raw_dot, dot, gate, rstd_x, rstd_k,
                         grad_hidden, grad_kv, grad_weight, eps, clamp_value);
  return ThreeTensorRefs(grad_hidden, grad_kv, grad_weight);
}

ThreeTensorRefs mega_engram_grad_meta(
    const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
    const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor &grad_hidden,
    at::Tensor &grad_kv, at::Tensor &grad_weight, double, double) {
  return ThreeTensorRefs(grad_hidden, grad_kv, grad_weight);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("mega_engram(Tensor hidden, Tensor kv, Tensor weight, Tensor(a!) output, Tensor(b!) raw_dot, "
        "Tensor(c!) dot, Tensor(d!) gate, Tensor(e!) rstd_x, Tensor(f!) rstd_k, float eps, float clamp_value) "
        "-> (Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!), Tensor(e!), Tensor(f!))");
  m.def("mega_engram_grad(Tensor hidden, Tensor kv, Tensor weight, Tensor upstream, Tensor raw_dot, Tensor dot, "
        "Tensor gate, Tensor rstd_x, Tensor rstd_k, Tensor(a!) grad_hidden, Tensor(b!) grad_kv, "
        "Tensor(c!) grad_weight, float eps, float clamp_value) -> (Tensor(a!), Tensor(b!), Tensor(c!))");
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_engram", &mega_engram_npu);
  m.impl("mega_engram_grad", &mega_engram_grad_npu);
}

TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) {
  m.impl("mega_engram", &mega_engram_meta);
  m.impl("mega_engram_grad", &mega_engram_grad_meta);
}

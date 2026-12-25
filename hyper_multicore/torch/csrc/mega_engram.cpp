// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cmath>
#include <tuple>

#include "hyper_mega_engram/params.h"

namespace {
using at::Tensor;

uint8_t *Address(const Tensor &tensor) { return static_cast<uint8_t *>(tensor.data_ptr()); }

void CheckTensor(const Tensor &tensor, at::Device device, at::ScalarType dtype, at::IntArrayRef shape,
                 const char *name) {
  TORCH_CHECK(
    tensor.device() == device && tensor.scalar_type() == dtype && tensor.sizes() == shape && tensor.is_contiguous(),
    "MegaEngram: invalid shape, dtype, device or strides for ", name);
  const auto format = at_npu::native::get_npu_format(tensor);
  TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "MegaEngram: expected plain format for ", name);
}

HmcEngramGate Prepare(const Tensor &hidden, const Tensor &kv, const Tensor &weight, const Tensor &mask,
                      const Tensor &stats, double eps, double clamp) {
  TORCH_CHECK(hidden.device().is_privateuseone() && hidden.dim() == 3, "MegaEngram expects [N, 4, H] on NPU");
  const auto n = hidden.size(0);
  const auto h = hidden.size(2);
  TORCH_CHECK(n > 0 && n <= 8192 && h > 0 && h <= 8192 && h % 32 == 0, "Invalid MegaEngram token count or width");
  TORCH_CHECK(static_cast<float>(eps) > 0 && std::isfinite(static_cast<float>(eps)) && static_cast<float>(clamp) > 0 &&
                std::isfinite(static_cast<float>(clamp)),
              "MegaEngram eps and clamp must be finite positive FP32 values");
  const auto device = hidden.device();
  CheckTensor(hidden, device, at::kBFloat16, {n, 4, h}, "hidden");
  CheckTensor(kv, device, at::kFloat, {n, 5 * h}, "kv");
  CheckTensor(weight, device, at::kFloat, {4, h}, "weight");
  CheckTensor(mask, device, at::kInt, {n}, "mask");
  // A tile writes columns of a single [5, 4 * total_tokens] allocation.
  TORCH_CHECK(stats.dim() == 2 && stats.size(0) == 5 && stats.stride(0) >= 4 * n && stats.stride(0) <= 4 * 8192 &&
                stats.stride(1) == 1,
              "Invalid MegaEngram statistics layout");
  CheckTensor(stats[0], device, at::kFloat, {4 * n}, "statistics");
  int64_t arch = 0;
  // Older torch-npu ACL headers lack a name for the architecture attribute.
  TORCH_CHECK(
    aclrtGetDeviceInfo(hidden.get_device(), static_cast<aclrtDevAttr>(601), &arch) == ACL_SUCCESS && arch == 2201,
    "MegaEngram requires NPU_ARCH=2201");
  return {Address(hidden),
          Address(kv),
          Address(weight),
          Address(mask),
          Address(stats),
          stats.stride(0) * 4,
          static_cast<uint32_t>(n * 4),
          static_cast<uint32_t>(h),
          static_cast<float>(eps),
          static_cast<float>(clamp)};
}

void GateOut(const Tensor &hidden, const Tensor &kv, const Tensor &weight, const Tensor &mask, double eps, double clamp,
             Tensor output, Tensor stats) {
  const c10::DeviceGuard guard(hidden.device());
  const auto gate = Prepare(hidden, kv, weight, mask, stats, eps, clamp);
  CheckTensor(output, hidden.device(), at::kBFloat16, hidden.sizes(), "output");
  for (const auto *input : {&hidden, &kv, &weight, &mask}) {
    TORCH_CHECK(!output.is_alias_of(*input) && !stats.is_alias_of(*input), "MegaEngram outputs must not alias inputs");
  }
  TORCH_CHECK(!output.is_alias_of(stats), "MegaEngram outputs require separate storage");
  auto stream = c10_npu::getCurrentNPUStream(hidden.get_device()).stream(false);
  auto *out = Address(output);
  auto run = [=, owners = std::make_tuple(hidden, kv, weight, mask, output, stats)]() -> int {
    (void)owners;
    HmcEngramForward2201(std::min(48U, gate.rows), stream, gate, out);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcEngramForward", run);
}

std::tuple<Tensor, Tensor, Tensor> GateGrad(const Tensor &hidden, const Tensor &kv, const Tensor &weight,
                                            const Tensor &mask, const Tensor &stats, const Tensor &dy, double eps,
                                            double clamp) {
  const c10::DeviceGuard guard(hidden.device());
  const auto gate = Prepare(hidden, kv, weight, mask, stats, eps, clamp);
  CheckTensor(dy, hidden.device(), at::kBFloat16, hidden.sizes(), "dy");
  auto dx = at::empty_like(hidden);
  // The four channels share V. Masked keys stay zero and weight gradients accumulate across tokens.
  auto dkv = at::zeros_like(kv);
  auto dw = at::zeros_like(weight);
  auto stream = c10_npu::getCurrentNPUStream(hidden.get_device()).stream(false);
  auto *upstream = Address(dy);
  auto *grad_hidden = Address(dx);
  auto *grad_kv = Address(dkv);
  auto *grad_weight = Address(dw);
  auto run = [=, owners = std::make_tuple(hidden, kv, weight, mask, stats, dy, dx, dkv, dw)]() -> int {
    (void)owners;
    HmcEngramBackward2201(std::min(48U, gate.rows), stream, gate, upstream, grad_hidden, grad_kv, grad_weight);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcEngramBackward", run);
  return {dx, dkv, dw};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
    "mega_engram_gate_out(Tensor hidden, Tensor kv, Tensor weight, Tensor mask, float eps, float clamp, "
    "*, Tensor(a!) output, Tensor(b!) stats) -> ()");
  m.def(
    "mega_engram_gate_grad(Tensor hidden, Tensor kv, Tensor weight, Tensor mask, Tensor stats, Tensor dy, "
    "float eps, float clamp) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("mega_engram_gate_out", TORCH_FN(GateOut));
  m.impl("mega_engram_gate_grad", TORCH_FN(GateGrad));
}

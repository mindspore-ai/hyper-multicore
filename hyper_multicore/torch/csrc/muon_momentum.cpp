// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <limits>
#include <torch/library.h>
#include "../../ops/hyper_muon_momentum/tile_size.h"
#include "current_stream_workspace.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#if HMC_NPU_ARCH2201
extern "C" int HmcLaunchMuonApply(uint32_t, void *, void *, void *, int, int, int, float, float, float);
extern "C" int HmcLaunchMuonNesterov(uint32_t, void *, void *, void *, void *, int, float, float, float);
#endif

namespace {
#if HMC_NPU_ARCH2201
void check_inputs(const at::Tensor &param, const at::Tensor &other, at::ScalarType other_type, int64_t cores,
                  bool strided_update = false) {
  int64_t arch = 0;
  TORCH_CHECK(aclrtGetDeviceInfo(param.get_device(), static_cast<aclrtDevAttr>(601), &arch) == ACL_SUCCESS &&
              arch == 2201, "Muon vector kernels require an Ascend 910B/910_93 device");
  TORCH_CHECK(param.device() == other.device() && param.sizes() == other.sizes() && !param.is_alias_of(other) &&
              param.scalar_type() == at::kFloat && other.scalar_type() == other_type, "invalid Muon operands");
  TORCH_CHECK(param.is_contiguous() && (strided_update || other.is_contiguous()), "expected contiguous Muon operands");
  for (const auto &tensor : {param, other}) {
    const auto format = at_npu::native::get_npu_format(tensor);
    TORCH_CHECK((format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW) &&
                reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0, "expected aligned plain storage");
  }
  const auto n = param.numel();
  TORCH_CHECK(n > 0 && n <= std::numeric_limits<int>::max() && n % 16 == 0 && cores > 0 && cores <= 48,
              "unsupported Muon vector size or core count");
}
#endif

template <bool ExternalOutput>
at::Tensor run_muon_nesterov(const at::Tensor &grad, at::Tensor state, at::Tensor out,
                             double first, double second, int64_t cores, double grad_scale) {
#if HMC_NPU_ARCH2201
  c10::DeviceGuard guard(grad.device());
  check_inputs(grad, state, at::kFloat, cores);
  TORCH_CHECK(std::isfinite(static_cast<float>(grad_scale)), "grad_scale must be finite in FP32");
  if constexpr (ExternalOutput) {
    TORCH_CHECK(out.device() == grad.device() && out.sizes() == grad.sizes() && out.scalar_type() == at::kBFloat16 &&
                out.is_contiguous() && !out.is_alias_of(grad) && !out.is_alias_of(state), "invalid Muon Nesterov output");
    const auto format = at_npu::native::get_npu_format(out);
    TORCH_CHECK((format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW) &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 == 0, "expected aligned plain Muon Nesterov output");
  } else {
    out = at::empty(grad.sizes(), grad.options().dtype(at::kBFloat16));
  }
  const auto n = grad.numel();
  auto stream = c10_npu::getCurrentNPUStream(grad.get_device());
  for (const auto &tensor : {grad, state}) {
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
  }
  if constexpr (ExternalOutput) {
    c10_npu::NPUCachingAllocator::recordStream(out.storage().data_ptr(), stream);
  }
  // Keep caller-owned storage alive until host submission. Snapshot its address
  // now because a packed optimizer can rebind a state's TensorImpl afterwards.
  auto submit = [grad, state, out, raw_stream = stream.stream(false), g = grad.data_ptr(),
                 m = state.data_ptr(), u = out.data_ptr(), n, first, second, cores, grad_scale]() -> int {
    return HmcLaunchMuonNesterov(cores, raw_stream, g, m, u, n, first, second, grad_scale);
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcMuonNesterov", submit, false, &stream);
  return out;
#else
  TORCH_CHECK(false, "HMC was built without the Ascend 910B/910_93 Muon kernel");
#endif
}

at::Tensor muon_nesterov(const at::Tensor &grad, at::Tensor state, double first, double second, int64_t cores,
                         double grad_scale) {
  return run_muon_nesterov<false>(grad, state, {}, first, second, cores, grad_scale);
}

void muon_nesterov_out(const at::Tensor &grad, at::Tensor state, at::Tensor out,
                       double first, double second, int64_t cores, double grad_scale) {
  run_muon_nesterov<true>(grad, state, out, first, second, cores, grad_scale);
}

template <bool StridedUpdate>
void apply_muon_update(at::Tensor param, const at::Tensor &update, double scale, double decay,
                       double alpha, int64_t cores, bool update_on_current_stream) {
#if HMC_NPU_ARCH2201
  c10::DeviceGuard guard(param.device());
  check_inputs(param, update, at::kBFloat16, cores, StridedUpdate);
  int expert_span = 0;
  int expert_stride = 0;
  if constexpr (StridedUpdate) {
    TORCH_CHECK(update.dim() == 3 && update.stride(2) == 1 && update.stride(1) == update.size(2),
                "expected contiguous matrix rows in expert updates");
    const auto span = update.size(1) * update.size(2);
    const auto stride = update.stride(0);
    TORCH_CHECK(span > 0 && span % kMuonVectorTileElements == 0 && stride >= span &&
                stride <= std::numeric_limits<int>::max() && stride % 16 == 0,
                "expected aligned expert strides and whole vector tiles per expert");
    expert_span = static_cast<int>(span);
    expert_stride = static_cast<int>(stride);
  }
  auto stream = c10_npu::getCurrentNPUStream(param.get_device());
  c10_npu::NPUCachingAllocator::recordStream(param.storage().data_ptr(), stream);
  at::Tensor retained_update;
  if (!update_on_current_stream || !hmc::can_reuse_queued_workspace()) {
    c10_npu::NPUCachingAllocator::recordStream(update.storage().data_ptr(), stream);
    retained_update = update;
  }
  // An optimizer-owned NS result on this stream can be reused as soon as its
  // consumer is queued. Holding it on the host pins a full rectangular bank.
  auto submit = [param, retained_update, raw_stream = stream.stream(false), p = param.data_ptr(), u = update.data_ptr(),
                 n = param.numel(), expert_span, expert_stride, scale, decay, alpha, cores]() -> int {
    return HmcLaunchMuonApply(cores, raw_stream, p, u, n, expert_span, expert_stride, scale, decay, alpha);
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcMuonApply", submit, false, &stream);
#else
  TORCH_CHECK(false, "HMC was built without the Ascend 910B/910_93 Muon kernel");
#endif
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("_apply_muon_update_(Tensor(a!) param, Tensor update, float scale, float decay, float alpha, int cores, bool update_on_current_stream=False) -> ()");
  m.def("_apply_muon_strided_update_(Tensor(a!) param, Tensor update, float scale, float decay, float alpha, "
        "int cores, bool update_on_current_stream=False) -> ()");
  m.def("_muon_nesterov(Tensor grad, Tensor(a!) state, float first, float second, int cores, "
        "float grad_scale=1.0) -> Tensor");
  m.def("_muon_nesterov_out(Tensor grad, Tensor(a!) state, Tensor(b!) out, float first, float second, int cores, "
        "float grad_scale=1.0) -> ()");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("_apply_muon_update_", TORCH_FN(apply_muon_update<false>));
  m.impl("_apply_muon_strided_update_", TORCH_FN(apply_muon_update<true>));
  m.impl("_muon_nesterov", TORCH_FN(muon_nesterov));
  m.impl("_muon_nesterov_out", TORCH_FN(muon_nesterov_out));
}

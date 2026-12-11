// Copyright 2026 Huawei Technologies Co., Ltd
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <string_view>
#include <utility>
#include "hyper_mega_newton_schulz/params.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" uint32_t HmcLaunchSymmetricGemm_arch2201(uint32_t, void *, void *, void *, void *, SymmetricPlan *);
extern "C" uint32_t HmcLaunchSymmetricGemm_arch3510(uint32_t, void *, void *, void *, void *, SymmetricPlan *);
extern "C" uint32_t HmcLaunchSymmetricGemmSplitK_arch2201(uint32_t, void *, void *, void *, void *, void *,
                                                         SymmetricPlan *);
extern "C" uint32_t HmcLaunchSymmetricGemmSplitK_arch3510(uint32_t, void *, void *, void *, void *, void *,
                                                         SymmetricPlan *);
extern "C" uint32_t HmcLaunchFusedNewtonSchulzStep_arch2201(uint32_t, void *, void *, void *, void *, void *, void *,
                                                            FusedNewtonSchulzPlan *);
extern "C" uint32_t HmcLaunchFusedNewtonSchulzStep_arch3510(uint32_t, void *, void *, void *, void *, void *, void *,
                                                            FusedNewtonSchulzPlan *);

namespace {
struct Launchers {
  decltype(&HmcLaunchSymmetricGemm_arch2201) symmetric_gemm;
  decltype(&HmcLaunchSymmetricGemmSplitK_arch2201) symmetric_gemm_split_k;
  decltype(&HmcLaunchFusedNewtonSchulzStep_arch2201) fused_newton_schulz_step;
  int max_input_row_stride;
  int arch;
};

Launchers get_launchers(int device) {
  // Older PTA headers lack the name of the CANN NPU architecture attribute.
  constexpr auto kNpuArchAttribute = static_cast<aclrtDevAttr>(601);
  static thread_local std::map<int, Launchers> cache;
  auto existing = cache.find(device);
  if (existing != cache.end()) return existing->second;
  int64_t arch = 0;
  auto status = aclrtGetDeviceInfo(device, kNpuArchAttribute, &arch);
  TORCH_CHECK(status == ACL_SUCCESS, "cannot query NPU architecture for device ", device, ": ", status);
  switch (arch) {
#if HMC_NPU_ARCH2201
    case 2201:
      return cache
        .emplace(device, Launchers{HmcLaunchSymmetricGemm_arch2201, HmcLaunchSymmetricGemmSplitK_arch2201,
                                   HmcLaunchFusedNewtonSchulzStep_arch2201, std::numeric_limits<uint16_t>::max(), 2201})
        .first->second;
#endif
#if HMC_NPU_ARCH3510
    case 3510:
      return cache
        .emplace(device, Launchers{HmcLaunchSymmetricGemm_arch3510, HmcLaunchSymmetricGemmSplitK_arch3510,
                                   HmcLaunchFusedNewtonSchulzStep_arch3510, std::numeric_limits<int>::max(), 3510})
        .first->second;
#endif
    default:
      TORCH_CHECK(false, "HyperMulticore symmetric GEMM / Newton-Schulz was not built for NPU architecture ", arch);
  }
}

int matrix_schedule_arch(int rank, const Launchers &launch) {
  static const bool closed_k_shift = [] {
    const char *value = std::getenv("CLOSE_MATMUL_K_SHIFT");
    return value && std::string_view(value) == "1";
  }();
  return rank == 2 && closed_k_shift ? launch.arch : 0;
}

bool plain_format(const at::Tensor &x) {
  auto format = at_npu::native::get_npu_format(x);
  return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW;
}

bool aligned(const at::Tensor &x) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0; }

at::Tensor pack(const at::Tensor &x, int rows, int cols, int max_row_stride) {
  bool transposed = !x.is_contiguous() && x.transpose(-2, -1).is_contiguous();
  // The arch2201 ND-to-NZ copy encodes the physical row stride in 16 bits.
  if ((transposed ? rows : cols) > max_row_stride) transposed = !transposed;
  auto source = transposed ? x.transpose(-2, -1) : x;
  if (transposed) std::swap(rows, cols);
  if (source.size(-2) == rows && source.size(-1) == cols && aligned(source) && source.is_contiguous()) return x;
  auto shape = x.sizes().vec();
  shape[shape.size() - 2] = rows;
  shape.back() = cols;
  auto packed = at::zeros(shape, x.options());
  packed.narrow(-2, 0, source.size(-2)).narrow(-1, 0, source.size(-1)).copy_(source);
  return transposed ? packed.transpose(-2, -1) : packed;
}

void check_operands(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out) {
  TORCH_CHECK((a.dim() == 2 || a.dim() == 3) && a.dim() == b.dim() && out.dim() == a.dim(), "expected 2D/3D matrices");
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device(), "mixed devices");
  TORCH_CHECK((a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16) &&
                a.scalar_type() == b.scalar_type() && a.scalar_type() == out.scalar_type(),
              "expected same FP16/BF16 dtype");
  TORCH_CHECK(!at::GradMode::is_enabled() || !(a.requires_grad() || b.requires_grad() || out.requires_grad()),
              "symmetric GEMM is forward-only");
  TORCH_CHECK(!out.is_alias_of(a) && !out.is_alias_of(b), "output must not alias operands");
}

void check_shapes(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out) {
  const auto n = a.size(-2);
  TORCH_CHECK(b.size(-2) == a.size(-1) && b.size(-1) == n && out.size(-2) == n && out.size(-1) == n,
              "invalid matrix dimensions");
  TORCH_CHECK(a.dim() == 2 || (a.size(0) == b.size(0) && a.size(0) == out.size(0)), "invalid batch dimensions");
  TORCH_CHECK(out.is_contiguous(), "expected a contiguous output");
}

std::pair<int, int> padded_gemm_shape(int64_t n, int64_t k, int64_t batch) {
  TORCH_CHECK(n <= 46340 && k <= INT32_MAX - 16 && batch <= INT32_MAX, "unsupported matrix size");
  const int pn = (n + 63) / 64 * 64, pk = (k + 15) / 16 * 16;
  const auto tiles = (pn + 63) / 64;
  TORCH_CHECK(static_cast<int64_t>(pn) * std::max(pn, pk) <= INT32_MAX && batch * tiles * (tiles + 1) <= INT32_MAX,
              "matrix indices exceed int32");
  return {pn, pk};
}

at::Tensor split_k_workspace(const SymmetricPlan &plan, const at::Tensor &gram) {
  if (plan.k_splits == 1) return {};
  return at::empty({plan.k_splits * gram.numel()}, gram.options().dtype(at::kFloat));
}

at::Tensor symm_gemm(const at::Tensor &a, const at::Tensor &b, at::Tensor out) {
  check_operands(a, b, out);
  check_shapes(a, b, out);
  c10::DeviceGuard guard(a.device());
  TORCH_CHECK(plain_format(a) && plain_format(b) && plain_format(out), "expected plain NPU storage format");
  if (!out.numel()) return out;
  const int64_t n = a.size(-2), k = a.size(-1), batch = a.dim() == 2 ? 1 : a.size(0);
  if (!k) return out.zero_();
  const auto [pn, pk] = padded_gemm_shape(n, k, batch);
  auto launch = get_launchers(a.get_device());
  auto left = pack(a, pn, pk, launch.max_input_row_stride), right = pack(b, pk, pn, launch.max_input_row_stride);
  auto shape = out.sizes().vec();
  shape[shape.size() - 2] = shape.back() = pn;
  auto dst = pn == n && aligned(out) ? out : at::empty(shape, out.options());
  bool ta = !left.is_contiguous(), tb = !right.is_contiguous();
  int dtype = a.scalar_type() == at::kBFloat16;
  const int matrix_arch = n == pn && k == pk ? matrix_schedule_arch(a.dim(), launch) : 0;
  const std::array<int, 8> key{a.device().index(), pn, pk, static_cast<int>(batch), dtype, ta, tb, matrix_arch};
  // Each submission thread retains its own cache. Queue closures own a copy of their plan.
  static thread_local std::map<std::array<int, 8>, SymmetricPlan> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto plan = make_symm_gemm_plan(pn, pk, batch, dtype, ta, tb, matrix_arch);
    TORCH_CHECK(plan.cores > 0, "Ascend C tiling failed");
    if (cache.size() >= 128) cache.clear();
    it = cache.emplace(key, plan).first;
  }
  auto stream = c10_npu::getCurrentNPUStream(a.device().index());
  auto raw_stream = stream.stream(false);
  for (const auto &tensor : {left, right, dst}) {
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
  }
  auto workspace = split_k_workspace(it->second, dst);
  auto submit = [launch, plan = it->second, raw_stream, left, right, dst, workspace]() mutable -> int {
    if (workspace.defined()) {
      return launch.symmetric_gemm_split_k(plan.cores, raw_stream, left.data_ptr(), right.data_ptr(), dst.data_ptr(),
                                           workspace.data_ptr(), &plan);
    }
    return launch.symmetric_gemm(plan.cores, raw_stream, left.data_ptr(), right.data_ptr(), dst.data_ptr(), &plan);
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcSymmetricGemm", submit, false, &stream);
  if (!dst.is_same(out)) out.copy_(dst.narrow(-2, 0, n).narrow(-1, 0, n));
  return out;
}

void check_newton_schulz_buffers(const at::Tensor &x, const at::Tensor &gram, const at::Tensor &poly,
                                 const at::Tensor &out, bool prepacked) {
  auto square_shape = x.sizes().vec();
  square_shape.back() = x.size(-2);
  const c10::IntArrayRef square_sizes(square_shape);
  TORCH_CHECK(gram.sizes() == square_sizes && poly.sizes() == square_sizes && out.sizes() == x.sizes(),
              "fused Newton-Schulz buffer shapes do not match the input");
  const std::array<const at::Tensor *, 4> tensors{&x, &gram, &poly, &out};
  for (size_t index = 0; index < tensors.size(); ++index) {
    const auto &tensor = *tensors[index];
    TORCH_CHECK(tensor.device() == x.device() && tensor.scalar_type() == at::kBFloat16,
                "fused Newton-Schulz expects all tensors on the same NPU with BF16 dtype");
    const bool transposed = prepacked && (index == 0 || index == tensors.size() - 1);
    const bool contiguous = transposed ? tensor.transpose(-2, -1).is_contiguous() : tensor.is_contiguous();
    TORCH_CHECK(contiguous && aligned(tensor) && plain_format(tensor),
                "fused Newton-Schulz expects 32-byte-aligned contiguous buffers with plain NPU storage or "
                "matching prepacked x and out for arch2201 long K");
    TORCH_CHECK(!at::GradMode::is_enabled() || !tensor.requires_grad(), "fused Newton-Schulz is forward-only");
    for (size_t previous = 0; previous < index; ++previous) {
      TORCH_CHECK(!tensor.is_alias_of(*tensors[previous]), "fused Newton-Schulz buffers must have distinct storage");
    }
  }
}

bool can_reuse_queued_workspace() {
  static const bool caching_enabled = [] {
    const char *uncached = std::getenv("PYTORCH_NO_NPU_MEMORY_CACHING");
    return uncached == nullptr || std::string_view(uncached) == "0";
  }();
  return caching_enabled && c10_npu::NPUCachingAllocator::name() == "native";
}

void check_newton_schulz_shape(const at::Tensor &x) {
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "fused Newton-Schulz expects a matrix or a matrix batch");
  const int64_t n = x.size(-2), k = x.size(-1);
  constexpr int64_t max_stride = std::numeric_limits<uint16_t>::max() * 16L + kVectorTile;
  const int64_t batch = x.dim() == 2 ? 1 : x.size(0);
  TORCH_CHECK(x.numel() > 0 && n <= k && k <= max_stride && n % kVectorTile == 0 && k % kVectorTile == 0,
              "fused Newton-Schulz requires nonempty matrices with 64-aligned dimensions and n <= k");
  TORCH_CHECK(n * k <= INT32_MAX && batch <= INT32_MAX,
              "fused Newton-Schulz matrix size or batch count exceeds int32");
}

void check_newton_schulz_task_counts(const FusedNewtonSchulzPlan &plan) {
  const auto &gram = plan.gram;
  const int64_t row_tiles = (gram.n + gram.tile - 1) / gram.tile;
  const int64_t col_tiles = (gram.k + kCubeTile - 1) / kCubeTile;
  const int64_t triangular_tasks = gram.batch * row_tiles * (row_tiles + 1) / 2;
  const int64_t update_tasks = gram.batch * row_tiles * col_tiles;
  // The kernel forms twice the triangular count before dividing. Its loops
  // also add one stride past the end of the valid task range.
  const int64_t task_limit = INT32_MAX - 2 * gram.cores;
  TORCH_CHECK(2 * triangular_tasks <= task_limit && update_tasks <= task_limit,
              "fused Newton-Schulz task count exceeds int32");
  if (gram.k_splits > 1) {
    const int64_t vector_tiles = gram.tile / kVectorTile;
    TORCH_CHECK(triangular_tasks * std::max<int64_t>(gram.k_splits, vector_tiles * vector_tiles) <= task_limit,
                "fused Newton-Schulz Split-K task count exceeds int32");
  }
}

at::Tensor newton_schulz_step(const at::Tensor &x, double a, double b, double c, at::Tensor gram, at::Tensor poly,
                              at::Tensor out) {
  c10::DeviceGuard guard(x.device());
  check_newton_schulz_shape(x);
  const int64_t n = x.size(-2), k = x.size(-1);
  const int batch = x.dim() == 2 ? 1 : static_cast<int>(x.size(0));
  const auto launchers = get_launchers(x.get_device());
  // ND-to-NZ on arch2201 needs the short dimension as the physical row stride.
  const bool transposed = k > launchers.max_input_row_stride;
  const bool prepacked = transposed && !x.is_contiguous();
  check_newton_schulz_buffers(x, gram, poly, out, prepacked);
  const int matrix_arch = matrix_schedule_arch(x.dim(), launchers);
  const std::array<int, 5> key{x.device().index(), static_cast<int>(n), static_cast<int>(k), batch, matrix_arch};
  static thread_local std::map<std::array<int, 5>, FusedNewtonSchulzPlan> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto plan = make_fused_newton_schulz_plan(n, k, batch, transposed, matrix_arch);
    TORCH_CHECK(plan.gram.cores > 0, "Ascend C fused Newton-Schulz tiling failed");
    check_newton_schulz_task_counts(plan);
    if (cache.size() >= 128) {
      cache.clear();
    }
    it = cache.emplace(key, plan).first;
  }
  auto plan = it->second;
  plan.a = static_cast<float>(a);
  plan.b = static_cast<float>(b);
  plan.c = static_cast<float>(c);
  auto workspace = split_k_workspace(plan.gram, gram);
  const bool pack_required = transposed && !prepacked;
  auto kernel_input = pack_required ? x.transpose(-2, -1).contiguous() : x;
  auto kernel_output = pack_required ? at::empty_like(kernel_input) : out;
  auto *workspace_addr = workspace.defined() ? workspace.data_ptr() : nullptr;
  auto stream = c10_npu::getCurrentNPUStream(x.device().index());
  auto launch = launchers.fused_newton_schulz_step;
  auto raw_stream = stream.stream(false);
  if (can_reuse_queued_workspace()) {
    // Like ACLNN, snapshot addresses on the caller thread. These allocations and
    // all accesses share this stream. The task queue orders launches and the
    // native allocator orders cache reuse and physical release.
    auto submit = [launch, plan, raw_stream, workspace_addr, input = kernel_input.data_ptr(),
                   gram_addr = gram.data_ptr(), poly_addr = poly.data_ptr(),
                   output = kernel_output.data_ptr()]() mutable -> int {
      return launch(plan.gram.cores, raw_stream, input, gram_addr, poly_addr, output, workspace_addr, &plan);
    };
    at_npu::native::OpCommand::RunOpApiV3("HmcFusedNewtonSchulzStep", submit, false, &stream);
  } else {
    // Keep the handles live when native caching is disabled or a custom allocator is active.
    auto submit = [launch, plan, raw_stream, kernel_input, gram, poly, kernel_output, workspace]() mutable -> int {
      return launch(plan.gram.cores, raw_stream, kernel_input.data_ptr(), gram.data_ptr(), poly.data_ptr(),
                    kernel_output.data_ptr(), workspace.defined() ? workspace.data_ptr() : nullptr, &plan);
    };
    at_npu::native::OpCommand::RunOpApiV3("HmcFusedNewtonSchulzStep", submit, false, &stream);
  }
  if (pack_required) out.copy_(kernel_output.transpose(-2, -1));
  return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("symm_gemm(Tensor a, Tensor b, *, Tensor(a!) out) -> Tensor(a!)");
  m.def(
    "newton_schulz_step(Tensor x, float a, float b, float c, *, "
    "Tensor(a!) gram, Tensor(b!) poly, Tensor(c!) out) -> Tensor(c!)");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("symm_gemm", TORCH_FN(symm_gemm));
  m.impl("newton_schulz_step", TORCH_FN(newton_schulz_step));
}

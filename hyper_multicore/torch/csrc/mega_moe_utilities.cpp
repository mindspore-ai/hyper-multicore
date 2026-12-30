// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Framework bindings for component-owned MoE utility providers.
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/ATen.h"
#include "ATen/MemoryOverlap.h"
extern "C" void HmcLaunchZeroCold_arch2201(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, uint8_t* guest_experts, int64_t first_bytes,
                                  int64_t second_bytes, int64_t experts);
extern "C" void HmcLaunchZeroCold_arch3510(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, uint8_t* guest_experts, int64_t first_bytes,
                                  int64_t second_bytes, int64_t experts);
#if HMC_UTILITY_ARCH2201
#define HMC_UTILITY_ARCH22(name) (&name##_arch2201)
#else
#define HMC_UTILITY_ARCH22(name) (static_cast<decltype(&name##_arch2201)>(nullptr))
#endif
#if HMC_UTILITY_ARCH3510
#define HMC_UTILITY_ARCH35(name) (&name##_arch3510)
#else
#define HMC_UTILITY_ARCH35(name) (static_cast<decltype(&name##_arch3510)>(nullptr))
#endif
namespace {
template <int32_t Attribute>
int64_t UtilityDeviceAttribute(int32_t device, const char* name) {
  // Cache immutable device attributes on the calling thread, keyed by the
  // logical device. Dynamic execution limits are read separately by the plan.
  thread_local int32_t previous_device = INT32_MIN;
  thread_local int64_t previous_value = 0;
  if (device == previous_device) return previous_value;
  int64_t value = 0;
  const auto status = aclrtGetDeviceInfo(device, static_cast<aclrtDevAttr>(Attribute), &value);
  TORCH_CHECK(status == ACL_SUCCESS && value > 0, "cannot query NPU ", name, " for device ", device,
              ": status=", status, ", value=", value);
  previous_device = device;
  previous_value = value;
  return value;
}

// Older PTA-bundled ACL headers omit the NPU architecture attribute name.
constexpr int32_t kNpuArchAttribute = 601;

template <typename Fn> Fn SelectUtility(int32_t device, Fn arch22, Fn arch35) {
  const auto npu_arch = UtilityDeviceAttribute<kNpuArchAttribute>(device, "architecture");
  switch (npu_arch) {
    case 2201:
      TORCH_CHECK(arch22 != nullptr, "MoE utility provider is missing for NPU_ARCH=2201");
      return arch22;
    case 3510:
      TORCH_CHECK(arch35 != nullptr, "MoE utility provider is missing for NPU_ARCH=3510");
      return arch35;
    default:
      TORCH_CHECK(false, "unsupported NPU architecture for MoE utility: ", npu_arch);
  }
}
using Outputs = std::tuple<at::Tensor&, at::Tensor&>;

void Check(const at::Tensor& first, const at::Tensor& second, const at::Tensor& groups,
           const std::optional<at::Tensor>& guest_experts) {
  TORCH_CHECK(first.dim() == 3 && second.dim() == 3 && groups.dim() == 1,
              "expert gradients must be [E,*,*] and cumulative groups must be one-dimensional");
  if (guest_experts) {
    const auto& ids = *guest_experts;
    TORCH_CHECK(ids.device() == first.device() && ids.scalar_type() == at::kInt &&
                    ids.dim() == 1 && ids.numel() == first.size(0) && ids.is_contiguous(),
                "guest expert IDs must be a contiguous local INT32 vector on the gradient device");
  }
  TORCH_CHECK(first.size(0) == second.size(0) && groups.numel() == first.size(0) + guest_experts.has_value(),
              "gradient expert count must match cumulative groups");
  TORCH_CHECK(first.scalar_type() == second.scalar_type() &&
                  (first.scalar_type() == at::kBFloat16 || first.scalar_type() == at::kFloat),
              "expert gradients must share BF16 or FP32 dtype");
  TORCH_CHECK(groups.scalar_type() == at::kLong, "cumulative groups must be INT64");
  TORCH_CHECK(first.device() == second.device() && first.device() == groups.device(),
              "expert gradients and groups must share a device");
  TORCH_CHECK(first.is_contiguous() && second.is_contiguous() && groups.is_contiguous(),
              "expert gradient outputs and cumulative groups must be contiguous");
}

template <bool FreshOutputs>
Outputs ZeroEmptyNpu(at::Tensor& first, at::Tensor& second, const at::Tensor& groups,
                     const std::optional<at::Tensor>& guest_experts) {
  Check(first, second, groups, guest_experts);
  TORCH_CHECK(first.device().type() == c10::DeviceType::PrivateUse1, "expert gradients must be on NPU");
  at::assert_no_overlap(first, second);
  at::assert_no_overlap(first, groups);
  at::assert_no_overlap(second, groups);
  if (guest_experts) {
    at::assert_no_overlap(first, *guest_experts);
    at::assert_no_overlap(second, *guest_experts);
  }
  if (first.size(0) == 0 || (first.numel() == 0 && second.numel() == 0)) {
    return {first, second};
  }
  const c10::DeviceGuard guard(first.device());
  const int32_t device = first.get_device();
  const auto cores = UtilityDeviceAttribute<ACL_DEV_ATTR_VECTOR_CORE_NUM>(device, "vector-core count");
  const int64_t experts = first.size(0);
  const int64_t first_bytes = first.numel() * first.element_size() / experts;
  const int64_t second_bytes = second.numel() * second.element_size() / experts;
  // RunOpApi submits this launch after the preceding Torch operations on the
  // same task queue. No host synchronization or group-list readback is needed.
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  // FSDP can resize the gradient storage after enqueueing its last reader.
  // Capture addresses on the caller's stream before handing work to the queue.
  auto* first_ptr = static_cast<uint8_t*>(first.data_ptr());
  auto* second_ptr = static_cast<uint8_t*>(second.data_ptr());
  auto* group_ptr = static_cast<uint8_t*>(groups.data_ptr());
  auto* guest_ptr = guest_experts ? static_cast<uint8_t*>(guest_experts->data_ptr()) : nullptr;
  // New backward outputs are allocated on this stream. Reuse is FIFO-ordered
  // with this launch. Keep external operands alive until submission.
  auto run = [=, tensors = std::make_tuple(FreshOutputs ? at::Tensor() : first,
                                           FreshOutputs ? at::Tensor() : second, groups, guest_experts)]() -> int {
    (void)tensors;
    auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcLaunchZeroCold), HMC_UTILITY_ARCH35(HmcLaunchZeroCold));
    launch(cores, stream, first_ptr, second_ptr, group_ptr, guest_ptr, first_bytes, second_bytes, experts);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcZeroEmptyExpertGrad", run);
  return {first, second};
}

Outputs ZeroEmptyMeta(at::Tensor& first, at::Tensor& second, const at::Tensor& groups,
                     const std::optional<at::Tensor>& guest_experts) {
  Check(first, second, groups, guest_experts);
  return {first, second};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("zero_empty_expert_grad_(Tensor(a!) first, Tensor(b!) second, Tensor groups, "
        "Tensor? guest_experts=None) -> (Tensor(a!), Tensor(b!))");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyNpu<false>); }
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyMeta); }

extern "C" void HmcLaunchRouteMetadata_arch2201(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size);
extern "C" void HmcLaunchRouteMetadata_arch3510(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size);
extern "C" void HmcLaunchRoutePreparation_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchRoutePreparation_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchBoundedRoute_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t);
extern "C" void HmcLaunchBoundedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t);
extern "C" void HmcLaunchBoundedIndexedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, uint8_t*, int32_t, int32_t, int32_t, int32_t, uint8_t*);
extern "C" decltype(HmcLaunchBoundedIndexedRoute_arch3510) HmcLaunchBoundedIndexedRoute_arch2201;
namespace {
using PreparedRoute = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
using RouteBuffers = std::tuple<at::Tensor, at::Tensor>;
struct RouteLayout {
  int64_t peers, experts, local, stride, row_stride, bytes, group, programs, copies;
};
RouteLayout CheckRouteLayout(const at::Tensor& input, int64_t rank, int64_t ub,
                            int64_t hidden_size, int64_t header, bool bounded = false) {
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == at::kInt && input.stride(1) == 1,
              "expected row-contiguous int32 [source,expert] or [source,header+expert]");
  const int64_t p = input.size(0), e = input.size(1) - header;
  TORCH_CHECK(p > 0 && e > 0 && e % p == 0 && rank >= 0 && rank < p && p <= INT32_MAX && e <= INT32_MAX / p,
              "invalid geometry");
  const auto row_stride = input.stride(0);
  TORCH_CHECK(row_stride >= e + header && row_stride <= INT32_MAX, "invalid count row stride");
  const auto span = (p - 1) * row_stride + e + header;
  TORCH_CHECK(span <= INT32_MAX, "count matrix span exceeds the native bound");
  const auto local = e / p, stride = (e + 31) / 32 * 32;
  auto aligned = [](int64_t x) { return (x + 7) / 8 * 8; };
  int64_t group = 1;
  while ((group * local) % 16 != 0) ++group;
  const int64_t programs = (p + group - 1) / group;
  int64_t counts_words = aligned(span);
  if (bounded && programs > 1) {
    // Source programs load their rows and the global header. Destination
    // programs load their columns, with each local row aligned by DataCopyPad.
    const auto source_words = aligned((group - 1) * row_stride + e + header + 8);
    const auto destination_words = p * aligned(group * local);
    counts_words = std::max(source_words, std::min(counts_words, destination_words));
  }
  const auto bytes = (counts_words + 3 * stride + 2 * aligned(local)) * 4;
  TORCH_CHECK(ub > 0 && bytes <= ub / 4 * 3 && bytes <= INT32_MAX, "route offset scratch exceeds device UB");
  TORCH_CHECK(hidden_size > 0 && hidden_size <= INT32_MAX, "invalid hidden size");
  return {p, e, local, stride, row_stride, bytes, group, programs, hidden_size == 1 ? 1 : 2};
}
// Shared storage/stream lifetime only. Entry-specific contracts and native
// arguments remain in RouteOffsets, PrepareRoute and BoundedRoute below.
template <typename Launch>
RouteBuffers BuildRouteMetadata(const at::Tensor& input, const RouteLayout& layout,
                                const char* name, Launch launch) {
  c10::DeviceGuard guard(input.device());
  auto offsets = at::empty({layout.copies * (4 * layout.stride + layout.local)}, input.options().dtype(at::kLong));
  auto sizes = at::empty({layout.copies * 2 * layout.stride}, input.options());
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    launch(offsets, sizes, stream);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi(name, run);
  return {offsets, sizes};
}
RouteBuffers RouteOffsets(const at::Tensor& counts, int64_t rank, int64_t ub, int64_t hidden_size) {
  const auto g = CheckRouteLayout(counts, rank, ub, hidden_size, 0);
  return BuildRouteMetadata(counts, g, "HmcRouteOffsets", [=](const auto& offsets, const auto& sizes, void* stream) {
    auto launch = SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchRouteMetadata),
                                HMC_UTILITY_ARCH35(HmcLaunchRouteMetadata));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), g.peers, g.experts, rank, g.stride, g.group,
           g.programs, g.bytes, g.row_stride, hidden_size);
  });
}
PreparedRoute PrepareRoute(const at::Tensor& payload, int64_t rank, int64_t ub, int64_t hidden_size) {
  const auto g = CheckRouteLayout(payload, rank, ub, hidden_size, 3);
  c10::DeviceGuard guard(payload.device());
  auto summary = at::empty({g.peers, 8}, payload.options().dtype(at::kLong));
  auto buffers = BuildRouteMetadata(payload, g, "HmcPrepareRoute",
      [=](const auto& offsets, const auto& sizes, void* stream) {
    auto launch = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchRoutePreparation),
                                HMC_UTILITY_ARCH35(HmcLaunchRoutePreparation));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(payload.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), static_cast<uint8_t*>(summary.data_ptr()), g.peers, g.experts,
           rank, g.stride, g.group, g.programs, g.bytes, g.row_stride, hidden_size);
  });
  return {std::get<0>(buffers), std::get<1>(buffers), summary};
}
void CheckIndexedRouteOperands(const at::Tensor& payload, const RouteLayout& g, int64_t workers,
    int64_t routes, int64_t layout_routes, int64_t wave_compute_rows, const c10::optional<at::Tensor>& ids,
    const c10::optional<at::Tensor>& probabilities, const c10::optional<at::Tensor>& mapping,
    const c10::optional<at::Tensor>& index_scratch) {
  TORCH_CHECK(routes <= layout_routes, "indexed source exceeds its layout bound");
  TORCH_CHECK(probabilities && mapping && index_scratch &&
              workers >= 2 && workers <= 64 && workers % 2 == 0, "invalid indexed route launch");
  const int64_t index_words = 8 * ((layout_routes + 7) / 8 * 8) +
      (wave_compute_rows ? 2 * g.experts : 3 * g.peers);
  TORCH_CHECK(index_words <= INT32_MAX, "indexed route layout exceeds int32 addressable words");
  TORCH_CHECK((ids->scalar_type() == at::kInt || ids->scalar_type() == at::kLong) &&
              probabilities->scalar_type() == at::kFloat && mapping->scalar_type() == at::kInt &&
              index_scratch->scalar_type() == at::kInt && ids->numel() == routes &&
              probabilities->numel() == routes && mapping->numel() == routes &&
              index_scratch->numel() >= index_words,
              "invalid indexed route operands");
  for (const auto* tensor : {&*ids, &*probabilities, &*mapping, &*index_scratch}) {
    TORCH_CHECK(tensor->device() == payload.device() && tensor->is_contiguous(),
                "indexed route operands must be contiguous on the routing device");
  }
}

void CheckBoundedRouteLimits(int64_t capacity, int64_t tokens, int64_t topk, int64_t hidden_size,
    int64_t experts, int64_t scratch_bytes, bool pull, bool indexed, int64_t wave_compute_rows,
    int64_t source_token_bound) {
  TORCH_CHECK(capacity > 0 && capacity <= INT32_MAX / hidden_size && tokens >= 0 &&
              tokens <= INT32_MAX / hidden_size && topk > 0 && topk <= experts &&
              tokens <= INT32_MAX / topk, "invalid device route capacity or input bound");
  TORCH_CHECK(scratch_bytes >= 0 && scratch_bytes <= INT32_MAX && scratch_bytes % 4 == 0,
              "invalid route scratch size");
  TORCH_CHECK(wave_compute_rows == 0 || (!pull && indexed && (wave_compute_rows == 256 || wave_compute_rows == 512)),
              "invalid indexed Push Wave row split");
  TORCH_CHECK(source_token_bound == 0 || (indexed && source_token_bound > 0 &&
              source_token_bound <= INT32_MAX / std::max(hidden_size, topk)),
              "invalid indexed source token bound");
}

std::vector<at::Tensor> RouteViews(const RouteBuffers& buffers, const RouteLayout& g, bool pull) {
  const auto& offsets = std::get<0>(buffers);
  const auto& sizes = std::get<1>(buffers);
  std::vector<at::Tensor> views;
  views.reserve(g.copies * 7 + 1);
  for (int64_t unit = 0; unit < g.copies; ++unit) {
    const auto off = unit * (4 * g.stride + g.local), len = unit * 2 * g.stride;
    auto combine_source = offsets.narrow(0, off + 2 * g.stride, g.experts);
    auto combine_target = offsets.narrow(0, off + 3 * g.stride, g.experts);
    auto combine_size = sizes.narrow(0, len + g.stride, g.experts);
    views.push_back(pull ? combine_target : offsets.narrow(0, off, g.experts));
    views.push_back(pull ? combine_source : offsets.narrow(0, off + g.stride, g.experts));
    views.push_back(pull ? combine_size : sizes.narrow(0, len, g.experts));
    views.push_back(combine_source);
    views.push_back(combine_target);
    views.push_back(combine_size);
    views.push_back(offsets.narrow(0, off + 4 * g.stride, g.local));
  }
  return views;
}

// Allocate the same metadata planes as BoundedRoute without submitting a kernel.
// Keep temporary histograms separate from the records retained for backward.
std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> MxRouteBuffers(
    const at::Tensor& ids, int64_t experts, int64_t peers, int64_t workers, int64_t pull_slots) {
  TORCH_CHECK(experts > 0 && experts <= INT32_MAX / 16 && peers > 0 && experts % peers == 0 &&
              workers > 0 && workers <= INT32_MAX && ids.numel() <= INT32_MAX &&
              (pull_slots == 0 || (pull_slots >= ids.numel() && pull_slots <= INT32_MAX)),
              "invalid fused route layout");
  const auto options = ids.options().dtype(at::kInt);
  const auto stride = (experts + 31) / 32 * 32;
  const auto local = experts / peers;
  const auto offsets = at::empty({2 * (4 * stride + local)}, options.dtype(at::kLong));
  const auto sizes = at::empty({4 * stride}, options);
  const auto header = at::empty({experts + 3}, options);
  const RouteLayout layout{peers, experts, local, stride, 0, 0, 0, 0, 2};
  std::vector<at::Tensor> stores{
      at::empty({pull_slots ? pull_slots : ids.numel()}, options),
      at::empty({pull_slots ? 0 : 2 * ids.numel()}, options),
      at::empty({workers, experts}, options), header, offsets, sizes};
  return {RouteViews({offsets, sizes}, layout, pull_slots != 0), std::move(stores)};
}

std::vector<at::Tensor> BoundedRoute(const at::Tensor& payload, int64_t rank,
    int64_t ub, int64_t hidden_size, int64_t capacity, int64_t tokens, int64_t topk, int64_t scratch_bytes,
    const c10::optional<at::Tensor>& ids, const c10::optional<at::Tensor>& probabilities,
    const c10::optional<at::Tensor>& mapping, const c10::optional<at::Tensor>& index_scratch, int64_t workers,
    bool pull, int64_t wave_compute_rows, int64_t source_token_bound, bool expert_order) {
  const auto g = CheckRouteLayout(payload, rank, ub, hidden_size, 3, true);
  CheckBoundedRouteLimits(capacity, tokens, topk, hidden_size, g.experts, scratch_bytes,
                          pull, ids.has_value(), wave_compute_rows, source_token_bound);
  const int64_t layout_routes = pull && source_token_bound ? source_token_bound * topk : tokens * topk;
  at::Tensor scratch;
  if (scratch_bytes) {
    scratch = at::empty({scratch_bytes}, payload.options().dtype(at::kByte));
  }
  if (ids) {
    CheckIndexedRouteOperands(payload, g, workers, tokens * topk, layout_routes, wave_compute_rows,
                              ids, probabilities, mapping, index_scratch);
  }
  TORCH_CHECK(!expert_order || ids, "Expert order requires indexed routing");
  at::Tensor order;
  if (expert_order) order = at::empty_like(*mapping);
  auto buffers = BuildRouteMetadata(payload, g, ids ? "HmcBoundedIndexedRoute" : "HmcBoundedRoute",
      [=](const auto& offsets, const auto& sizes, void* stream) {
    if (ids) {
      auto launch = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchBoundedIndexedRoute),
                                  HMC_UTILITY_ARCH35(HmcLaunchBoundedIndexedRoute));
      auto address = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
      launch(workers, stream, address(payload), address(offsets), address(sizes),
          g.peers, g.experts, rank, g.stride, g.group, g.programs, g.bytes, g.row_stride, hidden_size,
          capacity, tokens, topk, address(*ids), address(*probabilities), address(*mapping), address(*index_scratch),
          ids->scalar_type() == at::kLong, scratch_bytes ? address(scratch) : nullptr, scratch_bytes,
          wave_compute_rows, source_token_bound, layout_routes, expert_order ? address(order) : nullptr);
      return;
    }
    auto launch = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchBoundedRoute),
                                HMC_UTILITY_ARCH35(HmcLaunchBoundedRoute));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(payload.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), g.peers, g.experts, rank, g.stride, g.group,
           g.programs, g.bytes, g.row_stride, hidden_size, capacity, tokens, topk,
           scratch_bytes ? scratch.data_ptr<uint8_t>() : nullptr, scratch_bytes);
  });
  auto views = RouteViews(buffers, g, pull);
  if (expert_order) views.push_back(order);
  if (scratch_bytes) views.push_back(scratch);
  return views;
}
std::vector<at::Tensor> MxSharedForwardBuffers(const at::Tensor& like,
    const std::vector<std::vector<int64_t>>& shapes, const std::vector<at::ScalarType>& dtypes) {
  TORCH_CHECK(shapes.size() == dtypes.size(), "shared forward buffers require one dtype per shape");
  const auto options = like.options();
  std::vector<at::Tensor> buffers;
  buffers.reserve(shapes.size());
  for (size_t i = 0; i < shapes.size(); ++i) {
    buffers.push_back(at::empty(shapes[i], options.dtype(dtypes[i])));
  }
  return buffers;
}

bool ValidPushDimensions(int64_t rows, int64_t width, int64_t experts) {
  return rows > 0 && rows <= INT32_MAX && width > 0 && width <= INT32_MAX && width % 64 == 0 &&
         experts > 0 && experts <= INT32_MAX;
}

std::vector<at::Tensor> MxPushForwardBuffers(const at::Tensor& hidden, int64_t rows, int64_t width,
                                            int64_t experts, int64_t source_bytes, int64_t workers,
                                            int64_t scratch_bytes, bool unpermute, bool save_x_columns) {
  TORCH_CHECK(hidden.dim() >= 2 && hidden.scalar_type() == at::kBFloat16 && hidden.size(-1) > 0,
              "MXFP8 Push requires BF16 hidden states");
  TORCH_CHECK(ValidPushDimensions(rows, width, experts) && source_bytes > 0 && workers > 0 && scratch_bytes > 0,
              "invalid MXFP8 Push forward buffer dimensions");
  const auto h = hidden.size(-1);
  const auto bf16 = hidden.options();
  const auto fp8 = bf16.dtype(at::kFloat8_e4m3fn);
  const auto bytes = bf16.dtype(at::kByte);
  // Keep each allocation independent: only selected operands survive until backward.
  std::vector<at::Tensor> buffers = {
      at::empty({0}, bf16),
      at::empty({rows, width}, fp8),
      at::empty({rows, width / 64, 2}, bytes),
      at::empty({rows, width}, fp8),
      at::empty({(rows + 63) / 64 + experts, width, 2}, bytes),
      at::empty({rows, 2 * width}, bf16),
      at::empty({rows, h}, bf16),
      at::empty({source_bytes}, bytes),
      at::empty({rows, width}, bf16),
      at::empty({workers, scratch_bytes}, bytes),
      at::empty({unpermute ? hidden.numel() / h : 0, h}, bf16)};
  if (save_x_columns) {
    buffers.push_back(at::empty({rows, h}, fp8));
    buffers.push_back(at::empty({(rows + 63) / 64 + experts, h, 2}, bytes));
  }
  return buffers;
}

std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> MxPushBackwardBuffers(
    const at::Tensor& dy, int64_t rows, int64_t width, int64_t experts, int64_t shared_width,
    int64_t source_bytes, int64_t workers, int64_t scratch_bytes, bool activation, bool shared_activation,
    bool replay_x) {
  TORCH_CHECK(dy.dim() == 2 && dy.scalar_type() == at::kBFloat16 && dy.size(1) > 0 && dy.size(1) % 64 == 0,
              "MXFP8 Push requires BF16 gradients with a packed hidden dimension");
  TORCH_CHECK(ValidPushDimensions(rows, width, experts) && shared_width >= 0 &&
              shared_width <= INT32_MAX && shared_width % 64 == 0 &&
              source_bytes > 0 && workers > 0 && scratch_bytes > 0,
              "invalid MXFP8 Push backward buffer dimensions");
  const auto h = dy.size(1);
  const auto bf16 = dy.options();
  const auto fp8 = bf16.dtype(at::kFloat8_e4m3fn);
  const auto bytes = bf16.dtype(at::kByte);
  using Buffers = std::vector<at::Tensor>;
  auto row = [&](Buffers& out, int64_t m, int64_t n) {
    out.push_back(at::empty({m, n}, fp8));
    out.push_back(at::empty({m, n / 64, 2}, bytes));
  };
  auto column = [&](Buffers& out, int64_t m, int64_t n, int64_t groups) {
    out.push_back(at::empty({m, n}, fp8));
    out.push_back(at::empty({(m + 63) / 64 + groups, n, 2}, bytes));
  };
  // Routed dY rows live in the symmetric receive area. Dense dY needs both axes locally.
  Buffers routed, shared;
  routed.reserve(15);
  if (replay_x) column(routed, rows, h, experts);
  column(routed, rows, h, experts);  // dY
  row(routed, rows, 2 * width);
  column(routed, rows, 2 * width, experts);
  routed.push_back(at::empty({rows, width}, bf16));
  routed.push_back(at::empty({rows, h}, bf16));
  routed.push_back(at::empty({source_bytes}, bytes));
  routed.push_back(at::empty({workers, scratch_bytes}, bytes));
  if (activation) {
    column(routed, rows, width, experts);
    routed.push_back(at::empty({rows, width}, bf16));
  }
  if (shared_width) {
    const auto tokens = dy.size(0);
    shared.reserve(12);
    shared.push_back(at::empty({tokens, shared_width}, bf16));
    shared.push_back(at::empty_like(dy));
    row(shared, tokens, h);
    column(shared, tokens, h, 1);
    row(shared, tokens, 2 * shared_width);
    column(shared, tokens, 2 * shared_width, 1);
    if (shared_activation) column(shared, tokens, shared_width, 1);
  }
  return {std::move(routed), std::move(shared)};
}

std::vector<at::Tensor> Bf16ForwardBuffers(const at::Tensor& like, int64_t rows,
                                         int64_t intermediate, bool include_dispatch) {
  TORCH_CHECK(like.dim() == 2 && rows >= 0 && intermediate > 0 && intermediate <= INT64_MAX / 2,
              "invalid BF16 forward buffer dimensions");
  TORCH_CHECK(like.scalar_type() == at::kBFloat16, "BF16 forward buffers require BF16 input");
  const auto options = like.options();
  std::vector<at::Tensor> result;
  if (include_dispatch) result.push_back(at::empty({rows, like.size(1)}, options));
  result.push_back(at::empty({rows, 2 * intermediate}, options));
  result.push_back(at::empty({rows, intermediate}, options));
  result.push_back(at::empty({rows, like.size(1)}, options));
  return result;
}
std::vector<at::Tensor> Bf16BackwardBuffers(const at::Tensor& like, const at::Tensor& weight1,
    const at::Tensor& weight2, int64_t rows, int64_t intermediate, bool include_dx,
    bool zero_weights, const std::optional<at::ScalarType> weight_grad_dtype,
    const std::optional<at::Tensor>& groups, bool include_swiglu_grad) {
  TORCH_CHECK(like.dim() == 2 && rows >= 0 && intermediate > 0 && intermediate <= INT64_MAX / 2,
              "invalid BF16 backward buffer dimensions");
  TORCH_CHECK(like.scalar_type() == at::kBFloat16 && weight1.device() == like.device() &&
              weight2.device() == like.device(), "BF16 backward operands must share a device");
  const auto options = like.options();
  const auto dtype = weight_grad_dtype.value_or(weight1.scalar_type());
  auto first = zero_weights ? at::zeros_like(weight1, weight1.options().dtype(dtype))
                           : at::empty_like(weight1, weight1.options().dtype(dtype), at::MemoryFormat::Contiguous);
  auto second = zero_weights ? at::zeros_like(weight2, weight2.options().dtype(dtype))
                            : at::empty_like(weight2, weight2.options().dtype(dtype), at::MemoryFormat::Contiguous);
  if (groups) {
    TORCH_CHECK(!zero_weights, "BF16 gradient initialization cannot combine full and selective zeroing");
    if (like.is_meta()) {
      Check(first, second, *groups, std::nullopt);
    } else {
      ZeroEmptyNpu<true>(first, second, *groups, std::nullopt);
    }
  }
  std::vector<at::Tensor> result{first, second, at::empty({rows, intermediate}, options)};
  if (include_swiglu_grad) result.push_back(at::empty({rows, 2 * intermediate}, options));
  if (include_dx) result.push_back(at::empty({rows, like.size(1)}, options));
  return result;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("route_offsets(Tensor counts, int rank, int ub, int hidden_size=1) -> (Tensor, Tensor)");
  m.def("prepare_route(Tensor payload, int rank, int ub, int hidden_size) -> (Tensor, Tensor, Tensor)");
  m.def("bounded_route(Tensor payload, int rank, int ub, int hidden_size, "
         "int capacity, int tokens, int topk, int scratch_bytes=0, Tensor? ids=None, Tensor? probabilities=None, "
        "Tensor(a!)? mapping=None, Tensor(b!)? index_scratch=None, int workers=0, bool pull=True, "
    "int wave_compute_rows=0, int source_token_bound=0, bool expert_order=False) -> Tensor[]");
  m.def("mx_route_buffers(Tensor ids, int experts, int peers, int workers, int pull_slots=0) -> (Tensor[], Tensor[])");
  m.def("mx_shared_forward_buffers(Tensor like, int[][] shapes, ScalarType[] dtypes) -> Tensor[]");
  m.def("mx_push_forward_buffers(Tensor hidden, int rows, int width, int experts, int source_bytes, "
        "int workers, int scratch_bytes, bool unpermute, bool save_x_columns=False) -> Tensor[]");
  m.def("mx_push_backward_buffers(Tensor dy, int rows, int width, int experts, int shared_width, "
        "int source_bytes, int workers, int scratch_bytes, bool activation, bool shared_activation, "
        "bool replay_x=True) -> (Tensor[], Tensor[])");
  m.def("bf16_forward_buffers(Tensor like, int rows, int intermediate, bool include_dispatch) -> Tensor[]");
  m.def("bf16_backward_buffers(Tensor like, Tensor weight1, Tensor weight2, int rows, int intermediate, "
        "bool include_dx, bool zero_weights, ScalarType? weight_grad_dtype=None, Tensor? groups=None, "
        "bool include_swiglu_grad=True) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("route_offsets", RouteOffsets);
  m.impl("prepare_route", PrepareRoute);
  m.impl("bounded_route", BoundedRoute);
  m.impl("mx_shared_forward_buffers", MxSharedForwardBuffers);
  m.impl("mx_route_buffers", MxRouteBuffers);
  m.impl("mx_push_forward_buffers", MxPushForwardBuffers);
  m.impl("mx_push_backward_buffers", MxPushBackwardBuffers);
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}
TORCH_LIBRARY_IMPL(hyper_multicore, CPU, m) {
  m.impl("mx_route_buffers", MxRouteBuffers);
  m.impl("mx_push_forward_buffers", MxPushForwardBuffers);
  m.impl("mx_push_backward_buffers", MxPushBackwardBuffers);
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) {
  m.impl("mx_route_buffers", MxRouteBuffers);
  m.impl("mx_push_forward_buffers", MxPushForwardBuffers);
  m.impl("mx_push_backward_buffers", MxPushBackwardBuffers);
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}

extern "C" void HmcLaunchPermuteFromMapping_arch2201(unsigned blocks, void* stream, uint8_t* tokens, uint8_t* mapping,
                                            uint8_t* probabilities, uint8_t* output, uint8_t* output_probabilities,
                                            int64_t token_count, int64_t row_bytes, int64_t top_k);
extern "C" void HmcLaunchPermuteFromMapping_arch3510(unsigned blocks, void* stream, uint8_t* tokens, uint8_t* mapping,
                                            uint8_t* probabilities, uint8_t* output, uint8_t* output_probabilities,
                                            int64_t token_count, int64_t row_bytes, int64_t top_k);
namespace {
inline void CheckPermutationShapes(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                                   const at::Tensor& output, const at::Tensor& output_probabilities) {
  TORCH_CHECK(
      tokens.dim() == 2 && mapping.dim() == 1 && probabilities.dim() == 2 && output.dim() == 2 &&
          output_probabilities.dim() == 1,
      "expected tokens/output [rows, hidden], mapping/output probabilities [slots], probabilities [tokens, top_k]");
  TORCH_CHECK(tokens.size(1) > 0 && probabilities.size(1) > 0 && probabilities.size(0) == tokens.size(0) &&
                  output.size(0) == probabilities.numel() && output.size(1) == tokens.size(1) &&
                  mapping.numel() == probabilities.numel() && output_probabilities.numel() == mapping.numel(),
              "permutation shapes must describe the same complete Top-K route");
}

void CheckPermutation(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                      const at::Tensor& output, const at::Tensor& output_probabilities) {
  CheckPermutationShapes(tokens, mapping, probabilities, output, output_probabilities);
  TORCH_CHECK(mapping.scalar_type() == at::kInt && probabilities.scalar_type() == at::kFloat &&
                  output_probabilities.scalar_type() == at::kFloat,
              "mapping must be INT32 and probabilities must be FP32");
  TORCH_CHECK(output.scalar_type() == tokens.scalar_type() &&
                  (tokens.scalar_type() == at::kHalf || tokens.scalar_type() == at::kBFloat16 ||
                   tokens.scalar_type() == at::kFloat),
              "token rows must share FP16, BF16 or FP32 dtype");
  TORCH_CHECK(tokens.device() == mapping.device() && tokens.device() == probabilities.device() &&
                  tokens.device() == output.device() && tokens.device() == output_probabilities.device(),
              "permutation inputs and outputs must share a device");
  TORCH_CHECK(tokens.is_contiguous() && mapping.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && output_probabilities.is_contiguous(),
              "permutation inputs and outputs must be contiguous");
}

Outputs PermuteFromMappingNpu(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                              at::Tensor& output, at::Tensor& output_probabilities) {
  CheckPermutation(tokens, mapping, probabilities, output, output_probabilities);
  TORCH_CHECK(tokens.device().type() == c10::DeviceType::PrivateUse1, "token rows must be on NPU");
  for (const auto& input : {tokens, mapping, probabilities}) {
    at::assert_no_overlap(output, input);
    at::assert_no_overlap(output_probabilities, input);
  }
  at::assert_no_overlap(output, output_probabilities);
  if (tokens.size(0) == 0) {
    return {output, output_probabilities};
  }
  const c10::DeviceGuard guard(tokens.device());
  const int32_t device = tokens.get_device();
  const auto cores = UtilityDeviceAttribute<ACL_DEV_ATTR_VECTOR_CORE_NUM>(device, "vector-core count");
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcLaunchPermuteFromMapping),
                                HMC_UTILITY_ARCH35(HmcLaunchPermuteFromMapping));
    launch(cores, stream, static_cast<uint8_t*>(tokens.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           static_cast<uint8_t*>(probabilities.data_ptr()), static_cast<uint8_t*>(output.data_ptr()),
           static_cast<uint8_t*>(output_probabilities.data_ptr()), tokens.size(0),
           tokens.size(1) * tokens.element_size(),
           probabilities.size(1));
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcPermuteFromMapping", run);
  return {output, output_probabilities};
}

Outputs PermuteFromMappingMeta(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                               at::Tensor& output, at::Tensor& output_probabilities) {
  CheckPermutation(tokens, mapping, probabilities, output, output_probabilities);
  return {output, output_probabilities};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "moe_token_permute_from_mapping_out(Tensor tokens, Tensor mapping, Tensor probabilities, "
      "Tensor(a!) output, Tensor(b!) output_probabilities) -> (Tensor(a!), Tensor(b!))");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("moe_token_permute_from_mapping_out", &PermuteFromMappingNpu);
}
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("moe_token_permute_from_mapping_out", &PermuteFromMappingMeta); }

extern "C" void HmcLaunchCapacityReplicaPlan_arch2201(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t);
extern "C" decltype(HmcLaunchCapacityReplicaPlan_arch2201) HmcLaunchCapacityReplicaPlan_arch3510;
extern "C" void HmcLaunchTokenRows_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                            uint32_t, uint32_t, bool, bool, uint32_t);
extern "C" decltype(HmcLaunchTokenRows_arch3510) HmcLaunchTokenRows_arch2201;
namespace {
template <bool Ordered>
at::Tensor TokenRowsMeta(const at::Tensor& rows, const at::Tensor& mapping, bool expand, int64_t choices) {
  const bool packet = expand && rows.scalar_type() == at::kChar;
  TORCH_CHECK(rows.dim() == 2 && (rows.scalar_type() == at::kBFloat16 || packet) && rows.is_contiguous(),
              "Token rows must be a contiguous BF16 matrix or, for expansion only, an INT8 packet matrix");
  TORCH_CHECK(mapping.dim() == 1 && mapping.scalar_type() == at::kInt && mapping.is_contiguous() &&
                  mapping.device() == rows.device(),
              "Token mapping must be a contiguous int32 vector on the input device");
  TORCH_CHECK(choices > 0 && choices <= 512 && (Ordered || choices == 8),
              "Ordered reduction requires Top-K in [1, 512], Top8 for expansion and pairwise reduction");
  TORCH_CHECK(mapping.numel() % choices == 0 && rows.size(0) == mapping.numel() / (expand ? choices : 1),
              "Token mapping length does not match row count");
  // Expansion only uses DMA. Packet strides count opaque 16-bit words and
  // need one 32-byte copy unit. BF16 arithmetic keeps its vector alignment.
  const auto words = packet ? rows.size(1) / 2 : rows.size(1);
  TORCH_CHECK(words > 0 && (words <= 5120 || (Ordered && words <= UINT32_MAX)) &&
                  rows.size(1) % (packet ? 32 : 64) == 0 &&
                  mapping.numel() <= UINT32_MAX / words,
              "Token reduction needs 32-byte aligned packets up to 10240 bytes or 64-aligned BF16 rows "
              "(up to 5120 for expansion or pairwise reduction), and 32-bit word offsets");
  return at::empty({mapping.numel() / (expand ? 1 : choices), rows.size(1)}, rows.options());
}

template <bool Ordered>
at::Tensor TokenRowsNpu(const at::Tensor& rows, const at::Tensor& mapping, bool expand, int64_t choices) {
  const c10::DeviceGuard guard(rows.device());
  auto output = TokenRowsMeta<Ordered>(rows, mapping, expand, choices);
  if (output.numel() == 0) return output;
  auto launch = HMC_UTILITY_ARCH35(HmcLaunchTokenRows);
  if constexpr (Ordered) {
    launch = SelectUtility(rows.get_device(), HMC_UTILITY_ARCH22(HmcLaunchTokenRows), launch);
  } else {
    TORCH_CHECK(launch && UtilityDeviceAttribute<kNpuArchAttribute>(rows.get_device(), "architecture") == 3510,
                "Top8 rows require the A5 utility provider");
  }
  int64_t cores = 0;
  const auto status = aclrtGetDeviceInfo(rows.get_device(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores > 0, "cannot query NPU vector cores for token rows");
  auto stream = c10_npu::getCurrentNPUStream(rows.get_device()).stream(false);
  auto run = [=]() -> int {
    const auto tokens = mapping.numel() / choices;
    launch(std::min(cores, tokens), stream, static_cast<uint8_t*>(output.data_ptr()),
           static_cast<uint8_t*>(rows.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           tokens, rows.scalar_type() == at::kChar ? rows.size(1) / 2 : rows.size(1), expand, Ordered, choices);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcTokenRows", run);
  return output;
}

}  // namespace
extern "C" void HmcLaunchLogicalRouteMetadata_arch2201(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint8_t*, int32_t, int32_t);
extern "C" decltype(HmcLaunchLogicalRouteMetadata_arch2201) HmcLaunchLogicalRouteMetadata_arch3510;
namespace {
// The planner owns this aligned wire. CapacityReplicaRoute checks its shape,
// storage span, scalar bounds and active device before the first launch.
std::pair<at::Tensor, at::Tensor> RouteMetadata(
    const at::Tensor& counts, const at::Tensor& logical_map, int64_t rank, int64_t ub, int64_t hidden_size,
    int64_t source_cap, int64_t cap, int64_t top_k, int64_t receive_percent, int32_t bands, int32_t slots) {
  const int64_t p = counts.size(0), e = counts.size(1) - 3, row_stride = counts.stride(0);
  const auto local = e / p, stride = (e + (bands ? p : 0) + 31) / 32 * 32;
  auto aligned = [](int64_t x) { return (x + 7) / 8 * 8; };
  const auto pitch = aligned(local);
  const auto extra = aligned(e);
  const auto stripe = std::max(8 + aligned(e + 3) + extra, p * pitch + (bands ? 8 * p : 0)) +
                      3 * stride + 4 * pitch;
  const auto bytes = std::max(stripe, 2 * p * pitch) * 4;
  TORCH_CHECK(bytes <= ub / 4 * 3 && bytes <= INT32_MAX / 8, "route offset scratch exceeds device UB");
  const int64_t copies = hidden_size == 1 ? 1 : 2;
  int64_t group = 1;
  while ((group * local) % 16 != 0) ++group;
  int64_t cores = 0;
  const auto status = aclrtGetDeviceInfo(counts.get_device(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores >= 2, "cannot query current NPU vector-core count: ", status);
  const auto limit = cores / 2;
  group *= (p + group * limit - 1) / (group * limit);
  const auto programs = (p + group - 1) / group;
  int64_t blocks = 2 * programs;
  auto offsets = at::empty({copies * (4 * stride + local)}, counts.options().dtype(at::kLong));
  const auto home_words = bands ? 2 * p * pitch : 0;
  auto sizes = at::empty({copies * (2 * stride + home_words)}, counts.options());
  // The callback owns the aligned peer rows until both launches have been enqueued.
  // Do not retain scratch in the route saved for backward.
  auto aux = at::empty({2 * p * pitch + (bands ? 8 * p : 0)}, offsets.options());
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    auto ordered = SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchLogicalRouteMetadata),
                                 HMC_UTILITY_ARCH35(HmcLaunchLogicalRouteMetadata));
    ordered(blocks, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
            static_cast<uint8_t*>(sizes.data_ptr()), static_cast<uint8_t*>(aux.data_ptr()),
            p, e, rank, stride, group, programs, bytes, row_stride, hidden_size,
            source_cap, cap, top_k, receive_percent,
            static_cast<uint8_t*>(logical_map.data_ptr()), bands, slots);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcParallelRouteOffsets", run);
  return {offsets, sizes};
}

template <bool Moon>
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> CapacityReplicaRoute(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t hidden_size,
    int64_t receive_percent, int64_t slots, bool prefix, bool preserve_token_order) {
  TORCH_CHECK(payload.dim() == 2 && payload.is_contiguous() && payload.scalar_type() == at::kInt,
              "bounded replica planning needs a contiguous INT32 count wire");
  const auto peers = payload.size(0), experts = payload.size(1) - 3;
  TORCH_CHECK(peers > 1 && peers <= 4095 && experts >= peers && experts % peers == 0 && rank >= 0 && rank < peers &&
                  cap > 0 && cap <= INT32_MAX && source_cap > 0 && source_cap <= INT32_MAX &&
                  top_k > 0 && top_k <= experts,
              "invalid bounded replica topology");
  TORCH_CHECK(hidden_size > 0 && hidden_size <= INT32_MAX &&
                  source_cap <= INT32_MAX / std::max(hidden_size, top_k),
              "invalid bounded route geometry");
  TORCH_CHECK(receive_percent >= 100 && receive_percent <= INT32_MAX &&
                  source_cap <= INT32_MAX / top_k / peers,
              "invalid replica receive percentage or group row bound");
  TORCH_CHECK(nodes.dim() == 1 && nodes.size(0) == peers && edges.dim() == 2 &&
                  edges.size(0) == peers && edges.size(1) == peers &&
                  nodes.is_contiguous() && edges.is_contiguous() &&
                  nodes.scalar_type() == at::kInt && edges.scalar_type() == at::kInt &&
                  nodes.device() == payload.device() && edges.device() == payload.device(),
              "replica node and MTE tables must be contiguous INT32 on the route device");
  const auto aligned = [](int64_t value) { return (value + 7) / 8 * 8; };
  TORCH_CHECK(slots > 0 && slots <= experts / peers,
              "invalid device replica slot budget");
  TORCH_CHECK(!Moon || (!prefix && peers * slots == experts && top_k <= 512),
              "MoonEP requires Top-K <= 512, full guest slots and source order");
  const auto columns = experts + peers * slots;
  TORCH_CHECK(columns <= INT32_MAX / peers - 18, "replica table exceeds INT32");
  const auto width = columns + 3;
  const auto shared = aligned(experts) + aligned(edges.numel()) + 6 * aligned(peers);
  const auto decision = shared + aligned(experts + 3) + aligned(3 * peers) + (Moon ? 4 : 3) * aligned(peers * slots);
  const auto render = aligned(experts + 3) + aligned(experts) + 2 * aligned(peers) +
                      2 * aligned(width) + aligned(5 * experts) + 8 * peers + aligned(columns);
  // Only the source redistribution requires extra scratch. Both prefix layouts keep two transfer waves.
  const bool redistribute = prefix && !preserve_token_order;
  const int32_t bands = prefix ? (preserve_token_order ? 3 : 1) : 0;
  const auto spread = redistribute ? 2 * aligned(peers) + 24 * peers : 0;
  const auto words = std::max({decision, render, spread, (peers + 1) * 16});
  TORCH_CHECK(ub > 0 && words * 4 <= ub / 4 * 3 && words * 4 <= INT32_MAX,
              "bounded replica planner exceeds device UB or INT32 row capacity");
  const c10::DeviceGuard guard(payload.device());
  // Prefix stripes, source rows and the temporary keep table begin on
  // independent cache lines. Return only the logical columns to the caller.
  const auto pitch = (width + 15) / 16 * 16;
  TORCH_CHECK(pitch <= INT32_MAX / 4 && peers * pitch <= INT32_MAX, "unsupported parallel route transfer geometry");
  auto wire = at::empty({peers, pitch}, payload.options()).narrow(1, 0, width);
  // Two private interval planes follow the public guest IDs.
  auto copies = at::empty({3 * aligned(peers * slots)}, payload.options())
                    .narrow(0, 0, peers * slots).view({peers, slots});
  const auto scratch = 2 * ((peers + 15) / 16 * 16) + (redistribute ? 8 * peers * peers : 0);
  const auto map_words = peers * ((columns + 15) / 16 * 16) + scratch;
  auto mapping = at::empty({map_words}, payload.options());
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    auto elastic = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchCapacityReplicaPlan),
                                 HMC_UTILITY_ARCH35(HmcLaunchCapacityReplicaPlan));
    elastic((experts + 15) / 16, stream, static_cast<uint8_t*>(payload.data_ptr()),
            static_cast<uint8_t*>(nodes.data_ptr()), static_cast<uint8_t*>(edges.data_ptr()),
            static_cast<uint8_t*>(wire.data_ptr()), static_cast<uint8_t*>(copies.data_ptr()),
            static_cast<uint8_t*>(mapping.data_ptr()), peers, experts / peers, rank, cap, source_cap, top_k,
            receive_percent, words * 4, slots, Moon ? 2 : bands);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcCapacityReplicaPlan", run);
  auto [offsets, sizes] = RouteMetadata(wire, mapping, rank, ub, hidden_size, source_cap, cap, top_k,
                                         receive_percent, bands, slots);
  return {wire, copies, offsets, sizes};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("capacity_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent, int slots, bool prefix, "
        "bool preserve_token_order=False) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("moonep_replica_route(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent, int slots, bool prefix, "
        "bool preserve_token_order=False) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("mx_top8_ordered_sum(Tensor rows, Tensor mapping) -> Tensor");
  m.def("ordered_route_sum(Tensor rows, Tensor mapping, int top_k) -> Tensor");
  m.def("mx_top8_rows(Tensor rows, Tensor mapping, bool expand) -> Tensor");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("capacity_replica_route_k64", CapacityReplicaRoute<false>);
  m.impl("moonep_replica_route", CapacityReplicaRoute<true>);
  m.impl("mx_top8_rows", [](const at::Tensor& rows, const at::Tensor& mapping, bool expand) {
    return TokenRowsNpu<false>(rows, mapping, expand, 8);
  });
  m.impl("ordered_route_sum", [](const at::Tensor& rows, const at::Tensor& mapping, int64_t choices) {
    return TokenRowsNpu<true>(rows, mapping, false, choices);
  });
  m.impl("mx_top8_ordered_sum", [](const at::Tensor& rows, const at::Tensor& mapping) {
    return TokenRowsNpu<true>(rows, mapping, false, 8);
  });
}
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) {
  m.impl("mx_top8_rows", [](const at::Tensor& rows, const at::Tensor& mapping, bool expand) {
    return TokenRowsMeta<false>(rows, mapping, expand, 8);
  });
  m.impl("ordered_route_sum", [](const at::Tensor& rows, const at::Tensor& mapping, int64_t choices) {
    return TokenRowsMeta<true>(rows, mapping, false, choices);
  });
  m.impl("mx_top8_ordered_sum", [](const at::Tensor& rows, const at::Tensor& mapping) {
    return TokenRowsMeta<true>(rows, mapping, false, 8);
  });
}
extern "C" void HmcStageMxReplica_arch3510(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

extern "C" decltype(HmcStageMxReplica_arch3510) HmcStageMxReplica_arch2201;

namespace {
void CheckMxCommand(const at::Tensor& packet, const at::Tensor& copies, int64_t weight, int64_t rank) {
  TORCH_CHECK(packet.scalar_type() == at::kByte && packet.is_contiguous() && packet.dim() == 1 &&
              packet.device().type() == c10::DeviceType::PrivateUse1 && packet.data_ptr() &&
              reinterpret_cast<uintptr_t>(packet.data_ptr()) % 8 == 0, "expected contiguous MX command on NPU");
  TORCH_CHECK(copies.device() == packet.device() && copies.dim() == 2 && copies.is_contiguous() &&
              copies.scalar_type() == at::kInt && copies.size(1) > 0 && rank >= 0 && rank < copies.size(0),
              "invalid copy table for MX command");
  TORCH_CHECK(weight > 0 && weight <= INT32_MAX, "invalid projection weight epoch");
  at::assert_no_overlap(packet, copies);
}

void CheckMxDestinations(at::TensorList values, const at::Tensor& groups, const at::Tensor& copies) {
  TORCH_CHECK(groups.device() == copies.device() && groups.dim() == 1 && groups.is_contiguous() &&
              groups.scalar_type() == at::kLong, "expected consecutive MX group offsets");
  TORCH_CHECK(values.size() == 4 && values[0].dim() == 3 && values[0].size(0) > 0, "expected four MX gradients");
  const auto home = values[0].size(0);
  const auto physical = groups.numel() - copies.size(1);
  TORCH_CHECK(physical == home || physical == 2 * home, "inconsistent MX gradient groups");
  for (size_t i = 0; i < values.size(); ++i) {
    const auto& v = values[i];
    TORCH_CHECK(v.dim() == 3 && v.scalar_type() == at::kFloat && v.device() == copies.device() &&
                v.is_contiguous() && v.size(0) == (i < 2 ? home : copies.size(1)) && v.numel() > 0,
                "invalid MX gradient destination");
    TORCH_CHECK(v.sizes().slice(1) == values[i % 2].sizes().slice(1) &&
                reinterpret_cast<uintptr_t>(v.data_ptr()) % 32 == 0, "MX guest and owner records must match");
  }
}

void StageMxCommand(at::Tensor& packet, const at::Tensor& copies, int64_t weight, int64_t rank, int64_t epoch,
                    at::TensorList values, const std::optional<at::Tensor>& groups) {
  CheckMxCommand(packet, copies, weight, rank);
  TORCH_CHECK(epoch >= 0 && epoch < INT32_MAX && (epoch > 0) == groups.has_value(), "invalid return epoch");
  if (groups) CheckMxDestinations(values, *groups, copies);
  else TORCH_CHECK(values.empty(), "unexpected gradient storage in MX forward");
  const int64_t home = groups ? values[0].size(0) : 0;
  const int64_t slots = copies.size(1);
  const auto device = packet.get_device();
  const auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcStageMxReplica),
                                    HMC_UTILITY_ARCH35(HmcStageMxReplica));
  const bool mapped = UtilityDeviceAttribute<kNpuArchAttribute>(device, "architecture") == 2201;
  const auto physical = groups ? groups->numel() - slots : 0;
  TORCH_CHECK(mapped || physical == home, "frozen gradient banks require mapped transfer");
  const int64_t words = 16 + physical + slots + (mapped ? 0 : 4 * copies.size(0));
  TORCH_CHECK(packet.numel() == 64 + (groups ? 24 + 16 * words : 0), "MX command size mismatch");
  std::vector<at::Tensor> inputs{packet, copies};
  inputs.insert(inputs.end(), values.begin(), values.end());
  if (groups) inputs.push_back(*groups);
  std::vector<uint8_t*> data(7, nullptr);
  for (size_t i = 0; i < inputs.size(); ++i) {
    data[i] = static_cast<uint8_t*>(inputs[i].data_ptr());
    for (size_t j = 0; j < i; ++j) at::assert_no_overlap(inputs[i], inputs[j]);
  }
  const int64_t bytes1 = groups ? values[0].nbytes() / home : 0;
  const int64_t bytes2 = groups ? values[1].nbytes() / home : 0;
  const c10::DeviceGuard guard(packet.device());
  const auto cores = groups ? UtilityDeviceAttribute<ACL_DEV_ATTR_VECTOR_CORE_NUM>(device, "vector-core count") : 1;
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  auto run = [=]() -> int {
    (void)inputs;
    launch(cores, stream, data[0], data[1], data[2], data[3], data[4], data[5], data[6],
           weight, epoch, home, slots, rank, words, bytes1, bytes2);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcStageMxReplica", run);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("stage_mx_replica_(Tensor(a!) packet, Tensor copies, int weight, int rank, int epoch, "
        "Tensor(b!)[] gradients, Tensor? groups) -> ()");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("stage_mx_replica_", &StageMxCommand); }

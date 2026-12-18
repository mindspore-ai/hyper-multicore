// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Execute the production RouteOffsets callback with host-only launch failures.
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "ATen/ATen.h"
#include "ATen/core/dispatch/Dispatcher.h"

namespace launch_test {
int injected_status = 0;
int last_status = 0;
int npu_arch = 2201;
int selected_arch = 0;
int callback_status = -1;
int launch_calls = 0;
int status_reads = 0;
int forwarded_compute_rows = 0;
int forwarded_source_token_bound = 0;
}  // namespace launch_test

extern "C" void HmcLaunchRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchRoutePreparation_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}
extern "C" void HmcLaunchRoutePreparation_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchBoundedRoute_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}
extern "C" void HmcLaunchBoundedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchBoundedIndexedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, uint8_t*, int32_t,
    int32_t compute_rows, int32_t source_token_bound, int32_t, uint8_t* order) {
  TORCH_CHECK(order != nullptr, "expert order output must be forwarded");
  launch_test::selected_arch = 3510;
  launch_test::forwarded_compute_rows = compute_rows;
  launch_test::forwarded_source_token_bound = source_token_bound;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

void CheckForwardAllocations() {
  const auto options = at::TensorOptions().dtype(at::kBFloat16);
  auto like = at::empty({7, 4}, options);
  using Forward = std::vector<at::Tensor>(const at::Tensor&, int64_t, int64_t, bool);
  auto forward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bf16_forward_buffers", "")
                     .typed<Forward>();
  for (const int64_t rows : {0, 3, 9}) {
    for (const bool dispatch : {false, true}) {
      const auto values = forward.call(like, rows, 8, dispatch);
      TORCH_CHECK(values.size() == (dispatch ? 4 : 3), "wrong forward allocation count");
      const auto index = dispatch ? 1 : 0;
      TORCH_CHECK(values[index].size(0) == rows && values[index].size(1) == 16 &&
                  values[index + 1].size(0) == rows && values[index + 1].size(1) == 8 &&
                  values[index + 2].size(0) == rows && values[index + 2].size(1) == 4,
                  "forward allocations do not match actual received rows");
      for (const auto& value : values) {
        TORCH_CHECK(value.storage().nbytes() == value.numel() * value.element_size(), "unexpected capacity slack");
      }
    }
  }
  const auto previous = forward.call(like, 3, 8, true);
  previous[0].fill_(2);
  const auto next = forward.call(like, 3, 8, true);
  next[0].fill_(5);
  TORCH_CHECK(previous[0].eq(2).all().item<bool>(), "a later invocation overwrote saved expert input");
}

void CheckMxPushForwardAllocations() {
  const auto hidden = at::empty({2, 3, 64}, at::TensorOptions().dtype(at::kBFloat16));
  using Forward = std::vector<at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int64_t, bool, bool);
  auto forward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::mx_push_forward_buffers", "")
                     .typed<Forward>();
  const auto values = forward.call(hidden, 129, 128, 2, 8448, 32, 768, true, false);
  TORCH_CHECK(values.size() == 11 && values[0].numel() == 0, "wrong Push buffer layout");
  TORCH_CHECK(values[1].scalar_type() == at::kFloat8_e4m3fn && values[2].sizes() == at::IntArrayRef({129, 2, 2}) &&
              values[3].sizes() == values[1].sizes() && values[4].sizes() == at::IntArrayRef({5, 128, 2}),
              "wrong packed activation or grouped column padding");
  TORCH_CHECK(values[7].nbytes() == 8448 && values[9].sizes() == at::IntArrayRef({32, 768}) &&
              values[10].sizes() == at::IntArrayRef({6, 64}), "planned and actual rows were confused");
  const auto next = forward.call(hidden, 129, 128, 2, 8448, 32, 768, false, true);
  TORCH_CHECK(next.size() == 13 && next[11].sizes() == at::IntArrayRef({129, 64}) &&
              next[12].sizes() == at::IntArrayRef({5, 64, 2}), "missing saved input columns");
  TORCH_CHECK(next[10].numel() == 0 && !next[5].is_alias_of(values[5]), "unexpected Push storage reuse");
}

void CheckMxPushBackwardAllocations() {
  using Buffers = std::vector<at::Tensor>;
  using Backward = std::tuple<Buffers, Buffers>(const at::Tensor&, int64_t, int64_t, int64_t, int64_t,
                                                int64_t, int64_t, int64_t, bool, bool, bool);
  auto backward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::mx_push_backward_buffers", "")
                      .typed<Backward>();
  const auto dy = at::empty({65, 64}, at::TensorOptions().dtype(at::kBFloat16));
  const auto [routed, shared] = backward.call(dy, 129, 128, 2, 192, 8448, 32, 768, true, true, true);
  TORCH_CHECK(routed.size() == 15 && shared.size() == 12, "missing activation replay buffers");
  TORCH_CHECK(routed[1].sizes() == at::IntArrayRef({5, 64, 2}) && !routed[0].is_alias_of(routed[2]) &&
              routed[10].nbytes() == 8448 && routed[11].sizes() == at::IntArrayRef({32, 768}) &&
              routed[14].sizes() == at::IntArrayRef({129, 128}), "invalid routed Push backward layout");
  TORCH_CHECK(shared[0].sizes() == at::IntArrayRef({65, 192}) && shared[1].sizes() == dy.sizes() &&
              shared[11].sizes() == at::IntArrayRef({3, 192, 2}), "shared replay must use actual rows");
  const auto [saved, dense] = backward.call(dy, 129, 128, 2, 192, 8448, 32, 768, false, true, false);
  TORCH_CHECK(saved.size() == 10 && dense.size() == 12 && !saved[0].is_alias_of(routed[0]),
              "routed replay must be independent of shared replay and previous calls");
  const auto [replay, empty] = backward.call(dy.narrow(0, 0, 0), 129, 128, 2, 192, 8448, 32, 768, true, false, true);
  TORCH_CHECK(replay.size() == 15 && empty.size() == 10 && empty[0].numel() == 0,
              "an empty source rank may still receive routed rows");
  const auto no_shared = backward.call(dy, 129, 128, 2, 0, 8448, 32, 768, true, false, true);
  TORCH_CHECK(std::get<1>(no_shared).empty(), "unexpected shared expert storage");
}

void CheckBackwardAllocations() {
  const auto options = at::TensorOptions().dtype(at::kBFloat16);
  auto like = at::empty({7, 4}, options);
  auto first = at::empty({2, 16, 4}, options), second = at::empty({2, 4, 8}, options);
  using Backward = std::vector<at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      int64_t, int64_t, bool, bool, std::optional<at::ScalarType>);
  auto backward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bf16_backward_buffers", "")
                      .typed<Backward>();
  const auto gradients = backward.call(like, first, second, 3, 8, true, true, at::kFloat);
  TORCH_CHECK(gradients.size() == 5 && gradients[0].scalar_type() == at::kFloat &&
              gradients[0].eq(0).all().item<bool>() && gradients[1].eq(0).all().item<bool>() &&
              gradients[2].size(0) == 3 && gradients[3].size(0) == 3 && gradients[4].size(0) == 3,
              "backward allocation or zero-initialization mismatch");
}

extern "C" void HmcLaunchZeroCold_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 2201;
  throw std::logic_error("unexpected cold-gradient launch");
}

extern "C" void HmcLaunchZeroCold_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 3510;
  throw std::logic_error("unexpected cold-gradient launch");
}

extern "C" void HmcLaunchPermuteFromMapping_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                            int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 2201;
  throw std::logic_error("unexpected permutation launch");
}

extern "C" void HmcLaunchPermuteFromMapping_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                            int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 3510;
  throw std::logic_error("unexpected permutation launch");
}

void CheckRouteLaunch(const std::string& mode) {
  auto counts = at::zeros({2, 4}, at::TensorOptions().dtype(at::kInt));
  if (mode == "bounded" || mode == "indexed") {
    using Optional = std::optional<at::Tensor>;
    using Route = std::vector<at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int64_t, int64_t, const Optional&, const Optional&, const Optional&,
                                          const Optional&, int64_t, bool, int64_t, int64_t, bool);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bounded_route", "").typed<Route>();
    auto payload = at::zeros({2, 7}, counts.options());
    const bool indexed = mode == "indexed";
    Optional ids, probabilities, mapping, index;
    if (indexed) {
      ids = at::zeros({256}, counts.options());
      probabilities = at::zeros({256}, counts.options().dtype(at::kFloat));
      mapping = at::zeros({256}, counts.options());
      index = at::zeros({8 * 256 + 2 * 4}, counts.options());
    }
    auto views = route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), payload,
                                  0, 262144, 128, 384, 128, 2, 0,
                                  ids, probabilities, mapping, index, indexed ? 8 : 0, !indexed, indexed ? 256 : 0,
                                  indexed ? 192 : 0, indexed);
    TORCH_CHECK(views.size() == (indexed ? 15 : 14) && views[6].numel() == 2 && views[13].numel() == 2,
                "bounded route must return row and element views");
    if (indexed) {
      TORCH_CHECK(views.back().sizes() == mapping->sizes() &&
                  launch_test::forwarded_compute_rows == 256 && launch_test::forwarded_source_token_bound == 192 &&
                  views[0].data_ptr() != views[4].data_ptr(),
                  "indexed Push must use Dispatch offsets and forward the Wave row split and source bound");
    } else {
      TORCH_CHECK(views[0].data_ptr() == views[4].data_ptr() && views[1].data_ptr() == views[3].data_ptr() &&
                  views[2].data_ptr() == views[5].data_ptr(), "Pull metadata aliases changed");
    }
  } else if (mode == "prepare") {
    using Route = std::tuple<at::Tensor, at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::prepare_route", "").typed<Route>();
    auto payload = at::zeros({2, 7}, counts.options());
    route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), payload, 0, 262144, 128);
  } else {
    using Route = std::tuple<at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::route_offsets", "").typed<Route>();
    route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), counts, 0, 262144, 128);
  }
}

bool IsExpectedUnsupported(const c10::Error& error) {
  return std::string(error.what()).find("unsupported NPU architecture for MoE utility") != std::string::npos &&
         launch_test::launch_calls == 0 && launch_test::status_reads == 0;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    return 2;
  }
  launch_test::injected_status = std::stoi(argv[1]);
  launch_test::npu_arch = std::stoi(argv[2]);
  CheckForwardAllocations();
  CheckMxPushForwardAllocations();
  CheckMxPushBackwardAllocations();
  CheckBackwardAllocations();
  const bool supported = launch_test::npu_arch == 2201 || launch_test::npu_arch == 3510;
  bool raised = false;
  try {
    CheckRouteLaunch(argv[3]);
  } catch (const c10::Error& error) {
    if (!supported && IsExpectedUnsupported(error)) {
      return 0;
    }
    std::cerr << error.what() << '\n';
    return 1;
  } catch (const std::runtime_error& error) {
    raised = true;
    if (std::string(error.what()) != "launch status " + std::to_string(launch_test::injected_status)) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
  if (launch_test::launch_calls != 1 || launch_test::status_reads != 1 ||
      launch_test::callback_status != launch_test::injected_status || raised != (launch_test::injected_status != 0)) {
    std::cerr << "launch status was not propagated to RunOpApi\n";
    return 1;
  }
  if (!supported || launch_test::selected_arch != launch_test::npu_arch) return 9;
  return 0;
}

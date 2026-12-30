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
static bool ordered_sum = false;
static uint32_t choices = 8;
static int band_layout = 1;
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

static void RecordLaunch(int arch) {
  launch_test::selected_arch = arch;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchTokenRows_arch3510(unsigned blocks, void*, uint8_t* output, uint8_t* rows,
                                           uint8_t* mapping, uint32_t tokens, uint32_t words,
                                            bool expand, bool ordered, uint32_t choices) {
  if (choices != launch_test::choices) throw std::logic_error("unexpected number of choices");
  if (ordered != launch_test::ordered_sum) throw std::logic_error("incorrect Top8 reduction order");
  if (!output || !rows || !mapping || tokens != (expand ? 41U : 3U) || blocks != (expand ? 40U : 3U) ||
      (expand ? (words != 128 && words != 2640) : words != 64)) {
    throw std::logic_error("unexpected Top8 launch");
  }
  RecordLaunch(3510);
}

extern "C" void HmcLaunchTokenRows_arch2201(unsigned blocks, void*, uint8_t* output, uint8_t* rows,
                                           uint8_t* mapping, uint32_t tokens, uint32_t words,
                                            bool expand, bool ordered, uint32_t choices) {
  if (choices != launch_test::choices) throw std::logic_error("unexpected number of choices");
  if (!ordered || expand || !output || !rows || !mapping || tokens != 3 || blocks != 3 || words != 64)
    throw std::logic_error("unexpected A3 ordered reduction");
  RecordLaunch(2201);
}

static void CheckLogical(int arch, uint8_t* rows, int ep, int e, int bytes, int stride,
                         uint8_t* map, int bands, int slots) {
  if (!map || !rows || ep != 64) throw std::logic_error("missing logical stripes");
  if (e != 512 || stride != 528 || slots != 2 || bands != launch_test::band_layout ||
      bytes != (8 + 520 + 512 + 3 * 576 + 4 * 8) * 4)
    throw std::logic_error("wrong multi-slot stripe geometry");
  RecordLaunch(arch);
}

extern "C" void HmcLaunchLogicalRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t, int32_t, int32_t, int32_t percent, uint8_t* map, int32_t bands, int32_t slots) {
  if (percent != 200) throw std::logic_error("wrong logical receive percentage");
  CheckLogical(2201, rows, ep, e, bytes, stride, map, bands, slots);
}

extern "C" void HmcLaunchLogicalRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t, int32_t, int32_t, int32_t percent, uint8_t* map, int32_t bands, int32_t slots) {
  if (percent != 200) throw std::logic_error("wrong logical receive percentage");
  CheckLogical(3510, rows, ep, e, bytes, stride, map, bands, slots);
}

extern "C" void HmcLaunchCapacityReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent,
    int32_t, int32_t slots, int32_t layout) {
  if (blocks != 24 || percent != 200 || slots != 2 || layout != launch_test::band_layout)
    throw std::logic_error("wrong capacity plan");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchCapacityReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent,
    int32_t, int32_t slots, int32_t layout) {
  if (blocks != 24 || percent != 200 || slots != 2 || layout != launch_test::band_layout)
    throw std::logic_error("wrong capacity plan");
  RecordLaunch(3510);
}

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

extern "C" void HmcLaunchBoundedIndexedRoute_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, uint8_t*, int32_t,
    int32_t compute_rows, int32_t source_token_bound, int32_t, uint8_t* order) {
  TORCH_CHECK(order != nullptr, "expert order output must be forwarded");
  launch_test::selected_arch = 2201;
  launch_test::forwarded_compute_rows = compute_rows;
  launch_test::forwarded_source_token_bound = source_token_bound;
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
      int64_t, int64_t, bool, bool, std::optional<at::ScalarType>, const std::optional<at::Tensor>&, bool);
  auto backward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bf16_backward_buffers", "")
                      .typed<Backward>();
  const auto gradients = backward.call(like, first, second, 3, 8, true, true, at::kFloat, std::nullopt, true);
  TORCH_CHECK(gradients.size() == 5 && gradients[0].scalar_type() == at::kFloat &&
              gradients[0].eq(0).all().item<bool>() && gradients[1].eq(0).all().item<bool>() &&
              gradients[2].size(0) == 3 && gradients[3].size(0) == 3 && gradients[4].size(0) == 3,
              "backward allocation or zero-initialization mismatch");
  const auto meta = options.device(at::kMeta);
  auto groups = at::empty({2}, meta.dtype(at::kLong));
  const auto selective = backward.call(at::empty({7, 4}, meta), at::empty({2, 16, 4}, meta),
      at::empty({2, 4, 8}, meta), 3, 8, false, false, at::kFloat, groups, true);
  TORCH_CHECK(selective.size() == 4 && selective[0].scalar_type() == at::kFloat &&
              selective[0].sizes() == first.sizes() && selective[1].sizes() == second.sizes(),
              "selective backward allocation must preserve expert geometry");
  const auto reused = backward.call(like, first, second, 3, 8, true, true, at::kFloat, std::nullopt, false);
  TORCH_CHECK(reused.size() == 4 && reused[2].size(1) == 8 && reused[3].size(1) == 4,
              "storage reuse must omit the SwiGLU gradient without dropping gate dX");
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

static void CheckTokenRows(const std::string& operation) {
  const auto options = at::TensorOptions().dtype(at::kInt);
  const auto key = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1);
  using Transform = at::Tensor(const at::Tensor&, const at::Tensor&, bool);
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::mx_top8_rows", "")
                .typed<Transform>();
  const bool expand = operation == "expand" || operation == "packet";
  const bool packet = operation == "packet";
  const int choices = static_cast<int>(launch_test::choices);
  const int tokens = expand ? 41 : 3;
  const int width = packet ? 5280 : (expand ? 128 : 64);
  auto rows = at::empty({tokens * (expand ? 1 : choices), width}, packet ? at::kChar : at::kBFloat16);
  auto mapping = at::zeros({tokens * choices}, options);
  at::Tensor result;
  if (operation == "ordered_six") {
    using Sum = at::Tensor(const at::Tensor&, const at::Tensor&, int64_t);
    auto sum = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::ordered_route_sum", "").typed<Sum>();
    result = sum.redispatch(key, rows, mapping, choices);
  } else if (operation == "ordered_sum") {
    using Sum = at::Tensor(const at::Tensor&, const at::Tensor&);
    auto sum = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::mx_top8_ordered_sum", "")
                   .typed<Sum>();
    result = sum.redispatch(key, rows, mapping);
  } else {
    result = op.redispatch(key, rows, mapping, expand);
  }
  if (result.size(0) != tokens * (expand ? choices : 1) || result.size(1) != width ||
      result.scalar_type() != rows.scalar_type()) throw std::logic_error("invalid token result shape");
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
  const std::string operation(argv[3]);
  const bool stable = operation == "capacity_ordered";
  launch_test::band_layout = stable ? 3 : 1;
  launch_test::choices = operation == "ordered_six" ? 6 : 8;
  const bool ordered_rows = operation == "ordered_sum" || operation == "ordered_six";
  launch_test::ordered_sum = ordered_rows;
  const bool token_rows = ordered_rows || operation == "reduce" || operation == "expand" || operation == "packet";
  const bool supported = ((!token_rows || ordered_rows) && launch_test::npu_arch == 2201) ||
                         launch_test::npu_arch == 3510;
  bool raised = false;
  try {
    const auto options = at::TensorOptions().dtype(at::kInt);
    const auto key = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1);
    if (token_rows) {
      CheckTokenRows(operation);
    } else if (operation == "capacity" || stable) {
      using Capacity = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
          const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
          int64_t, int64_t, int64_t, bool, bool);
      auto op = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::capacity_replica_route_k64", "")
                    .typed<Capacity>();
      auto [wire, copies, off, sz] = op.redispatch(key, at::zeros({64, 387}, options), at::zeros({64}, options),
          at::ones({64, 64}, options), 0, 253952, 65536, 4096, 8, 5120, 200, 2, true, stable);
      if (wire.size(1) != 515 || copies.size(0) != 64 || copies.size(1) != 2 ||
          off.numel() != 2 * (4 * 576 + 8) || sz.numel() != 4 * (576 + 64 * 8)) return 13;
    } else {
      CheckRouteLaunch(operation);
    }
  } catch (const c10::Error& error) {
    const auto message = token_rows && !ordered_rows ? "Top8 rows require the A5 utility provider"
                              : "unsupported NPU architecture for MoE utility";
    if (!supported && std::string(error.what()).find(message) != std::string::npos &&
        launch_test::launch_calls == 0 && launch_test::status_reads == 0) {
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
  const bool ordered = operation == "capacity" || stable;
  const auto expected = ordered && !raised ? 2 : 1;
  if (launch_test::launch_calls != expected || launch_test::status_reads != expected ||
      launch_test::callback_status != launch_test::injected_status || raised != (launch_test::injected_status != 0)) {
    std::cerr << "launch status was not propagated to RunOpApi\n";
    return 1;
  }
  if (!supported || launch_test::selected_arch != launch_test::npu_arch) return 9;
  return 0;
}

extern "C" void HmcStageMxReplica_arch2201(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  throw std::logic_error("unexpected MX command launch");
}

extern "C" void HmcStageMxReplica_arch3510(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  throw std::logic_error("unexpected MX command launch");
}

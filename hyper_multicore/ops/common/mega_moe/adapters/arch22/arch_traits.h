// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace MulticoreMx {
struct IndexedRowTransfer;
}

// Keep the utility, vector and cube translation units independent. Include
// only the corresponding primitive headers at the point of instantiation.
namespace hyper_multicore::moe_route {
struct RouteIndices;
}
namespace MulticoreRuntime {
struct Bf16Traits;
namespace Arch22 {

struct ReplicaGradient;
struct Matrix;
struct SwiGlu;
struct Epilogue;

template <typename Format>
struct Compute;

template <>
struct Compute<Bf16Traits> {
  using Gmm = Matrix;
  using Activation = SwiGlu;
  using Restore = Epilogue;
};

struct ArchTraits {
  static constexpr unsigned kWaveStoreSpan = 4;
  static constexpr bool kBalanceBeforeMatching = true;
  static constexpr bool kQueueReturn = false;
  static constexpr bool kScaled = false;
  using RouteIndices = hyper_multicore::moe_route::RouteIndices;
  using IndexedRows = MulticoreMx::IndexedRowTransfer;
  using ReplicaGradient = Arch22::ReplicaGradient;
  template <typename Format>
  using Compute = Arch22::Compute<Format>;
};
}  // namespace Arch22
}  // namespace MulticoreRuntime

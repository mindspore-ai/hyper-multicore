// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace MulticoreMx {
struct IndexedRowTransfer;
}

#include "../../formats/bf16_traits.h"
#include "../../formats/mxfp8_traits.h"

namespace MulticoreRuntime::Arch35 {
struct RouteIndices;

struct ReplicaGradient;
struct DenseProjection;
struct ScaledProjection;

template <typename Format>
struct Compute;

template <>
struct Compute<Bf16Traits> {
  using Gmm = DenseProjection;
};

template <>
struct Compute<Mxfp8Traits> {
  using Gmm = ScaledProjection;
};

struct ArchTraits {
  static constexpr unsigned kWaveStoreSpan = 1;
  static constexpr bool kBalanceBeforeMatching = false;
  static constexpr bool kQueueReturn = true;
  static constexpr bool kScaled = true;
  using RouteIndices = Arch35::RouteIndices;
  using IndexedRows = MulticoreMx::IndexedRowTransfer;
  using ReplicaGradient = Arch35::ReplicaGradient;
  template <typename Format>
  using Compute = Arch35::Compute<Format>;
};
}  // namespace MulticoreRuntime::Arch35

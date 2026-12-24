// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace MulticoreRuntime {
template <unsigned Bytes, bool Scales, bool ReuseDy>
struct FormatTraits {
  static constexpr unsigned kBytes = Bytes;
  static constexpr bool kScales = Scales;
  static constexpr bool kReuseDy = ReuseDy;
};

template <typename Arch, typename Format>
using Compute = typename Arch::template Compute<Format>;
}  // namespace MulticoreRuntime

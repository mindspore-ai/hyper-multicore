// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_PARAM_LAYOUT_H
#define HYPER_MEGA_KDA_BWD_PARAM_LAYOUT_H

#include <cstdint>
#include "kernel_operator.h"

namespace MulticoreKdaBwd {

// B2 assigns head pairs to cubes. The two AIV lanes own the even and odd heads.
// Owned and contiguous writers keep at most two partials per lane in UB.
// Dense writers use a full row of partials in GM instead.
struct ParamGradLayout {
  uint32_t pairs;
  uint32_t chunks;
  uint32_t cubes;
  bool cubeDiag;
  bool owned;
  bool contiguous;

  __aicore__ inline uint32_t JobCount(uint32_t core) const {
    const uint32_t total = chunks * pairs;
    return total / cubes + (core < total % cubes ? 1U : 0U);
  }

  __aicore__ inline uint32_t JobStart(uint32_t core) const {
    if (!contiguous) return core;
    const uint32_t total = chunks * pairs;
    const uint32_t rem = total % cubes;
    return core * (total / cubes) + (core < rem ? core : rem);
  }

  // For a valid contiguous job in [0, chunks * pairs). If base is zero,
  // all valid jobs are in the first group of writers.
  __aicore__ inline uint32_t CoreForJob(uint32_t job) const {
    const uint32_t base = chunks * pairs / cubes;
    const uint32_t rem = chunks * pairs % cubes;
    const uint32_t split = rem * (base + 1U);
    if (job < split) return job / (base + 1U);
    return rem + (job - split) / base;
  }

  __aicore__ inline uint32_t FirstPair(uint32_t core) const {
    return contiguous ? JobStart(core) / chunks : core;
  }

  __aicore__ inline uint32_t SlotCount(uint32_t core) const {
    if (owned) return pairs / cubes;
    if (!contiguous || JobCount(core) == 0U) return 0U;
    return (JobStart(core) + JobCount(core) - 1U) / chunks - FirstPair(core) + 1U;
  }
};

__aicore__ inline ParamGradLayout MakeParamGradLayout(
    uint32_t heads, uint32_t chunks, uint32_t cubes, bool hasLowerBound, float lowerBound) {
  const uint32_t pairs = heads >> 1;
  const uint32_t total = chunks * pairs;
  const bool diag = hasLowerBound && lowerBound >= -5.5f;
  const bool owned = diag && pairs % cubes == 0U && pairs / cubes <= 2U;
  const bool contiguous = diag && !owned && total > 0U && (total + cubes - 1U) / cubes <= chunks + 1U;
  return {pairs, chunks, cubes, diag, owned, contiguous};
}

__aicore__ inline uint32_t ParamHead(uint32_t firstPair, uint32_t step, uint32_t slot, uint32_t lane) {
  return ((firstPair + slot * step) << 1) + lane;
}

__aicore__ inline uint32_t ParamBiasSlot(uint32_t writer, uint32_t slot) {
  return writer * 2U + slot;
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_PARAM_LAYOUT_H

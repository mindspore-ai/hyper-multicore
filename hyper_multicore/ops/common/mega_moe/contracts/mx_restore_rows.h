// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
// Two banks, each with two BF16 inputs, two FP32 accumulators and one
// BF16 output. Keep every buffer aligned even when the last tile is short.
HMC_MOE_INLINE uint32_t ResidualTileCapacity(uint32_t ub_bytes) {
  constexpr uint32_t bytes = 2 * (3 * sizeof(uint16_t) + 2 * sizeof(float));
  constexpr uint32_t align = 32;
  return ub_bytes / bytes / align * align;
}

struct RestoreRowRange {
  uint64_t first;
  uint64_t length;
};

// Each active lane may own a different number of descriptors. Split the
// actual invocation once by lane, then within that lane by descriptor.
HMC_MOE_INLINE RestoreRowRange PartitionRestoreRows(uint64_t rows, uint64_t index,
                                                    uint64_t splits, uint32_t multiplicity) {
  if (!multiplicity || !splits || splits % multiplicity || index >= splits) return {0, 0};
  const uint64_t group = index / multiplicity, groups = splits / multiplicity;
  const uint64_t width = rows / groups, extra = rows % groups;
  const uint64_t first = group * width + (group < extra ? group : extra);
  const uint64_t length = width + (group < extra);
  const uint64_t part = index % multiplicity, n = length / multiplicity, tail = length % multiplicity;
  return {first + part * n + (part < tail ? part : tail), n + (part < tail)};
}
}  // namespace MulticoreMx

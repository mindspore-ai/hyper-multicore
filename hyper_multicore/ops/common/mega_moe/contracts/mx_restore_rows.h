// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
struct RestoreRowRange {
  uint64_t first;
  uint64_t length;
};

// On 32 Cube cores ordered restore can encode two tasks per active AIV as
// indices 2*g and 2*g+1 out of 96. Both must use the same group boundaries
// as their single-task neighbours, even when the runtime row count shrinks.
HMC_MOE_INLINE RestoreRowRange PartitionRestoreRows(uint64_t rows, uint64_t index, uint64_t splits,
                                                   bool ordered_32_cube) {
  constexpr uint64_t kGroups = 48;
  const bool paired = ordered_32_cube && splits == 2 * kGroups;
  const uint64_t group = paired ? index / 2 : index;
  const uint64_t groups = paired ? kGroups : splits;
  const uint64_t width = rows / groups, extra = rows % groups;
  const uint64_t first = group * width + (group < extra ? group : extra);
  const uint64_t length = width + (group < extra);
  if (!paired) return {first, length};
  const uint64_t left = (length + 1) / 2;
  if (index % 2 == 0) return {first, left};
  return {first + left, length - left};
}
}  // namespace MulticoreMx

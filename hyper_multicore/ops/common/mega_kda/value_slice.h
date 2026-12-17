// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_VALUE_SLICE_H
#define HYPER_MEGA_KDA_VALUE_SLICE_H

#include <stdint.h>
#include "kernel_operator.h"

namespace MulticoreKda {

struct ValueSlice {
  uint32_t head;
  uint32_t column;
  uint32_t width;
};

// All active heads have the same chunk count on this rank. Fit the widest
// possible group of workers in a single wave. A zero width means no work.
__aicore__ inline ValueSlice ReplayValueSlice(uint32_t mask, uint32_t core, uint32_t cores) {
  uint32_t count = 0U;
  for (uint32_t bits = mask; bits; bits &= bits - 1U) ++count;
  const uint32_t splits = count * 4U <= cores ? 4U : (count * 2U <= cores ? 2U : 1U);
  if (core >= count * splits) return {0U, 0U, 0U};
  uint32_t ordinal = core / splits;
  for (uint32_t head = 0U; mask; ++head, mask >>= 1U) {
    if (mask & 1U) {
      if (ordinal == 0U) return {head, core % splits, 128U / splits};
      --ordinal;
    }
  }
  return {0U, 0U, 0U};
}

}  // namespace MulticoreKda
#endif  // HYPER_MEGA_KDA_VALUE_SLICE_H

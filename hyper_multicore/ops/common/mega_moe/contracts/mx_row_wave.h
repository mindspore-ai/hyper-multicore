// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_ROW_WAVE_H_
#define HYPER_MULTICORE_MX_ROW_WAVE_H_
#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
// Both projections and SwiGLU derive exactly the same range from the original
// device group list. A full 256-row tile preserves the 64-row scale pairs.
HMC_MOE_INLINE uint64_t MxRowWaveCut(uint64_t rows) {
  const uint64_t first = ((rows + 511) / 512) * 256;
  return first < rows ? first : rows;
}
}  // namespace MulticoreMx
#endif

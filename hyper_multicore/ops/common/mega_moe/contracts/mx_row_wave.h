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

// Slots at or below this row count execute as a single unsplit wave to avoid
// small-tile GMM/SwiGLU/Combine launch overhead while hot slots still pipeline.
constexpr uint64_t kWaveMinRows = 8192ULL;

// Partition rows into wave_count contiguous chunks aligned to 256-row tiles
// (preserving 64-row MXFP8 scale pairs). Matches MxRowWaveCut for wave_count == 2
// when rows > kWaveMinRows.
HMC_MOE_INLINE void MxRowWaveSlice(uint64_t rows, uint32_t wave_idx, uint32_t wave_count,
                                   uint64_t& out_begin, uint64_t& out_end) {
  if (wave_count <= 1 || rows == 0 || rows <= kWaveMinRows) {
    out_begin = 0;
    out_end = wave_idx == 0 ? rows : 0;
    return;
  }
  const uint64_t unit = static_cast<uint64_t>(wave_count) * 256ULL;
  const uint64_t step = ((rows + unit - 1) / unit) * 256ULL;
  const uint64_t begin = static_cast<uint64_t>(wave_idx) * step;
  if (begin >= rows) {
    out_begin = rows;
    out_end = rows;
    return;
  }
  const uint64_t next = begin + step;
  out_begin = begin;
  out_end = (wave_idx + 1 == wave_count || next >= rows) ? rows : next;
}
}  // namespace MulticoreMx
#endif

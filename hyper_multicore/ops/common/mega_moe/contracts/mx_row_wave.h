// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_ROW_WAVE_H_
#define HYPER_MULTICORE_MX_ROW_WAVE_H_
#include <cstdint>
#include "moe_inline.h"

namespace MulticoreMx {
// At most eight wave events per slot are reserved by the indexed runtime.
constexpr uint32_t MX_GMM_WAVE_MAX = 8;
constexpr uint64_t MX_WAVE_TILE = 256;

// The two-band replica planner and its consumers share the same aligned cut.
HMC_MOE_INLINE uint64_t MxRowWaveCut(uint64_t rows) {
  constexpr uint64_t pair = 2 * MX_WAVE_TILE;
  const uint64_t first = (rows / pair + (rows % pair != 0)) * MX_WAVE_TILE;
  return first < rows ? first : rows;
}

// For power-of-two wave budgets, only grow the pipeline once the current
// bands exceed a full Cube row sweep. Keep the original small-slot rule.
HMC_MOE_INLINE uint32_t MxActiveRowWaves(uint64_t rows, uint32_t budget, uint32_t cubes) {
  const uint64_t sweep = MX_WAVE_TILE * cubes;
  if (budget <= 1 || rows <= sweep || rows / MX_WAVE_TILE < budget) return 1;
  if (budget & (budget - 1)) return budget;
  uint32_t active = 2;
  while (active < budget && rows > sweep * active) active *= 2;
  return active;
}

// GMM, quantization and Combine use the launch width, not their own task
// counts. Keep a slot in one pass when its aligned row bands fit across
// the Cubes. This avoids another set of short projections and PUTs.
// Inactive waves still participate in dependency accounting.
HMC_MOE_INLINE void MxRowWaveSlice(uint64_t rows, uint32_t wave_idx, uint32_t wave_count,
                                   uint32_t cubes, uint64_t& out_begin, uint64_t& out_end) {
  wave_count = MxActiveRowWaves(rows, wave_count, cubes);
  const uint64_t full = rows / MX_WAVE_TILE;
  if (wave_count <= 1 || wave_idx >= wave_count) {
    out_begin = 0;
    out_end = wave_idx == 0 ? rows : 0;
    return;
  }
  // Count the tail in load balancing only when the last wave will still
  // have a full tile. For two large waves this preserves MxRowWaveCut.
  const uint64_t tiles = full + (full >= 2ULL * wave_count && rows % MX_WAVE_TILE != 0);
  const uint64_t per = tiles / wave_count;
  const uint64_t extra = tiles % wave_count;
  const uint64_t first = wave_idx * per + (wave_idx < extra ? wave_idx : extra);
  out_begin = first * MX_WAVE_TILE;
  out_end = wave_idx + 1 == wave_count ? rows : (first + per + (wave_idx < extra)) * MX_WAVE_TILE;
}

// Keep wave zero even on an empty slot. Its input wait and its Down event
// finish the original cross-rank Dispatch and Combine protocol.
HMC_MOE_INLINE bool MxInactiveSuffix(uint64_t rows, uint32_t index, uint32_t waves, uint32_t cubes) {
  if (!index || index >= waves || waves > MX_GMM_WAVE_MAX || !cubes) return false;
  uint64_t begin = 0, end = 0;
  MxRowWaveSlice(rows, index, waves, cubes, begin, end);
  return begin == end;
}
}  // namespace MulticoreMx
#endif

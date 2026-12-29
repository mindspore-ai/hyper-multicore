// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdint>

#include "common/mega_moe/contracts/mx_row_wave.h"

static void CheckSlices(uint32_t cubes) {
  using MulticoreMx::MX_GMM_WAVE_MAX;
  using MulticoreMx::MX_WAVE_TILE;
  using MulticoreMx::MxRowWaveCut;
  using MulticoreMx::MxRowWaveSlice;
  for (uint32_t count = 1; count <= MX_GMM_WAVE_MAX; ++count) {
    for (uint64_t rows = 0; rows <= 50000; ++rows) {
      uint64_t cursor = 0;
      for (uint32_t wave = 0; wave < count; ++wave) {
        uint64_t begin, end;
        MxRowWaveSlice(rows, wave, count, cubes, begin, end);
        assert(begin <= end && end <= rows);
        assert(MulticoreMx::MxInactiveSuffix(rows, wave, count, cubes) == (wave != 0 && begin == end));
        if (rows < MX_WAVE_TILE * count || rows <= MX_WAVE_TILE * cubes) {
          assert(begin == 0 && end == (wave == 0 ? rows : 0));
        } else {
          assert(end - begin >= MX_WAVE_TILE);
        }
        if (count == 2 && rows > MX_WAVE_TILE * cubes && rows >= 4 * MX_WAVE_TILE) {
          assert((wave == 0 ? end : begin) == MxRowWaveCut(rows));
        }
        if (begin == end) continue;
        assert(begin == cursor && begin % 256 == 0);
        cursor = end;
      }
      assert(cursor == rows);
    }
  }
}

int main() {
  for (uint32_t cubes = 2; cubes <= 64; cubes *= 2) CheckSlices(cubes);
  CheckSlices(13);
  CheckSlices(28);
}

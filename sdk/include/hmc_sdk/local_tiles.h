// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace HmcSdk {
struct Tile {
  unsigned offset;
  unsigned count;
};

// The caller owns the block mapping and scratch storage. This loop accepts
// independent tiles only, with no external wait, signal or provider credit.
template <class Program, bool OnVector, class Implementation>
__aicore__ inline bool RunLocalTiles(unsigned worker, unsigned workers, unsigned extent, unsigned width,
                                    unsigned opcode, Implementation &impl) {
  if (worker >= workers || !width || !extent) return false;
  const unsigned tiles = 1 + (extent - 1) / width;
  for (unsigned i = worker; i < tiles;) {
    const unsigned offset = i * width;
    const unsigned remaining = extent - offset;
    const Tile tile{offset, remaining < width ? remaining : width};
    if (Program::template Run<OnVector, true>(opcode, impl, tile) != Program::Completion::Worker) return false;
    if (tiles - i <= workers) break;
    i += workers;
  }
  return true;
}
}  // namespace HmcSdk

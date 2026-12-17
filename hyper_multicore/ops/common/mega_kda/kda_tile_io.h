// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_TILE_IO_H
#define HYPER_MEGA_KDA_TILE_IO_H

#include "kernel_operator.h"

namespace MegaKdaTile {
using namespace AscendC;  // NOLINT(build/namespaces)

// Only write the inactive suffix. The caller fences the original producer and
// consumer pipes, including writes to disjoint rows of the same UB allocation.
__aicore__ inline void ZeroTail(LocalTensor<float> tile, uint32_t valid, uint32_t rows, uint32_t width) {
  if (valid < rows) {
    Duplicate(tile[valid * width], 0.0f, (rows - valid) * width);
  }
}

__aicore__ inline void ZeroTail(LocalTensor<bfloat16_t> tile, uint32_t valid, uint32_t rows, uint32_t width) {
  if (valid < rows) {
    Duplicate(tile[valid * width].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0U), (rows - valid) * width);
  }
}

// Sequence tiles here have contiguous, block-aligned rows. Never read past
// the valid GM span or overwrite live rows in an incremental cache.
__aicore__ inline void LoadSeqTileZeroPad(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                                         uint32_t valid, uint32_t rows, uint32_t width) {
  if (valid != 0U) {
    DataCopy(dst, src, valid * width);
  }
  ZeroTail(dst, valid, rows, width);
}

// Segment membership is not equivalent to row count in a packed chunk.
// Assign zero directly so a stale NaN or infinity cannot survive masking.
template <uint32_t Segment>
__aicore__ inline void ZeroOutsideSegment(LocalTensor<float> tile, LocalTensor<uint32_t> meta,
                                          uint32_t start, uint32_t rows, uint32_t width) {
  for (uint32_t row = 0; row < rows; ++row) {
    if ((meta.GetValue(start + row) & Segment) == 0U) {
      Duplicate(tile[row * width], 0.0f, width);
    }
  }
}

}  // namespace MegaKdaTile
#endif  // HYPER_MEGA_KDA_TILE_IO_H

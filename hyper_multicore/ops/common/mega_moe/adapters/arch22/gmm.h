// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "matmul_intf.h"
#include "../../indexed_projection.h"

namespace MulticoreRuntime::Arch22 {
// Each task owns one contiguous expert or wave. The caller binds the three
// starts and the logical lane, including for the shared expert. The 910C
// grouped provider uses this same MDL tile and keeps the entire K reduction.
// Interleave both operands over a small grid. Keep K contiguous within
// one output tile, including partial tiles and ragged expert boundaries.
struct Tile {
  uint32_t row, col;
};

__aicore__ inline Tile TileAt(uint32_t index, uint32_t rows, uint32_t cols) {
  if (rows <= 5) return {index / cols, index % cols};
  constexpr uint32_t side = 8;
  const uint32_t firstRow = index / (side * cols) * side;
  const uint32_t height = rows - firstRow < side ? rows - firstRow : side;
  const uint32_t offset = index - firstRow * cols;
  const uint32_t firstCol = offset / (side * height) * side;
  const uint32_t width = cols - firstCol < side ? cols - firstCol : side;
  const uint32_t local = offset - firstCol * height;
  // A cyclic shift for each column is bijective even on a ragged grid.
  const uint32_t row = local % height;
  return {firstRow + row, firstCol + (row + local / height) % width};
}

// Enable UnitFlag for activation projections. TN keeps the original
// FP32 reduction and completion semantics.
template <bool TransA>
inline constexpr auto kProjectionConfig = GetMDLConfig(false, false, 0, false, false, false, !TransA);

struct Matrix {
  uint32_t m, n, k, lane, lanes;

  template <typename Descriptor, typename Buffers>
  __aicore__ static inline void Run(const Descriptor &r, Buffers buffers) {
    const Matrix task{r.m, r.n, r.k, r.cube_index, r.cube_count};
    if (r.layout == static_cast<uint32_t>(MulticoreMx::MxLayout::TN)) {
      if (r.output_dtype != static_cast<uint32_t>(MulticoreMx::MxOutput::FP32)) AscendC::Trap();
      if (!r.k && !(r.flags & MulticoreMx::MX_GMM_PREZEROED_OUTPUT)) {
        return MulticoreMx::ZeroMxWeightGradient(r, buffers.y);
      }
      task.Run<true, false, float>(buffers.x, buffers.w, buffers.y);
    } else if (r.layout == static_cast<uint32_t>(MulticoreMx::MxLayout::NT)) {
      task.Run<false, true, bfloat16_t>(buffers.x, buffers.w, buffers.y);
    } else {
      task.Run<false, false, bfloat16_t>(buffers.x, buffers.w, buffers.y);
    }
  }

  __aicore__ inline TCubeTiling Tiling() const {
    TCubeTiling t{};
    t.usedCoreNum = lanes;
    t.M = t.singleCoreM = m;
    t.N = n;
    t.Ka = t.Kb = t.singleCoreK = k;
    t.baseM = 128;
    t.baseN = t.singleCoreN = 256;
    t.baseK = 64;
    t.depthA1 = t.depthB1 = 8;
    t.stepM = t.stepN = 1;
    t.shareL1Size = 393216;
    t.shareL0CSize = 131072;
    t.batchM = t.batchN = t.singleBatchM = t.singleBatchN = 1;
    t.stepKa = t.stepKb = 4;
    t.dbL0A = t.dbL0B = 2;
    t.dbL0C = 1;
    return t;
  }

  template <bool TransA, bool TransB, typename Output>
  __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result) const {
    static_assert(!(TransA && TransB), "Only NN, NT and TN are routed projections");
    // TN with K == 0 is prezeroed by the owning projection before launch.
    if (!m || !n || !k) return;
    if (lane >= lanes) AscendC::Trap();
    using A = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, TransA>;
    using B = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, TransB>;
    using C = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, Output>;
    using Bias = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
    AscendC::TPipe pipe;
    auto t = Tiling();
    matmul::MatmulImpl<A, B, C, Bias, kProjectionConfig<TransA>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&t, &pipe);
    AscendC::GlobalTensor<bfloat16_t> a, b;
    AscendC::GlobalTensor<Output> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(left));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(right));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ Output *>(result));
    const uint32_t rowTiles = (m + t.baseM - 1) / t.baseM;
    const uint32_t colTiles = (n + t.baseN - 1) / t.baseN;
    for (uint32_t i = lane; i < rowTiles * colTiles; i += lanes) {
      const Tile tile = TileAt(i, rowTiles, colTiles);
      const uint64_t row = tile.row * t.baseM;
      const uint64_t col = tile.col * t.baseN;
      mm.SetOrgShape(m, n, k);
      mm.SetSingleShape(m - row < t.baseM ? m - row : t.baseM, n - col < t.baseN ? n - col : t.baseN, k);
      mm.SetTensorA(a[TransA ? row : row * k], TransA);
      mm.SetTensorB(b[TransB ? col * k : col], TransB);
      mm.template IterateAll<false>(c[row * n + col], 0);
    }
    mm.End();
    AscendC::PipeBarrier<PIPE_ALL>();
  }
};
}  // namespace MulticoreRuntime::Arch22

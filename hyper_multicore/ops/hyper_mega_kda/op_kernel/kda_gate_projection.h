// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_GATE_PROJECTION_H
#define HYPER_MEGA_KDA_GATE_PROJECTION_H

#include "common/mega_kda/kda_cube_raw.h"

namespace MulticoreKda {
using namespace AscendC;  // NOLINT(build/namespaces)

// Extra bindings follow local_events. Each worker owns complete output tiles,
// so K is never split across cores and each output is rounded exactly once.
enum ProjectionBinding : uint32_t {
  HIDDEN = 23, WFA, WFB, WBETA, WG, FA_TMP,
};

struct GateCube : KdaRawCubePipe {
  using BF = bfloat16_t;
  uint32_t tokens = 0;
  __aicore__ inline void Copy(LocalTensor<BF> dst, GlobalTensor<BF> src,
                             uint32_t rows, uint32_t cols, uint32_t stride) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = cols;
    p.srcDValue = stride;
    p.dstNzNStride = 1;
    p.dstNzC0Stride = rows;
    DataCopy(dst, src, p);
  }

  // ND x ND^T. Double buffer both L1 and L0. The L1 W tile is already
  // in the fractal order required by L0B for row-major linear weights.
  __aicore__ inline void Tile(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t row, uint32_t col,
                             uint32_t n, uint32_t stride, uint32_t k) {
    // Aligned packs can end in one 64-row chunk. Match both the ND->NZ
    // stride and L0C writeback to that chunk, without reading a padded tile.
    const uint32_t m = tokens - row >= 128U ? 128U : 64U;
    GlobalTensor<BF> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(x) + static_cast<uint64_t>(row) * k);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(w) + col * k);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(y) + static_cast<uint64_t>(row) * stride + col);
    const uint32_t block = k == 128 ? 128 : 256;
    for (uint32_t i = 0; i < k; i += block) {
      const uint32_t page = (i / block) & 1U;
      auto left = l1.Get<BF>()[page * 98304];
      auto right = left[32768];
      if (i >= 2 * block) WaitFlag<HardEvent::MTE1_MTE2>(page);
      Copy(left, a[i], m, block, k);
      Copy(right, b[i], n, block, k);
      SetFlag<HardEvent::MTE2_MTE1>(page);
      WaitFlag<HardEvent::MTE2_MTE1>(page);
      for (uint32_t j = 0; j < block; j += 64) {
        const uint32_t slot = (j / 64) & 1U;
        auto aa = l0a.Get<BF>()[slot * 16384];
        auto bb = l0b.Get<BF>()[slot * 16384];
        LoadData2DParams p{};
        p.repeatTimes = 4;
        p.srcStride = m / 16;
        for (uint32_t r = 0; r < m / 16; ++r) {
          LoadData(aa[r * 1024], left[j * m + r * 256], p);
        }
        p.repeatTimes = n / 4;
        p.srcStride = 1;
        LoadData(bb, right[j * n], p);
        if (j + 64 == block && i + 2 * block < k) SetFlag<HardEvent::MTE1_MTE2>(page);
        SetFlag<HardEvent::MTE1_M>(slot);
        WaitFlag<HardEvent::MTE1_M>(slot);
        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        mm.k = 64;
        mm.cmatrixInitVal = (i + j == 0);
        Mmad(L0C(), aa, bb, mm);
        WaitMToMte1();
      }
    }
    WaitMToFix();
    StoreBf16Gm(c, L0C(), m, n, stride);
    // Drain the last two slots before the next tile restarts at slot 0.
    // FIX -> M alone does not order the next MTE1/MTE2 loads.
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void Run(uint32_t id, GM_ADDR *io, const HyperMegaKdaLaunchTilingData *t) {
    Init(384 * 1024);
    tokens = t->seqLocal;
    const uint32_t width = t->numHeads * 128;
    const uint32_t rows = (tokens + 127U) / 128U;
    const uint32_t tiles = rows * (width / 256);
    for (uint32_t index = id; index < tiles + 2 * rows; index += t->numCubeCores) {
      if (index < 2 * rows) {
        const bool fa = index < rows;
        const uint32_t n = fa ? 128 : t->numHeads;
        Tile(io[HIDDEN], io[fa ? WFA : WBETA], io[fa ? FA_TMP : IDX_BETA_IN],
             (index % rows) * 128, 0, n, n, 4096);
      } else {
        const uint32_t tile = index - 2 * rows;
        Tile(io[HIDDEN], io[WG], io[IDX_G_OUT], (tile % rows) * 128, (tile / rows) * 256, 256, width, 4096);
      }
    }
    // Every Cube may consume FA rows produced by another Cube.
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x0, PIPE_FIX>(10U);
    CrossCoreWaitFlag<0x0, PIPE_MTE2>(10U);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = id; i < tiles; i += t->numCubeCores) {
      Tile(io[FA_TMP], io[WFB], io[IDX_G_IN], (i % rows) * 128, (i / rows) * 256, 256, width, 128);
    }
    Destroy();
  }
};

__aicore__ inline void RunGateProjection(uint32_t id, GM_ADDR *io, const HyperMegaKdaLaunchTilingData *t) {
  if (io[HIDDEN] == nullptr || io[WFA] == nullptr) AscendC::Trap();
  constexpr uint32_t ready = 9U;
  if ASCEND_IS_AIC {
    GateCube cube;
    cube.Run(id, io, t);
    CrossCoreSetFlag<0x2, PIPE_FIX>(ready);
  }
  if ASCEND_IS_AIV {
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(ready);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}
}  // namespace MulticoreKda
#endif  // HYPER_MEGA_KDA_GATE_PROJECTION_H

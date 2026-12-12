/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HYPER_MEGA_KDA_INTER_SUMMARY_PAIR_H
#define HYPER_MEGA_KDA_INTER_SUMMARY_PAIR_H

#include "kda_cp_primitives.h"

namespace MulticoreKda {

constexpr uint32_t INTER_SUMMARY_WIDTH = 128U;
constexpr uint32_t INTER_SUMMARY_CHUNK = 64U;
constexpr uint32_t INTER_SUMMARY_SLOT_BYTES = 384U * 1024U;
constexpr uint32_t INTER_SUMMARY_W_TILE = INTER_SUMMARY_CHUNK * INTER_SUMMARY_WIDTH;
constexpr uint32_t INTER_SUMMARY_STATE_TILE = INTER_SUMMARY_WIDTH * INTER_SUMMARY_WIDTH;

// A paired summary's B recurrence is the zero-initialized FwdH recurrence.
// Retain its inputs in the training cache instead of overwriting the same
// scratch tile each chunk. The M recurrence still uses the original scratch.
struct FwdHLocalCache {
  __gm__ float *states;
  __gm__ float *values;

  __aicore__ inline void Init(GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t) {
    const auto layout = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, t->headDim, t->chunkSize);
    states = reinterpret_cast<__gm__ float *>(inputs[IDX_BWD_CACHE] + layout.hChunksOff);
    values = reinterpret_cast<__gm__ float *>(inputs[IDX_BWD_CACHE] + layout.vNewOff);
  }

  __aicore__ inline void Bind(uint64_t hc, GlobalTensor<float> &h, GlobalTensor<float> &v) const {
    h.SetGlobalBuffer(states + hc * INTER_SUMMARY_STATE_TILE, INTER_SUMMARY_STATE_TILE);
    v.SetGlobalBuffer(values + hc * INTER_SUMMARY_W_TILE, INTER_SUMMARY_W_TILE);
  }
};

struct InterSummaryScratch {
  GlobalTensor<float> wB, wM, deltaB, deltaM;
  GlobalTensor<float> vB, vM, stateB, stateM;

  __aicore__ inline void Bind(GM_ADDR base) {
    auto *out = reinterpret_cast<__gm__ float *>(base);
    wB.SetGlobalBuffer(out, INTER_SUMMARY_W_TILE);
    deltaB.SetGlobalBuffer(out + INTER_SUMMARY_W_TILE, INTER_SUMMARY_STATE_TILE);
    wM.SetGlobalBuffer(out + INTER_SUMMARY_W_TILE + INTER_SUMMARY_STATE_TILE, INTER_SUMMARY_W_TILE);
    deltaM.SetGlobalBuffer(out + 2U * INTER_SUMMARY_W_TILE + INTER_SUMMARY_STATE_TILE, INTER_SUMMARY_STATE_TILE);
    auto *in = out + 2U * (INTER_SUMMARY_W_TILE + INTER_SUMMARY_STATE_TILE);
    vB.SetGlobalBuffer(in, INTER_SUMMARY_W_TILE);
    vM.SetGlobalBuffer(in + INTER_SUMMARY_W_TILE, INTER_SUMMARY_W_TILE);
    stateB.SetGlobalBuffer(in + 2U * INTER_SUMMARY_W_TILE, INTER_SUMMARY_STATE_TILE);
    stateM.SetGlobalBuffer(in + 2U * INTER_SUMMARY_W_TILE + INTER_SUMMARY_STATE_TILE, INTER_SUMMARY_STATE_TILE);
  }
};

template <bool Wide, bool Transpose>
__aicore__ inline void InterSummaryProducts(
    KdaRawCubePipe &cube, GlobalTensor<float> lhs, GlobalTensor<float> rhsB,
    GlobalTensor<float> rhsM, GlobalTensor<float> outB, GlobalTensor<float> outM) {
  (void)Wide;
  constexpr uint32_t m = Transpose ? INTER_SUMMARY_WIDTH : INTER_SUMMARY_CHUNK;
  constexpr uint32_t k = Transpose ? INTER_SUMMARY_CHUNK : INTER_SUMMARY_WIDTH;
  constexpr uint32_t n = INTER_SUMMARY_WIDTH;
  auto l1Left = cube.L1AtFp32(0);
  auto l1RightB = cube.L1AtFp32(32U * 1024U);
  auto l1RightM = cube.L1AtFp32(96U * 1024U);
  auto l0Left = cube.L0AFp32();
  auto l0Right = cube.L0BFp32();
  auto l0Out = cube.L0C();

  cube.CopyGmToL1NzFp32(l1Left, lhs, INTER_SUMMARY_CHUNK, n, n, INTER_SUMMARY_CHUNK);
  cube.CopyGmToL1NzFp32(l1RightB, rhsB, k, n, n, k);
  cube.CopyGmToL1NzFp32(l1RightM, rhsM, k, n, n, k);
  cube.WaitMte2ToMte1();
  if constexpr (Transpose) {
    cube.LoadL0A_Trans_Fp32(l0Left, l1Left, m, k, INTER_SUMMARY_CHUNK, n);
  } else {
    cube.LoadL0A_NoT_Fp32(l0Left, l1Left, m, k, m);
  }
  cube.LoadL0B_NoT_Fp32(l0Right, l1RightB, k, n, k, n);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(l0Out, l0Left, l0Right, m, n, k, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(outB, l0Out, m, n, n);
  cube.WaitFixToM();

  cube.LoadL0B_NoT_Fp32(l0Right, l1RightM, k, n, k, n);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(l0Out, l0Left, l0Right, m, n, k, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(outM, l0Out, m, n, n);
  cube.WaitFixToM();
}

template <bool Wide, uint32_t Slots>
__aicore__ inline void RunBatchedInterSummaryAic(
    uint32_t head, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, GM_ADDR scratch,
    uint32_t headStride, bool cacheLocal = false) {
  if ASCEND_IS_AIC {
    KdaRawCubePipe cube;
    cube.Init(160U * 1024U, 32U * 1024U, 64U * 1024U, 64U * 1024U);
    FwdHLocalCache local{};
    if (cacheLocal) local.Init(inputs, t);
    InterSummaryScratch buffers[Slots];
    for (uint32_t slot = 0; slot < Slots; ++slot) {
      buffers[slot].Bind(scratch + slot * INTER_SUMMARY_SLOT_BYTES);
    }
    for (uint32_t chunk = 0; chunk < t->numChunks; ++chunk) {
      for (uint32_t slot = 0; slot < Slots; ++slot) {
        const uint64_t hc = static_cast<uint64_t>(head + slot * headStride) * t->numChunks + chunk;
        GlobalTensor<float> w;
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ResolveKdaFwdBases(inputs, t).w) + hc * INTER_SUMMARY_W_TILE,
                          INTER_SUMMARY_W_TILE);
        auto &s = buffers[slot];
        if (cacheLocal) local.Bind(hc, s.stateB, s.vB);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot);
        InterSummaryProducts<Wide, false>(cube, w, s.stateB, s.stateM, s.wB, s.wM);
        CrossCoreSetFlag<0x2, PIPE_FIX>(4U * slot + 1U);
      }
      for (uint32_t slot = 0; slot < Slots; ++slot) {
        const uint64_t hc = static_cast<uint64_t>(head + slot * headStride) * t->numChunks + chunk;
        GlobalTensor<float> kg;
        kg.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(ResolveKdaFwdBases(inputs, t).kg) + hc * INTER_SUMMARY_W_TILE,
                           INTER_SUMMARY_W_TILE);
        auto &s = buffers[slot];
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot + 2U);
        InterSummaryProducts<Wide, true>(cube, kg, s.vB, s.vM, s.deltaB, s.deltaM);
        CrossCoreSetFlag<0x2, PIPE_FIX>(4U * slot + 3U);
      }
    }
    for (uint32_t slot = 0; slot < Slots; ++slot) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot);
    }
    cube.Destroy();
  }
}

__aicore__ inline void PublishInterSummaryState(
    InterSummaryScratch &s, LocalTensor<float> b, LocalTensor<float> m,
    LocalTensor<bfloat16_t> cast, uint32_t sub, uint32_t flag) {
  (void)cast;
  constexpr uint32_t halfState = INTER_SUMMARY_STATE_TILE / 2U;
  DataCopy(s.stateB[sub * halfState], b, halfState);
  DataCopy(s.stateM[sub * halfState], m, halfState);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(flag);
}

__aicore__ inline void StoreInterSummaryPair(
    uint32_t h, uint32_t sub, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t,
    LocalTensor<float> b, LocalTensor<float> m) {
  constexpr uint32_t halfState = INTER_SUMMARY_STATE_TILE / 2U;
  const uint64_t groupOff = (h / t->headsPerGroup) * 2ULL * t->sendScanGroupHalfBytes;
  const uint64_t headOff = static_cast<uint64_t>(h % t->headsPerGroup) * INTER_SUMMARY_STATE_TILE +
                           sub * halfState;
  GM_ADDR self = inputs[IDX_WORKSPACE] + t->wsScanSelfOff + groupOff;
  GM_ADDR send = inputs[IDX_SEND_BUF] + t->sendScanOff + groupOff;
  GlobalTensor<float> selfB, selfM, sendB, sendM;
  selfB.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(self) + headOff, halfState);
  selfM.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(self + t->sendScanGroupHalfBytes) + headOff, halfState);
  sendB.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(send) + headOff, halfState);
  sendM.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(send + t->sendScanGroupHalfBytes) + headOff, halfState);
  PipeBarrier<PIPE_ALL>();
  DataCopy(selfB, b, halfState);
  DataCopy(selfM, m, halfState);
  DataCopy(sendB, b, halfState);
  DataCopy(sendM, m, halfState);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ComputeInterSummaryValues(
    InterSummaryScratch &s, const KdaFwdBases &bases, uint64_t hc, uint32_t sub, uint32_t slot,
    LocalTensor<float> &tmp, LocalTensor<float> &subtract) {
  constexpr uint32_t halfTile = INTER_SUMMARY_W_TILE / 2U;
  GlobalTensor<float> u;
  u.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bases.u) + hc * INTER_SUMMARY_W_TILE +
                    sub * halfTile, halfTile);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot + 1U);
  DataCopy(tmp, u, halfTile);
  DataCopy(subtract, s.wB[sub * halfTile], halfTile);
  PipeBarrier<PIPE_ALL>();
  Sub(tmp, tmp, subtract, halfTile);
  PipeBarrier<PIPE_ALL>();
  DataCopy(s.vB[sub * halfTile], tmp, halfTile);
  PipeBarrier<PIPE_ALL>();
  DataCopy(tmp, s.wM[sub * halfTile], halfTile);
  PipeBarrier<PIPE_ALL>();
  Muls(tmp, tmp, -1.0f, halfTile);
  PipeBarrier<PIPE_ALL>();
  DataCopy(s.vM[sub * halfTile], tmp, halfTile);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(4U * slot + 2U);
}

__aicore__ inline void RunTwoHeadInterSummaryAiv(
    uint32_t head, uint32_t sub, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, GM_ADDR scratch,
    uint32_t headStride, bool cacheLocal = false) {
  if ASCEND_IS_AIV {
    constexpr uint32_t d = INTER_SUMMARY_WIDTH;
    constexpr uint32_t halfD = d / 2U;
    constexpr uint32_t halfState = INTER_SUMMARY_STATE_TILE / 2U;
    constexpr uint32_t halfTile = INTER_SUMMARY_W_TILE / 2U;
    constexpr uint32_t stateBytes = halfState * sizeof(float);
    constexpr uint32_t tmpOffset = 4U * stateBytes;
    constexpr uint32_t sharedOffset = tmpOffset + stateBytes;
    constexpr uint32_t expOffset = sharedOffset + halfTile * sizeof(float);

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, expOffset + halfD * 9U * sizeof(float));
    LocalTensor<float> b[2] = {arena.GetWithOffset<float>(halfState, 0),
                                arena.GetWithOffset<float>(halfState, 2U * stateBytes)};
    LocalTensor<float> m[2] = {arena.GetWithOffset<float>(halfState, stateBytes),
                                arena.GetWithOffset<float>(halfState, 3U * stateBytes)};
    auto tmp = arena.GetWithOffset<float>(halfState, tmpOffset);
    auto subtract = arena.GetWithOffset<float>(halfTile, sharedOffset);
    // The vector subtraction must complete before this space becomes the
    // BF16 result. MTE3 completes before the next operand reuses the space.
    auto cast = arena.GetWithOffset<bfloat16_t>(halfState, sharedOffset);
    auto exp = arena.GetWithOffset<float>(halfD, expOffset);
    auto expRow = arena.GetWithOffset<float>(halfD * 8U, expOffset + halfD * sizeof(float));

    FwdHLocalCache local{};
    if (cacheLocal) local.Init(inputs, t);
    InterSummaryScratch buffers[2];
    for (uint32_t slot = 0; slot < 2U; ++slot) {
      buffers[slot].Bind(scratch + slot * INTER_SUMMARY_SLOT_BYTES);
      Duplicate(b[slot], 0.0f, halfState);
      Duplicate(m[slot], 0.0f, halfState);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t row = 0; row < halfD; ++row) {
        m[slot].SetValue(row * d + sub * halfD + row, 1.0f);
      }
      PipeBarrier<PIPE_ALL>();
      if (cacheLocal) {
        const uint64_t hc = static_cast<uint64_t>(head + slot * headStride) * t->numChunks;
        local.Bind(hc, buffers[slot].stateB, buffers[slot].vB);
      }
      PublishInterSummaryState(buffers[slot], b[slot], m[slot], cast, sub, 4U * slot);
    }

    const KdaFwdBases bases = ResolveKdaFwdBases(inputs, t);
    for (uint32_t chunk = 0; chunk < t->numChunks; ++chunk) {
      for (uint32_t slot = 0; slot < 2U; ++slot) {
        auto &s = buffers[slot];
        const uint64_t hc = static_cast<uint64_t>(head + slot * headStride) * t->numChunks + chunk;
        ComputeInterSummaryValues(s, bases, hc, sub, slot, tmp, subtract);
      }

      for (uint32_t slot = 0; slot < 2U; ++slot) {
        auto &s = buffers[slot];
        const uint64_t hc = static_cast<uint64_t>(head + slot * headStride) * t->numChunks + chunk;
        GlobalTensor<float> expG;
        expG.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(ResolveKdaFwdBases(inputs, t).expGLast) + hc * d + sub * halfD, halfD);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot + 3U);
        DataCopy(exp, expG, halfD);
        DataCopy(tmp, s.deltaB[sub * halfState], halfState);
        PipeBarrier<PIPE_ALL>();
        Brcb(expRow, exp, 8, {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
        Mul(b[slot], b[slot], expRow, 64, 64, scale);
        Mul(b[slot][64], b[slot][64], expRow, 64, 64, scale);
        PipeBarrier<PIPE_V>();
        Add(b[slot], b[slot], tmp, halfState);
        PipeBarrier<PIPE_ALL>();
        DataCopy(tmp, s.deltaM[sub * halfState], halfState);
        PipeBarrier<PIPE_ALL>();
        Mul(m[slot], m[slot], expRow, 64, 64, scale);
        Mul(m[slot][64], m[slot][64], expRow, 64, 64, scale);
        PipeBarrier<PIPE_V>();
        Add(m[slot], m[slot], tmp, halfState);
        PipeBarrier<PIPE_ALL>();

        if (chunk + 1U < t->numChunks) {
          if (cacheLocal) local.Bind(hc + 1U, s.stateB, s.vB);
          PublishInterSummaryState(s, b[slot], m[slot], cast, sub, 4U * slot);
        } else {
          // The final rank precomputes only for its own replay and sends nothing.
          if (!cacheLocal || t->cpRank + 1U < t->cpSize) {
            StoreInterSummaryPair(head + slot * headStride, sub, inputs, t, b[slot], m[slot]);
          }
          CrossCoreSetFlag<0x2, PIPE_MTE3>(4U * slot);
        }
      }
    }
    pipe.Destroy();
  }
}

}  // namespace MulticoreKda
#endif

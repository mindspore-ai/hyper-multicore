// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_RECOMPUTE_H
#define HYPER_MEGA_KDA_BWD_RECOMPUTE_H

#include "bwd_common.h"
#include "common/mega_kda/kda_tile_io.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// Phase B0.5 (ReWY-paired): Recompute qg, kg, and w = MInv @ kbg (u eliminated by ReWY B2)
//   AIV emits kbg early and signals AIC immediately so qg + kg overlap w GEMM!
// ---------------------------------------------------------------------------
__aicore__ inline void LoadRecomputeInputsAiv(
    uint32_t S, uint32_t H, uint32_t d, uint32_t C, uint32_t halfC, uint32_t rowStart, uint32_t rOff,
    const MegaKdaCache::Layout &cacheL, GM_ADDR bc, __gm__ bfloat16_t *betaRawAll, LocalTensor<float> &gCum,
    LocalTensor<float> &tmp0, LocalTensor<float> &tmp1, LocalTensor<float> &s1, LocalTensor<bfloat16_t> &bfTmp,
    LocalTensor<float> &gRef, LocalTensor<float> &betaVec, LocalTensor<float> &betaTmp,
    LocalTensor<float> &betaBrcb, uint32_t hcIdx, uint32_t h, uint64_t tStart) {
  // Beta sigmoid (exact match to ComputePrepareBetaSigmoid)
  MegaKdaHeadIO::LoadHeadColumn(betaRawAll + tStart * H + h, H, C, bfTmp, s1, betaVec);
  Muls(betaTmp, betaVec, -1.0f, C);
  PipeBarrier<PIPE_V>();
  Mins(betaTmp, betaTmp, 80.0f, C);
  PipeBarrier<PIPE_V>();
  Maxs(betaTmp, betaTmp, -80.0f, C);
  PipeBarrier<PIPE_V>();
  Exp(betaTmp, betaTmp, C);
  PipeBarrier<PIPE_V>();
  Adds(betaTmp, betaTmp, 1.0f, C);
  PipeBarrier<PIPE_V>();
  Duplicate(betaVec, 1.0f, C);
  PipeBarrier<PIPE_V>();
  Div(betaVec, betaVec, betaTmp, C);
  PipeBarrier<PIPE_V>();
  Brcb(betaBrcb, betaVec, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_ALL>();

  // Load gCum (32 rows), gRef (row 63), qNorm (32 rows BF16), kNorm (32 rows BF16)
  {
    GlobalTensor<float> gcGm, grGm;
    gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + static_cast<uint64_t>(hcIdx) * C * d + rOff, halfC * d);
    grGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + static_cast<uint64_t>(hcIdx) * C * d + (C - 1U) * d, d);
    GlobalTensor<bfloat16_t> qGm, kGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) + (static_cast<uint64_t>(h) * S + tStart + rowStart) * d, halfC * d);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) + (static_cast<uint64_t>(h) * S + tStart + rowStart) * d, halfC * d);
    DataCopy(gCum, gcGm, halfC * d);
    DataCopy(gRef, grGm, d);
    DataCopy(bfTmp, qGm, halfC * d);
    DataCopy(s1.ReinterpretCast<bfloat16_t>(), kGm, halfC * d);
    PipeBarrier<PIPE_ALL>();
  }
  Cast(tmp0, bfTmp, RoundMode::CAST_NONE, halfC * d);
  Cast(tmp1, s1.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, halfC * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RecomputeQueryAndKeyBetaAiv(
    const HyperMegaKdaGradTilingData *t, uint32_t d, uint32_t C, uint32_t halfC, uint32_t rowStart, uint32_t rOff,
    float scale, GM_ADDR ws, GM_ADDR scratch, LocalTensor<float> &gCum, LocalTensor<float> &tmp0,
    LocalTensor<float> &tmp1, LocalTensor<float> &s1, LocalTensor<float> &s2, LocalTensor<float> &betaBrcb,
    LocalTensor<uint32_t> &tokMeta, uint32_t hcIdx, uint32_t slot, bool carryH, bool hasAnyFirstSeg) {
  GM_ADDR slotBase = scratch + static_cast<uint64_t>(slot) * 32ULL * 1024ULL;
  auto *kbgPtr = reinterpret_cast<__gm__ float *>(slotBase);

  // 1. kbg FIRST -> signal AIC immediately so qg + kg overlap w = MInv @ kbg!
  GlobalTensor<float> qgGm, kbgGm;
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompQgOff) + static_cast<uint64_t>(hcIdx) * C * d + rOff, halfC * d);
  kbgGm.SetGlobalBuffer(kbgPtr + rOff, halfC * d);
  if (!hasAnyFirstSeg) {
    Duplicate(s2, 0.0f, halfC * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(kbgGm, s2, halfC * d);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(slot);
    DataCopy(qgGm, s2, halfC * d);
    PipeBarrier<PIPE_ALL>();
  } else {
    Mins(s1, gCum, 80.0f, halfC * d);
    PipeBarrier<PIPE_V>();
    Exp(s1, s1, halfC * d);
    PipeBarrier<PIPE_V>();
    if (!carryH) {
      MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_FIRST_SEG>(s1, tokMeta, rowStart, halfC, d);
      PipeBarrier<PIPE_V>();
    }
    Mul(s2, tmp1, s1, halfC * d);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
    Mul(s2, s2, betaBrcb[rowStart * 8U], 64, static_cast<uint8_t>(halfC), bScale);
    Mul(s2[64], s2[64], betaBrcb[rowStart * 8U], 64, static_cast<uint8_t>(halfC), bScale);
    PipeBarrier<PIPE_ALL>();
    DataCopy(kbgGm, s2, halfC * d);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(slot);

    Mul(s2, tmp0, s1, halfC * d);
    PipeBarrier<PIPE_V>();
    Muls(s2, s2, scale, halfC * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(qgGm, s2, halfC * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RecomputeKeyDecayAiv(
    const HyperMegaKdaGradTilingData *t, uint32_t d, uint32_t C, uint32_t halfC, uint32_t rowStart, uint32_t rOff,
    GM_ADDR ws, LocalTensor<float> &gCum, LocalTensor<float> &tmp1, LocalTensor<float> &s1, LocalTensor<float> &s2,
    LocalTensor<float> &gRef, LocalTensor<uint32_t> &tokMeta, uint32_t hcIdx, bool hasInternalBoundary) {
  // 2. kg = kNorm * exp(gRef - gCum)
  {
    BinaryRepeatParams bSub{1, 1, 1, 16, 0, 16};
    Sub(s1, gRef, gCum, 64, static_cast<uint8_t>(halfC), bSub);
    Sub(s1[64], gRef[64], gCum[64], 64, static_cast<uint8_t>(halfC), bSub);
    PipeBarrier<PIPE_V>();
    Mins(s1, s1, 80.0f, halfC * d);
    PipeBarrier<PIPE_V>();
    Exp(s1, s1, halfC * d);
    PipeBarrier<PIPE_V>();
    Mul(s2, tmp1, s1, halfC * d);
    if (hasInternalBoundary) {
      PipeBarrier<PIPE_V>();
      MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_LAST_SEG>(s2, tokMeta, rowStart, halfC, d);
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> kgGm;
    kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompKgOff) + static_cast<uint64_t>(hcIdx) * C * d + rOff, halfC * d);
    DataCopy(kgGm, s2, halfC * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunPhaseB05RecomputeAiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t rowStart = sub * halfC;
    const uint32_t rOff = rowStart * d;
    const uint32_t numChunks = t->numChunks;
    const uint32_t totalChunks = H * numChunks;
    const float scale = BitsToFloatBwd(t->scaleBits);
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR scratch = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;
    auto *betaRawAll = reinterpret_cast<__gm__ bfloat16_t *>(io[B_BETA_IN]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t kHalfElems = 32U * 128U;
    constexpr uint32_t uGCum      = 0U;                              // 16 KB
    constexpr uint32_t uTmp0      = uGCum + kHalfElems * 4U;         // 16 KB (qFp)
    constexpr uint32_t uTmp1      = uTmp0 + kHalfElems * 4U;         // 16 KB (kFp)
    constexpr uint32_t uS1        = uTmp1 + kHalfElems * 4U;         // 16 KB
    constexpr uint32_t uS2        = uS1 + kHalfElems * 4U;           // 16 KB
    constexpr uint32_t uBf        = uS2 + kHalfElems * 4U;           // 8 KB (32*128 BF16)
    constexpr uint32_t uGRef      = uBf + kHalfElems * 2U;           // 512 B
    constexpr uint32_t uBetaVec   = uGRef + 512U;                    // 256 B
    constexpr uint32_t uBetaTmp   = uBetaVec + 256U;                 // 256 B
    constexpr uint32_t uBetaBrcb  = uBetaTmp + 256U;                 // 2048 B (64*8 floats)
    constexpr uint32_t uChunkMeta = uBetaBrcb + 2048U;               // 32 B
    constexpr uint32_t uTokMeta   = uChunkMeta + 64U;                // 256 B
    constexpr uint32_t kB05UbTotal = uTokMeta + 256U;
    static_assert(kB05UbTotal <= 196608U, "Phase B0.5 AIV UB exceeds 192 KB");
    pipe.InitBuffer(buf, kB05UbTotal);

    LocalTensor<float> gCum       = buf.GetWithOffset<float>(kHalfElems, uGCum);
    LocalTensor<float> tmp0       = buf.GetWithOffset<float>(kHalfElems, uTmp0);
    LocalTensor<float> tmp1       = buf.GetWithOffset<float>(kHalfElems, uTmp1);
    LocalTensor<float> s1         = buf.GetWithOffset<float>(kHalfElems, uS1);
    LocalTensor<float> s2         = buf.GetWithOffset<float>(kHalfElems, uS2);
    LocalTensor<bfloat16_t> bfTmp = buf.GetWithOffset<bfloat16_t>(kHalfElems, uBf);
    LocalTensor<float> gRef       = buf.GetWithOffset<float>(d, uGRef);
    LocalTensor<float> betaVec    = buf.GetWithOffset<float>(C, uBetaVec);
    LocalTensor<float> betaTmp    = buf.GetWithOffset<float>(C, uBetaTmp);
    LocalTensor<float> betaBrcb   = buf.GetWithOffset<float>(C * 8U, uBetaBrcb);
    LocalTensor<uint32_t> chunkMetaUb = buf.GetWithOffset<uint32_t>(8U, uChunkMeta);
    LocalTensor<uint32_t> tokMeta     = buf.GetWithOffset<uint32_t>(C, uTokMeta);

    uint32_t step = 0U;
    for (uint32_t hcIdx = core; hcIdx < totalChunks; hcIdx += numCube, ++step) {
      const uint32_t slot = step & 1U;
      const uint32_t h = hcIdx / numChunks;
      const uint32_t c = hcIdx - h * numChunks;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;

      if (step >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(2U + slot);
      }

      bool carryH = true;
      bool hasInternalBoundary = false;
      bool hasAnyFirstSeg = true;
      if (t->hasVarlen != 0U) {
        const uint32_t cBase = c & ~7U;
        GlobalTensor<uint32_t> cmGm;
        cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + S + cBase, 8U);
        DataCopy(chunkMetaUb, cmGm, 8U);
        PipeBarrier<PIPE_ALL>();
        const uint32_t cFlags = chunkMetaUb.GetValue(c & 7U);
        carryH = (cFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U;
        hasInternalBoundary = (cFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
        hasAnyFirstSeg = (cFlags & MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG) != 0U;
        if (!carryH) {
          GlobalTensor<uint32_t> tmGm;
          tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + tStart, C);
          DataCopy(tokMeta, tmGm, C);
          PipeBarrier<PIPE_ALL>();
        }
      }

      LoadRecomputeInputsAiv(S, H, d, C, halfC, rowStart, rOff, cacheL, bc, betaRawAll, gCum, tmp0, tmp1, s1, bfTmp, gRef,
          betaVec, betaTmp, betaBrcb, hcIdx, h, tStart);

      RecomputeQueryAndKeyBetaAiv(t, d, C, halfC, rowStart, rOff, scale, ws, scratch, gCum, tmp0, tmp1, s1, s2, betaBrcb,
          tokMeta, hcIdx, slot, carryH, hasAnyFirstSeg);

      RecomputeKeyDecayAiv(t, d, C, halfC, rowStart, rOff, ws, gCum, tmp1, s1, s2, gRef, tokMeta, hcIdx,
          hasInternalBoundary);

    }

    const uint32_t drainCount = (step < 2U) ? step : 2U;
    for (uint32_t k = 0; k < drainCount; ++k) {
      const uint32_t s = (step - drainCount + k) & 1U;
      CrossCoreWaitFlag<0x2, PIPE_MTE3>(2U + s);
    }
    pipe.Destroy();
  }
}

__aicore__ inline void RunPhaseB05RecomputeAic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t totalChunks = H * numChunks;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR scratch = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init();
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();
    auto C_w0 = C0[0];
    auto C_w1 = C0[8192];

    uint32_t step = 0U;
    for (uint32_t hcIdx = core; hcIdx < totalChunks; hcIdx += numCube, ++step) {
      const uint32_t slot = step & 1U;
      const uint32_t l1Base = slot * 48U * 1024U;
      auto l1MInv = cube.L1AtFp32(l1Base);
      auto l1Kbg  = cube.L1AtFp32(l1Base + 16U * 1024U);
      auto &C_w   = (slot == 0U) ? C_w0 : C_w1;

      GM_ADDR slotBase = scratch + static_cast<uint64_t>(slot) * 32ULL * 1024ULL;
      GlobalTensor<float> mInvGm, kbgGm, wGm;
      mInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.mInvOff) + static_cast<uint64_t>(hcIdx) * C * C, C * C);
      kbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase), C * d);
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompWOff) + static_cast<uint64_t>(hcIdx) * C * d, C * d);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(slot);
      cube.CopyGmToL1NzFp32(l1MInv, mInvGm, 64, 64, 64, 64);
      cube.CopyGmToL1NzFp32(l1Kbg, kbgGm, 64, d, d, 64);
      cube.WaitMte2ToMte1();
      CrossCoreSetFlag<0x2, PIPE_MTE2>(2U + slot);

      cube.LoadL0A_NoT_Fp32(A, l1MInv, 64, 64, 64);
      cube.LoadL0B_NoT_Fp32(B, l1Kbg, 64, d, 64, d);
      if (step >= 2U) {
        cube.WaitFixToM();
      }
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C_w, A, B, 64, d, 64, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(wGm, C_w, 64, d, d);
      cube.WaitMte1ToMte2();
    }
    if (step > 0U) {
      cube.WaitFixToM();
    }
    cube.Destroy();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_RECOMPUTE_H

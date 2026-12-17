// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_WY_AIV_H
#define HYPER_MEGA_KDA_BWD_WY_AIV_H

#include "bwd_wy_aic.h"

namespace MulticoreKdaBwd {

struct B2AivCtx;
struct B2JobState;

struct B2AivUb {
  static constexpr uint32_t uDAqk = kB2uDAqk;
  static constexpr uint32_t uBf = kB2uBf;
  static constexpr uint32_t uMixedDAqk = kB2uMixedDAqk;
  static constexpr uint32_t uMixedDAkk = kB2uMixedDAkk;

  TBuf<TPosition::VECCALC> *buf;
  LocalTensor<float> gCum;
  LocalTensor<float> dAqkFp;
  LocalTensor<float> dAkkFp;
  LocalTensor<float> tmpFull;
  LocalTensor<float> acc1;
  LocalTensor<float> acc2;
  LocalTensor<float> work;
  LocalTensor<bfloat16_t> bf;
  LocalTensor<float> betaFp;
  LocalTensor<float> betaBrcb;
  LocalTensor<float> gRef;
  LocalTensor<float> dtBias;
  LocalTensor<float> dbTot;
  LocalTensor<float> rstdFp;
  LocalTensor<float> aLogTile;
  LocalTensor<float> dgGamma;
  LocalTensor<float> rowTmp;
  LocalTensor<float> scalVec;
  LocalTensor<float> scalBrcb;
  LocalTensor<float> betaSave;
  LocalTensor<uint32_t> tokMeta;
  LocalTensor<uint32_t> chunkMetaUb;
  LocalTensor<float> s0;
  LocalTensor<float> s1;
  LocalTensor<float> dtBiasAcc;
  LocalTensor<float> dtBiasCache;
  float aLogAcc[2];
  float aValCache[2];

  __aicore__ inline void B2PackPhase1Load(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase1OffDiag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase1Diag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase2DAkk(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackFallbackGate(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeReload(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeOffDiagKCols(
      uint32_t cols, uint32_t kRowOff, LocalTensor<float> &t0,
      LocalTensor<float> &t1, LocalTensor<float> &t2, BinaryRepeatParams subRef,
      const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeOffDiag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagCube(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagMixedCol(
      uint32_t jj, uint32_t base, LocalTensor<float> &dAqk16, LocalTensor<float> &dAkk16,
      const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagMixed(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagScalar(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineQNorm(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKL2NormBwd(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKInterDGamma(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKNorm(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ReverseCumsumDG(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineVBetaAndRevCumsum(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2GateBwdCompute(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2GateBwdAccum(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void FlushB2HeadOwned(const B2AivCtx &ctx);
};

struct B2AivCtx {
  uint32_t wid;
  uint32_t core;
  uint32_t lane;
  uint32_t numCube;
  uint32_t S;
  uint32_t H;
  uint32_t d;
  uint32_t C;
  uint32_t D;
  uint32_t numChunks;
  uint32_t numPairs;
  uint32_t headsPerAiv;
  float scale;
  float lowerBound;
  bool useCubeDiag;
  bool useHeadOwned;
  bool useContigAccum;
  bool pipeline;
  bool splitTail;
  uint32_t coreJobStart;
  uint32_t firstPair;
  uint16_t dBlockLen;
  uint16_t dRowStride;
  uint64_t aLogStrideF;
  MegaKdaCache::Layout cacheL;
  GM_ADDR *io;
  const HyperMegaKdaGradTilingData *t;
  GM_ADDR ws;
  GM_ADDR bc;
  GM_ADDR ringCore;
  __gm__ float *pALogPtr;
  __gm__ float *pDtBiasPtr;
};

struct B2JobState {
  uint32_t j;
  uint32_t slot;
  uint32_t c;
  uint32_t pair;
  uint32_t h;
  uint32_t hSlot;
  uint64_t hcIdx;
  uint64_t tStart;
  GM_ADDR laneBase;
  GM_ADDR scratchLane;
  __gm__ float *kRefBase;
  __gm__ float *qKbOffBase;
  __gm__ float *qKbDiagBase;
  __gm__ float *dAStrBase;
  uint32_t cFlags;
  bool hasInternal;
  uint32_t mixedDiag;
  bool hasAnyFirstSeg;
};

#define KDA_B2_UNPACK_CTX() \
  const uint32_t wid = ctx.wid; const uint32_t core = ctx.core; const uint32_t lane = ctx.lane; \
  const uint32_t numCube = ctx.numCube; const uint32_t S = ctx.S; const uint32_t H = ctx.H; \
  const uint32_t d = ctx.d; const uint32_t C = ctx.C; const uint32_t D = ctx.D; \
  const uint32_t numChunks = ctx.numChunks; const uint32_t headsPerAiv = ctx.headsPerAiv; \
  const float scale = ctx.scale; const float lowerBound = ctx.lowerBound; \
  const bool useCubeDiag = ctx.useCubeDiag; const bool useHeadOwned = ctx.useHeadOwned; \
  const bool useContigAccum = ctx.useContigAccum; const bool useUbAccum = (useHeadOwned || useContigAccum); \
  const bool pipeline = ctx.pipeline; const bool saveBeta = ctx.pipeline; \
  const uint16_t dBlockLen = ctx.dBlockLen; const uint16_t dRowStride = ctx.dRowStride; \
  const uint64_t aLogStrideF = ctx.aLogStrideF; const auto &cacheL = ctx.cacheL; \
  GM_ADDR *io = ctx.io; const HyperMegaKdaGradTilingData *t = ctx.t; \
  GM_ADDR ws = ctx.ws; GM_ADDR bc = ctx.bc; \
  __gm__ float *pALogPtr = ctx.pALogPtr; __gm__ float *pDtBiasPtr = ctx.pDtBiasPtr; \
  const uint32_t kRefRowOffs[3] = {0U, 16U, 48U}; \
  const uint32_t dAStrElemOffs[3] = {0U, 32U * 16U, 32U * 16U + 32U * 32U}; \
  (void)wid; (void)core; (void)lane; (void)numCube; (void)S; (void)H; (void)d; (void)C; (void)D; \
  (void)numChunks; (void)headsPerAiv; (void)scale; (void)lowerBound; (void)useCubeDiag; \
  (void)useHeadOwned; (void)useContigAccum; (void)useUbAccum; (void)pipeline; (void)saveBeta; (void)dBlockLen; (void)dRowStride; \
  (void)aLogStrideF; (void)cacheL; (void)io; (void)t; (void)ws; (void)bc; (void)pALogPtr; \
  (void)pDtBiasPtr; (void)kRefRowOffs; (void)dAStrElemOffs

#define KDA_B2_UNPACK_JOB() \
  const uint32_t slot = js.slot; const uint32_t c = js.c; const uint32_t h = js.h; \
  const uint32_t hSlot = js.hSlot; const uint64_t hcIdx = js.hcIdx; const uint64_t tStart = js.tStart; \
  GM_ADDR laneBase = js.laneBase; GM_ADDR scratchLane = js.scratchLane; \
  __gm__ float *kRefBase = js.kRefBase; __gm__ float *qKbOffBase = js.qKbOffBase; \
  __gm__ float *qKbDiagBase = js.qKbDiagBase; __gm__ float *dAStrBase = js.dAStrBase; \
  const bool packHasInternal = js.hasInternal; const uint32_t packMixedDiag = js.mixedDiag; \
  const bool finHasInternal = js.hasInternal; const uint32_t finMixedDiag = js.mixedDiag; \
  const bool finHasAnyFirstSeg = js.hasAnyFirstSeg; \
  const bool carryH = (js.cFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U; \
  const bool finCarryH = carryH; (void)finCarryH; \
  __gm__ float *tQbkBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TQBK); \
  __gm__ float *tKnegBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TKNEG); \
  GlobalTensor<float> intraGateGm; \
  intraGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d); \
  BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16}; \
  BinaryRepeatParams sMul{1, 1, 0, 16, 16, 1}; \
  (void)tQbkBase; (void)tKnegBase; (void)intraGateGm; (void)foldP; (void)sMul; \
  (void)slot; (void)c; (void)h; (void)hSlot; (void)hcIdx; (void)tStart; (void)laneBase; \
  (void)scratchLane; (void)kRefBase; (void)qKbOffBase; (void)qKbDiagBase; (void)dAStrBase; \
  (void)packHasInternal; (void)packMixedDiag; (void)finHasInternal; (void)finMixedDiag; \
  (void)finHasAnyFirstSeg; (void)carryH

__aicore__ inline B2AivUb InitB2AivUb(TPipe &pipe, TBuf<TPosition::VECCALC> &buf, const B2AivCtx &ctx) {
  const uint32_t C = ctx.C;
  const uint32_t d = ctx.d;
  const uint32_t D = ctx.D;
  const uint32_t uSmall = kB2uSmall;
  const uint32_t uBetaBrcb = uSmall + 256U;
  const uint32_t uGRef = uBetaBrcb + 2048U;
  const uint32_t uDtBias = uGRef + 512U;
  const uint32_t uDbTot = uDtBias + 512U;
  const uint32_t uRstd = uDbTot + 256U;
  const uint32_t uALogVec = uRstd + 256U;
  const uint32_t uDgGamma = uALogVec + 32U;
  const uint32_t uRowTmp = uDgGamma + 512U;
  const uint32_t uScal = uRowTmp + 2048U;
  const uint32_t uScalBrcb = uScal + 256U;
  const uint32_t uBetaSave = uScalBrcb + 2048U;
  const uint32_t uTokMeta = uBetaSave + 2U * C * sizeof(float);
  const uint32_t uChunkMeta = uTokMeta + C * sizeof(uint32_t);
  pipe.InitBuffer(buf, kB2uMixedDAkk + 1024U + 64U);

  LocalTensor<bfloat16_t> bf = buf.GetWithOffset<bfloat16_t>(C * d, kB2uBf);
  LocalTensor<float> s0 = bf.ReinterpretCast<float>();
  B2AivUb ub{
      &buf,
      buf.GetWithOffset<float>(C * d, 0),
      buf.GetWithOffset<float>(C * C, kB2uDAqk),
      buf.GetWithOffset<float>(C * C, kB2uDAqk + 16U * 1024U),
      buf.GetWithOffset<float>(C * d, kB2uDAqk),
      buf.GetWithOffset<float>(C * d, kB2uAcc1),
      buf.GetWithOffset<float>(C * d, kB2uAcc2),
      buf.GetWithOffset<float>(C * d, kB2uWork),
      bf,
      buf.GetWithOffset<float>(C, uSmall),
      buf.GetWithOffset<float>(C * 8U, uBetaBrcb),
      buf.GetWithOffset<float>(d, uGRef),
      buf.GetWithOffset<float>(d, uDtBias),
      buf.GetWithOffset<float>(C, uDbTot),
      buf.GetWithOffset<float>(C, uRstd),
      buf.GetWithOffset<float>(8U, uALogVec),
      buf.GetWithOffset<float>(d, uDgGamma),
      buf.GetWithOffset<float>(512U, uRowTmp),
      buf.GetWithOffset<float>(C, uScal),
      buf.GetWithOffset<float>(C * 8U, uScalBrcb),
      buf.GetWithOffset<float>(2U * C, uBetaSave),
      buf.GetWithOffset<uint32_t>(C, uTokMeta),
      buf.GetWithOffset<uint32_t>(8U, uChunkMeta),
      s0,
      s0[16U * d],
      buf.GetWithOffset<float>(2U * d, uRowTmp),
      buf.GetWithOffset<float>(2U * d, uRowTmp + 2U * d * sizeof(float)),
      {0.0f, 0.0f},
      {0.0f, 0.0f}};

  if (ctx.useHeadOwned || ctx.useContigAccum) {
    Duplicate(ub.dtBiasAcc, 0.0f, 2U * d);
    for (uint32_t hs = 0; hs < ctx.headsPerAiv; ++hs) {
      const uint32_t hOwn = ParamHead(ctx.firstPair, ctx.useHeadOwned ? ctx.numCube : 1U, hs, ctx.lane);
      GlobalTensor<float> dtGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ctx.io[B_DT_BIAS]) + static_cast<uint64_t>(hOwn) * d, d);
      DataCopy(ub.dtBiasCache[hs * d], dtGm, d);
      ub.aValCache[hs] = MegaKdaHeadIO::LoadExpALog(
          reinterpret_cast<__gm__ float *>(ctx.io[B_A_LOG]), hOwn, ub.aLogTile);
    }
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(ub.work, 0.0f, C * d);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> pAGm;
    pAGm.SetGlobalBuffer(ctx.pALogPtr, static_cast<uint32_t>(ctx.aLogStrideF));
    DataCopy(pAGm, ub.work, static_cast<uint32_t>(ctx.aLogStrideF));
    for (uint32_t off = 0; off < D; off += C * d) {
      const uint32_t cur = (off + C * d <= D) ? (C * d) : (D - off);
      GlobalTensor<float> pBGm;
      pBGm.SetGlobalBuffer(ctx.pDtBiasPtr + off, cur);
      DataCopy(pBGm, ub.work, cur);
    }
    PipeBarrier<PIPE_ALL>();
  }
  return ub;
}

__aicore__ inline B2JobState BuildB2JobState(uint32_t j, const B2AivCtx &ctx, B2AivUb &ub, bool loadTokIfNotCarry) {
  B2JobState js{};
  const uint32_t job = ctx.useContigAccum ? (ctx.coreJobStart + j) : (ctx.core + j * ctx.numCube);
  js.j = j;
  js.slot = j & 1U;
  js.c = ctx.useContigAccum ? (job % ctx.numChunks) : (job / ctx.numPairs);
  js.pair = ctx.useContigAccum ? (job / ctx.numChunks) : (job % ctx.numPairs);
  js.h = (js.pair << 1) + ctx.lane;
  js.hSlot = ctx.useHeadOwned ? (js.pair / ctx.numCube) : (ctx.useContigAccum ? (js.pair - ctx.firstPair) : 0U);
  js.hcIdx = static_cast<uint64_t>(js.h) * ctx.numChunks + js.c;
  js.tStart = static_cast<uint64_t>(js.c) * ctx.C;
  js.laneBase = ctx.ringCore + js.slot * BWDR_SLOT_BYTES + ctx.lane * BWDR_LANE_BYTES;
  js.scratchLane = ctx.ws + ctx.t->wsBwdHScratchOff + static_cast<uint64_t>(ctx.core) * BWDH_CORE_BYTES +
                   (js.slot * 2U + ctx.lane) * BWDR_SCRATCH_LANE_BYTES;
  js.kRefBase = reinterpret_cast<__gm__ float *>(js.scratchLane + BWDR_SCRATCH_KREF);
  js.qKbOffBase = reinterpret_cast<__gm__ float *>(js.scratchLane + BWDR_SCRATCH_QKBREF_OFF);
  js.qKbDiagBase = reinterpret_cast<__gm__ float *>(js.laneBase + BWDR_OFF_QKBREF_DIAG);
  js.dAStrBase = reinterpret_cast<__gm__ float *>(js.laneBase + BWDR_OFF_DASTRIP);
  js.cFlags = MegaKdaVarlen::CHUNK_CARRY_H | MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG;
  js.hasInternal = false;
  js.mixedDiag = 0U;
  js.hasAnyFirstSeg = true;
  if (ctx.t->hasVarlen != 0U) {
    const uint32_t cBase = js.c & ~7U;
    GlobalTensor<uint32_t> cmGm;
    cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ctx.io[B_VARLEN_META]) + ctx.S + cBase, 8U);
    DataCopy(ub.chunkMetaUb, cmGm, 8U);
    PipeBarrier<PIPE_ALL>();
    js.cFlags = ub.chunkMetaUb.GetValue(js.c & 7U);
    js.hasInternal = (js.cFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
    js.mixedDiag = (js.cFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
    js.hasAnyFirstSeg = (js.cFlags & MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG) != 0U;
    const bool needTok = js.hasInternal ||
                         (loadTokIfNotCarry && (js.cFlags & MegaKdaVarlen::CHUNK_CARRY_H) == 0U);
    if (needTok) {
      GlobalTensor<uint32_t> tmGm;
      tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ctx.io[B_VARLEN_META]) + js.tStart, ctx.C);
      DataCopy(ub.tokMeta, tmGm, ctx.C);
      PipeBarrier<PIPE_ALL>();
    }
  }
  return js;
}

__aicore__ inline void B2AivUb::B2PackPhase1Load(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Phase 1 of doPack (100% independent of AIC WY(j)! Runs in parallel with WY(j)!):
  // Load gCum, dAqk, beta, qNorm, kNorm, and write ALL kRef, qKbOff, qKbDiag, and dAqk strips.
  {
    GlobalTensor<float> gcGm, dAqkGm;
    gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
    dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
    DataCopy(gCum, gcGm, C * d);
    DataCopy(dAqkFp, dAqkGm, C * C);
    if (!useUbAccum) {
      GlobalTensor<float> dtGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(h) * d, d);
      DataCopy(dtBias, dtGm, d);
    }
    PipeBarrier<PIPE_ALL>();
    if (packHasInternal) {
      for (uint32_t iRow = 0; iRow < C; ++iRow) {
        const uint32_t segS = (tokMeta.GetValue(iRow) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
        if (segS > 0U) {
          uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
          Duplicate(dAqkFp[iRow * C], 0.0f, clearMask, 1, 1, 8);
        }
      }
      PipeBarrier<PIPE_V>();
    }
    MegaKdaHeadIO::LoadHeadColumn(
        reinterpret_cast<__gm__ bfloat16_t *>(io[B_BETA_IN]) + tStart * H + h,
        H, C, bf, work, betaFp);
    PipeBarrier<PIPE_ALL>();
    // Overlap 32 KB qNorm + kNorm MTE2 burst with beta sigmoid on Vector!
    GlobalTensor<bfloat16_t> qGm, kGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                            (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                            (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
    DataCopy(bf, qGm, C * d);
    DataCopy(work.ReinterpretCast<bfloat16_t>(), kGm, C * d);

    Muls(betaFp, betaFp, -1.0f, C);
    PipeBarrier<PIPE_V>();
    Mins(betaFp, betaFp, 80.0f, C);
    PipeBarrier<PIPE_V>();
    Maxs(betaFp, betaFp, -80.0f, C);
    PipeBarrier<PIPE_V>();
    Exp(betaFp, betaFp, C);
    PipeBarrier<PIPE_V>();
    Adds(betaFp, betaFp, 1.0f, C);
    Duplicate(scalVec, 1.0f, C);
    PipeBarrier<PIPE_V>();
    Div(betaFp, scalVec, betaFp, C);
    PipeBarrier<PIPE_V>();
    if (saveBeta) {
      Adds(betaSave[slot * C], betaFp, 0.0f, C);
    }
    Brcb(betaBrcb, betaFp, static_cast<uint8_t>(C / 8U), {1, 8});
    PipeBarrier<PIPE_ALL>();
    Cast(acc1, bf, RoundMode::CAST_NONE, C * d);
    Cast(acc2, work.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, C * d);
    PipeBarrier<PIPE_V>();
  }
}

__aicore__ inline void B2AivUb::B2PackPhase1OffDiag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  for (uint32_t a = 1U; a <= 3U; ++a) {
    const uint32_t rA = a * 16U;
    const uint32_t cols = rA;
    const uint32_t kRowOff = kRefRowOffs[a - 1U];
    const uint32_t qRowOff = (a - 1U) * 32U;
    const uint32_t daOff = dAStrElemOffs[a - 1U];

    Adds(gRef, gCum[rA * d], 0.0f, d);
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
    Sub(work, gRef, gCum, 64, static_cast<uint8_t>(cols), subRef);
    Sub(work[64], gRef[64], gCum[64], 64, static_cast<uint8_t>(cols), subRef);
    PipeBarrier<PIPE_V>();
    Mins(work, work, 0.0f, cols * d);
    PipeBarrier<PIPE_V>();
    Exp(work, work, cols * d);
    PipeBarrier<PIPE_V>();
    Mul(work, work, acc2, cols * d);
    PipeBarrier<PIPE_ALL>();
    {
      GlobalTensor<float> krGm;
      krGm.SetGlobalBuffer(kRefBase + kRowOff * d, cols * d);
      DataCopy(krGm, work, cols * d);
      PipeBarrier<PIPE_ALL>();
    }

    BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
    Sub(work, gCum[rA * d], gRef, 64, 16, subRow);
    Sub(work[64], gCum[rA * d + 64], gRef[64], 64, 16, subRow);
    PipeBarrier<PIPE_V>();
    Mins(work, work, 0.0f, 16U * d);
    PipeBarrier<PIPE_V>();
    Exp(work, work, 16U * d);
    PipeBarrier<PIPE_V>();

    Mul(work[16U * d], acc1[rA * d], work, 16U * d);
    Mul(work[32U * d], acc2[rA * d], work, 16U * d);
    PipeBarrier<PIPE_V>();
    Muls(work[16U * d], work[16U * d], scale, 16U * d);
    BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
    Mul(work[32U * d], work[32U * d], betaBrcb[rA * 8U], 64, 16, bScale);
    Mul(work[32U * d + 64U], work[32U * d + 64U], betaBrcb[rA * 8U], 64, 16, bScale);
    PipeBarrier<PIPE_ALL>();
    {
      GlobalTensor<float> qkrGm;
      qkrGm.SetGlobalBuffer(qKbOffBase + qRowOff * d, 32U * d);
      DataCopy(qkrGm, work[16U * d], 32U * d);
    }

    UnaryRepeatParams packP{1, 1, static_cast<uint8_t>(cols / 8U), 8};
    Adds(work[0], dAqkFp[rA * C], 0.0f, static_cast<uint64_t>(cols), 16, packP);
    PipeBarrier<PIPE_ALL>();
    {
      GlobalTensor<float> daGm;
      daGm.SetGlobalBuffer(dAStrBase + daOff, 16U * cols);
      DataCopy(daGm, work, 16U * cols);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

constexpr uint64_t kkClearMask[4] = {
    0xfff8fffcfffeffffULL, 0xff80ffc0ffe0fff0ULL,
    0xf800fc00fe00ff00ULL, 0x8000c000e000f000ULL,
};

__aicore__ inline void B2AivUb::B2PackPhase1Diag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  constexpr uint64_t qkClearMask[4] = {
      0xfff0fff8fffcfffeULL, 0xff00ff80ffc0ffe0ULL,
      0xf000f800fc00fe00ULL, 0x00008000c000e000ULL,
  };

  if (useCubeDiag) {
    BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
    BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
    UnaryRepeatParams pack16P{1, 1, 2, 8};

    for (uint32_t a = 0; a < 4U; ++a) {
      const uint32_t base = a * 16U;
      const uint32_t rMid = base + 8U;
      const uint32_t kRowOff = 96U + a * 16U;
      const uint32_t qDiagOff = a * 32U;
      const uint32_t daOff = 3072U + a * 512U;

      // A segmented prefix sum has no common reference across a document cut.
      // The AIC still reads every tile. Publish zeros for its three operands;
      // B2ConsumeDiagMixed will use the original values within each segment.
      if ((packMixedDiag & (1U << a)) != 0U) {
        GlobalTensor<float> krGm, qkrGm, daGm;
        krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);
        qkrGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 32U * d);
        daGm.SetGlobalBuffer(dAStrBase + daOff, 256U);
        Duplicate(work, 0.0f, 32U * d);
        PipeBarrier<PIPE_ALL>();
        DataCopy(krGm, work, 16U * d);
        DataCopy(qkrGm, work, 32U * d);
        DataCopy(daGm, work, 256U);
        PipeBarrier<PIPE_ALL>();
        continue;
      }

      Adds(gRef, gCum[rMid * d], 0.0f, d);
      PipeBarrier<PIPE_V>();

      // Compute expK = exp(gRef - G) in work[0], then expQ = Reciprocal(expK) (safe: |dG| <= 44 < 45)!
      Sub(work, gRef, gCum[base * d], 64, 16, subRef);
      Sub(work[64], gRef[64], gCum[base * d + 64U], 64, 16, subRef);
      PipeBarrier<PIPE_V>();
      Mins(work, work, 45.0f, 16U * d);
      PipeBarrier<PIPE_V>();
      Maxs(work, work, -80.0f, 16U * d);
      PipeBarrier<PIPE_V>();
      Exp(work, work, 16U * d);
      PipeBarrier<PIPE_V>();
      Mul(work[48U * d], work, acc2[base * d], 16U * d);
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> krGm;
        krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);
        DataCopy(krGm, work[48U * d], 16U * d);
      }
      Duplicate(work[16U * d], 1.0f, 16U * d);
      PipeBarrier<PIPE_V>();
      Div(work, work[16U * d], work, 16U * d);
      PipeBarrier<PIPE_V>();
      Mul(work[16U * d], acc1[base * d], work, 16U * d);
      Mul(work[32U * d], acc2[base * d], work, 16U * d);
      PipeBarrier<PIPE_V>();
      Muls(work[16U * d], work[16U * d], scale, 16U * d);
      Mul(work[32U * d], work[32U * d], betaBrcb[base * 8U], 64, 16, bScale);
      Mul(work[32U * d + 64U], work[32U * d + 64U], betaBrcb[base * 8U], 64, 16, bScale);
      Adds(work[0], dAqkFp[base * C + base], 0.0f, 16, 16, pack16P);
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> qkrGm;
        qkrGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 32U * d);
        DataCopy(qkrGm, work[16U * d], 32U * d);
      }

      for (uint32_t group = 0; group < 4; ++group) {
        uint64_t qkMask[2] = {qkClearMask[group], 0};
        Duplicate(work[group * 64U], 0.0f, qkMask, 1, 1, 8);
      }
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> daGm;
        daGm.SetGlobalBuffer(dAStrBase + daOff, 256U);
        DataCopy(daGm, work, 256U);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }
}

__aicore__ inline void B2AivUb::B2PackPhase2DAkk(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Phase 2 of doPack: wait for AIC WY(j) (usually already finished!), then pack ONLY 5 KB dAkk strips!
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0U + slot);
  {
    GlobalTensor<float> dAkkPosGm;
    dAkkPosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DAKKRAW), C * C);
    DataCopy(dAkkFp, dAkkPosGm, C * C);
    PipeBarrier<PIPE_ALL>();
    Muls(dAkkFp, dAkkFp, -1.0f, C * C);
    PipeBarrier<PIPE_ALL>();
    if (packHasInternal) {
      for (uint32_t iRow = 0; iRow < C; ++iRow) {
        const uint32_t segS = (tokMeta.GetValue(iRow) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
        if (segS > 0U) {
          uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
          Duplicate(dAkkFp[iRow * C], 0.0f, clearMask, 1, 1, 8);
        }
      }
      PipeBarrier<PIPE_V>();
    }

    // Pack all off-diag (1536) + diag (1024) dAkk halves into contiguous work[0..2560], 1 Cast -> bf!
    uint32_t wOff = 0U;
    for (uint32_t a = 1U; a <= 3U; ++a) {
      const uint32_t rA = a * 16U;
      const uint32_t cols = rA;
      UnaryRepeatParams packP{1, 1, static_cast<uint8_t>(cols / 8U), 8};
      Adds(work[wOff], dAkkFp[rA * C], 0.0f, static_cast<uint64_t>(cols), 16, packP);
      wOff += 16U * cols;
    }
    if (useCubeDiag) {
      UnaryRepeatParams pack16P{1, 1, 2, 8};
      for (uint32_t a = 0; a < 4U; ++a) {
        const uint32_t base = a * 16U;
        Adds(work[wOff + a * 256U], dAkkFp[base * C + base], 0.0f, 16, 16, pack16P);
      }
      PipeBarrier<PIPE_ALL>();
      if (packMixedDiag != 0U) {
        GlobalTensor<float> mixedDAkkGm;
        mixedDAkkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_MIXED_DAKK), 1024U);
        DataCopy(mixedDAkkGm, work[wOff], 1024U);
        PipeBarrier<PIPE_ALL>();
      }
      for (uint32_t a = 0; a < 4U; ++a) {
        if ((packMixedDiag & (1U << a)) != 0U) {
          Duplicate(work[wOff + a * 256U], 0.0f, 256U);
        } else {
          for (uint32_t group = 0; group < 4; ++group) {
            uint64_t kkMask[2] = {kkClearMask[group], 0};
            Duplicate(work[wOff + a * 256U + group * 64U], 0.0f, kkMask, 1, 1, 8);
          }
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    uint32_t bOff = 0U;
    for (uint32_t a = 1U; a <= 3U; ++a) {
      const uint32_t cols = a * 16U;
      const uint32_t daOff = dAStrElemOffs[a - 1U];
      GlobalTensor<float> daGm;
      daGm.SetGlobalBuffer(dAStrBase + daOff + 16U * cols, 16U * cols);
      DataCopy(daGm, work[bOff], 16U * cols);
      bOff += 16U * cols;
    }
    if (useCubeDiag) {
      for (uint32_t a = 0; a < 4U; ++a) {
        const uint32_t daOff = 3072U + a * 512U;
        GlobalTensor<float> daGm;
        daGm.SetGlobalBuffer(dAStrBase + daOff + 256U, 256U);
        DataCopy(daGm, work[bOff + a * 256U], 256U);
      }
    }
  }
  CrossCoreSetFlag<0x2, PIPE_MTE3>(2U + slot);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2PackFallbackGate(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  if (!useCubeDiag) {
    GlobalTensor<float> intraGateGmFallback;
    intraGateGmFallback.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d);
    ComputeIntraGateAdjoint(gCum, acc1, acc2, dAqkFp, dAkkFp, betaFp,
                            work, bf.ReinterpretCast<float>(), rowTmp[256], scalBrcb, scale);
    PipeBarrier<PIPE_ALL>();
    DataCopy(intraGateGmFallback, work, C * d);
    PipeBarrier<PIPE_ALL>();
    Duplicate(acc1, 0.0f, 2048U);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t a = 0; a < 4U; ++a) {
      const uint32_t base = a * 16U;
      for (uint32_t jj = 0; jj < 16U; ++jj) {
        const uint32_t jRow = base + jj;
        const uint32_t colBase = (a * 16U + jj) * 16U;
        acc1.SetValue(colBase + jj, dAqkFp.GetValue(jRow * C + jRow) * scale);
        for (uint32_t ii = jj + 1U; ii < 16U; ++ii) {
          const uint32_t iRow = base + ii;
          acc1.SetValue(colBase + ii, dAqkFp.GetValue(iRow * C + jRow) * scale);
          acc1.SetValue(1024U + colBase + ii, dAkkFp.GetValue(iRow * C + jRow));
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    Adds(tmpFull[0], acc1[0], 0.0f, 2048U);
    PipeBarrier<PIPE_V>();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_WY_AIV_H

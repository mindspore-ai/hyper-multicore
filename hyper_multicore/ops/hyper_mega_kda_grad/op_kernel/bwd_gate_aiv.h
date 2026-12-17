// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_GATE_AIV_H
#define HYPER_MEGA_KDA_BWD_GATE_AIV_H

#include "bwd_intra_aiv.h"
#include "common/mega_kda/kda_tile_io.h"

namespace MulticoreKdaBwd {

__aicore__ inline void B2AivUb::B2CombineQNorm(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> stashDkNegGm, dGGm, dqgGm;
  stashDkNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DKNEG), C * d);
  dGGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DG), C * d);
  dqgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDqgOff) + hcIdx * C * d, C * d);

  // Overlap stashDkNegGm (MTE3) and exp(G) (V)!
  DataCopy(stashDkNegGm, work, C * d);
  Mins(tmpFull, gCum, 0.0f, C * d);
  PipeBarrier<PIPE_V>();
  Exp(tmpFull, tmpFull, C * d);
  PipeBarrier<PIPE_ALL>();

  // (i) dq_tot = dq_intra + scale * exp(G) * dqg -> acc1; load FP32 dqg directly into work!
  GlobalTensor<bfloat16_t> qGm;
  GlobalTensor<float> qrGm;
  qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                          (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
  qrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.qRstdOff) +
                           static_cast<uint64_t>(h) * S + tStart, C);
  DataCopy(work, dqgGm, C * d);
  DataCopy(bf, qGm, C * d);
  DataCopy(rstdFp, qrGm, C);
  PipeBarrier<PIPE_ALL>();
  if (!finCarryH) {
    MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_FIRST_SEG>(work, tokMeta, 0U, C, d);
    PipeBarrier<PIPE_V>();
  }
  Mul(work, work, tmpFull, C * d);
  PipeBarrier<PIPE_V>();
  Axpy(acc1, work, scale, C * d);
  PipeBarrier<PIPE_ALL>();

  // (ii) Q L2Norm_bwd + stash dG_q (no redundant qNorm Cast!)
  Cast(tmpFull, bf, RoundMode::CAST_NONE, C * d);
  PipeBarrier<PIPE_V>();
  Mul(work, work, tmpFull, C * d);
  PipeBarrier<PIPE_V>();
  Muls(work, work, scale, C * d);
  PipeBarrier<PIPE_ALL>();
  DataCopy(dGGm, work, C * d);  // inter-chunk query contribution
  PipeBarrier<PIPE_ALL>();
  Mul(work, tmpFull, acc1, C * d);
  PipeBarrier<PIPE_V>();
  Add(work, work, work[64], 64, C, foldP);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(scalVec, work, 64, static_cast<int32_t>(C), 1, 1, 16);
  PipeBarrier<PIPE_V>();
  Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(work, tmpFull, scalBrcb, 64, C, sMul);
  Mul(work[64], tmpFull[64], scalBrcb, 64, C, sMul);
  PipeBarrier<PIPE_V>();
  Sub(acc1, acc1, work, C * d);
  PipeBarrier<PIPE_V>();
  Brcb(scalBrcb, rstdFp, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(acc1, acc1, scalBrcb, 64, C, sMul);
  Mul(acc1[64], acc1[64], scalBrcb, 64, C, sMul);
  PipeBarrier<PIPE_V>();
  Cast(bf, acc1, RoundMode::CAST_RINT, C * d);
  PipeBarrier<PIPE_ALL>();
  {
    GlobalTensor<bfloat16_t> dqSiluGm;
    dqSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                 tStart * D + static_cast<uint64_t>(h) * d,
                             static_cast<uint64_t>(C) * D);
    DataCopyParams stP{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
    DataCopy(dqSiluGm, bf, stP);
  }
}

__aicore__ inline void B2AivUb::B2CombineKL2NormBwd(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // (v) K L2Norm_bwd (gCum still holds kNorm!) -> write dk_silu
  Mul(acc1, gCum, acc2, C * d);
  PipeBarrier<PIPE_V>();
  Add(acc1, acc1, acc1[64], 64, C, foldP);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(scalVec, acc1, 64, static_cast<int32_t>(C), 1, 1, 16);
  PipeBarrier<PIPE_V>();
  Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(work, gCum, scalBrcb, 64, C, sMul);
  Mul(work[64], gCum[64], scalBrcb, 64, C, sMul);
  PipeBarrier<PIPE_V>();
  Sub(acc2, acc2, work, C * d);
  PipeBarrier<PIPE_V>();
  Brcb(scalBrcb, rstdFp, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(acc2, acc2, scalBrcb, 64, C, sMul);
  Mul(acc2[64], acc2[64], scalBrcb, 64, C, sMul);
  PipeBarrier<PIPE_V>();
  Cast(bf, acc2, RoundMode::CAST_RINT, C * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2CombineKInterDGamma(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> egGm, dgamGm, krGm;
  egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d, d);
  dgamGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDgammaOff) + hcIdx * d, d);
  krGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.kRstdOff) +
                           static_cast<uint64_t>(h) * S + tStart, C);
  DataCopy(gRef, egGm, d);
  DataCopy(dgGamma, dgamGm, d);
  DataCopy(rstdFp, krGm, C);
  PipeBarrier<PIPE_ALL>();
  if (ctx.splitTail && h >= numCube) {
    const uint64_t excess = static_cast<uint64_t>(H - numCube);
    const uint64_t dgamma1Base = excess * numChunks * C * d;
    const uint64_t tailIdx = static_cast<uint64_t>(h - numCube) * numChunks + c;
    GlobalTensor<float> dgam1Gm;
    dgam1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + dgamma1Base + tailIdx * d, d);
    DataCopy(work[d], dgam1Gm, d);
    PipeBarrier<PIPE_ALL>();
    Add(dgGamma, dgGamma, work[d], d);
    PipeBarrier<PIPE_V>();
  }
  Mul(dgGamma, dgGamma, gRef, d);
  PipeBarrier<PIPE_V>();
  Add(dgGamma, dgGamma, work[0], d);
  PipeBarrier<PIPE_V>();
  Add(tmpFull[(C - 1U) * d], tmpFull[(C - 1U) * d], dgGamma, d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2CombineKNorm(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> stashDkNegGm, dGGm;
  stashDkNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DKNEG), C * d);
  dGGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DG), C * d);
  // (iii)+(iv) Overlap exp(G) and exp(G_last - G) with dqSiluGm store; load FP32 dkbg/dkg directly into work!
  Mins(tmpFull, gCum, 0.0f, C * d);
  PipeBarrier<PIPE_V>();
  Exp(tmpFull, tmpFull, C * d);
  PipeBarrier<PIPE_ALL>();

  GlobalTensor<float> dkbgGm, dkgGm;
  GlobalTensor<bfloat16_t> kGm;
  dkbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DKBG), C * d);
  dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);
  kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                          (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
  DataCopy(work, dkbgGm, C * d);
  // Compute exp(G_last - G) into acc1 while loading FP32 dkbgGm into work!
  Adds(gRef, gCum[(C - 1U) * d], 0.0f, d);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams subLast{1, 1, 1, 16, 0, 16};
  Sub(acc1, gRef, gCum, 64, C, subLast);
  Sub(acc1[64], gRef[64], gCum[64], 64, C, subLast);
  PipeBarrier<PIPE_V>();
  Mins(acc1, acc1, 0.0f, C * d);
  PipeBarrier<PIPE_V>();
  Exp(acc1, acc1, C * d);
  PipeBarrier<PIPE_ALL>();

  // gCum is now DEAD for the rest of this job!
  if (!finCarryH) {
    MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_FIRST_SEG>(work, tokMeta, 0U, C, d);
    PipeBarrier<PIPE_V>();
  }
  Mul(work, work, tmpFull, C * d);
  PipeBarrier<PIPE_V>();
  Sub(acc2, acc2, work, C * d);
  Mul(tmpFull, work, betaBrcb, 64, C, sMul);
  Mul(tmpFull[64], work[64], betaBrcb, 64, C, sMul);
  PipeBarrier<PIPE_ALL>();

  DataCopy(work, dkgGm, C * d);
  DataCopy(bf, kGm, C * d);
  if (ctx.splitTail && h >= numCube) {
    const uint64_t tailIdx = static_cast<uint64_t>(h - numCube) * numChunks + c;
    GlobalTensor<float> dkg1Gm;
    dkg1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + tailIdx * C * d, C * d);
    DataCopy(gCum, dkg1Gm, C * d);
  }
  PipeBarrier<PIPE_ALL>();
  if (ctx.splitTail && h >= numCube) {
    Add(work, work, gCum, C * d);
    PipeBarrier<PIPE_V>();
  }
  if (finHasInternal) {
    MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_LAST_SEG>(work, tokMeta, 0U, C, d);
    PipeBarrier<PIPE_V>();
  }
  Mul(acc1, acc1, work, C * d);
  PipeBarrier<PIPE_ALL>();

  // Overlap 32 KB dGGm load into work with kNorm Cast + Mul!
  DataCopy(work, dGGm, C * d);
  Cast(gCum, bf, RoundMode::CAST_NONE, C * d);
  PipeBarrier<PIPE_V>();
  Mul(tmpFull, gCum, tmpFull, C * d);
  PipeBarrier<PIPE_ALL>();
  Sub(tmpFull, work, tmpFull, C * d);
  PipeBarrier<PIPE_V>();

  // db_k -> dbTot; dk_pos = beta * acc2
  Mul(work, gCum, acc2, C * d);
  PipeBarrier<PIPE_V>();
  Add(work, work, work[64], 64, C, foldP);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(dbTot, work, 64, static_cast<int32_t>(C), 1, 1, 16);
  Mul(acc2, acc2, betaBrcb, 64, C, sMul);
  Mul(acc2[64], acc2[64], betaBrcb, 64, C, sMul);
  PipeBarrier<PIPE_V>();

  // inter-chunk negative key term: work = kNorm * exp(G_last - G) * dkg
  Mul(work, gCum, acc1, C * d);
  PipeBarrier<PIPE_V>();
  Sub(tmpFull, tmpFull, work, C * d);
  PipeBarrier<PIPE_V>();
  for (uint32_t st = 32U; st >= 1U; st >>= 1) {
    Add(work, work, work[st * d], st * d);
    PipeBarrier<PIPE_V>();
  }
  B2CombineKInterDGamma(ctx, js);

  // Load stashDkNegGm -> work, combine dk_tot -> acc2
  DataCopy(work, stashDkNegGm, C * d);
  PipeBarrier<PIPE_ALL>();
  Add(work, work, acc1, C * d);
  PipeBarrier<PIPE_V>();
  Add(acc2, acc2, work, C * d);
  PipeBarrier<PIPE_V>();
  B2CombineKL2NormBwd(ctx, js);
}

__aicore__ inline void B2AivUb::B2ReverseCumsumDG(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // (vii) Reverse inclusive cumsum on tmpFull (dG -> dg_step), segmented if mixed chunk
  if (!finHasInternal) {
    Adds(acc1[63 * d], tmpFull[63 * d], 0.0f, 1 * d);
    Add(acc1[0], tmpFull[0], tmpFull[1 * d], 63 * d);
    PipeBarrier<PIPE_V>();
    Adds(tmpFull[62 * d], acc1[62 * d], 0.0f, 2 * d);
    Add(tmpFull[0], acc1[0], acc1[2 * d], 62 * d);
    PipeBarrier<PIPE_V>();
    Adds(acc1[60 * d], tmpFull[60 * d], 0.0f, 4 * d);
    Add(acc1[0], tmpFull[0], tmpFull[4 * d], 60 * d);
    PipeBarrier<PIPE_V>();
    Adds(tmpFull[56 * d], acc1[56 * d], 0.0f, 8 * d);
    Add(tmpFull[0], acc1[0], acc1[8 * d], 56 * d);
    PipeBarrier<PIPE_V>();
    Adds(acc1[48 * d], tmpFull[48 * d], 0.0f, 16 * d);
    Add(acc1[0], tmpFull[0], tmpFull[16 * d], 48 * d);
    PipeBarrier<PIPE_V>();
    Adds(tmpFull[32 * d], acc1[32 * d], 0.0f, 32 * d);
    Add(tmpFull[0], acc1[0], acc1[32 * d], 32 * d);
    PipeBarrier<PIPE_ALL>();
  } else {
    // 6-step parallel masked Hillis-Steele segmented reverse inclusive cumsum (replaces 63 serial steps!)
    uint8_t docId[64];
    for (uint32_t r = 0; r < C; ++r) {
      docId[r] = static_cast<uint8_t>((tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_DOC_LOCAL_SHIFT) & 0xFFU);
    }
    for (uint32_t sIdx = 0; sIdx < 6U; ++sIdx) {
      const uint32_t stride = 1U << sIdx;
      const uint32_t nValid = C - stride;
      auto src = ((sIdx & 1U) == 0U) ? tmpFull : acc1;
      auto dst = ((sIdx & 1U) == 0U) ? acc1 : tmpFull;
      for (uint32_t r = 0; r < nValid; ++r) {
        scalVec.SetValue(r, (docId[r] == docId[r + stride]) ? 1.0f : 0.0f);
      }
      for (uint32_t r = nValid; r < C; ++r) {
        scalVec.SetValue(r, 0.0f);
      }
      PipeBarrier<PIPE_ALL>();
      Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
      PipeBarrier<PIPE_V>();
      Mul(acc2, src[stride * d], scalBrcb, 64, static_cast<uint8_t>(nValid), sMul);
      Mul(acc2[64], src[stride * d + 64U], scalBrcb, 64, static_cast<uint8_t>(nValid), sMul);
      PipeBarrier<PIPE_V>();
      Add(dst[0], src[0], acc2[0], nValid * d);
      Adds(dst[nValid * d], src[nValid * d], 0.0f, stride * d);
      PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::B2CombineVBetaAndRevCumsum(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // (vi) Overlap dkSiluGm MTE3 + intraGateGm/dvbGm/vGm MTE2 in ONE burst, then release slot to AIC!
  {
    GlobalTensor<bfloat16_t> dkSiluGm, vGm;
    GlobalTensor<float> dvbGm;
    dkSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                 (static_cast<uint64_t>(S) + tStart) * D + static_cast<uint64_t>(h) * d,
                             static_cast<uint64_t>(C) * D);
    dvbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DVBETA), C * d);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.vConvOff) +
                            (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
    DataCopyParams stP{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
    auto workBf = work.ReinterpretCast<bfloat16_t>();
    DataCopy(dkSiluGm, bf, stP);
    DataCopy(gCum, intraGateGm, C * d);
    DataCopy(acc1, dvbGm, C * d);
    DataCopy(workBf, vGm, C * d);
    PipeBarrier<PIPE_ALL>();

    // Ring slot (laneBase & scratchLane) is now 100% dead -> release early so AIC runs WY(j+2) in parallel!
    CrossCoreSetFlag<0x2, PIPE_MTE3>(6U + slot);

    Add(tmpFull, tmpFull, gCum, C * d);
    Cast(gCum, workBf, RoundMode::CAST_NONE, C * d);
    PipeBarrier<PIPE_V>();
    Mul(acc2, gCum, acc1, C * d);
    PipeBarrier<PIPE_V>();
    Add(acc2, acc2, acc2[64], 64, C, foldP);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(scalVec, acc2, 64, static_cast<int32_t>(C), 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Add(dbTot, dbTot, scalVec, C);
    PipeBarrier<PIPE_V>();

    Muls(scalVec, betaFp, -1.0f, C);
    PipeBarrier<PIPE_V>();
    Adds(scalVec, scalVec, 1.0f, C);
    PipeBarrier<PIPE_V>();
    Mul(scalVec, scalVec, betaFp, C);
    PipeBarrier<PIPE_V>();
    Mul(dbTot, dbTot, scalVec, C);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<float> dbHeadGm;
    dbHeadGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDbHeadOff) +
                                 static_cast<uint64_t>(h) * S + tStart, C);
    DataCopy(dbHeadGm, dbTot, C);

    Mul(acc1, acc1, betaBrcb, 64, C, sMul);
    Mul(acc1[64], acc1[64], betaBrcb, 64, C, sMul);
    PipeBarrier<PIPE_V>();
    Cast(bf, acc1, RoundMode::CAST_RINT, C * d);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> dvSiluGm;
    dvSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                 (2ULL * S + tStart) * D + static_cast<uint64_t>(h) * d,
                             static_cast<uint64_t>(C) * D);
    DataCopy(dvSiluGm, bf, stP);
  }

  // Overlap dvSiluGm MTE3 + gInGm MTE2 with the 6-step parallel reverse inclusive cumsum!
  GlobalTensor<bfloat16_t> gInGm;
  gInGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_G_IN]) +
                            tStart * D + static_cast<uint64_t>(h) * d,
                        static_cast<uint64_t>(C) * D);
  DataCopyParams inPG{static_cast<uint16_t>(C), dBlockLen, dRowStride, 0};
  DataCopy(work.ReinterpretCast<bfloat16_t>(), gInGm, inPG);
  B2ReverseCumsumDG(ctx, js);
}

__aicore__ inline void B2AivUb::B2GateBwdCompute(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // (viii) kda_gate_bwd -> d_g_in + partial d_a_log, d_dt_bias
  const float A = useUbAccum ? aValCache[hSlot]
      : MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(io[B_A_LOG]), h, aLogTile);
  Cast(acc1, work.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, C * d);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams bAdd{1, 1, 1, 16, 16, 0};
  auto curDtBias = useUbAccum ? dtBiasCache[hSlot * d] : dtBias;
  Add(acc1, acc1, curDtBias, 64, C, bAdd);
  Add(acc1[64], acc1[64], curDtBias[64], 64, C, bAdd);
  PipeBarrier<PIPE_V>();

  if (t->hasLowerBound != 0U) {
    const float lbA = lowerBound * A;
    Muls(work, acc1, -A, C * d);
    PipeBarrier<PIPE_V>();
    Mins(work, work, 80.0f, C * d);
    PipeBarrier<PIPE_V>();
    Maxs(work, work, -80.0f, C * d);
    PipeBarrier<PIPE_V>();
    Exp(work, work, C * d);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, C * d);
    Duplicate(acc2, 1.0f, C * d);
    PipeBarrier<PIPE_V>();
    Div(work, acc2, work, C * d);
    PipeBarrier<PIPE_V>();
    Muls(acc2, work, -lbA, C * d);
    PipeBarrier<PIPE_V>();
    Adds(acc2, acc2, lbA, C * d);
    PipeBarrier<PIPE_V>();
    Mul(acc2, acc2, work, C * d);
    PipeBarrier<PIPE_V>();
    Mul(work, tmpFull, acc2, C * d);
    PipeBarrier<PIPE_V>();
    Mul(acc1, work, acc1, C * d);
    PipeBarrier<PIPE_V>();
  } else {
    Maxs(acc2, acc1, 0.0f, C * d);
    Abs(gCum, acc1, C * d);
    PipeBarrier<PIPE_V>();
    Muls(gCum, gCum, -1.0f, C * d);
    PipeBarrier<PIPE_V>();
    Exp(gCum, gCum, C * d);
    PipeBarrier<PIPE_V>();
    Adds(gCum, gCum, 1.0f, C * d);
    PipeBarrier<PIPE_V>();
    Ln(gCum, gCum, C * d);
    PipeBarrier<PIPE_V>();
    Add(gCum, acc2, gCum, C * d);
    PipeBarrier<PIPE_V>();
    Muls(gCum, gCum, -A, C * d);
    PipeBarrier<PIPE_V>();

    Muls(work, acc1, -1.0f, C * d);
    PipeBarrier<PIPE_V>();
    Mins(work, work, 80.0f, C * d);
    PipeBarrier<PIPE_V>();
    Maxs(work, work, -80.0f, C * d);
    PipeBarrier<PIPE_V>();
    Exp(work, work, C * d);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, C * d);
    Duplicate(acc2, 1.0f, C * d);
    PipeBarrier<PIPE_V>();
    Div(work, acc2, work, C * d);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -A, C * d);
    PipeBarrier<PIPE_V>();
    Mul(work, work, tmpFull, C * d);
    PipeBarrier<PIPE_V>();
    Mul(acc1, tmpFull, gCum, C * d);
    PipeBarrier<PIPE_V>();
  }

  Cast(bf, work, RoundMode::CAST_RINT, C * d);
  PipeBarrier<PIPE_ALL>();
  DataCopyParams outPG{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
  GlobalTensor<bfloat16_t> dgOutGm;
  dgOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_DG_IN]) +
                              tStart * D + static_cast<uint64_t>(h) * d,
                          static_cast<uint64_t>(C) * D);
  DataCopy(dgOutGm, bf, outPG);
}

__aicore__ inline void B2AivUb::B2GateBwdAccum(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Overlap 64->1 row tree reductions with dgOutGm MTE3 store!
  for (uint32_t st = 32U; st >= 1U; st >>= 1) {
    Add(work, work, work[st * d], st * d);
    Add(acc1, acc1, acc1[st * d], st * d);
    PipeBarrier<PIPE_V>();
  }
  Add(acc1[0], acc1[0], acc1[64], 64);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(scalVec, acc1[0], 64, 1, 1, 1, 16);
  PipeBarrier<PIPE_ALL>();

  if (useUbAccum) {
    Add(dtBiasAcc[hSlot * d], dtBiasAcc[hSlot * d], work[0], d);
    aLogAcc[hSlot] += scalVec.GetValue(0);
    PipeBarrier<PIPE_V>();
  } else {
    GlobalTensor<float> pbGm;
    pbGm.SetGlobalBuffer(pDtBiasPtr + static_cast<uint64_t>(h) * d, d);
    DataCopy(gRef, pbGm, d);
    PipeBarrier<PIPE_ALL>();
    Add(gRef, gRef, work[0], d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(pbGm, gRef, d);
    PipeBarrier<PIPE_ALL>();
    const uint32_t tileBase = h & ~7U;
    GlobalTensor<float> paGm;
    paGm.SetGlobalBuffer(pALogPtr + tileBase, 8U);
    DataCopy(aLogTile, paGm, 8U);
    PipeBarrier<PIPE_ALL>();
    const uint32_t hInTile = h - tileBase;
    aLogTile.SetValue(hInTile, aLogTile.GetValue(hInTile) + scalVec.GetValue(0));
    PipeBarrier<PIPE_ALL>();
    DataCopy(paGm, aLogTile, 8U);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::FlushB2HeadOwned(const B2AivCtx &ctx) {
  KDA_B2_UNPACK_CTX();
  if (!useUbAccum || headsPerAiv == 0U) return;

  // An exclusive owner writes the final bias gradient. Shared heads leave
  // one partial per contributing lane for B3, in increasing writer order.
  for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
    GlobalTensor<float> dGm;
    if (useHeadOwned) {
      const uint32_t head = ParamHead(core, numCube, hs, lane);
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DDT_BIAS]) + static_cast<uint64_t>(head) * d, d);
    } else {
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialDtBiasOff) +
                              ParamBiasSlot(wid, hs) * d, d);
    }
    DataCopy(dGm, dtBiasAcc[hs * d], d);
  }
  Duplicate(aLogTile, 0.0f, 8);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
    aLogTile.SetValue(hs, aLogAcc[hs]);
  }
  PipeBarrier<PIPE_ALL>();
  GlobalTensor<float> paSlotGm;
  paSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff) + wid * 8U, 8U);
  DataCopy(paSlotGm, aLogTile, 8U);
  PipeBarrier<PIPE_ALL>();
}

#undef KDA_B2_UNPACK_CTX
#undef KDA_B2_UNPACK_JOB

__aicore__ inline void B2PackJobStep(uint32_t step, const B2AivCtx &ctx, B2AivUb &ub) {
  B2JobState pjs = BuildB2JobState(step, ctx, ub, false);
  ub.B2PackPhase1Load(ctx, pjs);
  ub.B2PackPhase1OffDiag(ctx, pjs);
  ub.B2PackPhase1Diag(ctx, pjs);
  ub.B2PackPhase2DAkk(ctx, pjs);
  if (!ctx.useCubeDiag) {
    ub.B2PackFallbackGate(ctx, pjs);
  }
}

__aicore__ inline void B2ConsumeJobStep(uint32_t fj, const B2AivCtx &ctx, B2AivUb &ub) {
  B2JobState fjs = BuildB2JobState(fj, ctx, ub, true);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + fjs.slot);
  ub.B2ConsumeReload(ctx, fjs);
  ub.B2ConsumeOffDiag(ctx, fjs);
  if (ctx.useCubeDiag) {
    ub.B2ConsumeDiagCube(ctx, fjs);
    if (fjs.mixedDiag != 0U) {
      ub.B2ConsumeDiagMixed(ctx, fjs);
    }
  } else {
    ub.B2ConsumeDiagScalar(ctx, fjs);
  }
  ub.B2CombineQNorm(ctx, fjs);
  ub.B2CombineKNorm(ctx, fjs);
  ub.B2CombineVBetaAndRevCumsum(ctx, fjs);
  ub.B2GateBwdCompute(ctx, fjs);
  ub.B2GateBwdAccum(ctx, fjs);
}

__aicore__ inline void RunPhaseB2Aiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t lane = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t D = H * d;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const float lowerBound = BitsToFloatBwd(t->lowerBoundBits);
    const auto layout = GetParamGradLayout(t);
    const uint32_t jobCount = layout.JobCount(core);
    const uint64_t aLogStrideF = ((H + 7U) & ~7U);

    B2AivCtx ctx{
        wid, core, lane, numCube, S, H, d, C, D, numChunks, numPairs,
        layout.SlotCount(core),
        BitsToFloatBwd(t->scaleBits), lowerBound, layout.cubeDiag,
        layout.owned, layout.contiguous, layout.cubeDiag && jobCount > 1U,
        UseB1SplitTail(t, IsBwdPrefixWaves(t)), layout.JobStart(core), layout.FirstPair(core),
        static_cast<uint16_t>((d * 2U) / 32U), static_cast<uint16_t>(((D - d) * 2U) / 32U),
        aLogStrideF, MegaKdaCache::ComputeLayout(S, H, d, C), io, t,
        io[B_WORKSPACE], io[B_BWD_CACHE],
        io[B_WORKSPACE] + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES,
        reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialALogOff) + wid * aLogStrideF,
        reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialDtBiasOff) + wid * D};

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    B2AivUb ub = InitB2AivUb(pipe, buf, ctx);

    const uint32_t totalSteps = ctx.pipeline ? (jobCount + 1U) : jobCount;
    for (uint32_t step = 0U; step < totalSteps; ++step) {
      if (!ctx.pipeline || step < jobCount) {
        B2PackJobStep(step, ctx, ub);
      }
      if (!ctx.pipeline || step > 0U) {
        B2ConsumeJobStep(ctx.pipeline ? (step - 1U) : step, ctx, ub);
      }
    }
    ub.FlushB2HeadOwned(ctx);
    pipe.Destroy();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_GATE_AIV_H

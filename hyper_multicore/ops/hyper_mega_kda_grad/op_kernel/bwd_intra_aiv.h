// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_INTRA_AIV_H
#define HYPER_MEGA_KDA_BWD_INTRA_AIV_H

#include "bwd_wy_aiv.h"

namespace MulticoreKdaBwd {

__aicore__ inline void B2AivUb::B2ConsumeReload(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();

  if (pipeline) {
    GlobalTensor<float> gcGm;
    gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
    DataCopy(gCum, gcGm, C * d);
    if (!useUbAccum) {
      GlobalTensor<float> dtGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(h) * d, d);
      DataCopy(dtBias, dtGm, d);
    }
    Adds(betaFp, betaSave[slot * C], 0.0f, C);
    PipeBarrier<PIPE_V>();
    Brcb(betaBrcb, betaFp, static_cast<uint8_t>(C / 8U), {1, 8});
  }

  if (useCubeDiag) {
    Duplicate(tmpFull, 0.0f, C * d);
  }
  Duplicate(work, 0.0f, 48U * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2ConsumeOffDiagKCols(
    uint32_t cols, uint32_t kRowOff, LocalTensor<float> &t0,
    LocalTensor<float> &t1, LocalTensor<float> &t2, BinaryRepeatParams subRef,
    const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  for (uint32_t b0 = 0; b0 < cols; b0 += 32U) {
    const uint32_t curR = (cols - b0 >= 32U) ? 32U : 16U;
    GlobalTensor<float> tkGm, krGm0, krGm1;
    tkGm.SetGlobalBuffer(tKnegBase + (kRowOff + b0) * d, curR * d);
    DataCopy(s0, tkGm, curR * d);
    if (useCubeDiag) {
      krGm0.SetGlobalBuffer(kRefBase + (kRowOff + b0) * d, 16U * d);
      DataCopy(t0, krGm0, 16U * d);
    }
    Sub(t1, gRef, gCum[b0 * d], 64, 16, subRef);
    Sub(t1[64], gRef[64], gCum[b0 * d + 64], 64, 16, subRef);
    if (curR == 32U) {
      Sub(t2, gRef, gCum[(b0 + 16U) * d], 64, 16, subRef);
      Sub(t2[64], gRef[64], gCum[(b0 + 16U) * d + 64], 64, 16, subRef);
    }
    PipeBarrier<PIPE_V>();
    Mins(t1, t1, 0.0f, 16U * d);
    if (curR == 32U) {
      Mins(t2, t2, 0.0f, 16U * d);
    }
    PipeBarrier<PIPE_V>();
    Exp(t1, t1, 16U * d);
    if (curR == 32U) {
      Exp(t2, t2, 16U * d);
    }
    PipeBarrier<PIPE_ALL>();

    Mul(t1, s0, t1, 16U * d);
    if (curR == 32U) {
      Mul(t2, s1, t2, 16U * d);
    }
    PipeBarrier<PIPE_V>();
    Add(work[b0 * d], work[b0 * d], t1, 16U * d);
    if (curR == 32U) {
      Add(work[(b0 + 16U) * d], work[(b0 + 16U) * d], t2, 16U * d);
    }
    if (useCubeDiag) {
      PipeBarrier<PIPE_V>();
      Mul(t1, t0, s0, 16U * d);
      PipeBarrier<PIPE_ALL>();
      if (curR == 32U) {
        krGm1.SetGlobalBuffer(kRefBase + (kRowOff + b0 + 16U) * d, 16U * d);
        DataCopy(t0, krGm1, 16U * d);
      }
      Sub(tmpFull[b0 * d], tmpFull[b0 * d], t1, 16U * d);
      PipeBarrier<PIPE_ALL>();
      if (curR == 32U) {
        Mul(t2, t0, s1, 16U * d);
        PipeBarrier<PIPE_V>();
        Sub(tmpFull[(b0 + 16U) * d], tmpFull[(b0 + 16U) * d], t2, 16U * d);
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::B2ConsumeOffDiag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // 2A. Rescale & accumulate FP32 AIC off-diag outputs + matched-operand dG_intra
  //     Uses free UB regions t0=acc1[0], t1=acc2[0], t2=work[48*d] for 32-row contiguous bursts!

  {
    LocalTensor<float> t0 = acc1[0];
    LocalTensor<float> t1 = acc2[0];
    LocalTensor<float> t2 = work[48U * d];
    BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
    BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
    for (uint32_t a = 1U; a <= 3U; ++a) {
      const uint32_t rA = a * 16U;
      const uint32_t cols = rA;
      const uint32_t kRowOff = kRefRowOffs[a - 1U];
      const uint32_t qRowOff = (a - 1U) * 32U;

      Adds(gRef, gCum[rA * d], 0.0f, d);
      PipeBarrier<PIPE_V>();

      GlobalTensor<float> tqbGm, qRefGm, bRefGm;
      tqbGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 32U * d);
      DataCopy(s0, tqbGm, 32U * d);
      if (useCubeDiag) {
        qRefGm.SetGlobalBuffer(qKbOffBase + qRowOff * d, 16U * d);
        DataCopy(t0, qRefGm, 16U * d);
      }
      // Compute exp(G[rA..+16] - gRef) into t1 while MTE2 loads 32 rows tq+tb & 16 rows qRef!
      Sub(t1, gCum[rA * d], gRef, 64, 16, subRow);
      Sub(t1[64], gCum[rA * d + 64], gRef[64], 64, 16, subRow);
      PipeBarrier<PIPE_V>();
      Mins(t1, t1, 0.0f, 16U * d);
      PipeBarrier<PIPE_V>();
      Exp(t1, t1, 16U * d);
      PipeBarrier<PIPE_ALL>();

      Mul(acc1[rA * d], s0, t1, 16U * d);
      Mul(acc2[rA * d], s1, t1, 16U * d);
      if (useCubeDiag) {
        Mul(t2, t0, s0, 16U * d);
      }
      PipeBarrier<PIPE_ALL>();
      if (useCubeDiag) {
        bRefGm.SetGlobalBuffer(qKbOffBase + (qRowOff + 16U) * d, 16U * d);
        DataCopy(t0, bRefGm, 16U * d);
        Add(tmpFull[rA * d], tmpFull[rA * d], t2, 16U * d);
      }
      Muls(acc1[rA * d], acc1[rA * d], scale, 16U * d);
      PipeBarrier<PIPE_ALL>();
      if (useCubeDiag) {
        Mul(t1, t0, s1, 16U * d);
        PipeBarrier<PIPE_V>();
        Add(tmpFull[rA * d], tmpFull[rA * d], t1, 16U * d);
        PipeBarrier<PIPE_ALL>();
      }

      B2ConsumeOffDiagKCols(cols, kRowOff, t0, t1, t2, subRef, ctx, js);
    }
    if (!useCubeDiag) {
      Duplicate(acc1, 0.0f, 16U * d);
      Duplicate(acc2, 0.0f, 16U * d);
      Duplicate(work[48U * d], 0.0f, 16U * d);
      PipeBarrier<PIPE_V>();
    }
  }
}

__aicore__ inline void B2AivUb::B2ConsumeDiagCube(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  LocalTensor<float> t2 = work[48U * d];
  BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
  for (uint32_t a = 0; a < 4U; ++a) {
    const uint32_t base = a * 16U;
    const uint32_t rMid = base + 8U;
    const uint32_t kRowOff = 96U + a * 16U;
    const uint32_t qRowOff = 96U + a * 32U;
    const uint32_t qDiagOff = a * 32U;

    if ((finMixedDiag & (1U << a)) != 0U) {
      // Preserve off-diagonal contributions. Only the first Q/B rows and
      // last K rows have no off-diagonal producer and still hold scratch.
      if (a == 0U) {
        Duplicate(acc1, 0.0f, 16U * d);
        Duplicate(acc2, 0.0f, 16U * d);
        PipeBarrier<PIPE_V>();
      } else if (a == 3U) {
        Duplicate(t2, 0.0f, 16U * d);
        PipeBarrier<PIPE_V>();
      }
      continue;
    }

    GlobalTensor<float> tqGm, tbGm, tkGm, qRefGm, bRefGm, krGm;
    tqGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 16U * d);
    tbGm.SetGlobalBuffer(tQbkBase + (qRowOff + 16U) * d, 16U * d);
    tkGm.SetGlobalBuffer(tKnegBase + kRowOff * d, 16U * d);
    qRefGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 16U * d);
    bRefGm.SetGlobalBuffer(qKbDiagBase + (qDiagOff + 16U) * d, 16U * d);
    krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);

    // Overlap tqGm (s0) + qRefGm (s1) MTE2 with expQ = exp(G[base..+16] - gRef) into t2!
    DataCopy(s0, tqGm, 16U * d);
    DataCopy(s1, qRefGm, 16U * d);
    Adds(gRef, gCum[rMid * d], 0.0f, d);
    PipeBarrier<PIPE_V>();
    Sub(t2, gCum[base * d], gRef, 64, 16, subRow);
    Sub(t2[64], gCum[base * d + 64U], gRef[64], 64, 16, subRow);
    PipeBarrier<PIPE_V>();
    Mins(t2, t2, 45.0f, 16U * d);
    PipeBarrier<PIPE_V>();
    Maxs(t2, t2, -80.0f, 16U * d);
    PipeBarrier<PIPE_V>();
    Exp(t2, t2, 16U * d);
    PipeBarrier<PIPE_ALL>();

    Mul(s1, s1, s0, 16U * d);
    PipeBarrier<PIPE_V>();
    Add(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
    Mul(s0, s0, t2, 16U * d);
    PipeBarrier<PIPE_V>();
    if (a == 0U) {
      Muls(acc1[0], s0, scale, 16U * d);
    } else {
      Axpy(acc1[base * d], s0, scale, 16U * d);
    }
    PipeBarrier<PIPE_ALL>();

    DataCopy(s0, tbGm, 16U * d);
    DataCopy(s1, bRefGm, 16U * d);
    PipeBarrier<PIPE_ALL>();

    Mul(s1, s1, s0, 16U * d);
    PipeBarrier<PIPE_V>();
    Add(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
    if (a == 0U) {
      Mul(acc2[0], s0, t2, 16U * d);
    } else {
      Mul(s0, s0, t2, 16U * d);
    }
    PipeBarrier<PIPE_V>();
    if (a != 0U) {
      Add(acc2[base * d], acc2[base * d], s0, 16U * d);
    }
    Duplicate(s1, 1.0f, 16U * d);
    PipeBarrier<PIPE_V>();
    Div(t2, s1, t2, 16U * d);
    PipeBarrier<PIPE_ALL>();

    DataCopy(s0, tkGm, 16U * d);
    DataCopy(s1, krGm, 16U * d);
    PipeBarrier<PIPE_ALL>();

    Mul(s1, s1, s0, 16U * d);
    PipeBarrier<PIPE_V>();
    Sub(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
    if (a < 3U) {
      Mul(s0, s0, t2, 16U * d);
      PipeBarrier<PIPE_V>();
      Add(work[base * d], work[base * d], s0, 16U * d);
    } else {
      Mul(t2, s0, t2, 16U * d);
    }
    PipeBarrier<PIPE_ALL>();
  }
  DataCopy(intraGateGm, tmpFull, C * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2ConsumeDiagMixedCol(uint32_t jj, uint32_t base,
                                              LocalTensor<float> &dAqk16, LocalTensor<float> &dAkk16,
                                              const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  LocalTensor<float> q16   = buf->GetWithOffset<float>(16U * d, uDAqk);
  LocalTensor<float> k16   = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> dg16  = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16 = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prodA = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prodB = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
  BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
  BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};

  const uint32_t jRow = base + jj;
  const uint32_t segE = (tokMeta.GetValue(jRow) >> MegaKdaVarlen::TOK_SEG_END_SHIFT) & 0xFFU;
  const uint32_t iEnd = (segE < base + 15U) ? segE : (base + 15U);
  const uint32_t cnt  = iEnd - jRow + 1U;

  Sub(exp16, gCum[jRow * d], gCum[jRow * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
  Sub(exp16[64], gCum[jRow * d + 64U], gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
  PipeBarrier<PIPE_V>();
  Mins(exp16, exp16, 0.0f, cnt * d);
  PipeBarrier<PIPE_V>();
  Exp(exp16, exp16, cnt * d);
  PipeBarrier<PIPE_V>();

  Mul(prodA, exp16, k16[jj * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
  Mul(prodA[64], exp16[64], k16[jj * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
  PipeBarrier<PIPE_V>();

  for (uint32_t r = 0; r < cnt; ++r) {
    scalVec.SetValue(r, dAqk16.GetValue((jj + r) * 16U + jj));
  }
  PipeBarrier<PIPE_ALL>();
  Brcb(scalBrcb, scalVec, 2, {1, 8});
  PipeBarrier<PIPE_V>();

  Mul(prodB, prodA, scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
  Mul(prodB[64], prodA[64], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
  PipeBarrier<PIPE_V>();
  Add(acc1[jRow * d], acc1[jRow * d], prodB, cnt * d);
  PipeBarrier<PIPE_V>();

  Mul(prodB, q16[jj * d], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
  Mul(prodB[64], q16[jj * d + 64U], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
  PipeBarrier<PIPE_V>();

  if (cnt > 1U) {
    const uint32_t cntK = cnt - 1U;
    scalVec.SetValue(0, 0.0f);
    for (uint32_t r = 1U; r < cnt; ++r) {
      scalVec.SetValue(r, dAkk16.GetValue((jj + r) * 16U + jj));
    }
    PipeBarrier<PIPE_ALL>();
    Brcb(scalBrcb, scalVec, 2, {1, 8});
    PipeBarrier<PIPE_V>();

    Mul(prodA[1U * d], prodA[1U * d], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    Mul(prodA[1U * d + 64U], prodA[1U * d + 64U], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    PipeBarrier<PIPE_V>();
    Add(acc2[(jRow + 1U) * d], acc2[(jRow + 1U) * d], prodA[1U * d], cntK * d);
    PipeBarrier<PIPE_V>();

    Mul(prodA[1U * d], k16[(jj + 1U) * d], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    Mul(prodA[1U * d + 64U], k16[(jj + 1U) * d + 64U], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    PipeBarrier<PIPE_V>();
    Mul(prodA[1U * d], prodA[1U * d], betaBrcb[(jRow + 1U) * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    Mul(prodA[1U * d + 64U], prodA[1U * d + 64U], betaBrcb[(jRow + 1U) * 8U], 64, static_cast<uint8_t>(cntK), scalP);
    PipeBarrier<PIPE_V>();
    Add(prodB[1U * d], prodB[1U * d], prodA[1U * d], cntK * d);
    PipeBarrier<PIPE_V>();
  }

  Mul(prodB, prodB, exp16, cnt * d);
  PipeBarrier<PIPE_V>();

  if (cnt > 1U) {
    const uint32_t cntK = cnt - 1U;
    Mul(prodA[1U * d], prodB[1U * d], k16[jj * d], 64, static_cast<uint8_t>(cntK), rowBrcbP);
    Mul(prodA[1U * d + 64U], prodB[1U * d + 64U], k16[jj * d + 64U], 64, static_cast<uint8_t>(cntK), rowBrcbP);
    PipeBarrier<PIPE_V>();
    Add(dg16[(jj + 1U) * d], dg16[(jj + 1U) * d], prodA[1U * d], cntK * d);
    PipeBarrier<PIPE_V>();
    uint32_t remG = cntK;
    while (remG > 1U) {
      const uint32_t half = remG >> 1;
      const uint32_t odd = remG & 1U;
      Add(prodA[1U * d], prodA[1U * d], prodA[(1U + half + odd) * d], half * d);
      PipeBarrier<PIPE_V>();
      remG = half + odd;
    }
    Sub(dg16[jj * d], dg16[jj * d], prodA[1U * d], d);
    PipeBarrier<PIPE_V>();
  }

  uint32_t rem = cnt;
  while (rem > 1U) {
    const uint32_t half = rem >> 1;
    const uint32_t odd = rem & 1U;
    Add(prodB[0], prodB[0], prodB[(half + odd) * d], half * d);
    PipeBarrier<PIPE_V>();
    rem = half + odd;
  }
  Add(work[jRow * d], work[jRow * d], prodB[0], d);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void B2AivUb::B2ConsumeDiagMixed(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Vectorized jj-outer exact FP32 16x16 diagonal computation for mixed sub-blocks
  // (<=16 vector steps/block vs 136 scalar-dispatched pairs, zero overflow/clamp error).
  LocalTensor<float> q16    = buf->GetWithOffset<float>(16U * d, uDAqk);
  LocalTensor<float> k16    = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> dg16   = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16  = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prodA  = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prodB  = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
  LocalTensor<float> dAqk16 = buf->GetWithOffset<float>(256U, uMixedDAqk);
  LocalTensor<float> dAkk16 = buf->GetWithOffset<float>(256U, uMixedDAkk);
  LocalTensor<float> tmpDAqk = buf->GetWithOffset<float>(16U * C, uBf);
  LocalTensor<bfloat16_t> qkBf = buf->GetWithOffset<bfloat16_t>(32U * d, uBf + 4096U);
  BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
  BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};
  UnaryRepeatParams pack16P{1, 1, 2, 8};

  for (uint32_t a = 0; a < 4U; ++a) {
    if ((finMixedDiag & (1U << a)) == 0U) continue;
    const uint32_t base = a * 16U;
    GlobalTensor<bfloat16_t> qBlkGm, kBlkGm;
    GlobalTensor<float> dgBlkGm, dAqkBlkGm, dAkkBlkGm;
    qBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                               (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
    kBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                               (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
    dgBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE) + base * d, 16U * d);
    dAqkBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C + base * C, 16U * C);
    dAkkBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_MIXED_DAKK) + a * 256U, 256U);
    DataCopy(tmpDAqk, dAqkBlkGm, 16U * C);
    DataCopy(qkBf[0], qBlkGm, 16U * d);
    DataCopy(qkBf[16U * d], kBlkGm, 16U * d);
    DataCopy(dg16, dgBlkGm, 16U * d);
    DataCopy(dAkk16, dAkkBlkGm, 256U);
    PipeBarrier<PIPE_ALL>();
    Cast(q16, qkBf[0], RoundMode::CAST_NONE, 16U * d);
    Cast(k16, qkBf[16U * d], RoundMode::CAST_NONE, 16U * d);
    Adds(dAqk16, tmpDAqk[base], 0.0f, 16, 16, pack16P);
    PipeBarrier<PIPE_V>();
    Muls(dAqk16, dAqk16, scale, 256U);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t jj = 0; jj < 16U; ++jj) {
      B2ConsumeDiagMixedCol(jj, base, dAqk16, dAkk16, ctx, js);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(dgBlkGm, dg16, 16U * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::B2ConsumeDiagScalar(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  LocalTensor<float> dAqkDiag = buf->GetWithOffset<float>(1024U, uDAqk);
  LocalTensor<float> dAkkDiag = buf->GetWithOffset<float>(1024U, uDAqk + 4096U);
  LocalTensor<float> q16Fp    = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> k16Fp    = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16Fp  = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prod16A  = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prod16B  = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
  BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
  BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};

  for (uint32_t a = 0; a < 4U; ++a) {
    const uint32_t base = a * 16U;
    GlobalTensor<bfloat16_t> qBlkGm, kBlkGm;
    qBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                               (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
    kBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                               (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(bf[0], qBlkGm, 16U * d);
    DataCopy(bf[16U * d], kBlkGm, 16U * d);
    PipeBarrier<PIPE_ALL>();
    Cast(q16Fp, bf[0], RoundMode::CAST_NONE, 16U * d);
    Cast(k16Fp, bf[16U * d], RoundMode::CAST_NONE, 16U * d);
    PipeBarrier<PIPE_V>();

    for (uint32_t jj = 0; jj < 16U; ++jj) {
      const uint32_t jRow = base + jj;
      const uint32_t rows = 16U - jj;
      uint32_t cnt = rows;
      if ((finMixedDiag & (1U << a)) != 0U) {
        const uint32_t end = (tokMeta.GetValue(jRow) >> MegaKdaVarlen::TOK_SEG_END_SHIFT) & 0xFFU;
        if (end >= jRow && end < base + 15U) {
          cnt = end - jRow + 1U;
        }
      }
      const uint32_t off = jj * d;
      const uint32_t colOff = (a * 16U + jj) * 16U;

      Sub(exp16Fp[off], gCum[jRow * d], gCum[jRow * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
      Sub(exp16Fp[off + 64U], gCum[jRow * d + 64U], gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
      PipeBarrier<PIPE_V>();
      Mins(exp16Fp[off], exp16Fp[off], 0.0f, cnt * d);
      PipeBarrier<PIPE_V>();
      Maxs(exp16Fp[off], exp16Fp[off], -80.0f, cnt * d);
      PipeBarrier<PIPE_V>();
      Exp(exp16Fp[off], exp16Fp[off], cnt * d);
      PipeBarrier<PIPE_V>();

      Mul(prod16A[off], exp16Fp[off], k16Fp[jj * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
      Mul(prod16A[off + 64U], exp16Fp[off + 64U], k16Fp[jj * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
      PipeBarrier<PIPE_V>();

      Brcb(scalBrcb, dAqkDiag[colOff], 2, {1, 8});
      PipeBarrier<PIPE_V>();
      Mul(prod16B[off], prod16A[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
      Mul(prod16B[off + 64U], prod16A[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
      PipeBarrier<PIPE_V>();
      Add(acc1[jRow * d], acc1[jRow * d], prod16B[off], cnt * d);
      PipeBarrier<PIPE_V>();

      Mul(prod16B[off], q16Fp[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
      Mul(prod16B[off + 64U], q16Fp[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
      PipeBarrier<PIPE_V>();

      if (cnt > 1U) {
        Brcb(scalBrcb, dAkkDiag[colOff], 2, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(prod16A[off], prod16A[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        Mul(prod16A[off + 64U], prod16A[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        PipeBarrier<PIPE_V>();
        Add(acc2[jRow * d], acc2[jRow * d], prod16A[off], cnt * d);
        PipeBarrier<PIPE_V>();

        Mul(prod16A[off], k16Fp[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        Mul(prod16A[off + 64U], k16Fp[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        PipeBarrier<PIPE_V>();
        Mul(prod16A[off], prod16A[off], betaBrcb[jRow * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        Mul(prod16A[off + 64U], prod16A[off + 64U], betaBrcb[jRow * 8U], 64, static_cast<uint8_t>(cnt), scalP);
        PipeBarrier<PIPE_V>();
        Add(prod16B[off], prod16B[off], prod16A[off], cnt * d);
        PipeBarrier<PIPE_V>();
      }

      Mul(prod16B[off], prod16B[off], exp16Fp[off], cnt * d);
      if (cnt < rows) {
        // Keep the original reduction tree for the valid FP32 terms.
        Duplicate(prod16B[off + cnt * d], 0.0f, (rows - cnt) * d);
      }
      PipeBarrier<PIPE_V>();
      uint32_t rem = rows;
      while (rem > 1U) {
        const uint32_t half = rem >> 1;
        const uint32_t odd = rem & 1U;
        Add(prod16B[off], prod16B[off], prod16B[off + (half + odd) * d], half * d);
        PipeBarrier<PIPE_V>();
        rem = half + odd;
      }
      Add(work[jRow * d], work[jRow * d], prod16B[off], d);
      PipeBarrier<PIPE_V>();
    }
  }
  PipeBarrier<PIPE_ALL>();
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_INTRA_AIV_H

// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_NORM_H
#define HYPER_MEGA_KDA_BWD_NORM_H

#include "bwd_common.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// Phase B0 (AIV): 2N-AIV GatedRMSNorm_bwd -> d_g_out, wsDO (head-chunk), partial d_o_norm_w
// ---------------------------------------------------------------------------
struct PhaseB0Buffers {
  LocalTensor<float> wNormFp;
  LocalTensor<float> dwAcc;
  LocalTensor<float> rstdVec;
  LocalTensor<float> cVec;
  LocalTensor<float> rstdBrcb;
  LocalTensor<float> cBrcb;
  LocalTensor<bfloat16_t> doBf;
  LocalTensor<bfloat16_t> goBf;
  LocalTensor<bfloat16_t> oaBf;
  LocalTensor<float> doFp;
  LocalTensor<float> goFp;
  LocalTensor<float> oaFp;
  LocalTensor<float> tmp;
};

__aicore__ inline void FinalizePhaseB0Block(
    uint32_t d, float invD, GlobalTensor<float> &doOutGm, PhaseB0Buffers &ub) {
  constexpr uint32_t R = 32U;
  const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
  const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  (void)invD;
  (void)wMul;
  (void)foldP;
  auto &wNormFp = ub.wNormFp;
  auto &dwAcc = ub.dwAcc;
  auto &cVec = ub.cVec;
  auto &rstdBrcb = ub.rstdBrcb;
  auto &cBrcb = ub.cBrcb;
  auto &doBf = ub.doBf;
  auto &doFp = ub.doFp;
  auto &oaFp = ub.oaFp;
  auto &tmp = ub.tmp;
  (void)wNormFp; (void)dwAcc; (void)cVec;

  // dw_norm += sum_r(do_hat * o_norm) using cached oaFp = o_norm
  Mul(tmp, doFp, oaFp, R * d);
  PipeBarrier<PIPE_V>();
  Mul(doFp, doFp, wNormFp, 64, R, wMul);
  Mul(doFp[64], doFp[64], wNormFp[64], 64, R, wMul);
  for (uint32_t st = 16U; st >= 1U; st >>= 1) {
    Add(tmp, tmp, tmp[st * d], st * d);
    PipeBarrier<PIPE_V>();
  }
  Add(dwAcc, dwAcc, tmp, d);
  PipeBarrier<PIPE_V>();

  // d_o_attn = (dw_do - mean_d(dw_do * o_norm) * o_norm) * rstd
  Mul(tmp, doFp, oaFp, R * d);
  PipeBarrier<PIPE_V>();
  Add(tmp, tmp, tmp[64], 64, R, foldP);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(cVec, tmp, 64, static_cast<int32_t>(R), 1, 1, 16);
  PipeBarrier<PIPE_V>();
  Muls(cVec, cVec, invD, R);
  PipeBarrier<PIPE_V>();
  Brcb(cBrcb, cVec, static_cast<uint8_t>(R / 8U), {1, 8});
  PipeBarrier<PIPE_V>();

  Mul(tmp, oaFp, cBrcb, 64, R, scaleP);
  Mul(tmp[64], oaFp[64], cBrcb, 64, R, scaleP);
  PipeBarrier<PIPE_V>();
  Sub(doFp, doFp, tmp, R * d);
  PipeBarrier<PIPE_V>();
  Mul(doFp, doFp, rstdBrcb, 64, R, scaleP);
  Mul(doFp[64], doFp[64], rstdBrcb, 64, R, scaleP);
  PipeBarrier<PIPE_V>();
  Cast(doBf, doFp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_V>();
  Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_ALL>();
  DataCopy(doOutGm, doFp, R * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunPhaseB0Block(
    uint32_t blk, uint32_t S, uint32_t d, uint32_t C, uint32_t numChunks, uint32_t D, float invD,
    const DataCopyParams &strP, const DataCopyParams &outP,
    __gm__ bfloat16_t *doNormAll, __gm__ bfloat16_t *gOutAll, __gm__ bfloat16_t *dgOutAll,
    __gm__ bfloat16_t *oAttnAll, __gm__ float *oRstdAll, __gm__ float *dOAll,
    PhaseB0Buffers &ub) {
  constexpr uint32_t R = 32U;
  const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
  const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  auto &wNormFp = ub.wNormFp;
  auto &rstdVec = ub.rstdVec;
  auto &rstdBrcb = ub.rstdBrcb;
  auto &doBf = ub.doBf;
  auto &goBf = ub.goBf;
  auto &oaBf = ub.oaBf;
  auto &doFp = ub.doFp;
  auto &goFp = ub.goFp;
  auto &oaFp = ub.oaFp;
  auto &tmp = ub.tmp;
  const uint32_t half = blk & 1U;
  const uint32_t hcIdx = blk >> 1;
  const uint32_t h = hcIdx / numChunks;
  const uint32_t c = hcIdx % numChunks;
  const uint64_t rAbs = static_cast<uint64_t>(c) * C + half * R;
  const uint64_t rowOff = rAbs * D + static_cast<uint64_t>(h) * d;
  const uint64_t hcOff = (static_cast<uint64_t>(hcIdx) * C + half * R) * d;

  GlobalTensor<bfloat16_t> doGm, goGm, oaGm, dgoGm;
  GlobalTensor<float> rsGm, doOutGm;
  doGm.SetGlobalBuffer(doNormAll + rowOff, static_cast<uint64_t>(R) * D);
  goGm.SetGlobalBuffer(gOutAll + rowOff, static_cast<uint64_t>(R) * D);
  dgoGm.SetGlobalBuffer(dgOutAll + rowOff, static_cast<uint64_t>(R) * D);
  oaGm.SetGlobalBuffer(oAttnAll + hcOff, R * d);
  doOutGm.SetGlobalBuffer(dOAll + hcOff, R * d);
  rsGm.SetGlobalBuffer(oRstdAll + static_cast<uint64_t>(h) * S + rAbs, R);

  DataCopy(doBf, doGm, strP);
  DataCopy(goBf, goGm, strP);
  DataCopy(oaBf, oaGm, R * d);
  DataCopy(rstdVec, rsGm, R);
  PipeBarrier<PIPE_ALL>();

  Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
  Cast(goFp, goBf, RoundMode::CAST_NONE, R * d);
  Cast(oaFp, oaBf, RoundMode::CAST_NONE, R * d);
  Brcb(rstdBrcb, rstdVec, static_cast<uint8_t>(R / 8U), {1, 8});
  PipeBarrier<PIPE_V>();

  // Compute o_norm = oaFp * rstd ONCE in-place into oaFp, while computing sigmoid(goFp) via Reciprocal
  Mul(oaFp, oaFp, rstdBrcb, 64, R, scaleP);
  Mul(oaFp[64], oaFp[64], rstdBrcb, 64, R, scaleP);
  Muls(goFp, goFp, -1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Mins(goFp, goFp, 80.0f, R * d);
  Mul(tmp, oaFp, wNormFp, 64, R, wMul);
  Mul(tmp[64], oaFp[64], wNormFp[64], 64, R, wMul);
  PipeBarrier<PIPE_V>();
  Maxs(goFp, goFp, -80.0f, R * d);
  Cast(oaBf, tmp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_V>();
  Exp(goFp, goFp, R * d);
  Cast(tmp, oaBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();
  Adds(goFp, goFp, 1.0f, R * d);
  Mul(tmp, tmp, doFp, R * d);
  PipeBarrier<PIPE_V>();
  Cast(oaBf, tmp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_V>();
  Duplicate(tmp, 1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Div(goFp, tmp, goFp, R * d);
  PipeBarrier<PIPE_V>();
  Cast(goBf, goFp, RoundMode::CAST_RINT, R * d);
  Cast(tmp, oaBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();
  Cast(goFp, goBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();

  // Multiply backward -> BF16 d_sigmoid and BF16 d_rmsnorm
  Mul(tmp, tmp, goFp, R * d);
  Mul(doFp, doFp, goFp, R * d);
  PipeBarrier<PIPE_V>();
  Cast(doBf, doFp, RoundMode::CAST_RINT, R * d);
  Muls(goFp, goFp, -1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
  Adds(goFp, goFp, 1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, goFp, R * d);
  PipeBarrier<PIPE_V>();
  Cast(goBf, tmp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_ALL>();

  // Fire dgoGm MTE3 store and overlap with dw_norm + RMSNorm_bwd (goBf unused until next blk!)
  DataCopy(dgoGm, goBf, outP);
  FinalizePhaseB0Block(d, invD, doOutGm, ub);
}

__aicore__ inline void RunPhaseB0RmsNormBwd(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t D = H * d;
    constexpr uint32_t R = 32U;
    const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(d));
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    __gm__ bfloat16_t *doNormAll = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DO_NORMED]);
    __gm__ bfloat16_t *gOutAll   = reinterpret_cast<__gm__ bfloat16_t *>(io[B_G_OUT]);
    __gm__ bfloat16_t *dgOutAll  = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DG_OUT]);
    __gm__ bfloat16_t *oAttnAll  = reinterpret_cast<__gm__ bfloat16_t *>(io[B_BWD_CACHE] + cacheL.oAttnOff);
    __gm__ float *oRstdAll       = reinterpret_cast<__gm__ float *>(io[B_BWD_CACHE] + cacheL.oRstdOff);
    __gm__ float *dOAll          = reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsDOOff);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uWNorm    = 0;
    const uint32_t uDwAcc    = uWNorm + d * 4U;
    const uint32_t uRstd     = uDwAcc + d * 4U;
    const uint32_t uCVec     = uRstd + 128U;
    const uint32_t uRstdBrcb = uCVec + 128U;       // 32*8*4 = 1024 B (kept live -> single Brcb!)
    const uint32_t uCBrcb    = uRstdBrcb + 1024U;  // 32*8*4 = 1024 B
    const uint32_t uDoBf     = 3584U;
    const uint32_t uGoBf     = uDoBf + R * d * 2U;
    const uint32_t uOaBf     = uGoBf + R * d * 2U;
    const uint32_t uDoFp     = uOaBf + R * d * 2U;
    const uint32_t uGoFp     = uDoFp + R * d * 4U + 256U;
    const uint32_t uOaFp     = uGoFp + R * d * 4U + 512U;
    const uint32_t uTmp      = uOaFp + R * d * 4U + 256U;
    pipe.InitBuffer(buf, uTmp + R * d * 4U + 64U);

    LocalTensor<float> wNormFp   = buf.GetWithOffset<float>(d, uWNorm);
    LocalTensor<float> dwAcc     = buf.GetWithOffset<float>(d, uDwAcc);
    LocalTensor<float> rstdVec   = buf.GetWithOffset<float>(R, uRstd);
    LocalTensor<float> cVec      = buf.GetWithOffset<float>(R, uCVec);
    LocalTensor<float> rstdBrcb  = buf.GetWithOffset<float>(R * 8U, uRstdBrcb);
    LocalTensor<float> cBrcb     = buf.GetWithOffset<float>(R * 8U, uCBrcb);
    LocalTensor<bfloat16_t> doBf = buf.GetWithOffset<bfloat16_t>(R * d, uDoBf);
    LocalTensor<bfloat16_t> goBf = buf.GetWithOffset<bfloat16_t>(R * d, uGoBf);
    LocalTensor<bfloat16_t> oaBf = buf.GetWithOffset<bfloat16_t>(R * d, uOaBf);
    LocalTensor<float> doFp      = buf.GetWithOffset<float>(R * d, uDoFp);
    LocalTensor<float> goFp      = buf.GetWithOffset<float>(R * d, uGoFp);
    LocalTensor<float> oaFp      = buf.GetWithOffset<float>(R * d, uOaFp);
    LocalTensor<float> tmp       = buf.GetWithOffset<float>(R * d, uTmp);

    {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_O_NORM_W]), d);
      DataCopy(doBf, wGm, d);
      Duplicate(dwAcc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      Cast(wNormFp, doBf, RoundMode::CAST_NONE, d);
      PipeBarrier<PIPE_V>();
    }

    const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
    const uint16_t stride = static_cast<uint16_t>(((D - d) * 2U) / 32U);
    const uint32_t totalBlks = H * numChunks * 2U;
    const DataCopyParams strP{R, blockLen, stride, 0};
    const DataCopyParams outP{R, blockLen, 0, stride};

    PhaseB0Buffers ub{wNormFp, dwAcc, rstdVec, cVec, rstdBrcb, cBrcb,
                      doBf, goBf, oaBf, doFp, goFp, oaFp, tmp};
    for (uint32_t blk = wid; blk < totalBlks; blk += numAiv) {
      RunPhaseB0Block(blk, S, d, C, numChunks, D, invD, strP, outP,
                      doNormAll, gOutAll, dgOutAll, oAttnAll, oRstdAll, dOAll, ub);
    }

    GlobalTensor<float> pnGm;
    pnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialNormOff) + wid * d, d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(pnGm, dwAcc, d);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_NORM_H

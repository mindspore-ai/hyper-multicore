// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_CONV_H
#define HYPER_MEGA_KDA_BWD_CONV_H

#include "bwd_common.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// Phase B3 (AIV): SiLU_bwd + Reverse 3-Token Halo + ShortConv1d_bwd + Epilogue Reductions
// ---------------------------------------------------------------------------
__aicore__ inline void GatherConvTaps(LocalTensor<float> dest, LocalTensor<float> source,
                                      LocalTensor<float> scratch, uint32_t cols) {
  auto indices = scratch.ReinterpretCast<int32_t>();
  auto offsets = scratch.ReinterpretCast<uint32_t>();
  CreateVecIndex(indices, int32_t{0}, cols);
  PipeBarrier<PIPE_V>();
  ShiftLeft(offsets, offsets, uint32_t{4}, cols);
  PipeBarrier<PIPE_V>();
  for (uint32_t tap = 0; tap < 4U; ++tap) {
    Gather(dest[tap * cols], source, offsets, tap * sizeof(float), cols);
  }
}

__aicore__ inline void ComputeConvSiluBwdTileFp(
    LocalTensor<float> xFp, LocalTensor<float> w4,
    LocalTensor<float> uFp, LocalTensor<float> sFp, LocalTensor<float> tmp,
    LocalTensor<bfloat16_t> duCur,
    __gm__ bfloat16_t *dSiluBase, uint64_t bStart, uint32_t curT, uint32_t cOff,
    uint32_t D, uint32_t cols, uint16_t blockLen, uint16_t rowStride, BinaryRepeatParams wMul,
    bool hasVarlen = false, LocalTensor<uint32_t> *tokMetaPtr = nullptr) {
  for (uint32_t c0 = 0; c0 < cols; c0 += 64U) {
    Mul(uFp[c0], xFp[c0], w4[c0], 64, static_cast<uint8_t>(curT), wMul);
  }
  PipeBarrier<PIPE_V>();
  for (uint32_t tau = 1U; tau < 4U; ++tau) {
    for (uint32_t c0 = 0; c0 < cols; c0 += 64U) {
      MulAddDst(uFp[c0], xFp[tau * cols + c0], w4[tau * cols + c0], 64, static_cast<uint8_t>(curT), wMul);
    }
    PipeBarrier<PIPE_V>();
  }
  if (hasVarlen && tokMetaPtr != nullptr) {
    for (uint32_t r = 0; r < curT; ++r) {
      const uint32_t fv = tokMetaPtr->GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
      if (fv < 3U) {
        const uint32_t firstTap = 3U - fv;
        Mul(uFp[r * cols], xFp[(r + firstTap) * cols], w4[firstTap * cols], cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t tap = firstTap + 1U; tap < 4U; ++tap) {
          MulAddDst(uFp[r * cols], xFp[(r + tap) * cols], w4[tap * cols], cols);
          PipeBarrier<PIPE_V>();
        }
      }
    }
  }

  // Recompute the SiLU derivative from the FP32 convolution.
  PipeBarrier<PIPE_ALL>();

  // Load dSilu into duCur while computing silu derivative on V!
  GlobalTensor<bfloat16_t> dsGm;
  dsGm.SetGlobalBuffer(dSiluBase + bStart * D + cOff, static_cast<uint64_t>(curT) * D);
  DataCopyParams inP{static_cast<uint16_t>(curT), blockLen, rowStride, 0};
  DataCopy(duCur, dsGm, inP);

  Muls(sFp, uFp, -1.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Mins(sFp, sFp, 80.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Maxs(sFp, sFp, -80.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Exp(sFp, sFp, curT * cols);
  PipeBarrier<PIPE_V>();
  Adds(sFp, sFp, 1.0f, curT * cols);
  Duplicate(tmp, 1.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Div(sFp, tmp, sFp, curT * cols);
  PipeBarrier<PIPE_V>();

  Muls(tmp, sFp, -1.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Adds(tmp, tmp, 1.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, uFp, curT * cols);
  PipeBarrier<PIPE_V>();
  Adds(tmp, tmp, 1.0f, curT * cols);
  PipeBarrier<PIPE_V>();
  Mul(sFp, sFp, tmp, curT * cols);
  PipeBarrier<PIPE_ALL>();

  Cast(tmp, duCur, RoundMode::CAST_NONE, curT * cols);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, sFp, curT * cols);
  PipeBarrier<PIPE_V>();
  Cast(duCur, tmp, RoundMode::CAST_RINT, curT * cols);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void EmitConvDxTileFp(
    LocalTensor<bfloat16_t> duPad, LocalTensor<float> duFp, LocalTensor<float> w4,
    LocalTensor<float> acc, LocalTensor<bfloat16_t> outBf,
    __gm__ bfloat16_t *dxBase, uint64_t bStart, uint32_t curT, uint32_t cOff,
    uint32_t D, uint32_t cols, uint16_t blockLen, uint16_t rowStride, BinaryRepeatParams wMul,
    bool hasVarlen = false, LocalTensor<uint32_t> *tokMetaPtr = nullptr) {
  // Single Cast of (curT+3) rows instead of 4 * curT casts, plus MulAddDst!
  Cast(duFp, duPad, RoundMode::CAST_NONE, (curT + 3U) * cols);
  PipeBarrier<PIPE_V>();
  for (uint32_t c0 = 0; c0 < cols; c0 += 64U) {
    Mul(acc[c0], duFp[c0], w4[3U * cols + c0], 64, static_cast<uint8_t>(curT), wMul);
  }
  PipeBarrier<PIPE_V>();
  for (uint32_t tau = 1U; tau < 4U; ++tau) {
    const uint32_t wIdx = 3U - tau;
    for (uint32_t c0 = 0; c0 < cols; c0 += 64U) {
      MulAddDst(acc[c0], duFp[tau * cols + c0], w4[wIdx * cols + c0], 64, static_cast<uint8_t>(curT), wMul);
    }
    PipeBarrier<PIPE_V>();
  }
  if (hasVarlen && tokMetaPtr != nullptr) {
    for (uint32_t r = 0; r < curT; ++r) {
      const uint32_t bv = (tokMetaPtr->GetValue(r) >> MegaKdaVarlen::TOK_BWD_VALID_SHIFT) &
                          MegaKdaVarlen::TOK_BWD_VALID_MASK;
      if (bv < 3U) {
        Mul(acc[r * cols], duFp[r * cols], w4[3U * cols], cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t tau = 1U; tau <= bv; ++tau) {
          MulAddDst(acc[r * cols], duFp[(r + tau) * cols], w4[(3U - tau) * cols], cols);
          PipeBarrier<PIPE_V>();
        }
      }
    }
  }
  Cast(outBf, acc, RoundMode::CAST_RINT, curT * cols);
  PipeBarrier<PIPE_ALL>();
  GlobalTensor<bfloat16_t> dxGm;
  dxGm.SetGlobalBuffer(dxBase + bStart * D + cOff, static_cast<uint64_t>(curT) * D);
  DataCopyParams outP{static_cast<uint16_t>(curT), blockLen, 0, rowStride};
  DataCopy(dxGm, outBf, outP);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline GM_ADDR SelectConvBranch(uint32_t which, GM_ADDR q, GM_ADDR k, GM_ADDR v) {
  return which == 0U ? q : (which == 1U ? k : v);
}

__aicore__ inline void RunB3HaloRange(uint32_t g4, uint32_t whichBegin, uint32_t whichEnd,
                                      uint32_t cols, uint32_t S, uint32_t D,
                                      GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
                                      GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  // Scalar branch dispatch (no dynamic-indexed stack arrays!)
  const uint32_t cOff = g4 * cols;
  const uint16_t blockLen = static_cast<uint16_t>((cols * 2U) / 32U);
  const uint16_t rowStride = static_cast<uint16_t>(((D - cols) * 2U) / 32U);
  const uint8_t fpRowBlk = static_cast<uint8_t>((cols * 4U) / 32U);
  BinaryRepeatParams wMul{1, 1, 1, fpRowBlk, fpRowBlk, 0};

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uXFp  = 0;
  const uint32_t uW4   = uXFp + 6U * cols * 4U;
  const uint32_t uU    = uW4 + 4U * cols * 4U;
  const uint32_t uS    = uU + 4U * cols * 4U;
  const uint32_t uTmp  = uS + 4U * cols * 4U;
  const uint32_t uOut  = uTmp + 4U * cols * 4U;
  const uint32_t uHMeta = uOut + 6U * cols * 2U + 32U;
  pipe.InitBuffer(buf, uHMeta + 32U + 64U);

  LocalTensor<float> xFp        = buf.GetWithOffset<float>(6U * cols, uXFp);
  LocalTensor<float> w4         = buf.GetWithOffset<float>(4U * cols, uW4);
  LocalTensor<float> uFp        = buf.GetWithOffset<float>(4U * cols, uU);
  LocalTensor<float> sFp        = buf.GetWithOffset<float>(4U * cols, uS);
  LocalTensor<float> tmp        = buf.GetWithOffset<float>(4U * cols, uTmp);
  LocalTensor<bfloat16_t> outBf = buf.GetWithOffset<bfloat16_t>(6U * cols, uOut);
  LocalTensor<uint32_t> hMeta   = buf.GetWithOffset<uint32_t>(8U, uHMeta);
  if (t->hasVarlen != 0U) {
    GlobalTensor<uint32_t> tmGm;
    tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]), 8U);
    DataCopy(hMeta, tmGm, 8U);
    PipeBarrier<PIPE_ALL>();
  }

  for (uint32_t which = whichBegin; which < whichEnd; ++which) {
    GM_ADDR inAddr = SelectConvBranch(which, io[B_Q_IN], io[B_K_IN], io[B_V_IN]);
    GM_ADDR wConvAddr = SelectConvBranch(which, io[B_WCONV_Q], io[B_WCONV_K], io[B_WCONV_V]);
    {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wConvAddr) +
                              static_cast<uint64_t>(cOff) * 4U, cols * 4U);
      DataCopy(outBf, wGm, cols * 4U);
      PipeBarrier<PIPE_ALL>();
      Cast(tmp, outBf, RoundMode::CAST_NONE, cols * 4U);
      GatherConvTaps(w4, tmp, uFp, cols);
      PipeBarrier<PIPE_ALL>();
    }
    __gm__ bfloat16_t *xBase = reinterpret_cast<__gm__ bfloat16_t *>(inAddr);
    __gm__ bfloat16_t *fwdHaloBase =
        reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.haloQkvOff) + static_cast<uint64_t>(which) * 3ULL * D;
    __gm__ bfloat16_t *dSiluBase =
        reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) + static_cast<uint64_t>(which) * S * D;
    __gm__ bfloat16_t *sendHaloBase =
        reinterpret_cast<__gm__ bfloat16_t *>(io[B_SEND_BUF] + t->sendHaloOff) +
        static_cast<uint64_t>(which) * 3ULL * D;

    GlobalTensor<bfloat16_t> hGm, xGm;
    hGm.SetGlobalBuffer(fwdHaloBase + cOff, 3ULL * D);
    xGm.SetGlobalBuffer(xBase + cOff, 3ULL * D);
    DataCopyParams cp3{3, blockLen, rowStride, 0};
    DataCopy(outBf, hGm, cp3);
    DataCopy(outBf[3U * cols], xGm, cp3);
    PipeBarrier<PIPE_ALL>();
    Cast(xFp, outBf, RoundMode::CAST_NONE, 6U * cols);
    PipeBarrier<PIPE_V>();

    ComputeConvSiluBwdTileFp(xFp, w4, uFp, sFp, tmp, outBf, dSiluBase, 0ULL, 3U, cOff, D, cols, blockLen, rowStride,
        wMul,
                             t->hasVarlen != 0U, &hMeta);
    if (t->hasVarlen != 0U) {
      Duplicate(tmp, 0.0f, cols);
      PipeBarrier<PIPE_V>();
      for (uint32_t r = 0; r < 3U; ++r) {
        if ((hMeta.GetValue(r) & MegaKdaVarlen::TOK_REV_HALO_VALID) == 0U) {
          Cast(outBf[r * cols], tmp, RoundMode::CAST_RINT, cols);
        }
      }
      PipeBarrier<PIPE_ALL>();
    }

    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> shGm;
    shGm.SetGlobalBuffer(sendHaloBase + cOff, 3ULL * D);
    DataCopyParams out3{3, blockLen, 0, rowStride};
    DataCopy(shGm, outBf, out3);
    PipeBarrier<PIPE_ALL>();
  }
  pipe.Destroy();
}

struct B3ConvUb {
  LocalTensor<float> xFp;
  LocalTensor<bfloat16_t> duBuf0;
  LocalTensor<bfloat16_t> duBuf1;
  LocalTensor<float> w4;
  LocalTensor<float> dwAcc;
  LocalTensor<float> uFp;
  LocalTensor<float> sFp;
  LocalTensor<float> tmp;
  LocalTensor<uint32_t> metaBuf0;
  LocalTensor<uint32_t> metaBuf1;
  LocalTensor<bfloat16_t> xPadBf;
  LocalTensor<bfloat16_t> outBf;
};

__aicore__ inline void RunB3ConvLoadXTile(
    uint32_t bStart, uint32_t curT, uint32_t curSlot, uint32_t cOff, uint32_t cols, uint32_t D,
    uint32_t cp, uint32_t rank, uint16_t blockLen, uint16_t rowStride,
    __gm__ bfloat16_t *xBase, __gm__ bfloat16_t *fwdHaloBase,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  auto &xFp = ub.xFp;
  auto &xPadBf = ub.xPadBf;
  // 1. Load xPadBf[0..curT+2] ONCE and Cast ONCE into xFp!
  if (bStart >= 3U) {
    GlobalTensor<bfloat16_t> xGm;
    xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(bStart - 3U) * D + cOff,
                        static_cast<uint64_t>(curT + 3U) * D);
    DataCopyParams cpX{static_cast<uint16_t>(curT + 3U), blockLen, rowStride, 0};
    DataCopy(xPadBf, xGm, cpX);
    PipeBarrier<PIPE_ALL>();
    Cast(xFp, xPadBf, RoundMode::CAST_NONE, (curT + 3U) * cols);
  } else {
    const uint32_t padZ = 3U - bStart;
    if (rank > 0U && cp > 1U) {
      GlobalTensor<bfloat16_t> hGm;
      hGm.SetGlobalBuffer(fwdHaloBase + static_cast<uint64_t>(bStart) * D + cOff,
                          static_cast<uint64_t>(padZ) * D);
      DataCopyParams cpH{static_cast<uint16_t>(padZ), blockLen, rowStride, 0};
      DataCopy(xPadBf, hGm, cpH);
    }
    GlobalTensor<bfloat16_t> xGm;
    xGm.SetGlobalBuffer(xBase + cOff, static_cast<uint64_t>(bStart + curT) * D);
    DataCopyParams cpX{static_cast<uint16_t>(bStart + curT), blockLen, rowStride, 0};
    DataCopy(xPadBf[padZ * cols], xGm, cpX);
    PipeBarrier<PIPE_ALL>();
    if (rank > 0U && cp > 1U) {
      Cast(xFp, xPadBf, RoundMode::CAST_NONE, (curT + 3U) * cols);
    } else {
      Duplicate(xFp, 0.0f, padZ * cols);
      Cast(xFp[padZ * cols], xPadBf[padZ * cols], RoundMode::CAST_NONE, (bStart + curT) * cols);
    }
  }
  PipeBarrier<PIPE_V>();

  if (t->hasVarlen != 0U) {
    const uint32_t mLoad = (curT + 7U) & ~7U;
    GlobalTensor<uint32_t> tmGm;
    tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + bStart, mLoad);
    DataCopy((curSlot == 0U) ? ub.metaBuf0 : ub.metaBuf1, tmGm, mLoad);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunB3ConvLastTile(
    uint32_t prevSlot, uint32_t prevStart, uint32_t prevT, uint32_t rEnd, uint32_t cOff,
    uint32_t cols, uint32_t S, uint32_t D, uint32_t cp, uint32_t rank, int32_t gen,
    uint16_t blockLen, uint16_t rowStride, const BinaryRepeatParams &wMul,
    bool *haloWaitedPtr, __gm__ bfloat16_t *xBase, __gm__ bfloat16_t *dxBase,
    __gm__ bfloat16_t *dSiluBase, __gm__ bfloat16_t *revHaloBase,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  (void)gen; (void)haloWaitedPtr;
  // 5. Emit dx for the LAST tile [prevStart .. rEnd-1]
  auto &duPrev = (prevSlot == 0U) ? ub.duBuf0 : ub.duBuf1;
  auto &duTmp  = (prevSlot == 0U) ? ub.duBuf1 : ub.duBuf0;
  auto &metaPrev = (prevSlot == 0U) ? ub.metaBuf0 : ub.metaBuf1;
  auto &metaTmp  = (prevSlot == 0U) ? ub.metaBuf1 : ub.metaBuf0;
  if (rEnd < S) {
    GlobalTensor<bfloat16_t> xGm;
    xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(rEnd - 3U) * D + cOff, 6ULL * D);
    DataCopyParams cp6{6, blockLen, rowStride, 0};
    DataCopy(ub.xPadBf, xGm, cp6);
    PipeBarrier<PIPE_ALL>();
    Cast(ub.xFp, ub.xPadBf, RoundMode::CAST_NONE, 6U * cols);
    PipeBarrier<PIPE_V>();
    if (t->hasVarlen != 0U) {
      GlobalTensor<uint32_t> tmGm;
      tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + rEnd, 8U);
      DataCopy(metaTmp, tmGm, 8U);
      PipeBarrier<PIPE_ALL>();
    }
    ComputeConvSiluBwdTileFp(ub.xFp, ub.w4, ub.uFp, ub.sFp, ub.tmp, duTmp, dSiluBase,
                             static_cast<uint64_t>(rEnd), 3U, cOff, D, cols, blockLen, rowStride, wMul,
                             t->hasVarlen != 0U, &metaTmp);
    PipeBarrier<PIPE_ALL>();
    DataCopy(duPrev[prevT * cols], duTmp, 3U * cols);
    PipeBarrier<PIPE_ALL>();
  } else if (rank + 1U < cp && cp > 1U) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    if (!(*haloWaitedPtr)) {
      hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(io[B_EVENT]), hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
      *haloWaitedPtr = true;
    }
#endif
    GlobalTensor<bfloat16_t> rhGm;
    rhGm.SetGlobalBuffer(revHaloBase + cOff, 3ULL * D);
    DataCopyParams cpH{3, blockLen, rowStride, 0};
    DataCopy(duPrev[prevT * cols], rhGm, cpH);
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(ub.tmp, 0.0f, 3U * cols);
    PipeBarrier<PIPE_V>();
    Cast(duPrev[prevT * cols], ub.tmp, RoundMode::CAST_RINT, 3U * cols);
    PipeBarrier<PIPE_ALL>();
  }
  EmitConvDxTileFp(duPrev, ub.xFp, ub.w4, ub.uFp, ub.outBf, dxBase,
                   static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                   t->hasVarlen != 0U, &metaPrev);
}

__aicore__ inline void StoreB3PartialWConv(uint32_t which, uint32_t sIdx, uint32_t cOff,
                                           uint32_t cols, uint32_t hTile, uint32_t D, bool directOut,
                                           GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  auto &dwAcc = ub.dwAcc;
  auto &uFp = ub.uFp;
  auto &tmp = ub.tmp;
  auto &outBf = ub.outBf;
  // Transpose dwAcc [4, cols] -> tmp [cols, 4] and store directly to io[B_DW_CONV] if single-slice
  auto indices = uFp.ReinterpretCast<int32_t>();
  auto channels = uFp.ReinterpretCast<uint32_t>();
  auto taps = outBf.ReinterpretCast<uint32_t>();
  CreateVecIndex(indices, int32_t{0}, cols * 4U);
  PipeBarrier<PIPE_V>();
  ShiftLeft(taps, channels, uint32_t{30}, cols * 4U);
  PipeBarrier<PIPE_V>();
  ShiftRight(taps, taps, uint32_t{30}, cols * 4U);
  ShiftRight(channels, channels, uint32_t{2}, cols * 4U);
  PipeBarrier<PIPE_V>();
  ShiftLeft(taps, taps, hTile == 4U ? 11U : (hTile == 2U ? 10U : 9U), cols * 4U);
  ShiftLeft(channels, channels, uint32_t{2}, cols * 4U);
  PipeBarrier<PIPE_V>();
  Add(indices, indices, taps.ReinterpretCast<int32_t>(), cols * 4U);
  PipeBarrier<PIPE_V>();
  Gather(tmp, dwAcc, channels, 0U, cols * 4U);
  PipeBarrier<PIPE_ALL>();
  {
    GlobalTensor<float> pwGm;
    __gm__ float *dstBase = directOut ? reinterpret_cast<__gm__ float *>(io[B_DW_CONV])
                                      : reinterpret_cast<__gm__ float *>(ws + t->wsPartialWConvOff);
    const uint64_t elemOff = directOut
                                 ? (static_cast<uint64_t>(which) * D + cOff) * 4ULL
                                 : ((static_cast<uint64_t>(sIdx) * 3ULL + which) * D + cOff) * 4ULL;
    pwGm.SetGlobalBuffer(dstBase + elemOff, cols * 4U);
    DataCopy(pwGm, tmp, cols * 4U);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void AccumulateConvWeightTile(
    uint32_t cols, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub, LocalTensor<float> &dwAcc, uint32_t curT,
    LocalTensor<bfloat16_t> &duCur, LocalTensor<uint32_t> &metaCur) {
  // 3. Accumulate dwAcc[tau] += sum_t duCur[t] * xFp[t + tau] (dual-tap paired in tmp + sFp to halve V barriers!)
  Cast(ub.uFp, duCur, RoundMode::CAST_NONE, curT * cols);
  PipeBarrier<PIPE_V>();
  for (uint32_t tau = 0; tau < 4U; tau += 2U) {
    Mul(ub.tmp, ub.xFp[tau * cols], ub.uFp, curT * cols);
    Mul(ub.sFp, ub.xFp[(tau + 1U) * cols], ub.uFp, curT * cols);
    PipeBarrier<PIPE_V>();
    if (t->hasVarlen != 0U) {
      for (uint32_t r = 0; r < curT; ++r) {
        const uint32_t fv = metaCur.GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
        if (fv < (3U - tau)) {
          Duplicate(ub.tmp[r * cols], 0.0f, cols);
        }
        if ((tau + 1U) < 3U && fv < (2U - tau)) {
          Duplicate(ub.sFp[r * cols], 0.0f, cols);
        }
      }
      PipeBarrier<PIPE_V>();
    }
    for (uint32_t st = curT >> 1; st >= 1U; st >>= 1) {
      Add(ub.tmp, ub.tmp, ub.tmp[st * cols], st * cols);
      Add(ub.sFp, ub.sFp, ub.sFp[st * cols], st * cols);
      PipeBarrier<PIPE_V>();
    }
    Add(dwAcc[tau * cols], dwAcc[tau * cols], ub.tmp[0], cols);
    Add(dwAcc[(tau + 1U) * cols], dwAcc[(tau + 1U) * cols], ub.sFp[0], cols);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();  // Drain PIPE_V writes to ub.sFp before MTE2/MTE3 reuses aliased xPadBf/outBf
}

__aicore__ inline void RunB3ConvBranch(
    uint32_t which, uint32_t sIdx, uint32_t cOff, uint32_t rStart, uint32_t rEnd,
    uint32_t cols, uint32_t hTile, bool directOut, uint32_t S, uint32_t D, uint32_t cp, uint32_t rank, int32_t gen,
    uint16_t blockLen, uint16_t rowStride, const BinaryRepeatParams &wMul, bool *haloWaited,
    GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  const uint32_t BT = (hTile == 2U) ? 32U : 16U;
  GM_ADDR inAddr = SelectConvBranch(which, io[B_Q_IN], io[B_K_IN], io[B_V_IN]);
  GM_ADDR wConvAddr = SelectConvBranch(which, io[B_WCONV_Q], io[B_WCONV_K], io[B_WCONV_V]);
  GM_ADDR dInAddr = SelectConvBranch(which, io[B_DQ_IN], io[B_DK_IN], io[B_DV_IN]);
  auto &dwAcc = ub.dwAcc;

  Duplicate(dwAcc, 0.0f, 4U * cols);
  PipeBarrier<PIPE_V>();
  if (rStart < rEnd) {
    GlobalTensor<bfloat16_t> wGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wConvAddr) +
                            static_cast<uint64_t>(cOff) * 4U,
                        cols * 4U);
    DataCopy(ub.duBuf0, wGm, cols * 4U);
    PipeBarrier<PIPE_ALL>();
    Cast(ub.tmp, ub.duBuf0, RoundMode::CAST_NONE, cols * 4U);
    GatherConvTaps(ub.w4, ub.tmp, ub.uFp, cols);
    PipeBarrier<PIPE_ALL>();

    __gm__ bfloat16_t *xBase = reinterpret_cast<__gm__ bfloat16_t *>(inAddr);
    __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dInAddr);
    __gm__ bfloat16_t *dSiluBase =
        reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) + static_cast<uint64_t>(which) * S * D;
    __gm__ bfloat16_t *fwdHaloBase =
        reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.haloQkvOff) + static_cast<uint64_t>(which) * 3ULL * D;
    __gm__ bfloat16_t *revHaloBase =
        reinterpret_cast<__gm__ bfloat16_t *>(io[B_RECV_BUF] + t->recvHaloOff) +
        static_cast<uint64_t>(which) * 3ULL * D;

    bool hasPrev = false;
    uint32_t prevSlot = 0U;
    uint32_t prevStart = 0U;
    uint32_t prevT = 0U;
    for (uint32_t bStart = rStart; bStart < rEnd; bStart += BT) {
      const uint32_t curT = (bStart + BT <= rEnd) ? BT : (rEnd - bStart);
      const uint32_t curSlot = hasPrev ? (prevSlot ^ 1U) : 0U;
      RunB3ConvLoadXTile(bStart, curT, curSlot, cOff, cols, D, cp, rank, blockLen, rowStride,
                         xBase, fwdHaloBase, io, t, ub);
      auto &duCur = (curSlot == 0U) ? ub.duBuf0 : ub.duBuf1;
      auto &duPrev = (prevSlot == 0U) ? ub.duBuf0 : ub.duBuf1;
      auto &metaCur = (curSlot == 0U) ? ub.metaBuf0 : ub.metaBuf1;
      auto &metaPrev = (prevSlot == 0U) ? ub.metaBuf0 : ub.metaBuf1;
      // 2. Compute duCur[0..curT-1] using single-cast xFp + MulAddDst!
      ComputeConvSiluBwdTileFp(ub.xFp, ub.w4, ub.uFp, ub.sFp, ub.tmp, duCur, dSiluBase,
                               static_cast<uint64_t>(bStart), curT, cOff, D, cols, blockLen, rowStride, wMul,
                               t->hasVarlen != 0U, &metaCur);

      AccumulateConvWeightTile(cols, t, ub, dwAcc, curT, duCur, metaCur);

      // 4. Emit dx for PREVIOUS tile (ZERO duCur->duPrev full copy; only 3 boundary rows copied!)
      if (hasPrev) {
        DataCopy(duPrev[prevT * cols], duCur, 3U * cols);
        PipeBarrier<PIPE_ALL>();
        EmitConvDxTileFp(duPrev, ub.xFp, ub.w4, ub.uFp, ub.outBf, dxBase,
                         static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                         t->hasVarlen != 0U, &metaPrev);
      }

      hasPrev = true;
      prevSlot = curSlot;
      prevStart = bStart;
      prevT = curT;
    }
    if (hasPrev) {
      RunB3ConvLastTile(prevSlot, prevStart, prevT, rEnd, cOff, cols, S, D, cp, rank, gen,
                        blockLen, rowStride, wMul, haloWaited, xBase, dxBase, dSiluBase, revHaloBase, io, t, ub);
    }
  }
  StoreB3PartialWConv(which, sIdx, cOff, cols, hTile, D, directOut, ws, io, t, ub);
}

__aicore__ inline void RunB3ActiveConvGroups(
    uint32_t wid, uint32_t numAiv, uint32_t hTile, uint32_t numGroups, uint32_t slicesPerGroup,
    bool multiSlice, bool branchParallel, uint32_t cols, int32_t gen, GM_ADDR ws, GM_ADDR bc,
    const MegaKdaCache::Layout &cacheL, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  const uint32_t BT = (hTile == 2U) ? 32U : 16U;
  const uint32_t S = t->seqLocal;
  const uint32_t D = t->numHeads * t->headDim;
  const uint32_t sIdx = multiSlice ? (wid % slicesPerGroup) : 0U;
  const uint32_t rowsPerSlice = (((S + slicesPerGroup - 1U) / slicesPerGroup) + 7U) & ~7U;
  const uint32_t rStart = sIdx * rowsPerSlice;
  const uint32_t rEnd = (rStart + rowsPerSlice <= S) ? (rStart + rowsPerSlice) : S;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uXFp = 0;
  const uint32_t uDu0 = uXFp + (BT + 3U) * cols * 4U;
  const uint32_t uDu1 = uDu0 + (BT + 3U) * cols * 2U + 64U;
  const uint32_t uW4Raw = uDu1 + (BT + 3U) * cols * 2U + 64U;
  const uint32_t uW4 = ((uW4Raw + 255U) & ~511U) + 256U;  // % 512 == 256 (Group 8..15 vs xFp Group 0..7)
  const uint32_t uDwAcc = uW4 + 4U * cols * 4U + 256U;
  const uint32_t uU = uDwAcc + 4U * cols * 4U + 256U;
  const uint32_t uS = uU + BT * cols * 4U + 256U;
  const uint32_t uTmp = uS + BT * cols * 4U + 256U;
  const uint32_t uMeta0 = uTmp + BT * cols * 4U;
  const uint32_t uMeta1 = uMeta0 + BT * 4U;
  pipe.InitBuffer(buf, uMeta1 + BT * 4U + 64U);

  LocalTensor<float> sFp = buf.GetWithOffset<float>(BT * cols, uS);
  B3ConvUb ub{
      buf.GetWithOffset<float>((BT + 3U) * cols, uXFp),
      buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu0),
      buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu1),
      buf.GetWithOffset<float>(4U * cols, uW4),
      buf.GetWithOffset<float>(4U * cols, uDwAcc),
      buf.GetWithOffset<float>(BT * cols, uU),
      sFp,
      buf.GetWithOffset<float>(BT * cols, uTmp),
      buf.GetWithOffset<uint32_t>(BT, uMeta0),
      buf.GetWithOffset<uint32_t>(BT, uMeta1),
      sFp.ReinterpretCast<bfloat16_t>(),
      sFp.ReinterpretCast<bfloat16_t>()};

  const uint16_t blockLen = static_cast<uint16_t>((cols * 2U) / 32U);
  const uint16_t rowStride = static_cast<uint16_t>(((D - cols) * 2U) / 32U);
  const uint8_t fpRowBlk = static_cast<uint8_t>((cols * 4U) / 32U);
  BinaryRepeatParams wMul{1, 1, 1, fpRowBlk, fpRowBlk, 0};
  bool haloWaited = false;
  const bool directOut = (slicesPerGroup == 1U);
  if (branchParallel) {
    const uint32_t totalTasks = 3U * numGroups;
    for (uint32_t task = wid; task < totalTasks; task += numAiv) {
      const uint32_t which = task / numGroups;
      const uint32_t g = task % numGroups;
      RunB3ConvBranch(which, 0U, g * cols, 0U, S, cols, hTile, true, S, D, t->cpSize, t->cpRank, gen,
                      blockLen, rowStride, wMul, &haloWaited, ws, bc, cacheL, io, t, ub);
    }
  } else {
    const uint32_t gStart = multiSlice ? (wid / slicesPerGroup) : wid;
    const uint32_t gStep = multiSlice ? numGroups : numAiv;
    for (uint32_t g4 = gStart; g4 < numGroups; g4 += gStep) {
      for (uint32_t which = 0; which < 3U; ++which) {
        RunB3ConvBranch(which, sIdx, g4 * cols, rStart, rEnd, cols, hTile, directOut, S, D, t->cpSize, t->cpRank, gen,
                        blockLen, rowStride, wMul, &haloWaited, ws, bc, cacheL, io, t, ub);
      }
    }
  }
  pipe.Destroy();
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_CONV_H

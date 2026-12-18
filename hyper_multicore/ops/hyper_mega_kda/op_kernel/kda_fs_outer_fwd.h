/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_FWD_H_
#define HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_FWD_H_

#include <cstdint>
#include "kernel_operator.h"

namespace MulticoreKdaFs {

#ifndef HMC_RUNTIME_CUBE

__aicore__ inline uint32_t FindSegmentStart(const __gm__ int64_t *cuSeqlens, uint32_t seqNum, uint32_t tok) {
  uint32_t lo = 0U;
  uint32_t hi = seqNum;
  while (lo + 1U < hi) {
    const uint32_t mid = (lo + hi) >> 1U;
    if (static_cast<uint32_t>(cuSeqlens[mid]) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint32_t>(cuSeqlens[lo]);
}

// Fast Pure-AIV ShortConv1d (4-tap causal, BT=32) + SiLU + Q/K L2Norm + G/Beta head-major repack.
// - Per-(which, h) stripe assignment minimizes conv weight reloads.
// - Coalesced MTE2 DataCopyPad for BetaRepack eliminates scalar GM reads.
// - Handles dense, arbitrary non-64-aligned varlen (cu_seqlens), and rolling 3-row conv_state.
__aicore__ inline void RunFsShortConvL2NormAndRepackAiv(
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR gInAddr, GM_ADDR betaInAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR convStateInAddr, GM_ADDR finalConvOutAddr,
    GM_ADDR qNormOutAddr, GM_ADDR kNormOutAddr, GM_ADDR vConvOutAddr,
    GM_ADDR gHmOutAddr, GM_ADDR betaHmOutAddr,
    GM_ADDR qRstdOutAddr, GM_ADDR kRstdOutAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasConvState, bool storeFinalConv, float qkEps,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  constexpr uint32_t WIN = BT + 3U;  // 35 rows
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t tokStride32B = static_cast<uint16_t>(((totalHeads - 1U) * D * sizeof(bfloat16_t)) / 32U);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // UB layout (total ~92 KiB, well within 192 KiB UB):
  const uint32_t uWrawBf  = 0U;                  // 512 * 2B = 1024B
  const uint32_t uWrawFp  = uWrawBf  + 1024U;    // 512 * 4B = 2048B
  const uint32_t uWTapFp  = uWrawFp  + 2048U;    // 4 * 128 * 4B = 2048B
  const uint32_t uGatherO = uWTapFp  + 2048U;    // 128 * 4B = 512B
  const uint32_t uInBf    = uGatherO + 512U;     // 35 * 128 * 2B = 8960B -> align 9216B
  const uint32_t uInFp    = uInBf    + 9216U;    // 35 * 128 * 4B = 17920B -> align 18432B
  const uint32_t uAcc     = uInFp    + 18432U;   // 32 * 128 * 4B = 16384B
  const uint32_t uTmp     = uAcc     + 16384U;   // 32 * 128 * 4B = 16384B
  const uint32_t uOutBf   = uTmp     + 16384U;   // 32 * 128 * 2B = 8192B
  const uint32_t uNormVec = uOutBf   + 8192U;    // 32 * 4B = 128B
  const uint32_t uNormBr  = uNormVec + 128U;     // 32 * 8 * 4B = 1024B
  pipe.InitBuffer(buf, uNormBr + 1024U + 512U);

  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(512U, uWrawBf);
  auto wRawFp   = buf.GetWithOffset<float>(512U, uWrawFp);
  auto wTapFp   = buf.GetWithOffset<float>(512U, uWTapFp);
  auto gatherOf = buf.GetWithOffset<uint32_t>(128U, uGatherO);
  auto inBf     = buf.GetWithOffset<bfloat16_t>(WIN * D, uInBf);
  auto inFp     = buf.GetWithOffset<float>(WIN * D, uInFp);
  auto acc      = buf.GetWithOffset<float>(BT * D, uAcc);
  auto tmp      = buf.GetWithOffset<float>(BT * D, uTmp);
  auto outBf    = buf.GetWithOffset<bfloat16_t>(BT * D, uOutBf);
  auto normVec  = buf.GetWithOffset<float>(32U, uNormVec);
  auto normBrcb = buf.GetWithOffset<float>(BT * 8U, uNormBr);

  for (uint32_t i = 0U; i < D; ++i) {
    gatherOf.SetValue(i, i * 4U * sizeof(float));
  }
  PipeBarrier<PIPE_ALL>();

  const __gm__ int64_t *cuGm = isVarLen ? reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr) : nullptr;
  GM_ADDR srcAddrs[3] = {qInAddr, kInAddr, vInAddr};
  GM_ADDR wAddrs[3]   = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR dstAddrs[3] = {qNormOutAddr, kNormOutAddr, vConvOutAddr};
  GM_ADDR rstdAddrs[3] = {qRstdOutAddr, kRstdOutAddr, nullptr};

  // --- Pass A: ShortConv1d + SiLU + Q/K L2Norm ---
  // Partition contiguous (which, h, rowChunk) ranges so each worker loads conv weights minimally.
  const uint32_t numRowBlocks = (S + BT - 1U) / BT;
  const uint32_t totalConvTasks = 3U * headCount * numRowBlocks;
  const uint32_t basePerW = totalConvTasks / logicalWorkers;
  const uint32_t remW = totalConvTasks % logicalWorkers;
  const uint32_t taskBegin = logicalWorker * basePerW + (logicalWorker < remW ? logicalWorker : remW);
  const uint32_t taskEnd = taskBegin + basePerW + (logicalWorker < remW ? 1U : 0U);

  uint32_t cachedWhich = 3U;
  uint32_t cachedH = 0xFFFFFFFFU;

  for (uint32_t task = taskBegin; task < taskEnd; ++task) {
    const uint32_t rb = task % numRowBlocks;
    const uint32_t tmpIdx = task / numRowBlocks;
    const uint32_t hLocal = tmpIdx % headCount;
    const uint32_t which = tmpIdx / headCount;
    const uint32_t h = headOffset + hLocal;
    const uint32_t rStart = rb * BT;
    const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;

    if (which != cachedWhich || h != cachedH) {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) +
                          static_cast<uint64_t>(h) * D * 4ULL, D * 4U);
      DataCopy(wRawBf, wGm, D * 4U);
      PipeBarrier<PIPE_ALL>();
      Cast(wRawFp, wRawBf, RoundMode::CAST_NONE, D * 4U);
      PipeBarrier<PIPE_V>();
      for (uint32_t tap = 0U; tap < 4U; ++tap) {
        Gather(wTapFp[tap * D], wRawFp, gatherOf, tap * sizeof(float), D);
      }
      PipeBarrier<PIPE_V>();
      cachedWhich = which;
      cachedH = h;
    }

    __gm__ bfloat16_t *srcBase = reinterpret_cast<__gm__ bfloat16_t *>(srcAddrs[which]);
    if (rStart >= 3U) {
      GlobalTensor<bfloat16_t> sGm;
      sGm.SetGlobalBuffer(
          srcBase + static_cast<uint64_t>(rStart - 3U) * totalHeads * D + static_cast<uint64_t>(h) * D,
          static_cast<uint64_t>(curT + 3U) * totalHeads * D);
      DataCopyParams p{static_cast<uint16_t>(curT + 3U), rowBlocks32B, tokStride32B, 0};
      DataCopy(inBf, sGm, p);
    } else {
      if (hasConvState && convStateInAddr != nullptr) {
        GlobalTensor<bfloat16_t> cGm;
        cGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(convStateInAddr) +
            ((static_cast<uint64_t>(h) * 3ULL + which) * 3ULL) * D,
            3U * D);
        DataCopy(inBf, cGm, 3U * D);
      } else {
        Duplicate(inBf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), 3U * D);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<bfloat16_t> sGm;
      sGm.SetGlobalBuffer(
          srcBase + static_cast<uint64_t>(h) * D,
          static_cast<uint64_t>(curT) * totalHeads * D);
      DataCopyParams p{static_cast<uint16_t>(curT), rowBlocks32B, tokStride32B, 0};
      DataCopy(inBf[3U * D], sGm, p);
    }
    PipeBarrier<PIPE_ALL>();

    if (storeFinalConv && finalConvOutAddr != nullptr && rb + 1U == numRowBlocks) {
      GlobalTensor<bfloat16_t> fcGm;
      fcGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ bfloat16_t *>(finalConvOutAddr) +
          ((static_cast<uint64_t>(h) * 3ULL + which) * 3ULL) * D,
          3U * D);
      DataCopy(fcGm, inBf[curT * D], 3U * D);
    }

    Cast(inFp, inBf, RoundMode::CAST_NONE, (curT + 3U) * D);
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams tapP{1, 1, 1, 16, 16, 0};
    Mul(acc, inFp, wTapFp, 64, static_cast<uint8_t>(curT), tapP);
    Mul(acc[64], inFp[64], wTapFp[64], 64, static_cast<uint8_t>(curT), tapP);
    PipeBarrier<PIPE_V>();
    for (uint32_t tap = 1U; tap < 4U; ++tap) {
      MulAddDst(acc, inFp[tap * D], wTapFp[tap * D], 64, static_cast<uint8_t>(curT), tapP);
      MulAddDst(acc[64], inFp[tap * D + 64], wTapFp[tap * D + 64], 64, static_cast<uint8_t>(curT), tapP);
      PipeBarrier<PIPE_V>();
    }

    if (isVarLen && cuGm != nullptr) {
      for (uint32_t r = 0U; r < curT; ++r) {
        const uint32_t tok = rStart + r;
        const uint32_t segStart = FindSegmentStart(cuGm, seqNum, tok);
        const uint32_t fv = tok - segStart;
        if (fv < 3U && !(hasConvState && segStart == 0U)) {
          const uint32_t firstTap = 3U - fv;
          Mul(acc[r * D], inFp[(r + firstTap) * D], wTapFp[firstTap * D], D);
          PipeBarrier<PIPE_V>();
          for (uint32_t tap = firstTap + 1U; tap < 4U; ++tap) {
            MulAddDst(acc[r * D], inFp[(r + tap) * D], wTapFp[tap * D], D);
            PipeBarrier<PIPE_V>();
          }
        }
      }
    }

    const uint32_t elems = curT * D;
    Cast(outBf, acc, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_V>();
    Cast(acc, outBf, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();

    Muls(tmp, acc, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Mins(tmp, tmp, 80.0f, elems);
    PipeBarrier<PIPE_V>();
    Maxs(tmp, tmp, -80.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();

    if (which == 0U || which == 1U) {
      Cast(outBf, acc, RoundMode::CAST_RINT, elems);
      PipeBarrier<PIPE_V>();
      Cast(acc, outBf, RoundMode::CAST_NONE, elems);
      PipeBarrier<PIPE_V>();

      Mul(tmp, acc, acc, elems);
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
      Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(curT), foldP);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(normVec, tmp, 64, static_cast<int32_t>(curT), 1, 1, 16);
      PipeBarrier<PIPE_V>();
      Adds(normVec, normVec, qkEps, curT);
      PipeBarrier<PIPE_V>();
      Sqrt(normVec, normVec, curT);
      PipeBarrier<PIPE_V>();
      Duplicate(tmp, 1.0f, curT);
      PipeBarrier<PIPE_V>();
      Div(normVec, tmp, normVec, curT);
      PipeBarrier<PIPE_V>();

      if (rstdAddrs[which] != nullptr) {
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> rGm;
        rGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(rstdAddrs[which]) + static_cast<uint64_t>(h) * S + rStart,
            curT);
        DataCopyExtParams rExt{1, static_cast<uint32_t>(curT * sizeof(float)), 0, 0, 0};
        DataCopyPad(rGm, normVec, rExt);
      }

      Brcb(normBrcb, normVec, static_cast<uint8_t>((curT + 7U) / 8U), {1, 8});
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
      Mul(acc, acc, normBrcb, 64, static_cast<uint8_t>(curT), scaleP);
      Mul(acc[64], acc[64], normBrcb, 64, static_cast<uint8_t>(curT), scaleP);
      PipeBarrier<PIPE_V>();
    }

    Cast(outBf, acc, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> dGm;
    dGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t *>(dstAddrs[which]) +
        (static_cast<uint64_t>(h) * S + rStart) * D,
        elems);
    DataCopy(dGm, outBf, elems);
    PipeBarrier<PIPE_ALL>();
  }

  // --- Pass B: Repack g_in [S, H, 128] -> gHm [H, S, 128] (BT=32) ---
  const uint32_t totalGTasks = headCount * numRowBlocks;
  __gm__ bfloat16_t *gSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(gInAddr);
  __gm__ bfloat16_t *gDstBase = reinterpret_cast<__gm__ bfloat16_t *>(gHmOutAddr);
  for (uint32_t task = logicalWorker; task < totalGTasks; task += logicalWorkers) {
    const uint32_t rb = task % numRowBlocks;
    const uint32_t h = headOffset + task / numRowBlocks;
    const uint32_t rStart = rb * BT;
    const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
    GlobalTensor<bfloat16_t> sGm, dGm;
    sGm.SetGlobalBuffer(
        gSrcBase + static_cast<uint64_t>(rStart) * totalHeads * D + static_cast<uint64_t>(h) * D,
        static_cast<uint64_t>(curT) * totalHeads * D);
    dGm.SetGlobalBuffer(gDstBase + (static_cast<uint64_t>(h) * S + rStart) * D, curT * D);
    DataCopyParams p{static_cast<uint16_t>(curT), rowBlocks32B, tokStride32B, 0};
    DataCopy(outBf, sGm, p);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dGm, outBf, curT * D);
    PipeBarrier<PIPE_ALL>();
  }

  // --- Pass C: Coalesced UB BetaRepack beta_in [S, H] -> betaHm [H, S] ---
  // Reuse uAcc (16 KiB = 8192 BF16) as staging tile for [curT, totalHeads] and uTmp for transposed [headCount, curT].
  // Zero scalar GM reads!
  const uint32_t betaTileT = (totalHeads <= 64U) ? 128U : ((totalHeads <= 128U) ? 64U : 32U);
  const uint32_t numBetaBlocks = (S + betaTileT - 1U) / betaTileT;
  auto betaSrcUb = buf.GetWithOffset<bfloat16_t>(8192U, uAcc);
  auto betaDstUb = buf.GetWithOffset<bfloat16_t>(8192U, uTmp);
  __gm__ bfloat16_t *bSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(betaInAddr);
  __gm__ bfloat16_t *bDstBase = reinterpret_cast<__gm__ bfloat16_t *>(betaHmOutAddr);
  for (uint32_t bb = logicalWorker; bb < numBetaBlocks; bb += logicalWorkers) {
    const uint32_t tStart = bb * betaTileT;
    const uint32_t curT = (S - tStart < betaTileT) ? (S - tStart) : betaTileT;
    const uint32_t inElems = curT * totalHeads;
    GlobalTensor<bfloat16_t> bInGm;
    bInGm.SetGlobalBuffer(bSrcBase + static_cast<uint64_t>(tStart) * totalHeads, inElems);
    DataCopyExtParams inExt{1, static_cast<uint32_t>(inElems * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> inPad{false, 0, 0, 0};
    DataCopyPad(betaSrcUb, bInGm, inExt, inPad);
    PipeBarrier<PIPE_ALL>();
    const uint32_t rowAligned = (curT + 15U) & ~15U;
    for (uint32_t hl = 0U; hl < headCount; ++hl) {
      const uint32_t h = headOffset + hl;
      for (uint32_t r = 0U; r < curT; ++r) {
        betaDstUb.SetValue(hl * rowAligned + r, betaSrcUb.GetValue(r * totalHeads + h));
      }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams outExt{1, static_cast<uint32_t>(curT * sizeof(bfloat16_t)), 0, 0, 0};
    for (uint32_t hl = 0U; hl < headCount; ++hl) {
      const uint32_t h = headOffset + hl;
      GlobalTensor<bfloat16_t> bOutGm;
      bOutGm.SetGlobalBuffer(bDstBase + static_cast<uint64_t>(h) * S + tStart, curT);
      DataCopyPad(bOutGm, betaDstUb[hl * rowAligned], outExt);
    }
    PipeBarrier<PIPE_ALL>();
  }

  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Pure-AIV GatedRMSNorm: reads contiguous head-major oAttn [H, S, 128] & token-major gOut [S, H, 128],
// writes token-major out [S, H, 128] = bf16(bf16(rms_norm(o) * w_norm) * bf16(sigmoid(g_out))).
__aicore__ inline void RunFsGatedRmsNormAiv(
    GM_ADDR oAttnAddr, GM_ADDR gOutAddr, GM_ADDR oNormWeightAddr,
    GM_ADDR outAddr, GM_ADDR oRstdAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, float normEps,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t RMAX = 32U;
  constexpr float invD = 1.0f / 128.0f;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t tokStride32B = static_cast<uint16_t>(((totalHeads - 1U) * D * sizeof(bfloat16_t)) / 32U);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uWNorm   = 0U;
  const uint32_t uOBf     = uWNorm + D * 4U;
  const uint32_t uGBf     = uOBf + RMAX * D * 2U;
  const uint32_t uOFp     = uGBf + RMAX * D * 2U;
  const uint32_t uGFp     = uOFp + RMAX * D * 4U;
  const uint32_t uTmp     = uGFp + RMAX * D * 4U;
  const uint32_t uRms     = uTmp + RMAX * D * 4U;
  const uint32_t uRmsBrcb = uRms + RMAX * 4U;
  pipe.InitBuffer(buf, uRmsBrcb + RMAX * 8U * 4U + 64U);

  auto wNormFp = buf.GetWithOffset<float>(D, uWNorm);
  auto oBf     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOBf);
  auto gBf     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uGBf);
  auto oFp     = buf.GetWithOffset<float>(RMAX * D, uOFp);
  auto gFp     = buf.GetWithOffset<float>(RMAX * D, uGFp);
  auto tmp     = buf.GetWithOffset<float>(RMAX * D, uTmp);
  auto rmsVec  = buf.GetWithOffset<float>(RMAX, uRms);
  auto rmsBrcb = buf.GetWithOffset<float>(RMAX * 8U, uRmsBrcb);

  GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oNormWeightAddr), D);
  DataCopy(oBf, wGm, D);
  PipeBarrier<PIPE_ALL>();
  Cast(wNormFp, oBf, RoundMode::CAST_NONE, D);
  PipeBarrier<PIPE_V>();

  __gm__ bfloat16_t *oSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(oAttnAddr);
  __gm__ bfloat16_t *gSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(gOutAddr);
  __gm__ bfloat16_t *outBase  = reinterpret_cast<__gm__ bfloat16_t *>(outAddr);
  __gm__ float *rstdBase = (oRstdAddr != nullptr) ? reinterpret_cast<__gm__ float *>(oRstdAddr) : nullptr;

  const uint32_t numRowBlocks = (S + RMAX - 1U) / RMAX;
  const uint32_t totalTasks = headCount * numRowBlocks;

  for (uint32_t task = logicalWorker; task < totalTasks; task += logicalWorkers) {
    const uint32_t rb = task % numRowBlocks;
    const uint32_t h = headOffset + task / numRowBlocks;
    const uint32_t rAbs = rb * RMAX;
    const uint32_t curR = (S - rAbs < RMAX) ? (S - rAbs) : RMAX;
    const uint32_t elems = curR * D;

    GlobalTensor<bfloat16_t> oGm, gGm, dGm;
    oGm.SetGlobalBuffer(oSrcBase + (static_cast<uint64_t>(h) * S + rAbs) * D, elems);
    gGm.SetGlobalBuffer(gSrcBase + static_cast<uint64_t>(rAbs) * totalHeads * D + static_cast<uint64_t>(h) * D,
                        static_cast<uint64_t>(curR) * totalHeads * D);
    dGm.SetGlobalBuffer(outBase + static_cast<uint64_t>(rAbs) * totalHeads * D + static_cast<uint64_t>(h) * D,
                        static_cast<uint64_t>(curR) * totalHeads * D);

    DataCopyParams inPG{static_cast<uint16_t>(curR), rowBlocks32B, tokStride32B, 0};
    DataCopy(oBf, oGm, elems);
    DataCopy(gBf, gGm, inPG);
    PipeBarrier<PIPE_ALL>();

    Cast(oFp, oBf, RoundMode::CAST_NONE, elems);
    Cast(gFp, gBf, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();

    Mul(tmp, oFp, oFp, elems);
    Muls(gFp, gFp, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(curR), foldP);
    Mins(gFp, gFp, 80.0f, elems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rmsVec, tmp, 64, static_cast<int32_t>(curR), 1, 1, 16);
    Maxs(gFp, gFp, -80.0f, elems);
    PipeBarrier<PIPE_V>();
    Muls(rmsVec, rmsVec, invD, curR);
    Exp(gFp, gFp, elems);
    PipeBarrier<PIPE_V>();
    Adds(rmsVec, rmsVec, normEps, curR);
    Adds(gFp, gFp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Sqrt(rmsVec, rmsVec, curR);
    Duplicate(tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(rmsVec, tmp, rmsVec, curR);
    Div(gFp, tmp, gFp, elems);
    PipeBarrier<PIPE_V>();
    Cast(gBf, gFp, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_V>();

    if (rstdBase != nullptr) {
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> rGm;
      rGm.SetGlobalBuffer(rstdBase + static_cast<uint64_t>(h) * S + rAbs, curR);
      DataCopyExtParams rExt{1, static_cast<uint32_t>(curR * sizeof(float)), 0, 0, 0};
      DataCopyPad(rGm, rmsVec, rExt);
    }

    Brcb(rmsBrcb, rmsVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
    Cast(gFp, gBf, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
    Mul(oFp, oFp, rmsBrcb, 64, static_cast<uint8_t>(curR), scaleP);
    Mul(oFp[64], oFp[64], rmsBrcb, 64, static_cast<uint8_t>(curR), scaleP);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
    Mul(oFp, oFp, wNormFp, 64, static_cast<uint8_t>(curR), wMul);
    Mul(oFp[64], oFp[64], wNormFp[64], 64, static_cast<uint8_t>(curR), wMul);
    PipeBarrier<PIPE_V>();

    Cast(oBf, oFp, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_V>();
    Cast(oFp, oBf, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Mul(oFp, oFp, gFp, elems);
    PipeBarrier<PIPE_V>();
    Cast(oBf, oFp, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();

    DataCopyParams outP{static_cast<uint16_t>(curR), rowBlocks32B, 0, tokStride32B};
    DataCopy(dGm, oBf, outP);
    PipeBarrier<PIPE_ALL>();
  }

  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

#endif  // HMC_RUNTIME_CUBE

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_FWD_H_

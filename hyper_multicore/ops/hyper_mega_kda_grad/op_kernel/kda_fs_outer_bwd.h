/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_BWD_H_
#define HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_BWD_H_

#include <cstdint>
#include "kernel_operator.h"

namespace MulticoreKdaFs {

#ifndef HMC_RUNTIME_CUBE

__aicore__ inline uint32_t FindSegmentIndexBwd(
    const __gm__ int64_t *cuSeqlens, uint32_t seqNum, uint32_t tok) {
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
  return lo;
}

// Pure-AIV GatedRMSNorm backward:
//   Forward: norm_o = (o * rstd) * w_norm,  sig = sigmoid(clamp(g_out, -80, 80)),  y = norm_o * sig
//   Outputs:
//     d_g_out [S, H*128] BF16
//     d_o_attn [H, S, 128] BF16
//     d_norm_w_partial [logicalWorkers, 128] FP32 (deterministic zero-atomic partial per worker)
__aicore__ inline void RunFsGatedRmsNormBwdAiv(
    GM_ADDR dOutAddr, GM_ADDR oAttnAddr, GM_ADDR gOutAddr,
    GM_ADDR oNormWeightAddr, GM_ADDR oRstdAddr,
    GM_ADDR dOAttnOutAddr, GM_ADDR dGOutOutAddr, GM_ADDR dNormWPartialAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S,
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
  // UB budget (~124 KiB, well within 192 KiB):
  const uint32_t uWNorm   = 0U;                     // 128 * 4B = 512B
  const uint32_t uDwAcc   = uWNorm   + 512U;        // 128 * 4B = 512B
  const uint32_t uDyBf    = uDwAcc   + 512U;        // 32 * 128 * 2B = 8192B
  const uint32_t uOBf     = uDyBf    + 8192U;       // 8192B
  const uint32_t uGBf     = uOBf     + 8192U;       // 8192B
  const uint32_t uDyFp    = uGBf     + 8192U;       // 32 * 128 * 4B = 16384B
  const uint32_t uOFp     = uDyFp    + 16384U;      // 16384B
  const uint32_t uSigFp   = uOFp     + 16384U;      // 16384B
  const uint32_t uTmp1    = uSigFp   + 16384U;      // 16384B
  const uint32_t uTmp2    = uTmp1    + 16384U;      // 16384B
  const uint32_t uRstd    = uTmp2    + 16384U;      // 32 * 4B = 128B
  const uint32_t uDotVec  = uRstd    + 128U;        // 32 * 4B = 128B
  const uint32_t uBrcb    = uDotVec  + 128U;        // 32 * 8 * 4B = 1024B
  pipe.InitBuffer(buf, uBrcb + 1024U + 512U);

  auto wNormFp = buf.GetWithOffset<float>(D, uWNorm);
  auto dwAcc   = buf.GetWithOffset<float>(D, uDwAcc);
  auto dyBf    = buf.GetWithOffset<bfloat16_t>(RMAX * D, uDyBf);
  auto oBf     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uOBf);
  auto gBf     = buf.GetWithOffset<bfloat16_t>(RMAX * D, uGBf);
  auto dyFp    = buf.GetWithOffset<float>(RMAX * D, uDyFp);
  auto oFp     = buf.GetWithOffset<float>(RMAX * D, uOFp);
  auto sigFp   = buf.GetWithOffset<float>(RMAX * D, uSigFp);
  auto tmp1    = buf.GetWithOffset<float>(RMAX * D, uTmp1);
  auto tmp2    = buf.GetWithOffset<float>(RMAX * D, uTmp2);
  auto rstdVec = buf.GetWithOffset<float>(RMAX, uRstd);
  auto dotVec  = buf.GetWithOffset<float>(RMAX, uDotVec);
  auto brcbBuf = buf.GetWithOffset<float>(RMAX * 8U, uBrcb);

  GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oNormWeightAddr), D);
  DataCopy(oBf, wGm, D);
  Duplicate(dwAcc, 0.0f, D);
  PipeBarrier<PIPE_ALL>();
  Cast(wNormFp, oBf, RoundMode::CAST_NONE, D);
  PipeBarrier<PIPE_V>();

  __gm__ bfloat16_t *dOutBase   = reinterpret_cast<__gm__ bfloat16_t *>(dOutAddr);
  __gm__ bfloat16_t *oBase      = reinterpret_cast<__gm__ bfloat16_t *>(oAttnAddr);
  __gm__ bfloat16_t *gBase      = reinterpret_cast<__gm__ bfloat16_t *>(gOutAddr);
  __gm__ float      *rstdBase   = reinterpret_cast<__gm__ float *>(oRstdAddr);
  __gm__ bfloat16_t *dOAttnBase = reinterpret_cast<__gm__ bfloat16_t *>(dOAttnOutAddr);
  __gm__ bfloat16_t *dGOutBase  = reinterpret_cast<__gm__ bfloat16_t *>(dGOutOutAddr);

  const uint32_t numRowBlocks = (S + RMAX - 1U) / RMAX;
  const uint32_t totalTasks = headCount * numRowBlocks;

  for (uint32_t task = logicalWorker; task < totalTasks; task += logicalWorkers) {
    const uint32_t rb = task % numRowBlocks;
    const uint32_t h = headOffset + task / numRowBlocks;
    const uint32_t rAbs = rb * RMAX;
    const uint32_t curR = (S - rAbs < RMAX) ? (S - rAbs) : RMAX;
    const uint32_t elems = curR * D;

    GlobalTensor<bfloat16_t> dyGm, oGm, gGm, dOGm, dGGm;
    GlobalTensor<float> rGm;
    dyGm.SetGlobalBuffer(dOutBase + static_cast<uint64_t>(rAbs) * totalHeads * D + static_cast<uint64_t>(h) * D,
                         static_cast<uint64_t>(curR) * totalHeads * D);
    oGm.SetGlobalBuffer(oBase + (static_cast<uint64_t>(h) * S + rAbs) * D, elems);
    gGm.SetGlobalBuffer(gBase + static_cast<uint64_t>(rAbs) * totalHeads * D + static_cast<uint64_t>(h) * D,
                        static_cast<uint64_t>(curR) * totalHeads * D);
    rGm.SetGlobalBuffer(rstdBase + static_cast<uint64_t>(h) * S + rAbs, curR);
    dOGm.SetGlobalBuffer(dOAttnBase + (static_cast<uint64_t>(h) * S + rAbs) * D, elems);
    dGGm.SetGlobalBuffer(dGOutBase + static_cast<uint64_t>(rAbs) * totalHeads * D + static_cast<uint64_t>(h) * D,
                         static_cast<uint64_t>(curR) * totalHeads * D);

    DataCopyParams tokP{static_cast<uint16_t>(curR), rowBlocks32B, tokStride32B, 0};
    DataCopy(dyBf, dyGm, tokP);
    DataCopy(oBf, oGm, elems);
    DataCopy(gBf, gGm, tokP);
    DataCopyExtParams rExt{1, static_cast<uint32_t>(curR * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> rPad{false, 0, 0, 0.0f};
    DataCopyPad(rstdVec, rGm, rExt, rPad);
    PipeBarrier<PIPE_ALL>();

    Cast(dyFp, dyBf, RoundMode::CAST_NONE, elems);
    Cast(oFp, oBf, RoundMode::CAST_NONE, elems);
    Cast(sigFp, gBf, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();

    // sig = sigmoid(clamp(g_out, -80, 80))
    Muls(sigFp, sigFp, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Mins(sigFp, sigFp, 80.0f, elems);
    PipeBarrier<PIPE_V>();
    Maxs(sigFp, sigFp, -80.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(sigFp, sigFp, elems);
    PipeBarrier<PIPE_V>();
    Adds(sigFp, sigFp, 1.0f, elems);
    Duplicate(tmp1, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(sigFp, tmp1, sigFp, elems);
    PipeBarrier<PIPE_V>();

    // tmp1 = o_norm = o * rstd
    Brcb(brcbBuf, rstdVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
    Mul(tmp1, oFp, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    Mul(tmp1[64], oFp[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    PipeBarrier<PIPE_V>();

    // dyFp = d_norm_o = dy * sig
    Mul(dyFp, dyFp, sigFp, elems);
    PipeBarrier<PIPE_V>();

    // tmp2 = d_norm_o * o_norm (for dwAcc)
    Mul(tmp2, dyFp, tmp1, elems);
    PipeBarrier<PIPE_V>();
    // Accumulate dwAcc[d] += sum_r tmp2[r, d]
    for (uint32_t r = 0U; r < curR; ++r) {
      Add(dwAcc, dwAcc, tmp2[r * D], D);
      PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_V>();

    // tmp1 = norm_o = o_norm * w_norm
    BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
    Mul(tmp1, tmp1, wNormFp, 64, static_cast<uint8_t>(curR), wMul);
    Mul(tmp1[64], tmp1[64], wNormFp[64], 64, static_cast<uint8_t>(curR), wMul);
    PipeBarrier<PIPE_V>();

    // d_g_out = dy * norm_o * sig * (1 - sig) = d_norm_o * norm_o * (1 - sig)
    // Compute 1 - sig in tmp2
    Duplicate(tmp2, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Sub(tmp2, tmp2, sigFp, elems);
    PipeBarrier<PIPE_V>();
    Mul(tmp1, tmp1, dyFp, elems);
    PipeBarrier<PIPE_V>();
    Mul(tmp1, tmp1, tmp2, elems);
    PipeBarrier<PIPE_V>();
    Cast(gBf, tmp1, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();

    DataCopyParams outTokP{static_cast<uint16_t>(curR), rowBlocks32B, 0, tokStride32B};
    DataCopy(dGGm, gBf, outTokP);

    // RMSNorm backward for d_o_attn:
    //   u = d_norm_o * w_norm
    //   c = (1/D) * sum_d(u * o) * rstd^3
    //   d_o_attn = rstd * u - c * o
    Mul(tmp1, dyFp, wNormFp, 64, static_cast<uint8_t>(curR), wMul);
    Mul(tmp1[64], dyFp[64], wNormFp[64], 64, static_cast<uint8_t>(curR), wMul);
    PipeBarrier<PIPE_V>();
    Mul(tmp2, tmp1, oFp, elems);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    Add(tmp2, tmp2, tmp2[64], 64, static_cast<uint8_t>(curR), foldP);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dotVec, tmp2, 64, static_cast<int32_t>(curR), 1, 1, 16);
    PipeBarrier<PIPE_V>();
    // dotVec = mean(u * o) * rstd^3
    Muls(dotVec, dotVec, invD, curR);
    PipeBarrier<PIPE_V>();
    Mul(dotVec, dotVec, rstdVec, curR);
    PipeBarrier<PIPE_V>();
    Mul(dotVec, dotVec, rstdVec, curR);
    PipeBarrier<PIPE_V>();
    Mul(dotVec, dotVec, rstdVec, curR);
    PipeBarrier<PIPE_V>();
    // tmp1 = u * rstd (brcbBuf already holds rstdVec!)
    Mul(tmp1, tmp1, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    Mul(tmp1[64], tmp1[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    PipeBarrier<PIPE_V>();
    // brcbBuf = c
    Brcb(brcbBuf, dotVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(oFp, oFp, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    Mul(oFp[64], oFp[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    PipeBarrier<PIPE_V>();
    Sub(tmp1, tmp1, oFp, elems);
    PipeBarrier<PIPE_V>();
    Cast(oBf, tmp1, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_ALL>();

    DataCopy(dOGm, oBf, elems);
    PipeBarrier<PIPE_ALL>();
  }

  // Write this worker partial dwAcc[128] to workspace (no atomics -> 0-ULP deterministic).
  GlobalTensor<float> dwPartGm;
  dwPartGm.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(dNormWPartialAddr) + static_cast<uint64_t>(logicalWorker) * D, D);
  DataCopy(dwPartGm, dwAcc, D);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Deterministic reduction of dNormWPartial [numNormWorkers, 128] FP32 -> dONormWeight [128] FP32.
// Invoked on logicalWorker == 0 inside TASK_KDA_FS_PARAM_REDUCE.
__aicore__ inline void RunFsNormWeightReduceAiv(
    GM_ADDR dNormWPartialAddr, GM_ADDR dONormWeightOutAddr, uint32_t numNormWorkers) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  if (numNormWorkers == 0U) return;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, (numNormWorkers + 2U) * D * sizeof(float));
  auto partials = buf.GetWithOffset<float>(numNormWorkers * D, 0U);
  auto acc = buf.GetWithOffset<float>(D, numNormWorkers * D * sizeof(float));

  GlobalTensor<float> srcGm, dstGm;
  srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dNormWPartialAddr), numNormWorkers * D);
  dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dONormWeightOutAddr), D);

  DataCopy(partials, srcGm, numNormWorkers * D);
  Duplicate(acc, 0.0f, D);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t w = 0U; w < numNormWorkers; ++w) {
    Add(acc, acc, partials[w * D], D);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();
  DataCopy(dstGm, acc, D);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

__aicore__ inline void IssueConvBwdXLoad(
    AscendC::LocalTensor<bfloat16_t> dstBuf,
    __gm__ bfloat16_t *xBase, GM_ADDR convStateInAddr,
    uint32_t rb, uint32_t which, uint32_t hBase,
    uint32_t totalHeads, uint32_t S, uint32_t HT,
    bool hasConvState, uint16_t rowBlocks32B, uint16_t htBlocks32B, uint16_t htTokStride32B,
    TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  const uint32_t rAbs = rb * BT;
  const uint32_t curR = (S - rAbs < BT) ? (S - rAbs) : BT;
  const uint32_t validHist = (rAbs >= 3U) ? 3U : rAbs;
  const uint32_t zeroHist = 3U - validHist;
  const uint32_t loadStart = rAbs - validHist;
  const uint32_t loadRows = validHist + curR;

  if (zeroHist > 0U && hasConvState && convStateInAddr != nullptr && rAbs == 0U) {
    DataCopyParams cLoadP{static_cast<uint16_t>(3U), rowBlocks32B, static_cast<uint16_t>(0U),
                          static_cast<uint16_t>((HT - 1U) * rowBlocks32B)};
    for (uint32_t hi = 0U; hi < HT; ++hi) {
      GlobalTensor<bfloat16_t> cGm;
      cGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ bfloat16_t *>(convStateInAddr) +
          ((static_cast<uint64_t>(hBase + hi) * 3ULL + which) * 3ULL) * D,
          3U * D);
      DataCopy(dstBuf[hi * D], cGm, cLoadP);
    }
  }
  GlobalTensor<bfloat16_t> xGm;
  xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(loadStart) * totalHeads * D,
                      static_cast<uint64_t>(loadRows) * totalHeads * D);
  DataCopyParams xLoadP{static_cast<uint16_t>(loadRows), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
  DataCopy(dstBuf[zeroHist * HT * D], xGm, xLoadP);
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

// Pure-AIV ShortConv + SiLU + Q/K L2Norm backward + deterministic zero-atomic d_w_conv reduction.
// Optimizations:
// - 5-step vectorized tree reduction for d_w_conv (replaces 128 serial PIPE_V row barriers -> 24)
// - MulAddDst for both z recompute and dx accumulation
// - HT=2 coalesced 512B bursts for strided x loads and strided dx stores + Ping-Pong MTE2 || V || MTE3
__aicore__ inline void RunFsShortConvL2NormBwdAndReduceAiv(
    GM_ADDR dqHmAddr, GM_ADDR dkHmAddr, GM_ADDR dvHmAddr,
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR qNormAddr, GM_ADDR kNormAddr,
    GM_ADDR qRstdAddr, GM_ADDR kRstdAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR dqInOutAddr, GM_ADDR dkInOutAddr, GM_ADDR dvInOutAddr,
    GM_ADDR dwConvQOutAddr, GM_ADDR dwConvKOutAddr, GM_ADDR dwConvVOutAddr,
    uint32_t headOffset, uint32_t headCount, uint32_t totalHeads,
    uint32_t S, uint32_t seqNum, bool isVarLen,
    uint32_t logicalWorker, uint32_t logicalWorkers,
    GM_ADDR convStateInAddr = nullptr,
    bool hasConvState = false,
    GM_ADDR dzHaloOutAddr = nullptr) {
  using namespace AscendC;
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || headCount == 0U || S == 0U) {
    return;
  }

  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  constexpr uint32_t WIN = BT + 3U;  // 35 rows
  constexpr uint32_t MAX_HT = 2U;
  // HT=2 keeps 100% load balance for both H=32 (48 groups / 48 AIV) and H=96 (144 groups / 48 AIV),
  // while doubling contiguous HBM burst size (512B) on strided x loads and strided dx stores.
  const uint32_t HT = ((headCount & 1U) == 0U && (totalHeads & 1U) == 0U &&
                       (3U * headCount / 2U) >= logicalWorkers) ? 2U : 1U;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t htBlocks32B = static_cast<uint16_t>(HT * rowBlocks32B);
  const uint16_t htTokStride32B = static_cast<uint16_t>((totalHeads - HT) * rowBlocks32B);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // UB layout (~181 KiB, safely within 192 KiB):
  const uint32_t uWTapFp   = 0U;                    // 2 * 4 * 128 * 4B = 4096B
  const uint32_t uDwTapFp  = uWTapFp   + 4096U;     // 2 * 4 * 128 * 4B = 4096B
  const uint32_t uDzCarry  = uDwTapFp  + 4096U;     // 2 * 3 * 128 * 4B = 3072B
  const uint32_t uGatherO  = uDzCarry  + 3072U;     // 128 * 4B = 512B
  const uint32_t uXWinBf0  = uGatherO  + 512U;      // 35 * 2 * 128 * 2B = 17920B -> 18432B
  const uint32_t uXWinBf1  = uXWinBf0  + 18432U;    // 18432B
  const uint32_t uOutBf0   = uXWinBf1  + 18432U;    // 32 * 2 * 128 * 2B = 16384B
  const uint32_t uOutBf1   = uOutBf0   + 16384U;    // 16384B
  const uint32_t uDyBf     = uOutBf1   + 16384U;    // 32 * 128 * 2B = 8192B
  const uint32_t uYBf      = uDyBf     + 8192U;     // 32 * 128 * 2B = 8192B
  const uint32_t uXWinFp   = uYBf      + 8192U;     // 35 * 128 * 4B = 17920B -> 18432B
  const uint32_t uDzWinFp  = uXWinFp   + 18432U;    // 35 * 128 * 4B = 17920B -> 18432B
  const uint32_t uZSiluFp  = uDzWinFp  + 18432U;    // 32 * 128 * 4B = 16384B
  const uint32_t uTmp1     = uZSiluFp  + 16384U;    // 32 * 128 * 4B = 16384B (reused for wRaw/dwOut)
  const uint32_t uTmp2     = uTmp1     + 16384U;    // 32 * 128 * 4B = 16384B
  const uint32_t uRstdVec  = uTmp2     + 16384U;    // 32 * 4B = 128B
  const uint32_t uDotVec   = uRstdVec  + 128U;      // 32 * 4B = 128B
  const uint32_t uBrcb     = uDotVec   + 128U;      // 32 * 8 * 4B = 1024B
  pipe.InitBuffer(buf, uBrcb + 1024U + 512U);       // 185600B (~181.25 KiB)

  auto wTapAll  = buf.GetWithOffset<float>(MAX_HT * 512U, uWTapFp);
  auto dwTapAll = buf.GetWithOffset<float>(MAX_HT * 512U, uDwTapFp);
  auto dzCarry  = buf.GetWithOffset<float>(MAX_HT * 3U * D, uDzCarry);
  auto gatherOf = buf.GetWithOffset<uint32_t>(128U, uGatherO);
  auto xWinBf0  = buf.GetWithOffset<bfloat16_t>(WIN * MAX_HT * D, uXWinBf0);
  auto xWinBf1  = buf.GetWithOffset<bfloat16_t>(WIN * MAX_HT * D, uXWinBf1);
  auto outBf0   = buf.GetWithOffset<bfloat16_t>(BT * MAX_HT * D, uOutBf0);
  auto outBf1   = buf.GetWithOffset<bfloat16_t>(BT * MAX_HT * D, uOutBf1);
  auto dyBf     = buf.GetWithOffset<bfloat16_t>(BT * D, uDyBf);
  auto yBf      = buf.GetWithOffset<bfloat16_t>(BT * D, uYBf);
  auto xWinFp   = buf.GetWithOffset<float>(WIN * D, uXWinFp);
  auto dzWinFp  = buf.GetWithOffset<float>(WIN * D, uDzWinFp);
  auto zSiluFp  = buf.GetWithOffset<float>(BT * D, uZSiluFp);
  auto tmp1     = buf.GetWithOffset<float>(BT * D, uTmp1);
  auto tmp2     = buf.GetWithOffset<float>(BT * D, uTmp2);
  auto rstdVec  = buf.GetWithOffset<float>(BT, uRstdVec);
  auto dotVec   = buf.GetWithOffset<float>(BT, uDotVec);
  auto brcbBuf  = buf.GetWithOffset<float>(BT * 8U, uBrcb);

  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(MAX_HT * 512U, uTmp1);
  auto wRawFp   = buf.GetWithOffset<float>(512U, uTmp2);
  auto dwOutFp  = buf.GetWithOffset<float>(512U, uTmp1);

  for (uint32_t i = 0U; i < D; ++i) {
    gatherOf.SetValue(i, i * 4U * sizeof(float));
  }
  PipeBarrier<PIPE_ALL>();

  const __gm__ int64_t *cuGm = isVarLen ? reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr) : nullptr;
  GM_ADDR dyAddrs[3]   = {dqHmAddr, dkHmAddr, dvHmAddr};
  GM_ADDR xAddrs[3]    = {qInAddr, kInAddr, vInAddr};
  GM_ADDR wAddrs[3]    = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR yAddrs[3]    = {qNormAddr, kNormAddr, nullptr};
  GM_ADDR rstdAddrs[3] = {qRstdAddr, kRstdAddr, nullptr};
  GM_ADDR dxAddrs[3]   = {dqInOutAddr, dkInOutAddr, dvInOutAddr};
  GM_ADDR dwAddrs[3]   = {dwConvQOutAddr, dwConvKOutAddr, dwConvVOutAddr};

  const uint32_t numHeadGroups = headCount / HT;
  const uint32_t totalGroups = 3U * numHeadGroups;
  const uint32_t numBlocks = (S + BT - 1U) / BT;

  TEventID evXM2V[2]   = {pipe.AllocEventID<HardEvent::MTE2_V>(), pipe.AllocEventID<HardEvent::MTE2_V>()};
  TEventID evXVM2[2]   = {pipe.AllocEventID<HardEvent::V_MTE2>(), pipe.AllocEventID<HardEvent::V_MTE2>()};
  TEventID evOutVM3[2] = {pipe.AllocEventID<HardEvent::V_MTE3>(), pipe.AllocEventID<HardEvent::V_MTE3>()};
  TEventID evOutM3V[2] = {pipe.AllocEventID<HardEvent::MTE3_V>(), pipe.AllocEventID<HardEvent::MTE3_V>()};
  TEventID evDyM2V     = pipe.AllocEventID<HardEvent::MTE2_V>();
  TEventID evDyVM2     = pipe.AllocEventID<HardEvent::V_MTE2>();

  const UnaryRepeatParams extractP{1, 1, 16, static_cast<uint8_t>(HT * 8U)};
  const UnaryRepeatParams scatterP{1, 1, static_cast<uint8_t>(HT * 8U), 16};
  const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};

  for (uint32_t grp = logicalWorker; grp < totalGroups; grp += logicalWorkers) {
    const uint32_t which = grp / numHeadGroups;
    const uint32_t hBase = headOffset + (grp % numHeadGroups) * HT;

    GlobalTensor<bfloat16_t> wGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) + static_cast<uint64_t>(hBase) * 512ULL,
                        HT * 512U);
    DataCopy(wRawBf, wGm, HT * 512U);
    Duplicate(dwTapAll, 0.0f, HT * 512U);
    Duplicate(dzCarry, 0.0f, HT * 3U * D);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t hi = 0U; hi < HT; ++hi) {
      Cast(wRawFp, wRawBf[hi * 512U], RoundMode::CAST_NONE, 512U);
      PipeBarrier<PIPE_V>();
      for (uint32_t tap = 0U; tap < 4U; ++tap) {
        Gather(wTapAll[hi * 512U + tap * D], wRawFp, gatherOf, static_cast<uint32_t>(tap * sizeof(float)), D);
      }
      PipeBarrier<PIPE_V>();
    }

    __gm__ bfloat16_t *xBase  = reinterpret_cast<__gm__ bfloat16_t *>(xAddrs[which])  + static_cast<uint64_t>(hBase) * D;
    __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]) + static_cast<uint64_t>(hBase) * D;



    SetFlag<HardEvent::V_MTE2>(evXVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evXVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    SetFlag<HardEvent::V_MTE2>(evDyVM2);

    // Pre-issue x load for the highest block (numBlocks - 1)
    WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
    IssueConvBwdXLoad(xWinBf0, xBase, convStateInAddr, numBlocks - 1U, which, hBase,
                      totalHeads, S, HT, hasConvState, rowBlocks32B, htBlocks32B,
                      htTokStride32B, evXM2V[0]);

    // Walk blocks in reverse order so dz[t+1..t+3] is available in dzCarry[hi].
    for (uint32_t step = 0U; step < numBlocks; ++step) {
      const uint32_t rb = numBlocks - 1U - step;
      const uint32_t curSlot = step & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;
      const uint32_t rAbs = rb * BT;
      const uint32_t curR = (S - rAbs < BT) ? (S - rAbs) : BT;
      const uint32_t elems = curR * D;
      const uint32_t validHist = (rAbs >= 3U) ? 3U : rAbs;
      const uint32_t zeroHist = 3U - validHist;
      const uint32_t loadRows = validHist + curR;

      if (rb > 0U) {
        WaitFlag<HardEvent::V_MTE2>(evXVM2[nextSlot]);
        IssueConvBwdXLoad((nextSlot == 0U) ? xWinBf0 : xWinBf1, xBase, convStateInAddr, rb - 1U,
                          which, hBase, totalHeads, S, HT, hasConvState, rowBlocks32B,
                          htBlocks32B, htTokStride32B, evXM2V[nextSlot]);
      }

      bool hasSegBoundary = false;
      if (isVarLen && seqNum > 1U) {
        const uint32_t sIdx = FindSegmentIndexBwd(cuGm, seqNum, rAbs);
        const uint32_t blockSegStart = static_cast<uint32_t>(cuGm[sIdx]);
        const uint32_t blockSegEnd = static_cast<uint32_t>(cuGm[sIdx + 1U]);
        const uint32_t winLo = (rAbs >= 3U) ? (rAbs - 3U) : 0U;
        const uint32_t winHi = rAbs + curR + 3U;
        if (winLo < blockSegStart || winHi > blockSegEnd) {
          hasSegBoundary = true;
        }
      }

      WaitFlag<HardEvent::MTE2_V>(evXM2V[curSlot]);
      auto xBfCur = (curSlot == 0U) ? xWinBf0 : xWinBf1;
      auto outBfCur = (curSlot == 0U) ? outBf0 : outBf1;
      WaitFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);

      for (uint32_t hi = 0U; hi < HT; ++hi) {
        const uint32_t h = hBase + hi;
        auto wTapFp = wTapAll[hi * 512U];
        auto dwTapFp = dwTapAll[hi * 512U];
        auto carryHi = dzCarry[hi * 3U * D];

        // Load contiguous head-major dy, and (for Q/K) y & rstd (protected by evDyVM2 against prev hi)
        WaitFlag<HardEvent::V_MTE2>(evDyVM2);
        __gm__ bfloat16_t *dyBase = reinterpret_cast<__gm__ bfloat16_t *>(dyAddrs[which]) + static_cast<uint64_t>(h) * S * D;
        GlobalTensor<bfloat16_t> dyGm;
        dyGm.SetGlobalBuffer(dyBase + static_cast<uint64_t>(rAbs) * D, elems);
        DataCopy(dyBf, dyGm, elems);
        if (which < 2U) {
          __gm__ bfloat16_t *yBase = reinterpret_cast<__gm__ bfloat16_t *>(yAddrs[which]) + static_cast<uint64_t>(h) * S * D;
          __gm__ float *rstdBase = reinterpret_cast<__gm__ float *>(rstdAddrs[which]) + static_cast<uint64_t>(h) * S;
          GlobalTensor<bfloat16_t> yGm;
          yGm.SetGlobalBuffer(yBase + static_cast<uint64_t>(rAbs) * D, elems);
          DataCopy(yBf, yGm, elems);
          GlobalTensor<float> rGm;
          rGm.SetGlobalBuffer(rstdBase + rAbs, curR);
          DataCopyExtParams rExt{1, static_cast<uint32_t>(curR * sizeof(float)), 0, 0, 0};
          DataCopyPadExtParams<float> rPad{false, 0, 0, 0.0f};
          DataCopyPad(rstdVec, rGm, rExt, rPad);
        }
        SetFlag<HardEvent::MTE2_V>(evDyM2V);

        // Extract head hi x window while dy/y/rstd load completes
        if (zeroHist == 0U || (hasConvState && convStateInAddr != nullptr && rAbs == 0U)) {
          Cast(xWinFp,     xBfCur[hi * D],       RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curR + 3U), extractP);
          Cast(xWinFp[64], xBfCur[hi * D + 64U], RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curR + 3U), extractP);
        } else {
          Duplicate(xWinFp, 0.0f, zeroHist * D);
          Cast(xWinFp[zeroHist * D],      xBfCur[zeroHist * HT * D + hi * D],       RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(loadRows), extractP);
          Cast(xWinFp[zeroHist * D + 64], xBfCur[zeroHist * HT * D + hi * D + 64U], RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(loadRows), extractP);
        }
        if (hi + 1U == HT) {
          SetFlag<HardEvent::V_MTE2>(evXVM2[curSlot]);
        }
        if (step == 0U) {
          Duplicate(dzWinFp[curR * D], 0.0f, 3U * D);
        } else {
          Adds(dzWinFp[curR * D], carryHi, 0.0f, 3U * D);
        }

        WaitFlag<HardEvent::MTE2_V>(evDyM2V);
        Cast(tmp1, dyBf, RoundMode::CAST_NONE, elems);  // tmp1 = dy
        PipeBarrier<PIPE_V>();

        // Step 1: L2Norm backward (Q/K only) -> tmp1 = ds
        if (which < 2U) {
          Cast(tmp2, yBf, RoundMode::CAST_NONE, elems);
          PipeBarrier<PIPE_V>();
          Mul(zSiluFp, tmp2, tmp1, elems);
          PipeBarrier<PIPE_V>();
          Add(zSiluFp, zSiluFp, zSiluFp[64], 64, static_cast<uint8_t>(curR), foldP);
          PipeBarrier<PIPE_V>();
          WholeReduceSum(dotVec, zSiluFp, 64, static_cast<int32_t>(curR), 1, 1, 16);
          PipeBarrier<PIPE_V>();
          Brcb(brcbBuf, dotVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
          PipeBarrier<PIPE_V>();
          Mul(tmp2, tmp2, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
          Mul(tmp2[64], tmp2[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
          PipeBarrier<PIPE_V>();
          Sub(tmp1, tmp1, tmp2, elems);
          Brcb(brcbBuf, rstdVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
          PipeBarrier<PIPE_V>();
          Mul(tmp1, tmp1, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
          Mul(tmp1[64], tmp1[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
          PipeBarrier<PIPE_V>();
        }

        // Step 2: Recompute z[r] = sum_{tap=0..3} w[tap] * x[r + tap] using MulAddDst
        if (!hasSegBoundary) {
          Mul(zSiluFp, xWinFp[3U * D], wTapFp[3U * D], 64, static_cast<uint8_t>(curR), wMul);
          Mul(zSiluFp[64], xWinFp[3U * D + 64U], wTapFp[3U * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
          PipeBarrier<PIPE_V>();
          for (uint32_t tap = 0U; tap < 3U; ++tap) {
            MulAddDst(zSiluFp, xWinFp[tap * D], wTapFp[tap * D], 64, static_cast<uint8_t>(curR), wMul);
            MulAddDst(zSiluFp[64], xWinFp[tap * D + 64U], wTapFp[tap * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
            PipeBarrier<PIPE_V>();
          }
        } else {
          Duplicate(zSiluFp, 0.0f, elems);
          PipeBarrier<PIPE_V>();
          for (uint32_t r = 0U; r < curR; ++r) {
            const uint32_t tok = rAbs + r;
            const uint32_t sIdx = FindSegmentIndexBwd(cuGm, seqNum, tok);
            const uint32_t segStart = static_cast<uint32_t>(cuGm[sIdx]);
            for (uint32_t tap = 0U; tap < 4U; ++tap) {
              const uint32_t lag = 3U - tap;
              if (tok >= segStart + lag || (hasConvState && segStart == 0U)) {
                MulAddDst(zSiluFp[r * D], xWinFp[(r + tap) * D], wTapFp[tap * D], D);
                PipeBarrier<PIPE_V>();
              }
            }
          }
        }

        // Match forward BF16 rounding of z before SiLU (last use of dyBf/yBf/rstdVec!)
        Cast(dyBf, zSiluFp, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(zSiluFp, dyBf, RoundMode::CAST_NONE, elems);
        SetFlag<HardEvent::V_MTE2>(evDyVM2);
        PipeBarrier<PIPE_V>();

        // Step 3: SiLU backward -> dzWinFp[0..curR-1]
        Muls(tmp2, zSiluFp, -1.0f, elems);
        PipeBarrier<PIPE_V>();
        Mins(tmp2, tmp2, 80.0f, elems);
        PipeBarrier<PIPE_V>();
        Maxs(tmp2, tmp2, -80.0f, elems);
        PipeBarrier<PIPE_V>();
        Exp(tmp2, tmp2, elems);
        PipeBarrier<PIPE_V>();
        Adds(tmp2, tmp2, 1.0f, elems);
        Duplicate(dzWinFp, 1.0f, elems);
        PipeBarrier<PIPE_V>();
        Div(tmp2, dzWinFp, tmp2, elems);  // tmp2 = sig
        PipeBarrier<PIPE_V>();
        Sub(dzWinFp, dzWinFp, tmp2, elems);  // dzWinFp = 1 - sig (dzWinFp still holds 1.0f!)
        PipeBarrier<PIPE_V>();
        Mul(dzWinFp, dzWinFp, zSiluFp, elems);
        PipeBarrier<PIPE_V>();
        Adds(dzWinFp, dzWinFp, 1.0f, elems);
        PipeBarrier<PIPE_V>();
        Mul(dzWinFp, dzWinFp, tmp2, elems);
        PipeBarrier<PIPE_V>();
        Mul(dzWinFp, dzWinFp, tmp1, elems);
        PipeBarrier<PIPE_V>();

        if (rb > 0U) {
          Adds(carryHi, dzWinFp, 0.0f, 3U * D);
        }

        // Step 4: Vectorized tree-reduced dw accumulation + MulAddDst dx calculation
        if (!hasSegBoundary) {
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            Mul(tmp2, dzWinFp, xWinFp[tap * D], elems);
            PipeBarrier<PIPE_V>();
            if (curR == 32U) {
              Add(tmp2, tmp2, tmp2[16U * D], 16U * D); PipeBarrier<PIPE_V>();
              Add(tmp2, tmp2, tmp2[8U * D],   8U * D); PipeBarrier<PIPE_V>();
              Add(tmp2, tmp2, tmp2[4U * D],   4U * D); PipeBarrier<PIPE_V>();
              Add(tmp2, tmp2, tmp2[2U * D],   2U * D); PipeBarrier<PIPE_V>();
              Add(tmp2, tmp2, tmp2[1U * D],   1U * D); PipeBarrier<PIPE_V>();
              Add(dwTapFp[tap * D], dwTapFp[tap * D], tmp2, D);
              PipeBarrier<PIPE_V>();
            } else {
              for (uint32_t r = 0U; r < curR; ++r) {
                Add(dwTapFp[tap * D], dwTapFp[tap * D], tmp2[r * D], D);
                PipeBarrier<PIPE_V>();
              }
            }
          }

          Mul(zSiluFp, dzWinFp, wTapFp[3U * D], 64, static_cast<uint8_t>(curR), wMul);
          Mul(zSiluFp[64], dzWinFp[64], wTapFp[3U * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
          PipeBarrier<PIPE_V>();
          for (uint32_t off = 1U; off <= 3U; ++off) {
            const uint32_t tap = 3U - off;
            MulAddDst(zSiluFp, dzWinFp[off * D], wTapFp[tap * D], 64, static_cast<uint8_t>(curR), wMul);
            MulAddDst(zSiluFp[64], dzWinFp[off * D + 64U], wTapFp[tap * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
            PipeBarrier<PIPE_V>();
          }
        } else {
          Duplicate(zSiluFp, 0.0f, elems);
          PipeBarrier<PIPE_V>();
          for (uint32_t r = 0U; r < curR; ++r) {
            const uint32_t tok = rAbs + r;
            const uint32_t sIdx = FindSegmentIndexBwd(cuGm, seqNum, tok);
            const uint32_t segStart = static_cast<uint32_t>(cuGm[sIdx]);
            const uint32_t segEnd = static_cast<uint32_t>(cuGm[sIdx + 1U]);
            for (uint32_t tap = 0U; tap < 4U; ++tap) {
              const uint32_t lag = 3U - tap;
              if (tok >= segStart + lag || (hasConvState && segStart == 0U)) {
                MulAddDst(dwTapFp[tap * D], dzWinFp[r * D], xWinFp[(r + tap) * D], D);
                PipeBarrier<PIPE_V>();
              }
              if (tok + lag < segEnd) {
                MulAddDst(zSiluFp[r * D], dzWinFp[(r + lag) * D], wTapFp[tap * D], D);
                PipeBarrier<PIPE_V>();
              }
            }
          }
        }

        if (dzHaloOutAddr != nullptr && rAbs == 0U) {
          const uint32_t seg0End = (isVarLen && cuGm != nullptr) ? static_cast<uint32_t>(cuGm[1]) : S;
          const uint32_t keepRows = (seg0End < 3U) ? seg0End : ((curR < 3U) ? curR : 3U);
          __gm__ float *dzOutBase = reinterpret_cast<__gm__ float *>(dzHaloOutAddr) +
                                    (static_cast<uint64_t>(which) * totalHeads + h) * 3ULL * D;
          PipeBarrier<PIPE_ALL>();
          if (keepRows > 0U) {
            GlobalTensor<float> dzOutGm;
            dzOutGm.SetGlobalBuffer(dzOutBase, keepRows * D);
            DataCopy(dzOutGm, dzWinFp, keepRows * D);
          }
          if (keepRows < 3U) {
            Duplicate(tmp2, 0.0f, (3U - keepRows) * D);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<float> dzZ;
            dzZ.SetGlobalBuffer(dzOutBase + static_cast<uint64_t>(keepRows) * D, (3U - keepRows) * D);
            DataCopy(dzZ, tmp2, (3U - keepRows) * D);
          }
          PipeBarrier<PIPE_ALL>();
        }

        // Scatter head hi FP32 dx -> outBfCur[curR, HT, 128] BF16
        Cast(outBfCur[hi * D],       zSiluFp,     RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(curR), scatterP);
        Cast(outBfCur[hi * D + 64U], zSiluFp[64], RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(curR), scatterP);
        PipeBarrier<PIPE_V>();
      }

      // Single coalesced HT-head MTE3 store of dx[rAbs..rAbs+curR-1, hBase..hBase+HT-1, :]
      SetFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
      WaitFlag<HardEvent::V_MTE3>(evOutVM3[curSlot]);
      GlobalTensor<bfloat16_t> dxGm;
      dxGm.SetGlobalBuffer(dxBase + static_cast<uint64_t>(rAbs) * totalHeads * D,
                           static_cast<uint64_t>(curR) * totalHeads * D);
      DataCopyParams dxOutP{static_cast<uint16_t>(curR), htBlocks32B, 0, htTokStride32B};
      DataCopy(dxGm, outBfCur, dxOutP);
      SetFlag<HardEvent::MTE3_V>(evOutM3V[curSlot]);
    }

    // Drain Ping-Pong flags before writing dw for this group
    WaitFlag<HardEvent::V_MTE2>(evXVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evXVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    WaitFlag<HardEvent::V_MTE2>(evDyVM2);
    PipeBarrier<PIPE_ALL>();

    // Transpose dwTapAll[hi] [4, 128] -> dwOutFp [128, 4] and store FP32 to GM
    for (uint32_t hi = 0U; hi < HT; ++hi) {
      auto dwTapFp = dwTapAll[hi * 512U];
      for (uint32_t d = 0U; d < D; ++d) {
        dwOutFp.SetValue(d * 4U + 0U, dwTapFp.GetValue(0U * D + d));
        dwOutFp.SetValue(d * 4U + 1U, dwTapFp.GetValue(1U * D + d));
        dwOutFp.SetValue(d * 4U + 2U, dwTapFp.GetValue(2U * D + d));
        dwOutFp.SetValue(d * 4U + 3U, dwTapFp.GetValue(3U * D + d));
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> dwGm;
      dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dwAddrs[which]) +
                           static_cast<uint64_t>(hBase + hi) * 512ULL, 512U);
      DataCopy(dwGm, dwOutFp, 512U);
      PipeBarrier<PIPE_ALL>();
    }
  }

  pipe.ReleaseEventID<HardEvent::MTE2_V>(evXM2V[0]);
  pipe.ReleaseEventID<HardEvent::MTE2_V>(evXM2V[1]);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evXVM2[0]);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evXVM2[1]);
  pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[0]);
  pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[1]);
  pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[0]);
  pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[1]);
  pipe.ReleaseEventID<HardEvent::MTE2_V>(evDyM2V);
  pipe.ReleaseEventID<HardEvent::V_MTE2>(evDyVM2);
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Pure-AIV zeroing of optional dh0 [seqNum, H, 128, 128] BF16 before P5 (eliminates SyncAll inside P5).
__aicore__ inline void RunFsDh0ZeroAiv(
    GM_ADDR dh0Addr, uint64_t totalElems, uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (dh0Addr == nullptr || totalElems == 0ULL || logicalWorkers == 0U || logicalWorker >= logicalWorkers) {
    return;
  }
  constexpr uint32_t CHUNK_ELEMS = 8192U;  // 16 KiB BF16
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, CHUNK_ELEMS * sizeof(bfloat16_t));
  auto zeros = buf.Get<bfloat16_t>();
  Duplicate(zeros, static_cast<bfloat16_t>(0.0f), CHUNK_ELEMS);
  PipeBarrier<PIPE_ALL>();

  const uint64_t totalChunks = (totalElems + CHUNK_ELEMS - 1ULL) / CHUNK_ELEMS;
  __gm__ bfloat16_t *base = reinterpret_cast<__gm__ bfloat16_t *>(dh0Addr);
  for (uint64_t c = logicalWorker; c < totalChunks; c += logicalWorkers) {
    const uint64_t off = c * CHUNK_ELEMS;
    const uint32_t cnt = static_cast<uint32_t>((totalElems - off < CHUNK_ELEMS) ? (totalElems - off) : CHUNK_ELEMS);
    GlobalTensor<bfloat16_t> dstGm;
    dstGm.SetGlobalBuffer(base + off, cnt);
    DataCopyExtParams ext{1, static_cast<uint32_t>(cnt * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPad(dstGm, zeros, ext);
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

#endif  // HMC_RUNTIME_CUBE

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_HYPER_MEGA_KDA_FS_OUTER_BWD_H_

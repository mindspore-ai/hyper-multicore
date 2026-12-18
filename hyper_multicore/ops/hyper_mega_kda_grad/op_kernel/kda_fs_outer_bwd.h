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
    //   c = (1/D) * sum_d(u * o) * rstd^2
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
    // dotVec = mean(u * o) * rstd^2
    Muls(dotVec, dotVec, invD, curR);
    PipeBarrier<PIPE_V>();
    Mul(dotVec, dotVec, rstdVec, curR);
    PipeBarrier<PIPE_V>();
    Mul(dotVec, dotVec, rstdVec, curR);
    PipeBarrier<PIPE_V>();
    // tmp1 = u * rstd (brcbBuf already holds rstdVec!)
    Mul(tmp1, tmp1, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
    Mul(tmp1[64], tmp1[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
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

// Pure-AIV ShortConv1d (4-tap causal) + SiLU + Q/K L2Norm backward.
// Assigns independent (which in {Q,K,V}, h in [headOffset, headOffset+headCount)) chains to workers,
// walking each chain in reverse BT=32 blocks with a 3-row dzCarry so every token is computed ONCE
// and dw_conv_{q,k,v} [H*128, 4] FP32 is accumulated in UB with ZERO atomics (0-ULP deterministic).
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
    GM_ADDR convStateInAddr = nullptr, bool hasConvState = false,
    GM_ADDR dzHaloOutAddr = nullptr) {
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
  // UB layout (~138 KiB, safely within 192 KiB):
  const uint32_t uWrawBf   = 0U;                    // 512 * 2B = 1024B
  const uint32_t uWrawFp   = uWrawBf   + 1024U;     // 512 * 4B = 2048B
  const uint32_t uWTapFp   = uWrawFp   + 2048U;     // 4 * 128 * 4B = 2048B
  const uint32_t uDwTapFp  = uWTapFp   + 2048U;     // 4 * 128 * 4B = 2048B
  const uint32_t uDwOutFp  = uDwTapFp  + 2048U;     // 128 * 4 * 4B = 2048B
  const uint32_t uGatherO  = uDwOutFp  + 2048U;     // 128 * 4B = 512B
  const uint32_t uXWinBf   = uGatherO  + 512U;      // 35 * 128 * 2B = 8960B -> 9216B
  const uint32_t uXWinFp   = uXWinBf   + 9216U;     // 35 * 128 * 4B = 17920B -> 18432B
  const uint32_t uDyBf     = uXWinFp   + 18432U;    // 32 * 128 * 2B = 8192B
  const uint32_t uYBf      = uDyBf     + 8192U;     // 32 * 128 * 2B = 8192B
  const uint32_t uDzWinFp  = uYBf      + 8192U;     // 35 * 128 * 4B = 17920B -> 18432B (rows 0..curR-1 + 3 carry rows)
  const uint32_t uZSiluFp  = uDzWinFp  + 18432U;    // 32 * 128 * 4B = 16384B
  const uint32_t uTmp1     = uZSiluFp  + 16384U;    // 32 * 128 * 4B = 16384B
  const uint32_t uTmp2     = uTmp1     + 16384U;    // 32 * 128 * 4B = 16384B
  const uint32_t uOutBf    = uTmp2     + 16384U;    // 32 * 128 * 2B = 8192B
  const uint32_t uRstdVec  = uOutBf    + 8192U;     // 32 * 4B = 128B
  const uint32_t uDotVec   = uRstdVec  + 128U;      // 32 * 4B = 128B
  const uint32_t uBrcb     = uDotVec   + 128U;      // 32 * 8 * 4B = 1024B
  pipe.InitBuffer(buf, uBrcb + 1024U + 512U);

  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(512U, uWrawBf);
  auto wRawFp   = buf.GetWithOffset<float>(512U, uWrawFp);
  auto wTapFp   = buf.GetWithOffset<float>(512U, uWTapFp);
  auto dwTapFp  = buf.GetWithOffset<float>(512U, uDwTapFp);
  auto dwOutFp  = buf.GetWithOffset<float>(512U, uDwOutFp);
  auto gatherOf = buf.GetWithOffset<uint32_t>(128U, uGatherO);
  auto xWinBf   = buf.GetWithOffset<bfloat16_t>(WIN * D, uXWinBf);
  auto xWinFp   = buf.GetWithOffset<float>(WIN * D, uXWinFp);
  auto dyBf     = buf.GetWithOffset<bfloat16_t>(BT * D, uDyBf);
  auto yBf      = buf.GetWithOffset<bfloat16_t>(BT * D, uYBf);
  auto dzWinFp  = buf.GetWithOffset<float>(WIN * D, uDzWinFp);
  auto zSiluFp  = buf.GetWithOffset<float>(BT * D, uZSiluFp);
  auto tmp1     = buf.GetWithOffset<float>(BT * D, uTmp1);
  auto tmp2     = buf.GetWithOffset<float>(BT * D, uTmp2);
  auto outBf    = buf.GetWithOffset<bfloat16_t>(BT * D, uOutBf);
  auto rstdVec  = buf.GetWithOffset<float>(BT, uRstdVec);
  auto dotVec   = buf.GetWithOffset<float>(BT, uDotVec);
  auto brcbBuf  = buf.GetWithOffset<float>(BT * 8U, uBrcb);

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

  const uint32_t totalChains = 3U * headCount;
  const uint32_t numBlocks = (S + BT - 1U) / BT;

  for (uint32_t chain = logicalWorker; chain < totalChains; chain += logicalWorkers) {
    const uint32_t which = chain / headCount;
    const uint32_t h = headOffset + (chain % headCount);

    // Load conv weights [128, 4] BF16 -> transpose to wTapFp[4, 128] FP32
    GlobalTensor<bfloat16_t> wGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) + static_cast<uint64_t>(h) * 512ULL, 512U);
    DataCopy(wRawBf, wGm, 512U);
    Duplicate(dwTapFp, 0.0f, 512U);
    // Initialize 3 carry rows at top of dzWinFp (rows 32, 33, 34) to 0
    Duplicate(dzWinFp[BT * D], 0.0f, 3U * D);
    PipeBarrier<PIPE_ALL>();
    Cast(wRawFp, wRawBf, RoundMode::CAST_NONE, 512U);
    PipeBarrier<PIPE_V>();
    for (uint32_t tap = 0U; tap < 4U; ++tap) {
      Gather(wTapFp[tap * D], wRawFp, gatherOf, static_cast<uint32_t>(tap * sizeof(float)), D);
    }
    PipeBarrier<PIPE_V>();

    __gm__ bfloat16_t *dyBase = reinterpret_cast<__gm__ bfloat16_t *>(dyAddrs[which]) + static_cast<uint64_t>(h) * S * D;
    __gm__ bfloat16_t *xBase  = reinterpret_cast<__gm__ bfloat16_t *>(xAddrs[which])  + static_cast<uint64_t>(h) * D;
    __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]) + static_cast<uint64_t>(h) * D;
    __gm__ bfloat16_t *yBase  = (yAddrs[which] != nullptr)
        ? (reinterpret_cast<__gm__ bfloat16_t *>(yAddrs[which]) + static_cast<uint64_t>(h) * S * D)
        : nullptr;
    __gm__ float *rstdBase = (rstdAddrs[which] != nullptr)
        ? (reinterpret_cast<__gm__ float *>(rstdAddrs[which]) + static_cast<uint64_t>(h) * S)
        : nullptr;

    // Walk blocks in reverse order so dz[t+1..t+3] is available in dzWinFp[curR..curR+2].
    for (int32_t bi = static_cast<int32_t>(numBlocks) - 1; bi >= 0; --bi) {
      const uint32_t rb = static_cast<uint32_t>(bi);
      const uint32_t rAbs = rb * BT;
      const uint32_t curR = (S - rAbs < BT) ? (S - rAbs) : BT;
      const uint32_t elems = curR * D;

      // Preserve carry from previous (higher-index) block into dzWinFp[curR..curR+2].
      // Note: for the very last block (rb == numBlocks - 1), curR may be < BT, so explicitly zero [curR..curR+2].
      if (bi == static_cast<int32_t>(numBlocks) - 1) {
        Duplicate(dzWinFp[curR * D], 0.0f, 3U * D);
      } else {
        // Carry rows are currently at dzWinFp[0..2] from block (bi+1)! Copy them to dzWinFp[curR..curR+2]
        // BEFORE overwriting dzWinFp[0..curR-1]. Notice curR == BT == 32 for all bi < numBlocks - 1!
        Adds(dzWinFp[curR * D], dzWinFp, 0.0f, 3U * D);
      }
      PipeBarrier<PIPE_V>();

      // Load x window [rAbs - 3 .. rAbs + curR - 1] into xWinFp[0 .. curR + 2]
      const uint32_t validHist = (rAbs >= 3U) ? 3U : rAbs;
      const uint32_t zeroHist = 3U - validHist;
      const uint32_t loadStart = rAbs - validHist;
      const uint32_t loadRows = validHist + curR;

      GlobalTensor<bfloat16_t> xGm, dyGm, yGm, dxGm;
      xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(loadStart) * totalHeads * D,
                          static_cast<uint64_t>(loadRows) * totalHeads * D);
      dyGm.SetGlobalBuffer(dyBase + static_cast<uint64_t>(rAbs) * D, elems);
      dxGm.SetGlobalBuffer(dxBase + static_cast<uint64_t>(rAbs) * totalHeads * D,
                           static_cast<uint64_t>(curR) * totalHeads * D);

      DataCopyParams xLoadP{static_cast<uint16_t>(loadRows), rowBlocks32B, tokStride32B, 0};
      DataCopy(xWinBf[zeroHist * D], xGm, xLoadP);
      DataCopy(dyBf, dyGm, elems);
      if (which < 2U) {
        yGm.SetGlobalBuffer(yBase + static_cast<uint64_t>(rAbs) * D, elems);
        DataCopy(yBf, yGm, elems);
        GlobalTensor<float> rGm;
        rGm.SetGlobalBuffer(rstdBase + rAbs, curR);
        DataCopyExtParams rExt{1, static_cast<uint32_t>(curR * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> rPad{false, 0, 0, 0.0f};
        DataCopyPad(rstdVec, rGm, rExt, rPad);
      }
      PipeBarrier<PIPE_ALL>();

      if (zeroHist > 0U) {
        if (hasConvState && convStateInAddr != nullptr && rAbs == 0U) {
          GlobalTensor<bfloat16_t> cGm;
          cGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ bfloat16_t *>(convStateInAddr) +
              ((static_cast<uint64_t>(h) * 3ULL + which) * 3ULL) * D,
              3U * D);
          DataCopy(xWinBf, cGm, 3U * D);
          PipeBarrier<PIPE_ALL>();
          Cast(xWinFp, xWinBf, RoundMode::CAST_NONE, 3U * D);
        } else {
          Duplicate(xWinFp, 0.0f, zeroHist * D);
        }
      }
      Cast(xWinFp[zeroHist * D], xWinBf[zeroHist * D], RoundMode::CAST_NONE, loadRows * D);
      Cast(tmp1, dyBf, RoundMode::CAST_NONE, elems);  // tmp1 = dy
      PipeBarrier<PIPE_V>();

      // Step 1: L2Norm backward (Q/K only) -> tmp1 = ds
      if (which < 2U) {
        Cast(tmp2, yBf, RoundMode::CAST_NONE, elems);  // tmp2 = y = qNorm/kNorm
        PipeBarrier<PIPE_V>();
        Mul(zSiluFp, tmp2, tmp1, elems);  // zSiluFp = y * dy
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
        Add(zSiluFp, zSiluFp, zSiluFp[64], 64, static_cast<uint8_t>(curR), foldP);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dotVec, zSiluFp, 64, static_cast<int32_t>(curR), 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Brcb(brcbBuf, dotVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
        Mul(tmp2, tmp2, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
        Mul(tmp2[64], tmp2[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
        PipeBarrier<PIPE_V>();
        Sub(tmp1, tmp1, tmp2, elems);  // dy - y * dot
        Brcb(brcbBuf, rstdVec, static_cast<uint8_t>((curR + 7U) / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(tmp1, tmp1, brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
        Mul(tmp1[64], tmp1[64], brcbBuf, 64, static_cast<uint8_t>(curR), scaleP);
        PipeBarrier<PIPE_V>();
      }

      // Check whether this block touches any varlen segment boundary in [rAbs - 3 .. rAbs + curR + 2].
      bool hasSegBoundary = false;
      uint32_t blockSegStart = 0U;
      uint32_t blockSegEnd = S;
      if (isVarLen && seqNum > 1U) {
        const uint32_t sIdx = FindSegmentIndexBwd(cuGm, seqNum, rAbs);
        blockSegStart = static_cast<uint32_t>(cuGm[sIdx]);
        blockSegEnd = static_cast<uint32_t>(cuGm[sIdx + 1U]);
        const uint32_t winLo = (rAbs >= 3U) ? (rAbs - 3U) : 0U;
        const uint32_t winHi = rAbs + curR + 3U;
        if (winLo < blockSegStart || winHi > blockSegEnd) {
          hasSegBoundary = true;
        }
      }

      // Step 2: Recompute z[r] = sum_{tap=0..3} w[tap] * x_masked[r + tap] into zSiluFp
      if (!hasSegBoundary) {
        // Fast vectorized path: no segment boundary inside [rAbs-3 .. rAbs+curR+2].
        BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
        Mul(zSiluFp, xWinFp[3U * D], wTapFp[3U * D], 64, static_cast<uint8_t>(curR), wMul);
        Mul(zSiluFp[64], xWinFp[3U * D + 64U], wTapFp[3U * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
        PipeBarrier<PIPE_V>();
        for (uint32_t tap = 0U; tap < 3U; ++tap) {
          Mul(tmp2, xWinFp[tap * D], wTapFp[tap * D], 64, static_cast<uint8_t>(curR), wMul);
          Mul(tmp2[64], xWinFp[tap * D + 64U], wTapFp[tap * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
          PipeBarrier<PIPE_V>();
          Add(zSiluFp, zSiluFp, tmp2, elems);
          PipeBarrier<PIPE_V>();
        }
      } else {
        // Exact per-row varlen causal masking for z[r]
        Duplicate(zSiluFp, 0.0f, elems);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < curR; ++r) {
          const uint32_t tok = rAbs + r;
          const uint32_t sIdx = FindSegmentIndexBwd(cuGm, seqNum, tok);
          const uint32_t segStart = static_cast<uint32_t>(cuGm[sIdx]);
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            const uint32_t lag = 3U - tap;
            if (tok >= segStart + lag || (hasConvState && segStart == 0U)) {
              Mul(tmp2, xWinFp[(r + tap) * D], wTapFp[tap * D], D);
              PipeBarrier<PIPE_V>();
              Add(zSiluFp[r * D], zSiluFp[r * D], tmp2, D);
              PipeBarrier<PIPE_V>();
            }
          }
        }
      }

      // Match forward BF16 rounding of z before SiLU!
      Cast(outBf, zSiluFp, RoundMode::CAST_RINT, elems);
      PipeBarrier<PIPE_V>();
      Cast(zSiluFp, outBf, RoundMode::CAST_NONE, elems);
      PipeBarrier<PIPE_V>();

      // Step 3: SiLU backward: dz = ds * sig * (1 + z * (1 - sig)) -> store in dzWinFp[0..curR-1]
      // Compute sig in tmp2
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
      // dzWinFp = 1 - sig
      Duplicate(dzWinFp, 1.0f, elems);
      PipeBarrier<PIPE_V>();
      Sub(dzWinFp, dzWinFp, tmp2, elems);
      PipeBarrier<PIPE_V>();
      // dzWinFp = 1 + z * (1 - sig)
      Mul(dzWinFp, dzWinFp, zSiluFp, elems);
      PipeBarrier<PIPE_V>();
      Adds(dzWinFp, dzWinFp, 1.0f, elems);
      PipeBarrier<PIPE_V>();
      // dzWinFp = ds * sig * (1 + z * (1 - sig))
      Mul(dzWinFp, dzWinFp, tmp2, elems);
      PipeBarrier<PIPE_V>();
      Mul(dzWinFp, dzWinFp, tmp1, elems);
      PipeBarrier<PIPE_V>();

      // Step 4: Accumulate dwTapFp[tap, d] += sum_{r=0..curR-1} dz[r, d] * x_masked[r + tap, d]
      // AND compute dx[r, d] = sum_{tap=0..3} w[tap, d] * dz_masked[r + (3 - tap), d] -> zSiluFp
      if (!hasSegBoundary) {
        // Fast vectorized dw accumulation & dx calculation
        for (uint32_t tap = 0U; tap < 4U; ++tap) {
          Mul(tmp2, dzWinFp, xWinFp[tap * D], elems);
          PipeBarrier<PIPE_V>();
          for (uint32_t r = 0U; r < curR; ++r) {
            Add(dwTapFp[tap * D], dwTapFp[tap * D], tmp2[r * D], D);
            PipeBarrier<PIPE_V>();
          }
          PipeBarrier<PIPE_V>();
        }

        BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
        // tap = 3 (offset 0)
        Mul(zSiluFp, dzWinFp, wTapFp[3U * D], 64, static_cast<uint8_t>(curR), wMul);
        Mul(zSiluFp[64], dzWinFp[64], wTapFp[3U * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
        PipeBarrier<PIPE_V>();
        // tap = 2 (offset 1), tap = 1 (offset 2), tap = 0 (offset 3)
        for (uint32_t off = 1U; off <= 3U; ++off) {
          const uint32_t tap = 3U - off;
          Mul(tmp2, dzWinFp[off * D], wTapFp[tap * D], 64, static_cast<uint8_t>(curR), wMul);
          Mul(tmp2[64], dzWinFp[off * D + 64U], wTapFp[tap * D + 64U], 64, static_cast<uint8_t>(curR), wMul);
          PipeBarrier<PIPE_V>();
          Add(zSiluFp, zSiluFp, tmp2, elems);
          PipeBarrier<PIPE_V>();
        }
      } else {
        // Exact per-row varlen masking for both dw and dx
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
              Mul(tmp2, dzWinFp[r * D], xWinFp[(r + tap) * D], D);
              PipeBarrier<PIPE_V>();
              Add(dwTapFp[tap * D], dwTapFp[tap * D], tmp2, D);
              PipeBarrier<PIPE_V>();
            }
            if (tok + lag < segEnd) {
              Mul(tmp2, dzWinFp[(r + lag) * D], wTapFp[tap * D], D);
              PipeBarrier<PIPE_V>();
              Add(zSiluFp[r * D], zSiluFp[r * D], tmp2, D);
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
        if (keepRows > 0U) {
          GlobalTensor<float> dzOutGm;
          dzOutGm.SetGlobalBuffer(dzOutBase, keepRows * D);
          PipeBarrier<PIPE_ALL>();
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

      Cast(outBf, zSiluFp, RoundMode::CAST_RINT, elems);
      PipeBarrier<PIPE_ALL>();
      DataCopyParams dxOutP{static_cast<uint16_t>(curR), rowBlocks32B, 0, tokStride32B};
      DataCopy(dxGm, outBf, dxOutP);
      PipeBarrier<PIPE_ALL>();
    }

    // Transpose dwTapFp [4, 128] -> dwOutFp [128, 4] and store FP32 to GM
    for (uint32_t d = 0U; d < D; ++d) {
      dwOutFp.SetValue(d * 4U + 0U, dwTapFp.GetValue(0U * D + d));
      dwOutFp.SetValue(d * 4U + 1U, dwTapFp.GetValue(1U * D + d));
      dwOutFp.SetValue(d * 4U + 2U, dwTapFp.GetValue(2U * D + d));
      dwOutFp.SetValue(d * 4U + 3U, dwTapFp.GetValue(3U * D + d));
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> dwGm;
    dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dwAddrs[which]) + static_cast<uint64_t>(h) * 512ULL, 512U);
    DataCopy(dwGm, dwOutFp, 512U);
    PipeBarrier<PIPE_ALL>();
  }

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

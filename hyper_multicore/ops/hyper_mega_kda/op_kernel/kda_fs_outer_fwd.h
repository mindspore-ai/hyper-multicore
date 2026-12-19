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

__aicore__ inline void IssueConvPassALoad(
    AscendC::LocalTensor<bfloat16_t> dstBuf,
    GM_ADDR *srcAddrs, GM_ADDR convStateInAddr,
    uint32_t taskIdx, uint32_t numRowBlocks, uint32_t numHeadGroups,
    uint32_t headOffset, uint32_t totalHeads, uint32_t S, uint32_t HT,
    bool hasConvState, uint16_t rowBlocks32B, uint16_t htBlocks32B, uint16_t htTokStride32B,
    TEventID evM2V) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  const uint32_t rb = taskIdx % numRowBlocks;
  const uint32_t tmpIdx = taskIdx / numRowBlocks;
  const uint32_t hg = tmpIdx % numHeadGroups;
  const uint32_t which = tmpIdx / numHeadGroups;
  const uint32_t hBase = headOffset + hg * HT;
  const uint32_t rStart = rb * BT;
  const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
  __gm__ bfloat16_t *srcBase = reinterpret_cast<__gm__ bfloat16_t *>(srcAddrs[which]);

  if (rStart >= 3U) {
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(
        srcBase + static_cast<uint64_t>(rStart - 3U) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
        static_cast<uint64_t>(curT + 3U) * totalHeads * D);
    DataCopyParams p{static_cast<uint16_t>(curT + 3U), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
    DataCopy(dstBuf, sGm, p);
  } else {
    if (hasConvState && convStateInAddr != nullptr) {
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
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(
        srcBase + static_cast<uint64_t>(hBase) * D,
        static_cast<uint64_t>(curT) * totalHeads * D);
    DataCopyParams p{static_cast<uint16_t>(curT), htBlocks32B, htTokStride32B, static_cast<uint16_t>(0U)};
    DataCopy(dstBuf[3U * HT * D], sGm, p);
  }
  SetFlag<HardEvent::MTE2_V>(evM2V);
}

__aicore__ inline void IssueGRepackLoad(
    AscendC::LocalTensor<bfloat16_t> dstBuf,
    __gm__ bfloat16_t *gSrcBase,
    uint32_t taskIdx, uint32_t numRowBlocks, uint32_t headOffset,
    uint32_t totalHeads, uint32_t S, uint32_t HT_G,
    uint16_t gLoadBlocks, uint16_t gLoadStride,
    TEventID evM2M3) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t BT = 32U;
  const uint32_t rb = taskIdx % numRowBlocks;
  const uint32_t hBase = headOffset + (taskIdx / numRowBlocks) * HT_G;
  const uint32_t rStart = rb * BT;
  const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
  GlobalTensor<bfloat16_t> sGm;
  sGm.SetGlobalBuffer(
      gSrcBase + static_cast<uint64_t>(rStart) * totalHeads * D + static_cast<uint64_t>(hBase) * D,
      static_cast<uint64_t>(curT) * totalHeads * D);
  DataCopyParams p{static_cast<uint16_t>(curT), gLoadBlocks, gLoadStride, static_cast<uint16_t>(0U)};
  DataCopy(dstBuf, sGm, p);
  SetFlag<HardEvent::MTE2_MTE3>(evM2M3);
}

// Fast Pure-AIV ShortConv1d (4-tap causal, BT=32) + SiLU + Q/K L2Norm + G/Beta head-major repack.
// Optimizations:
// - Pass A: HT=4 contiguous-head coalesced MTE2 loads (1024B bursts) + strided Cast extraction +
//           Ping-Pong double-buffered MTE2 || Vector || MTE3 (HardEvent, zero inner PIPE_ALL).
// - Pass B: HT_G=8 coalesced MTE2 loads (2048B bursts) + UB-strided contiguous MTE3 writes + Ping-Pong.
// - Pass C: Coalesced MTE2 DataCopyPad for BetaRepack.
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
  constexpr uint32_t MAX_HT = 4U;
  const uint32_t HT = ((headCount & 3U) == 0U && (totalHeads & 3U) == 0U) ? 4U : 1U;
  const uint16_t rowBlocks32B = static_cast<uint16_t>((D * sizeof(bfloat16_t)) / 32U);  // 8
  const uint16_t htBlocks32B = static_cast<uint16_t>(HT * rowBlocks32B);
  const uint16_t htTokStride32B = static_cast<uint16_t>((totalHeads - HT) * rowBlocks32B);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // UB layout (~155 KiB, well within 192 KiB UB; reused as 2x64 KiB Ping-Pong in Pass B):
  const uint32_t uInBf0   = 0U;                     // 35 * 4 * 128 * 2B = 35840B -> align 36864B
  const uint32_t uInBf1   = uInBf0   + 36864U;      // 36864B
  const uint32_t uInFp    = uInBf1   + 36864U;      // 35 * 128 * 4B = 17920B -> align 18432B
  const uint32_t uAcc     = uInFp    + 18432U;      // 32 * 128 * 4B = 16384B
  const uint32_t uTmp     = uAcc     + 16384U;      // 32 * 128 * 4B = 16384B
  const uint32_t uOutBf0  = uTmp     + 16384U;      // 32 * 128 * 2B = 8192B
  const uint32_t uOutBf1  = uOutBf0  + 8192U;       // 8192B
  const uint32_t uWTapFp  = uOutBf1  + 8192U;       // 4 * 4 * 128 * 4B = 8192B
  const uint32_t uWrawBf  = uWTapFp  + 8192U;       // 4 * 512 * 2B = 4096B
  const uint32_t uWrawFp  = uWrawBf  + 4096U;       // 512 * 4B = 2048B
  const uint32_t uGatherO = uWrawFp  + 2048U;       // 128 * 4B = 512B
  const uint32_t uNormV0  = uGatherO + 512U;        // 32 * 4B = 128B
  const uint32_t uNormV1  = uNormV0  + 128U;        // 32 * 4B = 128B
  const uint32_t uNormBr  = uNormV1  + 128U;        // 32 * 8 * 4B = 1024B
  pipe.InitBuffer(buf, uNormBr + 1024U + 512U);     // ~159 KiB

  auto inBf0    = buf.GetWithOffset<bfloat16_t>(WIN * MAX_HT * D, uInBf0);
  auto inBf1    = buf.GetWithOffset<bfloat16_t>(WIN * MAX_HT * D, uInBf1);
  auto inFp     = buf.GetWithOffset<float>(WIN * D, uInFp);
  auto acc      = buf.GetWithOffset<float>(BT * D, uAcc);
  auto tmp      = buf.GetWithOffset<float>(BT * D, uTmp);
  auto outBf0   = buf.GetWithOffset<bfloat16_t>(BT * D, uOutBf0);
  auto outBf1   = buf.GetWithOffset<bfloat16_t>(BT * D, uOutBf1);
  auto wTapAll  = buf.GetWithOffset<float>(MAX_HT * 512U, uWTapFp);
  auto wRawBf   = buf.GetWithOffset<bfloat16_t>(MAX_HT * 512U, uWrawBf);
  auto wRawFp   = buf.GetWithOffset<float>(512U, uWrawFp);
  auto gatherOf = buf.GetWithOffset<uint32_t>(128U, uGatherO);
  auto normV0   = buf.GetWithOffset<float>(32U, uNormV0);
  auto normV1   = buf.GetWithOffset<float>(32U, uNormV1);
  auto normBrcb = buf.GetWithOffset<float>(BT * 8U, uNormBr);

  for (uint32_t i = 0U; i < D; ++i) {
    gatherOf.SetValue(i, i * 4U * sizeof(float));
  }
  PipeBarrier<PIPE_ALL>();

  const __gm__ int64_t *cuGm = isVarLen ? reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr) : nullptr;
  GM_ADDR srcAddrs[3]  = {qInAddr, kInAddr, vInAddr};
  GM_ADDR wAddrs[3]    = {wConvQAddr, wConvKAddr, wConvVAddr};
  GM_ADDR dstAddrs[3]  = {qNormOutAddr, kNormOutAddr, vConvOutAddr};
  GM_ADDR rstdAddrs[3] = {qRstdOutAddr, kRstdOutAddr, nullptr};

  // --- Pass A: ShortConv1d + SiLU + Q/K L2Norm (HT-head coalesced, Ping-Pong MTE2 || V || MTE3) ---
  const uint32_t numHeadGroups = headCount / HT;
  const uint32_t numRowBlocks = (S + BT - 1U) / BT;
  const uint32_t totalConvTasks = 3U * numHeadGroups * numRowBlocks;
  const uint32_t basePerW = totalConvTasks / logicalWorkers;
  const uint32_t remW = totalConvTasks % logicalWorkers;
  const uint32_t taskBegin = logicalWorker * basePerW + (logicalWorker < remW ? logicalWorker : remW);
  const uint32_t myTasks = basePerW + (logicalWorker < remW ? 1U : 0U);

  if (myTasks > 0U) {
    TEventID evInM2V[2]  = {pipe.AllocEventID<HardEvent::MTE2_V>(), pipe.AllocEventID<HardEvent::MTE2_V>()};
    TEventID evInVM2[2]  = {pipe.AllocEventID<HardEvent::V_MTE2>(), pipe.AllocEventID<HardEvent::V_MTE2>()};
    TEventID evOutVM3[2] = {pipe.AllocEventID<HardEvent::V_MTE3>(), pipe.AllocEventID<HardEvent::V_MTE3>()};
    TEventID evOutM3V[2] = {pipe.AllocEventID<HardEvent::MTE3_V>(), pipe.AllocEventID<HardEvent::MTE3_V>()};



    SetFlag<HardEvent::V_MTE2>(evInVM2[0]);
    SetFlag<HardEvent::V_MTE2>(evInVM2[1]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    SetFlag<HardEvent::MTE3_V>(evOutM3V[1]);

    // Pre-issue load for iteration 0
    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    IssueConvPassALoad(inBf0, srcAddrs, convStateInAddr, taskBegin, numRowBlocks, numHeadGroups,
                       headOffset, totalHeads, S, HT, hasConvState, rowBlocks32B, htBlocks32B,
                       htTokStride32B, evInM2V[0]);

    uint32_t cachedWhich = 3U;
    uint32_t cachedHg = 0xFFFFFFFFU;
    const UnaryRepeatParams extractP{1, 1, 16, static_cast<uint8_t>(HT * 8U)};
    const BinaryRepeatParams tapP{1, 1, 1, 16, 16, 0};
    const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};

    for (uint32_t idx = 0U; idx < myTasks; ++idx) {
      const uint32_t task = taskBegin + idx;
      const uint32_t curSlot = idx & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;

      const uint32_t rb = task % numRowBlocks;
      const uint32_t tmpIdx = task / numRowBlocks;
      const uint32_t hg = tmpIdx % numHeadGroups;
      const uint32_t which = tmpIdx / numHeadGroups;
      const uint32_t hBase = headOffset + hg * HT;
      const uint32_t rStart = rb * BT;
      const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
      const uint32_t elems = curT * D;

      // Prefetch next input tile into nextSlot BEFORE waiting on curSlot compute!
      if (idx + 1U < myTasks) {
        WaitFlag<HardEvent::V_MTE2>(evInVM2[nextSlot]);
        IssueConvPassALoad((nextSlot == 0U) ? inBf0 : inBf1, srcAddrs, convStateInAddr, task + 1U,
                           numRowBlocks, numHeadGroups, headOffset, totalHeads, S, HT, hasConvState,
                           rowBlocks32B, htBlocks32B, htTokStride32B, evInM2V[nextSlot]);
      }

      if (which != cachedWhich || hg != cachedHg) {
        GlobalTensor<bfloat16_t> wGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) +
                            static_cast<uint64_t>(hBase) * D * 4ULL, HT * D * 4U);
        DataCopy(wRawBf, wGm, HT * D * 4U);
        TEventID evW = pipe.AllocEventID<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE2_V>(evW);
        WaitFlag<HardEvent::MTE2_V>(evW);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(evW);
        for (uint32_t hi = 0U; hi < HT; ++hi) {
          Cast(wRawFp, wRawBf[hi * 512U], RoundMode::CAST_NONE, D * 4U);
          PipeBarrier<PIPE_V>();
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            Gather(wTapAll[hi * 512U + tap * D], wRawFp, gatherOf, tap * sizeof(float), D);
          }
          PipeBarrier<PIPE_V>();
        }
        cachedWhich = which;
        cachedHg = hg;
      }

      WaitFlag<HardEvent::MTE2_V>(evInM2V[curSlot]);
      auto inBfCur = (curSlot == 0U) ? inBf0 : inBf1;

      if (storeFinalConv && finalConvOutAddr != nullptr && rb + 1U == numRowBlocks) {
        PipeBarrier<PIPE_ALL>();
        DataCopyParams fcStoreP{static_cast<uint16_t>(3U), rowBlocks32B, static_cast<uint16_t>((HT - 1U) * rowBlocks32B), static_cast<uint16_t>(0U)};
        for (uint32_t hi = 0U; hi < HT; ++hi) {
          GlobalTensor<bfloat16_t> fcGm;
          fcGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ bfloat16_t *>(finalConvOutAddr) +
              ((static_cast<uint64_t>(hBase + hi) * 3ULL + which) * 3ULL) * D,
              3U * D);
          DataCopy(fcGm, inBfCur[curT * HT * D + hi * D], fcStoreP);
        }
        PipeBarrier<PIPE_ALL>();
      }

      for (uint32_t hi = 0U; hi < HT; ++hi) {
        const uint32_t h = hBase + hi;
        const uint32_t outSlot = (idx * HT + hi) & 1U;
        auto outBfCur = (outSlot == 0U) ? outBf0 : outBf1;
        auto normCur = (outSlot == 0U) ? normV0 : normV1;
        auto wTapFp = wTapAll[hi * 512U];

        // Extract head hi directly from [WIN, HT, 128] BF16 -> [WIN, 128] FP32
        if (rStart >= 3U || (hasConvState && convStateInAddr != nullptr)) {
          Cast(inFp,     inBfCur[hi * D],       RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curT + 3U), extractP);
          Cast(inFp[64], inBfCur[hi * D + 64U], RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curT + 3U), extractP);
        } else {
          Duplicate(inFp, 0.0f, 3U * D);
          Cast(inFp[3U * D],      inBfCur[3U * HT * D + hi * D],       RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curT), extractP);
          Cast(inFp[3U * D + 64], inBfCur[3U * HT * D + hi * D + 64U], RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(curT), extractP);
        }
        if (hi + 1U == HT) {
          // Release curSlot input buffer IMMEDIATELY so MTE2 can prefetch idx+2 during compute!
          SetFlag<HardEvent::V_MTE2>(evInVM2[curSlot]);
        }
        PipeBarrier<PIPE_V>();

        // 4-tap causal ShortConv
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

        // Wait on outSlot before using outBfCur as temporary BF16-rounding scratch & output buffer!
        WaitFlag<HardEvent::MTE3_V>(evOutM3V[outSlot]);

        Cast(outBfCur, acc, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(acc, outBfCur, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();

        // SiLU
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
          Cast(outBfCur, acc, RoundMode::CAST_RINT, elems);
          PipeBarrier<PIPE_V>();
          Cast(acc, outBfCur, RoundMode::CAST_NONE, elems);
          PipeBarrier<PIPE_V>();

          Mul(tmp, acc, acc, elems);
          PipeBarrier<PIPE_V>();
          Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(curT), foldP);
          PipeBarrier<PIPE_V>();
          WholeReduceSum(normCur, tmp, 64, static_cast<int32_t>(curT), 1, 1, 16);
          PipeBarrier<PIPE_V>();
          Adds(normCur, normCur, qkEps, curT);
          PipeBarrier<PIPE_V>();
          Sqrt(normCur, normCur, curT);
          PipeBarrier<PIPE_V>();
          Duplicate(tmp, 1.0f, curT);
          PipeBarrier<PIPE_V>();
          Div(normCur, tmp, normCur, curT);
          PipeBarrier<PIPE_V>();

          Brcb(normBrcb, normCur, static_cast<uint8_t>((curT + 7U) / 8U), {1, 8});
          PipeBarrier<PIPE_V>();
          Mul(acc, acc, normBrcb, 64, static_cast<uint8_t>(curT), scaleP);
          Mul(acc[64], acc[64], normBrcb, 64, static_cast<uint8_t>(curT), scaleP);
          PipeBarrier<PIPE_V>();
        }

        Cast(outBfCur, acc, RoundMode::CAST_RINT, elems);
        SetFlag<HardEvent::V_MTE3>(evOutVM3[outSlot]);
        WaitFlag<HardEvent::V_MTE3>(evOutVM3[outSlot]);

        GlobalTensor<bfloat16_t> dGm;
        dGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(dstAddrs[which]) +
            (static_cast<uint64_t>(h) * S + rStart) * D,
            elems);
        DataCopy(dGm, outBfCur, elems);
        if ((which == 0U || which == 1U) && rstdAddrs[which] != nullptr) {
          GlobalTensor<float> rGm;
          rGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(rstdAddrs[which]) + static_cast<uint64_t>(h) * S + rStart,
              curT);
          DataCopyExtParams rExt{1, static_cast<uint32_t>(curT * sizeof(float)), 0, 0, 0};
          DataCopyPad(rGm, normCur, rExt);
        }
        SetFlag<HardEvent::MTE3_V>(evOutM3V[outSlot]);
      }
    }

    // Drain outstanding Ping-Pong flags cleanly
    WaitFlag<HardEvent::V_MTE2>(evInVM2[0]);
    WaitFlag<HardEvent::V_MTE2>(evInVM2[1]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutM3V[1]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[0]);
    pipe.ReleaseEventID<HardEvent::MTE2_V>(evInM2V[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE2>(evInVM2[1]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[0]);
    pipe.ReleaseEventID<HardEvent::V_MTE3>(evOutVM3[1]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[0]);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(evOutM3V[1]);
    PipeBarrier<PIPE_ALL>();
  }

  // --- Pass B: Coalesced Multi-Head Ping-Pong Repack g_in [S, H, 128] -> gHm [H, S, 128] ---
  // Reuses first 128 KiB of buf as 2 x 64 KiB Ping-Pong buffers (HT_G=8 -> 2048B HBM read bursts!).
  const uint32_t HT_G = ((headCount & 7U) == 0U && (totalHeads & 7U) == 0U) ? 8U
                        : (((headCount & 3U) == 0U && (totalHeads & 3U) == 0U) ? 4U : 1U);
  const uint32_t numGHeadGroups = headCount / HT_G;
  const uint32_t totalGTasks = numGHeadGroups * numRowBlocks;
  const uint32_t gBasePerW = totalGTasks / logicalWorkers;
  const uint32_t gRemW = totalGTasks % logicalWorkers;
  const uint32_t gTaskBegin = logicalWorker * gBasePerW + (logicalWorker < gRemW ? logicalWorker : gRemW);
  const uint32_t myGTasks = gBasePerW + (logicalWorker < gRemW ? 1U : 0U);

  if (myGTasks > 0U) {
    auto gBuf0 = buf.GetWithOffset<bfloat16_t>(BT * 8U * D, 0U);
    auto gBuf1 = buf.GetWithOffset<bfloat16_t>(BT * 8U * D, 65536U);
    __gm__ bfloat16_t *gSrcBase = reinterpret_cast<__gm__ bfloat16_t *>(gInAddr);
    __gm__ bfloat16_t *gDstBase = reinterpret_cast<__gm__ bfloat16_t *>(gHmOutAddr);
    const uint16_t gLoadBlocks = static_cast<uint16_t>(HT_G * rowBlocks32B);
    const uint16_t gLoadStride = static_cast<uint16_t>((totalHeads - HT_G) * rowBlocks32B);
    const uint16_t gStoreSrcStride = static_cast<uint16_t>((HT_G - 1U) * rowBlocks32B);

    TEventID evM2M3[2] = {pipe.AllocEventID<HardEvent::MTE2_MTE3>(), pipe.AllocEventID<HardEvent::MTE2_MTE3>()};
    TEventID evM3M2[2] = {pipe.AllocEventID<HardEvent::MTE3_MTE2>(), pipe.AllocEventID<HardEvent::MTE3_MTE2>()};
    SetFlag<HardEvent::MTE3_MTE2>(evM3M2[0]);
    SetFlag<HardEvent::MTE3_MTE2>(evM3M2[1]);



    WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[0]);
    IssueGRepackLoad(gBuf0, gSrcBase, gTaskBegin, numRowBlocks, headOffset, totalHeads, S,
                     HT_G, gLoadBlocks, gLoadStride, evM2M3[0]);

    for (uint32_t idx = 0U; idx < myGTasks; ++idx) {
      const uint32_t task = gTaskBegin + idx;
      const uint32_t curSlot = idx & 1U;
      const uint32_t nextSlot = curSlot ^ 1U;
      if (idx + 1U < myGTasks) {
        WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[nextSlot]);
        IssueGRepackLoad((nextSlot == 0U) ? gBuf0 : gBuf1, gSrcBase, task + 1U, numRowBlocks,
                         headOffset, totalHeads, S, HT_G, gLoadBlocks, gLoadStride, evM2M3[nextSlot]);
      }
      const uint32_t rb = task % numRowBlocks;
      const uint32_t hBase = headOffset + (task / numRowBlocks) * HT_G;
      const uint32_t rStart = rb * BT;
      const uint32_t curT = (S - rStart < BT) ? (S - rStart) : BT;
      auto gCur = (curSlot == 0U) ? gBuf0 : gBuf1;

      WaitFlag<HardEvent::MTE2_MTE3>(evM2M3[curSlot]);
      DataCopyParams outP{static_cast<uint16_t>(curT), rowBlocks32B, gStoreSrcStride, 0};
      for (uint32_t hi = 0U; hi < HT_G; ++hi) {
        GlobalTensor<bfloat16_t> dGm;
        dGm.SetGlobalBuffer(gDstBase + (static_cast<uint64_t>(hBase + hi) * S + rStart) * D, curT * D);
        DataCopy(dGm, gCur[hi * D], outP);
      }
      SetFlag<HardEvent::MTE3_MTE2>(evM3M2[curSlot]);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[0]);
    WaitFlag<HardEvent::MTE3_MTE2>(evM3M2[1]);
    pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(evM2M3[0]);
    pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(evM2M3[1]);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evM3M2[0]);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evM3M2[1]);
    PipeBarrier<PIPE_ALL>();
  }

  // --- Pass C: Coalesced UB BetaRepack beta_in [S, H] -> betaHm [H, S] ---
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

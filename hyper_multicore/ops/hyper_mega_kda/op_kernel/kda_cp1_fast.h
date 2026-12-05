/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 *
 * Unified Zero-Overhead Fast Path for HyperMegaKda (CP=1 + CP>1 ALLGATHER & PREFIX_SUM):
 *   Phase 0:   SHMEM Startup Dissemination Barrier + 36KB Causal Conv Halo P2P (CP>1 only)
 *   Phase 1:   40-AIV Contiguous 4-Head Row-Tiled ShortConv1d + SiLU + Q/K L2Norm (with Halo)
 *   Phase 2:   20-AIC <-> 40-AIV Double-Buffered L2-Ring-Buffer FusedPrepare
 *              (PreGate + IntraCube + TriDiag16 + Cube Neumann/Schur WY in ONE pass!)
 *   Phase 3A:  Pass-1: Rank 0 runs 1-pass FusedFwdH+FinalizeO+GatedRMSNorm & publishes B_0;
 *              Middle ranks (0 < r < cp-1) run 1:2 InterSummary (B_r, M_r); Rank cp-1 skips!
 *   Phase 3B:  SHMEM State Exchange & 1:2 Cube-Accelerated Merge (ALLGATHER 1-round or PREFIX_SUM log2(CP)-round)
 *   Phase 3C:  Pass-2 (rank >= 1): 1:2 FusedFwdH+FinalizeO+Overlapped GatedRMSNorm from S_excl -> IDX_OUT!
 *   Phase 4:   SHMEM Completion Dissemination Barrier (CP>1 only)
 *
 * ZERO HBM writes for wsSubIn, wsSubOut, wsAkk, wsVbeta, wsKbg, wsH, wsVnew, wsO!
 */
#ifndef HYPER_MEGA_KDA_CP1_FAST_H
#define HYPER_MEGA_KDA_CP1_FAST_H

#include "kda_compute.h"
#include "kda_inter_summary_pair.h"
#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/zero_transition.h"
#include "shmem.h"

namespace MulticoreKda {

// L2-resident per-lane FP32 scratch layout for Phase 2 FusedPrepare (272 KB/lane, 2 lanes, 2 slots = 1088 KB/core)
constexpr uint64_t CP1_PREP_OFF_SUBIN = 0ULL;              // 288 * 128 * 4 = 144 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_SUBOUT = 144ULL * 1024ULL; // 5120 * 4      =  20 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_AKK = 168ULL * 1024ULL;    // 64 * 64 * 4   =  16 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_KBG = 184ULL * 1024ULL;    // 64 * 128 * 4  =  32 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_VBETA = 216ULL * 1024ULL;  // 64 * 128 * 4  =  32 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_TMP64 = 248ULL * 1024ULL;  // 64 * 64 * 4   =  16 KB (FP32)
constexpr uint64_t CP1_PREP_OFF_WORK16 = 264ULL * 1024ULL; // 4 * 16*16 * 4 =   4 KB (FP32)
constexpr uint64_t CP1_PREP_LANE_BYTES = 272ULL * 1024ULL;
constexpr uint64_t CP1_PREP_SLOT_BYTES = 2ULL * CP1_PREP_LANE_BYTES;
constexpr uint64_t CP1_PREP_CORE_BYTES = 2ULL * CP1_PREP_SLOT_BYTES;
static_assert(CP1_PREP_CORE_BYTES >= 2ULL * INTER_SUMMARY_SLOT_BYTES);

// L2-resident per-core FP32 scratch layout for Phase 3 Fused FwdH+FinalizeO+GatedRMSNorm (224 KB <= 384 KB stride)
constexpr uint64_t CP1_FWD_OFF_WS = 0ULL;                  // 64 * 128 * 4  = 32 KB (FP32)
constexpr uint64_t CP1_FWD_OFF_DS = 32ULL * 1024ULL;       // 128 * 128 * 4 = 64 KB (FP32)
constexpr uint64_t CP1_FWD_OFF_H = 96ULL * 1024ULL;        // 128 * 128 * 4 = 64 KB (FP32)
constexpr uint64_t CP1_FWD_OFF_VN = 160ULL * 1024ULL;      // 64 * 128 * 4  = 32 KB (FP32)
constexpr uint64_t CP1_FWD_OFF_O0 = 192ULL * 1024ULL;      // 64 * 128 * 2  = 16 KB (BF16)
constexpr uint64_t CP1_FWD_OFF_O1 = 208ULL * 1024ULL;      // 64 * 128 * 2  = 16 KB (BF16)

// ---------------------------------------------------------------------------
// SHMEM helpers for CP > 1 Fast Path (AIV only)
// ---------------------------------------------------------------------------
__aicore__ inline void RunFastShmemPutSet(GM_ADDR rb, GM_ADDR sb, GM_ADDR ev, int64_t signalOff,
                                          int32_t gen, int64_t dstByteOff, int64_t srcByteOff,
                                          int64_t nBytes, int64_t dstPe, bool publish) {
  hyper_multicore::PutMemSignalKernel<uint16_t> op;
  op.Init(rb, dstByteOff / 2, sb, srcByteOff / 2, nBytes / 2, ev, signalOff, gen, 0 /*Set*/, dstPe, false, nullptr);
  op.Process(publish);
}

__aicore__ inline int32_t RunFastDisseminationBarrier(GM_ADDR evAddr, const HyperMegaKdaLaunchTilingData *t,
                                                      bool completion) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  const uint32_t cpSize = t->cpSize;
  const uint32_t cpRank = t->cpRank;
  constexpr uint32_t readyStride = 16U;  // 64B cache line
  const uint64_t totalEvInts = t->eventCounterBytes / sizeof(int32_t);
  const uint64_t readyBase = totalEvInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * readyStride;
  __gm__ int32_t *ready = reinterpret_cast<__gm__ int32_t *>(evAddr) + readyBase;
  if (completion) {
    ready += static_cast<uint64_t>(cpSize + 1U) * readyStride;
  }

  GlobalTensor<int32_t> readyState;
  readyState.SetGlobalBuffer(ready, static_cast<uint32_t>((cpSize + 1U) * readyStride));
  const uint32_t genIdx = cpSize * readyStride;
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  const int32_t prevGen = readyState.GetValue(genIdx);
  if (prevGen == INT32_MAX) {
    AscendC::Trap();
  }
  const int32_t gen = prevGen + 1;
  readyState.SetValue(genIdx, gen);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  PipeBarrier<PIPE_ALL>();

  uint32_t round = 0;
  for (uint32_t dist = 1; dist < cpSize; dist <<= 1, ++round) {
    const int target = static_cast<int>((cpRank + dist) % cpSize);
    __gm__ int32_t *roundReady = ready + static_cast<uint64_t>(round) * readyStride;
    aclshmemx_signal_op(roundReady, gen, ACLSHMEM_SIGNAL_SET, target);
    aclshmem_signal_wait_until(roundReady, ACLSHMEM_CMP_GE, gen);
  }
  return gen;
#else
  (void)evAddr;
  (void)t;
  (void)completion;
  return 0;
#endif
}

__aicore__ inline int32_t ReadCurrentReadyGen(GM_ADDR evAddr, const HyperMegaKdaLaunchTilingData *t) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  const uint32_t cpSize = t->cpSize;
  constexpr uint32_t readyStride = 16U;
  const uint64_t totalEvInts = t->eventCounterBytes / sizeof(int32_t);
  const uint64_t readyBase = totalEvInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * readyStride;
  GlobalTensor<int32_t> readyState;
  readyState.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(evAddr) + readyBase,
                             static_cast<uint32_t>((cpSize + 1U) * readyStride));
  const uint32_t genIdx = cpSize * readyStride;
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(readyState[genIdx]);
  return readyState.GetValue(genIdx);
#else
  (void)evAddr;
  (void)t;
  return 0;
#endif
}

// ---------------------------------------------------------------------------
// Phase 0.5 (AIV 0): Direct 3-token Causal Conv Halo P2P (rank -> rank + 1)
// Layout in sendHaloOff / recvHaloOff: [3(Q,K,V), 3(rows), totalHeadDim] BF16
// ---------------------------------------------------------------------------
__aicore__ inline void RunCpFastHaloExchange(uint32_t wid, int32_t gen, GM_ADDR *inputList,
                                             const HyperMegaKdaLaunchTilingData *t) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (wid == 0U) {
    const uint32_t totalHeadDim = t->numHeads * t->headDim;
    const uint32_t elems3 = 3U * totalHeadDim;  // 6144 BF16 (12 KB) for D=2048; 24 KB for D=4096
    GM_ADDR sb = inputList[IDX_SEND_BUF];
    GM_ADDR rb = inputList[IDX_RECV_BUF];
    GM_ADDR ev = inputList[IDX_EVENT];

    if (t->cpRank + 1U < t->cpSize) {
      const uint32_t directIdxs[3] = {IDX_WQ, IDX_WK, IDX_WV};
      for (uint32_t w = 0; w < 3U; ++w) {
        GlobalTensor<bfloat16_t> sGm, dGm;
        sGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputList[directIdxs[w]]) +
                                static_cast<uint64_t>(t->seqLocal - 3U) * totalHeadDim,
                            elems3);
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sb + t->sendHaloOff) + w * elems3, elems3);
        MegaKdaHeadIO::CopyBf16Tiles(dGm, sGm, elems3);
      }
      RunFastShmemPutSet(rb, sb, ev, 0 /*haloSig*/, gen, static_cast<int64_t>(t->recvHaloOff),
                         static_cast<int64_t>(t->sendHaloOff), static_cast<int64_t>(3ULL * elems3 * 2ULL),
                         static_cast<int64_t>(t->cpRank + 1U), true);
    }
    if (t->cpRank > 0U) {
      aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev), ACLSHMEM_CMP_GE, gen);
      if (t->saveForBwd != 0U) {
        const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, t->headDim, t->chunkSize);
        for (uint32_t w = 0; w < 3U; ++w) {
          GlobalTensor<bfloat16_t> sGm, dGm;
          sGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rb + t->recvHaloOff) + w * elems3, elems3);
          dGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheL.haloQkvOff) + w * elems3,
              elems3);
          MegaKdaHeadIO::CopyBf16Tiles(dGm, sGm, elems3);
        }
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
#else
  (void)wid;
  (void)gen;
  (void)inputList;
  (void)t;
#endif
}

// ---------------------------------------------------------------------------
// Phase 1 (AIV): 40-AIV Contiguous 4-Head Row-Tiled ShortConv1d + SiLU + L2Norm
// Supports both CP=1 (hasHalo=false) and CP>1 State-Passing (hasHalo=cpRank>0)!
// ---------------------------------------------------------------------------
__aicore__ inline void RunCp1ShortConv(uint32_t wid, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
                                       bool hasHalo = false) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;  // 128
    const uint32_t S = t->seqLocal;
    const uint32_t totalHeadDim = H * d;
    GM_ADDR ws = inputList[IDX_WORKSPACE];

    const uint32_t hTile = ((H & 3U) == 0U && (H / 4U) <= numAiv) ? 4U : 1U;
    const uint32_t numGroups = H / hTile;
    const uint32_t slicesPerGroup = numAiv / numGroups;
    const uint32_t activeAivs = numGroups * slicesPerGroup;

    const uint32_t cols = hTile * d;
    constexpr uint32_t BT = 16U;
    constexpr uint32_t IN_ROWS = BT + 3U;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uW = 0;
    const uint32_t uInBf16 = uW + 4U * cols * 4U;
    const uint32_t uInFp = uInBf16 + ((IN_ROWS * cols * 2U + 31U) & ~31U);
    const uint32_t uAcc = uInFp + IN_ROWS * cols * 4U;
    const uint32_t uTmp = uAcc + BT * cols * 4U;
    const uint32_t uOutBf16 = uTmp + BT * cols * 4U;
    const uint32_t uNorm = uOutBf16 + BT * cols * 2U;
    const uint32_t uNormBrcb = uNorm + BT * hTile * 4U;
    const uint32_t uRstdOff = uNormBrcb + BT * hTile * 8U * 4U;
    const uint32_t uTokMeta = uRstdOff + BT * 4U;
    pipe.InitBuffer(buf, uTokMeta + BT * 4U + 64U);

    LocalTensor<float> wFp = buf.GetWithOffset<float>(4U * cols, uW);
    LocalTensor<bfloat16_t> inBf16 = buf.GetWithOffset<bfloat16_t>(IN_ROWS * cols, uInBf16);
    LocalTensor<float> inFp = buf.GetWithOffset<float>(IN_ROWS * cols, uInFp);
    LocalTensor<float> acc = buf.GetWithOffset<float>(BT * cols, uAcc);
    LocalTensor<float> tmp = buf.GetWithOffset<float>(BT * cols, uTmp);
    LocalTensor<bfloat16_t> outBf16 = buf.GetWithOffset<bfloat16_t>(BT * cols, uOutBf16);
    LocalTensor<float> normVec = buf.GetWithOffset<float>(BT * hTile, uNorm);
    LocalTensor<float> normBrcb = buf.GetWithOffset<float>(BT * hTile * 8U, uNormBrcb);
    LocalTensor<uint32_t> rstdOff = buf.GetWithOffset<uint32_t>(BT, uRstdOff);
    LocalTensor<uint32_t> tokMeta = buf.GetWithOffset<uint32_t>(BT, uTokMeta);

    // AIV 0 publishes 16x16 FP32 identity (and 64x64 FP32 identity if saveForBwd) to wsEye16Off
    if (wid == 0U) {
      Duplicate(acc, 0.0f, 256);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t r = 0; r < 16U; ++r) {
        acc.SetValue(r * 16U + r, 1.0f);
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> eyeGm;
      eyeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsEye16Off), 256);
      DataCopy(eyeGm, acc, 256);
      PipeBarrier<PIPE_ALL>();
      if (t->saveForBwd != 0U) {
        Duplicate(acc, 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < 64U; ++r) {
          acc.SetValue(r * 64U + r, 1.0f);
        }
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> eye64Gm;
        eye64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsEye16Off + 1024ULL), 4096);
        DataCopy(eye64Gm, acc, 4096);
        PipeBarrier<PIPE_ALL>();
      }
    }

    if (wid < activeAivs) {
      const uint32_t g4 = wid / slicesPerGroup;
      const uint32_t sIdx = wid % slicesPerGroup;
      const uint32_t h0 = g4 * hTile;
      const uint32_t rowsPerSlice = (((S + slicesPerGroup - 1U) / slicesPerGroup) + 7U) & ~7U;
      const uint32_t rStart = sIdx * rowsPerSlice;
      const uint32_t rEnd = (rStart + rowsPerSlice <= S) ? (rStart + rowsPerSlice) : S;

      if (rStart < rEnd) {
        const uint32_t directIdxs[3] = {IDX_WQ, IDX_WK, IDX_WV};
        const uint32_t wConvIdxs[3] = {IDX_WCONV_Q, IDX_WCONV_K, IDX_WCONV_V};
        const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
        GM_ADDR dstAddrs[3] = {fwdBases.qHat, fwdBases.kHat, fwdBases.vConv};

        const uint16_t inBlockLen = static_cast<uint16_t>((cols * 2U) / 32U);
        const uint16_t inSrcStride = static_cast<uint16_t>(((totalHeadDim - cols) * 2U) / 32U);
        const uint16_t headBlockLen = static_cast<uint16_t>((d * 2U) / 32U);
        const uint16_t headSrcStride = static_cast<uint16_t>(((cols - d) * 2U) / 32U);
        const uint8_t fpRowBlocks = static_cast<uint8_t>((cols * 4U) / 32U);

        if (t->saveForBwd != 0U) {
          auto rIdx = rstdOff.ReinterpretCast<int32_t>();
          CreateVecIndex(rIdx, int32_t{0}, BT);
          PipeBarrier<PIPE_V>();
          ShiftLeft(rstdOff, rstdOff, hTile == 4U ? 4U : 2U, BT);
          PipeBarrier<PIPE_V>();
        }

        for (uint32_t which = 0; which < 3U; ++which) {
          {
            GlobalTensor<bfloat16_t> wGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputList[wConvIdxs[which]]) +
                                    static_cast<uint64_t>(h0) * d * 4ULL,
                                cols * 4U);
            DataCopy(inBf16, wGm, cols * 4U);
            PipeBarrier<PIPE_ALL>();
            Cast(tmp, inBf16, RoundMode::CAST_NONE, cols * 4U);
            // Reorder channel-major taps using byte offsets in the vector core.
            auto indices = inFp.ReinterpretCast<int32_t>();
            auto offsets = inFp.ReinterpretCast<uint32_t>();
            CreateVecIndex(indices, int32_t{0}, cols);
            PipeBarrier<PIPE_V>();
            ShiftLeft(offsets, offsets, uint32_t{4}, cols);
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 0; tap < 4U; ++tap) {
              Gather(wFp[tap * cols], tmp, offsets, tap * sizeof(float), cols);
            }
            PipeBarrier<PIPE_ALL>();
          }

          __gm__ bfloat16_t *srcBase =
              reinterpret_cast<__gm__ bfloat16_t *>(inputList[directIdxs[which]]) + static_cast<uint64_t>(h0) * d;
          __gm__ bfloat16_t *haloBase =
              hasHalo ? (reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_RECV_BUF] + t->recvHaloOff) +
                         static_cast<uint64_t>(which) * 3ULL * totalHeadDim + static_cast<uint64_t>(h0) * d)
                      : nullptr;
          __gm__ bfloat16_t *dstBase = reinterpret_cast<__gm__ bfloat16_t *>(dstAddrs[which]);

          const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, t->chunkSize);
          __gm__ float *rstdBase =
              (t->saveForBwd != 0U && (which == 0U || which == 1U))
                  ? reinterpret_cast<__gm__ float *>(
                        inputList[IDX_BWD_CACHE] + ((which == 0U) ? cacheL.qRstdOff : cacheL.kRstdOff))
                  : nullptr;

          for (uint32_t bStart = rStart; bStart < rEnd; bStart += BT) {
            const uint32_t curT = (bStart + BT <= rEnd) ? BT : (rEnd - bStart);
            if (bStart > rStart) {
              // 3-row UB sliding window (PR #1375): reuse last 3 FP32 rows from
              // previous tile in parallel with curT-row MTE2 load and previous
              // tile's outBf16 MTE3 store!
              GlobalTensor<bfloat16_t> sGm;
              sGm.SetGlobalBuffer(srcBase + static_cast<uint64_t>(bStart) * totalHeadDim,
                                  static_cast<uint64_t>(curT) * totalHeadDim);
              DataCopyParams cp{static_cast<uint16_t>(curT), inBlockLen, inSrcStride, 0};
              DataCopy(inBf16, sGm, cp);
              Adds(inFp[0], inFp[BT * cols], 0.0f, 3U * cols);
              PipeBarrier<PIPE_ALL>();
              Cast(inFp[3U * cols], inBf16, RoundMode::CAST_NONE, curT * cols);
              PipeBarrier<PIPE_V>();
            } else if (bStart < 3U) {
              const uint32_t pad = 3U - bStart;
              const uint32_t validRows = curT + bStart;
              if (hasHalo) {
                GlobalTensor<bfloat16_t> hGm;
                hGm.SetGlobalBuffer(haloBase + static_cast<uint64_t>(bStart) * totalHeadDim,
                                    static_cast<uint64_t>(pad) * totalHeadDim);
                DataCopyParams hp{static_cast<uint16_t>(pad), inBlockLen, inSrcStride, 0};
                DataCopy(inBf16[0], hGm, hp);
                GlobalTensor<bfloat16_t> sGm;
                sGm.SetGlobalBuffer(srcBase, static_cast<uint64_t>(validRows) * totalHeadDim);
                DataCopyParams cp{static_cast<uint16_t>(validRows), inBlockLen, inSrcStride, 0};
                DataCopy(inBf16[pad * cols], sGm, cp);
                PipeBarrier<PIPE_ALL>();
                Cast(inFp, inBf16, RoundMode::CAST_NONE, (curT + 3U) * cols);
                PipeBarrier<PIPE_V>();
              } else {
                Duplicate(inFp, 0.0f, pad * cols);
                GlobalTensor<bfloat16_t> sGm;
                sGm.SetGlobalBuffer(srcBase, static_cast<uint64_t>(validRows) * totalHeadDim);
                DataCopyParams cp{static_cast<uint16_t>(validRows), inBlockLen, inSrcStride, 0};
                DataCopy(inBf16[pad * cols], sGm, cp);
                PipeBarrier<PIPE_ALL>();
                Cast(inFp[pad * cols], inBf16[pad * cols], RoundMode::CAST_NONE, validRows * cols);
                PipeBarrier<PIPE_V>();
              }
            } else {
              GlobalTensor<bfloat16_t> sGm;
              sGm.SetGlobalBuffer(srcBase + static_cast<uint64_t>(bStart - 3U) * totalHeadDim,
                                  static_cast<uint64_t>(curT + 3U) * totalHeadDim);
              DataCopyParams cp{static_cast<uint16_t>(curT + 3U), inBlockLen, inSrcStride, 0};
              DataCopy(inBf16, sGm, cp);
              PipeBarrier<PIPE_ALL>();
              Cast(inFp, inBf16, RoundMode::CAST_NONE, (curT + 3U) * cols);
              PipeBarrier<PIPE_V>();
            }

            // 4-tap conv1d with MulAddDst fusion (PR #1375)
            BinaryRepeatParams bMul{1, 1, 1, fpRowBlocks, fpRowBlocks, 0};
            for (uint32_t col = 0; col < cols; col += 64U) {
              Mul(acc[col], inFp[0U * cols + col], wFp[0U * cols + col], 64, static_cast<uint8_t>(curT), bMul);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 1U; tap < 4U; ++tap) {
              for (uint32_t col = 0; col < cols; col += 64U) {
                MulAddDst(acc[col], inFp[tap * cols + col], wFp[tap * cols + col], 64, static_cast<uint8_t>(curT), bMul);
              }
              PipeBarrier<PIPE_V>();
            }
            if (t->hasVarlen != 0U) {
              const uint32_t metaLoad = (curT + 7U) & ~7U;
              GlobalTensor<uint32_t> tmGm;
              tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + bStart, metaLoad);
              DataCopy(tokMeta, tmGm, metaLoad);
              PipeBarrier<PIPE_ALL>();
              for (uint32_t r = 0; r < curT; ++r) {
                const uint32_t fv = tokMeta.GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
                if (fv < 3U) {
                  const uint32_t firstTap = 3U - fv;
                  Mul(acc[r * cols], inFp[(r + firstTap) * cols], wFp[firstTap * cols], cols);
                  PipeBarrier<PIPE_V>();
                  for (uint32_t tap = firstTap + 1U; tap < 4U; ++tap) {
                    MulAddDst(acc[r * cols], inFp[(r + tap) * cols], wFp[tap * cols], cols);
                    PipeBarrier<PIPE_V>();
                  }
                }
              }
            }

            // The model's convolution returns BF16 before the SiLU operator.
            Cast(outBf16, acc, RoundMode::CAST_RINT, curT * cols);
            PipeBarrier<PIPE_V>();
            Cast(acc, outBf16, RoundMode::CAST_NONE, curT * cols);
            PipeBarrier<PIPE_V>();

            Muls(tmp, acc, -1.0f, curT * cols);
            PipeBarrier<PIPE_V>();
            Mins(tmp, tmp, 80.0f, curT * cols);
            PipeBarrier<PIPE_V>();
            Maxs(tmp, tmp, -80.0f, curT * cols);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, curT * cols);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, curT * cols);
            PipeBarrier<PIPE_V>();
            Div(acc, acc, tmp, curT * cols);
            PipeBarrier<PIPE_V>();

            if (which == 0U || which == 1U) {
              // ShortConv's BF16 SiLU result is the input of Q/K normalization.
              Cast(outBf16, acc, RoundMode::CAST_RINT, curT * cols);
              PipeBarrier<PIPE_V>();
              Cast(acc, outBf16, RoundMode::CAST_NONE, curT * cols);
              PipeBarrier<PIPE_V>();
              const uint32_t nVec = curT * hTile;
              Mul(tmp, acc, acc, curT * cols);
              PipeBarrier<PIPE_V>();
              BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
              Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(nVec), foldP);
              PipeBarrier<PIPE_V>();
              WholeReduceSum(normVec, tmp, 64, static_cast<int32_t>(nVec), 1, 1, 16);
              PipeBarrier<PIPE_V>();
              Adds(normVec, normVec, 1e-6f, nVec);
              PipeBarrier<PIPE_V>();
              Sqrt(normVec, normVec, nVec);
              PipeBarrier<PIPE_V>();
              Duplicate(tmp, 1.0f, nVec);
              PipeBarrier<PIPE_V>();
              Div(normVec, tmp, normVec, nVec);
              PipeBarrier<PIPE_V>();
              Brcb(normBrcb, normVec, static_cast<uint8_t>((nVec + 7U) / 8U), {1, 8});
              PipeBarrier<PIPE_V>();
              BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
              Mul(acc, acc, normBrcb, 64, static_cast<uint8_t>(nVec), scaleP);
              Mul(acc[64], acc[64], normBrcb, 64, static_cast<uint8_t>(nVec), scaleP);
              if (rstdBase != nullptr) {
                for (uint32_t hi = 0; hi < hTile; ++hi) {
                  Gather(tmp[hi * curT], normVec, rstdOff, hi * sizeof(float), curT);
                }
                PipeBarrier<PIPE_ALL>();
                // Overlap rstd MTE3 store (reads tmp) with Cast(outBf16, acc) (PIPE_V)!
                for (uint32_t hi = 0; hi < hTile; ++hi) {
                  GlobalTensor<float> rGm;
                  rGm.SetGlobalBuffer(rstdBase + static_cast<uint64_t>(h0 + hi) * S + bStart, curT);
                  DataCopy(rGm, tmp[hi * curT], curT);
                }
              } else {
                PipeBarrier<PIPE_V>();
              }
            }

            Cast(outBf16, acc, RoundMode::CAST_RINT, curT * cols);
            PipeBarrier<PIPE_ALL>();

            for (uint32_t hi = 0; hi < hTile; ++hi) {
              GlobalTensor<bfloat16_t> dGm;
              dGm.SetGlobalBuffer(dstBase + (static_cast<uint64_t>(h0 + hi) * S + bStart) * d, curT * d);
              if (hTile == 1U) {
                DataCopy(dGm, outBf16, curT * d);
              } else {
                DataCopyParams stP{static_cast<uint16_t>(curT), headBlockLen, headSrcStride, 0};
                DataCopy(dGm, outBf16[hi * d], stP);
              }
            }
            if (t->saveForBwd != 0U && !fwdBases.directCache) {
              const uint64_t cacheOffs[3] = {cacheL.qNormOff, cacheL.kNormOff, cacheL.vConvOff};
              __gm__ bfloat16_t *cDstBase = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheOffs[which]);
              for (uint32_t hi = 0; hi < hTile; ++hi) {
                GlobalTensor<bfloat16_t> cGm;
                cGm.SetGlobalBuffer(cDstBase + (static_cast<uint64_t>(h0 + hi) * S + bStart) * d, curT * d);
                if (hTile == 1U) {
                  DataCopy(cGm, outBf16, curT * d);
                } else {
                  DataCopyParams stP{static_cast<uint16_t>(curT), headBlockLen, headSrcStride, 0};
                  DataCopy(cGm, outBf16[hi * d], stP);
                }
              }
            }
          }
          PipeBarrier<PIPE_ALL>();
        }
      }
    }

    pipe.Destroy();
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}

// ---------------------------------------------------------------------------
// Phase 2: 20-AIC <-> 40-AIV Double-Buffered L2-Ring-Buffer FusedPrepare
// ---------------------------------------------------------------------------
__aicore__ inline void RunCp1FusedPrepareAiv(uint32_t wid, GM_ADDR *inputList,
                                             const HyperMegaKdaLaunchTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t lane = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = numChunks * numPairs;
    const uint32_t gRowDim = H * d;
    const uint32_t betaStride = H;
    const float scale = BitsToFloat(t->scaleBits);
    const float lowerBound = BitsToFloat(t->lowerBoundBits);
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    const auto prepCacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    GM_ADDR prepCoreBase = ws + t->wsSubInOff + static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;

    __gm__ bfloat16_t *gRawAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_WFB]);
    __gm__ bfloat16_t *betaRawAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_WB]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uALog = 0;
    const uint32_t uMaskStrict = 256;
    const uint32_t uMaskIncl = uMaskStrict + 1024;
    const uint32_t uDtBias = uMaskIncl + 1024;
    const uint32_t uWork = 4096;

    const uint32_t uGCum = uWork;
    const uint32_t uQFp = uGCum + C * d * 4;
    const uint32_t uKFp = uQFp + C * d * 4;
    const uint32_t uS1 = uKFp + C * d * 4;
    const uint32_t uS2 = uS1 + 32 * d * 4;
    const uint32_t uBfTmp = uS2 + 32 * d * 4;
    const uint32_t uBetaRawFp = uBfTmp + C * d * 2;
    const uint32_t uBetaVec = uBetaRawFp + C * 16 * 4;
    const uint32_t uBetaTmp = uBetaVec + C * 4;
    const uint32_t uBetaBrcb = uBetaTmp + C * 4;
    const uint32_t uGRef = uBetaBrcb + C * 8 * 4;
    const uint32_t uTokMeta = uGRef + d * 4;
    const uint32_t uChunkMeta = uTokMeta + C * 4;

    const uint32_t uMatA = uWork;
    const uint32_t uMatAqk = uMatA + C * C * 4;
    const uint32_t uSubOut = uMatAqk + C * C * 4;
    const uint32_t uBfOut = uSubOut + 5120 * 4;

    pipe.InitBuffer(buf, uChunkMeta + 32U + 64U);

    LocalTensor<float> aArr = buf.GetWithOffset<float>(8, uALog);
    LocalTensor<float> maskStrict = buf.GetWithOffset<float>(256, uMaskStrict);
    LocalTensor<float> maskIncl = buf.GetWithOffset<float>(256, uMaskIncl);
    LocalTensor<float> dtBiasCache = buf.GetWithOffset<float>(2U * d, uDtBias);

    LocalTensor<float> gCum = buf.GetWithOffset<float>(C * d, uGCum);
    LocalTensor<float> qFp = buf.GetWithOffset<float>(C * d, uQFp);
    LocalTensor<float> kFp = buf.GetWithOffset<float>(C * d, uKFp);
    LocalTensor<float> s1 = buf.GetWithOffset<float>(32 * d, uS1);
    LocalTensor<float> s2 = buf.GetWithOffset<float>(32 * d, uS2);
    LocalTensor<bfloat16_t> bfTmp = buf.GetWithOffset<bfloat16_t>(C * d, uBfTmp);
    LocalTensor<float> betaRawFp = buf.GetWithOffset<float>(C * 16, uBetaRawFp);
    LocalTensor<float> betaVec = buf.GetWithOffset<float>(C, uBetaVec);
    LocalTensor<float> betaTmp = buf.GetWithOffset<float>(C, uBetaTmp);
    LocalTensor<float> betaBrcb = buf.GetWithOffset<float>(C * 8, uBetaBrcb);
    LocalTensor<float> gRef = buf.GetWithOffset<float>(d, uGRef);
    LocalTensor<uint32_t> tokMeta = buf.GetWithOffset<uint32_t>(C, uTokMeta);
    LocalTensor<uint32_t> chunkMetaUb = buf.GetWithOffset<uint32_t>(8, uChunkMeta);

    LocalTensor<float> matA = buf.GetWithOffset<float>(C * C, uMatA);
    LocalTensor<float> matAqk = buf.GetWithOffset<float>(C * C, uMatAqk);
    LocalTensor<float> subOut = buf.GetWithOffset<float>(5120, uSubOut);
    LocalTensor<bfloat16_t> bfOut = buf.GetWithOffset<bfloat16_t>(C * C, uBfOut);

    {
      Duplicate(maskStrict, 0.0f, 256);
      Duplicate(maskIncl, 0.0f, 256);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t r = 0; r < 16U; ++r) {
        for (uint32_t j = 0; j < r; ++j) {
          maskStrict.SetValue(r * 16U + j, 1.0f);
          maskIncl.SetValue(r * 16U + j, 1.0f);
        }
        maskIncl.SetValue(r * 16U + r, 1.0f);
      }
      PipeBarrier<PIPE_ALL>();
    }

    const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
    const uint16_t gSrcStride = static_cast<uint16_t>(((gRowDim - d) * 2U) / 32U);

    // PR #1375 PrepareHeadConstants: preload exp(A_log) and dtBias once in UB
    // when this AIV visits at most 2 distinct heads across all jobs.
    const bool useHeadCache = (totalJobs > core) && (((numCube * 2U) % numPairs) == 0U);
    float aCache[2] = {0.0f, 0.0f};
    if (useHeadCache) {
      const uint32_t h0 = ((core % numPairs) << 1) + lane;
      aCache[0] = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h0, aArr);
      GlobalTensor<float> dtGm0;
      dtGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h0) * d, d);
      DataCopy(dtBiasCache[0], dtGm0, d);
      if (core + numCube < totalJobs) {
        const uint32_t h1 = (((core + numCube) % numPairs) << 1) + lane;
        aCache[1] = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h1, aArr);
        GlobalTensor<float> dtGm1;
        dtGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h1) * d, d);
        DataCopy(dtBiasCache[d], dtGm1, d);
      }
      PipeBarrier<PIPE_ALL>();
    }

    uint32_t jobCount = 0;
    for (uint32_t j = 0, job = core; job < totalJobs; ++j, job += numCube) {
      ++jobCount;
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      const uint32_t h = (pair << 1) + lane;
      const uint32_t slot = j & 1U;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;
      const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;

      uint32_t cFlags = MegaKdaVarlen::CHUNK_CARRY_H | MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG;
      bool carryH = true;
      bool hasInternalBoundary = false;
      bool hasAnyFirstSeg = true;
      uint32_t mixedDiag16 = 0U;
      if (t->hasVarlen != 0U) {
        const uint32_t cBase = c & ~7U;
        GlobalTensor<uint32_t> cmGm;
        cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + t->seqLocal + cBase, 8U);
        DataCopy(chunkMetaUb, cmGm, 8U);
        PipeBarrier<PIPE_ALL>();
        cFlags = chunkMetaUb.GetValue(c & 7U);
        carryH = (cFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U;
        hasInternalBoundary = (cFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
        hasAnyFirstSeg = (cFlags & MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG) != 0U;
        mixedDiag16 = (cFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
        if (!carryH) {
          GlobalTensor<uint32_t> tmGm;
          tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + tStart, C);
          DataCopy(tokMeta, tmGm, C);
          PipeBarrier<PIPE_ALL>();
        }
      }

      if (j >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(6U + slot);
      }

      GM_ADDR laneBase = prepCoreBase + slot * CP1_PREP_SLOT_BYTES + lane * CP1_PREP_LANE_BYTES;
      __gm__ float *subInPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBIN);
      __gm__ float *subOutPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBOUT);
      __gm__ float *akkPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_AKK);
      __gm__ float *kbgPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_KBG);
      __gm__ float *vbPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_VBETA);

      const float A = useHeadCache
                          ? aCache[slot]
                          : MegaKdaHeadIO::LoadExpALog(
                                reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h, aArr);
      LocalTensor<float> dtBias = useHeadCache ? dtBiasCache[slot * d] : dtBiasCache[0];
      if (!useHeadCache) {
        GlobalTensor<float> dtGm;
        dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h) * d, d);
        DataCopy(dtBias, dtGm, d);
      }

      {
        MegaKdaHeadIO::LoadHeadColumn(betaRawAll + tStart * betaStride + h,
                                          betaStride, C, bfTmp, betaRawFp, betaVec);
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
      }

      // Batch both 32-row halves of gRaw in a single 64-row MTE2 transfer!
      __gm__ bfloat16_t *gRawBase = gRawAll + static_cast<uint64_t>(h) * d;
      {
        GlobalTensor<bfloat16_t> gGm;
        gGm.SetGlobalBuffer(gRawBase + tStart * gRowDim, static_cast<uint64_t>(C) * gRowDim);
        DataCopyParams cp{static_cast<uint16_t>(C), blockLen, gSrcStride, 0};
        DataCopy(bfTmp, gGm, cp);
        PipeBarrier<PIPE_ALL>();
      }
      for (uint32_t half = 0; half < 2U; ++half) {
        Cast(s1, bfTmp[half * 32 * d], RoundMode::CAST_NONE, 32 * d);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams bAdd{1, 1, 1, 16, 16, 0};
        Add(s1, s1, dtBias, 64, 32, bAdd);
        Add(s1[64], s1[64], dtBias[64], 64, 32, bAdd);
        PipeBarrier<PIPE_V>();
        if (t->hasLowerBound) {
          Muls(s1, s1, -A, 32 * d);
          PipeBarrier<PIPE_V>();
          Mins(s1, s1, 80.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Maxs(s1, s1, -80.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Exp(s1, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Adds(s1, s1, 1.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Duplicate(s2, lowerBound, 32 * d);
          PipeBarrier<PIPE_V>();
          Div(gCum[half * 32 * d], s2, s1, 32 * d);
        } else {
          Maxs(s2, s1, 0.0f, 32 * d);
          Abs(s1, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Muls(s1, s1, -1.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Exp(s1, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Adds(s1, s1, 1.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Ln(s1, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Add(s1, s2, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Muls(gCum[half * 32 * d], s1, -A, 32 * d);
        }
        PipeBarrier<PIPE_V>();
      }
      // Drain gRaw loop PIPE_V (reads bfTmp & s1) before PIPE_MTE2 loads qGm/kGm into bfTmp & s1!
      PipeBarrier<PIPE_ALL>();

      // Overlap qGm + kGm MTE2 loads (into bfTmp & s1) with gCum prefix sum!
      {
        GlobalTensor<bfloat16_t> qGm, kGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(fwdBases.qHat) +
                                (static_cast<uint64_t>(h) * t->seqEff + tStart) * d,
                            C * d);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(fwdBases.kHat) +
                                (static_cast<uint64_t>(h) * t->seqEff + tStart) * d,
                            C * d);
        LocalTensor<bfloat16_t> kBf = s1.ReinterpretCast<bfloat16_t>();
        DataCopy(bfTmp, qGm, C * d);
        DataCopy(kBf, kGm, C * d);
      }

      if (!hasInternalBoundary) {
        Adds(qFp[0], gCum[0], 0.0f, 1 * d);
        Add(qFp[1 * d], gCum[1 * d], gCum[0], 63 * d);
        PipeBarrier<PIPE_V>();
        Adds(gCum[0], qFp[0], 0.0f, 2 * d);
        Add(gCum[2 * d], qFp[2 * d], qFp[0], 62 * d);
        PipeBarrier<PIPE_V>();
        Adds(qFp[0], gCum[0], 0.0f, 4 * d);
        Add(qFp[4 * d], gCum[4 * d], gCum[0], 60 * d);
        PipeBarrier<PIPE_V>();
        Adds(gCum[0], qFp[0], 0.0f, 8 * d);
        Add(gCum[8 * d], qFp[8 * d], qFp[0], 56 * d);
        PipeBarrier<PIPE_V>();
        Adds(qFp[0], gCum[0], 0.0f, 16 * d);
        Add(qFp[16 * d], gCum[16 * d], gCum[0], 48 * d);
        PipeBarrier<PIPE_V>();
        Adds(gCum[0], qFp[0], 0.0f, 32 * d);
        Add(gCum[32 * d], qFp[32 * d], qFp[0], 32 * d);
        PipeBarrier<PIPE_V>();
      } else {
        // 6-step parallel masked Hillis-Steele segmented inclusive prefix sum (replaces 63 serial steps!)
        uint8_t docId[64];
        for (uint32_t r = 0; r < C; ++r) {
          docId[r] = static_cast<uint8_t>((tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_DOC_LOCAL_SHIFT) & 0xFFU);
        }
        LocalTensor<float> maskVec  = betaRawFp[0];       // 64 floats (free after beta sigmoid)
        LocalTensor<float> maskBrcb = betaRawFp[64];      // 64*8 = 512 floats
        BinaryRepeatParams segMul{1, 1, 0, 16, 16, 1};
        for (uint32_t sIdx = 0; sIdx < 6U; ++sIdx) {
          const uint32_t stride = 1U << sIdx;
          const uint32_t nValid = C - stride;
          auto src = ((sIdx & 1U) == 0U) ? gCum : qFp;
          auto dst = ((sIdx & 1U) == 0U) ? qFp  : gCum;
          for (uint32_t r = 0; r < stride; ++r) {
            maskVec.SetValue(r, 0.0f);
          }
          for (uint32_t r = stride; r < C; ++r) {
            maskVec.SetValue(r, (docId[r] == docId[r - stride]) ? 1.0f : 0.0f);
          }
          PipeBarrier<PIPE_ALL>();
          Brcb(maskBrcb, maskVec, static_cast<uint8_t>(C / 8U), {1, 8});
          PipeBarrier<PIPE_V>();
          Mul(kFp[stride * d], src[0], maskBrcb[stride * 8U], 64, static_cast<uint8_t>(nValid), segMul);
          Mul(kFp[stride * d + 64U], src[64], maskBrcb[stride * 8U], 64, static_cast<uint8_t>(nValid), segMul);
          PipeBarrier<PIPE_V>();
          Adds(dst[0], src[0], 0.0f, stride * d);
          Add(dst[stride * d], src[stride * d], kFp[stride * d], nValid * d);
          PipeBarrier<PIPE_V>();
        }
      }

      if (carryH) {
        Mins(gRef, gCum[(C - 1) * d], 80.0f, d);
        PipeBarrier<PIPE_V>();
        Exp(gRef, gRef, d);
      } else {
        Duplicate(gRef, 0.0f, d);
      }
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> egGm;
        egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hcIdx * d, d);
        DataCopy(egGm, gRef, d);
        if (t->saveForBwd != 0U) {
          GlobalTensor<float> gcCacheGm;
          gcCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.gCumOff) + hcIdx * C * d, C * d);
          DataCopy(gcCacheGm, gCum, C * d);
          if (!fwdBases.directCache) {
            GlobalTensor<float> egCacheGm;
            egCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.expGLastOff) + hcIdx * d, d);
            DataCopy(egCacheGm, gRef, d);
          }
        }
      }

      // Cast already-loaded qGm (bfTmp) and kGm (s1) in parallel with egGm/gcCacheGm MTE3!
      // Drain egGm/egCacheGm/gcCacheGm MTE3 before subIn overwrites gRef!
      {
        LocalTensor<bfloat16_t> kBf = s1.ReinterpretCast<bfloat16_t>();
        Cast(qFp, bfTmp, RoundMode::CAST_NONE, C * d);
        Cast(kFp, kBf, RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_ALL>();
      }

      // F2: Compute subIn FIRST and immediately signal AIC (flag 0+slot) so all
      // 14 RunIntraRawTile GEMMs run in parallel while AIV computes qg, kbg, kg, vb!
      for (uint32_t a = 0; a < 4U; ++a) {
        const uint32_t base = a * 16U;
        const uint32_t dRowOff = a * 48U;
        // Strictly causal sub-block shift gRef = gCum[base] so tokens [base..base+r] never depend
        // on future tokens [base+r+1..base+15] (0-byte Bit-Exact causal pad-to-64 Chunk Replay!).
        Adds(gRef, gCum[base * d], 0.0f, d);
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams bSub{1, 1, 1, 16, 16, 0};
        Sub(s2, gCum[base * d], gRef, 64, 16, bSub);
        Sub(s2[64], gCum[base * d + 64], gRef[64], 64, 16, bSub);
        PipeBarrier<PIPE_V>();
        Mins(s2, s2, 40.0f, 16 * d);
        PipeBarrier<PIPE_V>();
        Maxs(s2, s2, -76.0f, 16 * d);
        PipeBarrier<PIPE_V>();
        Exp(s2, s2, 16 * d);
        PipeBarrier<PIPE_V>();

        // s1[0..16*d] = -k*s2, s1[16*d..32*d] = q*s2, s2[0..16*d] = k/s2 -> direct FP32 MTE3!
        Mul(s1[0], kFp[base * d], s2, 16 * d);
        Mul(s1[16 * d], qFp[base * d], s2, 16 * d);
        PipeBarrier<PIPE_V>();
        Muls(s1[0], s1[0], -1.0f, 16 * d);
        Div(s2, kFp[base * d], s2, 16 * d);
        PipeBarrier<PIPE_ALL>();

        GlobalTensor<float> dGm01, dGm2;
        dGm01.SetGlobalBuffer(subInPtr + dRowOff * d, 32 * d);
        dGm2.SetGlobalBuffer(subInPtr + (dRowOff + 32U) * d, 16 * d);
        DataCopy(dGm01, s1, 32 * d);
        DataCopy(dGm2, s2, 16 * d);
        PipeBarrier<PIPE_ALL>();

        if (a >= 1U) {
          const uint32_t offBBase[3] = {192U, 208U, 240U};
          const uint32_t cols = a * 16U;
          for (uint32_t j0 = 0; j0 < cols; j0 += 32U) {
            const uint32_t cur = (j0 + 32U <= cols) ? 32U : (cols - j0);
            BinaryRepeatParams bSubB{1, 1, 1, 16, 0, 16};
            Sub(s2, gRef, gCum[j0 * d], 64, static_cast<uint8_t>(cur), bSubB);
            Sub(s2[64], gRef[64], gCum[j0 * d + 64], 64, static_cast<uint8_t>(cur), bSubB);
            PipeBarrier<PIPE_V>();
            if (hasInternalBoundary) {
              Mins(s2, s2, 0.0f, cur * d);
              PipeBarrier<PIPE_V>();
            }
            Maxs(s2, s2, -40.0f, cur * d);
            PipeBarrier<PIPE_V>();
            Exp(s2, s2, cur * d);
            PipeBarrier<PIPE_V>();
            Mul(s1, kFp[j0 * d], s2, cur * d);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<float> bGm;
            bGm.SetGlobalBuffer(subInPtr + (offBBase[a - 1U] + j0) * d, cur * d);
            DataCopy(bGm, s1, cur * d);
            PipeBarrier<PIPE_ALL>();
          }
        }
      }

      // Release AIC Intra(j) immediately! (PIPE_MTE3 ordering ensures all subIn writes finish first.)
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0U + slot);

      // If any 16x16 diagonal block has an internal doc boundary, compute ONLY those mixed 16x16 block(s)
      // in exact FP32 right here while gCum/qFp/kFp are STILL in UB (zero GM reload!) and AIC runs in parallel!
      // Stash results into dead bfTmp [132K..140K): 512 floats/block (256 diagAkk + 256 diagAqk).
      if (mixedDiag16 != 0U) {
        LocalTensor<float> mixedOut = bfTmp.ReinterpretCast<float>();
        LocalTensor<float> wA       = s1[0];          // 16 * 128 floats (8 KB)
        LocalTensor<float> wB       = s1[16U * d];    // 16 * 128 floats (8 KB)
        LocalTensor<float> wC       = s2[0];          // 16 * 128 floats (8 KB)
        LocalTensor<float> rowDot   = betaRawFp[0];   // >= 16 floats (free after beta)
        BinaryRepeatParams subCol{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams mulCol{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
        for (uint32_t a = 0; a < 4U; ++a) {
          if ((mixedDiag16 & (1U << a)) == 0U) continue;
          const uint32_t base = a * 16U;
          LocalTensor<float> diagAkk = mixedOut[a * 512U];
          LocalTensor<float> diagAqk = mixedOut[a * 512U + 256U];
          Duplicate(diagAkk, 0.0f, 512U);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t jj = 0; jj < 16U; ++jj) {
            const uint32_t jRow = base + jj;
            const uint32_t segE = (tokMeta.GetValue(jRow) >> MegaKdaVarlen::TOK_SEG_END_SHIFT) & 0xFFU;
            const uint32_t iEnd = (segE < base + 15U) ? segE : (base + 15U);
            const uint32_t cnt  = iEnd - jRow + 1U;
            Sub(wA, gCum[jRow * d], gCum[jRow * d], 64, static_cast<uint8_t>(cnt), subCol);
            Sub(wA[64], gCum[jRow * d + 64U], gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), subCol);
            PipeBarrier<PIPE_V>();
            Mins(wA, wA, 0.0f, cnt * d);
            PipeBarrier<PIPE_V>();
            Exp(wA, wA, cnt * d);
            PipeBarrier<PIPE_V>();
            Mul(wB, wA, kFp[jRow * d], 64, static_cast<uint8_t>(cnt), mulCol);
            Mul(wB[64], wA[64], kFp[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), mulCol);
            PipeBarrier<PIPE_V>();

            Mul(wC, wB, qFp[jRow * d], cnt * d);
            PipeBarrier<PIPE_V>();
            Add(wC, wC, wC[64], 64, static_cast<uint8_t>(cnt), foldP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rowDot, wC, 64, static_cast<int32_t>(cnt), 1, 1, 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < cnt; ++r) {
              diagAqk.SetValue((jj + r) * 16U + jj, rowDot.GetValue(r));
            }
            PipeBarrier<PIPE_ALL>();

            if (cnt > 1U) {
              const uint32_t cntK = cnt - 1U;
              Mul(wC, wB[1U * d], kFp[(jRow + 1U) * d], cntK * d);
              PipeBarrier<PIPE_V>();
              Add(wC, wC, wC[64], 64, static_cast<uint8_t>(cntK), foldP);
              PipeBarrier<PIPE_V>();
              WholeReduceSum(rowDot, wC, 64, static_cast<int32_t>(cntK), 1, 1, 16);
              PipeBarrier<PIPE_ALL>();
              for (uint32_t r = 0; r < cntK; ++r) {
                diagAkk.SetValue((jj + 1U + r) * 16U + jj, -rowDot.GetValue(r));
              }
              PipeBarrier<PIPE_ALL>();
            }
          }
        }
      }

      // Compute FP32 qg, kbg, kg, and vb in parallel while AIC executes all 14 Intra GEMMs!
      for (uint32_t half = 0; half < 2U; ++half) {
        const uint32_t rOff = half * 32 * d;
        GlobalTensor<float> qgGm, kbgGm;
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hcIdx * C * d + rOff, 32 * d);
        kbgGm.SetGlobalBuffer(kbgPtr + rOff, 32 * d);
        if (!hasAnyFirstSeg) {
          Duplicate(s2, 0.0f, 32 * d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(qgGm, s2, 32 * d);
          if (t->saveForBwd != 0U && !fwdBases.directCache) {
            GlobalTensor<float> qgCacheGm;
            qgCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.qgOff) + hcIdx * C * d + rOff, 32 * d);
            DataCopy(qgCacheGm, s2, 32 * d);
          }
          DataCopy(kbgGm, s2, 32 * d);
          PipeBarrier<PIPE_ALL>();
        } else {
          Mins(s1, gCum[rOff], 80.0f, 32 * d);
          PipeBarrier<PIPE_V>();
          Exp(s1, s1, 32 * d);
          PipeBarrier<PIPE_V>();
          if (!carryH) {
            for (uint32_t r = 0; r < 32U; ++r) {
              if ((tokMeta.GetValue(half * 32U + r) & MegaKdaVarlen::TOK_IS_FIRST_SEG) == 0U) {
                Duplicate(s1[r * d], 0.0f, d);
              }
            }
            PipeBarrier<PIPE_V>();
          }

          Mul(s2, qFp[rOff], s1, 32 * d);
          PipeBarrier<PIPE_V>();
          Muls(s2, s2, scale, 32 * d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(qgGm, s2, 32 * d);
          if (t->saveForBwd != 0U && !fwdBases.directCache) {
            GlobalTensor<float> qgCacheGm;
            qgCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.qgOff) + hcIdx * C * d + rOff, 32 * d);
            DataCopy(qgCacheGm, s2, 32 * d);
          }
          PipeBarrier<PIPE_ALL>();

          Mul(s2, kFp[rOff], s1, 32 * d);
          PipeBarrier<PIPE_V>();
          BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
          Mul(s2, s2, betaBrcb[half * 32 * 8], 64, 32, bScale);
          Mul(s2[64], s2[64], betaBrcb[half * 32 * 8], 64, 32, bScale);
          PipeBarrier<PIPE_ALL>();
          DataCopy(kbgGm, s2, 32 * d);
          PipeBarrier<PIPE_ALL>();
        }
      }

      // Compute FP32 kgGm; also issue vGm load into qFp (BF16 staging, qFp is dead!) in parallel!
      Adds(gRef, gCum[(C - 1) * d], 0.0f, d);
      PipeBarrier<PIPE_V>();
      {
        GlobalTensor<bfloat16_t> vGm;
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(fwdBases.vConv) +
                                (static_cast<uint64_t>(h) * t->seqEff + tStart) * d,
                            C * d);
        LocalTensor<bfloat16_t> vBf = qFp.ReinterpretCast<bfloat16_t>();
        DataCopy(vBf, vGm, C * d);
      }
      for (uint32_t half = 0; half < 2U; ++half) {
        const uint32_t rOff = half * 32 * d;
        BinaryRepeatParams bSub{1, 1, 1, 16, 0, 16};
        Sub(s1, gRef, gCum[rOff], 64, 32, bSub);
        Sub(s1[64], gRef[64], gCum[rOff + 64], 64, 32, bSub);
        PipeBarrier<PIPE_V>();
        Mins(s1, s1, 80.0f, 32 * d);
        PipeBarrier<PIPE_V>();
        Exp(s1, s1, 32 * d);
        PipeBarrier<PIPE_V>();
        Mul(s2, kFp[rOff], s1, 32 * d);
        if (hasInternalBoundary) {
          PipeBarrier<PIPE_V>();
          for (uint32_t r = 0; r < 32U; ++r) {
            if ((tokMeta.GetValue(half * 32U + r) & MegaKdaVarlen::TOK_IS_LAST_SEG) == 0U) {
              Duplicate(s2[r * d], 0.0f, d);
            }
          }
        }
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> kgGm;
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hcIdx * C * d + rOff, 32 * d);
        DataCopy(kgGm, s2, 32 * d);
        if (t->saveForBwd != 0U && !fwdBases.directCache) {
          GlobalTensor<float> kgCacheGm;
          kgCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.kgOff) + hcIdx * C * d + rOff, 32 * d);
          DataCopy(kgCacheGm, s2, 32 * d);
        }
        PipeBarrier<PIPE_ALL>();
      }
      {
        GlobalTensor<float> vbGm;
        vbGm.SetGlobalBuffer(vbPtr, C * d);
        LocalTensor<bfloat16_t> vBf = qFp.ReinterpretCast<bfloat16_t>();
        Cast(kFp, vBf, RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
        Mul(kFp, kFp, betaBrcb, 64, C, bScale);
        Mul(kFp[64], kFp[64], betaBrcb, 64, C, bScale);
        PipeBarrier<PIPE_ALL>();
        DataCopy(vbGm, kFp, C * d);
        PipeBarrier<PIPE_ALL>();
      }

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(2U + slot);

      {
        GlobalTensor<float> subGm, akkGm, aqkGm;
        subGm.SetGlobalBuffer(subOutPtr, 5120);
        akkGm.SetGlobalBuffer(akkPtr, C * C);
        aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hcIdx * C * C, C * C);

        DataCopy(subOut, subGm, 5120);
        Duplicate(matA, 0.0f, C * C);
        Duplicate(matAqk, 0.0f, C * C);
        PipeBarrier<PIPE_ALL>();

        for (uint32_t a = 0; a < 4U; ++a) {
          if ((mixedDiag16 & (1U << a)) != 0U) continue;
          const uint32_t dOff = 3072U + a * 512U;
          Mul(subOut[dOff], subOut[dOff], maskStrict, 256);
          Mul(subOut[dOff + 256], subOut[dOff + 256], maskIncl, 256);
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<float> mixedOut = bfTmp.ReinterpretCast<float>();
        for (uint32_t a = 0; a < 4U; ++a) {
          const uint32_t base = a * 16U;
          UnaryRepeatParams uPack{1, 1, 8, 2};
          if ((mixedDiag16 & (1U << a)) != 0U) {
            Adds(matA[base * C + base], mixedOut[a * 512U], 0.0f, 16, 16, uPack);
            Adds(matAqk[base * C + base], mixedOut[a * 512U + 256U], 0.0f, 16, 16, uPack);
          } else {
            const uint32_t dOff = 3072U + a * 512U;
            Adds(matA[base * C + base], subOut[dOff], 0.0f, 16, 16, uPack);
            Adds(matAqk[base * C + base], subOut[dOff + 256], 0.0f, 16, 16, uPack);
          }
        }

        const uint32_t subOffs[3] = {0, 512, 1536};
        for (uint32_t a = 1U; a <= 3U; ++a) {
          const uint32_t cols = a * 16U;
          const uint32_t off = subOffs[a - 1U];
          UnaryRepeatParams uOff{1, 1, 8, static_cast<uint8_t>(cols / 8U)};
          Adds(matA[a * 16 * C], subOut[off], 0.0f, static_cast<uint64_t>(cols), 16, uOff);
          Adds(matAqk[a * 16 * C], subOut[off + 16 * cols], 0.0f, static_cast<uint64_t>(cols), 16, uOff);
        }
        PipeBarrier<PIPE_V>();

        if (hasInternalBoundary) {
          for (uint32_t r = 0; r < C; ++r) {
            const uint32_t segS = (tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
            if (segS > 0U) {
              uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
              Duplicate(matA[r * C], 0.0f, clearMask, 1, 1, 8);
              Duplicate(matAqk[r * C], 0.0f, clearMask, 1, 1, 8);
            }
          }
          PipeBarrier<PIPE_V>();
        }

        Muls(matAqk, matAqk, scale, C * C);
        BinaryRepeatParams rowBeta{1, 1, 0, 8, 8, 1};
        Mul(matA, matA, betaBrcb, 64, C, rowBeta);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aqkGm, matAqk, C * C);
        DataCopy(akkGm, matA, C * C);
        if (t->saveForBwd != 0U && !fwdBases.directCache) {
          GlobalTensor<float> aqkCacheGm;
          aqkCacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.aqkOff) + hcIdx * C * C, C * C);
          DataCopy(aqkCacheGm, matAqk, C * C);
        }
        PipeBarrier<PIPE_ALL>();
      }

      CrossCoreSetFlag<0x2, PIPE_MTE3>(4U + slot);
    }

    if (jobCount >= 2U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE3>(6U + ((jobCount - 2U) & 1U));
    }
    if (jobCount >= 1U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE3>(6U + ((jobCount - 1U) & 1U));
    }

    pipe.Destroy();
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}

__aicore__ inline void RunCp1FusedPrepareAic(uint32_t core, GM_ADDR *inputList,
                                             const HyperMegaKdaLaunchTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = numChunks * numPairs;
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR prepCoreBase = ws + t->wsSubInOff + static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;

    KdaRawCubePipe cube;
    cube.Init(128 * 1024, 32 * 1024, 32 * 1024, 64 * 1024);
    auto l1Akk = cube.L1AtFp32(0);           // 16 KB (64x64 FP32)
    auto l1Tmp = cube.L1AtFp32(16 * 1024);   // 16 KB (64x64 FP32)
    auto l1Vb = cube.L1AtFp32(32 * 1024);    // 32 KB (64x128 FP32)
    auto l1Kbg = cube.L1AtFp32(64 * 1024);   // 32 KB (64x128 FP32)
    auto l1Eye = cube.L1AtFp32(96 * 1024);   //  1 KB (16x16 FP32)
    auto l1Work = cube.L1AtFp32(100 * 1024); //  4 KB (4x16x16 FP32)
    auto l1Eye64 = cube.L1AtFp32(104 * 1024);// 16 KB (64x64 FP32)
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    bool eyeLoaded = false;

    for (uint32_t j = 0, job = core; job < totalJobs; ++j, job += numCube) {
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      const uint32_t slot = j & 1U;
      GM_ADDR slotBase = prepCoreBase + slot * CP1_PREP_SLOT_BYTES;

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(0U + slot);

      if (!eyeLoaded) {
        GlobalTensor<float> eyeGm;
        eyeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsEye16Off), 256);
        cube.CopyGmToL1NzFp32(l1Eye, eyeGm, 16, 16, 16, 16);
        if (t->saveForBwd != 0U) {
          GlobalTensor<float> eye64Gm;
          eye64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsEye16Off + 1024ULL), 4096);
          cube.CopyGmToL1NzFp32(l1Eye64, eye64Gm, 64, 64, 64, 64);
        }
        cube.WaitMte2ToMte1();
        eyeLoaded = true;
      }

      for (uint32_t lane = 0; lane < 2U; ++lane) {
        GM_ADDR laneBase = slotBase + lane * CP1_PREP_LANE_BYTES;
        __gm__ float *inPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBIN);
        __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBOUT);

        // Reuse l1Akk(0..16KB) as 32x128 FP32 (16KB) and l1Vb(32KB..64KB) as Nx128 FP32 (<=24KB)
        RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0, inPtr + 48ULL * d, inPtr + 192ULL * d, outPtr + 0ULL, d, 16);
        RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0, inPtr + 96ULL * d, inPtr + 208ULL * d, outPtr + 512ULL, d, 32);
        RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0, inPtr + 144ULL * d, inPtr + 240ULL * d, outPtr + 1536ULL, d, 48);
        for (uint32_t a = 0; a < 4U; ++a) {
          const uint64_t dRowOff = a * 48ULL;
          RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0, inPtr + dRowOff * d, inPtr + (dRowOff + 32ULL) * d,
                              outPtr + 3072ULL + a * 512ULL, d, 16);
        }
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(2U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + slot);

      for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t h = (pair << 1) + lane;
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        GM_ADDR laneBase = slotBase + lane * CP1_PREP_LANE_BYTES;

        GlobalTensor<float> akkGm, vbGm, kbgGm, wGm, uGm, tmp64Gm, work16Gm;
        akkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_AKK), C * C);
        vbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_VBETA), C * d);
        kbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_KBG), C * d);
        tmp64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_TMP64), C * C);
        work16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_WORK16), 1024);
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + hcIdx * C * d, C * d);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);

        cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
        cube.CopyGmToL1NzFp32(l1Vb, vbGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1Kbg, kbgGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        // 4 diagonal 16x16 exact FP32 inversions -> write into akkGm(a*16, a*16)
        for (uint32_t a = 0; a < 4U; ++a) {
          cube.InvertDiag16ToGmFp32(l1Akk, a * 16U, l1Eye, l1Work, work16Gm, akkGm);
        }
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
        cube.WaitMte2ToMte1();

        // Off-diagonal 16x16 Schur blocks (16,0) and (48,32)
        cube.SubMatmul64ToGmFp32(l1Akk, 16, 16, l1Akk, 16, 0, tmp64Gm, 0, 0, 16, 16, 16);
        cube.SubMatmul64ToGmFp32(l1Akk, 48, 48, l1Akk, 48, 32, tmp64Gm, 32, 0, 16, 16, 16);
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Tmp, tmp64Gm, 64, 64, 64, 64);
        cube.WaitMte2ToMte1();

        cube.SubMatmul64ToGmFp32(l1Tmp, 0, 0, l1Akk, 0, 0, akkGm, 16, 0, 16, 16, 16);
        cube.SubMatmul64ToGmFp32(l1Tmp, 32, 0, l1Akk, 32, 32, akkGm, 48, 32, 16, 16, 16);
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
        cube.WaitMte2ToMte1();

        // Final 32x32 Schur block (32,0)
        cube.SubMatmul64ToGmFp32(l1Akk, 32, 32, l1Akk, 32, 0, tmp64Gm, 0, 0, 32, 32, 32);
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Tmp, tmp64Gm, 64, 64, 64, 64);
        cube.WaitMte2ToMte1();

        cube.SubMatmul64ToGmFp32(l1Tmp, 0, 0, l1Akk, 0, 0, akkGm, 32, 0, 32, 32, 32);
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
        cube.WaitMte2ToMte1();

        if (t->saveForBwd != 0U) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          GlobalTensor<float> mInvCacheGm;
          mInvCacheGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.mInvOff) + hcIdx * C * C,
              C * C);
          cube.LoadL0A_NoT_Fp32(A, l1Akk, 64, 64, 64);
          cube.LoadL0B_NoT_Fp32(B, l1Eye64, 64, 64, 64, 64);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, 64, 64, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(mInvCacheGm, C0, 64, 64, 64);
          cube.WaitFixToM();
        }

        cube.LoadL0A_NoT_Fp32(A, l1Akk, 64, 64, 64);
        cube.LoadL0B_NoT_Fp32(B, l1Vb, 64, d, 64, d);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(uGm, C0, 64, d, d);
        if (t->saveForBwd != 0U && !fwdBases.directCache) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          GlobalTensor<float> uCacheGm;
          uCacheGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.uOff) + hcIdx * C * d, C * d);
          cube.StoreFp32Gm(uCacheGm, C0, 64, d, d);
        }
        cube.WaitFixToM();

        cube.LoadL0B_NoT_Fp32(B, l1Kbg, 64, d, 64, d);
        cube.WaitMte1ToMte2();
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(wGm, C0, 64, d, d);
        if (t->saveForBwd != 0U && !fwdBases.directCache) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          GlobalTensor<float> wCacheGm;
          wCacheGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.wOff) + hcIdx * C * d, C * d);
          cube.StoreFp32Gm(wCacheGm, C0, 64, d, d);
        }
        cube.WaitFixToM();
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(6U + slot);
    }

    cube.Destroy();
  }
}

// ---------------------------------------------------------------------------
// Phase 3: 1:2 AIC <-> 2xAIV Fused FwdH + FinalizeO + Overlapped GatedRMSNorm
// Supports: CP=1 (initFromExcl=false, publishRank0State=false),
//           CP>1 Rank 0 (initFromExcl=false, publishRank0State=true),
//           CP>1 Rank>=1 Pass-2 (initFromExcl=true, publishRank0State=false)!
// ---------------------------------------------------------------------------
__aicore__ inline void RunCp1FusedFwdHAic(uint32_t core, GM_ADDR *inputList,
                                          const HyperMegaKdaLaunchTilingData *t,
                                          uint32_t singleHead = 0xFFFFFFFFU,
                                          bool skipLastDs = false) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR scBase = ws + t->wsFwdHScratchOff + static_cast<uint64_t>(core) * t->wsFwdHScratchStride;

    GlobalTensor<float> wsGm, dsGm, hGm, vnGm;
    GlobalTensor<bfloat16_t> oGm0, oGm1;
    wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_WS), C * d);
    dsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_DS), d * d);
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_H), d * d);
    vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_VN), C * d);
    oGm0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O0), C * d);
    oGm1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O1), C * d);

    KdaRawCubePipe cube;
    cube.Init(160 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1H = cube.L1AtFp32(0);           // 64 KB
    auto l1W = cube.L1AtFp32(64 * 1024);   // 32 KB
    auto l1Qg = cube.L1AtFp32(96 * 1024);  // 32 KB
    auto l1Vn = cube.L1AtFp32(128 * 1024); // 32 KB
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    const uint32_t first = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = first; h < end; h += numCube) {
      for (uint32_t c = 0; c < numChunks; ++c) {
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        GlobalTensor<float> wGm, qgGm, aqkGm, kgGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hcIdx * C * d, C * d);
        aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hcIdx * C * C, C * C);
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hcIdx * C * d, C * d);

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);

        cube.CopyGmToL1NzFp32(l1H, hGm, d, d, d, d);
        cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
        cube.LoadL0B_NoT_Fp32(B, l1H, d, d, d, d);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, d, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(wsGm, C0, 64, d, d);
        cube.WaitFixToM();
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);

        cube.LoadL0A_NoT_Fp32(A, l1Qg, 64, d, 64);
        // l1H is already loaded in L0B (64 KB)!
        cube.WaitMte1ToMte2();
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, d, true);
        cube.WaitMToMte1();

        cube.CopyGmToL1NzFp32(l1W, aqkGm, 64, 64, 64, 64);
        cube.CopyGmToL1NzFp32(l1Qg, kgGm, 64, d, d, 64);

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
        cube.CopyGmToL1NzFp32(l1Vn, vnGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        cube.LoadL0A_NoT_Fp32(A, l1W, 64, 64, 64);
        cube.LoadL0B_NoT_Fp32(B, l1Vn, 64, d, 64, d);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, 64, false);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreBf16Gm((c & 1U) ? oGm1 : oGm0, C0, 64, d, d);
        cube.WaitFixToM();

        if (!(skipLastDs && (c + 1U == numChunks))) {
          cube.LoadL0A_Trans_Fp32(A, l1Qg, d, 64, 64, d);
          // l1Vn is already loaded in L0B (32 KB)!
          cube.WaitMte1ToMte2();
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, d, d, 64, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(dsGm, C0, d, d, d);
          cube.WaitFixToM();
        } else {
          cube.WaitMte1ToMte2();
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(3);
      }
    }
    cube.Destroy();
  }
}

__aicore__ inline void RunCp1GatedRmsNorm32(
    LocalTensor<float> &wFp, LocalTensor<bfloat16_t> &oBf, LocalTensor<bfloat16_t> &gBf,
    LocalTensor<float> &oFp, LocalTensor<float> &gFp, LocalTensor<float> &tmp,
    LocalTensor<float> &rmsVec, LocalTensor<float> &rmsBrcb,
    __gm__ bfloat16_t *oSrcPtr, __gm__ bfloat16_t *gOutPtr, __gm__ bfloat16_t *dstPtr,
    uint32_t d, uint32_t totalHeadDim, float eps,
    __gm__ bfloat16_t *oAttnCacheDst = nullptr, __gm__ float *oRstdCacheDst = nullptr) {
  constexpr uint32_t R = 32U;
  const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(d));
  const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
  const uint16_t stride = static_cast<uint16_t>(((totalHeadDim - d) * 2U) / 32U);

  GlobalTensor<bfloat16_t> oGm, gGm, dGm;
  oGm.SetGlobalBuffer(oSrcPtr, R * d);
  gGm.SetGlobalBuffer(gOutPtr, static_cast<uint64_t>(R) * totalHeadDim);
  dGm.SetGlobalBuffer(dstPtr, static_cast<uint64_t>(R) * totalHeadDim);

  DataCopy(oBf, oGm, R * d);
  DataCopyParams inPG{R, blockLen, stride, 0};
  DataCopy(gBf, gGm, inPG);
  PipeBarrier<PIPE_ALL>();
  // Overlap oAttnCache MTE3 store (reads oBf) with Cast + RMSNorm + gFp sigmoid!
  if (oAttnCacheDst != nullptr) {
    GlobalTensor<bfloat16_t> oaGm;
    oaGm.SetGlobalBuffer(oAttnCacheDst, R * d);
    DataCopy(oaGm, oBf, R * d);
  }

  Cast(oFp, oBf, RoundMode::CAST_NONE, R * d);
  Cast(gFp, gBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();

  // Interleave oFp RMSNorm reduction with gFp sigmoid computation!
  Mul(tmp, oFp, oFp, R * d);
  Muls(gFp, gFp, -1.0f, R * d);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  Add(tmp, tmp, tmp[64], 64, R, foldP);
  Mins(gFp, gFp, 80.0f, R * d);
  PipeBarrier<PIPE_V>();
  WholeReduceSum(rmsVec, tmp, 64, static_cast<int32_t>(R), 1, 1, 16);
  Maxs(gFp, gFp, -80.0f, R * d);
  PipeBarrier<PIPE_V>();
  Muls(rmsVec, rmsVec, invD, R);
  Exp(gFp, gFp, R * d);
  PipeBarrier<PIPE_V>();
  Adds(rmsVec, rmsVec, eps, R);
  Adds(gFp, gFp, 1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Sqrt(rmsVec, rmsVec, R);
  Duplicate(tmp, 1.0f, R * d);
  PipeBarrier<PIPE_V>();
  Div(rmsVec, tmp, rmsVec, R);
  Div(gFp, tmp, gFp, R * d);
  PipeBarrier<PIPE_V>();
  Cast(gBf, gFp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_V>();

  // Overlap oRstdCache MTE3 store (reads rmsVec) with Brcb + oFp scaling!
  // Also drain oAttnCache MTE3 before Cast(oBf, oFp) below.
  if (oRstdCacheDst != nullptr) {
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> orGm;
    orGm.SetGlobalBuffer(oRstdCacheDst, R);
    DataCopy(orGm, rmsVec, R);
  }
  Brcb(rmsBrcb, rmsVec, static_cast<uint8_t>(R / 8U), {1, 8});
  Cast(gFp, gBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  Mul(oFp, oFp, rmsBrcb, 64, R, scaleP);
  Mul(oFp[64], oFp[64], rmsBrcb, 64, R, scaleP);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
  Mul(oFp, oFp, wFp, 64, R, wMul);
  Mul(oFp[64], oFp[64], wFp[64], 64, R, wMul);
  // Ensure oAttnCache MTE3 on oBf is complete before overwriting oBf!
  if (oAttnCacheDst != nullptr && oRstdCacheDst == nullptr) {
    PipeBarrier<PIPE_ALL>();
  } else {
    PipeBarrier<PIPE_V>();
  }
  // Match the model's separate BF16 RMSNorm output and sigmoid output.
  Cast(oBf, oFp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_V>();
  Cast(oFp, oBf, RoundMode::CAST_NONE, R * d);
  PipeBarrier<PIPE_V>();
  Mul(oFp, oFp, gFp, R * d);
  PipeBarrier<PIPE_V>();

  Cast(oBf, oFp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_ALL>();
  DataCopyParams outP{R, blockLen, 0, stride};
  DataCopy(dGm, oBf, outP);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunCp1FusedFwdHAiv(uint32_t wid, GM_ADDR *inputList,
                                          const HyperMegaKdaLaunchTilingData *t,
                                          bool initFromExcl = false, bool publishRank0State = false,
                                          uint32_t singleHead = 0xFFFFFFFFU,
                                          bool initFromRecvBuf = false,
                                          uint32_t ckptChunkIdx = 0xFFFFFFFFU) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t halfD = d >> 1;
    const uint32_t numChunks = t->numChunks;
    const uint32_t totalHeadDim = H * d;
    const float eps = BitsToFloat(t->normEpsBits);
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR scBase = ws + t->wsFwdHScratchOff + static_cast<uint64_t>(core) * t->wsFwdHScratchStride;

    __gm__ float *wsPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_WS);
    __gm__ float *dsPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_DS);
    __gm__ float *hPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_H);
    __gm__ float *vnPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_VN);
    __gm__ bfloat16_t *oPtr0 = reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O0);
    __gm__ bfloat16_t *oPtr1 = reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O1);
    __gm__ bfloat16_t *gOutAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_WGB]);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_OUT]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uState = 0;
    const uint32_t uWNorm = uState + halfD * d * 4;
    const uint32_t uWork = uWNorm + d * 4;

    const uint32_t uB1 = uWork;
    const uint32_t uB2 = uB1 + halfD * d * 4;
    const uint32_t uBf = uB2 + halfC * d * 4;
    const uint32_t uExpG = uBf + halfD * d * 2;
    const uint32_t uExpGBrcb = uExpG + halfD * 4;

    const uint32_t uOBf = uWork;
    const uint32_t uGBf = uOBf + halfC * d * 2;
    const uint32_t uOFp = uGBf + halfC * d * 2;
    const uint32_t uGFp = uOFp + halfC * d * 4;
    const uint32_t uTmp = uGFp + halfC * d * 4;
    const uint32_t uRms = uTmp + halfC * d * 4;
    const uint32_t uRmsBrcb = uRms + halfC * 4;

    pipe.InitBuffer(buf, uExpGBrcb + halfD * 8 * 4 + 64U);

    LocalTensor<float> sUb = buf.GetWithOffset<float>(halfD * d, uState);
    LocalTensor<float> wNormFp = buf.GetWithOffset<float>(d, uWNorm);

    LocalTensor<float> b1 = buf.GetWithOffset<float>(halfD * d, uB1);
    LocalTensor<float> b2 = buf.GetWithOffset<float>(halfC * d, uB2);
    LocalTensor<bfloat16_t> bfOut = buf.GetWithOffset<bfloat16_t>(halfD * d, uBf);
    LocalTensor<float> expG = buf.GetWithOffset<float>(halfD, uExpG);
    LocalTensor<float> expGBrcb = buf.GetWithOffset<float>(halfD * 8, uExpGBrcb);

    LocalTensor<bfloat16_t> oBf = buf.GetWithOffset<bfloat16_t>(halfC * d, uOBf);
    LocalTensor<bfloat16_t> gBf = buf.GetWithOffset<bfloat16_t>(halfC * d, uGBf);
    LocalTensor<float> oFp = buf.GetWithOffset<float>(halfC * d, uOFp);
    LocalTensor<float> gFp = buf.GetWithOffset<float>(halfC * d, uGFp);
    LocalTensor<float> tmp = buf.GetWithOffset<float>(halfC * d, uTmp);
    LocalTensor<float> rmsVec = buf.GetWithOffset<float>(halfC, uRms);
    LocalTensor<float> rmsBrcb = buf.GetWithOffset<float>(halfC * 8, uRmsBrcb);

    {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_ONORMW]), d);
      DataCopy(oBf, wGm, d);
      PipeBarrier<PIPE_ALL>();
      Cast(wNormFp, oBf, RoundMode::CAST_NONE, d);
      PipeBarrier<PIPE_ALL>();
    }

    const uint32_t vRowOff = sub * halfC;
    const uint32_t sRowOff = sub * halfD;

    const uint32_t first = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = first; h < end; h += numCube) {
      const uint32_t g = h / t->headsPerGroup;
      const uint32_t hInG = h % t->headsPerGroup;
      const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
      const uint64_t headElemOff = static_cast<uint64_t>(hInG) * d * d + sRowOff * d;

      if (initFromRecvBuf) {
        GlobalTensor<float> hInitGm;
        hInitGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_RECV_BUF] + t->recvScanOff) +
                (static_cast<uint64_t>(h) * d + sRowOff) * d,
            halfD * d);
        DataCopy(sUb, hInitGm, halfD * d);
        PipeBarrier<PIPE_ALL>();
      } else if (initFromExcl) {
        GlobalTensor<float> exGm;
        exGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanExclOff + groupOff) + headElemOff,
                             halfD * d);
        DataCopy(sUb, exGm, halfD * d);
        PipeBarrier<PIPE_ALL>();
      } else {
        Duplicate(sUb, 0.0f, halfD * d);
        PipeBarrier<PIPE_V>();
      }
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> hGm;
        hGm.SetGlobalBuffer(hPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
        DataCopy(hGm, sUb, halfD * d);
        if (t->saveForBwd != 0U) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          const uint64_t hc0 = static_cast<uint64_t>(h) * numChunks;
          GlobalTensor<float> hcCacheGm;
          hcCacheGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
                  (hc0 * d + sRowOff) * d,
              halfD * d);
          DataCopy(hcCacheGm, sUb, halfD * d);
        }
        PipeBarrier<PIPE_ALL>();
      }
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

      for (uint32_t c = 0; c < numChunks; ++c) {
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);

        {
          GlobalTensor<float> uGm, wsGm, vnGm;
          uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + hcIdx * C * d + vRowOff * d,
                              halfC * d);
          wsGm.SetGlobalBuffer(wsPtr + vRowOff * d, halfC * d);
          vnGm.SetGlobalBuffer(vnPtr + vRowOff * d, halfC * d);

          DataCopy(b1, uGm, halfC * d);
          DataCopy(b2, wsGm, halfC * d);
          PipeBarrier<PIPE_ALL>();
          Sub(b1, b1, b2, halfC * d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(vnGm, b1, halfC * d);
          if (t->saveForBwd != 0U) {
            const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
            GlobalTensor<float> vnCacheGm;
            vnCacheGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.vNewOff) +
                    (hcIdx * C + vRowOff) * d,
                halfC * d);
            DataCopy(vnCacheGm, b1, halfC * d);
          }
          PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(2);

        if (c > 0U) {
          const uint32_t prevC = c - 1U;
          const uint64_t rAbs = static_cast<uint64_t>(prevC) * C + vRowOff;
          __gm__ bfloat16_t *oSrc = ((prevC & 1U) ? oPtr1 : oPtr0) + vRowOff * d;
          __gm__ bfloat16_t *oaDst = nullptr;
          __gm__ float *orDst = nullptr;
          if (t->saveForBwd != 0U) {
            const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
            const uint64_t prevHc = static_cast<uint64_t>(h) * numChunks + prevC;
            oaDst = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheL.oAttnOff) +
                    (prevHc * C + vRowOff) * d;
            orDst = reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.oRstdOff) +
                    static_cast<uint64_t>(h) * t->seqLocal + rAbs;
          }
          RunCp1GatedRmsNorm32(
              wNormFp, oBf, gBf, oFp, gFp, tmp, rmsVec, rmsBrcb,
              oSrc, gOutAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
              outAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
              d, totalHeadDim, eps, oaDst, orDst);
        }

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);

        const bool doPublishHere = publishRank0State &&
            ((ckptChunkIdx < numChunks) ? (c == ckptChunkIdx) : (c + 1U == numChunks));
        if (c + 1U < numChunks || doPublishHere) {
          GlobalTensor<float> egGm, dsGm;
          egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hcIdx * d + sRowOff, halfD);
          dsGm.SetGlobalBuffer(dsPtr + sRowOff * d, halfD * d);
          DataCopy(expG, egGm, halfD);
          DataCopy(b1, dsGm, halfD * d);
          PipeBarrier<PIPE_ALL>();

          Brcb(expGBrcb, expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
          PipeBarrier<PIPE_V>();
          BinaryRepeatParams sScale{1, 1, 0, 16, 16, 1};
          Mul(sUb, sUb, expGBrcb, 64, static_cast<uint8_t>(halfD), sScale);
          Mul(sUb[64], sUb[64], expGBrcb, 64, static_cast<uint8_t>(halfD), sScale);
          PipeBarrier<PIPE_V>();
          Add(sUb, sUb, b1, halfD * d);
          PipeBarrier<PIPE_V>();

          if (doPublishHere) {
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<float> sendBGm;
            if (t->cpSize == 1U) {
              sendBGm.SetGlobalBuffer(
                  reinterpret_cast<__gm__ float *>(inputList[IDX_SEND_BUF] + t->sendScanOff) +
                      (static_cast<uint64_t>(h) * d + sRowOff) * d,
                  halfD * d);
            } else {
              sendBGm.SetGlobalBuffer(
                  reinterpret_cast<__gm__ float *>(inputList[IDX_SEND_BUF] + t->sendScanOff + groupOff) + headElemOff,
                  halfD * d);
            }
            DataCopy(sendBGm, sUb, halfD * d);
            PipeBarrier<PIPE_ALL>();
          }
          if (c + 1U < numChunks) {
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<float> hGm;
            hGm.SetGlobalBuffer(hPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
            DataCopy(hGm, sUb, halfD * d);
            if (t->saveForBwd != 0U) {
              const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
              GlobalTensor<float> hcCacheGm;
              hcCacheGm.SetGlobalBuffer(
                  reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
                      ((hcIdx + 1ULL) * d + sRowOff) * d,
                  halfD * d);
              DataCopy(hcCacheGm, sUb, halfD * d);
            }
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
          }
        }
      }

      {
        const uint32_t lastC = numChunks - 1U;
        const uint64_t rAbs = static_cast<uint64_t>(lastC) * C + vRowOff;
        __gm__ bfloat16_t *oSrc = ((lastC & 1U) ? oPtr1 : oPtr0) + vRowOff * d;
        __gm__ bfloat16_t *oaDst = nullptr;
        __gm__ float *orDst = nullptr;
        if (t->saveForBwd != 0U) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          const uint64_t lastHc = static_cast<uint64_t>(h) * numChunks + lastC;
          oaDst = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheL.oAttnOff) +
                  (lastHc * C + vRowOff) * d;
          orDst = reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.oRstdOff) +
                  static_cast<uint64_t>(h) * t->seqLocal + rAbs;
        }
        RunCp1GatedRmsNorm32(
            wNormFp, oBf, gBf, oFp, gFp, tmp, rmsVec, rmsBrcb,
            oSrc, gOutAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
            outAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
            d, totalHeadDim, eps, oaDst, orDst);
      }
    }

    pipe.Destroy();
  }
}

__aicore__ inline void SaveInterSummaryTransition(
    uint32_t h, uint32_t wid, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t H = t->numHeads;
  if (t->saveForBwd != 0U) {
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, t->headDim, t->chunkSize);
    const uint32_t sub = wid & 1U;
    const uint32_t d = t->headDim;
    const uint32_t halfD = d >> 1;
    const uint32_t g = h / t->headsPerGroup;
    const uint32_t hInG = h % t->headsPerGroup;
    const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
    const uint64_t headElemOff = static_cast<uint64_t>(hInG) * d * d + sub * halfD * d;
    TPipe aPipe;
    TBuf<TPosition::VECCALC> aBuf;
    aPipe.InitBuffer(aBuf, halfD * d * 4U + 64U);
    LocalTensor<float> aTmp = aBuf.GetWithOffset<float>(halfD * d, 0);
    GlobalTensor<float> srcA, dstA;
    srcA.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(inputList[IDX_WORKSPACE] + t->wsScanSelfOff + groupOff +
                                         t->sendScanGroupHalfBytes) + headElemOff,
        halfD * d);
    dstA.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.aRankOff) +
            (static_cast<uint64_t>(h) * d + sub * halfD) * d,
        halfD * d);
    DataCopy(aTmp, srcA, halfD * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dstA, aTmp, halfD * d);
    PipeBarrier<PIPE_ALL>();
    aPipe.Destroy();
  }
}

// CP16 prefix pipeline work is ordered independently for each head. Each
// sender owns a destination half-head and its cache-line-aligned signal.
constexpr uint32_t PREFIX_WAVE_HEADS = 24U;
constexpr uint32_t PREFIX_WAVE_EVENT_BASE = 256U;
constexpr uint32_t PREFIX_HEAD_PROFILE_BASE = 160U;

__aicore__ inline uint32_t PrefixHeadProfileOffset(uint32_t stage, uint32_t head,
                                                     const HyperMegaKdaLaunchTilingData *t) {
  return PREFIX_HEAD_PROFILE_BASE + 16U * (stage * t->numHeads + head);
}

__aicore__ inline uint32_t PrefixWaveSignal(const HyperMegaKdaLaunchTilingData *t,
                                             uint32_t stage, uint32_t h, uint32_t sub) {
  return 16U * (PREFIX_WAVE_EVENT_BASE + 2U * (stage * t->numHeads + h) + sub);
}

__aicore__ inline void WaitPrefixWave(GM_ADDR events, uint32_t signal, int32_t gen) {
  aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(events) + signal, ACLSHMEM_CMP_GE, gen);
}

__aicore__ inline void PublishPrefixWave(GM_ADDR events, uint32_t signal, int32_t gen) {
  GlobalTensor<int32_t> ready;
  ready.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(events) + signal, 16U);
  ready.SetValue(0, gen);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready);
}

__aicore__ inline void SavePrefixWaveStamps(GM_ADDR *inputs, uint32_t offset, const uint32_t *stamps,
                                            uint32_t count) {
  GlobalTensor<uint32_t> diag;
  diag.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputs[IDX_DIAG]) + offset, 16U);
  for (uint32_t i = 0; i < count; ++i) {
    diag.SetValue(i, stamps[i]);
  }
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(diag);
}

__aicore__ inline void SendPrefixWaveHead(
    uint32_t h, uint32_t sub, uint32_t round, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t stride = 1U << round;
  const uint32_t rank = t->cpRank;
  if (rank + stride >= t->cpSize) {
    return;
  }

  uint32_t slot = 0U;
  if (rank > 0U && round > 0U) {
    // A rank without a new predecessor keeps its last inclusive state.
    uint32_t last = round;
    while (last > 1U && rank < (1U << (last - 1U))) {
      --last;
    }
    slot = last & 1U;
  }
  const bool hasM = rank >= stride;
  const uint64_t halfBytes = static_cast<uint64_t>(t->headDim) * t->headDim * 2U;
  const uint64_t group = (h / t->headsPerGroup) * 2ULL * t->sendScanGroupHalfBytes;
  const uint64_t off = group + (2ULL * (h % t->headsPerGroup) + sub) * halfBytes;
  const int64_t src = t->sendScanOff + slot * t->sendScanSlotBytes + off;
  const int64_t dst = t->recvScanOff + round * t->sendScanSlotBytes + off;
  const int64_t signal = PrefixWaveSignal(t, round, h, sub);
  GM_ADDR rb = inputs[IDX_RECV_BUF];
  GM_ADDR sb = inputs[IDX_SEND_BUF];
  GM_ADDR ev = inputs[IDX_EVENT];
  RunFastShmemPutSet(rb, sb, ev, signal, gen, dst, src, halfBytes, rank + stride, !hasM);
  if (hasM) {
    const uint64_t matrix = t->sendScanGroupHalfBytes;
    RunFastShmemPutSet(rb, sb, ev, signal, gen, dst + matrix, src + matrix, halfBytes, rank + stride, true);
  }
}

__aicore__ inline void RunPrefixWaveTreeAiv(
    uint32_t h, uint32_t sub, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t,
    bool trace) {
  uint32_t stamps[16]{};
  if (trace) {
    stamps[0] = static_cast<uint32_t>(GetSystemCycle());
  }
  for (uint32_t round = 0; round < t->scanRounds; ++round) {
    if (round != 0U) {
      SendPrefixWaveHead(h, sub, round, gen, inputs, t);
    }
    if (trace) {
      stamps[1U + 3U * round] = static_cast<uint32_t>(GetSystemCycle());
    }
    if (t->cpRank >= (1U << round)) {
      WaitPrefixWave(inputs[IDX_EVENT], PrefixWaveSignal(t, round, h, sub), gen);
      if (trace) {
        stamps[2U + 3U * round] = static_cast<uint32_t>(GetSystemCycle());
      }
      TaskDesc task{};
      task.task_index = h;
      task.extra_value_0 = 1U;
      task.extra_value_1 = round;
      ExecuteScanMergeAiv(task, inputs, t);
      if (trace) {
        stamps[3U + 3U * round] = static_cast<uint32_t>(GetSystemCycle());
      }
    }
  }
  if (trace) {
    SavePrefixWaveStamps(inputs, PrefixHeadProfileOffset(1U, h, t), stamps, 13U);
  }
}

__aicore__ inline void RunPrefixWaveTreeAic(uint32_t h, GM_ADDR *inputs,
                                              const HyperMegaKdaLaunchTilingData *t) {
  for (uint32_t round = 0; round < t->scanRounds; ++round) {
    if (t->cpRank >= (1U << round)) {
      TaskDesc task{};
      task.task_index = h;
      task.extra_value_0 = 1U;
      task.extra_value_1 = round;
      ExecuteScanMergeAic(task, inputs, t);
    }
  }
}

struct PrefixWaveRoles {
  uint32_t summary;
  uint32_t scan;
};

__aicore__ inline PrefixWaveRoles GetPrefixWaveRoles(uint32_t mode, uint32_t rank, uint32_t cp) {
  if (rank + 1U == cp) {
    return {0U, 8U};
  }
  return mode == 2U ? PrefixWaveRoles{12U, 4U} : PrefixWaveRoles{8U, 8U};
}

__aicore__ inline uint32_t RotatedPrefixHead(uint32_t job, uint32_t core) {
  // Four independent groups traverse the same four waves from different
  // starting points. Every rank uses the same order for a given head.
  const uint32_t wave = (job / PREFIX_WAVE_HEADS + core / 6U) & 3U;
  return wave * PREFIX_WAVE_HEADS + core;
}

__aicore__ inline void RunPrefixPipelineAic(
    uint32_t core, uint32_t mode, bool pairSummary, bool rotate, GM_ADDR *inputs,
    const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t rank = t->cpRank;
  if (rank == 0U) {
    if (rotate) {
      for (uint32_t job = core; job < t->numHeads; job += PREFIX_WAVE_HEADS) {
        RunCp1FusedFwdHAic(core, inputs, t, RotatedPrefixHead(job, core));
      }
    } else {
      RunCp1FusedFwdHAic(core, inputs, t);
    }
    return;
  }
  const PrefixWaveRoles roles = GetPrefixWaveRoles(mode, rank, t->cpSize);
  const bool all = mode == 1U;
  const uint32_t scanEnd = roles.summary + roles.scan;
  const bool summary = all ? rank + 1U < t->cpSize : core < roles.summary;
  const bool scan = all || (core >= roles.summary && core < scanEnd);
  const bool pass2 = all || core >= scanEnd;
  const uint32_t first = all || summary ? core : core - (scan ? roles.summary : scanEnd);
  const uint32_t step = all ? t->numCubeCores : (summary ? roles.summary : scan ? roles.scan : t->numCubeCores - scanEnd);
  const bool paired = pairSummary && summary;
  GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
  const uint32_t headsPerJob = paired ? 2U : 1U;
  for (uint32_t job = first; job < t->numHeads; job += headsPerJob * step) {
    const uint32_t h = rotate ? RotatedPrefixHead(job, core) : job;
    if (paired) {
      RunBatchedInterSummaryAic<true, 2>(h, inputs, t, scratch, step);
    } else if (summary) {
      TaskDesc task{};
      task.task_index = h;
      ExecuteInterSummaryAic(task, inputs, t);
    }
    for (uint32_t index = 0; index < headsPerJob; ++index) {
      const uint32_t head = h + index * step;
      if (scan) {
        RunPrefixWaveTreeAic(head, inputs, t);
      }
      if (pass2) {
        RunCp1FusedFwdHAic(core, inputs, t, head);
      }
    }
  }
}

__aicore__ inline void RunPrefixPipelineAiv(
    uint32_t wid, uint32_t mode, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t,
    bool trace, bool pairSummary, bool rotate) {
  const uint32_t rank = t->cpRank;
  const uint32_t core = wid >> 1U;
  const uint32_t sub = wid & 1U;
  const bool record = trace && sub == 0U;
  if (rank == 0U) {
    for (uint32_t job = core; job < t->numHeads; job += t->numCubeCores) {
      const uint32_t h = rotate ? RotatedPrefixHead(job, core) : job;
      RunCp1FusedFwdHAiv(wid, inputs, t, false, true, h);
      for (uint32_t round = 0; round < t->scanRounds; ++round) {
        SendPrefixWaveHead(h, sub, round, gen, inputs, t);
      }
    }
    return;
  }
  const PrefixWaveRoles roles = GetPrefixWaveRoles(mode, rank, t->cpSize);
  const bool all = mode == 1U;
  const uint32_t scanEnd = roles.summary + roles.scan;
  const bool summary = all ? rank + 1U < t->cpSize : core < roles.summary;
  const bool scan = all || (core >= roles.summary && core < scanEnd);
  const bool pass2 = all || core >= scanEnd;
  const uint32_t first = all || summary ? core : core - (scan ? roles.summary : scanEnd);
  const uint32_t step = all ? t->numCubeCores : (summary ? roles.summary : scan ? roles.scan : t->numCubeCores - scanEnd);
  GM_ADDR ev = inputs[IDX_EVENT];
  const bool paired = pairSummary && summary;
  GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
  const uint32_t headsPerJob = paired ? 2U : 1U;
  for (uint32_t job = first; job < t->numHeads; job += headsPerJob * step) {
    const uint32_t h = rotate ? RotatedPrefixHead(job, core) : job;
    if (summary) {
      const uint32_t start = record ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
      if (paired) {
        RunTwoHeadInterSummaryAiv(h, sub, inputs, t, scratch, step);
      } else {
        TaskDesc task{};
        task.task_index = h;
        ExecuteInterSummaryAiv(task, inputs, t);
      }
      for (uint32_t index = 0; index < headsPerJob; ++index) {
        const uint32_t head = h + index * step;
        SaveInterSummaryTransition(head, wid, inputs, t);
        const uint32_t ready = record ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
        SendPrefixWaveHead(head, sub, 0U, gen, inputs, t);
        if (!all) {
          PublishPrefixWave(ev, PrefixWaveSignal(t, t->scanRounds, head, sub), gen);
        }
        if (record) {
          uint32_t stamps[] = {start, ready, static_cast<uint32_t>(GetSystemCycle())};
          SavePrefixWaveStamps(inputs, PrefixHeadProfileOffset(0U, head, t), stamps, 3U);
        }
      }
    }
    for (uint32_t index = 0; index < headsPerJob; ++index) {
      const uint32_t head = h + index * step;
      if (scan) {
        if (!all && rank + 1U < t->cpSize) {
          WaitPrefixWave(ev, PrefixWaveSignal(t, t->scanRounds, head, sub), gen);
        }
        RunPrefixWaveTreeAiv(head, sub, gen, inputs, t, record);
        if (!all) {
          PublishPrefixWave(ev, PrefixWaveSignal(t, t->scanRounds + 1U, head, sub), gen);
        }
      }
      if (pass2) {
        if (!all) {
          WaitPrefixWave(ev, PrefixWaveSignal(t, t->scanRounds + 1U, head, sub), gen);
        }
        const uint32_t start = record ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
        RunCp1FusedFwdHAiv(wid, inputs, t, true, false, head);
        if (record) {
          uint32_t stamps[] = {start, static_cast<uint32_t>(GetSystemCycle())};
          SavePrefixWaveStamps(inputs, PrefixHeadProfileOffset(2U, head, t), stamps, 2U);
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Entry 1: CP=1 Dedicated Fast Path
// ---------------------------------------------------------------------------
__aicore__ inline void RunCp1FastPath(uint32_t blockIdx, GM_ADDR *inputList,
                                      const HyperMegaKdaLaunchTilingData *t) {
  const bool isStateful = (t->cpMode >= 8U && t->cpMode < 16U);
  const uint32_t stateFlags = isStateful ? (t->cpMode - 8U) : 0U;
  const bool hasHInit = (stateFlags & 1U) != 0U;
  const bool hasConvInit = (stateFlags & 2U) != 0U;
  const bool outputHFinal = (stateFlags & 4U) != 0U;
  const uint32_t ckptChunk = isStateful ? t->cpRank : 0xFFFFFFFFU;
  const bool skipLastDs = (!outputHFinal) || (isStateful && ckptChunk + 1U < t->numChunks);
  if ASCEND_IS_AIV {
    RunCp1ShortConv(blockIdx, inputList, t, hasConvInit);
    RunCp1FusedPrepareAiv(blockIdx, inputList, t);
    RunCp1FusedFwdHAiv(blockIdx, inputList, t, false, outputHFinal, 0xFFFFFFFFU, hasHInit, ckptChunk);
  }
  if ASCEND_IS_AIC {
    RunCp1FusedPrepareAic(blockIdx, inputList, t);
    RunCp1FusedFwdHAic(blockIdx, inputList, t, 0xFFFFFFFFU, skipLastDs);
  }
}

// ---------------------------------------------------------------------------
// Entry 2: CP>1 State-Passing (ALLGATHER / PREFIX_SUM) Fused Fast Path!
// ---------------------------------------------------------------------------
__aicore__ inline void RunStatePassingCpFastPath(uint32_t blockIdx, GM_ADDR *inputList,
                                                 const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  const uint32_t G = t->headGroups;
  const bool isPrefix = (t->cpMode == CP_MODE_PREFIX_SUM);
  uint32_t prefixMode = 0U;
  bool tracePrefix = false;
  bool pairSummary = false;
  bool rotateWaves = false;
  const uint64_t prefixLines = PREFIX_WAVE_EVENT_BASE + 2ULL * H * (t->scanRounds + 2U) + 2ULL * (cp + 1U);
  if (isPrefix && cp > 1U && t->headDim == 128U && t->chunkSize == 64U &&
      t->eventCounterBytes / 64U >= prefixLines) {
    // Generalized wave-pipelined prefix scan (F4): works for any cp>1, H, seqLocal.
    // Enable 2-head batched InterSummary whenever H is a multiple of 2*numCube.
    prefixMode = 1U;
    pairSummary = (H >= 2U * numCube) && ((H % (2U * numCube)) == 0U);
    if (inputList[IDX_DIAG] != nullptr) {
      GlobalTensor<uint32_t> diag;
      diag.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_DIAG]), 16U);
      DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(diag);
      const uint32_t tag = diag.GetValue(0);
      if ((tag & 0xFFFFFF00U) == 0x50574600U) {
        prefixMode = tag & 3U;
        pairSummary = ((tag & 8U) != 0U) && (H >= 2U * numCube) && ((H % (2U * numCube)) == 0U);
        rotateWaves = prefixMode == 1U && !pairSummary && (numCube == PREFIX_WAVE_HEADS) && ((tag & 16U) != 0U);
        tracePrefix = (tag & 0x80U) != 0U;
      }
    }
  }

  const uint32_t stripes = MegaKdaStateStripe::Count(H, cp, 2U * numCube, isPrefix,
                                                     t->scanRounds, t->eventCounterBytes);
  const bool checkZero = !isPrefix && cp >= 4U && H >= 32U && t->headDim == 128U &&
      t->eventCounterBytes / 64U >= MegaKdaZeroTransition::RequiredLines(cp, 2U * numCube, stripes);
  const uint64_t waveBase = 1ULL + static_cast<uint64_t>(stripes) * t->scanRounds;
  const bool waveSend = isPrefix && H >= 32U && H >= numCube &&
      waveBase + 2ULL * numCube + 2ULL * (cp + 1U) <= t->eventCounterBytes / 64U;
  if ASCEND_IS_AIV {
    const uint32_t wid = blockIdx;
    const uint32_t core = wid >> 1;
    GM_ADDR sb = inputList[IDX_SEND_BUF];
    GM_ADDR rb = inputList[IDX_RECV_BUF];
    GM_ADDR ev = inputList[IDX_EVENT];

    // Phase 0: Startup SHMEM Ready Dissemination Barrier
    int32_t gen = 0;
    if (wid == 0U) {
      gen = RunFastDisseminationBarrier(ev, t, false);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (wid != 0U) {
      gen = ReadCurrentReadyGen(ev, t);
    }

    // Phase 0.5: 36 KB Causal Conv Halo P2P (rank -> rank + 1)
    RunCpFastHaloExchange(wid, gen, inputList, t);

    // Phase 1: 40-AIV Contiguous 4-Head Row-Tiled ShortConv1d + SiLU + L2Norm (with Halo)
    RunCp1ShortConv(wid, inputList, t, (rank > 0U));

    // Phase 2: 20-AIC <-> 40-AIV Double-Buffered L2-Ring-Buffer FusedPrepare
    RunCp1FusedPrepareAiv(wid, inputList, t);
    if (prefixMode != 0U) {
      RunPrefixPipelineAiv(wid, prefixMode, gen, inputList, t, tracePrefix, pairSummary, rotateWaves);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      if (wid == 0U) {
        RunFastDisseminationBarrier(ev, t, true);
      }
      return;
    }

    const bool recordBaseline = tracePrefix && wid == 0U;
    uint32_t hopStamps[16]{};
    const uint32_t phaseStart = recordBaseline ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
    // Phase 3A (Pass 1): Rank 0 runs 1-pass FusedFwdH+FinalizeO+GatedRMSNorm & publishes B_0;
    //                    Middle ranks run 1:2 InterSummary (B_r, M_r); Last rank skips!
    if (rank == 0U) {
      RunCp1FusedFwdHAiv(wid, inputList, t, false, true);
    } else if (rank + 1U < cp) {
      GM_ADDR scratch = inputList[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
      const uint32_t step = pairSummary ? 2U * numCube : numCube;
      for (uint32_t baseHead = core; baseHead < H; baseHead += step) {
        if (pairSummary) {
          RunTwoHeadInterSummaryAiv(baseHead, wid & 1U, inputList, t, scratch, numCube);
        } else {
          TaskDesc td{};
          td.task_index = baseHead;
          ExecuteInterSummaryAiv(td, inputList, t);
        }
        for (uint32_t h = baseHead; h < baseHead + step; h += numCube) {
          SaveInterSummaryTransition(h, wid, inputList, t);
          if (waveSend) {
            // This AIV owns one half of each head it produces. Send the first
            // prefix hop while the next head is entering the paired Cube.
            const uint64_t halfBytes = static_cast<uint64_t>(t->headDim) * t->headDim * 2U;
            const uint64_t groupOff = (h / t->headsPerGroup) * 2ULL * t->sendScanGroupHalfBytes;
            const uint64_t off = groupOff + (2ULL * (h % t->headsPerGroup) + (wid & 1U)) * halfBytes;
            const int64_t signal = 16ULL * (waveBase + wid);
            RunFastShmemPutSet(rb, sb, ev, signal, gen, t->recvScanOff + off, t->sendScanOff + off,
                               halfBytes, rank + 1U, false);
            const uint64_t matrixOff = off + t->sendScanGroupHalfBytes;
            RunFastShmemPutSet(rb, sb, ev, signal, gen, t->recvScanOff + matrixOff, t->sendScanOff + matrixOff,
                               halfBytes, rank + 1U, h + numCube >= H);
          }
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    const uint32_t treeStart = recordBaseline ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
    // Phase 3B: SHMEM State Exchange & 1:2 Cube-Accelerated Merge
    if (!isPrefix) {
      const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAiv(
          ev, sb + t->sendScanOff, t->eventCounterBytes, wid, 2U * numCube, rank, cp, gen,
          H, t->headDim, t->headsPerGroup, t->sendScanGroupHalfBytes, rank + 1U < cp, rank > 0U);
      // A proven zero transition makes the immediately preceding B sufficient.
      // Keep the same receive slot and stripe signals for that neighbor.
      if (rank + 1U < cp) {
        const uint32_t dst = rank + 1U + wid / stripes;
        const uint32_t stripe = wid % stripes;
        if (dst < cp && (!zeroTransition || dst == rank + 1U)) {
          const bool hasM = (rank > 0U) && !zeroTransition;
          const int64_t nBytes = static_cast<int64_t>(
              hasM ? (2ULL * t->sendScanGroupHalfBytes) : t->sendScanGroupHalfBytes);
          const int64_t sigOff = MegaKdaStateStripe::Signal(rank, stripe, cp);
          for (uint32_t g = 0; g < G; ++g) {
            const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
            const int64_t srcOff = static_cast<int64_t>(t->sendScanOff + groupOff);
            const int64_t dstOff =
                static_cast<int64_t>(t->recvScanOff + rank * t->sendScanSlotBytes + groupOff);
            const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
            const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
            RunFastShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                               static_cast<int64_t>(dst), g + 1U == G);
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      if (rank >= 1U) {
        for (uint32_t h = core; h < H; h += numCube) {
          TaskDesc td{};
          td.task_index = h;
          td.extra_value_0 = 0U;  // ALLGATHER_REDUCE
          td.extra_value_1 = 0U;
          ExecuteScanMergeAiv(td, inputList, t, stripes, gen, zeroTransition);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
    } else {
      // PREFIX_SUM (Exclusive Hillis-Steele Tree-Scan): K = ceil(log2(CP)) rounds!
      for (uint32_t k = 0; k < t->scanRounds; ++k) {
        if (recordBaseline) {
          hopStamps[4U * k] = static_cast<uint32_t>(GetSystemCycle());
        }
        const uint32_t stride = 1U << k;
        if (rank + stride < cp && wid < stripes && !(waveSend && rank > 0U && k == 0U)) {
          const uint32_t stripe = wid;
          const uint32_t dst = rank + stride;
          uint32_t srcPingPong = 0U;
          bool hasM = false;
          if (rank == 0U) {
            srcPingPong = 0U;
            hasM = false;
          } else if (k == 0U) {
            srcPingPong = 0U;
            hasM = (rank >= stride);
          } else if (rank < (1U << (k - 1U))) {
            uint32_t lastK = 0U;
            while ((1U << (lastK + 1U)) <= rank) {
              ++lastK;
            }
            srcPingPong = (lastK + 1U) & 1U;
            hasM = false;
          } else {
            srcPingPong = k & 1U;
            hasM = (rank >= stride);
          }
          const int64_t nBytes = static_cast<int64_t>(
              hasM ? (2ULL * t->sendScanGroupHalfBytes) : t->sendScanGroupHalfBytes);
          const int64_t sigOff = MegaKdaStateStripe::Signal(k, stripe, t->scanRounds);
          for (uint32_t g = 0; g < G; ++g) {
            const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
            const int64_t srcOff =
                static_cast<int64_t>(t->sendScanOff + srcPingPong * t->sendScanSlotBytes + groupOff);
            const int64_t dstOff =
                static_cast<int64_t>(t->recvScanOff + k * t->sendScanSlotBytes + groupOff);
            const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
            const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
            RunFastShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                               static_cast<int64_t>(dst), g + 1U == G);
          }
        }
        if (recordBaseline) {
          hopStamps[4U * k + 1U] = static_cast<uint32_t>(GetSystemCycle());
        }
        if (waveSend && k == 0U && rank > 1U) {
          aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + 16ULL * (waveBase + wid),
                                     ACLSHMEM_CMP_GE, gen);
        } else if (rank >= stride && wid < stripes) {
          const auto signal = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
          aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + signal,
                                     ACLSHMEM_CMP_GE, gen);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (recordBaseline) {
          hopStamps[4U * k + 2U] = static_cast<uint32_t>(GetSystemCycle());
        }
        if (rank >= stride) {
          for (uint32_t h = core; h < H; h += numCube) {
            TaskDesc td{};
            td.task_index = h;
            td.extra_value_0 = 1U;  // PREFIX_ROUND
            td.extra_value_1 = k;
            ExecuteScanMergeAiv(td, inputList, t);
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll();
        }
        if (recordBaseline) {
          hopStamps[4U * k + 3U] = static_cast<uint32_t>(GetSystemCycle());
        }
      }
    }

    const uint32_t pass2Start = recordBaseline ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
    // Phase 3C (Pass 2, rank >= 1): Fused FwdH + FinalizeO + Overlapped GatedRMSNorm -> IDX_OUT!
    if (rank >= 1U) {
      RunCp1FusedFwdHAiv(wid, inputList, t, true, false);
    }

    // Phase 4: Completion SHMEM Dissemination Barrier
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (wid == 0U) {
      RunFastDisseminationBarrier(ev, t, true);
      if (recordBaseline) {
        uint32_t stamps[] = {phaseStart, treeStart, pass2Start, static_cast<uint32_t>(GetSystemCycle())};
        SavePrefixWaveStamps(inputList, 112U, stamps, 4U);
        SavePrefixWaveStamps(inputList, 128U, hopStamps, 16U);
      }
    }
  }

  if ASCEND_IS_AIC {
    const uint32_t core = blockIdx;

    // Phase 2: FusedPrepare AIC
    RunCp1FusedPrepareAic(core, inputList, t);
    if (prefixMode != 0U) {
      RunPrefixPipelineAic(core, prefixMode, pairSummary, rotateWaves, inputList, t);
      return;
    }

    // Phase 3A (Pass 1): Rank 0 FusedFwdH; Middle ranks InterSummary
    if (rank == 0U) {
      RunCp1FusedFwdHAic(core, inputList, t);
    } else if (rank + 1U < cp) {
      if (pairSummary) {
        GM_ADDR scratch = inputList[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
        for (uint32_t h = core; h < H; h += 2U * numCube) {
          RunBatchedInterSummaryAic<true, 2>(h, inputList, t, scratch, numCube);
        }
      } else {
        for (uint32_t h = core; h < H; h += numCube) {
          TaskDesc td{};
          td.task_index = h;
          ExecuteInterSummaryAic(td, inputList, t);
        }
      }
    }

    // Phase 3B: ScanMerge AIC
    if (!isPrefix) {
      const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAic(
          inputList[IDX_EVENT], t->eventCounterBytes, cp, 2U * numCube);
      if (rank >= 1U) {
        for (uint32_t h = core; h < H; h += numCube) {
          TaskDesc td{};
          td.task_index = h;
          td.extra_value_0 = 0U;
          td.extra_value_1 = 0U;
          ExecuteScanMergeAic(td, inputList, t, zeroTransition);
        }
      }
    } else {
      for (uint32_t k = 0; k < t->scanRounds; ++k) {
        const uint32_t stride = 1U << k;
        if (rank >= stride) {
          for (uint32_t h = core; h < H; h += numCube) {
            TaskDesc td{};
            td.task_index = h;
            td.extra_value_0 = 1U;
            td.extra_value_1 = k;
            ExecuteScanMergeAic(td, inputList, t);
          }
        }
      }
    }

    // Phase 3C (Pass 2, rank >= 1): FusedFwdH AIC
    if (rank >= 1U) {
      RunCp1FusedFwdHAic(core, inputList, t);
    }
  }
}

}  // namespace MulticoreKda

#endif  // HYPER_MEGA_KDA_CP1_FAST_H

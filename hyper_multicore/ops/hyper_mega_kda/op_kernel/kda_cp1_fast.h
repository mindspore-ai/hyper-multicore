/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HYPER_MEGA_KDA_CP1_FAST_H
#define HYPER_MEGA_KDA_CP1_FAST_H

#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/kda_tile_io.h"
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/shmem_rma.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/value_slice.h"
#include "common/mega_kda/zero_transition.h"
#include "kda_cp_primitives.h"
#include "kda_inter_summary_pair.h"
#include "data_plane/sync.h"

namespace MulticoreKda {

// L2-resident per-lane FP32 scratch layout for Phase 2 FusedPrepare (272 KB/lane, 2 lanes, 2 slots = 1088 KB/core)
constexpr uint64_t CP1_PREP_OFF_SUBIN = 0ULL;
constexpr uint64_t CP1_PREP_OFF_SUBOUT = 144ULL * 1024ULL;
constexpr uint64_t CP1_PREP_OFF_AKK = 168ULL * 1024ULL;
constexpr uint64_t CP1_PREP_OFF_KBG = 184ULL * 1024ULL;
constexpr uint64_t CP1_PREP_OFF_VBETA = 216ULL * 1024ULL;
constexpr uint64_t CP1_PREP_OFF_TMP64 = 248ULL * 1024ULL;
constexpr uint64_t CP1_PREP_OFF_WORK16 = 264ULL * 1024ULL;
constexpr uint64_t CP1_PREP_LANE_BYTES = 272ULL * 1024ULL;
constexpr uint64_t CP1_PREP_SLOT_BYTES = 2ULL * CP1_PREP_LANE_BYTES;
constexpr uint64_t CP1_PREP_CORE_BYTES = 2ULL * CP1_PREP_SLOT_BYTES;
static_assert(CP1_PREP_CORE_BYTES >= 2ULL * INTER_SUMMARY_SLOT_BYTES);

// L2-resident per-core FP32 scratch layout for Phase 3 Fused FwdH+FinalizeO+GatedRMSNorm (224 KB <= 384 KB stride)
constexpr uint64_t CP1_FWD_OFF_WS = 0ULL;
constexpr uint64_t CP1_FWD_OFF_DS = 32ULL * 1024ULL;
constexpr uint64_t CP1_FWD_OFF_H = 96ULL * 1024ULL;
constexpr uint64_t CP1_FWD_OFF_VN = 160ULL * 1024ULL;
constexpr uint64_t CP1_FWD_OFF_O0 = 192ULL * 1024ULL;
constexpr uint64_t CP1_FWD_OFF_O1 = 208ULL * 1024ULL;

__aicore__ inline void RunFastShmemPutSet(GM_ADDR rb, GM_ADDR sb, GM_ADDR ev, int64_t signalOff,
                                          int32_t gen, int64_t dstByteOff, int64_t srcByteOff,
                                          int64_t nBytes, int64_t dstPe, bool publish) {
  MegaKdaShmem::PutSet(rb, sb, ev, signalOff, gen, dstByteOff, srcByteOff, nBytes, dstPe, publish);
}

__aicore__ inline int32_t RunFastDisseminationBarrier(GM_ADDR evAddr, const HyperMegaKdaLaunchTilingData *t,
                                                      bool completion) {
  return MegaKdaShmem::GenBarrier(evAddr, t->eventCounterBytes, t->cpSize, t->cpRank, completion);
}

__aicore__ inline int32_t ReadCurrentReadyGen(GM_ADDR evAddr, const HyperMegaKdaLaunchTilingData *t) {
  return MegaKdaShmem::ReadReadyGen(evAddr, t->eventCounterBytes, t->cpSize);
}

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
      const uint32_t directIdxs[3] = {IDX_Q_IN, IDX_K_IN, IDX_V_IN};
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
      hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(ev), hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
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
struct ShortConvBuffers {
  LocalTensor<float> wFp;
  LocalTensor<bfloat16_t> inBf16;
  LocalTensor<float> inFloat;
  LocalTensor<float> acc;
  LocalTensor<float> tmp;
  LocalTensor<bfloat16_t> outBf16;
  LocalTensor<float> normVec;
  LocalTensor<float> normBrcb;
  LocalTensor<uint32_t> rstdOff;
  LocalTensor<uint32_t> tokMeta;
};

__aicore__ inline void PublishPrepareEye16(GM_ADDR ws, const HyperMegaKdaLaunchTilingData *t,
                                                 LocalTensor<float> &acc) {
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
}

__aicore__ inline void LoadShortConvWeights(GM_ADDR wConvAddr, uint32_t h0, uint32_t d, uint32_t cols,
                                            ShortConvBuffers &b) {
  GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wConvAddr) + static_cast<uint64_t>(h0) * d * 4ULL,
                      cols * 4U);
  DataCopy(b.inBf16, wGm, cols * 4U);
  PipeBarrier<PIPE_ALL>();
  Cast(b.tmp, b.inBf16, RoundMode::CAST_NONE, cols * 4U);
  auto indices = b.inFloat.ReinterpretCast<int32_t>();
  auto offsets = b.inFloat.ReinterpretCast<uint32_t>();
  CreateVecIndex(indices, int32_t{0}, cols);
  PipeBarrier<PIPE_V>();
  ShiftLeft(offsets, offsets, uint32_t{4}, cols);
  PipeBarrier<PIPE_V>();
  for (uint32_t tap = 0; tap < 4U; ++tap) {
    Gather(b.wFp[tap * cols], b.tmp, offsets, tap * sizeof(float), cols);
  }
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LoadShortConvWindow(uint32_t bStart, uint32_t rStart, uint32_t curT, uint32_t cols,
                                           uint32_t totalHeadDim, uint16_t inBlockLen, uint16_t inSrcStride,
                                           bool hasHalo, __gm__ bfloat16_t *srcBase, __gm__ bfloat16_t *haloBase,
                                           ShortConvBuffers &b) {
  constexpr uint32_t BT = 16U;
  auto &inBf16 = b.inBf16;
  auto &inFloat = b.inFloat;
if (bStart > rStart) {
    // 3-row UB sliding window (PR #1375): reuse last 3 FP32 rows from
    // previous tile in parallel with curT-row MTE2 load and previous
    // tile's outBf16 MTE3 store!
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(srcBase + static_cast<uint64_t>(bStart) * totalHeadDim,
                        static_cast<uint64_t>(curT) * totalHeadDim);
    DataCopyParams cp{static_cast<uint16_t>(curT), inBlockLen, inSrcStride, 0};
    DataCopy(inBf16, sGm, cp);
    Adds(inFloat[0], inFloat[BT * cols], 0.0f, 3U * cols);
    PipeBarrier<PIPE_ALL>();
    Cast(inFloat[3U * cols], inBf16, RoundMode::CAST_NONE, curT * cols);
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
      Cast(inFloat, inBf16, RoundMode::CAST_NONE, (curT + 3U) * cols);
      PipeBarrier<PIPE_V>();
    } else {
      Duplicate(inFloat, 0.0f, pad * cols);
      GlobalTensor<bfloat16_t> sGm;
      sGm.SetGlobalBuffer(srcBase, static_cast<uint64_t>(validRows) * totalHeadDim);
      DataCopyParams cp{static_cast<uint16_t>(validRows), inBlockLen, inSrcStride, 0};
      DataCopy(inBf16[pad * cols], sGm, cp);
      PipeBarrier<PIPE_ALL>();
      Cast(inFloat[pad * cols], inBf16[pad * cols], RoundMode::CAST_NONE, validRows * cols);
      PipeBarrier<PIPE_V>();
    }
  } else {
    GlobalTensor<bfloat16_t> sGm;
    sGm.SetGlobalBuffer(srcBase + static_cast<uint64_t>(bStart - 3U) * totalHeadDim,
                        static_cast<uint64_t>(curT + 3U) * totalHeadDim);
    DataCopyParams cp{static_cast<uint16_t>(curT + 3U), inBlockLen, inSrcStride, 0};
    DataCopy(inBf16, sGm, cp);
    PipeBarrier<PIPE_ALL>();
    Cast(inFloat, inBf16, RoundMode::CAST_NONE, (curT + 3U) * cols);
    PipeBarrier<PIPE_V>();
  }
}

__aicore__ inline void FixupShortConvVarlen(uint32_t bStart, uint32_t curT, uint32_t cols,
                                            GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
                                            ShortConvBuffers &b) {
  if (t->hasVarlen != 0U) {
    const uint32_t metaLoad = (curT + 7U) & ~7U;
    GlobalTensor<uint32_t> tmGm;
    tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + bStart, metaLoad);
    DataCopy(b.tokMeta, tmGm, metaLoad);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0; r < curT; ++r) {
      const uint32_t fv = b.tokMeta.GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
      if (fv < 3U) {
        const uint32_t firstTap = 3U - fv;
        Mul(b.acc[r * cols], b.inFloat[(r + firstTap) * cols], b.wFp[firstTap * cols], cols);
        PipeBarrier<PIPE_V>();
        for (uint32_t tap = firstTap + 1U; tap < 4U; ++tap) {
          MulAddDst(b.acc[r * cols], b.inFloat[(r + tap) * cols], b.wFp[tap * cols], cols);
          PipeBarrier<PIPE_V>();
        }
      }
    }
  }
}

__aicore__ inline void ApplyShortConvSiluNorm(uint32_t which, uint32_t h0, uint32_t hTile, uint32_t bStart,
                                              uint32_t curT, uint32_t cols, uint32_t S,
                                              __gm__ float *rstdBase, ShortConvBuffers &b) {
  auto &acc = b.acc;
  auto &tmp = b.tmp;
  // Keep the convolution accumulator in FP32 through SiLU.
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
    // Normalize the full-precision SiLU result before the cache write.
    const uint32_t nVec = curT * hTile;
    Mul(tmp, acc, acc, curT * cols);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(nVec), foldP);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(b.normVec, tmp, 64, static_cast<int32_t>(nVec), 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Adds(b.normVec, b.normVec, 1e-6f, nVec);
    PipeBarrier<PIPE_V>();
    Sqrt(b.normVec, b.normVec, nVec);
    PipeBarrier<PIPE_V>();
    Duplicate(tmp, 1.0f, nVec);
    PipeBarrier<PIPE_V>();
    Div(b.normVec, tmp, b.normVec, nVec);
    PipeBarrier<PIPE_V>();
    Brcb(b.normBrcb, b.normVec, static_cast<uint8_t>((nVec + 7U) / 8U), {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
    Mul(acc, acc, b.normBrcb, 64, static_cast<uint8_t>(nVec), scaleP);
    Mul(acc[64], acc[64], b.normBrcb, 64, static_cast<uint8_t>(nVec), scaleP);
    if (rstdBase != nullptr) {
      for (uint32_t hi = 0; hi < hTile; ++hi) {
        Gather(tmp[hi * curT], b.normVec, b.rstdOff, hi * sizeof(float), curT);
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
}

__aicore__ inline void StoreShortConvTile(uint32_t which, uint32_t h0, uint32_t hTile, uint32_t bStart,
                                          uint32_t curT, uint32_t cols, uint32_t S, uint32_t d,
                                          uint16_t headBlockLen, uint16_t headSrcStride,
                                          const KdaFwdBases &fwdBases, const MegaKdaCache::Layout &cacheL,
                                          GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
                                          __gm__ bfloat16_t *dstBase, ShortConvBuffers &b) {
  auto &acc = b.acc;
  auto &outBf16 = b.outBf16;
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

__aicore__ inline void RunShortConvGroupBranch(uint32_t which, uint32_t h0, uint32_t hTile,
                                               uint32_t rStart, uint32_t rEnd, uint32_t cols,
                                               bool hasHalo, GM_ADDR *inputList,
                                               const HyperMegaKdaLaunchTilingData *t,
                                               const KdaFwdBases &fwdBases, ShortConvBuffers &b) {
  constexpr uint32_t BT = 16U;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t S = t->seqLocal;
  const uint32_t totalHeadDim = H * d;
  const uint32_t directIdxs[3] = {IDX_Q_IN, IDX_K_IN, IDX_V_IN};
  const uint32_t wConvIdxs[3] = {IDX_WCONV_Q, IDX_WCONV_K, IDX_WCONV_V};
  GM_ADDR dstAddrs[3] = {fwdBases.qHat, fwdBases.kHat, fwdBases.vConv};
  const uint16_t inBlockLen = static_cast<uint16_t>((cols * 2U) / 32U);
  const uint16_t inSrcStride = static_cast<uint16_t>(((totalHeadDim - cols) * 2U) / 32U);
  const uint16_t headBlockLen = static_cast<uint16_t>((d * 2U) / 32U);
  const uint16_t headSrcStride = static_cast<uint16_t>(((cols - d) * 2U) / 32U);
  const uint8_t fpRowBlocks = static_cast<uint8_t>((cols * 4U) / 32U);

  LoadShortConvWeights(inputList[wConvIdxs[which]], h0, d, cols, b);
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

  auto &wFp = b.wFp;
  auto &inFloat = b.inFloat;
  auto &acc = b.acc;
  for (uint32_t bStart = rStart; bStart < rEnd; bStart += BT) {
    const uint32_t curT = (bStart + BT <= rEnd) ? BT : (rEnd - bStart);
    LoadShortConvWindow(bStart, rStart, curT, cols, totalHeadDim, inBlockLen, inSrcStride,
                        hasHalo, srcBase, haloBase, b);
// 4-tap conv1d with MulAddDst fusion (PR #1375)
  BinaryRepeatParams bMul{1, 1, 1, fpRowBlocks, fpRowBlocks, 0};
  for (uint32_t col = 0; col < cols; col += 64U) {
    Mul(acc[col], inFloat[0U * cols + col], wFp[0U * cols + col], 64, static_cast<uint8_t>(curT), bMul);
  }
  PipeBarrier<PIPE_V>();
  for (uint32_t tap = 1U; tap < 4U; ++tap) {
    for (uint32_t col = 0; col < cols; col += 64U) {
      MulAddDst(acc[col], inFloat[tap * cols + col], wFp[tap * cols + col], 64, static_cast<uint8_t>(curT), bMul);
    }
    PipeBarrier<PIPE_V>();
  }
    if (t->hasVarlen != 0U) {
      FixupShortConvVarlen(bStart, curT, cols, inputList, t, b);
    }
    ApplyShortConvSiluNorm(which, h0, hTile, bStart, curT, cols, S, rstdBase, b);
    StoreShortConvTile(which, h0, hTile, bStart, curT, cols, S, d, headBlockLen, headSrcStride,
                       fwdBases, cacheL, inputList, t, dstBase, b);
  }
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunShortConvActiveWorker(uint32_t wid, uint32_t numAiv, uint32_t hTile,
                                                uint32_t numGroups, uint32_t slicesPerGroup, bool multiSlice,
                                                uint32_t cols, bool hasHalo, GM_ADDR *inputList,
                                                const HyperMegaKdaLaunchTilingData *t, ShortConvBuffers &b) {
  constexpr uint32_t BT = 16U;
  const uint32_t S = t->seqLocal;
  const uint32_t sIdx = multiSlice ? (wid % slicesPerGroup) : 0U;
  const uint32_t rowsPerSlice = (((S + slicesPerGroup - 1U) / slicesPerGroup) + 7U) & ~7U;
  const uint32_t rStart = sIdx * rowsPerSlice;
  const uint32_t rEnd = (rStart + rowsPerSlice <= S) ? (rStart + rowsPerSlice) : S;
  if (rStart >= rEnd) {
    return;
  }
  const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
  if (t->saveForBwd != 0U) {
    auto rIdx = b.rstdOff.ReinterpretCast<int32_t>();
    CreateVecIndex(rIdx, int32_t{0}, BT);
    PipeBarrier<PIPE_V>();
    ShiftLeft(b.rstdOff, b.rstdOff, hTile == 4U ? 4U : 2U, BT);
    PipeBarrier<PIPE_V>();
  }
  const uint32_t gStart = multiSlice ? (wid / slicesPerGroup) : wid;
  const uint32_t gStep = multiSlice ? numGroups : numAiv;
  for (uint32_t g4 = gStart; g4 < numGroups; g4 += gStep) {
    for (uint32_t which = 0; which < 3U; ++which) {
      RunShortConvGroupBranch(which, g4 * hTile, hTile, rStart, rEnd, cols,
                              hasHalo, inputList, t, fwdBases, b);
    }
  }
}

__aicore__ inline void RunCp1ShortConv(uint32_t wid, GM_ADDR *inputList,
                                       const HyperMegaKdaLaunchTilingData *t,
                                       bool hasHalo = false) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t hTile = ((H & 3U) == 0U && (H / 4U) <= numAiv) ? 4U : 1U;
    const uint32_t numGroups = H / hTile;
    const bool multiSlice = (numAiv >= numGroups);
    const uint32_t slicesPerGroup = multiSlice ? (numAiv / numGroups) : 1U;
    const uint32_t activeAivs = multiSlice ? (numGroups * slicesPerGroup) : numAiv;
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

    ShortConvBuffers b{
        buf.GetWithOffset<float>(4U * cols, uW),
        buf.GetWithOffset<bfloat16_t>(IN_ROWS * cols, uInBf16),
        buf.GetWithOffset<float>(IN_ROWS * cols, uInFp),
        buf.GetWithOffset<float>(BT * cols, uAcc),
        buf.GetWithOffset<float>(BT * cols, uTmp),
        buf.GetWithOffset<bfloat16_t>(BT * cols, uOutBf16),
        buf.GetWithOffset<float>(BT * hTile, uNorm),
        buf.GetWithOffset<float>(BT * hTile * 8U, uNormBrcb),
        buf.GetWithOffset<uint32_t>(BT, uRstdOff),
        buf.GetWithOffset<uint32_t>(BT, uTokMeta)};

    if (wid == 0U) {
      PublishPrepareEye16(inputList[IDX_WORKSPACE], t, b.acc);
    }
    if (wid < activeAivs) {
      RunShortConvActiveWorker(wid, numAiv, hTile, numGroups, slicesPerGroup, multiSlice,
                               cols, hasHalo, inputList, t, b);
    }
    pipe.Destroy();
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}

// ---------------------------------------------------------------------------
// Phase 2: 20-AIC <-> 40-AIV Double-Buffered L2-Ring-Buffer FusedPrepare
// ---------------------------------------------------------------------------
struct PrepareAivBuffers {
  LocalTensor<float> aArr;
  LocalTensor<float> maskStrict;
  LocalTensor<float> maskIncl;
  LocalTensor<float> dtBiasCache;
  LocalTensor<float> gCum;
  LocalTensor<float> qFp;
  LocalTensor<float> kFp;
  LocalTensor<float> s1;
  LocalTensor<float> s2;
  LocalTensor<bfloat16_t> bfTmp;
  LocalTensor<float> betaRawFp;
  LocalTensor<float> betaVec;
  LocalTensor<float> betaTmp;
  LocalTensor<float> betaBrcb;
  LocalTensor<float> gRef;
  LocalTensor<uint32_t> tokMeta;
  LocalTensor<uint32_t> chunkMetaUb;
  LocalTensor<float> triMat;
  LocalTensor<float> matAqk;
  LocalTensor<float> subOut;
  LocalTensor<bfloat16_t> bfOut;
};

struct PrepareChunkFlags {
  bool carryH;
  bool hasInternalBoundary;
  bool hasAnyFirstSeg;
  uint32_t mixedDiag16;
};

__aicore__ inline PrepareChunkFlags LoadPrepareChunkFlags(
    uint32_t c, uint64_t tStart, uint32_t C, GM_ADDR *inputList,
    const HyperMegaKdaLaunchTilingData *t, PrepareAivBuffers &b) {
  PrepareChunkFlags f{true, false, true, 0U};
  if (t->hasVarlen != 0U) {
    const uint32_t cBase = c & ~7U;
    GlobalTensor<uint32_t> cmGm;
    cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + t->seqLocal + cBase, 8U);
    DataCopy(b.chunkMetaUb, cmGm, 8U);
    PipeBarrier<PIPE_ALL>();
    const uint32_t cFlags = b.chunkMetaUb.GetValue(c & 7U);
    f.carryH = (cFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U;
    f.hasInternalBoundary = (cFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
    f.hasAnyFirstSeg = (cFlags & MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG) != 0U;
    f.mixedDiag16 = (cFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
    if (!f.carryH) {
      GlobalTensor<uint32_t> tmGm;
      tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(inputList[IDX_VARLEN_META]) + tStart, C);
      DataCopy(b.tokMeta, tmGm, C);
      PipeBarrier<PIPE_ALL>();
    }
  }
  return f;
}

__aicore__ inline void ComputePrepareBetaSigmoid(uint32_t h, uint64_t tStart, uint32_t C, uint32_t betaStride,
                                                 __gm__ bfloat16_t *betaRawAll, LocalTensor<bfloat16_t> &bfTmp,
                                                 LocalTensor<float> &betaRawFp, LocalTensor<float> &betaVec,
                                                 LocalTensor<float> &betaTmp, LocalTensor<float> &betaBrcb) {
  MegaKdaHeadIO::LoadHeadColumn(betaRawAll + tStart * betaStride + h, betaStride, C, bfTmp, betaRawFp, betaVec);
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

__aicore__ inline void ComputePrepareBetaAndGate(
    uint32_t h, uint32_t slot, uint64_t tStart, uint32_t C, uint32_t d,
    uint32_t gRowDim, uint32_t betaStride, uint16_t blockLen, uint16_t gSrcStride,
    bool useHeadCache, const float *aCache, float lowerBound,
    __gm__ bfloat16_t *gRawAll, __gm__ bfloat16_t *betaRawAll,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, PrepareAivBuffers &b) {
  auto &aArr = b.aArr;
  auto &bfTmp = b.bfTmp;
  auto &betaRawFp = b.betaRawFp;
  auto &betaVec = b.betaVec;
  auto &betaTmp = b.betaTmp;
  auto &betaBrcb = b.betaBrcb;
  auto &s1 = b.s1;
  auto &s2 = b.s2;
  auto &gCum = b.gCum;
  const float A = useHeadCache
                      ? aCache[slot]
                      : MegaKdaHeadIO::LoadExpALog(
                            reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h, aArr);
  LocalTensor<float> dtBias = useHeadCache ? b.dtBiasCache[slot * d] : b.dtBiasCache[0];
  if (!useHeadCache) {
    GlobalTensor<float> dtGm;
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h) * d, d);
    DataCopy(dtBias, dtGm, d);
  }

  ComputePrepareBetaSigmoid(h, tStart, C, betaStride, betaRawAll, bfTmp, betaRawFp, betaVec, betaTmp, betaBrcb);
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
}

__aicore__ inline void ComputePrepareCumsumAndExpG(
    uint64_t hcIdx, uint32_t C, uint32_t d, bool carryH, bool hasInternalBoundary,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, const MegaKdaCache::Layout &prepCacheL,
    PrepareAivBuffers &b) {
  auto &gCum = b.gCum;
  auto &qFp = b.qFp;
  auto &kFp = b.kFp;
  auto &gRef = b.gRef;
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
      docId[r] = static_cast<uint8_t>((b.tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_DOC_LOCAL_SHIFT) & 0xFFU);
    }
    LocalTensor<float> maskVec  = b.betaRawFp[0];     // 64 floats (free after beta sigmoid)
    LocalTensor<float> maskBrcb = b.betaRawFp[64];    // 64*8 = 512 floats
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
      gcCacheGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.gCumOff) + hcIdx * C * d, C * d);
      DataCopy(gcCacheGm, gCum, C * d);
      if (!fwdBases.directCache) {
        GlobalTensor<float> egCacheGm;
        egCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.expGLastOff) + hcIdx * d, d);
        DataCopy(egCacheGm, gRef, d);
      }
    }
  }

  // Cast already-loaded qGm (bfTmp) and kGm (s1) in parallel with egGm/gcCacheGm MTE3!
  // Drain egGm/egCacheGm/gcCacheGm MTE3 before subIn overwrites gRef!
  {
    LocalTensor<bfloat16_t> kBf = b.s1.ReinterpretCast<bfloat16_t>();
    Cast(qFp, b.bfTmp, RoundMode::CAST_NONE, C * d);
    Cast(kFp, kBf, RoundMode::CAST_NONE, C * d);
    PipeBarrier<PIPE_ALL>();
  }

  // F2: Compute subIn FIRST and immediately signal AIC (flag 0+slot) so all
  // 14 RunIntraRawTile GEMMs run in parallel while AIV computes qg, kbg, kg, vb!
}

__aicore__ inline void ComputePrepareSubIn(
    uint32_t d, bool hasInternalBoundary, __gm__ float *subInPtr, PrepareAivBuffers &b) {
  auto &gCum = b.gCum;
  auto &qFp = b.qFp;
  auto &kFp = b.kFp;
  auto &s1 = b.s1;
  auto &s2 = b.s2;
  auto &gRef = b.gRef;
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
}

__aicore__ inline void ComputePrepareMixedDiag16(
    uint32_t d, uint32_t mixedDiag16, PrepareAivBuffers &b) {
  if (mixedDiag16 != 0U) {
    LocalTensor<float> mixedOut = b.bfTmp.ReinterpretCast<float>();
    LocalTensor<float> wA       = b.s1[0];          // 16 * 128 floats (8 KB)
    LocalTensor<float> wB       = b.s1[16U * d];    // 16 * 128 floats (8 KB)
    LocalTensor<float> wC       = b.s2[0];          // 16 * 128 floats (8 KB)
    LocalTensor<float> rowDot   = b.betaRawFp[0];   // >= 16 floats (free after beta)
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
        const uint32_t segE = (b.tokMeta.GetValue(jRow) >> MegaKdaVarlen::TOK_SEG_END_SHIFT) & 0xFFU;
        const uint32_t iEnd = (segE < base + 15U) ? segE : (base + 15U);
        const uint32_t cnt  = iEnd - jRow + 1U;
        Sub(wA, b.gCum[jRow * d], b.gCum[jRow * d], 64, static_cast<uint8_t>(cnt), subCol);
        Sub(wA[64], b.gCum[jRow * d + 64U], b.gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), subCol);
        PipeBarrier<PIPE_V>();
        Mins(wA, wA, 0.0f, cnt * d);
        PipeBarrier<PIPE_V>();
        Exp(wA, wA, cnt * d);
        PipeBarrier<PIPE_V>();
        Mul(wB, wA, b.kFp[jRow * d], 64, static_cast<uint8_t>(cnt), mulCol);
        Mul(wB[64], wA[64], b.kFp[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), mulCol);
        PipeBarrier<PIPE_V>();

        Mul(wC, wB, b.qFp[jRow * d], cnt * d);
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
          Mul(wC, wB[1U * d], b.kFp[(jRow + 1U) * d], cntK * d);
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
}

__aicore__ inline void ComputePrepareQgKbg(
    uint64_t hcIdx, uint32_t C, uint32_t d, bool carryH, bool hasAnyFirstSeg, float scale,
    __gm__ float *kbgPtr, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, const MegaKdaCache::Layout &prepCacheL,
    PrepareAivBuffers &b) {
  auto &gCum = b.gCum;
  auto &qFp = b.qFp;
  auto &kFp = b.kFp;
  auto &s1 = b.s1;
  auto &s2 = b.s2;
  auto &betaBrcb = b.betaBrcb;
  auto &tokMeta = b.tokMeta;
  for (uint32_t half = 0; half < 2U; ++half) {
    const uint32_t rOff = half * 32 * d;
    GlobalTensor<float> qgGm, kbgGm;
    qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hcIdx * C * d + rOff, 32 * d);
    kbgGm.SetGlobalBuffer(kbgPtr + rOff, 32 * d);
    if (!hasAnyFirstSeg) {
      Duplicate(s2, 0.0f, 32 * d);
      PipeBarrier<PIPE_ALL>();
      DataCopy(qgGm, s2, 32 * d);
      DataCopy(kbgGm, s2, 32 * d);
      PipeBarrier<PIPE_ALL>();
    } else {
      Mins(s1, gCum[rOff], 80.0f, 32 * d);
      PipeBarrier<PIPE_V>();
      Exp(s1, s1, 32 * d);
      PipeBarrier<PIPE_V>();
      if (!carryH) {
        MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_FIRST_SEG>(s1, tokMeta, half * 32U, 32U, d);
        PipeBarrier<PIPE_V>();
      }

      Mul(s2, qFp[rOff], s1, 32 * d);
      PipeBarrier<PIPE_V>();
      Muls(s2, s2, scale, 32 * d);
      PipeBarrier<PIPE_ALL>();
      DataCopy(qgGm, s2, 32 * d);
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
}

__aicore__ inline void ComputePrepareKgVb(
    uint32_t h, uint64_t tStart, uint64_t hcIdx, uint32_t C, uint32_t d,
    bool hasInternalBoundary, __gm__ float *vbPtr, GM_ADDR *inputList,
    const HyperMegaKdaLaunchTilingData *t, const KdaFwdBases &fwdBases,
    const MegaKdaCache::Layout &prepCacheL, PrepareAivBuffers &b) {
  auto &gCum = b.gCum;
  auto &qFp = b.qFp;
  auto &kFp = b.kFp;
  auto &s1 = b.s1;
  auto &s2 = b.s2;
  auto &gRef = b.gRef;
  auto &tokMeta = b.tokMeta;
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
      MegaKdaTile::ZeroOutsideSegment<MegaKdaVarlen::TOK_IS_LAST_SEG>(s2, tokMeta, half * 32U, 32U, d);
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> kgGm;
    kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hcIdx * C * d + rOff, 32 * d);
    DataCopy(kgGm, s2, 32 * d);
    PipeBarrier<PIPE_ALL>();
  }
  {
    GlobalTensor<float> vbGm;
    vbGm.SetGlobalBuffer(vbPtr, C * d);
    LocalTensor<bfloat16_t> vBf = qFp.ReinterpretCast<bfloat16_t>();
    Cast(kFp, vBf, RoundMode::CAST_NONE, C * d);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
    Mul(kFp, kFp, b.betaBrcb, 64, C, bScale);
    Mul(kFp[64], kFp[64], b.betaBrcb, 64, C, bScale);
    PipeBarrier<PIPE_ALL>();
    DataCopy(vbGm, kFp, C * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void AssemblePrepareAkkAqk(
    uint32_t slot, uint64_t hcIdx, uint32_t C, float scale,
    uint32_t mixedDiag16, bool hasInternalBoundary,
    __gm__ float *subOutPtr, __gm__ float *akkPtr,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, const MegaKdaCache::Layout &prepCacheL,
    PrepareAivBuffers &b) {
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(2U + slot);

  {
    GlobalTensor<float> subGm, akkGm, aqkGm;
    subGm.SetGlobalBuffer(subOutPtr, 5120);
    akkGm.SetGlobalBuffer(akkPtr, C * C);
    aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hcIdx * C * C, C * C);

    DataCopy(b.subOut, subGm, 5120);
    Duplicate(b.triMat, 0.0f, C * C);
    Duplicate(b.matAqk, 0.0f, C * C);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t a = 0; a < 4U; ++a) {
      if ((mixedDiag16 & (1U << a)) != 0U) continue;
      const uint32_t dOff = 3072U + a * 512U;
      Mul(b.subOut[dOff], b.subOut[dOff], b.maskStrict, 256);
      Mul(b.subOut[dOff + 256], b.subOut[dOff + 256], b.maskIncl, 256);
    }
    PipeBarrier<PIPE_V>();

    LocalTensor<float> mixedOut = b.bfTmp.ReinterpretCast<float>();
    for (uint32_t a = 0; a < 4U; ++a) {
      const uint32_t base = a * 16U;
      UnaryRepeatParams uBuf{1, 1, 8, 2};
      if ((mixedDiag16 & (1U << a)) != 0U) {
        Adds(b.triMat[base * C + base], mixedOut[a * 512U], 0.0f, 16, 16, uBuf);
        Adds(b.matAqk[base * C + base], mixedOut[a * 512U + 256U], 0.0f, 16, 16, uBuf);
      } else {
        const uint32_t dOff = 3072U + a * 512U;
        Adds(b.triMat[base * C + base], b.subOut[dOff], 0.0f, 16, 16, uBuf);
        Adds(b.matAqk[base * C + base], b.subOut[dOff + 256], 0.0f, 16, 16, uBuf);
      }
    }

    const uint32_t subOffs[3] = {0, 512, 1536};
    for (uint32_t a = 1U; a <= 3U; ++a) {
      const uint32_t cols = a * 16U;
      const uint32_t off = subOffs[a - 1U];
      UnaryRepeatParams uOff{1, 1, 8, static_cast<uint8_t>(cols / 8U)};
      Adds(b.triMat[a * 16 * C], b.subOut[off], 0.0f, static_cast<uint64_t>(cols), 16, uOff);
      Adds(b.matAqk[a * 16 * C], b.subOut[off + 16 * cols], 0.0f, static_cast<uint64_t>(cols), 16, uOff);
    }
    PipeBarrier<PIPE_V>();

    if (hasInternalBoundary) {
      for (uint32_t r = 0; r < C; ++r) {
        const uint32_t segS = (b.tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
        if (segS > 0U) {
          uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
          Duplicate(b.triMat[r * C], 0.0f, clearMask, 1, 1, 8);
          Duplicate(b.matAqk[r * C], 0.0f, clearMask, 1, 1, 8);
        }
      }
      PipeBarrier<PIPE_V>();
    }

    Muls(b.matAqk, b.matAqk, scale, C * C);
    BinaryRepeatParams rowBeta{1, 1, 0, 8, 8, 1};
    Mul(b.triMat, b.triMat, b.betaBrcb, 64, C, rowBeta);
    PipeBarrier<PIPE_ALL>();
    DataCopy(aqkGm, b.matAqk, C * C);
    DataCopy(akkGm, b.triMat, C * C);
    if (t->saveForBwd != 0U && !fwdBases.directCache) {
      GlobalTensor<float> aqkCacheGm;
      aqkCacheGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.aqkOff) + hcIdx * C * C, C * C);
      DataCopy(aqkCacheGm, b.matAqk, C * C);
    }
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void InitPrepareMasks(LocalTensor<float> &maskStrict, LocalTensor<float> &maskIncl) {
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

__aicore__ inline PrepareAivBuffers BindPrepareAivBuffers(TPipe &pipe, TBuf<TPosition::VECCALC> &buf,
                                                          uint32_t C, uint32_t d) {
  const uint32_t uWork = 4096;
  const uint32_t uQFp = uWork + C * d * 4;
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
  const uint32_t uMatAqk = uWork + C * C * 4;
  const uint32_t uSubOut = uMatAqk + C * C * 4;
  const uint32_t uBfOut = uSubOut + 5120 * 4;
  pipe.InitBuffer(buf, uChunkMeta + 32U + 64U);
  return PrepareAivBuffers{
      buf.GetWithOffset<float>(8, 0),
      buf.GetWithOffset<float>(256, 256),
      buf.GetWithOffset<float>(256, 1280),
      buf.GetWithOffset<float>(2U * d, 2304),
      buf.GetWithOffset<float>(C * d, uWork),
      buf.GetWithOffset<float>(C * d, uQFp),
      buf.GetWithOffset<float>(C * d, uKFp),
      buf.GetWithOffset<float>(32 * d, uS1),
      buf.GetWithOffset<float>(32 * d, uS2),
      buf.GetWithOffset<bfloat16_t>(C * d, uBfTmp),
      buf.GetWithOffset<float>(C * 16, uBetaRawFp),
      buf.GetWithOffset<float>(C, uBetaVec),
      buf.GetWithOffset<float>(C, uBetaTmp),
      buf.GetWithOffset<float>(C * 8, uBetaBrcb),
      buf.GetWithOffset<float>(d, uGRef),
      buf.GetWithOffset<uint32_t>(C, uTokMeta),
      buf.GetWithOffset<uint32_t>(8, uChunkMeta),
      buf.GetWithOffset<float>(C * C, uWork),
      buf.GetWithOffset<float>(C * C, uMatAqk),
      buf.GetWithOffset<float>(5120, uSubOut),
      buf.GetWithOffset<bfloat16_t>(C * C, uBfOut)};
}

__aicore__ inline bool InitPrepareHeadCache(uint32_t core, uint32_t lane, uint32_t numCube, uint32_t numPairs,
                                            uint32_t totalJobs, uint32_t d, GM_ADDR *inputList,
                                            PrepareAivBuffers &b, float aCache[2]) {
  const bool useHeadCache = (totalJobs > core) && (((numCube * 2U) % numPairs) == 0U);
  if (useHeadCache) {
    const uint32_t h0 = ((core % numPairs) << 1) + lane;
    aCache[0] = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h0, b.aArr);
    GlobalTensor<float> dtGm0;
    dtGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h0) * d, d);
    DataCopy(b.dtBiasCache[0], dtGm0, d);
    if (core + numCube < totalJobs) {
      const uint32_t h1 = (((core + numCube) % numPairs) << 1) + lane;
      aCache[1] = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(inputList[IDX_ALOG]), h1, b.aArr);
      GlobalTensor<float> dtGm1;
      dtGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputList[IDX_DTBIAS]) + static_cast<uint64_t>(h1) * d, d);
      DataCopy(b.dtBiasCache[d], dtGm1, d);
    }
    PipeBarrier<PIPE_ALL>();
  }
  return useHeadCache;
}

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
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    const auto prepCacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    GM_ADDR prepCoreBase = inputList[IDX_WORKSPACE] + t->wsSubInOff +
                           static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;
    __gm__ bfloat16_t *gRawAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_G_IN]);
    __gm__ bfloat16_t *betaRawAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BETA_IN]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    PrepareAivBuffers b = BindPrepareAivBuffers(pipe, buf, C, d);
    InitPrepareMasks(b.maskStrict, b.maskIncl);
    const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
    const uint16_t gSrcStride = static_cast<uint16_t>(((gRowDim - d) * 2U) / 32U);
    float aCache[2] = {0.0f, 0.0f};
    const bool useHeadCache = InitPrepareHeadCache(
        core, lane, numCube, numPairs, totalJobs, d, inputList, b, aCache);

    uint32_t jobCount = 0;
    for (uint32_t job = core; job < totalJobs; job += numCube, ++jobCount) {
      const uint32_t j = jobCount;
      const uint32_t pair = job % numPairs;
      const uint32_t c = job / numPairs;
      const uint32_t h = (pair << 1) + lane;
      const uint32_t slot = j & 1U;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;
      const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
      const PrepareChunkFlags f = LoadPrepareChunkFlags(c, tStart, C, inputList, t, b);
      if (j >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(6U + slot);
      }
      GM_ADDR laneBase = prepCoreBase + slot * CP1_PREP_SLOT_BYTES + lane * CP1_PREP_LANE_BYTES;
      __gm__ float *subInPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBIN);
      __gm__ float *subOutPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBOUT);
      __gm__ float *akkPtr = (t->saveForBwd != 0U)
          ? (reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.mInvOff) + hcIdx * C * C)
          : reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_AKK);
      __gm__ float *kbgPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_KBG);
      __gm__ float *vbPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_VBETA);

      ComputePrepareBetaAndGate(h, slot, tStart, C, d, gRowDim, betaStride, blockLen, gSrcStride,
                                useHeadCache, aCache, lowerBound, gRawAll, betaRawAll,
                                inputList, t, fwdBases, b);
      ComputePrepareCumsumAndExpG(hcIdx, C, d, f.carryH, f.hasInternalBoundary,
                                  inputList, t, fwdBases, prepCacheL, b);
      ComputePrepareSubIn(d, f.hasInternalBoundary, subInPtr, b);
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0U + slot);
      ComputePrepareMixedDiag16(d, f.mixedDiag16, b);
      ComputePrepareQgKbg(hcIdx, C, d, f.carryH, f.hasAnyFirstSeg, scale, kbgPtr,
                          inputList, t, fwdBases, prepCacheL, b);
      ComputePrepareKgVb(h, tStart, hcIdx, C, d, f.hasInternalBoundary, vbPtr,
                         inputList, t, fwdBases, prepCacheL, b);
      AssemblePrepareAkkAqk(slot, hcIdx, C, scale, f.mixedDiag16, f.hasInternalBoundary,
                            subOutPtr, akkPtr, inputList, t, fwdBases, prepCacheL, b);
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

__aicore__ inline void RunPrepareIntraLaneAic(
    KdaRawCubePipe &cube,
    LocalTensor<float> &l1A, LocalTensor<float> &l1B0, LocalTensor<float> &l1B1,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0,
    __gm__ float *inPtr, __gm__ float *outPtr, uint32_t d) {
  // Pair off-diag and diag tiles sharing the same 32xd A strip (a=1,2,3) + standalone diag a=0!
  // C0 slots: 0..1536 (off-diag <= 32x48 = 1536 floats = 6 KB), 1536..2048 (diag 32x16 = 512 floats = 2 KB).
  // L0B slots: 0..6144 (off-diag <= 48x128 = 6144 floats = 24 KB), 6144..8192 (diag 16x128 = 2048 floats = 8 KB).
  auto C_off = C0[0];
  auto C_diag = C0[1536];

  // a = 0: diag only (32 x 16)
  {
    GlobalTensor<float> aGm, bGm, cGm;
    aGm.SetGlobalBuffer(inPtr, 32 * d);
    bGm.SetGlobalBuffer(inPtr + 32ULL * d, 16 * d);
    cGm.SetGlobalBuffer(outPtr + 3072ULL, 32 * 16);
    cube.CopyGmToL1NzFp32(l1A, aGm, 32, d, d, 32);
    cube.CopyGmToL1NzFp32(l1B0, bGm, 16, d, d, 16);
    cube.WaitMte2ToMte1();
    cube.LoadL0A_NoT_Fp32(A, l1A, 32, d, 32);
    cube.LoadL0B_Trans_Fp32(B, l1B0, d, 16);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C_diag, A, B, 32, 16, d, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(cGm, C_diag, 32, 16, 16);
    cube.WaitFixToM();
  }

  // a = 1, 2, 3: load shared 32xd A strip ONCE, fuse off-diag (N=16/32/48) + diag (N=16)
  const uint64_t aRowOffs[3] = {48ULL, 96ULL, 144ULL};
  const uint64_t offBRows[3] = {192ULL, 208ULL, 240ULL};
  const uint64_t diagBRows[3] = {80ULL, 128ULL, 176ULL};
  const uint64_t offOutOffs[3] = {0ULL, 512ULL, 1536ULL};
  const uint32_t offNs[3] = {16U, 32U, 48U};

  for (uint32_t idx = 0; idx < 3U; ++idx) {
    const uint32_t N = offNs[idx];
    const uint32_t bDiagOff = N * d;  // <= 48*128 = 6144 floats -> B[bDiagOff] fits in 32 KB L0B!
    GlobalTensor<float> aGm, bOffGm, bDiagGm, cOffGm, cDiagGm;
    aGm.SetGlobalBuffer(inPtr + aRowOffs[idx] * d, 32 * d);
    bOffGm.SetGlobalBuffer(inPtr + offBRows[idx] * d, N * d);
    bDiagGm.SetGlobalBuffer(inPtr + diagBRows[idx] * d, 16 * d);
    cOffGm.SetGlobalBuffer(outPtr + offOutOffs[idx], 32 * N);
    cDiagGm.SetGlobalBuffer(outPtr + 3072ULL + (idx + 1ULL) * 512ULL, 32 * 16);

    cube.CopyGmToL1NzFp32(l1A, aGm, 32, d, d, 32);
    cube.CopyGmToL1NzFp32(l1B0, bOffGm, N, d, d, N);
    cube.CopyGmToL1NzFp32(l1B1, bDiagGm, 16, d, d, 16);
    cube.WaitMte2ToMte1();
    cube.LoadL0A_NoT_Fp32(A, l1A, 32, d, 32);
    cube.LoadL0B_Trans_Fp32(B, l1B0, d, N);
    cube.LoadL0B_Trans_Fp32(B[bDiagOff], l1B1, d, 16);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C_off, A, B, 32, N, d, true);
    cube.RunMmadFp32(C_diag, A, B[bDiagOff], 32, 16, d, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(cOffGm, C_off, 32, N, N);
    cube.StoreFp32Gm(cDiagGm, C_diag, 32, 16, 16);
    cube.WaitFixToM();
  }
}

__aicore__ inline void InvertDiagonalBlocksAic(
    KdaRawCubePipe &cube, LocalTensor<float> &l1Akk0, LocalTensor<float> &l1Akk1, LocalTensor<float> &l1Eye,
    LocalTensor<float> &l1WorkB, LocalTensor<float> &l1WorkP, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, GlobalTensor<float> &akkGm0, GlobalTensor<float> &akkGm1, GlobalTensor<float> &gB,
    GlobalTensor<float> &gP) {
  // ---- Batched 8-block 16x16 exact FP32 inverse (I - A)^{-1} = (I+A)(I+A^2)(I+A^4)(I+A^8) ----
  // L0A: slots 0..7 (8 KB), slots 8..15 (8 KB); L0B: slots 0..7 (8 KB), slot 8 = l1Eye (1 KB);
  // L0C: slots 0..7 = B_k[0..7] (8 KB), slots 8..15 = P_k[0..7] (8 KB).

  // Step 1: B1 = A @ I + I @ I, P2 = A @ A (all 8 blocks)
  for (uint32_t a = 0; a < 4U; ++a) {
    const uint32_t base = a * 16U;
    cube.LoadL0A_NoT_Fp32(A[a * 256U], l1Akk0, 16, 16, 64, base, base);
    cube.LoadL0B_NoT_Fp32(B[a * 256U], l1Akk0, 16, 16, 64, 64, base, base);
    cube.LoadL0A_NoT_Fp32(A[(4U + a) * 256U], l1Akk1, 16, 16, 64, base, base);
    cube.LoadL0B_NoT_Fp32(B[(4U + a) * 256U], l1Akk1, 16, 16, 64, 64, base, base);
  }
  cube.LoadL0A_NoT_Fp32(A[8U * 256U], l1Eye, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B[8U * 256U], l1Eye, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.RunMmadFp32(C0[b * 256U], A[b * 256U], B[8U * 256U], 16, 16, 16, true);
  }
  PipeBarrier<PIPE_M>();
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.RunMmadFp32(C0[b * 256U], A[8U * 256U], B[8U * 256U], 16, 16, 16, false);
    cube.RunMmadFp32(C0[(8U + b) * 256U], A[b * 256U], B[b * 256U], 16, 16, 16, true);
  }
  cube.WaitMToFix();
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.StoreFp32Gm(gB[b * 256U], C0[b * 256U], 16, 16, 16);
    cube.StoreFp32Gm(gP[b * 256U], C0[(8U + b) * 256U], 16, 16, 16);
  }
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1WorkB, gB, 128, 16, 16, 128);
  cube.CopyGmToL1NzFp32(l1WorkP, gP, 128, 16, 16, 128);
  cube.WaitMte2ToMte1();

  // Steps 2 & 3: B_{2k} = B_k @ P_{2k} + B_k @ I, P_{4k} = P_{2k} @ P_{2k} (all 8 blocks)
  for (uint32_t iter = 0; iter < 2U; ++iter) {
    for (uint32_t b = 0; b < 8U; ++b) {
      cube.LoadL0A_NoT_Fp32(A[b * 256U], l1WorkB, 16, 16, 128, b * 16U, 0);
      cube.LoadL0A_NoT_Fp32(A[(8U + b) * 256U], l1WorkP, 16, 16, 128, b * 16U, 0);
      cube.LoadL0B_NoT_Fp32(B[b * 256U], l1WorkP, 16, 16, 128, 16, b * 16U, 0);
    }
    cube.WaitMte1ToM();
    for (uint32_t b = 0; b < 8U; ++b) {
      cube.RunMmadFp32(C0[b * 256U], A[b * 256U], B[b * 256U], 16, 16, 16, true);
    }
    PipeBarrier<PIPE_M>();
    for (uint32_t b = 0; b < 8U; ++b) {
      cube.RunMmadFp32(C0[b * 256U], A[b * 256U], B[8U * 256U], 16, 16, 16, false);
      cube.RunMmadFp32(C0[(8U + b) * 256U], A[(8U + b) * 256U], B[b * 256U], 16, 16, 16, true);
    }
    cube.WaitMToFix();
    for (uint32_t b = 0; b < 8U; ++b) {
      cube.StoreFp32Gm(gB[b * 256U], C0[b * 256U], 16, 16, 16);
      cube.StoreFp32Gm(gP[b * 256U], C0[(8U + b) * 256U], 16, 16, 16);
    }
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1WorkB, gB, 128, 16, 16, 128);
    cube.CopyGmToL1NzFp32(l1WorkP, gP, 128, 16, 16, 128);
    cube.WaitMte2ToMte1();
  }

  // Step 4: B8 = B4 @ P8 + B4 @ I -> store directly into akkGm0/akkGm1 diagonals!
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.LoadL0A_NoT_Fp32(A[b * 256U], l1WorkB, 16, 16, 128, b * 16U, 0);
    cube.LoadL0B_NoT_Fp32(B[b * 256U], l1WorkP, 16, 16, 128, 16, b * 16U, 0);
  }
  cube.WaitMte1ToM();
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.RunMmadFp32(C0[b * 256U], A[b * 256U], B[b * 256U], 16, 16, 16, true);
  }
  PipeBarrier<PIPE_M>();
  for (uint32_t b = 0; b < 8U; ++b) {
    cube.RunMmadFp32(C0[b * 256U], A[b * 256U], B[8U * 256U], 16, 16, 16, false);
  }
  cube.WaitMToFix();
  for (uint32_t a = 0; a < 4U; ++a) {
    const uint32_t base = a * 16U;
    cube.StoreFp32Gm(akkGm0[base * 64U + base], C0[a * 256U], 16, 16, 64);
    cube.StoreFp32Gm(akkGm1[base * 64U + base], C0[(4U + a) * 256U], 16, 16, 64);
  }
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Akk0, akkGm0, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Akk1, akkGm1, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();

}

__aicore__ inline void MergeSchurBlocksAic(
    KdaRawCubePipe &cube, LocalTensor<float> &l1Akk0, LocalTensor<float> &l1Akk1, LocalTensor<float> &l1Tmp0,
    LocalTensor<float> &l1Tmp1, LocalTensor<float> &l1WorkB, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, GlobalTensor<float> &akkGm0, GlobalTensor<float> &akkGm1, GlobalTensor<float> &gB,
    GlobalTensor<float> &gP) {
  // ---- Step 5: 16->32 Schur part 1 (4 batched 16x16 matmuls across both lanes -> compact 4 KB gB!) ----
  cube.LoadL0A_NoT_Fp32(A[0],         l1Akk0, 16, 16, 64, 16, 16);
  cube.LoadL0B_NoT_Fp32(B[0],         l1Akk0, 16, 16, 64, 64, 16, 0);
  cube.LoadL0A_NoT_Fp32(A[256],       l1Akk0, 16, 16, 64, 48, 48);
  cube.LoadL0B_NoT_Fp32(B[256],       l1Akk0, 16, 16, 64, 64, 48, 32);
  cube.LoadL0A_NoT_Fp32(A[2U * 256U], l1Akk1, 16, 16, 64, 16, 16);
  cube.LoadL0B_NoT_Fp32(B[2U * 256U], l1Akk1, 16, 16, 64, 64, 16, 0);
  cube.LoadL0A_NoT_Fp32(A[3U * 256U], l1Akk1, 16, 16, 64, 48, 48);
  cube.LoadL0B_NoT_Fp32(B[3U * 256U], l1Akk1, 16, 16, 64, 64, 48, 32);
  cube.WaitMte1ToM();
  for (uint32_t k = 0; k < 4U; ++k) {
    cube.RunMmadFp32(C0[k * 256U], A[k * 256U], B[k * 256U], 16, 16, 16, true);
  }
  cube.WaitMToFix();
  for (uint32_t k = 0; k < 4U; ++k) {
    cube.StoreFp32Gm(gB[k * 256U], C0[k * 256U], 16, 16, 16);
  }
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1WorkB, gB, 64, 16, 16, 64);
  cube.WaitMte2ToMte1();

  // ---- Step 6: 16->32 Schur part 2 (4 batched 16x16 matmuls -> akkGm0/akkGm1) ----
  cube.LoadL0A_NoT_Fp32(A[0],         l1WorkB, 16, 16, 64, 0,  0);
  cube.LoadL0B_NoT_Fp32(B[0],         l1Akk0,  16, 16, 64, 64, 0,  0);
  cube.LoadL0A_NoT_Fp32(A[256],       l1WorkB, 16, 16, 64, 16, 0);
  cube.LoadL0B_NoT_Fp32(B[256],       l1Akk0,  16, 16, 64, 64, 32, 32);
  cube.LoadL0A_NoT_Fp32(A[2U * 256U], l1WorkB, 16, 16, 64, 32, 0);
  cube.LoadL0B_NoT_Fp32(B[2U * 256U], l1Akk1,  16, 16, 64, 64, 0,  0);
  cube.LoadL0A_NoT_Fp32(A[3U * 256U], l1WorkB, 16, 16, 64, 48, 0);
  cube.LoadL0B_NoT_Fp32(B[3U * 256U], l1Akk1,  16, 16, 64, 64, 32, 32);
  cube.WaitMte1ToM();
  for (uint32_t k = 0; k < 4U; ++k) {
    cube.RunMmadFp32(C0[k * 256U], A[k * 256U], B[k * 256U], 16, 16, 16, true);
  }
  cube.WaitMToFix();
  cube.StoreFp32Gm(akkGm0[16U * 64U + 0U],  C0[0],         16, 16, 64);
  cube.StoreFp32Gm(akkGm0[48U * 64U + 32U], C0[256],       16, 16, 64);
  cube.StoreFp32Gm(akkGm1[16U * 64U + 0U],  C0[2U * 256U], 16, 16, 64);
  cube.StoreFp32Gm(akkGm1[48U * 64U + 32U], C0[3U * 256U], 16, 16, 64);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Akk0, akkGm0, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Akk1, akkGm1, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();

  // ---- Step 7: 32->64 Schur part 1 (2 batched 32x32 matmuls -> compact 4 KB each!) ----
  cube.LoadL0A_NoT_Fp32(A[0],    l1Akk0, 32, 32, 64, 32, 32);
  cube.LoadL0B_NoT_Fp32(B[0],    l1Akk0, 32, 32, 64, 64, 32, 0);
  cube.LoadL0A_NoT_Fp32(A[1024], l1Akk1, 32, 32, 64, 32, 32);
  cube.LoadL0B_NoT_Fp32(B[1024], l1Akk1, 32, 32, 64, 64, 32, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0[0],    A[0],    B[0],    32, 32, 32, true);
  cube.RunMmadFp32(C0[1024], A[1024], B[1024], 32, 32, 32, true);
  cube.WaitMToFix();
  cube.StoreFp32Gm(gB[0], C0[0],    32, 32, 32);
  cube.StoreFp32Gm(gP[0], C0[1024], 32, 32, 32);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Tmp0, gB, 32, 32, 32, 32);
  cube.CopyGmToL1NzFp32(l1Tmp1, gP, 32, 32, 32, 32);
  cube.WaitMte2ToMte1();

  // ---- Step 8: 32->64 Schur part 2 (2 batched 32x32 matmuls -> final M^{-1} in akkGm0/akkGm1!) ----
  cube.LoadL0A_NoT_Fp32(A[0],    l1Tmp0, 32, 32, 32, 0, 0);
  cube.LoadL0B_NoT_Fp32(B[0],    l1Akk0, 32, 32, 64, 64, 0, 0);
  cube.LoadL0A_NoT_Fp32(A[1024], l1Tmp1, 32, 32, 32, 0, 0);
  cube.LoadL0B_NoT_Fp32(B[1024], l1Akk1, 32, 32, 64, 64, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0[0],    A[0],    B[0],    32, 32, 32, true);
  cube.RunMmadFp32(C0[1024], A[1024], B[1024], 32, 32, 32, true);
  cube.WaitMToFix();
  cube.StoreFp32Gm(akkGm0[32U * 64U], C0[0],    32, 32, 64);
  cube.StoreFp32Gm(akkGm1[32U * 64U], C0[1024], 32, 32, 64);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Akk0, akkGm0, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Akk1, akkGm1, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();

}

__aicore__ inline void RunPrepareSchurInv64PairAndWyAic(
    GM_ADDR lane0Base, GM_ADDR lane1Base,
    uint64_t hcIdx0, uint64_t hcIdx1,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, const MegaKdaCache::Layout &cacheL,
    KdaRawCubePipe &cube,
    LocalTensor<float> &l1Akk0, LocalTensor<float> &l1Akk1,
    LocalTensor<float> &l1Tmp0, LocalTensor<float> &l1Tmp1,
    LocalTensor<float> &l1Vb0, LocalTensor<float> &l1Kbg0,
    LocalTensor<float> &l1Vb1, LocalTensor<float> &l1Kbg1,
    LocalTensor<float> &l1Eye, LocalTensor<float> &l1WorkB, LocalTensor<float> &l1WorkP,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0) {
  const uint32_t C = t->chunkSize;
  const uint32_t d = t->headDim;

  // In training, invert directly in the saved backward cache.
  __gm__ float *akkPtr0 = (t->saveForBwd != 0U)
      ? (reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.mInvOff) + hcIdx0 * C * C)
      : reinterpret_cast<__gm__ float *>(lane0Base + CP1_PREP_OFF_AKK);
  __gm__ float *akkPtr1 = (t->saveForBwd != 0U)
      ? (reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.mInvOff) + hcIdx1 * C * C)
      : reinterpret_cast<__gm__ float *>(lane1Base + CP1_PREP_OFF_AKK);

  GlobalTensor<float> akkGm0, akkGm1, vbGm0, kbgGm0, vbGm1, kbgGm1, gB, gP;
  akkGm0.SetGlobalBuffer(akkPtr0, C * C);
  akkGm1.SetGlobalBuffer(akkPtr1, C * C);
  vbGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane0Base + CP1_PREP_OFF_VBETA), C * d);
  kbgGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane0Base + CP1_PREP_OFF_KBG), C * d);
  vbGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane1Base + CP1_PREP_OFF_VBETA), C * d);
  kbgGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane1Base + CP1_PREP_OFF_KBG), C * d);
  // Reuse the 16 KB TMP64 slots of lane 0 & lane 1 for batched 8x(16x16) and 2x(32x32) scratch!
  gB.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane0Base + CP1_PREP_OFF_TMP64), 2048);
  gP.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lane1Base + CP1_PREP_OFF_TMP64), 2048);

  // Burst-load both lanes (akk, vb, kbg) into L1 in one shot!
  cube.CopyGmToL1NzFp32(l1Akk0, akkGm0, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Akk1, akkGm1, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Vb0, vbGm0, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Kbg0, kbgGm0, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Vb1, vbGm1, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Kbg1, kbgGm1, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  InvertDiagonalBlocksAic(cube, l1Akk0, l1Akk1, l1Eye, l1WorkB, l1WorkP, A, B, C0, akkGm0, akkGm1, gB, gP);

  MergeSchurBlocksAic(cube, l1Akk0, l1Akk1, l1Tmp0, l1Tmp1, l1WorkB, A, B, C0, akkGm0, akkGm1, gB, gP);

  // ---- Step 9: WY Store (u = M^{-1} @ vb, w = M^{-1} @ kbg) for BOTH lanes, double-buffered L0C! ----
  auto C_u = C0[0];
  auto C_w = C0[8192];  // 32 KB offset -> overlaps u Fixpipe with w Mmad!
  const uint64_t hcIdxs[2] = {hcIdx0, hcIdx1};
  for (uint32_t lane = 0; lane < 2U; ++lane) {
    auto &l1Akk = (lane == 0U) ? l1Akk0 : l1Akk1;
    auto &l1Vb = (lane == 0U) ? l1Vb0 : l1Vb1;
    auto &l1Kbg = (lane == 0U) ? l1Kbg0 : l1Kbg1;
    const uint64_t hcIdx = hcIdxs[lane];
    GlobalTensor<float> uGm, wGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + hcIdx * C * d, C * d);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);

    cube.LoadL0A_NoT_Fp32(A, l1Akk, 64, 64, 64);
    cube.LoadL0B_NoT_Fp32(B, l1Vb, 64, d, 64, d);
    if (lane == 1U) {
      cube.WaitFixToM();  // Ensure lane 0 u/w Fixpipe finished before reusing C_u/C_w
    }
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C_u, A, B, 64, d, 64, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(uGm, C_u, 64, d, d);

    cube.LoadL0B_NoT_Fp32(B, l1Kbg, 64, d, 64, d);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C_w, A, B, 64, d, 64, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(wGm, C_w, 64, d, d);
  }
  cube.WaitMte1ToMte2();
  cube.WaitFixToM();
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
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    GM_ADDR prepCoreBase = ws + t->wsSubInOff + static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;

    KdaRawCubePipe cube;
    cube.Init(224 * 1024, 32 * 1024, 32 * 1024, 64 * 1024);
    auto l1Akk0  = cube.L1AtFp32(0);           // 16 KB (64x64 FP32)
    auto l1Akk1  = cube.L1AtFp32(16 * 1024);   // 16 KB (64x64 FP32)
    auto l1Tmp0  = cube.L1AtFp32(32 * 1024);   //  4 KB (32x32 FP32)
    auto l1Tmp1  = cube.L1AtFp32(48 * 1024);   //  4 KB (32x32 FP32)
    auto l1Vb0   = cube.L1AtFp32(64 * 1024);   // 32 KB (64x128 FP32)
    auto l1Kbg0  = cube.L1AtFp32(96 * 1024);   // 32 KB (64x128 FP32)
    auto l1Vb1   = cube.L1AtFp32(128 * 1024);  // 32 KB (64x128 FP32)
    auto l1Kbg1  = cube.L1AtFp32(160 * 1024);  // 32 KB (64x128 FP32)
    auto l1Eye   = cube.L1AtFp32(192 * 1024);  //  1 KB (16x16 FP32)
    auto l1WorkB = cube.L1AtFp32(196 * 1024);  //  8 KB (8x16x16 FP32)
    auto l1WorkP = cube.L1AtFp32(204 * 1024);  //  8 KB (8x16x16 FP32)
    // Aliases for Intra phase (uses 0..48 KB, never touches l1Eye at 192 KB)
    auto l1IntraA  = cube.L1AtFp32(0);          // 16 KB (32x128)
    auto l1IntraB0 = cube.L1AtFp32(16 * 1024);  // 24 KB (<=48x128)
    auto l1IntraB1 = cube.L1AtFp32(40 * 1024);  //  8 KB (16x128)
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
        cube.WaitMte2ToMte1();
        eyeLoaded = true;
      }

      for (uint32_t lane = 0; lane < 2U; ++lane) {
        GM_ADDR laneBase = slotBase + lane * CP1_PREP_LANE_BYTES;
        __gm__ float *inPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBIN);
        __gm__ float *outPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_SUBOUT);
        RunPrepareIntraLaneAic(cube, l1IntraA, l1IntraB0, l1IntraB1, A, B, C0, inPtr, outPtr, d);
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(2U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + slot);
      const uint32_t h0 = (pair << 1);
      const uint32_t h1 = h0 + 1U;
      const uint64_t hcIdx0 = static_cast<uint64_t>(h0) * numChunks + c;
      const uint64_t hcIdx1 = static_cast<uint64_t>(h1) * numChunks + c;
      GM_ADDR lane0Base = slotBase;
      GM_ADDR lane1Base = slotBase + CP1_PREP_LANE_BYTES;
      RunPrepareSchurInv64PairAndWyAic(
          lane0Base, lane1Base, hcIdx0, hcIdx1, inputList, t, fwdBases, cacheL,
          cube, l1Akk0, l1Akk1, l1Tmp0, l1Tmp1, l1Vb0, l1Kbg0, l1Vb1, l1Kbg1,
          l1Eye, l1WorkB, l1WorkP, A, B, C0);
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
template <bool StateOnly = false>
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
    auto l1Vn = cube.L1AtFp32(128 * 1024);  // 32 KB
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
        if constexpr (!StateOnly) cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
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

        if constexpr (!StateOnly) {
          cube.LoadL0A_NoT_Fp32(A, l1Qg, 64, d, 64);
          // l1H is already loaded in L0B (64 KB)!
          cube.WaitMte1ToMte2();
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, d, d, true);
          cube.WaitMToMte1();

          cube.CopyGmToL1NzFp32(l1W, aqkGm, 64, 64, 64, 64);
        }
        if constexpr (StateOnly) cube.WaitMte1ToMte2();
        cube.CopyGmToL1NzFp32(l1Qg, kgGm, 64, d, d, 64);

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
        cube.CopyGmToL1NzFp32(l1Vn, vnGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        if constexpr (!StateOnly) cube.LoadL0A_NoT_Fp32(A, l1W, 64, 64, 64);
        cube.LoadL0B_NoT_Fp32(B, l1Vn, 64, d, 64, d);
        if constexpr (!StateOnly) {
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, d, 64, false);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreBf16Gm((c & 1U) ? oGm1 : oGm0, C0, 64, d, d);
          cube.WaitFixToM();
        }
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
    __gm__ bfloat16_t *oAttnCacheDst = nullptr, __gm__ float *oRstdCacheDst = nullptr,
    bool stridedOSrc = false) {
  constexpr uint32_t R = 32U;
  const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(d));
  const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
  const uint16_t stride = static_cast<uint16_t>(((totalHeadDim - d) * 2U) / 32U);

  GlobalTensor<bfloat16_t> oGm, gGm, dGm;
  gGm.SetGlobalBuffer(gOutPtr, static_cast<uint64_t>(R) * totalHeadDim);
  dGm.SetGlobalBuffer(dstPtr, static_cast<uint64_t>(R) * totalHeadDim);

  DataCopyParams inPG{R, blockLen, stride, 0};
  if (stridedOSrc) {
    oGm.SetGlobalBuffer(oSrcPtr, static_cast<uint64_t>(R) * totalHeadDim);
    DataCopy(oBf, oGm, inPG);
  } else {
    oGm.SetGlobalBuffer(oSrcPtr, R * d);
    DataCopy(oBf, oGm, R * d);
  }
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

  // Overlap oRstdCache MTE3 store (reads rmsVec) with Brcb + oFp scaling!
  // Also drain oAttnCache MTE3 before Cast(oBf, oFp) below.
  if (oRstdCacheDst != nullptr) {
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> orGm;
    orGm.SetGlobalBuffer(oRstdCacheDst, R);
    DataCopy(orGm, rmsVec, R);
  }
  Brcb(rmsBrcb, rmsVec, static_cast<uint8_t>(R / 8U), {1, 8});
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
  // Round once after multiplying the two FP32 branches.
  Mul(oFp, oFp, gFp, R * d);
  PipeBarrier<PIPE_V>();

  Cast(oBf, oFp, RoundMode::CAST_RINT, R * d);
  PipeBarrier<PIPE_ALL>();
  DataCopyParams outP{R, blockLen, 0, stride};
  DataCopy(dGm, oBf, outP);
  PipeBarrier<PIPE_ALL>();
}

struct FwdHAivBuffers {
  LocalTensor<float> sUb;
  LocalTensor<float> wNormFp;
  LocalTensor<float> b1;
  LocalTensor<float> b2;
  LocalTensor<float> expG;
  LocalTensor<float> expGBrcb;
  LocalTensor<bfloat16_t> oBf;
  LocalTensor<bfloat16_t> gBf;
  LocalTensor<float> oFp;
  LocalTensor<float> gFp;
  LocalTensor<float> tmp;
  LocalTensor<float> rmsVec;
  LocalTensor<float> rmsBrcb;
};

__aicore__ inline void FlushFwdHRmsNormChunk(
    uint32_t h, uint32_t chunkIdx, uint32_t vRowOff, float eps,
    __gm__ bfloat16_t *oPtr0, __gm__ bfloat16_t *oPtr1,
    __gm__ bfloat16_t *gOutAll, __gm__ bfloat16_t *outAll,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t, FwdHAivBuffers &b) {
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  const uint32_t totalHeadDim = H * d;
  const uint64_t rAbs = static_cast<uint64_t>(chunkIdx) * C + vRowOff;
  __gm__ bfloat16_t *oSrc = ((chunkIdx & 1U) ? oPtr1 : oPtr0) + vRowOff * d;
  __gm__ bfloat16_t *oaDst = nullptr;
  __gm__ float *orDst = nullptr;
  if (t->saveForBwd != 0U) {
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    const uint64_t hc = static_cast<uint64_t>(h) * t->numChunks + chunkIdx;
    oaDst = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheL.oAttnOff) +
            (hc * C + vRowOff) * d;
    orDst = reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.oRstdOff) +
            static_cast<uint64_t>(h) * t->seqLocal + rAbs;
  }
  RunCp1GatedRmsNorm32(
      b.wNormFp, b.oBf, b.gBf, b.oFp, b.gFp, b.tmp, b.rmsVec, b.rmsBrcb,
      oSrc, gOutAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
      outAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d,
      d, totalHeadDim, eps, oaDst, orDst);
}

__aicore__ inline void InitFwdHHeadStateAiv(
    uint32_t h, uint32_t sRowOff, bool initFromRecvBuf, bool initFromExcl,
    __gm__ float *hPtr, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    FwdHAivBuffers &b) {
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  const uint32_t halfD = d >> 1;
  const uint32_t numChunks = t->numChunks;
  GM_ADDR ws = inputList[IDX_WORKSPACE];
  auto &sUb = b.sUb;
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
}

__aicore__ inline void UpdateFwdHStateAiv(
    uint32_t h, uint32_t c, uint32_t sRowOff, bool publishRank0State, uint32_t ckptChunkIdx,
    __gm__ float *dsPtr, __gm__ float *hPtr, GM_ADDR *inputList,
    const HyperMegaKdaLaunchTilingData *t, const KdaFwdBases &fwdBases, FwdHAivBuffers &b) {
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  const uint32_t halfD = d >> 1;
  const uint32_t numChunks = t->numChunks;
  const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
  const uint32_t g = h / t->headsPerGroup;
  const uint32_t hInG = h % t->headsPerGroup;
  const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
  const uint64_t headElemOff = static_cast<uint64_t>(hInG) * d * d + sRowOff * d;
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);

  const bool doPublishHere = publishRank0State &&
      ((ckptChunkIdx < numChunks) ? (c == ckptChunkIdx) : (c + 1U == numChunks));
  if (c + 1U < numChunks || doPublishHere) {
    GlobalTensor<float> egGm, dsGm;
    egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hcIdx * d + sRowOff, halfD);
    dsGm.SetGlobalBuffer(dsPtr + sRowOff * d, halfD * d);
    DataCopy(b.expG, egGm, halfD);
    DataCopy(b.b1, dsGm, halfD * d);
    PipeBarrier<PIPE_ALL>();

    Brcb(b.expGBrcb, b.expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams sScale{1, 1, 0, 16, 16, 1};
    Mul(b.sUb, b.sUb, b.expGBrcb, 64, static_cast<uint8_t>(halfD), sScale);
    Mul(b.sUb[64], b.sUb[64], b.expGBrcb, 64, static_cast<uint8_t>(halfD), sScale);
    PipeBarrier<PIPE_V>();
    Add(b.sUb, b.sUb, b.b1, halfD * d);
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
      DataCopy(sendBGm, b.sUb, halfD * d);
      PipeBarrier<PIPE_ALL>();
    }
    if (c + 1U < numChunks) {
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> hGm;
      hGm.SetGlobalBuffer(hPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
      DataCopy(hGm, b.sUb, halfD * d);
      if (t->saveForBwd != 0U) {
        const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
        GlobalTensor<float> hcCacheGm;
        hcCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
                ((hcIdx + 1ULL) * d + sRowOff) * d,
            halfD * d);
        DataCopy(hcCacheGm, b.sUb, halfD * d);
      }
      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
    }
  }
}

__aicore__ inline void LoadFwdHNormWeight(GM_ADDR wAddr, uint32_t d, LocalTensor<bfloat16_t> &oBf,
                                          LocalTensor<float> &wNormFp) {
  GlobalTensor<bfloat16_t> wGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddr), d);
  DataCopy(oBf, wGm, d);
  PipeBarrier<PIPE_ALL>();
  Cast(wNormFp, oBf, RoundMode::CAST_NONE, d);
  PipeBarrier<PIPE_ALL>();
}

template <bool StateOnly = false>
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
    const float eps = BitsToFloat(t->normEpsBits);
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR scBase = inputList[IDX_WORKSPACE] + t->wsFwdHScratchOff +
                     static_cast<uint64_t>(core) * t->wsFwdHScratchStride;

    __gm__ float *wsPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_WS);
    __gm__ float *dsPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_DS);
    __gm__ float *hPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_H);
    __gm__ float *vnPtr = reinterpret_cast<__gm__ float *>(scBase + CP1_FWD_OFF_VN);
    __gm__ bfloat16_t *oPtr0 = reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O0);
    __gm__ bfloat16_t *oPtr1 = reinterpret_cast<__gm__ bfloat16_t *>(scBase + CP1_FWD_OFF_O1);
    __gm__ bfloat16_t *gOutAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_G_OUT]);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_OUT]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uWNorm = halfD * d * 4;
    const uint32_t uWork = uWNorm + d * 4;
    const uint32_t uB2 = uWork + halfD * d * 4;
    const uint32_t uExpG = uB2 + halfC * d * 4 + halfD * d * 2;
    const uint32_t uExpGBrcb = uExpG + halfD * 4;
    const uint32_t uGBf = uWork + halfC * d * 2;
    const uint32_t uOFp = uGBf + halfC * d * 2;
    const uint32_t uGFp = uOFp + halfC * d * 4;
    const uint32_t uTmp = uGFp + halfC * d * 4;
    const uint32_t uRms = uTmp + halfC * d * 4;
    const uint32_t uRmsBrcb = uRms + halfC * 4;
    pipe.InitBuffer(buf, uExpGBrcb + halfD * 8 * 4 + 64U);

    FwdHAivBuffers b{
        buf.GetWithOffset<float>(halfD * d, 0),
        buf.GetWithOffset<float>(d, uWNorm),
        buf.GetWithOffset<float>(halfD * d, uWork),
        buf.GetWithOffset<float>(halfC * d, uB2),
        buf.GetWithOffset<float>(halfD, uExpG),
        buf.GetWithOffset<float>(halfD * 8, uExpGBrcb),
        buf.GetWithOffset<bfloat16_t>(halfC * d, uWork),
        buf.GetWithOffset<bfloat16_t>(halfC * d, uGBf),
        buf.GetWithOffset<float>(halfC * d, uOFp),
        buf.GetWithOffset<float>(halfC * d, uGFp),
        buf.GetWithOffset<float>(halfC * d, uTmp),
        buf.GetWithOffset<float>(halfC, uRms),
        buf.GetWithOffset<float>(halfC * 8, uRmsBrcb)};

    if constexpr (!StateOnly) LoadFwdHNormWeight(inputList[IDX_ONORMW], d, b.oBf, b.wNormFp);

    const uint32_t vRowOff = sub * halfC;
    const uint32_t sRowOff = sub * halfD;
    const uint32_t first = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = first; h < end; h += numCube) {
      InitFwdHHeadStateAiv(h, sRowOff, initFromRecvBuf, initFromExcl, hPtr, inputList, t, b);
      for (uint32_t c = 0; c < numChunks; ++c) {
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
        GlobalTensor<float> uGm, wsGm, vnGm;
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + (hcIdx * C + vRowOff) * d, halfC * d);
        wsGm.SetGlobalBuffer(wsPtr + vRowOff * d, halfC * d);
        vnGm.SetGlobalBuffer(vnPtr + vRowOff * d, halfC * d);
        DataCopy(b.b1, uGm, halfC * d);
        DataCopy(b.b2, wsGm, halfC * d);
        PipeBarrier<PIPE_ALL>();
        Sub(b.b1, b.b1, b.b2, halfC * d);
        PipeBarrier<PIPE_ALL>();
        DataCopy(vnGm, b.b1, halfC * d);
        if (t->saveForBwd != 0U) {
          const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
          GlobalTensor<float> vnCacheGm;
          vnCacheGm.SetGlobalBuffer(
              reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.vNewOff) +
                  (hcIdx * C + vRowOff) * d,
              halfC * d);
          DataCopy(vnCacheGm, b.b1, halfC * d);
        }
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
        if (!StateOnly && c > 0U) {
          FlushFwdHRmsNormChunk(h, c - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
        }
        UpdateFwdHStateAiv(h, c, sRowOff, publishRank0State, ckptChunkIdx, dsPtr, hPtr, inputList, t, fwdBases, b);
      }
      if constexpr (!StateOnly) FlushFwdHRmsNormChunk(h, numChunks - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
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

__aicore__ inline uint32_t PrefixWaveSignal(const HyperMegaKdaLaunchTilingData *t,
                                            uint32_t stage, uint32_t h, uint32_t sub) {
  return 16U * (PREFIX_WAVE_EVENT_BASE + 2U * (stage * t->numHeads + h) + sub);
}

__aicore__ inline void WaitPrefixWave(GM_ADDR events, uint32_t signal, int32_t gen) {
  hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(events) + signal, hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
}

__aicore__ inline void SendPrefixWaveHead(
    uint32_t h, uint32_t sub, uint32_t round, int32_t gen, GM_ADDR *inputs,
    const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t stride = 1U << round;
  const uint32_t rank = t->cpRank;
  if (rank + stride >= t->cpSize) {
    return;
  }
  uint32_t slot = 0U;
  if (rank > 0U && round > 0U) {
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
    uint32_t h, uint32_t sub, int32_t gen, GM_ADDR *inputs,
    const HyperMegaKdaLaunchTilingData *t) {
  for (uint32_t round = 0; round < t->scanRounds; ++round) {
    if (round != 0U) {
      SendPrefixWaveHead(h, sub, round, gen, inputs, t);
    }
    if (t->cpRank >= (1U << round)) {
      WaitPrefixWave(inputs[IDX_EVENT], PrefixWaveSignal(t, round, h, sub), gen);
      ExecuteScanMergeAiv(h, 1U, round, inputs, t);
    }
  }
}

__aicore__ inline void RunPrefixWaveTreeAic(uint32_t h, GM_ADDR *inputs,
                                            const HyperMegaKdaLaunchTilingData *t) {
  for (uint32_t round = 0; round < t->scanRounds; ++round) {
    if (t->cpRank >= (1U << round)) {
      ExecuteScanMergeAic(h, 1U, round, inputs, t);
    }
  }
}

__aicore__ inline bool UseFwdSplitTail(const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t numCube = t->numCubeCores;
  const uint32_t H = t->numHeads;
  return (H > numCube) && (3U * (H - numCube) <= numCube) &&
         (t->headDim == 128U) && (t->chunkSize == 64U) && (t->hasVarlen == 0U);
}

__aicore__ inline void RunFwdFullSlotAic(
    uint32_t hFull, bool skipLastDs, uint32_t d, uint32_t C, uint32_t numChunks, const KdaFwdBases &fwdBases,
    GlobalTensor<float> &wsGm0, GlobalTensor<bfloat16_t> &oGm0, KdaRawCubePipe &cube, LocalTensor<float> &l1H,
    LocalTensor<float> &l1W, LocalTensor<float> &l1Qg, LocalTensor<float> &l1Vn, LocalTensor<float> &A,
    LocalTensor<float> &B, LocalTensor<float> &C0, uint32_t c, GlobalTensor<float> &dsGm0,
    GlobalTensor<float> &hGm0, GlobalTensor<float> &vnGm0, GlobalTensor<bfloat16_t> &oGm1) {
  const uint64_t hc0 = static_cast<uint64_t>(hFull) * numChunks + c;
  GlobalTensor<float> wGm, qgGm, aqkGm, kgGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hc0 * C * d, C * d);
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hc0 * C * d, C * d);
  aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hc0 * C * C, C * C);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hc0 * C * d, C * d);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
  cube.CopyGmToL1NzFp32(l1H, hGm0, d, d, d, d);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1H, d, d, d, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wsGm0, C0, 64, d, d);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);

  cube.LoadL0A_NoT_Fp32(A, l1Qg, 64, d, 64);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();

  cube.CopyGmToL1NzFp32(l1W, aqkGm, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Qg, kgGm, 64, d, d, 64);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
  cube.CopyGmToL1NzFp32(l1Vn, vnGm0, 64, d, d, 64);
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
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, d, d, 64, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dsGm0, C0, d, d, d);
    cube.WaitFixToM();
  } else {
    cube.WaitMte1ToMte2();
  }
  CrossCoreSetFlag<0x2, PIPE_FIX>(3);
}

template <bool StateOnly, uint32_t dv>
__aicore__ inline void RunFwdHalfSlotAic(
    uint32_t hHalf, bool skipLastDs, uint32_t d, uint32_t C, uint32_t D, uint32_t colOff, uint32_t numChunks,
    const KdaFwdBases &fwdBases, GlobalTensor<float> &wsGm1, __gm__ bfloat16_t *outAll, KdaRawCubePipe &cube,
    LocalTensor<float> &l1H, LocalTensor<float> &l1W, LocalTensor<float> &l1Qg, LocalTensor<float> &l1Vn,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0, uint32_t c, GlobalTensor<float> &dsGm1,
    GlobalTensor<float> &hGm1, GlobalTensor<float> &vnGm1) {
  const uint64_t hc1 = static_cast<uint64_t>(hHalf) * numChunks + c;
  GlobalTensor<float> wGm, qgGm, aqkGm, kgGm;
  GlobalTensor<bfloat16_t> outGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hc1 * C * d, C * d);
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hc1 * C * d, C * d);
  aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hc1 * C * C, C * C);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hc1 * C * d, C * d);
  outGm.SetGlobalBuffer(outAll + static_cast<uint64_t>(c) * C * D + static_cast<uint64_t>(hHalf) * d + colOff,
                        static_cast<uint64_t>(C) * D);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4);
  cube.CopyGmToL1NzFp32(l1H, hGm1, d, dv, dv, d);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
  if constexpr (!StateOnly) cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1H, d, dv, d, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, dv, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wsGm1, C0, 64, dv, dv);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(5);

  if constexpr (!StateOnly) {
    cube.LoadL0A_NoT_Fp32(A, l1Qg, 64, d, 64);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, dv, d, true);
    cube.WaitMToMte1();

    cube.CopyGmToL1NzFp32(l1W, aqkGm, 64, 64, 64, 64);
  }
  if constexpr (StateOnly) cube.WaitMte1ToMte2();
  cube.CopyGmToL1NzFp32(l1Qg, kgGm, 64, d, d, 64);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(6);
  cube.CopyGmToL1NzFp32(l1Vn, vnGm1, 64, dv, dv, 64);
  cube.WaitMte2ToMte1();

  if constexpr (!StateOnly) cube.LoadL0A_NoT_Fp32(A, l1W, 64, 64, 64);
  cube.LoadL0B_NoT_Fp32(B, l1Vn, 64, dv, 64, dv);
  if constexpr (!StateOnly) {
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, dv, 64, false);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreBf16Gm(outGm, C0, 64, dv, D);
    cube.WaitFixToM();
  }
  if (!(skipLastDs && (c + 1U == numChunks))) {
    cube.LoadL0A_Trans_Fp32(A, l1Qg, d, 64, 64, d);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, d, dv, 64, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dsGm1, C0, d, dv, dv);
    cube.WaitFixToM();
  } else {
    cube.WaitMte1ToMte2();
  }
  CrossCoreSetFlag<0x2, PIPE_FIX>(7);
}

template <bool HalfOnly = false, bool StateOnly = false, uint32_t dv = 64U>
__aicore__ inline void RunFwdHFullHalfAic(uint32_t core, uint32_t hFull,
                                          uint32_t hHalf, uint32_t halfIdx,
                                          GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
                                          bool skipLastDs = false) {
  if ASCEND_IS_AIC {
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t D = H * d;
    static_assert(dv == 64U || (HalfOnly && dv == 32U));
    const uint32_t colOff = halfIdx * dv;
    const uint32_t numChunks = t->numChunks;
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR sc0 = ws + t->wsFwdHScratchOff + static_cast<uint64_t>(core) * t->wsFwdHScratchStride;
    GM_ADDR sc1 = ws + t->wsSubInOff + static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;

    GlobalTensor<float> wsGm0, dsGm0, hGm0, vnGm0;
    GlobalTensor<bfloat16_t> oGm0, oGm1;
    wsGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_WS), C * d);
    dsGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_DS), d * d);
    hGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_H), d * d);
    vnGm0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_VN), C * d);
    oGm0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sc0 + CP1_FWD_OFF_O0), C * d);
    oGm1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sc0 + CP1_FWD_OFF_O1), C * d);

    GlobalTensor<float> wsGm1, dsGm1, hGm1, vnGm1;
    wsGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_WS), C * dv);
    dsGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_DS), d * dv);
    hGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_H), d * dv);
    vnGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_VN), C * dv);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_OUT]);

    KdaRawCubePipe cube;
    cube.Init(160 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1H = cube.L1AtFp32(0);           // 64 KB
    auto l1W = cube.L1AtFp32(64 * 1024);   // 32 KB
    auto l1Qg = cube.L1AtFp32(96 * 1024);  // 32 KB
    auto l1Vn = cube.L1AtFp32(128 * 1024);  // 32 KB
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    for (uint32_t c = 0; c < numChunks; ++c) {
      // --- Slot 0: full head (flags 0,1,2,3) ---
      if constexpr (!HalfOnly) {
        RunFwdFullSlotAic(hFull, skipLastDs, d, C, numChunks, fwdBases, wsGm0, oGm0, cube, l1H, l1W, l1Qg, l1Vn, A, B, C0,
            c, dsGm0, hGm0, vnGm0, oGm1);

      }

      // --- Slot 1: half head dv=64 (flags 4,5,6,7) ---
      {
        RunFwdHalfSlotAic<StateOnly, dv>(hHalf, skipLastDs, d, C, D, colOff, numChunks, fwdBases, wsGm1, outAll, cube, l1H,
            l1W, l1Qg, l1Vn, A, B, C0, c, dsGm1, hGm1, vnGm1);

      }
    }
    cube.Destroy();
  }
}

template <uint32_t dv>
__aicore__ inline void InitFwdHalfSlotAiv(
    uint32_t hHalf, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t, bool initFromExcl, uint32_t H,
    uint32_t d, uint32_t C, uint32_t halfD, uint32_t colOff, uint32_t sRowOff, uint32_t halfState,
    uint32_t numChunks, GM_ADDR ws, __gm__ float *hPtr1, LocalTensor<float> &sUb1, uint64_t groupOff1,
    uint64_t headElemOff1, const DataCopyParams &cpGm2Ub, const DataCopyParams &cpUb2Gm) {
  if (initFromExcl) {
    GlobalTensor<float> exGm;
    exGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanExclOff + groupOff1) + headElemOff1,
                         halfD * d);
    DataCopy(sUb1, exGm, cpGm2Ub);
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(sUb1, 0.0f, halfState);
    PipeBarrier<PIPE_ALL>();
  }
  {
    GlobalTensor<float> hGm;
    hGm.SetGlobalBuffer(hPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfState);
    DataCopy(hGm, sUb1, halfState);
    if (t->saveForBwd != 0U) {
      const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
      const uint64_t hc0 = static_cast<uint64_t>(hHalf) * numChunks;
      GlobalTensor<float> hcCacheGm;
      hcCacheGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
              (hc0 * d + sRowOff) * d + colOff,
          halfD * d);
      DataCopy(hcCacheGm, sUb1, cpUb2Gm);
    }
    PipeBarrier<PIPE_ALL>();
  }
  CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
}

__aicore__ inline void RunFwdFullSlotAiv(
    uint32_t hFull, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t, bool publishRank0State, uint32_t H,
    uint32_t d, uint32_t C, uint32_t halfC, uint32_t vRowOff, uint32_t sRowOff, uint32_t numChunks, float eps,
    const KdaFwdBases &fwdBases, __gm__ float *wsPtr0, __gm__ float *dsPtr0, __gm__ float *hPtr0,
    __gm__ float *vnPtr0, __gm__ bfloat16_t *oPtr0, __gm__ bfloat16_t *oPtr1, __gm__ bfloat16_t *gOutAll,
    __gm__ bfloat16_t *outAll, FwdHAivBuffers &b, uint32_t c) {
  const uint64_t hc0 = static_cast<uint64_t>(hFull) * numChunks + c;
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
  GlobalTensor<float> uGm, wsGm, vnGm;
  uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + (hc0 * C + vRowOff) * d, halfC * d);
  wsGm.SetGlobalBuffer(wsPtr0 + vRowOff * d, halfC * d);
  vnGm.SetGlobalBuffer(vnPtr0 + vRowOff * d, halfC * d);
  DataCopy(b.b1, uGm, halfC * d);
  DataCopy(b.b2, wsGm, halfC * d);
  PipeBarrier<PIPE_ALL>();
  Sub(b.b1, b.b1, b.b2, halfC * d);
  PipeBarrier<PIPE_ALL>();
  DataCopy(vnGm, b.b1, halfC * d);
  if (t->saveForBwd != 0U) {
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    GlobalTensor<float> vnCacheGm;
    vnCacheGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.vNewOff) +
            (hc0 * C + vRowOff) * d,
        halfC * d);
    DataCopy(vnCacheGm, b.b1, halfC * d);
  }
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
  if (c > 0U) {
    FlushFwdHRmsNormChunk(hFull, c - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
  }
  UpdateFwdHStateAiv(hFull, c, sRowOff, publishRank0State, 0xFFFFFFFFU, dsPtr0, hPtr0,
                     inputList, t, fwdBases, b);
}

template <uint32_t dv>
__aicore__ inline void RunFwdHalfSlotAiv(
    uint32_t hHalf, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t, bool publishRank0State, uint32_t H,
    uint32_t d, uint32_t C, uint32_t halfC, uint32_t halfD, uint32_t colOff, uint32_t vRowOff, uint32_t sRowOff,
    uint32_t halfState, uint32_t halfTile1, uint32_t numChunks, const KdaFwdBases &fwdBases, __gm__ float *wsPtr1,
    __gm__ float *dsPtr1, __gm__ float *hPtr1, __gm__ float *vnPtr1, FwdHAivBuffers &b, LocalTensor<float> &sUb1,
    uint64_t groupOff1, uint64_t headElemOff1, const DataCopyParams &cpUb2Gm, const DataCopyParams &cpU2Ub,
    const DataCopyParams &cpU2Gm, const BinaryRepeatParams &mulHalf, uint32_t c) {
  const uint64_t hc1 = static_cast<uint64_t>(hHalf) * numChunks + c;
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(5);
  GlobalTensor<float> uGm, wsGm, vnGm;
  uGm.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(fwdBases.u) + (hc1 * C + vRowOff) * d + colOff, halfC * d);
  wsGm.SetGlobalBuffer(wsPtr1 + static_cast<uint64_t>(vRowOff) * dv, halfTile1);
  vnGm.SetGlobalBuffer(vnPtr1 + static_cast<uint64_t>(vRowOff) * dv, halfTile1);
  DataCopy(b.b1, uGm, cpU2Ub);
  DataCopy(b.b2, wsGm, halfTile1);
  PipeBarrier<PIPE_ALL>();
  Sub(b.b1, b.b1, b.b2, halfTile1);
  PipeBarrier<PIPE_ALL>();
  DataCopy(vnGm, b.b1, halfTile1);
  if (t->saveForBwd != 0U) {
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
    GlobalTensor<float> vnCacheGm;
    vnCacheGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.vNewOff) +
            (hc1 * C + vRowOff) * d + colOff,
        halfC * d);
    DataCopy(vnCacheGm, b.b1, cpU2Gm);
  }
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(6);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(7);
  const bool doPublish = publishRank0State && (c + 1U == numChunks);
  if (c + 1U < numChunks || doPublish) {
    GlobalTensor<float> egGm, dsGm;
    egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hc1 * d + sRowOff, halfD);
    dsGm.SetGlobalBuffer(dsPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfState);
    DataCopy(b.expG, egGm, halfD);
    DataCopy(b.b1, dsGm, halfState);
    PipeBarrier<PIPE_ALL>();
    Brcb(b.expGBrcb, b.expG, 8, {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(sUb1, sUb1, b.expGBrcb, dv, 64, mulHalf);
    PipeBarrier<PIPE_V>();
    Add(sUb1, sUb1, b.b1, halfState);
    PipeBarrier<PIPE_ALL>();

    if (doPublish) {
      GlobalTensor<float> sendBGm;
      sendBGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_SEND_BUF] + t->sendScanOff + groupOff1) + headElemOff1,
          halfD * d);
      DataCopy(sendBGm, sUb1, cpUb2Gm);
      PipeBarrier<PIPE_ALL>();
    }
    if (c + 1U < numChunks) {
      GlobalTensor<float> hGm;
      hGm.SetGlobalBuffer(hPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfState);
      DataCopy(hGm, sUb1, halfState);
      if (t->saveForBwd != 0U) {
        const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
        GlobalTensor<float> hcCacheGm;
        hcCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
                ((hc1 + 1ULL) * d + sRowOff) * d + colOff,
            halfD * d);
        DataCopy(hcCacheGm, sUb1, cpUb2Gm);
      }
      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
    }
  }
}

template <bool HalfOnly = false, uint32_t dv = 64U>
__aicore__ inline void RunFwdHFullHalfAiv(uint32_t wid, uint32_t hFull,
                                          uint32_t hHalf, uint32_t halfIdx,
                                          GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
                                          bool initFromExcl, bool publishRank0State) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t halfD = d >> 1;
    static_assert(dv == 64U || (HalfOnly && dv == 32U));
    const uint32_t colOff = halfIdx * dv;
    const uint32_t vRowOff = sub * halfC;
    const uint32_t sRowOff = sub * halfD;
    const uint32_t fullState = halfD * d;   // 8192 floats (32 KB)
    const uint32_t halfState = halfD * dv;  // 4096 floats (16 KB)
    const uint32_t halfTile1 = halfC * dv;  // 2048 floats (8 KB)
    const uint32_t numChunks = t->numChunks;
    const float eps = BitsToFloat(t->normEpsBits);
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    GM_ADDR ws = inputList[IDX_WORKSPACE];
    GM_ADDR sc0 = ws + t->wsFwdHScratchOff + static_cast<uint64_t>(core) * t->wsFwdHScratchStride;
    GM_ADDR sc1 = ws + t->wsSubInOff + static_cast<uint64_t>(core) * CP1_PREP_CORE_BYTES;

    __gm__ float *wsPtr0 = reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_WS);
    __gm__ float *dsPtr0 = reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_DS);
    __gm__ float *hPtr0 = reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_H);
    __gm__ float *vnPtr0 = reinterpret_cast<__gm__ float *>(sc0 + CP1_FWD_OFF_VN);
    __gm__ bfloat16_t *oPtr0 = reinterpret_cast<__gm__ bfloat16_t *>(sc0 + CP1_FWD_OFF_O0);
    __gm__ bfloat16_t *oPtr1 = reinterpret_cast<__gm__ bfloat16_t *>(sc0 + CP1_FWD_OFF_O1);

    __gm__ float *wsPtr1 = reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_WS);
    __gm__ float *dsPtr1 = reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_DS);
    __gm__ float *hPtr1 = reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_H);
    __gm__ float *vnPtr1 = reinterpret_cast<__gm__ float *>(sc1 + CP1_FWD_OFF_VN);

    __gm__ bfloat16_t *gOutAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_G_OUT]);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_OUT]);

    // UB layout (~118 KB total < 192 KB): sUb0(32K), sUb1(16K), wNorm(0.5K), work/rms(66K), expG(2.3K)
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uS0 = 0U;
    const uint32_t uS1 = uS0 + fullState * 4U;
    const uint32_t uWNorm = uS1 + halfState * 4U;
    const uint32_t uWork = uWNorm + d * 4U;
    const uint32_t uB2 = uWork + fullState * 4U;
    const uint32_t uGBf = uWork + halfC * d * 2U;
    const uint32_t uOFp = uGBf + halfC * d * 2U;
    const uint32_t uGFp = uOFp + halfC * d * 4U;
    const uint32_t uTmp = uGFp + halfC * d * 4U;
    const uint32_t uRms = uTmp + halfC * d * 4U;
    const uint32_t uRmsBrcb = uRms + halfC * 4U;
    const uint32_t uExpG = uRmsBrcb + halfC * 8U * 4U;
    const uint32_t uExpGBrcb = uExpG + halfD * 4U;
    pipe.InitBuffer(buf, uExpGBrcb + halfD * 8U * 4U + 64U);

    FwdHAivBuffers b{
        buf.GetWithOffset<float>(fullState, uS0),
        buf.GetWithOffset<float>(d, uWNorm),
        buf.GetWithOffset<float>(fullState, uWork),
        buf.GetWithOffset<float>(halfC * d, uB2),
        buf.GetWithOffset<float>(halfD, uExpG),
        buf.GetWithOffset<float>(halfD * 8U, uExpGBrcb),
        buf.GetWithOffset<bfloat16_t>(halfC * d, uWork),
        buf.GetWithOffset<bfloat16_t>(halfC * d, uGBf),
        buf.GetWithOffset<float>(halfC * d, uOFp),
        buf.GetWithOffset<float>(halfC * d, uGFp),
        buf.GetWithOffset<float>(halfC * d, uTmp),
        buf.GetWithOffset<float>(halfC, uRms),
        buf.GetWithOffset<float>(halfC * 8U, uRmsBrcb)};
    auto sUb1 = buf.GetWithOffset<float>(halfState, uS1);

    if constexpr (!HalfOnly) LoadFwdHNormWeight(inputList[IDX_ONORMW], d, b.oBf, b.wNormFp);

    // Init Slot 0 (full) -> flag 0
    if constexpr (!HalfOnly) InitFwdHHeadStateAiv(hFull, sRowOff, false, initFromExcl, hPtr0, inputList, t, b);

    // Init Slot 1 (half) -> flag 4
    const uint32_t g1 = hHalf / t->headsPerGroup;
    const uint32_t hInG1 = hHalf % t->headsPerGroup;
    const uint64_t groupOff1 = g1 * 2ULL * t->sendScanGroupHalfBytes;
    const uint64_t headElemOff1 = static_cast<uint64_t>(hInG1) * d * d + sRowOff * d + colOff;
    constexpr uint16_t blocks = dv / 8U;
    constexpr uint16_t gap = (128U - dv) / 8U;
    const DataCopyParams cpGm2Ub{static_cast<uint16_t>(halfD), blocks, gap, 0};
    const DataCopyParams cpUb2Gm{static_cast<uint16_t>(halfD), blocks, 0, gap};
    const DataCopyParams cpU2Ub{static_cast<uint16_t>(halfC), blocks, gap, 0};
    const DataCopyParams cpU2Gm{static_cast<uint16_t>(halfC), blocks, 0, gap};
    const BinaryRepeatParams mulHalf{1, 1, 0, blocks, blocks, 1};

    InitFwdHalfSlotAiv<dv>(hHalf, inputList, t, initFromExcl, H, d, C, halfD, colOff, sRowOff, halfState, numChunks, ws,
        hPtr1, sUb1, groupOff1, headElemOff1, cpGm2Ub, cpUb2Gm);

    for (uint32_t c = 0; c < numChunks; ++c) {
      // --- Slot 0 (full, flags 1,2,3 -> 0) ---
      if constexpr (!HalfOnly) {
        RunFwdFullSlotAiv(hFull, inputList, t, publishRank0State, H, d, C, halfC, vRowOff, sRowOff, numChunks, eps,
            fwdBases, wsPtr0, dsPtr0, hPtr0, vnPtr0, oPtr0, oPtr1, gOutAll, outAll, b, c);

      }

      // --- Slot 1 (half, flags 5,6,7 -> 4) ---
      {
        RunFwdHalfSlotAiv<dv>(hHalf, inputList, t, publishRank0State, H, d, C, halfC, halfD, colOff, vRowOff, sRowOff,
            halfState, halfTile1, numChunks, fwdBases, wsPtr1, dsPtr1, hPtr1, vnPtr1, b, sUb1, groupOff1,
            headElemOff1, cpUb2Gm, cpU2Ub, cpU2Gm, mulHalf, c);

      }
    }
    if constexpr (!HalfOnly) FlushFwdHRmsNormChunk(hFull, numChunks - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
    pipe.Destroy();
  }
}

__aicore__ inline void RunFwdTailRmsNormAiv(uint32_t wid, GM_ADDR *inputList,
                                            const HyperMegaKdaLaunchTilingData *t,
                                            uint32_t replayMask = 0U) {
  if ASCEND_IS_AIV {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t numAiv = 2U * numCube;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t numChunks = t->numChunks;
    const uint32_t start = replayMask ? 0U : numCube;
    const uint32_t excess = H - start;
    const uint32_t totalHeadDim = H * d;
    const float eps = BitsToFloat(t->normEpsBits);
    __gm__ bfloat16_t *gOutAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_G_OUT]);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_OUT]);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uWNorm = 0U;
    const uint32_t uOBf = uWNorm + d * 4U;
    const uint32_t uGBf = uOBf + halfC * d * 2U;
    const uint32_t uOFp = uGBf + halfC * d * 2U;
    const uint32_t uGFp = uOFp + halfC * d * 4U;
    const uint32_t uTmp = uGFp + halfC * d * 4U;
    const uint32_t uRms = uTmp + halfC * d * 4U;
    const uint32_t uRmsBrcb = uRms + halfC * 4U;
    pipe.InitBuffer(buf, uRmsBrcb + halfC * 8U * 4U + 64U);

    auto wNormFp = buf.GetWithOffset<float>(d, uWNorm);
    auto oBf = buf.GetWithOffset<bfloat16_t>(halfC * d, uOBf);
    auto gBf = buf.GetWithOffset<bfloat16_t>(halfC * d, uGBf);
    auto oFp = buf.GetWithOffset<float>(halfC * d, uOFp);
    auto gFp = buf.GetWithOffset<float>(halfC * d, uGFp);
    auto tmp = buf.GetWithOffset<float>(halfC * d, uTmp);
    auto rmsVec = buf.GetWithOffset<float>(halfC, uRms);
    auto rmsBrcb = buf.GetWithOffset<float>(halfC * 8U, uRmsBrcb);

    LoadFwdHNormWeight(inputList[IDX_ONORMW], d, oBf, wNormFp);

    const uint32_t totalTasks = excess * numChunks * 2U;
    for (uint32_t task = wid; task < totalTasks; task += numAiv) {
      const uint32_t h = start + task / (numChunks * 2U);
      if (replayMask && !(replayMask & (1U << h))) continue;
      const uint32_t rem = task % (numChunks * 2U);
      const uint32_t chunkIdx = rem >> 1U;
      const uint32_t vRowOff = (rem & 1U) * halfC;
      const uint64_t rAbs = static_cast<uint64_t>(chunkIdx) * C + vRowOff;
      __gm__ bfloat16_t *oPtr = outAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d;
      __gm__ bfloat16_t *gPtr = gOutAll + rAbs * totalHeadDim + static_cast<uint64_t>(h) * d;
      __gm__ bfloat16_t *oaDst = nullptr;
      __gm__ float *orDst = nullptr;
      if (t->saveForBwd != 0U) {
        const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
        const uint64_t hc = static_cast<uint64_t>(h) * numChunks + chunkIdx;
        oaDst = reinterpret_cast<__gm__ bfloat16_t *>(inputList[IDX_BWD_CACHE] + cacheL.oAttnOff) +
                (hc * C + vRowOff) * d;
        orDst = reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.oRstdOff) +
                static_cast<uint64_t>(h) * t->seqLocal + rAbs;
      }
      RunCp1GatedRmsNorm32(wNormFp, oBf, gBf, oFp, gFp, tmp, rmsVec, rmsBrcb,
                           oPtr, gPtr, oPtr, d, totalHeadDim, eps, oaDst, orDst, true);
    }
    pipe.Destroy();
  }
}

// With two free workers per head the existing 64-column tail slot can
// cover all heads in one wave, including the transition summary.
__aicore__ inline bool UsePairedHeads(const HyperMegaKdaLaunchTilingData *t) {
  // Short sequences do not amortize the full-row exchange barriers.
  return t->cpSize == 16U && t->numHeads <= t->numCubeCores / 2U && t->numHeads < 32U &&
         t->numChunks >= 64U && !t->hasVarlen;
}

__aicore__ inline void RunPairedHeadsAic(uint32_t core, GM_ADDR *inputs,
                                         const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t head = core >> 1U;
  const uint32_t rank = t->cpRank;
  if (rank > 0U) {
    if (rank + 1U < t->cpSize && head < t->numHeads) {
      GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
      RunInterSummaryFullHalfAic<true>(core, 0U, head, core & 1U, inputs, t, scratch);
    }
    SyncAll();
    if (core < t->numHeads) RunPrefixWaveTreeAic(core, inputs, t);
    SyncAll();
  }
  if (head < t->numHeads) {
    const bool skipLast = rank != 0U && (!t->selectivePrefix || rank + 1U == t->cpSize);
    RunFwdHFullHalfAic<true>(core, 0U, head, core & 1U, inputs, t, skipLast);
  }
}

__aicore__ inline void RunPairedHeadsAiv(uint32_t wid, int32_t gen, GM_ADDR *inputs,
                                         const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t core = wid >> 1U;
  const uint32_t sub = wid & 1U;
  const uint32_t head = core >> 1U;
  const uint32_t rank = t->cpRank;
  if (rank > 0U) {
    if (rank + 1U < t->cpSize && head < t->numHeads) {
      GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
      RunInterSummaryFullHalfAiv<true>(wid, 0U, head, core & 1U, inputs, t, scratch);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (core < t->numHeads) {
      if (rank + 1U < t->cpSize) SendPrefixWaveHead(core, sub, 0U, gen, inputs, t);
      RunPrefixWaveTreeAiv(core, sub, gen, inputs, t);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
  if (head < t->numHeads) {
    const bool publish = rank == 0U || (t->selectivePrefix && rank + 1U < t->cpSize);
    RunFwdHFullHalfAiv<true>(wid, 0U, head, core & 1U, inputs, t, rank != 0U, publish);
  }
  // The first rank produces both columns before any full-row signal.
  // All ranks normalize only after both cores have stored the raw output.
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  if (rank == 0U && core < t->numHeads) {
    for (uint32_t round = 0; round < t->scanRounds; ++round) {
      SendPrefixWaveHead(core, sub, round, gen, inputs, t);
    }
  }
  RunFwdTailRmsNormAiv(wid, inputs, t, (1U << t->numHeads) - 1U);
}

__aicore__ inline void RunSplitPrefixAic(
    uint32_t core, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, uint32_t cp, uint32_t rank, uint32_t H,
    uint32_t numCube) {
  const uint32_t excess = H - numCube;
  const uint32_t splitBase = numCube - 2U * excess;
  GM_ADDR scratchPair = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
  if (rank == 0U) {
    if (core >= splitBase) {
      const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
      const uint32_t tailHalf = (core - splitBase) & 1U;
      RunFwdHFullHalfAic(core, core, tailH, tailHalf, inputs, t, false);
    } else {
      RunCp1FusedFwdHAic(core, inputs, t, core, false);
    }
    SyncAll();
    SyncAll();
    return;
  }
  // Phase A (ranks 1..cp-1): cores [splitBase..numCube-1] run 2-slot INTERLEAVED (full + half)
  // InterSummary; cores [0..excess-1] run 1 full head then immediately overlap PrefixScan(0..excess-1)!
  if (core >= splitBase) {
    if (rank + 1U < cp) {
      const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
      const uint32_t tailHalf = (core - splitBase) & 1U;
      RunInterSummaryFullHalfAic(core, core, tailH, tailHalf, inputs, t, scratchPair);
    }
  } else {
    if (rank + 1U < cp) {
      ExecuteInterSummaryAic(core, inputs, t);
    }
    if (core < excess) {
      RunPrefixWaveTreeAic(core, inputs, t);
    }
  }
  SyncAll();
  // Phase B: ALL 24 cores scan 1 head in parallel (0..excess-1 scan tail heads, rest scan own head)
  const uint32_t scanH = (core < excess) ? (numCube + core) : core;
  RunPrefixWaveTreeAic(scanH, inputs, t);
  SyncAll();
  // Phase C: Pass 2 FwdH with 2-slot INTERLEAVED (full + half) on cores [splitBase..numCube-1]!
  if (core >= splitBase) {
    const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
    const uint32_t tailHalf = (core - splitBase) & 1U;
    RunFwdHFullHalfAic(core, core, tailH, tailHalf, inputs, t, !t->selectivePrefix || rank + 1U == cp);
  } else {
    RunCp1FusedFwdHAic(core, inputs, t, core, !t->selectivePrefix || rank + 1U == cp);
  }
}

__aicore__ inline void RunPrefixPipelineAic(
    uint32_t core, bool pairSummary, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  if (UsePairedHeads(t)) {
    RunPairedHeadsAic(core, inputs, t);
    return;
  }
  if (UseFwdSplitTail(t)) {
    RunSplitPrefixAic(core, inputs, t, cp, rank, H, numCube);

    return;
  }

  const uint32_t stride = pairSummary ? (2U * numCube) : numCube;
  GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;

  for (uint32_t base = core; base < H; base += stride) {
    const uint32_t count = (pairSummary && base + numCube < H) ? 2U : 1U;
    if (rank == 0U) {
      for (uint32_t slot = 0; slot < count; ++slot) {
        RunCp1FusedFwdHAic(core, inputs, t, base + slot * numCube);
      }
      continue;
    }
    if (rank + 1U < cp) {
      if (count == 2U) {
        RunBatchedInterSummaryAic<true, 2>(base, inputs, t, scratch, numCube);
      } else {
        ExecuteInterSummaryAic(base, inputs, t);
      }
    }
    for (uint32_t slot = 0; slot < count; ++slot) {
      const uint32_t head = base + slot * numCube;
      RunPrefixWaveTreeAic(head, inputs, t);
      RunCp1FusedFwdHAic(core, inputs, t, head);
    }
  }
}

__aicore__ inline void SendPrefixRootGroupAiv(
    uint32_t wid, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, uint32_t sub,
    uint32_t numCube, uint32_t base, uint32_t count) {
  for (uint32_t slot = 0; slot < count; ++slot) {
    const uint32_t head = base + slot * numCube;
    RunCp1FusedFwdHAiv(wid, inputs, t, false, true, head);
    for (uint32_t round = 0; round < t->scanRounds; ++round) {
      SendPrefixWaveHead(head, sub, round, gen, inputs, t);
    }
  }
}

__aicore__ inline void RunSplitPrefixRootAiv(
    uint32_t wid, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, uint32_t core, uint32_t sub,
    uint32_t numCube, uint32_t excess, uint32_t splitBase) {
  if (core >= splitBase) {
    const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
    const uint32_t tailHalf = (core - splitBase) & 1U;
    RunFwdHFullHalfAiv(wid, core, tailH, tailHalf, inputs, t, false, true);
  } else {
    RunCp1FusedFwdHAiv(wid, inputs, t, false, true, core);
    if (core < excess) {
      for (uint32_t round = 0; round < t->scanRounds; ++round) {
        SendPrefixWaveHead(core, sub, round, gen, inputs, t);
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  // Phase B: send tail heads (cores 0..excess-1) and remaining heads (cores excess..numCube-1)
  const uint32_t sendH = (core < excess) ? (numCube + core) : core;
  for (uint32_t round = 0; round < t->scanRounds; ++round) {
    SendPrefixWaveHead(sendH, sub, round, gen, inputs, t);
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  // Phase C: 48-AIV GatedRMSNorm for tail heads (runs while ranks 1..cp-1 do Pass 2!)
  RunFwdTailRmsNormAiv(wid, inputs, t);
}

__aicore__ inline void RunSplitPrefixPeerAiv(
    uint32_t wid, int32_t gen, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t, uint32_t core, uint32_t sub,
    uint32_t cp, uint32_t rank, uint32_t numCube, uint32_t excess, uint32_t splitBase, GM_ADDR scratchPair) {
  // Phase A (ranks 1..cp-1): cores [splitBase..numCube-1] run 2-slot INTERLEAVED (full + half)
  // InterSummary (also writes aRankOff directly!); cores [0..excess-1] overlap PrefixScan(0..excess-1)!
  if (core >= splitBase) {
    if (rank + 1U < cp) {
      const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
      const uint32_t tailHalf = (core - splitBase) & 1U;
      RunInterSummaryFullHalfAiv(wid, core, tailH, tailHalf, inputs, t, scratchPair);
    }
  } else {
    if (rank + 1U < cp) {
      ExecuteInterSummaryAiv(core, inputs, t);
      if (t->saveForBwd != 0U) {
        SaveInterSummaryTransition(core, wid, inputs, t);
      }
      if (core < excess) {
        SendPrefixWaveHead(core, sub, 0U, gen, inputs, t);
      }
    }
    if (core < excess) {
      RunPrefixWaveTreeAiv(core, sub, gen, inputs, t);
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  // Phase B: ALL 24 cores scan 1 head in parallel (0..excess-1 scan tail heads, rest scan own head)
  const uint32_t scanH = (core < excess) ? (numCube + core) : core;
  if (rank + 1U < cp) {
    SendPrefixWaveHead(scanH, sub, 0U, gen, inputs, t);
  }
  RunPrefixWaveTreeAiv(scanH, sub, gen, inputs, t);
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  // Phase C: Pass 2 FwdH with 2-slot INTERLEAVED (full + half) on cores [splitBase..numCube-1]!
  if (core >= splitBase) {
    const uint32_t tailH = numCube + ((core - splitBase) >> 1U);
    const uint32_t tailHalf = (core - splitBase) & 1U;
    RunFwdHFullHalfAiv(wid, core, tailH, tailHalf, inputs, t, true, t->selectivePrefix && rank + 1U < cp);
  } else {
    RunCp1FusedFwdHAiv(wid, inputs, t, true, t->selectivePrefix && rank + 1U < cp, core);
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  // Final 48-AIV GatedRMSNorm for tail heads (reads O_raw from IDX_OUT, writes back in-place)
  RunFwdTailRmsNormAiv(wid, inputs, t);
}

__aicore__ inline void RunPrefixPipelineAiv(
    uint32_t wid, int32_t gen, bool pairSummary, GM_ADDR *inputs,
    const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t core = wid >> 1;
  const uint32_t sub = wid & 1U;
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  if (UsePairedHeads(t)) {
    RunPairedHeadsAiv(wid, gen, inputs, t);
    return;
  }
  if (UseFwdSplitTail(t)) {
    const uint32_t excess = H - numCube;
    const uint32_t splitBase = numCube - 2U * excess;
    GM_ADDR scratchPair = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
    if (rank == 0U) {
      RunSplitPrefixRootAiv(wid, gen, inputs, t, core, sub, numCube, excess, splitBase);

      return;
    }
    RunSplitPrefixPeerAiv(wid, gen, inputs, t, core, sub, cp, rank, numCube, excess, splitBase, scratchPair);

    return;
  }

  const uint32_t stride = pairSummary ? (2U * numCube) : numCube;
  GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;

  for (uint32_t base = core; base < H; base += stride) {
    const uint32_t count = (pairSummary && base + numCube < H) ? 2U : 1U;
    if (rank == 0U) {
      SendPrefixRootGroupAiv(wid, gen, inputs, t, sub, numCube, base, count);

      continue;
    }
    if (rank + 1U < cp) {
      if (count == 2U) {
        RunTwoHeadInterSummaryAiv(base, sub, inputs, t, scratch, numCube);
      } else {
        ExecuteInterSummaryAiv(base, inputs, t);
      }
      for (uint32_t slot = 0; slot < count; ++slot) {
        const uint32_t head = base + slot * numCube;
        if (t->saveForBwd != 0U) {
          SaveInterSummaryTransition(head, wid, inputs, t);
        }
        SendPrefixWaveHead(head, sub, 0U, gen, inputs, t);
      }
    }
    for (uint32_t slot = 0; slot < count; ++slot) {
      const uint32_t head = base + slot * numCube;
      RunPrefixWaveTreeAiv(head, sub, gen, inputs, t);
      RunCp1FusedFwdHAiv(wid, inputs, t, true, t->selectivePrefix && rank + 1U < cp, head);
    }
  }
}

__aicore__ inline void RunAllGatherExchangeAiv(
    uint32_t wid, int32_t gen, uint32_t stripes, bool checkZero,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  const uint32_t core = wid >> 1;
  const uint32_t G = t->headGroups;
  GM_ADDR sb = inputList[IDX_SEND_BUF];
  GM_ADDR rb = inputList[IDX_RECV_BUF];
  GM_ADDR ev = inputList[IDX_EVENT];

  const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAiv(
      ev, sb + t->sendScanOff, t->eventCounterBytes, wid, 2U * numCube, rank, cp, gen,
      H, t->headDim, t->headsPerGroup, t->sendScanGroupHalfBytes, rank + 1U < cp,
      rank > 0U && rank + 1U < cp);
  if (rank + 1U < cp) {
    const uint32_t numAiv = 2U * numCube;
    const uint32_t numDests = zeroTransition ? 1U : (cp - 1U - rank);
    const uint32_t totalTasks = numDests * stripes;
    const bool hasM = (rank > 0U) && !zeroTransition;
    const int64_t nBytes = static_cast<int64_t>(
        hasM ? (2ULL * t->sendScanGroupHalfBytes) : t->sendScanGroupHalfBytes);
    for (uint32_t task = wid; task < totalTasks; task += numAiv) {
      const uint32_t dst = rank + 1U + (task / stripes);
      const uint32_t stripe = task % stripes;
      const int64_t sigOff = MegaKdaStateStripe::Signal(rank, stripe, cp);
      const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
      const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
      for (uint32_t g = 0; g < G; ++g) {
        const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
        const int64_t srcOff = static_cast<int64_t>(t->sendScanOff + groupOff);
        const int64_t dstOff =
            static_cast<int64_t>(t->recvScanOff + rank * t->sendScanSlotBytes + groupOff);
        RunFastShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                           static_cast<int64_t>(dst), g + 1U == G);
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();

  if (rank >= 1U) {
    for (uint32_t h = core; h < H; h += numCube) {
      ExecuteScanMergeAiv(h, 0U, 0U, inputList, t, stripes, gen, zeroTransition);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}

__aicore__ inline uint32_t ResolvePrefixSrcSlot(uint32_t rank, uint32_t k, bool *hasM) {
  const uint32_t stride = 1U << k;
  if (rank == 0U) {
    *hasM = false;
    return 0U;
  }
  if (k == 0U) {
    *hasM = (rank >= stride);
    return 0U;
  }
  if (rank < (1U << (k - 1U))) {
    uint32_t lastK = 0U;
    while ((1U << (lastK + 1U)) <= rank) {
      ++lastK;
    }
    *hasM = false;
    return (lastK + 1U) & 1U;
  }
  *hasM = (rank >= stride);
  return k & 1U;
}

__aicore__ inline void RunFallbackPrefixExchangeAiv(
    uint32_t wid, int32_t gen, uint32_t stripes, GM_ADDR *inputList,
    const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  const uint32_t core = wid >> 1;
  const uint32_t G = t->headGroups;
  GM_ADDR sb = inputList[IDX_SEND_BUF];
  GM_ADDR rb = inputList[IDX_RECV_BUF];
  GM_ADDR ev = inputList[IDX_EVENT];

  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    const uint32_t stride = 1U << k;
    if (rank + stride < cp && wid < stripes) {
      bool hasM = false;
      const uint32_t srcPingPong = ResolvePrefixSrcSlot(rank, k, &hasM);
      const int64_t nBytes = static_cast<int64_t>(
          hasM ? (2ULL * t->sendScanGroupHalfBytes) : t->sendScanGroupHalfBytes);
      const int64_t sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
      for (uint32_t g = 0; g < G; ++g) {
        const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
        const int64_t srcOff =
            static_cast<int64_t>(t->sendScanOff + srcPingPong * t->sendScanSlotBytes + groupOff);
        const int64_t dstOff =
            static_cast<int64_t>(t->recvScanOff + k * t->sendScanSlotBytes + groupOff);
        const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, wid, stripes);
        const uint64_t end = MegaKdaStateStripe::Offset(nBytes, wid + 1U, stripes);
        RunFastShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                           static_cast<int64_t>(rank + stride), g + 1U == G);
      }
    }
    if (rank >= stride && wid < stripes) {
      const auto signal = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
      hyper_multicore::shmem::data_plane::signal_wait(reinterpret_cast<__gm__ int32_t *>(ev) + signal,
                                 hyper_multicore::shmem::data_plane::CompareOp::GreaterEqual, gen);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (rank >= stride) {
      for (uint32_t h = core; h < H; h += numCube) {
        ExecuteScanMergeAiv(h, 1U, k, inputList, t);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
  }
}

__aicore__ inline void RunStatePassingPass1Aiv(
    uint32_t wid, bool pairSummary, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  const uint32_t core = wid >> 1;
  if (rank == 0U) {
    RunCp1FusedFwdHAiv(wid, inputList, t, false, true);
  } else if (rank + 1U < cp) {
    if (pairSummary) {
      GM_ADDR scratch = inputList[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;
      for (uint32_t h = core; h < H; h += 2U * numCube) {
        RunTwoHeadInterSummaryAiv(h, wid & 1U, inputList, t, scratch, numCube);
        if (t->saveForBwd != 0U) {
          SaveInterSummaryTransition(h, wid, inputList, t);
          SaveInterSummaryTransition(h + numCube, wid, inputList, t);
        }
      }
    } else {
      for (uint32_t h = core; h < H; h += numCube) {
        ExecuteInterSummaryAiv(h, inputList, t);
        if (t->saveForBwd != 0U) {
          SaveInterSummaryTransition(h, wid, inputList, t);
        }
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
}

__aicore__ inline void RunStatePassingCpAic(
    uint32_t core, bool isPrefix, bool prefixWaves, bool pairSummary, bool checkZero,
    GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  if (prefixWaves) {
    RunPrefixPipelineAic(core, pairSummary, inputList, t);
    return;
  }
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
        ExecuteInterSummaryAic(h, inputList, t);
      }
    }
  }
  if (!isPrefix) {
    const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAic(
        inputList[IDX_EVENT], t->eventCounterBytes, cp, 2U * numCube);
    if (rank >= 1U) {
      for (uint32_t h = core; h < H; h += numCube) {
        ExecuteScanMergeAic(h, 0U, 0U, inputList, t, zeroTransition);
      }
    }
  } else {
    for (uint32_t k = 0; k < t->scanRounds; ++k) {
      if (rank >= (1U << k)) {
        for (uint32_t h = core; h < H; h += numCube) {
          ExecuteScanMergeAic(h, 1U, k, inputList, t);
        }
      }
    }
  }
  if (rank >= 1U) {
    RunCp1FusedFwdHAic(core, inputList, t);
  }
}

struct CpFastPlan {
  bool isPrefix;
  bool prefixWaves;
  bool pairSummary;
  uint32_t stripes;
  bool checkZero;
};

__aicore__ inline CpFastPlan BuildCpFastPlan(const HyperMegaKdaLaunchTilingData *t) {
  CpFastPlan plan{};
  const uint32_t cp = t->cpSize;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
  const uint64_t evLines = t->eventCounterBytes / 64U;
  plan.isPrefix = (t->cpMode == CP_MODE_PREFIX_SUM);
  const uint64_t prefixLines = PREFIX_WAVE_EVENT_BASE + 2ULL * H * (t->scanRounds + 2U) + 2ULL * (cp + 1U);
  plan.prefixWaves = plan.isPrefix && cp > 1U && t->headDim == 128U && t->chunkSize == 64U &&
                     evLines >= prefixLines;
  const bool fullPairs = H >= 2U * numCube && H % (2U * numCube) == 0U;
  const bool partialPairs = cp == 16U && H == 32U && numCube < H && H < 2U * numCube;
  plan.pairSummary = plan.prefixWaves && (fullPairs || partialPairs);
  plan.stripes = MegaKdaStateStripe::Count(H, cp, 2U * numCube, plan.isPrefix, t->scanRounds, t->eventCounterBytes);
  plan.checkZero = !plan.isPrefix && cp >= 4U && H >= 32U && t->headDim == 128U &&
                   evLines >= MegaKdaZeroTransition::RequiredLines(cp, 2U * numCube, plan.stripes);
  return plan;
}

// After the prefix pipeline every candidate head has a real terminal H in
// send slot 0. The last round's M lane is never used: its source rank is
// always < stride. Use that lane for one confirmed incoming H per head.
__aicore__ inline uint64_t ConfirmHalfOffset(uint32_t h, uint32_t sub,
                                             const HyperMegaKdaLaunchTilingData *t) {
  const uint64_t groupOff = (h / t->headsPerGroup) * 2ULL * t->sendScanGroupHalfBytes;
  return groupOff + (2ULL * (h % t->headsPerGroup) + sub) * t->headDim * t->headDim * 2ULL;
}

// First two cache lines of this head's now-dead scan scratch, one writer
// per half. The paired AIC and both AIVs must make the same replay decision.
__aicore__ inline GM_ADDR ConfirmFlags(GM_ADDR *inputs, uint32_t h,
                                       const HyperMegaKdaLaunchTilingData *t) {
  return inputs[IDX_WORKSPACE] + t->wsScanTmpOff + h * 3ULL * t->headDim * t->headDim * 4ULL;
}

__aicore__ inline bool ConfirmNeedsReplay(GM_ADDR addr) {
  GlobalTensor<int32_t> flags;
  flags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(addr), 32);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flags[0]);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flags[16]);
  PipeBarrier<PIPE_ALL>();
  return (flags.GetValue(0) | flags.GetValue(16)) != 0;
}

__aicore__ inline void CompareAndReplaceHalf(GM_ADDR proposed, GM_ADDR candidate, GM_ADDR flag) {
  if ASCEND_IS_AIV {
    // Compare binary representations, including signed zero. For int16
    // subtraction the result is zero iff the two 16-bit words are equal.
    constexpr uint32_t words = 128U * 128U;
    constexpr uint32_t bytes = words * sizeof(int16_t);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 3U * bytes + 4096U);
    auto a = buf.GetWithOffset<int16_t>(words, 0);
    auto b = buf.GetWithOffset<int16_t>(words, bytes);
    auto delta = buf.GetWithOffset<half>(words, 2U * bytes);
    auto tmp = buf.GetWithOffset<half>(1024, 3U * bytes);
    auto maximum = buf.GetWithOffset<half>(16, 3U * bytes + 2048U);
    auto result = buf.GetWithOffset<int32_t>(8, 3U * bytes + 2112U);
    GlobalTensor<int16_t> next, prev;
    GlobalTensor<int32_t> dst;
    next.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(proposed), words);
    prev.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(candidate), words);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(flag), 8);
    DataCopy(a, next, words);
    DataCopy(b, prev, words);
    PipeBarrier<PIPE_ALL>();
    Sub(b, b, a, words);
    PipeBarrier<PIPE_V>();
    Cast(delta, b, RoundMode::CAST_NONE, words);
    PipeBarrier<PIPE_V>();
    Abs(delta, delta, words);
    PipeBarrier<PIPE_V>();
    ReduceMax(maximum, delta, tmp, words, false);
    PipeBarrier<PIPE_ALL>();
    const bool changed = static_cast<float>(maximum.GetValue(0)) != 0.0f;
    if (changed) {
      DataCopy(prev, a, words);
    }
    Duplicate(result, changed ? 1 : 0, 8);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst, result, 8);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

// Deferred training output supports up to 32 heads. All scan flags
// have been published before the AIV barrier. Divergence is per task only.
__aicore__ inline uint32_t ReplayHeadMask(GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t) {
  uint32_t mask = 0;
  for (uint32_t h = 0; h < t->numHeads; ++h) {
    if (ConfirmNeedsReplay(ConfirmFlags(inputs, h, t))) mask |= 1U << h;
  }
  return mask;
}

// The mask is rank-local and is only known after comparing the incoming
// state. The original head owners keep the communication and signal layout.
__aicore__ inline bool UseAdaptiveReplay(const HyperMegaKdaLaunchTilingData *t) {
  return t->selectivePrefix && t->saveForBwd && t->cpSize == 16U &&
         t->numHeads < 32U && t->numHeads <= t->numCubeCores;
}

__aicore__ inline void ConfirmAdaptiveAiv(uint32_t wid, int32_t gen, GM_ADDR *inputs,
                                         const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t core = wid >> 1U;
  const uint32_t sub = wid & 1U;
  const bool publish = t->cpRank + 1U < t->cpSize;
  const uint64_t off = ConfirmHalfOffset(core, sub, t);
  const uint64_t inbox = t->recvScanOff + (t->scanRounds - 1ULL) * t->sendScanSlotBytes +
                         t->sendScanGroupHalfBytes + off;
  const uint32_t signal = PrefixWaveSignal(t, t->scanRounds, core, sub);
  if (core < t->numHeads) {
    WaitPrefixWave(inputs[IDX_EVENT], signal, gen);
    CompareAndReplaceHalf(inputs[IDX_RECV_BUF] + inbox, inputs[IDX_WORKSPACE] + t->wsScanExclOff + off,
                          ConfirmFlags(inputs, core, t) + sub * 64U);
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
  const ValueSlice job = ReplayValueSlice(ReplayHeadMask(inputs, t), core, t->numCubeCores);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
  PipeBarrier<PIPE_ALL>();
  if (job.width == 32U) {
    RunFwdHFullHalfAiv<true, 32U>(wid, 0U, job.head, job.column, inputs, t, true, publish);
  } else if (job.width == 64U) {
    RunFwdHFullHalfAiv<true>(wid, 0U, job.head, job.column, inputs, t, true, publish);
  } else if (job.width == 128U) {
    RunCp1FusedFwdHAiv<true>(wid, inputs, t, true, publish, job.head);
  }
  // A row owner sends the full width only after every column is visible.
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  if (core < t->numHeads && publish) {
    RunFastShmemPutSet(inputs[IDX_RECV_BUF], inputs[IDX_SEND_BUF], inputs[IDX_EVENT], signal, gen,
                       inbox, t->sendScanOff + off, t->headDim * t->headDim * 2ULL, t->cpRank + 1U, true);
  }
}

__aicore__ inline void ConfirmAdaptiveAic(uint32_t core, GM_ADDR *inputs,
                                         const HyperMegaKdaLaunchTilingData *t) {
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
  PipeBarrier<PIPE_ALL>();
  const ValueSlice job = ReplayValueSlice(ReplayHeadMask(inputs, t), core, t->numCubeCores);
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);
  const bool skipLast = t->cpRank + 1U == t->cpSize;
  if (job.width == 32U) {
    RunFwdHFullHalfAic<true, true, 32U>(core, 0U, job.head, job.column, inputs, t, skipLast);
  } else if (job.width == 64U) {
    RunFwdHFullHalfAic<true, true>(core, 0U, job.head, job.column, inputs, t, skipLast);
  } else if (job.width == 128U) {
    RunCp1FusedFwdHAic<true>(core, inputs, t, job.head, skipLast);
  }
}

// The recurrence already wrote H and VNew into the training cache. Chunks
// can now compute O independently. Keep both MMADs in the original order
// and convert to BF16 only after the second accumulation.
__aicore__ inline void ReplayOutputAic(uint32_t core, uint32_t mask, GM_ADDR *inputs,
                                       const HyperMegaKdaLaunchTilingData *t) {
  if ASCEND_IS_AIC {
    constexpr uint32_t d = 128U;
    constexpr uint32_t C = 64U;
    const uint32_t stride = t->numHeads * d;
    const auto cache = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, d, C);
    const auto fwd = ResolveKdaFwdBases(inputs, t);
    auto hBase = reinterpret_cast<__gm__ float *>(inputs[IDX_BWD_CACHE] + cache.hChunksOff);
    auto vBase = reinterpret_cast<__gm__ float *>(inputs[IDX_BWD_CACHE] + cache.vNewOff);
    auto out = reinterpret_cast<__gm__ bfloat16_t *>(inputs[IDX_OUT]);
    KdaRawCubePipe cube;
    cube.Init(160 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto lH = cube.L1AtFp32(0);
    auto lQ = cube.L1AtFp32(64 * 1024);
    auto lA = cube.L1AtFp32(96 * 1024);
    auto lV = cube.L1AtFp32(128 * 1024);
    auto a = cube.L0AFp32();
    auto b = cube.L0BFp32();
    auto acc = cube.L0C();
    for (uint32_t job = core; job < t->numHeads * t->numChunks; job += t->numCubeCores) {
      const uint32_t h = job / t->numChunks;
      if (!(mask & (1U << h))) continue;
      const uint64_t idx = job;
      GlobalTensor<float> q, state, aqk, v;
      GlobalTensor<bfloat16_t> o;
      q.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwd.qg) + idx * C * d, C * d);
      state.SetGlobalBuffer(hBase + idx * d * d, d * d);
      aqk.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwd.aqk) + idx * C * C, C * C);
      v.SetGlobalBuffer(vBase + idx * C * d, C * d);
      o.SetGlobalBuffer(out + (idx % t->numChunks) * C * stride + h * d, C * stride);
      cube.CopyGmToL1NzFp32(lH, state, d, d, d, d);
      cube.CopyGmToL1NzFp32(lQ, q, C, d, d, C);
      cube.CopyGmToL1NzFp32(lA, aqk, C, C, C, C);
      cube.CopyGmToL1NzFp32(lV, v, C, d, d, C);
      cube.WaitMte2ToMte1();
      cube.LoadL0A_NoT_Fp32(a, lQ, C, d, C);
      cube.LoadL0B_NoT_Fp32(b, lH, d, d, d, d);
      cube.WaitMte1ToM();
      cube.RunMmadFp32(acc, a, b, C, d, d, true);
      cube.WaitMToMte1();
      cube.LoadL0A_NoT_Fp32(a, lA, C, C, C);
      cube.LoadL0B_NoT_Fp32(b, lV, C, d, C, d);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadFp32(acc, a, b, C, d, C, false);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreBf16Gm(o, acc, C, d, stride);
      cube.WaitFixToM();
    }
    cube.Destroy();
  }
}

__aicore__ inline void FinishReplayAic(uint32_t core, GM_ADDR *inputs,
                                      const HyperMegaKdaLaunchTilingData *t) {
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
  PipeBarrier<PIPE_ALL>();
  const uint32_t mask = ReplayHeadMask(inputs, t);
  if (mask) ReplayOutputAic(core, mask, inputs, t);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);
}

__aicore__ inline void FinishReplayAiv(uint32_t wid, GM_ADDR *inputs,
                                      const HyperMegaKdaLaunchTilingData *t) {
  PipeBarrier<PIPE_ALL>();
  SyncAll();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
  const uint32_t mask = ReplayHeadMask(inputs, t);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
  PipeBarrier<PIPE_ALL>();
  if (mask) RunFwdTailRmsNormAiv(wid, inputs, t, mask);
}

// One pair owns the entire state of one head. The first core compares both
// row halves. Both cores then use the same decision and update disjoint
// 64-column tiles of H, VNew and O. Publish only after both tiles are ready.
// Every AIV participates in both barriers, including the partial last wave.
__aicore__ inline void ConfirmSplitAiv(uint32_t wid, int32_t gen, GM_ADDR *inputs,
                                      const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t core = wid >> 1U;
  const uint32_t sub = wid & 1U;
  const uint32_t pairs = t->numCubeCores / 2U;
  const uint32_t col = core & 1U;
  const bool publish = t->cpRank + 1U < t->cpSize;
  for (uint32_t base = 0; base < t->numHeads; base += pairs) {
    const uint32_t h = base + (core >> 1U);
    const bool leader = h < t->numHeads && col == 0U;
    const uint64_t off = ConfirmHalfOffset(h, sub, t);
    const uint64_t inbox = t->recvScanOff + (t->scanRounds - 1ULL) * t->sendScanSlotBytes +
                           t->sendScanGroupHalfBytes + off;
    const uint32_t signal = PrefixWaveSignal(t, t->scanRounds, h, sub);
    if (leader) {
      WaitPrefixWave(inputs[IDX_EVENT], signal, gen);
      CompareAndReplaceHalf(inputs[IDX_RECV_BUF] + inbox,
                            inputs[IDX_WORKSPACE] + t->wsScanExclOff + off,
                            ConfirmFlags(inputs, h, t) + sub * 64U);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (h < t->numHeads) {
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
      PipeBarrier<PIPE_ALL>();
      if (ConfirmNeedsReplay(ConfirmFlags(inputs, h, t))) {
        RunFwdHFullHalfAiv<true>(wid, 0U, h, col, inputs, t, true, publish);
      }
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    if (leader && publish) {
      RunFastShmemPutSet(inputs[IDX_RECV_BUF], inputs[IDX_SEND_BUF], inputs[IDX_EVENT],
                         signal, gen, inbox, t->sendScanOff + off, t->headDim * t->headDim * 2ULL,
                         t->cpRank + 1U, true);
    }
  }
}

__aicore__ inline void ConfirmSplitAic(uint32_t core, GM_ADDR *inputs,
                                      const HyperMegaKdaLaunchTilingData *t) {
  const bool skipLast = t->cpRank + 1U == t->cpSize;
  for (uint32_t h = core >> 1U; h < t->numHeads; h += t->numCubeCores / 2U) {
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    PipeBarrier<PIPE_ALL>();
    const bool replay = ConfirmNeedsReplay(ConfirmFlags(inputs, h, t));
    CrossCoreSetFlag<0x2, PIPE_FIX>(1);
    if (replay) {
      if (t->selectivePrefix & 2U) {
        RunFwdHFullHalfAic<true, true>(core, 0U, h, core & 1U, inputs, t, skipLast);
      } else {
        RunFwdHFullHalfAic<true, false>(core, 0U, h, core & 1U, inputs, t, skipLast);
      }
    }
  }
}

__aicore__ inline void ConfirmPrefixAiv(uint32_t wid, int32_t gen, GM_ADDR *inputs,
                                        const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t rank = t->cpRank;
  const uint32_t sub = wid & 1U;
  const uint32_t last = t->cpSize - 1U;
  // Rank 0 already sent the real state in round 0. Rank 1 can forward
  // immediately. No rank can publish an unconfirmed terminal state.
  for (uint32_t h = wid >> 1; h < t->numHeads; h += t->numCubeCores) {
    const uint64_t off = ConfirmHalfOffset(h, sub, t);
    const uint64_t inbox = t->recvScanOff + (t->scanRounds - 1ULL) * t->sendScanSlotBytes +
                           t->sendScanGroupHalfBytes + off;
    const uint32_t signal = PrefixWaveSignal(t, t->scanRounds, h, sub);
    if (rank >= 2U) {
      WaitPrefixWave(inputs[IDX_EVENT], signal, gen);
      GM_ADDR flags = ConfirmFlags(inputs, h, t);
      CompareAndReplaceHalf(inputs[IDX_RECV_BUF] + inbox,
                            inputs[IDX_WORKSPACE] + t->wsScanExclOff + off, flags + sub * 64U);
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
      PipeBarrier<PIPE_ALL>();
      if (ConfirmNeedsReplay(flags)) {
        if (t->selectivePrefix & 2U) {
          RunCp1FusedFwdHAiv<true>(wid, inputs, t, true, rank < last, h);
        } else {
          RunCp1FusedFwdHAiv(wid, inputs, t, true, rank < last, h);
        }
      }
    }
    if (rank < last) {
      PipeBarrier<PIPE_ALL>();
      RunFastShmemPutSet(inputs[IDX_RECV_BUF], inputs[IDX_SEND_BUF], inputs[IDX_EVENT],
                         signal, gen, inbox, t->sendScanOff + off, t->headDim * t->headDim * 2ULL,
                         rank + 1U, true);
    }
  }
}

__aicore__ inline void ConfirmPrefixAic(uint32_t core, GM_ADDR *inputs,
                                        const HyperMegaKdaLaunchTilingData *t) {
  for (uint32_t h = core; h < t->numHeads; h += t->numCubeCores) {
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    PipeBarrier<PIPE_ALL>();
    const bool replay = ConfirmNeedsReplay(ConfirmFlags(inputs, h, t));
    CrossCoreSetFlag<0x2, PIPE_FIX>(1);
    if (replay) {
      if (t->selectivePrefix & 2U) {
        RunCp1FusedFwdHAic<true>(core, inputs, t, h, t->cpRank + 1U == t->cpSize);
      } else {
        RunCp1FusedFwdHAic(core, inputs, t, h, t->cpRank + 1U == t->cpSize);
      }
    }
  }
}

}  // namespace MulticoreKda
#endif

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
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/shmem_rma.h"
#include "common/mega_kda/head_schedule.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/zero_transition.h"
#include "kda_cp_primitives.h"
#include "kda_inter_summary_pair.h"
#include "shmem.h"
#include "runtime/mixed_pipeline_worker.h"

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
constexpr uint64_t CP1_FWD_OFF_VOTES = CP1_FWD_OFF_O1 + 16ULL * 1024ULL;
static_assert(CP1_FWD_OFF_VOTES + 128ULL <= 384ULL * 1024ULL);
constexpr uint32_t FWDH_REPLAY_CHUNKS = 4U;

// Called only from the prefix-wave pipeline. Singleton heads retain their
// original summary and full replay, as they have no paired cache producer.
__aicore__ inline bool CanReuseFwdHPrefix(const HyperMegaKdaLaunchTilingData *t, uint32_t count) {
  return count == 2U && t->saveForBwd != 0U && t->cpMode == CP_MODE_PREFIX_SUM &&
         t->cpSize == 8U && t->cpRank > 0U &&
         MegaKdaHeadSchedule::PartialPairWave(t->numHeads, t->numCubeCores) &&
         t->headDim == 128U && t->chunkSize == 64U && (t->numChunks == 16U || t->numChunks == 32U);
}

__aicore__ inline bool FwdHVotesMatch(GM_ADDR votes) {
  return MegaKdaZeroTransition::ReadLine(votes, 0U) != 0U &&
         MegaKdaZeroTransition::ReadLine(votes, 1U) != 0U;
}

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

__aicore__ inline void PublishPrepareEyeMatrices(GM_ADDR ws, const HyperMegaKdaLaunchTilingData *t,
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
  if (t->saveForBwd != 0U) {
    GlobalTensor<float> eye64Gm;
    eye64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsEye16Off + 1024ULL), 4096);
    for (uint32_t half = 0U; half < 2U; ++half) {
      Duplicate(acc, 0.0f, 2048);
      PipeBarrier<PIPE_ALL>();
      const uint32_t rowBase = half * 32U;
      for (uint32_t r = 0; r < 32U; ++r) {
        acc.SetValue(r * 64U + rowBase + r, 1.0f);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(eye64Gm[half * 2048U], acc, 2048);
      PipeBarrier<PIPE_ALL>();
    }
  }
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
  auto &outBf16 = b.outBf16;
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
      PublishPrepareEyeMatrices(inputList[IDX_WORKSPACE], t, b.acc);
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
// Phase 2: 1:2 AIC <-> AIV Double-Buffered L2-Ring-Buffer FusedPrepare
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
      if (t->saveForBwd != 0U && !fwdBases.directCache) {
        GlobalTensor<float> qgCacheGm;
        qgCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.qgOff) + hcIdx * C * d + rOff,
            32 * d);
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
        qgCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.qgOff) + hcIdx * C * d + rOff,
            32 * d);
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
      kgCacheGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + prepCacheL.kgOff) + hcIdx * C * d + rOff, 32 * d);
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
      __gm__ float *akkPtr = reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_AKK);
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

// Stack eight independent 16x16 products above their eight powers. Both lanes
// share the first lane's 16 KiB tmp64 until the off-diagonal products start.
template <bool First, bool Last>
__aicore__ inline void RunSchurDiagStage(KdaRawCubePipe &cube, LocalTensor<float> l1Eye,
                                         LocalTensor<float> l1Akk, LocalTensor<float> l1Tmp,
                                         GlobalTensor<float> tmp64Gm, GlobalTensor<float> akk0,
                                         GlobalTensor<float> akk1) {
  constexpr uint32_t tile = 16U * 16U;
  constexpr uint32_t group = 8U * tile;
  auto a = cube.L0AFp32();
  auto b = cube.L0BFp32();
  auto c = cube.L0C();
  // One KiB per tile. L0A uses up to 16 KiB, L0B 9 KiB, L0C 16 KiB.
  if constexpr (First) {
    for (uint32_t i = 0; i < 8U; ++i) {
      const uint32_t base = (i % 4U) * 16U;
      auto src = i < 4U ? l1Akk : l1Tmp;
      cube.LoadL0A_NoT_Fp32(a[i * tile], src, 16, 16, 64, base, base);
      cube.LoadL0B_NoT_Fp32(b[i * tile], src, 16, 16, 64, 64, base, base);
    }
    cube.LoadL0B_NoT_Fp32(b[group], l1Eye, 16, 16, 16, 16);
  } else {
    cube.LoadL0A_NoT_Fp32(a, l1Tmp, Last ? 128 : 256, 16, 256);
    // With N=16 the eight adjacent K tiles are contiguous in L0B.
    cube.LoadL0B_NoT_Fp32(b, l1Tmp, 128, 16, 256, 16, 128, 0);
  }
  cube.WaitMte1ToM();
  // Preserve the two MMADs per product: A @ I + I @ I, then B @ P + B @ I.
  for (uint32_t off = 0; off < group; off += tile) {
    cube.RunMmadFp32(c[off], a[off], b[First ? group : off], 16, 16, 16, true);
    if constexpr (!Last) {
      cube.RunMmadFp32(c[group + off], a[First ? off : group + off], b[off], 16, 16, 16, true);
    }
  }
  cube.WaitMToMte1();
  if constexpr (First) {
    cube.LoadL0A_NoT_Fp32(a[group], l1Eye, 16, 16, 16);
  } else {
    cube.LoadL0B_NoT_Fp32(b[group], l1Eye, 16, 16, 16, 16);
  }
  cube.WaitMte1ToM();
  for (uint32_t off = 0; off < group; off += tile) {
    cube.RunMmadFp32(c[off], a[First ? group : off], b[group], 16, 16, 16, false);
  }
  cube.WaitMToMte1();
  cube.WaitMToFix();
  if constexpr (Last) {
    for (uint32_t i = 0; i < 4U; ++i) {
      cube.StoreFp32Gm(akk0[i * 16U * 65U], c[i * tile], 16, 16, 64);
      cube.StoreFp32Gm(akk1[i * 16U * 65U], c[group / 2U + i * tile], 16, 16, 64);
    }
    cube.WaitFixToM();
  } else {
    // L0C has one 16-column NZ strip. The full fence also retires the
    // initial lane-1 reads before their L1 storage becomes stage scratch.
    cube.StoreFp32Gm(tmp64Gm, c, 256, 16, 16);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Tmp, tmp64Gm, 256, 16, 16, 256);
    cube.WaitMte2ToMte1();
  }
}

__aicore__ inline void RunPairedSchurDiag(GM_ADDR slotBase, KdaRawCubePipe &cube,
                                          LocalTensor<float> l1Eye, LocalTensor<float> l1Akk,
                                          LocalTensor<float> l1Tmp) {
  GlobalTensor<float> akk0, akk1, tmp;
  akk0.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + CP1_PREP_OFF_AKK), 4096);
  akk1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + CP1_PREP_LANE_BYTES + CP1_PREP_OFF_AKK), 4096);
  tmp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(slotBase + CP1_PREP_OFF_TMP64), 4096);
  cube.CopyGmToL1NzFp32(l1Akk, akk0, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Tmp, akk1, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();
  RunSchurDiagStage<true, false>(cube, l1Eye, l1Akk, l1Tmp, tmp, akk0, akk1);
  for (uint32_t step = 0; step < 2U; ++step) {
    RunSchurDiagStage<false, false>(cube, l1Eye, l1Akk, l1Tmp, tmp, akk0, akk1);
  }
  RunSchurDiagStage<false, true>(cube, l1Eye, l1Akk, l1Tmp, tmp, akk0, akk1);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunPrepareSchurInv64Aic(
    GM_ADDR laneBase, uint32_t C, uint32_t d, bool batchDiag, KdaRawCubePipe &cube,
    LocalTensor<float> &l1Eye, LocalTensor<float> &l1Akk, LocalTensor<float> &l1Vb,
    LocalTensor<float> &l1Kbg, LocalTensor<float> &l1Tmp, LocalTensor<float> &l1Work) {
  GlobalTensor<float> akkGm, vbGm, kbgGm, tmp64Gm, work16Gm;
  akkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_AKK), C * C);
  vbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_VBETA), C * d);
  kbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_KBG), C * d);
  tmp64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_TMP64), C * C);
  work16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + CP1_PREP_OFF_WORK16), 1024);

  cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Vb, vbGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Kbg, kbgGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  if (!batchDiag) {
    for (uint32_t a = 0; a < 4U; ++a) {
      cube.InvertDiag16ToGmFp32(l1Akk, a * 16U, l1Eye, l1Work, work16Gm, akkGm);
    }
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
    cube.WaitMte2ToMte1();
  }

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

  cube.SubMatmul64ToGmFp32(l1Akk, 32, 32, l1Akk, 32, 0, tmp64Gm, 0, 0, 32, 32, 32);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Tmp, tmp64Gm, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();

  cube.SubMatmul64ToGmFp32(l1Tmp, 0, 0, l1Akk, 0, 0, akkGm, 32, 0, 32, 32, 32);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Akk, akkGm, 64, 64, 64, 64);
  cube.WaitMte2ToMte1();
}

__aicore__ inline void RunPrepareWyStoreAic(
    uint64_t hcIdx, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t,
    const KdaFwdBases &fwdBases, KdaRawCubePipe &cube,
    LocalTensor<float> &l1Eye64, LocalTensor<float> &l1Akk, LocalTensor<float> &l1Vb,
    LocalTensor<float> &l1Kbg, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0) {
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  GlobalTensor<float> uGm, wGm;
  uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + hcIdx * C * d, C * d);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);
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
    auto l1Work = cube.L1AtFp32(100 * 1024);  //  4 KB (4x16x16 FP32)
    auto l1Eye64 = cube.L1AtFp32(104 * 1024);  // 16 KB (64x64 FP32)
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    const bool batchDiag = t->cpSize == 1U && t->cpMode < 8U && t->hasVarlen == 0U && fwdBases.directCache;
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
        RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0,
            inPtr + 144ULL * d, inPtr + 240ULL * d, outPtr + 1536ULL, d, 48);
        for (uint32_t a = 0; a < 4U; ++a) {
          const uint64_t dRowOff = a * 48ULL;
          RunIntraRawTileFp32(cube, l1Akk, l1Vb, A, B, C0, inPtr + dRowOff * d, inPtr + (dRowOff + 32ULL) * d,
                              outPtr + 3072ULL + a * 512ULL, d, 16);
        }
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(2U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + slot);
      if (batchDiag) RunPairedSchurDiag(slotBase, cube, l1Eye, l1Akk, l1Tmp);
      for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t h = (pair << 1) + lane;
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        GM_ADDR laneBase = slotBase + lane * CP1_PREP_LANE_BYTES;
        RunPrepareSchurInv64Aic(laneBase, C, d, batchDiag, cube, l1Eye, l1Akk, l1Vb, l1Kbg, l1Tmp, l1Work);
        RunPrepareWyStoreAic(hcIdx, inputList, t, fwdBases, cube, l1Eye64, l1Akk, l1Vb, l1Kbg, A, B, C0);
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
__aicore__ inline void FinishFwdHChunk(
    KdaRawCubePipe &cube, LocalTensor<float> &l1Qg, LocalTensor<float> &l1Aqk, LocalTensor<float> &l1Vn,
    LocalTensor<float> &l1Kg, GlobalTensor<float> &vnGm, GlobalTensor<bfloat16_t> &outGm, GlobalTensor<float> &dsGm,
    uint32_t d, bool reuse, bool updateDs) {
  auto A = cube.L0AFp32();
  auto B = cube.L0BFp32();
  auto C0 = cube.L0C();
  cube.LoadL0A_NoT_Fp32(A, l1Qg, 64, d, 64);
  // l1H is already loaded in L0B (64 KB)!
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();

  cube.WaitMte2ToMte1();
  cube.LoadL0A_NoT_Fp32(A, l1Aqk, 64, 64, 64);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
  if (!reuse) {
    cube.CopyGmToL1NzFp32(l1Vn, vnGm, 64, d, d, 64);
    cube.WaitMte2ToMte1();
  }

  cube.LoadL0B_NoT_Fp32(B, l1Vn, 64, d, 64, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, 64, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreBf16Gm(outGm, C0, 64, d, d);
  cube.WaitFixToM();

  if (updateDs) {
    cube.LoadL0A_Trans_Fp32(A, l1Kg, d, 64, 64, d);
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

__aicore__ inline uint32_t TrainingHeadSegments(const HyperMegaKdaLaunchTilingData *t) {
  if (t->cpSize != 1U || t->cpMode >= 8U || t->saveForBwd == 0U || t->hasVarlen != 0U ||
      t->headDim != 128U || t->chunkSize != 64U || t->seqLocal != 4096U) {
    return 1U;
  }
  return MegaKdaHeadSchedule::Segments(t->numHeads, t->numCubeCores, t->numChunks);
}

__aicore__ inline void RunCp1FusedFwdHAic(uint32_t core, GM_ADDR *inputList,
                                          const HyperMegaKdaLaunchTilingData *t,
                                          uint32_t singleHead = 0xFFFFFFFFU,
                                          bool skipLastDs = false, bool checkPrefix = false) {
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
    cube.Init(208 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1H = cube.L1AtFp32(0);           // 64 KB
    auto l1W = cube.L1AtFp32(64 * 1024);   // 32 KB
    auto l1Qg = cube.L1AtFp32(96 * 1024);  // 32 KB
    auto l1Vn = cube.L1AtFp32(128 * 1024);  // 32 KB
    auto l1Aqk = cube.L1AtFp32(160 * 1024);  // 16 KB
    auto l1Kg = cube.L1AtFp32(176 * 1024);   // 32 KB
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    FwdHLocalCache local{};
    if (checkPrefix) local.Init(inputList, t);
    const uint32_t first = singleHead < H ? singleHead : core;
    const uint32_t parts = singleHead < H ? 1U : TrainingHeadSegments(t);
    const uint32_t end = singleHead < H ? singleHead + 1U : parts * H;
    for (uint32_t job = first; job < end; job += numCube) {
      const auto seg = MegaKdaHeadSchedule::Job(job, H, numChunks, parts);
      const uint32_t h = seg.head;
      bool reuse = false;
      for (uint32_t c = seg.begin; c < seg.end; ++c) {
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        GlobalTensor<float> wGm, qgGm, aqkGm, kgGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.qg) + hcIdx * C * d, C * d);
        aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.aqk) + hcIdx * C * C, C * C);
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hcIdx * C * d, C * d);

        if (reuse) {
          // Preserve the O ping-pong handshake but take both operands from
          // the saved recurrence. No W @ H, Vn subtraction or DS is needed.
          local.Bind(hcIdx, hGm, vnGm);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
          CrossCoreSetFlag<0x2, PIPE_FIX>(1);
          cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1H, hGm, d, d, d, d);
          cube.WaitMte2ToMte1();
          cube.CopyGmToL1NzFp32(l1Aqk, aqkGm, 64, 64, 64, 64);
          cube.CopyGmToL1NzFp32(l1Vn, vnGm, 64, d, d, 64);
          cube.LoadL0B_NoT_Fp32(B, l1H, d, d, d, d);
        } else {
          // The first H signal also fences the AIV prepare barrier. Subsequent
          // chunks can stage W and Qg while the vector lanes update H.
          if (c == seg.begin) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
          }
          cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
          cube.WaitMte2ToMte1();
          cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
          if (c != seg.begin) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
          }
          cube.CopyGmToL1NzFp32(l1H, hGm, d, d, d, d);
          cube.WaitMte2ToMte1();

          // Independent L1 slots overlap these transfers with both H products.
          cube.CopyGmToL1NzFp32(l1Aqk, aqkGm, 64, 64, 64, 64);
          cube.CopyGmToL1NzFp32(l1Kg, kgGm, 64, d, d, 64);
          cube.LoadL0B_NoT_Fp32(B, l1H, d, d, d, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, d, d, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(wsGm, C0, 64, d, d);
          cube.WaitFixToM();
          CrossCoreSetFlag<0x2, PIPE_FIX>(1);
        }

        const bool updateDs = !reuse && !(skipLastDs && c + 1U == numChunks);
        FinishFwdHChunk(cube, l1Qg, l1Aqk, l1Vn, l1Kg, vnGm, (c & 1U) ? oGm1 : oGm0, dsGm, d, reuse, updateDs);
        if (checkPrefix && c + 1U == FWDH_REPLAY_CHUNKS) {
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(8);
          PipeBarrier<PIPE_ALL>();
          reuse = FwdHVotesMatch(scBase + CP1_FWD_OFF_VOTES);
          CrossCoreSetFlag<0x2, PIPE_FIX>(9);
        }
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
    // Signal the scratch write on MTE3 before the independent cache copy.
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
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
}

// Each AIV checks its entire half of H before replacing the saved state.
// Integer differences and bitwise OR distinguish signed zeros and subnormals.
// Both lanes rendezvous with Cube before reading the two independent votes.
__aicore__ inline bool FwdHCheckpointAiv(
    GM_ADDR votes, uint32_t sub, GlobalTensor<float> saved, FwdHAivBuffers &b) {
  constexpr uint32_t halfState = INTER_SUMMARY_STATE_TILE / 2U;
  DataCopy(b.b1, saved, halfState);
  PipeBarrier<PIPE_ALL>();
  auto diff = b.b1.ReinterpretCast<int16_t>();
  Sub(diff, diff, b.sUb.ReinterpretCast<int16_t>(), 2U * halfState);
  PipeBarrier<PIPE_V>();
  for (uint32_t step = halfState; step >= 16U; step >>= 1U) {
    Or(diff, diff, diff[step], step);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();
  auto words = b.b1.ReinterpretCast<uint32_t>();
  uint32_t mismatch = 0U;
  for (uint32_t i = 0; i < 8U; ++i) mismatch |= words.GetValue(i);
  MegaKdaZeroTransition::StoreLine(votes, sub, words, mismatch == 0U ? 1U : 0U);
  CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(9);
  PipeBarrier<PIPE_ALL>();
  return FwdHVotesMatch(votes);
}

__aicore__ inline bool UpdateFwdHStateAiv(
    uint32_t h, uint32_t c, uint32_t sRowOff, bool publishRank0State, uint32_t ckptChunkIdx,
    __gm__ float *dsPtr, __gm__ float *hPtr, GM_ADDR *inputList,
    const HyperMegaKdaLaunchTilingData *t, const KdaFwdBases &fwdBases, FwdHAivBuffers &b,
    GM_ADDR votes, uint32_t segmentEnd) {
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
      GlobalTensor<float> hcCacheGm;
      if (t->saveForBwd != 0U) {
        const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, H, d, C);
        hcCacheGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.hChunksOff) +
                ((hcIdx + 1ULL) * d + sRowOff) * d,
            halfD * d);
        if (votes != nullptr && FwdHCheckpointAiv(votes, sRowOff / halfD, hcCacheGm, b)) {
          // H and Vn for the whole suffix now follow the same FP32 recurrence.
          CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
          return true;
        }
      }
      // A migrating head resumes from hcCacheGm after all AIVs finish the wave.
      if (c + 1U < segmentEnd) {
        GlobalTensor<float> hGm;
        hGm.SetGlobalBuffer(hPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
        DataCopy(hGm, b.sUb, halfD * d);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
      }
      if (t->saveForBwd != 0U) {
        DataCopy(hcCacheGm, b.sUb, halfD * d);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
  return false;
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

__aicore__ inline FwdHAivBuffers InitFwdHAivBuffers(
    TPipe &pipe, TBuf<TPosition::VECCALC> &buf, uint32_t d, uint32_t halfC, uint32_t halfD) {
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

  return FwdHAivBuffers{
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
}

__aicore__ inline void ResumeFwdHSegment(const MegaKdaHeadSchedule::Segment &seg, uint32_t sRowOff, __gm__ float *hPtr,
                                         GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t,
                                         FwdHAivBuffers &b) {
  const uint32_t d = t->headDim;
  const uint32_t elems = (d >> 1U) * d;
  const auto layout = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, d, t->chunkSize);
  const uint64_t hc = static_cast<uint64_t>(seg.head) * t->numChunks + seg.begin;
  GlobalTensor<float> saved, scratch;
  saved.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputs[IDX_BWD_CACHE] + layout.hChunksOff) +
                            (hc * d + sRowOff) * d, elems);
  scratch.SetGlobalBuffer(hPtr + sRowOff * d, elems);
  DataCopy(b.sUb, saved, elems);
  PipeBarrier<PIPE_ALL>();
  DataCopy(scratch, b.sUb, elems);
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunCp1FusedFwdHAiv(uint32_t wid, GM_ADDR *inputList,
                                          const HyperMegaKdaLaunchTilingData *t,
                                          bool initFromExcl = false, bool publishRank0State = false,
                                          uint32_t singleHead = 0xFFFFFFFFU,
                                          bool initFromRecvBuf = false,
                                          uint32_t ckptChunkIdx = 0xFFFFFFFFU, bool checkPrefix = false) {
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
    FwdHAivBuffers b = InitFwdHAivBuffers(pipe, buf, d, halfC, halfD);
    LoadFwdHNormWeight(inputList[IDX_ONORMW], d, b.oBf, b.wNormFp);

    const uint32_t vRowOff = sub * halfC;
    const uint32_t sRowOff = sub * halfD;
    const uint32_t first = singleHead < H ? singleHead : core;
    const uint32_t parts = singleHead < H ? 1U : TrainingHeadSegments(t);
    const uint32_t end = singleHead < H ? singleHead + 1U : parts * H;
    for (uint32_t job = first; job < end; job += numCube) {
      const auto seg = MegaKdaHeadSchedule::Job(job, H, numChunks, parts);
      const uint32_t h = seg.head;
      if (parts > 1U && job != first) {
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
      if (seg.begin == 0U) {
        InitFwdHHeadStateAiv(h, sRowOff, initFromRecvBuf, initFromExcl, hPtr, inputList, t, b);
      } else {
        ResumeFwdHSegment(seg, sRowOff, hPtr, inputList, t, b);
      }
      bool reuse = false;
      for (uint32_t c = seg.begin; c < seg.end; ++c) {
        if (reuse) {
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
          CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
        } else {
          const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
          GlobalTensor<float> uGm, wsGm, vnGm;
          uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + (hcIdx * C + vRowOff) * d, halfC * d);
          wsGm.SetGlobalBuffer(wsPtr + vRowOff * d, halfC * d);
          vnGm.SetGlobalBuffer(vnPtr + vRowOff * d, halfC * d);
          DataCopy(b.b1, uGm, halfC * d);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
          DataCopy(b.b2, wsGm, halfC * d);
          PipeBarrier<PIPE_ALL>();
          Sub(b.b1, b.b1, b.b2, halfC * d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(vnGm, b.b1, halfC * d);
          CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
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
        }
        if (c > seg.begin) {
          FlushFwdHRmsNormChunk(h, c - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
        }
        if (reuse) {
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);
          if (c + 1U < numChunks) CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        } else {
          GM_ADDR votes = checkPrefix && c + 1U == FWDH_REPLAY_CHUNKS ? scBase + CP1_FWD_OFF_VOTES : nullptr;
          reuse = UpdateFwdHStateAiv(h, c, sRowOff, publishRank0State, ckptChunkIdx, dsPtr, hPtr,
                                     inputList, t, fwdBases, b, votes, seg.end);
        }
      }
      FlushFwdHRmsNormChunk(h, seg.end - 1U, vRowOff, eps, oPtr0, oPtr1, gOutAll, outAll, inputList, t, b);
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

// Prefix pipeline work is ordered independently for each head. Each
// sender owns a destination half-head and its cache-line-aligned signal.
// Signal offsets use the runtime head count, independently of the number of workers.
constexpr uint32_t PREFIX_WAVE_EVENT_BASE = 256U;

__aicore__ inline uint32_t PrefixWaveSignal(const HyperMegaKdaLaunchTilingData *t,
                                            uint32_t stage, uint32_t h, uint32_t sub) {
  return 16U * (PREFIX_WAVE_EVENT_BASE + 2U * (stage * t->numHeads + h) + sub);
}

__aicore__ inline void WaitPrefixWave(GM_ADDR events, uint32_t signal, int32_t gen) {
  aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(events) + signal, ACLSHMEM_CMP_GE, gen);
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

__aicore__ inline void RunPrefixPipelineAic(
    uint32_t core, bool pairSummary, GM_ADDR *inputs, const HyperMegaKdaLaunchTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t numCube = t->numCubeCores;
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
    const bool checkPrefix = CanReuseFwdHPrefix(t, count);
    if (rank + 1U < cp || checkPrefix) {
      if (count == 2U) {
        RunBatchedInterSummaryAic<true, 2>(base, inputs, t, scratch, numCube, checkPrefix);
      } else {
        ExecuteInterSummaryAic(base, inputs, t);
      }
    }
    for (uint32_t slot = 0; slot < count; ++slot) {
      const uint32_t head = base + slot * numCube;
      RunPrefixWaveTreeAic(head, inputs, t);
      RunCp1FusedFwdHAic(core, inputs, t, head, false, checkPrefix);
    }
  }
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
  const uint32_t stride = pairSummary ? (2U * numCube) : numCube;
  GM_ADDR scratch = inputs[IDX_WORKSPACE] + t->wsSubInOff + core * CP1_PREP_CORE_BYTES;

  for (uint32_t base = core; base < H; base += stride) {
    const uint32_t count = (pairSummary && base + numCube < H) ? 2U : 1U;
    if (rank == 0U) {
      for (uint32_t slot = 0; slot < count; ++slot) {
        const uint32_t head = base + slot * numCube;
        RunCp1FusedFwdHAiv(wid, inputs, t, false, true, head);
        for (uint32_t round = 0; round < t->scanRounds; ++round) {
          SendPrefixWaveHead(head, sub, round, gen, inputs, t);
        }
      }
      continue;
    }
    const bool checkPrefix = CanReuseFwdHPrefix(t, count);
    if (rank + 1U < cp || checkPrefix) {
      if (count == 2U) {
        RunTwoHeadInterSummaryAiv(base, sub, inputs, t, scratch, numCube, checkPrefix);
      } else {
        ExecuteInterSummaryAiv(base, inputs, t);
      }
    }
    if (rank + 1U < cp) {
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
      RunCp1FusedFwdHAiv(wid, inputs, t, true, false, head, false, 0xFFFFFFFFU, checkPrefix);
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
      aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + signal,
                                 ACLSHMEM_CMP_GE, gen);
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
  const bool partialPairWave = cp == 8U && MegaKdaHeadSchedule::PartialPairWave(H, numCube);
  plan.pairSummary = plan.prefixWaves && (partialPairWave || (H >= 2U * numCube && H % (2U * numCube) == 0U));
  plan.stripes = MegaKdaStateStripe::Count(H, cp, 2U * numCube, plan.isPrefix, t->scanRounds, t->eventCounterBytes);
  plan.checkZero = !plan.isPrefix && cp >= 4U && H >= 32U && t->headDim == 128U &&
                   evLines >= MegaKdaZeroTransition::RequiredLines(cp, 2U * numCube, plan.stripes);
  return plan;
}

__aicore__ inline void RunForwardState(uint32_t block, int32_t gen, GM_ADDR *inputList,
                                      const HyperMegaKdaLaunchTilingData *t, const CpFastPlan &plan) {
  const bool distributed = t->cpSize > 1U;
  const bool isStateful = (t->cpMode >= 8U && t->cpMode < 16U);
  const uint32_t stateFlags = isStateful ? (t->cpMode - 8U) : 0U;
  const bool hasHInit = (stateFlags & 1U) != 0U;
  const bool outputHFinal = (stateFlags & 4U) != 0U;
  const uint32_t ckptChunk = isStateful ? t->cpRank : 0xFFFFFFFFU;
  const bool skipLastDs = (!outputHFinal) || (isStateful && ckptChunk + 1U < t->numChunks);
  if ASCEND_IS_AIC {
    if (distributed) {
      RunStatePassingCpAic(block, plan.isPrefix, plan.prefixWaves, plan.pairSummary, plan.checkZero, inputList, t);
    } else {
      RunCp1FusedFwdHAic(block, inputList, t, 0xFFFFFFFFU, skipLastDs);
    }
  } else {
    if (!distributed) {
      RunCp1FusedFwdHAiv(block, inputList, t, false, outputHFinal, 0xFFFFFFFFU, hasHInit, ckptChunk);
    } else if (plan.prefixWaves) {
      RunPrefixPipelineAiv(block, gen, plan.pairSummary, inputList, t);
    } else {
      RunStatePassingPass1Aiv(block, plan.pairSummary, inputList, t);
      if (plan.isPrefix) {
        RunFallbackPrefixExchangeAiv(block, gen, plan.stripes, inputList, t);
      } else {
        RunAllGatherExchangeAiv(block, gen, plan.stripes, plan.checkZero, inputList, t);
      }
      if (t->cpRank >= 1U) RunCp1FusedFwdHAiv(block, inputList, t, true, false);
    }
  }
}

__aicore__ inline void RunForward(uint32_t block, GM_ADDR *inputList, GM_ADDR config,
                                  const HyperMegaKdaLaunchTilingData *t) {
  using MulticoreRuntime::TaskType;
  const bool distributed = t->cpSize > 1U;
  const bool hasConvInit = t->cpMode >= 8U && t->cpMode < 16U && (t->cpMode & 2U) != 0U;
  const CpFastPlan plan = distributed ? BuildCpFastPlan(t) : CpFastPlan{};
  GM_ADDR ev = inputList[IDX_EVENT];
  int32_t gen = 0;
  auto dispatch = [&](TaskType stage, uint32_t) __aicore__ {
    switch (stage) {
      case TaskType::TASK_KDA_HALO:
        if ASCEND_IS_AIV {
          if (block == 0U) gen = RunFastDisseminationBarrier(ev, t, false);
          PipeBarrier<PIPE_ALL>();
          SyncAll();
          if (block != 0U) gen = ReadCurrentReadyGen(ev, t);
          RunCpFastHaloExchange(block, gen, inputList, t);
        }
        break;
      case TaskType::TASK_KDA_CONV:
        if ASCEND_IS_AIV {
          RunCp1ShortConv(block, inputList, t, distributed ? t->cpRank > 0U : hasConvInit);
        }
        break;
      case TaskType::TASK_KDA_PREPARE:
        if ASCEND_IS_AIV {
          RunCp1FusedPrepareAiv(block, inputList, t);
        } else {
          RunCp1FusedPrepareAic(block, inputList, t);
        }
        break;
      case TaskType::TASK_KDA_STATE:
        RunForwardState(block, gen, inputList, t, plan);
        break;
      case TaskType::TASK_KDA_FINISH:
        if ASCEND_IS_AIV {
          PipeBarrier<PIPE_ALL>();
          SyncAll();
          if (block == 0U) RunFastDisseminationBarrier(ev, t, true);
        }
        break;
      default:
        AscendC::Trap();
    }
  };
  const TaskType stages[] = {
      TaskType::TASK_KDA_HALO, TaskType::TASK_KDA_CONV, TaskType::TASK_KDA_PREPARE,
      TaskType::TASK_KDA_STATE, TaskType::TASK_KDA_FINISH};
  const uint32_t skip = distributed ? 0U : 1U;
  const MulticoreRuntime::MixedPipelinePlan expected{
      stages + skip, 5U - 2U * skip, t->numCubeCores};
  MulticoreRuntime::RunMixedPipeline(config, t->runtimeConfigBytes, t->numCubeCores, block, expected, dispatch);
}

}  // namespace MulticoreKda

#endif  // HYPER_MEGA_KDA_CP1_FAST_H

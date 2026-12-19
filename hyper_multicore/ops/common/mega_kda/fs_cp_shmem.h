/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef HYPER_MULTICORE_COMMON_MEGA_KDA_FS_CP_SHMEM_H_
#define HYPER_MULTICORE_COMMON_MEGA_KDA_FS_CP_SHMEM_H_

#include <cstdint>
#include "kernel_operator.h"
#include "data_plane/rma.h"
#include "common/mega_kda/fs_bwd_cache_layout.h"
#include "common/mega_kda/kda_fs_tiling.h"
#include "common/mega_kda/kda_cube_raw.h"

namespace MulticoreKdaFs {

constexpr uint32_t FS_CP_SIG_GEN         = 0U;
constexpr uint32_t FS_CP_SIG_BARRIER_0   = 1U;   // 1..8
constexpr uint32_t FS_CP_SIG_HALO_FWD    = 16U;
constexpr uint32_t FS_CP_SIG_HALO_BWD    = 17U;
constexpr uint32_t FS_CP_SIG_SCAN_0      = 20U;  // legacy slots 20..24
constexpr uint32_t FS_CP_SIG_SCAN_BASE   = 64U;  // per-(round, head, sub) signals

constexpr float FS_CP_LN2 = 0.6931471805599453f;

__aicore__ inline uint32_t CpScanSigSlot(uint32_t H, uint32_t roundIdx, uint32_t h, uint32_t sub) {
  return FS_CP_SIG_SCAN_BASE + (roundIdx * H + h) * 2U + sub;
}

__aicore__ inline uint32_t CpParamArSigSlot(uint32_t H, uint32_t roundIdx, uint32_t wid) {
  const uint32_t base = FS_CP_SIG_SCAN_BASE + (FS_CP_MAX_SCAN_ROUNDS + 1U) * 2U * H;
  return base + roundIdx * static_cast<uint32_t>(FS_MAX_AIV_WORKERS) + wid;
}

#ifndef HMC_RUNTIME_CUBE

__aicore__ inline __gm__ int32_t *CpSigPtr(GM_ADDR commRecv, const FsCpCommLayout &cl, uint32_t slot) {
  return reinterpret_cast<__gm__ int32_t *>(commRecv + cl.recvSigOff) +
         static_cast<uint64_t>(slot) * FS_CP_SIG_STRIDE_INTS;
}

__aicore__ inline int32_t CpIncrementGen(GM_ADDR commRecv, const FsCpCommLayout &cl) {
  using namespace AscendC;
  GlobalTensor<int32_t> g;
  g.SetGlobalBuffer(CpSigPtr(commRecv, cl, FS_CP_SIG_GEN), static_cast<uint32_t>(FS_CP_SIG_STRIDE_INTS));
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[0]);
  const int32_t nextGen = g.GetValue(0) + 1;
  g.SetValue(0, nextGen);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[0]);
  PipeBarrier<PIPE_ALL>();
  return nextGen;
}

__aicore__ inline int32_t CpReadGen(GM_ADDR commRecv, const FsCpCommLayout &cl) {
  using namespace AscendC;
  GlobalTensor<int32_t> g;
  g.SetGlobalBuffer(CpSigPtr(commRecv, cl, FS_CP_SIG_GEN), static_cast<uint32_t>(FS_CP_SIG_STRIDE_INTS));
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[0]);
  return g.GetValue(0);
}

__aicore__ inline void CpDisseminationBarrierAiv0(GM_ADDR commRecv, const FsCpCommLayout &cl,
                                                  uint32_t cpSize, uint32_t cpRank, int32_t gen) {
  namespace tp = hyper_multicore::shmem::data_plane;
  uint32_t r = 0U;
  for (uint32_t dist = 1U; dist < cpSize; dist <<= 1U, ++r) {
    const int32_t peer = static_cast<int32_t>((cpRank + dist) % cpSize);
    __gm__ int32_t *sig = CpSigPtr(commRecv, cl, FS_CP_SIG_BARRIER_0 + r);
    tp::signal_set(sig, gen, peer);
    tp::signal_wait(sig, tp::CompareOp::GreaterEqual, gen);
  }
}

// Parallel 48-AIV forward 3-token causal ShortConv halo exchange (~72 KB total for H=32).
__aicore__ inline void RunFsCpConvHaloFwdAiv(
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR cuSeqlensAddr, GM_ADDR cpConvStateDstAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasInPrefix, uint32_t cpSize, uint32_t cpRank,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (cpSize <= 1U || logicalWorkers == 0U || logicalWorker >= logicalWorkers) {
    return;
  }

  constexpr uint32_t D = 128U;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  if (logicalWorker == 0U) {
    (void)CpIncrementGen(commRecv, cl);
  }

  const uint64_t haloElems = static_cast<uint64_t>(H) * 3ULL * 3ULL * D;
  const uint32_t haloBytes = static_cast<uint32_t>(haloElems * sizeof(bfloat16_t));
  __gm__ bfloat16_t *sendHalo = reinterpret_cast<__gm__ bfloat16_t *>(commSend + cl.sendHaloOff);
  __gm__ bfloat16_t *recvHalo = reinterpret_cast<__gm__ bfloat16_t *>(commRecv + cl.recvHaloOff);
  __gm__ bfloat16_t *dstConv  = reinterpret_cast<__gm__ bfloat16_t *>(cpConvStateDstAddr);

  // Phase 1: Pack sendHalo in parallel across all AIVs (destroy TPipe BEFORE SyncAll/SHMEM!)
  if (cpRank + 1U < cpSize) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 9U * D * sizeof(bfloat16_t));
    auto rowBuf = buf.Get<bfloat16_t>();
    uint32_t lastSegStart = 0U;
    if (isVarLen && cuSeqlensAddr != nullptr && seqNum > 0U) {
      const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr);
      lastSegStart = static_cast<uint32_t>(cu[seqNum - 1U]);
    }
    GM_ADDR srcs[3] = {qInAddr, kInAddr, vInAddr};
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      Duplicate(rowBuf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), 9U * D);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t which = 0U; which < 3U; ++which) {
        __gm__ bfloat16_t *srcBase = reinterpret_cast<__gm__ bfloat16_t *>(srcs[which]);
        for (uint32_t slot = 0U; slot < 3U; ++slot) {
          const int32_t tok = static_cast<int32_t>(S) - 3 + static_cast<int32_t>(slot);
          if (tok >= static_cast<int32_t>(lastSegStart) && tok >= 0) {
            GlobalTensor<bfloat16_t> sGm;
            sGm.SetGlobalBuffer(
                srcBase + (static_cast<uint64_t>(tok) * H + h) * D, D);
            DataCopy(rowBuf[(which * 3U + slot) * D], sGm, D);
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<bfloat16_t> dGm;
      dGm.SetGlobalBuffer(sendHalo + static_cast<uint64_t>(h) * 9ULL * D, 9U * D);
      DataCopy(dGm, rowBuf, 9U * D);
      PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }

  SyncAll();

  // Phase 2: AIV 0 performs single RDMA put_signal + signal_wait (no TPipe active!)
  if (logicalWorker == 0U) {
    const int32_t gen = CpReadGen(commRecv, cl);
    if (cpRank + 1U < cpSize) {
      tp::put_signal(recvHalo, sendHalo, haloBytes,
                     CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_FWD), gen,
                     tp::SignalOp::Set, static_cast<int32_t>(cpRank + 1U));
    }
    if (cpRank > 0U) {
      tp::signal_wait(CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_FWD), tp::CompareOp::GreaterEqual, gen);
    }
  }

  SyncAll();

  // Phase 3: Parallel unpack/zero dstConv across all AIVs
  {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 9U * D * sizeof(bfloat16_t));
    auto rowBuf = buf.Get<bfloat16_t>();
    if (cpRank > 0U && hasInPrefix) {
      for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
        GlobalTensor<bfloat16_t> rGm, cGm;
        rGm.SetGlobalBuffer(recvHalo + static_cast<uint64_t>(h) * 9ULL * D, 9U * D);
        cGm.SetGlobalBuffer(dstConv + static_cast<uint64_t>(h) * 9ULL * D, 9U * D);
        DataCopy(rowBuf, rGm, 9U * D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(cGm, rowBuf, 9U * D);
        PipeBarrier<PIPE_ALL>();
      }
    } else {
      Duplicate(rowBuf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), 9U * D);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
        GlobalTensor<bfloat16_t> cGm;
        cGm.SetGlobalBuffer(dstConv + static_cast<uint64_t>(h) * 9ULL * D, 9U * D);
        DataCopy(cGm, rowBuf, 9U * D);
        PipeBarrier<PIPE_ALL>();
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

// Parallel 48-AIV backward 3-token dz halo exchange + fused 4-round SHMEM butterfly AllReduce
// on all 6 FP32 parameter gradients + final completion barrier.
__aicore__ inline void RunFsCpConvHaloBwdAndParamReduceAiv(
    GM_ADDR dzHaloOutAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR dqInOutAddr, GM_ADDR dkInOutAddr, GM_ADDR dvInOutAddr,
    GM_ADDR dWConvQAddr, GM_ADDR dWConvKAddr, GM_ADDR dWConvVAddr,
    GM_ADDR dALogAddr, GM_ADDR dDtBiasAddr, GM_ADDR dONormWAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasOutSuffix, uint32_t cpSize, uint32_t cpRank,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (cpSize <= 1U || logicalWorkers == 0U || logicalWorker >= logicalWorkers) {
    return;
  }

  constexpr uint32_t D = 128U;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const int32_t gen = CpReadGen(commRecv, cl);

  const uint64_t haloElems = 3ULL * static_cast<uint64_t>(H) * 3ULL * D;
  const uint32_t haloBytes = static_cast<uint32_t>(haloElems * sizeof(float));
  __gm__ float *sendHalo = reinterpret_cast<__gm__ float *>(commSend + cl.sendHaloOff);
  __gm__ float *recvHalo = reinterpret_cast<__gm__ float *>(commRecv + cl.recvHaloOff);

  // --- Phase A: Parallel 48-AIV backward conv halo ---
  if (cpRank > 0U) {
    TPipe pipe1;
    TBuf<TPosition::VECCALC> buf1;
    constexpr uint32_t BLOCK_F = 3U * D;  // 384 floats per (which, h)
    pipe1.InitBuffer(buf1, BLOCK_F * sizeof(float));
    auto copyBuf = buf1.Get<float>();
    __gm__ float *srcDz = reinterpret_cast<__gm__ float *>(dzHaloOutAddr);
    const uint32_t totalItems = 3U * H;
    for (uint32_t idx = logicalWorker; idx < totalItems; idx += logicalWorkers) {
      const uint64_t off = static_cast<uint64_t>(idx) * BLOCK_F;
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(srcDz + off, BLOCK_F);
      dGm.SetGlobalBuffer(sendHalo + off, BLOCK_F);
      DataCopy(copyBuf, sGm, BLOCK_F);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, copyBuf, BLOCK_F);
      PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
    pipe1.Destroy();
  }

  SyncAll();

  if (logicalWorker == 0U) {
    if (cpRank > 0U) {
      tp::put_signal(recvHalo, sendHalo, haloBytes,
                     CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_BWD), gen,
                     tp::SignalOp::Set, static_cast<int32_t>(cpRank - 1U));
    }
    if (cpRank + 1U < cpSize) {
      tp::signal_wait(CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_BWD), tp::CompareOp::GreaterEqual, gen);
    }
  }

  SyncAll();

  if (cpRank + 1U < cpSize && hasOutSuffix) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uWrawBf  = 0U;
    const uint32_t uWrawFp  = 1024U;
    const uint32_t uWTapFp  = 3072U;
    const uint32_t uGatherO = 5120U;
    const uint32_t uDzNext  = 5632U;
    const uint32_t uDxBf    = 7168U;
    const uint32_t uDxFp    = 8192U;
    const uint32_t uTmp     = 9728U;
    pipe.InitBuffer(buf, 12288U);

    auto wRawBf   = buf.GetWithOffset<bfloat16_t>(512U, uWrawBf);
    auto wRawFp   = buf.GetWithOffset<float>(512U, uWrawFp);
    auto wTapFp   = buf.GetWithOffset<float>(512U, uWTapFp);
    auto gatherOf = buf.GetWithOffset<uint32_t>(128U, uGatherO);
    auto dzNext   = buf.GetWithOffset<float>(3U * D, uDzNext);
    auto dxBf     = buf.GetWithOffset<bfloat16_t>(3U * D, uDxBf);
    auto dxFp     = buf.GetWithOffset<float>(3U * D, uDxFp);
    auto tmp      = buf.GetWithOffset<float>(D, uTmp);

    for (uint32_t i = 0U; i < D; ++i) {
      gatherOf.SetValue(i, i * 4U * sizeof(float));
    }
    PipeBarrier<PIPE_ALL>();
    uint32_t lastSegStart = 0U;
    if (isVarLen && cuSeqlensAddr != nullptr && seqNum > 0U) {
      const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(cuSeqlensAddr);
      lastSegStart = static_cast<uint32_t>(cu[seqNum - 1U]);
    }
    GM_ADDR wAddrs[3]  = {wConvQAddr, wConvKAddr, wConvVAddr};
    GM_ADDR dxAddrs[3] = {dqInOutAddr, dkInOutAddr, dvInOutAddr};
    const uint32_t totalItems = 3U * H;
    for (uint32_t idx = logicalWorker; idx < totalItems; idx += logicalWorkers) {
      const uint32_t which = idx / H;
      const uint32_t h = idx % H;
      __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]);
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) + static_cast<uint64_t>(h) * 512ULL, 512U);
      GlobalTensor<float> dzGm;
      dzGm.SetGlobalBuffer(recvHalo + static_cast<uint64_t>(idx) * 3ULL * D, 3U * D);
      DataCopy(wRawBf, wGm, 512U);
      DataCopy(dzNext, dzGm, 3U * D);
      PipeBarrier<PIPE_ALL>();
      Cast(wRawFp, wRawBf, RoundMode::CAST_NONE, 512U);
      PipeBarrier<PIPE_V>();
      for (uint32_t tap = 0U; tap < 4U; ++tap) {
        Gather(wTapFp[tap * D], wRawFp, gatherOf, static_cast<uint32_t>(tap * sizeof(float)), D);
      }
      PipeBarrier<PIPE_V>();

      for (uint32_t s = 0U; s < 3U; ++s) {
        const int32_t tok = static_cast<int32_t>(S) - 3 + static_cast<int32_t>(s);
        if (tok < static_cast<int32_t>(lastSegStart) || tok < 0) continue;
        GlobalTensor<bfloat16_t> xGm;
        xGm.SetGlobalBuffer(dxBase + (static_cast<uint64_t>(tok) * H + h) * D, D);
        DataCopy(dxBf, xGm, D);
        PipeBarrier<PIPE_ALL>();
        Cast(dxFp, dxBf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        for (uint32_t k = 0U; k <= s; ++k) {
          const uint32_t tap = s - k;
          Mul(tmp, wTapFp[tap * D], dzNext[k * D], D);
          PipeBarrier<PIPE_V>();
          Add(dxFp, dxFp, tmp, D);
          PipeBarrier<PIPE_V>();
        }
        Cast(dxBf, dxFp, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(xGm, dxBf, D);
        PipeBarrier<PIPE_ALL>();
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }

  // --- Phase B: Parallel 48-AIV butterfly SHMEM AllReduce of all 6 FP32 param grads ---
  // Layout inside sendParamOff (all offsets multiples of 8 floats):
  //   [0]: d_wcq (H*512) | [1]: d_wck (H*512) | [2]: d_wcv (H*512)
  //   [3]: d_dt_bias (H*128) | [4]: d_o_norm_w (128) | [5]: d_a_log (H, padded to multiple of 8)
  const uint32_t nConv = H * 512U;
  const uint32_t nDt   = H * 128U;
  const uint32_t nNorm = 128U;
  const uint32_t offWcq  = 0U;
  const uint32_t offWck  = offWcq + nConv;
  const uint32_t offWcv  = offWck + nConv;
  const uint32_t offDt   = offWcv + nConv;
  const uint32_t offNorm = offDt + nDt;
  const uint32_t offALog = offNorm + nNorm;
  const uint32_t totalFloats = static_cast<uint32_t>(cl.paramFloats);

  __gm__ float *pSend = reinterpret_cast<__gm__ float *>(commSend + cl.sendParamOff);
  __gm__ float *dWcq  = reinterpret_cast<__gm__ float *>(dWConvQAddr);
  __gm__ float *dWck  = reinterpret_cast<__gm__ float *>(dWConvKAddr);
  __gm__ float *dWcv  = reinterpret_cast<__gm__ float *>(dWConvVAddr);
  __gm__ float *dALog = reinterpret_cast<__gm__ float *>(dALogAddr);
  __gm__ float *dDt   = reinterpret_cast<__gm__ float *>(dDtBiasAddr);
  __gm__ float *dNorm = reinterpret_cast<__gm__ float *>(dONormWAddr);

  // Pack all 6 param grads into pSend in parallel across all AIVs (512-float chunks)
  {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 512U * sizeof(float));
    auto tmp = buf.Get<float>();
    // 3 conv weights: 3*H chunks of 512 floats
    __gm__ float *convSrcs[3] = {dWcq, dWck, dWcv};
    const uint32_t convOffs[3] = {offWcq, offWck, offWcv};
    for (uint32_t idx = logicalWorker; idx < 3U * H; idx += logicalWorkers) {
      const uint32_t w = idx / H;
      const uint32_t h = idx % H;
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(convSrcs[w] + static_cast<uint64_t>(h) * 512ULL, 512U);
      dGm.SetGlobalBuffer(pSend + convOffs[w] + static_cast<uint64_t>(h) * 512ULL, 512U);
      DataCopy(tmp, sGm, 512U);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, tmp, 512U);
      PipeBarrier<PIPE_ALL>();
    }
    // d_dt_bias: H chunks of 128 floats
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(dDt + static_cast<uint64_t>(h) * 128ULL, 128U);
      dGm.SetGlobalBuffer(pSend + offDt + static_cast<uint64_t>(h) * 128ULL, 128U);
      DataCopy(tmp, sGm, 128U);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, tmp, 128U);
      PipeBarrier<PIPE_ALL>();
    }
    if (logicalWorker == 0U) {
      GlobalTensor<float> nSrc, nDst;
      nSrc.SetGlobalBuffer(dNorm, nNorm);
      nDst.SetGlobalBuffer(pSend + offNorm, nNorm);
      DataCopy(tmp, nSrc, nNorm);
      PipeBarrier<PIPE_ALL>();
      DataCopy(nDst, tmp, nNorm);
      PipeBarrier<PIPE_ALL>();
      // d_a_log (pad to multiple of 8 floats into pSend)
      const uint32_t nAPad = (H + 7U) & ~7U;
      if ((H & 7U) == 0U) {
        GlobalTensor<float> aSrc, aDst;
        aSrc.SetGlobalBuffer(dALog, H);
        aDst.SetGlobalBuffer(pSend + offALog, H);
        DataCopy(tmp, aSrc, H);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aDst, tmp, H);
      } else {
        Duplicate(tmp, 0.0f, nAPad);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> aSrc, aDst;
        aSrc.SetGlobalBuffer(dALog, H);
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(aSrc);
        for (uint32_t i = 0U; i < H; ++i) tmp.SetValue(i, aSrc.GetValue(i));
        PipeBarrier<PIPE_ALL>();
        aDst.SetGlobalBuffer(pSend + offALog, nAPad);
        DataCopy(aDst, tmp, nAPad);
      }
      PipeBarrier<PIPE_ALL>();
      const uint32_t tailOff = offALog + nAPad;
      if (tailOff < totalFloats) {
        const uint32_t tailCnt = totalFloats - tailOff;
        Duplicate(tmp, 0.0f, tailCnt);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> tDst;
        tDst.SetGlobalBuffer(pSend + tailOff, tailCnt);
        DataCopy(tDst, tmp, tailCnt);
        PipeBarrier<PIPE_ALL>();
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }

  SyncAll();

  // Recursive-doubling butterfly AllReduce: each AIV owns a disjoint 32B-aligned slice across all rounds!
  const uint32_t sliceFloats = (((totalFloats + logicalWorkers - 1U) / logicalWorkers) + 7U) & ~7U;
  const uint32_t myStart = logicalWorker * sliceFloats;
  const uint32_t myCnt = (myStart < totalFloats)
      ? ((totalFloats - myStart < sliceFloats) ? (totalFloats - myStart) : sliceFloats)
      : 0U;

  if (myCnt > 0U) {
    uint32_t r = 0U;
    for (uint32_t dist = 1U; dist < cpSize; dist <<= 1U, ++r) {
      const int32_t peer = static_cast<int32_t>(cpRank ^ dist);
      __gm__ float *pRecvR = reinterpret_cast<__gm__ float *>(
          commRecv + cl.recvParamOff + static_cast<uint64_t>(r) * cl.paramBufBytes);
      __gm__ int32_t *sig = CpSigPtr(commRecv, cl, CpParamArSigSlot(H, r, logicalWorker));
      tp::put_signal(pRecvR + myStart, pSend + myStart, myCnt * sizeof(float),
                     sig, gen, tp::SignalOp::Set, peer);
      tp::signal_wait(sig, tp::CompareOp::GreaterEqual, gen);
      {
        TPipe pipe;
        TBuf<TPosition::VECCALC> buf;
        const uint32_t tileF = (myCnt < 2048U) ? myCnt : 2048U;
        pipe.InitBuffer(buf, 2U * tileF * sizeof(float));
        auto a = buf.GetWithOffset<float>(tileF, 0U);
        auto b = buf.GetWithOffset<float>(tileF, tileF * sizeof(float));
        for (uint32_t o = 0U; o < myCnt; o += tileF) {
          const uint32_t c = (myCnt - o < tileF) ? (myCnt - o) : tileF;
          GlobalTensor<float> sGm, rGm;
          sGm.SetGlobalBuffer(pSend + myStart + o, c);
          rGm.SetGlobalBuffer(pRecvR + myStart + o, c);
          DataCopy(a, sGm, c);
          DataCopy(b, rGm, c);
          PipeBarrier<PIPE_ALL>();
          Add(a, a, b, c);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sGm, a, c);
          PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
      }
    }
  }

  SyncAll();

  // Unpack reduced pSend -> 6 param grads in parallel across all AIVs
  {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 512U * sizeof(float));
    auto tmp = buf.Get<float>();
    __gm__ float *convDsts[3] = {dWcq, dWck, dWcv};
    const uint32_t convOffs[3] = {offWcq, offWck, offWcv};
    for (uint32_t idx = logicalWorker; idx < 3U * H; idx += logicalWorkers) {
      const uint32_t w = idx / H;
      const uint32_t h = idx % H;
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(pSend + convOffs[w] + static_cast<uint64_t>(h) * 512ULL, 512U);
      dGm.SetGlobalBuffer(convDsts[w] + static_cast<uint64_t>(h) * 512ULL, 512U);
      DataCopy(tmp, sGm, 512U);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, tmp, 512U);
      PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(pSend + offDt + static_cast<uint64_t>(h) * 128ULL, 128U);
      dGm.SetGlobalBuffer(dDt + static_cast<uint64_t>(h) * 128ULL, 128U);
      DataCopy(tmp, sGm, 128U);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, tmp, 128U);
      PipeBarrier<PIPE_ALL>();
    }
    if (logicalWorker == 0U) {
      GlobalTensor<float> nSrc, nDst;
      nSrc.SetGlobalBuffer(pSend + offNorm, nNorm);
      nDst.SetGlobalBuffer(dNorm, nNorm);
      DataCopy(tmp, nSrc, nNorm);
      PipeBarrier<PIPE_ALL>();
      DataCopy(nDst, tmp, nNorm);
      PipeBarrier<PIPE_ALL>();
      if ((H & 7U) == 0U) {
        GlobalTensor<float> aSrc, aDst;
        aSrc.SetGlobalBuffer(pSend + offALog, H);
        aDst.SetGlobalBuffer(dALog, H);
        DataCopy(tmp, aSrc, H);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aDst, tmp, H);
      } else {
        const uint32_t nAPad = (H + 7U) & ~7U;
        GlobalTensor<float> aSrc, aDst;
        aSrc.SetGlobalBuffer(pSend + offALog, nAPad);
        aDst.SetGlobalBuffer(dALog, H);
        DataCopy(tmp, aSrc, nAPad);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < H; ++i) aDst.SetValue(i, tmp.GetValue(i));
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(aDst);
      }
      PipeBarrier<PIPE_ALL>();
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }

  SyncAll();

  // --- Phase C: Final SHMEM completion barrier across all CP ranks before exit ---
  if (logicalWorker == 0U) {
    CpDisseminationBarrierAiv0(commRecv, cl, cpSize, cpRank, gen);
  }
}

#endif  // !HMC_RUNTIME_CUBE

// Fast AIV-only zero-transition helper (used when zeroTransition == true: rank 0 or varlen resets).
__aicore__ inline void RunFsCpZeroTransitionMix(
    GM_ADDR cpFinalStateAddr, GM_ADDR cpTransMSaveAddr,
    GM_ADDR commSend,
    uint32_t H, uint32_t seqNum, bool hasOutSuffix,
    uint32_t logicalCore, uint32_t logicalCount) {
  using namespace AscendC;
  if ASCEND_IS_AIV {
    constexpr uint32_t D = 128U;
    constexpr uint32_t MAT = D * D;
    constexpr uint32_t TILE = 4096U;
    const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
    __gm__ float *sendM = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
    __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
    __gm__ float *finalSt = reinterpret_cast<__gm__ float *>(cpFinalStateAddr) +
                            static_cast<uint64_t>(seqNum - 1U) * H * MAT;
    __gm__ float *saveM = (cpTransMSaveAddr != nullptr) ? reinterpret_cast<__gm__ float *>(cpTransMSaveAddr) : nullptr;

    const uint32_t sub = GetSubBlockIdx();
    const uint32_t worker = logicalCore * 2U + sub;
    const uint32_t workers = logicalCount * 2U;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, TILE * sizeof(float));
    auto tmp = buf.Get<float>();
    for (uint32_t h = worker; h < H; h += workers) {
      const uint64_t hOff = static_cast<uint64_t>(h) * MAT;
      Duplicate(tmp, 0.0f, TILE);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t o = 0U; o < MAT; o += TILE) {
        GlobalTensor<float> mGm;
        mGm.SetGlobalBuffer(sendM + hOff + o, TILE);
        DataCopy(mGm, tmp, TILE);
        if (saveM != nullptr) {
          GlobalTensor<float> smGm;
          smGm.SetGlobalBuffer(saveM + hOff + o, TILE);
          DataCopy(smGm, tmp, TILE);
        }
        if (!hasOutSuffix) {
          GlobalTensor<float> bGm;
          bGm.SetGlobalBuffer(sendB + hOff + o, TILE);
          DataCopy(bGm, tmp, TILE);
        }
      }
      PipeBarrier<PIPE_ALL>();
      if (hasOutSuffix) {
        for (uint32_t o = 0U; o < MAT; o += TILE) {
          GlobalTensor<float> srcGm, dstGm;
          srcGm.SetGlobalBuffer(finalSt + hOff + o, TILE);
          dstGm.SetGlobalBuffer(sendB + hOff + o, TILE);
          DataCopy(tmp, srcGm, TILE);
          PipeBarrier<PIPE_ALL>();
          DataCopy(dstGm, tmp, TILE);
          PipeBarrier<PIPE_ALL>();
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

// Helper: execute one summary job (head h, columns [colOff .. colOff+N-1], N in {64, 128})
// computing BOTH B_r[:, colOff..colOff+N-1] and M_r[:, colOff..colOff+N-1] using BF16 Cube Mmad
// (FP32 accumulation, FP32 UB-resident B & M, direct GM BF16 reads of w/kg on full 64-row chunks)
// and C/V overlapped (wB || (wM + dM)).
__aicore__ inline void RunSummaryJobAic(
    MulticoreKda::KdaRawCubePipe &cube,
    __gm__ bfloat16_t *wBase, __gm__ bfloat16_t *kgBase,
    GM_ADDR myScratch, uint32_t S, uint32_t totalChunks, uint32_t h, uint32_t N) {
  if ASCEND_IS_AIC {
    using namespace AscendC;
    constexpr uint32_t D = 128U;
    constexpr uint32_t CHUNK = 64U;
    __gm__ bfloat16_t *sW   = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 0ULL);
    __gm__ bfloat16_t *sKg  = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 16384ULL);
    __gm__ float      *sWB  = reinterpret_cast<__gm__ float      *>(myScratch + 32768ULL);
    __gm__ bfloat16_t *sWM  = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 65536ULL);
    __gm__ bfloat16_t *sVB  = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 81920ULL);
    __gm__ float      *sDB  = reinterpret_cast<__gm__ float      *>(myScratch + 98304ULL);
    __gm__ float      *sDM  = reinterpret_cast<__gm__ float      *>(myScratch + 163840ULL);
    __gm__ bfloat16_t *sBBf = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 229376ULL);
    __gm__ bfloat16_t *sMBf = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 262144ULL);

    auto l1W  = cube.L1AtBf16(0U);
    auto l1B  = cube.L1AtBf16(16U * 1024U);
    auto l1M  = cube.L1AtBf16(48U * 1024U);
    auto l1Kg = cube.L1AtBf16(80U * 1024U);
    auto A = cube.L0ABf16();
    auto B = cube.L0BBf16();
    auto C0 = cube.L0C();

    GlobalTensor<float> wBGm, dBGm, dMGm;
    GlobalTensor<bfloat16_t> wMGm, vBGm, bBfGm, mBfGm;
    wBGm.SetGlobalBuffer(sWB, CHUNK * N);
    wMGm.SetGlobalBuffer(sWM, CHUNK * N);
    vBGm.SetGlobalBuffer(sVB, CHUNK * N);
    dBGm.SetGlobalBuffer(sDB, D * N);
    dMGm.SetGlobalBuffer(sDM, D * N);
    bBfGm.SetGlobalBuffer(sBBf, D * N);
    mBfGm.SetGlobalBuffer(sMBf, D * N);

    for (uint32_t c = 0U; c < totalChunks; ++c) {
      const uint32_t tokStart = c * CHUNK;
      const bool isFullChunk = (S - tokStart) >= CHUNK;
      GlobalTensor<bfloat16_t> wSrcGm, kgSrcGm;
      if (isFullChunk) {
        wSrcGm.SetGlobalBuffer(wBase + (static_cast<uint64_t>(h) * S + tokStart) * D, CHUNK * D);
        kgSrcGm.SetGlobalBuffer(kgBase + (static_cast<uint64_t>(h) * S + tokStart) * D, CHUNK * D);
      } else {
        wSrcGm.SetGlobalBuffer(sW, CHUNK * D);
        kgSrcGm.SetGlobalBuffer(sKg, CHUNK * D);
      }

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
      cube.CopyGmToL1NzBf16(l1W, wSrcGm, CHUNK, D, D, CHUNK);
      cube.CopyGmToL1NzBf16(l1B, bBfGm, D, N, N, D);
      cube.CopyGmToL1NzBf16(l1M, mBfGm, D, N, N, D);
      cube.CopyGmToL1NzBf16(l1Kg, kgSrcGm, CHUNK, D, D, CHUNK);
      cube.WaitMte2ToMte1();

      // 1) wB = w @ B (BF16 -> FP32 GM) -> signal AIV immediately so vB = u - wB overlaps with wM + dM!
      cube.LoadL0A_NoT_Bf16(A, l1W, CHUNK, D, CHUNK);
      cube.LoadL0B_NoT_Bf16(B, l1B, D, N, D);
      cube.WaitMte1ToM();
      cube.RunMmadBf16(C0, A, B, CHUNK, N, D, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(wBGm, C0, CHUNK, N, N);
      cube.WaitFixToM();
      CrossCoreSetFlag<0x2, PIPE_FIX>(1);

      // 2) wM = w @ M (BF16 -> BF16 GM; A = w still in L0A!)
      cube.LoadL0B_NoT_Bf16(B, l1M, D, N, D);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadBf16(C0, A, B, CHUNK, N, D, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreBf16Gm(wMGm, C0, CHUNK, N, N);
      cube.WaitFixToM();
      PipeBarrier<PIPE_ALL>();

      // 3) dM = kg^T @ wM (BF16 -> FP32 GM; l1Kg already prefetched in L1!)
      cube.CopyGmToL1NzBf16(l1M, wMGm, CHUNK, N, N, CHUNK);
      cube.WaitMte2ToMte1();
      cube.LoadL0A_Trans_Bf16(A, l1Kg, D, CHUNK, CHUNK);
      cube.LoadL0B_NoT_Bf16(B, l1M, CHUNK, N, CHUNK);
      cube.WaitMte1ToM();
      cube.RunMmadBf16(C0, A, B, D, N, CHUNK, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(dMGm, C0, D, N, N);
      cube.WaitFixToM();

      // 4) dB = kg^T @ vB (BF16 -> FP32 GM; A = kg^T still resident in L0A!)
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
      cube.CopyGmToL1NzBf16(l1B, vBGm, CHUNK, N, N, CHUNK);
      cube.WaitMte2ToMte1();
      cube.LoadL0B_NoT_Bf16(B, l1B, CHUNK, N, CHUNK);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadBf16(C0, A, B, D, N, CHUNK, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(dBGm, C0, D, N, N);
      cube.WaitFixToM();
      CrossCoreSetFlag<0x2, PIPE_FIX>(3);
    }
  }
}

#ifndef HMC_RUNTIME_CUBE
__aicore__ inline void RunSummaryJobAiv(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &buf,
    __gm__ bfloat16_t *wBase, __gm__ bfloat16_t *kgBase,
    __gm__ bfloat16_t *uBase, __gm__ float *gkBase,
    __gm__ float *sendM, __gm__ float *sendB, __gm__ float *saveM,
    GM_ADDR myScratch,
    uint32_t S, uint32_t totalChunks, uint32_t h, uint32_t colOff, uint32_t N, uint32_t sub) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t CHUNK = 64U;
  constexpr uint32_t MAT = D * D;
  const uint32_t halfElems = 64U * N;

  __gm__ bfloat16_t *sW    = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 0ULL);
  __gm__ bfloat16_t *sKg   = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 16384ULL);
  __gm__ float      *sWB   = reinterpret_cast<__gm__ float      *>(myScratch + 32768ULL);
  __gm__ bfloat16_t *sVB   = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 81920ULL);
  __gm__ float      *sDB   = reinterpret_cast<__gm__ float      *>(myScratch + 98304ULL);
  __gm__ float      *sDM   = reinterpret_cast<__gm__ float      *>(myScratch + 163840ULL);
  __gm__ bfloat16_t *sBBf  = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 229376ULL);
  __gm__ bfloat16_t *sMBf  = reinterpret_cast<__gm__ bfloat16_t *>(myScratch + 262144ULL);
  __gm__ float      *sExpG = reinterpret_cast<__gm__ float      *>(myScratch + 294912ULL);

  auto uB    = buf.GetWithOffset<float>(64U * D, 0U);
  auto uM    = buf.GetWithOffset<float>(64U * D, 32768U);
  auto uT1   = buf.GetWithOffset<float>(64U * D, 65536U);
  auto uT2   = buf.GetWithOffset<float>(32U * D, 98304U);
  auto uBf   = buf.GetWithOffset<bfloat16_t>(64U * D, 114688U);
  auto uExpG = buf.GetWithOffset<float>(D, 131072U);
  auto uBrcb = buf.GetWithOffset<float>(64U * 8U, 131584U);

  // Init UB-resident FP32 B = 0 and M = I[:, colOff..colOff+N-1] and publish BF16 copies to sBBf/sMBf
  Duplicate(uB, 0.0f, halfElems);
  Duplicate(uM, 0.0f, halfElems);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t r = 0U; r < 64U; ++r) {
    const uint32_t gr = sub * 64U + r;
    if (gr >= colOff && gr < colOff + N) {
      uM.SetValue(r * N + (gr - colOff), 1.0f);
    }
  }
  PipeBarrier<PIPE_ALL>();
  {
    GlobalTensor<bfloat16_t> bBfGm, mBfGm;
    bBfGm.SetGlobalBuffer(sBBf + sub * halfElems, halfElems);
    mBfGm.SetGlobalBuffer(sMBf + sub * halfElems, halfElems);
    Cast(uBf, uB, RoundMode::CAST_RINT, halfElems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(bBfGm, uBf, halfElems);
    PipeBarrier<PIPE_ALL>();
    Cast(uBf, uM, RoundMode::CAST_RINT, halfElems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(mBfGm, uBf, halfElems);
    PipeBarrier<PIPE_ALL>();
  }

  for (uint32_t c = 0U; c < totalChunks; ++c) {
    const uint32_t tokStart = c * CHUNK;
    const uint32_t validRows = (S - tokStart < CHUNK) ? (S - tokStart) : CHUNK;
    const uint32_t myRowStart = sub * 32U;
    const uint32_t myValid = (validRows > myRowStart)
        ? ((validRows - myRowStart < 32U) ? (validRows - myRowStart) : 32U)
        : 0U;

    // 1) Zero-pad w, kg in BF16 ONLY on partial tail chunks; full 64-row chunks are read directly by AIC!
    if (validRows < CHUNK) {
      GlobalTensor<bfloat16_t> swGm, skgGm;
      swGm.SetGlobalBuffer(sW + myRowStart * D, 32U * D);
      skgGm.SetGlobalBuffer(sKg + myRowStart * D, 32U * D);
      if (myValid > 0U) {
        GlobalTensor<bfloat16_t> wg;
        wg.SetGlobalBuffer(wBase + (static_cast<uint64_t>(h) * S + tokStart + myRowStart) * D, myValid * D);
        DataCopy(uBf, wg, myValid * D);
        PipeBarrier<PIPE_ALL>();
      }
      if (myValid < 32U) {
        auto uBfU16 = uBf.ReinterpretCast<uint16_t>();
        Duplicate(uBfU16[myValid * D], static_cast<uint16_t>(0U), (32U - myValid) * D);
        PipeBarrier<PIPE_ALL>();
      }
      DataCopy(swGm, uBf, 32U * D);
      PipeBarrier<PIPE_ALL>();
      if (myValid > 0U) {
        GlobalTensor<bfloat16_t> kgg;
        kgg.SetGlobalBuffer(kgBase + (static_cast<uint64_t>(h) * S + tokStart + myRowStart) * D, myValid * D);
        DataCopy(uBf, kgg, myValid * D);
        PipeBarrier<PIPE_ALL>();
      }
      if (myValid < 32U) {
        auto uBfU16 = uBf.ReinterpretCast<uint16_t>();
        Duplicate(uBfU16[myValid * D], static_cast<uint16_t>(0U), (32U - myValid) * D);
        PipeBarrier<PIPE_ALL>();
      }
      DataCopy(skgGm, uBf, 32U * D);
      PipeBarrier<PIPE_ALL>();
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

    // Overlap expG computation with AIC CopyGmToL1 + wB = w @ B!
    if (sub == 0U) {
      GlobalTensor<float> gkGm, egGm;
      gkGm.SetGlobalBuffer(gkBase + (static_cast<uint64_t>(h) * S + tokStart + validRows - 1U) * D, D);
      egGm.SetGlobalBuffer(sExpG, D);
      DataCopy(uExpG, gkGm, D);
      PipeBarrier<PIPE_ALL>();
      Muls(uExpG, uExpG, FS_CP_LN2, D);
      PipeBarrier<PIPE_V>();
      Exp(uExpG, uExpG, D);
      PipeBarrier<PIPE_ALL>();
      DataCopy(egGm, uExpG, D);
      PipeBarrier<PIPE_ALL>();
    }

    // 2) Wait for wB = w @ B, compute vB = bf16(u - wB) (overlapped with AIC wM + dM!)
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
    if (myValid > 0U) {
      GlobalTensor<bfloat16_t> ug;
      ug.SetGlobalBuffer(
          uBase + (static_cast<uint64_t>(h) * S + tokStart + myRowStart) * D + colOff,
          (myValid - 1U) * D + N);
      if (N == D) {
        DataCopy(uBf, ug, myValid * D);
      } else {
        DataCopyParams dp{static_cast<uint16_t>(myValid),
                          static_cast<uint16_t>(N * sizeof(bfloat16_t) / 32U),
                          static_cast<uint16_t>((D - N) * sizeof(bfloat16_t) / 32U), 0};
        DataCopy(uBf, ug, dp);
      }
      PipeBarrier<PIPE_ALL>();
      Cast(uT1, uBf, RoundMode::CAST_NONE, myValid * N);
      PipeBarrier<PIPE_V>();
    }
    if (myValid < 32U) {
      Duplicate(uT1[myValid * N], 0.0f, (32U - myValid) * N);
      PipeBarrier<PIPE_V>();
    }
    {
      GlobalTensor<float> wbGm;
      GlobalTensor<bfloat16_t> vbGm;
      wbGm.SetGlobalBuffer(sWB + myRowStart * N, 32U * N);
      vbGm.SetGlobalBuffer(sVB + myRowStart * N, 32U * N);
      DataCopy(uT2, wbGm, 32U * N);
      PipeBarrier<PIPE_ALL>();
      Sub(uT1, uT1, uT2, 32U * N);
      if (myValid < 32U) {
        PipeBarrier<PIPE_V>();
        Duplicate(uT1[myValid * N], 0.0f, (32U - myValid) * N);
      }
      PipeBarrier<PIPE_V>();
      Cast(uBf, uT1, RoundMode::CAST_RINT, 32U * N);
      PipeBarrier<PIPE_ALL>();
      DataCopy(vbGm, uBf, 32U * N);
      PipeBarrier<PIPE_ALL>();
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(2);

    // 3) Wait for dM and dB, update UB-resident FP32 uB & uM in-place, and write BF16 sBBf/sMBf!
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);
    {
      GlobalTensor<float> egGm, dbGm, dmGm;
      egGm.SetGlobalBuffer(sExpG, D);
      dbGm.SetGlobalBuffer(sDB + sub * halfElems, halfElems);
      dmGm.SetGlobalBuffer(sDM + sub * halfElems, halfElems);
      DataCopy(uExpG, egGm, D);
      DataCopy(uT1, dbGm, halfElems);
      PipeBarrier<PIPE_ALL>();

      Brcb(uBrcb, uExpG[sub * 64U], 8U, {1, 8});
      PipeBarrier<PIPE_V>();
      if (N == D) {
        BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
        Mul(uB, uB, uBrcb, 64, 64, scaleP);
        Mul(uB[64], uB[64], uBrcb, 64, 64, scaleP);
        PipeBarrier<PIPE_V>();
        Add(uB, uB, uT1, halfElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(uT1, dmGm, halfElems);
        PipeBarrier<PIPE_ALL>();
        Mul(uM, uM, uBrcb, 64, 64, scaleP);
        Mul(uM[64], uM[64], uBrcb, 64, 64, scaleP);
        PipeBarrier<PIPE_V>();
        Sub(uM, uM, uT1, halfElems);
      } else {
        BinaryRepeatParams scaleP{1, 1, 0, 8, 8, 1};
        Mul(uB, uB, uBrcb, 64, 64, scaleP);
        PipeBarrier<PIPE_V>();
        Add(uB, uB, uT1, halfElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(uT1, dmGm, halfElems);
        PipeBarrier<PIPE_ALL>();
        Mul(uM, uM, uBrcb, 64, 64, scaleP);
        PipeBarrier<PIPE_V>();
        Sub(uM, uM, uT1, halfElems);
      }
      PipeBarrier<PIPE_ALL>();

      if (c + 1U < totalChunks) {
        GlobalTensor<bfloat16_t> bBfGm, mBfGm;
        bBfGm.SetGlobalBuffer(sBBf + sub * halfElems, halfElems);
        mBfGm.SetGlobalBuffer(sMBf + sub * halfElems, halfElems);
        Cast(uBf, uB, RoundMode::CAST_RINT, halfElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(bBfGm, uBf, halfElems);
        PipeBarrier<PIPE_ALL>();
        Cast(uBf, uM, RoundMode::CAST_RINT, halfElems);
        PipeBarrier<PIPE_ALL>();
        DataCopy(mBfGm, uBf, halfElems);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  // Write final FP32 B -> sendB[h] and M -> sendM[h] (and saveM[h]) ONCE!
  const uint64_t hOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(sub * 64U) * D + colOff;
  if (N == D) {
    GlobalTensor<float> sbGm, smGm;
    sbGm.SetGlobalBuffer(sendB + hOff, halfElems);
    smGm.SetGlobalBuffer(sendM + hOff, halfElems);
    DataCopy(sbGm, uB, halfElems);
    DataCopy(smGm, uM, halfElems);
    if (saveM != nullptr) {
      GlobalTensor<float> svGm;
      svGm.SetGlobalBuffer(saveM + hOff, halfElems);
      DataCopy(svGm, uM, halfElems);
    }
  } else {
    DataCopyParams dp{64, static_cast<uint16_t>(N * sizeof(float) / 32U), 0,
                      static_cast<uint16_t>((D - N) * sizeof(float) / 32U)};
    GlobalTensor<float> sbGm, smGm;
    sbGm.SetGlobalBuffer(sendB + hOff, 63U * D + N);
    smGm.SetGlobalBuffer(sendM + hOff, 63U * D + N);
    DataCopy(sbGm, uB, dp);
    DataCopy(smGm, uM, dp);
    if (saveM != nullptr) {
      GlobalTensor<float> svGm;
      svGm.SetGlobalBuffer(saveM + hOff, 63U * D + N);
      DataCopy(svGm, uM, dp);
    }
  }
  PipeBarrier<PIPE_ALL>();
}
#endif  // !HMC_RUNTIME_CUBE

// Fused Forward CP Summary (Pass 1 + Transition) for interior dense ranks (!zeroTransition && seqNum == 1).
// Eliminates FsFwdH_Pass1 completely and balances H=32 across 24 cores via 64-col split-tail (max 1.5 heads/core).
__aicore__ inline void RunFsCpSummaryMix(
    GM_ADDR kgAddr, GM_ADDR wAddr, GM_ADDR uAddr, GM_ADDR gkAddr,
    GM_ADDR cpTransMSaveAddr, GM_ADDR commSend, GM_ADDR coreScratch,
    uint32_t H, uint32_t S, uint32_t totalChunks,
    uint32_t logicalCore, uint32_t logicalCount) {
  using namespace AscendC;
  if (logicalCount == 0U || logicalCore >= logicalCount) return;

  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  GM_ADDR myScratch = coreScratch + static_cast<uint64_t>(logicalCore) * 524288ULL;
  const bool useSplitTail = (H > logicalCount) && (2U * (H - logicalCount) <= logicalCount);
  const uint32_t excess = useSplitTail ? (H - logicalCount) : 0U;
  const uint32_t splitBase = useSplitTail ? (logicalCount - 2U * excess) : 0U;

  if ASCEND_IS_AIC {
    __gm__ bfloat16_t *wBase  = reinterpret_cast<__gm__ bfloat16_t *>(wAddr);
    __gm__ bfloat16_t *kgBase = reinterpret_cast<__gm__ bfloat16_t *>(kgAddr);
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(128U * 1024U, 64U * 1024U, 64U * 1024U, 64U * 1024U);
    if (useSplitTail) {
      RunSummaryJobAic(cube, wBase, kgBase, myScratch, S, totalChunks, logicalCore, 128U);
      if (logicalCore >= splitBase) {
        const uint32_t idx = logicalCore - splitBase;
        const uint32_t tailH = logicalCount + (idx >> 1U);
        RunSummaryJobAic(cube, wBase, kgBase, myScratch, S, totalChunks, tailH, 64U);
      }
    } else {
      for (uint32_t h = logicalCore; h < H; h += logicalCount) {
        RunSummaryJobAic(cube, wBase, kgBase, myScratch, S, totalChunks, h, 128U);
      }
    }
    cube.Destroy();
  }

#ifndef HMC_RUNTIME_CUBE
  if ASCEND_IS_AIV {
    const uint32_t sub = GetSubBlockIdx();
    __gm__ bfloat16_t *wBase  = reinterpret_cast<__gm__ bfloat16_t *>(wAddr);
    __gm__ bfloat16_t *kgBase = reinterpret_cast<__gm__ bfloat16_t *>(kgAddr);
    __gm__ bfloat16_t *uBase  = reinterpret_cast<__gm__ bfloat16_t *>(uAddr);
    __gm__ float      *gkBase = reinterpret_cast<__gm__ float *>(gkAddr);
    __gm__ float      *sendM  = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
    __gm__ float      *sendB  = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
    __gm__ float      *saveM  = (cpTransMSaveAddr != nullptr)
                                    ? reinterpret_cast<__gm__ float *>(cpTransMSaveAddr) : nullptr;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 136U * 1024U);
    if (useSplitTail) {
      RunSummaryJobAiv(buf, wBase, kgBase, uBase, gkBase, sendM, sendB, saveM,
                       myScratch, S, totalChunks, logicalCore, 0U, 128U, sub);
      if (logicalCore >= splitBase) {
        const uint32_t idx = logicalCore - splitBase;
        const uint32_t tailH = logicalCount + (idx >> 1U);
        const uint32_t colOff = (idx & 1U) * 64U;
        RunSummaryJobAiv(buf, wBase, kgBase, uBase, gkBase, sendM, sendB, saveM,
                         myScratch, S, totalChunks, tailH, colOff, 64U, sub);
      }
    } else {
      for (uint32_t h = logicalCore; h < H; h += logicalCount) {
        RunSummaryJobAiv(buf, wBase, kgBase, uBase, gkBase, sendM, sendB, saveM,
                         myScratch, S, totalChunks, h, 0U, 128U, sub);
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
#endif
}

// Single-wave fused CP PrefixSum (Fwd) / SuffixSum (Bwd) + Exclusive Shift (replaces 19 AIMIX waves!).
// Backward eliminates scalar 128x128 transpose via Cube LoadL0A_Trans_Fp32(curM) and swapped recvM @ curM!
__aicore__ inline void RunFsCpScanFusedMix(
    GM_ADDR cpDh0Addr, GM_ADDR cpTransMSavedAddr,
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmp,
    GM_ADDR dstStateOutAddr,
    uint32_t H, uint32_t seqNum,
    bool isBwd, bool hasBoundaryActive, bool hasInPrefix, bool zeroTransition,
    uint32_t cpSize, uint32_t cpRank,
    uint32_t logicalCore, uint32_t logicalCount) {
  using namespace AscendC;
  if (cpSize <= 1U || logicalCount == 0U || logicalCore >= logicalCount) return;

  constexpr uint32_t D = 128U;
  constexpr uint32_t MAT = D * D;
  constexpr uint32_t HALF_MAT = MAT / 2U;        // 8192 floats = 32 KiB
  constexpr uint32_t HALF_BYTES = HALF_MAT * 4U; // 32768 B
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);

  uint32_t numRounds = 0U;
  for (uint32_t d = 1U; d < cpSize; d <<= 1U) ++numRounds;

  // Opt #3: 24-core load balancing via 64-row split-tail when logicalCount < H <= 1.5*logicalCount (e.g. H=32 on 24 cores),
  // combined with round-outer SHMEM put_signal burst pipelining across all heads owned by each core.
  constexpr uint32_t kMaxJobs = 32U;
  uint32_t jobH[kMaxJobs];
  uint8_t jobIsHalf[kMaxJobs];
  uint8_t jobHalfIdx[kMaxJobs];
  uint32_t numJobs = 0U;
  const bool useSplitTail = (H > logicalCount) && (2U * (H - logicalCount) <= logicalCount);
  if (useSplitTail) {
    const uint32_t excess = H - logicalCount;
    const uint32_t splitBase = logicalCount - 2U * excess;
    jobH[numJobs] = logicalCore;
    jobIsHalf[numJobs] = 0U;
    jobHalfIdx[numJobs] = 0U;
    ++numJobs;
    if (logicalCore >= splitBase) {
      const uint32_t idx = logicalCore - splitBase;
      jobH[numJobs] = logicalCount + (idx >> 1U);
      jobIsHalf[numJobs] = 1U;
      jobHalfIdx[numJobs] = static_cast<uint8_t>(idx & 1U);
      ++numJobs;
    }
  } else {
    for (uint32_t h = logicalCore; h < H && numJobs < kMaxJobs; h += logicalCount) {
      jobH[numJobs] = h;
      jobIsHalf[numJobs] = 0U;
      jobHalfIdx[numJobs] = 0U;
      ++numJobs;
    }
  }

  __gm__ float *curM = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
  __gm__ float *curB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *tmpB = reinterpret_cast<__gm__ float *>(cpScanTmp);
  __gm__ float *tmpM = reinterpret_cast<__gm__ float *>(cpScanTmp) + static_cast<uint64_t>(H) * MAT;

  if ASCEND_IS_AIC {
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(128U * 1024U, 64U * 1024U, 64U * 1024U, 64U * 1024U);
    auto l1A = cube.L1AtFp32(0U);
    auto l1B = cube.L1AtFp32(64U * 1024U);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    for (uint32_t r = 0U; r < numRounds; ++r) {
      const uint32_t dist = 1U << r;
      const bool canRecv = isBwd
          ? (cpRank > 0U && cpRank + dist < cpSize)
          : (cpRank >= dist && cpRank + 1U < cpSize);
      if (!canRecv) continue;
      const bool needM = (dist << 1U) < cpSize;
      const uint64_t rOff = cl.recvRoundsOff + static_cast<uint64_t>(r) * cl.recvRoundStride;
      __gm__ float *recvM = reinterpret_cast<__gm__ float *>(commRecv + rOff);
      __gm__ float *recvB = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.stateMatBytes);

      for (uint32_t j = 0U; j < numJobs; ++j) {
        const uint32_t h = jobH[j];
        const bool isHalf = (jobIsHalf[j] != 0U);
        const uint32_t halfIdx = static_cast<uint32_t>(jobHalfIdx[j]);
        const uint32_t M = isHalf ? 64U : D;
        const uint64_t headOff = static_cast<uint64_t>(h) * MAT;
        const uint64_t rowOff = isHalf ? (static_cast<uint64_t>(halfIdx) * HALF_MAT) : 0ULL;
        const uint64_t colOff = isHalf ? (static_cast<uint64_t>(halfIdx) * 64ULL) : 0ULL;

        CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);

        GlobalTensor<float> mGm, rbGm, tbGm;
        rbGm.SetGlobalBuffer(recvB + headOff, MAT);
        tbGm.SetGlobalBuffer(tmpB + headOff + rowOff, static_cast<uint64_t>(M) * D);

        // 1) tmpB[rowOff..] = (isBwd ? curM[:, colOff..]^T : curM[rowOff..]) @ recvB
        if (isBwd) {
          mGm.SetGlobalBuffer(curM + headOff + colOff, MAT);
          cube.CopyGmToL1NzFp32(l1A, mGm, D, M, D, D);
          cube.CopyGmToL1NzFp32(l1B, rbGm, D, D, D, D);
          cube.WaitMte2ToMte1();
          cube.LoadL0A_Trans_Fp32(A, l1A, M, D, D, M);
        } else {
          mGm.SetGlobalBuffer(curM + headOff + rowOff, static_cast<uint64_t>(M) * D);
          cube.CopyGmToL1NzFp32(l1A, mGm, M, D, D, M);
          cube.CopyGmToL1NzFp32(l1B, rbGm, D, D, D, D);
          cube.WaitMte2ToMte1();
          cube.LoadL0A_NoT_Fp32(A, l1A, M, D, M);
        }
        cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
        cube.WaitMte1ToMte2();
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, M, D, D, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(tbGm, C0, M, D, D);
        cube.WaitFixToM();

        // 2) tmpM[rowOff..] = isBwd ? (recvM[rowOff..] @ curM) : (curM[rowOff..] @ recvM)
        if (needM) {
          GlobalTensor<float> rmGm, tmGm;
          tmGm.SetGlobalBuffer(tmpM + headOff + rowOff, static_cast<uint64_t>(M) * D);
          if (isBwd) {
            if (isHalf) {
              GlobalTensor<float> fullMGm;
              rmGm.SetGlobalBuffer(recvM + headOff + rowOff, static_cast<uint64_t>(M) * D);
              fullMGm.SetGlobalBuffer(curM + headOff, MAT);
              cube.CopyGmToL1NzFp32(l1A, rmGm, M, D, D, M);
              cube.CopyGmToL1NzFp32(l1B, fullMGm, D, D, D, D);
              cube.WaitMte2ToMte1();
              cube.LoadL0A_NoT_Fp32(A, l1A, M, D, M);
              cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
            } else {
              rmGm.SetGlobalBuffer(recvM + headOff, MAT);
              cube.CopyGmToL1NzFp32(l1B, rmGm, D, D, D, D);
              cube.WaitMte2ToMte1();
              cube.LoadL0A_NoT_Fp32(A, l1B, D, D, D);
              cube.LoadL0B_NoT_Fp32(B, l1A, D, D, D, D);
            }
          } else {
            // A still holds curM[rowOff..] (M x D) in L0A!
            rmGm.SetGlobalBuffer(recvM + headOff, MAT);
            cube.CopyGmToL1NzFp32(l1B, rmGm, D, D, D, D);
            cube.WaitMte2ToMte1();
            cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
          }
          cube.WaitMte1ToMte2();
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, M, D, D, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(tmGm, C0, M, D, D);
          cube.WaitFixToM();
        }

        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
      }
    }
    cube.Destroy();
  }

#ifndef HMC_RUNTIME_CUBE
  if ASCEND_IS_AIV {
    namespace tp = hyper_multicore::shmem::data_plane;
    const uint32_t sub = GetSubBlockIdx();
    const uint32_t wid = logicalCore * 2U + sub;

    if (isBwd) {
      if (wid == 0U) {
        (void)CpIncrementGen(commRecv, cl);
      }
      SyncAll();
    }
    const int32_t gen = CpReadGen(commRecv, cl);

    const bool canSendShift = isBwd ? (cpRank > 0U) : (cpRank + 1U < cpSize);
    const bool canRecvShift = isBwd ? (cpRank + 1U < cpSize) : (cpRank > 0U);
    const int32_t peerShift = static_cast<int32_t>(isBwd ? (cpRank - 1U) : (cpRank + 1U));
    __gm__ float *recvShiftB = reinterpret_cast<__gm__ float *>(commRecv + cl.recvShiftBOff);

    // Step 0 (Backward only, ranks > 0): init sendB = cast(dh0[0]), sendM = UNTRANSPOSED mSrc
    if (isBwd && cpRank > 0U && numJobs > 0U) {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 2U * HALF_BYTES);
      auto a = buf.GetWithOffset<float>(HALF_MAT, 0U);
      auto b = buf.GetWithOffset<float>(HALF_MAT, HALF_BYTES);
      for (uint32_t j = 0U; j < numJobs; ++j) {
        const bool isHalf = (jobIsHalf[j] != 0U);
        if (isHalf && sub != 0U) continue;
        const uint32_t h = jobH[j];
        const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
        const uint64_t halfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;

        GlobalTensor<float> sbGm, smGm;
        sbGm.SetGlobalBuffer(curB + halfOff, HALF_MAT);
        smGm.SetGlobalBuffer(curM + halfOff, HALF_MAT);
        if (hasInPrefix) {
          GlobalTensor<bfloat16_t> dhGm;
          dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cpDh0Addr) + halfOff, HALF_MAT);
          auto bf = a.ReinterpretCast<bfloat16_t>();
          DataCopy(bf, dhGm, HALF_MAT);
          PipeBarrier<PIPE_ALL>();
          Cast(b, bf, RoundMode::CAST_NONE, HALF_MAT);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sbGm, b, HALF_MAT);
        } else {
          Duplicate(b, 0.0f, HALF_MAT);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sbGm, b, HALF_MAT);
        }
        PipeBarrier<PIPE_ALL>();

        if (zeroTransition) {
          Duplicate(b, 0.0f, HALF_MAT);
          PipeBarrier<PIPE_ALL>();
          DataCopy(smGm, b, HALF_MAT);
        } else {
          GlobalTensor<float> msGm;
          msGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(cpTransMSavedAddr) + halfOff, HALF_MAT);
          DataCopy(a, msGm, HALF_MAT);
          PipeBarrier<PIPE_ALL>();
          DataCopy(smGm, a, HALF_MAT);
        }
        PipeBarrier<PIPE_ALL>();
      }
      pipe.Destroy();
    }
    if (useSplitTail && isBwd && cpRank > 0U) {
      SyncAll();
    }

    // Rounds 0..numRounds-1: Round-outer SHMEM put_signal burst across all core jobs, then wait + Cube + AIV add
    for (uint32_t r = 0U; r < numRounds; ++r) {
      const uint32_t dist = 1U << r;
      const bool canSend = isBwd
          ? (cpRank > dist)
          : (cpRank + dist + 1U < cpSize);
      const bool canRecv = isBwd
          ? (cpRank > 0U && cpRank + dist < cpSize)
          : (cpRank >= dist && cpRank + 1U < cpSize);
      const bool needM = (dist << 1U) < cpSize;
      const uint64_t rOff = cl.recvRoundsOff + static_cast<uint64_t>(r) * cl.recvRoundStride;
      __gm__ float *dstM = reinterpret_cast<__gm__ float *>(commRecv + rOff);
      __gm__ float *dstB = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.stateMatBytes);

      if (canSend) {
        const int32_t dstPeer = static_cast<int32_t>(isBwd ? (cpRank - dist) : (cpRank + dist));
        for (uint32_t j = 0U; j < numJobs; ++j) {
          const bool isHalf = (jobIsHalf[j] != 0U);
          if (isHalf && sub != 0U) continue;
          const uint32_t h = jobH[j];
          const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
          const uint64_t halfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;
          __gm__ int32_t *sig = CpSigPtr(commRecv, cl, CpScanSigSlot(H, r, h, myHalf));
          if (needM) {
            tp::put(dstM + halfOff, curM + halfOff, HALF_BYTES, dstPeer);
          }
          tp::put_signal(dstB + halfOff, curB + halfOff, HALF_BYTES, sig, gen, tp::SignalOp::Set, dstPeer);
        }
      }

      if (canRecv) {
        // Phase A: signal_wait + AIC Cube matmuls -> writes tmpB/tmpM (never modifies curM!)
        for (uint32_t j = 0U; j < numJobs; ++j) {
          const uint32_t h = jobH[j];
          // sub=0 waits for half 0, sub=1 waits for half 1 -> CrossCoreSetFlag(0) guarantees full 128x128 arrived!
          __gm__ int32_t *sigWait = CpSigPtr(commRecv, cl, CpScanSigSlot(H, r, h, sub));
          tp::signal_wait(sigWait, tp::CompareOp::GreaterEqual, gen);
          CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
        }
        // In Backward split-tail, both cores sharing tailH read full 128x128 curM in Phase A;
        // barrier before overwriting curM guarantees zero read-after-write hazard across peer cores.
        if (useSplitTail && isBwd && needM) {
          SyncAll();
        }
        // Phase B: Single TPipe scope for AIV curB += tmpB and curM = tmpM across all core jobs
        if (numJobs > 0U) {
          TPipe pipe;
          TBuf<TPosition::VECCALC> buf;
          pipe.InitBuffer(buf, 2U * HALF_BYTES);
          auto a = buf.GetWithOffset<float>(HALF_MAT, 0U);
          auto b = buf.GetWithOffset<float>(HALF_MAT, HALF_BYTES);
          for (uint32_t j = 0U; j < numJobs; ++j) {
            const bool isHalf = (jobIsHalf[j] != 0U);
            if (isHalf && sub != 0U) continue;
            const uint32_t h = jobH[j];
            const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
            const uint64_t halfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;

            GlobalTensor<float> cbGm, tbGm;
            cbGm.SetGlobalBuffer(curB + halfOff, HALF_MAT);
            tbGm.SetGlobalBuffer(tmpB + halfOff, HALF_MAT);
            DataCopy(a, cbGm, HALF_MAT);
            DataCopy(b, tbGm, HALF_MAT);
            PipeBarrier<PIPE_ALL>();
            Add(a, a, b, HALF_MAT);
            PipeBarrier<PIPE_ALL>();
            DataCopy(cbGm, a, HALF_MAT);
            PipeBarrier<PIPE_ALL>();
            if (needM) {
              GlobalTensor<float> cmGm, tmGm;
              cmGm.SetGlobalBuffer(curM + halfOff, HALF_MAT);
              tmGm.SetGlobalBuffer(tmpM + halfOff, HALF_MAT);
              DataCopy(a, tmGm, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              DataCopy(cmGm, a, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
            }
          }
          pipe.Destroy();
        }
        if (useSplitTail && isBwd && needM) {
          SyncAll();
        }
      }
    }

    // Final Exclusive Shift: burst put_signal across all core jobs, then wait + unpack in one TPipe scope
    if (canSendShift) {
      for (uint32_t j = 0U; j < numJobs; ++j) {
        const bool isHalf = (jobIsHalf[j] != 0U);
        if (isHalf && sub != 0U) continue;
        const uint32_t h = jobH[j];
        const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
        const uint64_t halfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;
        __gm__ int32_t *sigShift = CpSigPtr(commRecv, cl, CpScanSigSlot(H, FS_CP_MAX_SCAN_ROUNDS, h, myHalf));
        tp::put_signal(recvShiftB + halfOff, curB + halfOff, HALF_BYTES,
                       sigShift, gen, tp::SignalOp::Set, peerShift);
      }
    }
    if (canRecvShift) {
      for (uint32_t j = 0U; j < numJobs; ++j) {
        const bool isHalf = (jobIsHalf[j] != 0U);
        if (isHalf && sub != 0U) continue;
        const uint32_t h = jobH[j];
        const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
        __gm__ int32_t *sigShift = CpSigPtr(commRecv, cl, CpScanSigSlot(H, FS_CP_MAX_SCAN_ROUNDS, h, myHalf));
        tp::signal_wait(sigShift, tp::CompareOp::GreaterEqual, gen);
      }
    }

    if (numJobs > 0U) {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 2U * HALF_BYTES);
      auto a = buf.GetWithOffset<float>(HALF_MAT, 0U);
      auto b = buf.GetWithOffset<float>(HALF_MAT, HALF_BYTES);

      for (uint32_t j = 0U; j < numJobs; ++j) {
        const bool isHalf = (jobIsHalf[j] != 0U);
        if (isHalf && sub != 0U) continue;
        const uint32_t h = jobH[j];
        const uint32_t myHalf = isHalf ? static_cast<uint32_t>(jobHalfIdx[j]) : sub;
        const uint64_t halfOff = static_cast<uint64_t>(h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;

        if (!isBwd) {
          __gm__ float *dst = reinterpret_cast<__gm__ float *>(dstStateOutAddr);
          // Opt #1: Forward Pass 2 only reads doc 0 (s==0) when seqNum > 1 and !storeFinal.
          for (uint32_t s = 0U; s < seqNum; ++s) {
            const uint64_t dOff = (static_cast<uint64_t>(s) * H + h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;
            GlobalTensor<float> dGm;
            dGm.SetGlobalBuffer(dst + dOff, HALF_MAT);
            if (s == 0U && canRecvShift && hasBoundaryActive) {
              GlobalTensor<float> rGm;
              rGm.SetGlobalBuffer(recvShiftB + halfOff, HALF_MAT);
              DataCopy(a, rGm, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              DataCopy(dGm, a, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
            } else {
              Duplicate(a, 0.0f, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              DataCopy(dGm, a, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
            }
          }
        } else {
          __gm__ bfloat16_t *dst = reinterpret_cast<__gm__ bfloat16_t *>(dstStateOutAddr);
          auto bf = b.ReinterpretCast<bfloat16_t>();
          // Opt #1: on cpRank > 0, Pass 2 only replays s == seqNum - 1; on cpRank == 0 (skipped Pass 1),
          // Pass 2 runs all docs 0..seqNum-1 so docs 0..seqNum-2 must be zeroed.
          const uint32_t sBegin = (cpRank > 0U && seqNum > 0U) ? (seqNum - 1U) : 0U;
          for (uint32_t s = sBegin; s < seqNum; ++s) {
            const uint64_t dOff = (static_cast<uint64_t>(s) * H + h) * MAT + static_cast<uint64_t>(myHalf) * HALF_MAT;
            GlobalTensor<bfloat16_t> dGm;
            dGm.SetGlobalBuffer(dst + dOff, HALF_MAT);
            if (s + 1U == seqNum && canRecvShift && hasBoundaryActive) {
              GlobalTensor<float> rGm;
              rGm.SetGlobalBuffer(recvShiftB + halfOff, HALF_MAT);
              DataCopy(a, rGm, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              Cast(bf, a, RoundMode::CAST_RINT, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              DataCopy(dGm, bf, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
            } else {
              Duplicate(bf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), HALF_MAT);
              PipeBarrier<PIPE_ALL>();
              DataCopy(dGm, bf, HALF_MAT);
              PipeBarrier<PIPE_ALL>();
            }
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
      pipe.Destroy();
    }
  }
#endif
}

#ifndef HMC_RUNTIME_CUBE
// AIV 0 final SHMEM completion barrier (used at end of Forward CP > 1).
__aicore__ inline void RunFsCpScanSyncAiv(
    GM_ADDR commRecv,
    uint32_t H, uint32_t cpSize, uint32_t cpRank, uint32_t cpRoundWord,
    uint32_t logicalWorker) {
  if (cpSize <= 1U || logicalWorker != 0U) return;
  const uint32_t round = cpRoundWord & 0xFFFFU;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const int32_t gen = CpReadGen(commRecv, cl);
  if (round == KDA_FS_CP_ROUND_BARRIER) {
    CpDisseminationBarrierAiv0(commRecv, cl, cpSize, cpRank, gen);
  }
}
#endif  // !HMC_RUNTIME_CUBE

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_COMMON_MEGA_KDA_FS_CP_SHMEM_H_

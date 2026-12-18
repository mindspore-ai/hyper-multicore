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
constexpr uint32_t FS_CP_SIG_SCAN_0      = 20U;  // 20..24 (4 rounds + 1 shift)

constexpr float FS_CP_LN2 = 0.6931471805599453f;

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

// Forward 3-token causal ShortConv halo exchange (runs on logicalWorker == 0; ~72 KB total).
__aicore__ inline void RunFsCpConvHaloFwdAiv(
    GM_ADDR qInAddr, GM_ADDR kInAddr, GM_ADDR vInAddr,
    GM_ADDR cuSeqlensAddr, GM_ADDR cpConvStateDstAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasInPrefix, uint32_t cpSize, uint32_t cpRank,
    uint32_t logicalWorker) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorker != 0U || cpSize <= 1U) {
    return;
  }

  constexpr uint32_t D = 128U;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const int32_t gen = CpIncrementGen(commRecv, cl);

  const uint64_t haloElems = static_cast<uint64_t>(H) * 3ULL * 3ULL * D;
  const uint32_t haloBytes = static_cast<uint32_t>(haloElems * sizeof(bfloat16_t));
  __gm__ bfloat16_t *sendHalo = reinterpret_cast<__gm__ bfloat16_t *>(commSend + cl.sendHaloOff);
  __gm__ bfloat16_t *recvHalo = reinterpret_cast<__gm__ bfloat16_t *>(commRecv + cl.recvHaloOff);
  __gm__ bfloat16_t *dstConv  = reinterpret_cast<__gm__ bfloat16_t *>(cpConvStateDstAddr);

  // Phase 1: Pack sendHalo (strictly destroy TPipe before SHMEM put_signal, which uses UB internally!)
  if (cpRank + 1U < cpSize) {
    {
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
      for (uint32_t h = 0U; h < H; ++h) {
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
    tp::put_signal(recvHalo, sendHalo, haloBytes,
                   CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_FWD), gen,
                   tp::SignalOp::Set, static_cast<int32_t>(cpRank + 1U));
  }

  // Phase 2: Wait for SHMEM signal, then open a fresh TPipe to unpack/zero dstConv.
  if (cpRank > 0U) {
    tp::signal_wait(CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_FWD), tp::CompareOp::GreaterEqual, gen);
  }
  {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 9U * D * sizeof(bfloat16_t));
    auto rowBuf = buf.Get<bfloat16_t>();
    if (cpRank > 0U && hasInPrefix) {
      for (uint32_t h = 0U; h < H; ++h) {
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
      for (uint32_t h = 0U; h < H; ++h) {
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

// Backward 3-token dz halo exchange (runs on logicalWorker == 0):
// Sends dz[0..2] (FP32 [3, H, 3, 128]) from cpRank -> cpRank - 1,
// and on cpRank + 1 < cpSize (when hasOutSuffix), adds w[tap] * dz_next[lag] into d_q/d_k/d_v[S-3..S-1].
__aicore__ inline void RunFsCpConvHaloBwdAiv(
    GM_ADDR dzHaloOutAddr,
    GM_ADDR wConvQAddr, GM_ADDR wConvKAddr, GM_ADDR wConvVAddr,
    GM_ADDR cuSeqlensAddr,
    GM_ADDR dqInOutAddr, GM_ADDR dkInOutAddr, GM_ADDR dvInOutAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, uint32_t S, uint32_t seqNum, bool isVarLen,
    bool hasOutSuffix, uint32_t cpSize, uint32_t cpRank,
    uint32_t logicalWorker) {
  using namespace AscendC;
  namespace tp = hyper_multicore::shmem::data_plane;
  if (logicalWorker != 0U || cpSize <= 1U) {
    return;
  }

  constexpr uint32_t D = 128U;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const int32_t gen = CpReadGen(commRecv, cl);

  const uint64_t haloElems = 3ULL * static_cast<uint64_t>(H) * 3ULL * D;
  const uint32_t haloBytes = static_cast<uint32_t>(haloElems * sizeof(float));
  __gm__ float *sendHalo = reinterpret_cast<__gm__ float *>(commSend + cl.sendHaloOff);
  __gm__ float *recvHalo = reinterpret_cast<__gm__ float *>(commRecv + cl.recvHaloOff);

  // Phase 1: Copy dzHaloOut -> sendHalo, destroy TPipe BEFORE SHMEM put_signal (which uses UB internally!)
  if (cpRank > 0U) {
    {
      TPipe pipe1;
      TBuf<TPosition::VECCALC> buf1;
      pipe1.InitBuffer(buf1, 1024U);
      auto copyBuf = buf1.Get<float>();
      const uint64_t blocks = (haloElems + 255ULL) / 256ULL;
      __gm__ float *srcDz = reinterpret_cast<__gm__ float *>(dzHaloOutAddr);
      for (uint64_t b = 0ULL; b < blocks; ++b) {
        const uint64_t off = b * 256ULL;
        const uint32_t cnt = static_cast<uint32_t>((haloElems - off < 256ULL) ? (haloElems - off) : 256ULL);
        GlobalTensor<float> sGm, dGm;
        sGm.SetGlobalBuffer(srcDz + off, cnt);
        dGm.SetGlobalBuffer(sendHalo + off, cnt);
        DataCopy(copyBuf, sGm, cnt);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dGm, copyBuf, cnt);
        PipeBarrier<PIPE_ALL>();
      }
      PipeBarrier<PIPE_ALL>();
      pipe1.Destroy();
    }
    tp::put_signal(recvHalo, sendHalo, haloBytes,
                   CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_BWD), gen,
                   tp::SignalOp::Set, static_cast<int32_t>(cpRank - 1U));
  }

  // Phase 2: Wait for SHMEM signal, then open a fresh TPipe & init gatherOf safely after SHMEM completes!
  if (cpRank + 1U < cpSize) {
    tp::signal_wait(CpSigPtr(commRecv, cl, FS_CP_SIG_HALO_BWD), tp::CompareOp::GreaterEqual, gen);
    if (hasOutSuffix) {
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
      for (uint32_t which = 0U; which < 3U; ++which) {
        __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(dxAddrs[which]);
        for (uint32_t h = 0U; h < H; ++h) {
          GlobalTensor<bfloat16_t> wGm;
          wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wAddrs[which]) + static_cast<uint64_t>(h) * 512ULL, 512U);
          GlobalTensor<float> dzGm;
          dzGm.SetGlobalBuffer(recvHalo + (static_cast<uint64_t>(which) * H + h) * 3ULL * D, 3U * D);
          DataCopy(wRawBf, wGm, 512U);
          DataCopy(dzNext, dzGm, 3U * D);
          PipeBarrier<PIPE_ALL>();
          Cast(wRawFp, wRawBf, RoundMode::CAST_NONE, 512U);
          PipeBarrier<PIPE_V>();
          for (uint32_t tap = 0U; tap < 4U; ++tap) {
            Gather(wTapFp[tap * D], wRawFp, gatherOf, static_cast<uint32_t>(tap * sizeof(float)), D);
          }
          PipeBarrier<PIPE_V>();

          // Update rows S-3, S-2, S-1 (slot s = 0, 1, 2 -> tok = S - 3 + s)
          // For row tok = S - 3 + s:
          //   s=0 (S-3): += w[0] * dzNext[0]
          //   s=1 (S-2): += w[1] * dzNext[0] + w[0] * dzNext[1]
          //   s=2 (S-1): += w[2] * dzNext[0] + w[1] * dzNext[1] + w[0] * dzNext[2]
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
      }
      PipeBarrier<PIPE_ALL>();
      pipe.Destroy();
    }
  }
}

#endif  // !HMC_RUNTIME_CUBE

// Compute per-rank FP32 state transition matrix M_r [H, 128, 128] into commSend.sendMOff
// (and optionally save into cpTransMSaveAddr), AND copy B_r = cpFinalState[seqNum-1] into commSend.sendBOff.
__aicore__ inline void RunFsCpTransitionMix(
    GM_ADDR kgAddr, GM_ADDR wAddr, GM_ADDR gkAddr,
    GM_ADDR cpFinalStateAddr, GM_ADDR cpTransMSaveAddr,
    GM_ADDR commSend, GM_ADDR coreScratch,
    uint32_t H, uint32_t S, uint32_t seqNum, uint32_t totalChunks,
    bool zeroTransition, bool hasOutSuffix,
    uint32_t logicalCore, uint32_t logicalCount) {
  using namespace AscendC;
  constexpr uint32_t D = 128U;
  constexpr uint32_t CHUNK = 64U;
  constexpr uint32_t MAT = D * D;  // 16384 floats = 64 KiB
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);

  __gm__ float *sendM = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
  __gm__ float *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *finalSt = reinterpret_cast<__gm__ float *>(cpFinalStateAddr) +
                          static_cast<uint64_t>(seqNum - 1U) * H * MAT;
  __gm__ float *saveM = (cpTransMSaveAddr != nullptr) ? reinterpret_cast<__gm__ float *>(cpTransMSaveAddr) : nullptr;

  if (zeroTransition) {
    // Fast AIV-only path: zero sendM (and saveM), copy finalSt -> sendB (or zero if !hasOutSuffix).
    if ASCEND_IS_AIV {
      const uint32_t sub = GetSubBlockIdx();
      const uint32_t worker = logicalCore * 2U + sub;
      const uint32_t workers = logicalCount * 2U;
      constexpr uint32_t TILE = 4096U;  // 16 KiB FP32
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
    return;
  }

  // Active path: seqNum == 1 && hasInPrefix && 0 < cpRank < cpSize - 1.
  // Each logical core owns heads h = logicalCore; h < H; h += logicalCount.
  if (logicalCore >= H) {
    return;
  }
  GM_ADDR myScratch = coreScratch + static_cast<uint64_t>(logicalCore) * 262144ULL;
  __gm__ float *sW    = reinterpret_cast<__gm__ float *>(myScratch + 0ULL);          // [64, 128] = 32 KiB
  __gm__ float *sKg   = reinterpret_cast<__gm__ float *>(myScratch + 32768ULL);      // [64, 128] = 32 KiB
  __gm__ float *sU    = reinterpret_cast<__gm__ float *>(myScratch + 65536ULL);      // [64, 128] = 32 KiB
  __gm__ float *sDm   = reinterpret_cast<__gm__ float *>(myScratch + 98304ULL);      // [128, 128] = 64 KiB
  __gm__ float *sExpG = reinterpret_cast<__gm__ float *>(myScratch + 163840ULL);     // [128] = 512 B

  if ASCEND_IS_AIC {
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(128U * 1024U, 64U * 1024U, 64U * 1024U, 64U * 1024U);
    auto l1A = cube.L1AtFp32(0U);
    auto l1B = cube.L1AtFp32(32U * 1024U);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    GlobalTensor<float> wGm, kgGm, uGm, dmGm;
    wGm.SetGlobalBuffer(sW, CHUNK * D);
    kgGm.SetGlobalBuffer(sKg, CHUNK * D);
    uGm.SetGlobalBuffer(sU, CHUNK * D);
    dmGm.SetGlobalBuffer(sDm, MAT);

    for (uint32_t h = logicalCore; h < H; h += logicalCount) {
      GlobalTensor<float> mGm;
      mGm.SetGlobalBuffer(sendM + static_cast<uint64_t>(h) * MAT, MAT);
      for (uint32_t c = 0U; c < totalChunks; ++c) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
        // 1) sU [64, 128] = sW [64, 128] @ M [128, 128]
        cube.CopyGmToL1NzFp32(l1A, wGm, CHUNK, D, D, CHUNK);
        cube.CopyGmToL1NzFp32(l1B, mGm, D, D, D, D);
        cube.WaitMte2ToMte1();
        cube.LoadL0A_NoT_Fp32(A, l1A, CHUNK, D, CHUNK);
        cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
        cube.WaitMte1ToMte2();
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, CHUNK, D, D, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(uGm, C0, CHUNK, D, D);
        cube.WaitFixToM();
        PipeBarrier<PIPE_ALL>();

        // 2) sDm [128, 128] = sKg^T [128, 64] @ sU [64, 128]
        cube.CopyGmToL1NzFp32(l1A, kgGm, CHUNK, D, D, CHUNK);
        cube.CopyGmToL1NzFp32(l1B, uGm, CHUNK, D, D, CHUNK);
        cube.WaitMte2ToMte1();
        cube.LoadL0A_Trans_Fp32(A, l1A, D, CHUNK, CHUNK, D);
        cube.LoadL0B_NoT_Fp32(B, l1B, CHUNK, D, CHUNK, D);
        cube.WaitMte1ToMte2();
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, D, D, CHUNK, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(dmGm, C0, D, D, D);
        cube.WaitFixToM();
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
      }
    }
    cube.Destroy();
  }

  if ASCEND_IS_AIV {
    const uint32_t sub = GetSubBlockIdx();  // 0 or 1
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // UB (~52 KiB): bfTile[32*128] (8KB) + fpA[32*128] (16KB) + fpB[32*128] (16KB) + expG[128] (512B) + brcb[32*8] (1KB)
    const uint32_t uBf   = 0U;
    const uint32_t uFpA  = 8192U;
    const uint32_t uFpB  = 24576U;
    const uint32_t uExpG = 40960U;
    const uint32_t uBrcb = 41472U;
    pipe.InitBuffer(buf, 43008U);

    auto bfTile = buf.GetWithOffset<bfloat16_t>(32U * D, uBf);
    auto fpA    = buf.GetWithOffset<float>(32U * D, uFpA);
    auto fpB    = buf.GetWithOffset<float>(32U * D, uFpB);
    auto expG   = buf.GetWithOffset<float>(D, uExpG);
    auto brcb   = buf.GetWithOffset<float>(32U * 8U, uBrcb);

    __gm__ bfloat16_t *wBase  = reinterpret_cast<__gm__ bfloat16_t *>(wAddr);
    __gm__ bfloat16_t *kgBase = reinterpret_cast<__gm__ bfloat16_t *>(kgAddr);
    __gm__ float      *gkBase = reinterpret_cast<__gm__ float *>(gkAddr);

    for (uint32_t h = logicalCore; h < H; h += logicalCount) {
      const uint64_t hOff = static_cast<uint64_t>(h) * MAT;

      // Initialize sendM[h] = I_128 and copy finalSt[h] -> sendB[h] (split: sub 0 -> rows 0..63, sub 1 -> rows 64..127)
      for (uint32_t half = 0U; half < 2U; ++half) {
        const uint32_t rBase = sub * 64U + half * 32U;
        Duplicate(fpA, 0.0f, 32U * D);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0U; r < 32U; ++r) {
          fpA.SetValue(r * D + (rBase + r), 1.0f);
        }
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> mGm;
        mGm.SetGlobalBuffer(sendM + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
        DataCopy(mGm, fpA, 32U * D);

        GlobalTensor<float> sbGm;
        sbGm.SetGlobalBuffer(sendB + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
        if (hasOutSuffix) {
          GlobalTensor<float> fsGm;
          fsGm.SetGlobalBuffer(finalSt + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
          DataCopy(fpB, fsGm, 32U * D);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sbGm, fpB, 32U * D);
        } else {
          Duplicate(fpB, 0.0f, 32U * D);
          PipeBarrier<PIPE_ALL>();
          DataCopy(sbGm, fpB, 32U * D);
        }
        PipeBarrier<PIPE_ALL>();
      }

      for (uint32_t c = 0U; c < totalChunks; ++c) {
        const uint32_t tokStart = c * CHUNK;
        const uint32_t validRows = (S - tokStart < CHUNK) ? (S - tokStart) : CHUNK;
        const uint32_t myRowStart = sub * 32U;
        const uint32_t myValid = (validRows > myRowStart)
            ? ((validRows - myRowStart < 32U) ? (validRows - myRowStart) : 32U)
            : 0U;

        // Prepare sW[sub*32 .. sub*32+31] and sKg[sub*32 .. sub*32+31]
        if (myValid > 0U) {
          GlobalTensor<bfloat16_t> wg, kgg;
          wg.SetGlobalBuffer(wBase + (static_cast<uint64_t>(h) * S + tokStart + myRowStart) * D, myValid * D);
          kgg.SetGlobalBuffer(kgBase + (static_cast<uint64_t>(h) * S + tokStart + myRowStart) * D, myValid * D);
          DataCopy(bfTile, wg, myValid * D);
          PipeBarrier<PIPE_ALL>();
          Cast(fpA, bfTile, RoundMode::CAST_NONE, myValid * D);
          DataCopy(bfTile, kgg, myValid * D);
          PipeBarrier<PIPE_ALL>();
          Cast(fpB, bfTile, RoundMode::CAST_NONE, myValid * D);
          PipeBarrier<PIPE_V>();
        }
        if (myValid < 32U) {
          Duplicate(fpA[myValid * D], 0.0f, (32U - myValid) * D);
          Duplicate(fpB[myValid * D], 0.0f, (32U - myValid) * D);
          PipeBarrier<PIPE_V>();
        }
        GlobalTensor<float> swGm, skgGm;
        swGm.SetGlobalBuffer(sW + myRowStart * D, 32U * D);
        skgGm.SetGlobalBuffer(sKg + myRowStart * D, 32U * D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(swGm, fpA, 32U * D);
        DataCopy(skgGm, fpB, 32U * D);

        if (sub == 0U) {
          GlobalTensor<float> gkGm, egGm;
          gkGm.SetGlobalBuffer(gkBase + (static_cast<uint64_t>(h) * S + tokStart + validRows - 1U) * D, D);
          egGm.SetGlobalBuffer(sExpG, D);
          DataCopy(expG, gkGm, D);
          PipeBarrier<PIPE_ALL>();
          Muls(expG, expG, FS_CP_LN2, D);
          PipeBarrier<PIPE_V>();
          Exp(expG, expG, D);
          PipeBarrier<PIPE_ALL>();
          DataCopy(egGm, expG, D);
        }
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

        // Wait for Cube to produce sDm = kg^T @ (w @ M)
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
        GlobalTensor<float> egGm;
        egGm.SetGlobalBuffer(sExpG, D);
        DataCopy(expG, egGm, D);
        PipeBarrier<PIPE_ALL>();

        // Update M[r, :] = expG[r] * M[r, :] - sDm[r, :] for my 64 rows (2 tiles of 32 rows)
        for (uint32_t half = 0U; half < 2U; ++half) {
          const uint32_t rBase = sub * 64U + half * 32U;
          GlobalTensor<float> mGm, dmGm;
          mGm.SetGlobalBuffer(sendM + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
          dmGm.SetGlobalBuffer(sDm + static_cast<uint64_t>(rBase) * D, 32U * D);
          DataCopy(fpA, mGm, 32U * D);
          DataCopy(fpB, dmGm, 32U * D);
          PipeBarrier<PIPE_ALL>();
          Brcb(brcb, expG[rBase], 4U, {1, 8});
          PipeBarrier<PIPE_V>();
          BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
          Mul(fpA, fpA, brcb, 64, 32, scaleP);
          Mul(fpA[64], fpA[64], brcb, 64, 32, scaleP);
          PipeBarrier<PIPE_V>();
          Sub(fpA, fpA, fpB, 32U * D);
          PipeBarrier<PIPE_ALL>();
          DataCopy(mGm, fpA, 32U * D);
          PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
      }

      if (saveM != nullptr) {
        for (uint32_t half = 0U; half < 2U; ++half) {
          const uint32_t rBase = sub * 64U + half * 32U;
          GlobalTensor<float> mGm, smGm;
          mGm.SetGlobalBuffer(sendM + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
          smGm.SetGlobalBuffer(saveM + hOff + static_cast<uint64_t>(rBase) * D, 32U * D);
          DataCopy(fpA, mGm, 32U * D);
          PipeBarrier<PIPE_ALL>();
          DataCopy(smGm, fpA, 32U * D);
          PipeBarrier<PIPE_ALL>();
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

#ifndef HMC_RUNTIME_CUBE

// Parallel AIV per-head SHMEM put for one scan round (or final exclusive shift when round == 0xFF).
__aicore__ inline void RunFsCpScanPutAiv(
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, uint32_t cpSize, uint32_t cpRank, uint32_t cpRoundWord,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  namespace tp = hyper_multicore::shmem::data_plane;
  if (cpSize <= 1U || logicalWorkers == 0U || logicalWorker >= logicalWorkers) return;

  const bool isBwd = (cpRoundWord & KDA_FS_CP_ROUND_BWD_BIT) != 0U;
  const uint32_t round = cpRoundWord & 0xFFFFU;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  constexpr uint32_t HEAD_BYTES = 128U * 128U * 4U;  // 65536 B

  if (round == KDA_FS_CP_ROUND_SHIFT) {
    const bool canSend = isBwd ? (cpRank > 0U) : (cpRank + 1U < cpSize);
    if (!canSend) return;
    const int32_t dstPeer = static_cast<int32_t>(isBwd ? (cpRank - 1U) : (cpRank + 1U));
    __gm__ uint8_t *srcB = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendBOff);
    __gm__ uint8_t *dstB = reinterpret_cast<__gm__ uint8_t *>(commRecv + cl.recvShiftBOff);
    for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
      const uint64_t off = static_cast<uint64_t>(h) * HEAD_BYTES;
      tp::put(dstB + off, srcB + off, HEAD_BYTES, dstPeer);
    }
    return;
  }

  const uint32_t dist = 1U << round;
  const bool canSend = isBwd ? (cpRank >= dist) : (cpRank + dist < cpSize);
  if (!canSend) return;
  const int32_t dstPeer = static_cast<int32_t>(isBwd ? (cpRank - dist) : (cpRank + dist));
  const uint64_t rOff = cl.recvRoundsOff + static_cast<uint64_t>(round) * cl.recvRoundStride;
  __gm__ uint8_t *srcM = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendMOff);
  __gm__ uint8_t *srcB = reinterpret_cast<__gm__ uint8_t *>(commSend + cl.sendBOff);
  __gm__ uint8_t *dstM = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff);
  __gm__ uint8_t *dstB = reinterpret_cast<__gm__ uint8_t *>(commRecv + rOff + cl.stateMatBytes);
  for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
    const uint64_t off = static_cast<uint64_t>(h) * HEAD_BYTES;
    tp::put(dstM + off, srcM + off, HEAD_BYTES, dstPeer);
    tp::put(dstB + off, srcB + off, HEAD_BYTES, dstPeer);
  }
}

// AIV 0 signal_set + signal_wait for one scan round, final shift, or final completion barrier.
__aicore__ inline void RunFsCpScanSyncAiv(
    GM_ADDR commRecv,
    uint32_t H, uint32_t cpSize, uint32_t cpRank, uint32_t cpRoundWord,
    uint32_t logicalWorker) {
  namespace tp = hyper_multicore::shmem::data_plane;
  if (cpSize <= 1U || logicalWorker != 0U) return;

  const bool isBwd = (cpRoundWord & KDA_FS_CP_ROUND_BWD_BIT) != 0U;
  const uint32_t round = cpRoundWord & 0xFFFFU;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const int32_t gen = CpReadGen(commRecv, cl);

  if (round == KDA_FS_CP_ROUND_BARRIER) {
    CpDisseminationBarrierAiv0(commRecv, cl, cpSize, cpRank, gen);
    return;
  }

  if (round == KDA_FS_CP_ROUND_SHIFT) {
    const bool canSend = isBwd ? (cpRank > 0U) : (cpRank + 1U < cpSize);
    const bool canRecv = isBwd ? (cpRank + 1U < cpSize) : (cpRank > 0U);
    __gm__ int32_t *sig = CpSigPtr(commRecv, cl, FS_CP_SIG_SCAN_0 + 4U);
    if (canSend) {
      tp::signal_set(sig, gen, static_cast<int32_t>(isBwd ? (cpRank - 1U) : (cpRank + 1U)));
    }
    if (canRecv) {
      tp::signal_wait(sig, tp::CompareOp::GreaterEqual, gen);
    }
    return;
  }

  const uint32_t dist = 1U << round;
  const bool canSend = isBwd ? (cpRank >= dist) : (cpRank + dist < cpSize);
  const bool canRecv = isBwd ? (cpRank + dist < cpSize) : (cpRank >= dist);
  __gm__ int32_t *sig = CpSigPtr(commRecv, cl, FS_CP_SIG_SCAN_0 + round);
  if (canSend) {
    tp::signal_set(sig, gen, static_cast<int32_t>(isBwd ? (cpRank - dist) : (cpRank + dist)));
  }
  if (canRecv) {
    tp::signal_wait(sig, tp::CompareOp::GreaterEqual, gen);
  }
}

#endif  // !HMC_RUNTIME_CUBE

// Pure-AIC FP32 128x128 Cube GEMM compose for one scan round:
//   tmpB[h] = curM[h] @ recvB[h]
//   tmpM[h] = curM[h] @ recvM[h]  (if another round can consume curM)
__aicore__ inline void RunFsCpScanCubeAic(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmp,
    uint32_t H, uint32_t cpSize, uint32_t cpRank, uint32_t cpRoundWord,
    uint32_t logicalCore, uint32_t logicalCount) {
  if ASCEND_IS_AIC {
  using namespace AscendC;
  if (cpSize <= 1U || logicalCount == 0U || logicalCore >= logicalCount) return;

  const bool isBwd = (cpRoundWord & KDA_FS_CP_ROUND_BWD_BIT) != 0U;
  const uint32_t round = cpRoundWord & 0xFFFFU;
  if (round >= FS_CP_MAX_SCAN_ROUNDS) return;
  const uint32_t dist = 1U << round;
  const bool canRecv = isBwd ? (cpRank + dist < cpSize) : (cpRank >= dist);
  if (!canRecv) return;
  const bool needM = (dist << 1U) < cpSize;

  constexpr uint32_t D = 128U;
  constexpr uint32_t MAT = D * D;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  const uint64_t rOff = cl.recvRoundsOff + static_cast<uint64_t>(round) * cl.recvRoundStride;
  __gm__ float *curM  = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
  __gm__ float *recvM = reinterpret_cast<__gm__ float *>(commRecv + rOff);
  __gm__ float *recvB = reinterpret_cast<__gm__ float *>(commRecv + rOff + cl.stateMatBytes);
  __gm__ float *tmpB  = reinterpret_cast<__gm__ float *>(cpScanTmp);
  __gm__ float *tmpM  = reinterpret_cast<__gm__ float *>(cpScanTmp) + static_cast<uint64_t>(H) * MAT;

  MulticoreKda::KdaRawCubePipe cube;
  cube.Init(128U * 1024U, 64U * 1024U, 64U * 1024U, 64U * 1024U);
  auto l1A = cube.L1AtFp32(0U);
  auto l1B = cube.L1AtFp32(64U * 1024U);
  auto A = cube.L0AFp32();
  auto B = cube.L0BFp32();
  auto C0 = cube.L0C();

  for (uint32_t h = logicalCore; h < H; h += logicalCount) {
    const uint64_t off = static_cast<uint64_t>(h) * MAT;
    GlobalTensor<float> mGm, rbGm, tbGm;
    mGm.SetGlobalBuffer(curM + off, MAT);
    rbGm.SetGlobalBuffer(recvB + off, MAT);
    tbGm.SetGlobalBuffer(tmpB + off, MAT);

    cube.CopyGmToL1NzFp32(l1A, mGm, D, D, D, D);
    cube.CopyGmToL1NzFp32(l1B, rbGm, D, D, D, D);
    cube.WaitMte2ToMte1();
    cube.LoadL0A_NoT_Fp32(A, l1A, D, D, D);
    cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, D, D, D, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(tbGm, C0, D, D, D);
    cube.WaitFixToM();

    if (needM) {
      GlobalTensor<float> rmGm, tmGm;
      rmGm.SetGlobalBuffer(recvM + off, MAT);
      tmGm.SetGlobalBuffer(tmpM + off, MAT);
      cube.CopyGmToL1NzFp32(l1B, rmGm, D, D, D, D);
      cube.WaitMte2ToMte1();
      cube.LoadL0B_NoT_Fp32(B, l1B, D, D, D, D);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C0, A, B, D, D, D, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(tmGm, C0, D, D, D);
      cube.WaitFixToM();
    }
  }
  cube.Destroy();
  }
}

#ifndef HMC_RUNTIME_CUBE

// Pure-AIV update after Cube compose (or final exclusive shift unpack into cpInitState/cpDht).
__aicore__ inline void RunFsCpScanUpdateAiv(
    GM_ADDR commSend, GM_ADDR commRecv, GM_ADDR cpScanTmp,
    GM_ADDR dstStateOutAddr,
    uint32_t H, uint32_t seqNum, bool hasBoundaryActive,
    uint32_t cpSize, uint32_t cpRank, uint32_t cpRoundWord,
    uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (cpSize <= 1U || logicalWorkers == 0U || logicalWorker >= logicalWorkers) return;

  const bool isBwd = (cpRoundWord & KDA_FS_CP_ROUND_BWD_BIT) != 0U;
  const uint32_t round = cpRoundWord & 0xFFFFU;
  constexpr uint32_t D = 128U;
  constexpr uint32_t MAT = D * D;
  constexpr uint32_t TILE = 4096U;  // 16 KiB FP32
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 2U * TILE * sizeof(float));
  auto a = buf.GetWithOffset<float>(TILE, 0U);
  auto b = buf.GetWithOffset<float>(TILE, TILE * sizeof(float));

  if (round == KDA_FS_CP_ROUND_SHIFT) {
    const bool canRecv = isBwd ? (cpRank + 1U < cpSize) : (cpRank > 0U);
    __gm__ float *recvB = reinterpret_cast<__gm__ float *>(commRecv + cl.recvShiftBOff);
    if (!isBwd) {
      // Forward: write FP32 cpInitState [seqNum, H, 128, 128]: seq 0 gets recvB (if canRecv && hasInPrefix), rest 0.
      __gm__ float *dst = reinterpret_cast<__gm__ float *>(dstStateOutAddr);
      for (uint32_t idx = logicalWorker; idx < seqNum * H; idx += logicalWorkers) {
        const uint32_t s = idx / H;
        const uint32_t h = idx % H;
        const uint64_t dOff = static_cast<uint64_t>(idx) * MAT;
        if (s == 0U && canRecv && hasBoundaryActive) {
          const uint64_t rOff = static_cast<uint64_t>(h) * MAT;
          for (uint32_t o = 0U; o < MAT; o += TILE) {
            GlobalTensor<float> rGm, dGm;
            rGm.SetGlobalBuffer(recvB + rOff + o, TILE);
            dGm.SetGlobalBuffer(dst + dOff + o, TILE);
            DataCopy(a, rGm, TILE);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dGm, a, TILE);
            PipeBarrier<PIPE_ALL>();
          }
        } else {
          Duplicate(a, 0.0f, TILE);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t o = 0U; o < MAT; o += TILE) {
            GlobalTensor<float> dGm;
            dGm.SetGlobalBuffer(dst + dOff + o, TILE);
            DataCopy(dGm, a, TILE);
          }
          PipeBarrier<PIPE_ALL>();
        }
      }
    } else {
      // Backward: write BF16 cpDht [seqNum, H, 128, 128]: seq (seqNum-1) gets cast(recvB) (if canRecv && hasOutSuffix), rest 0.
      __gm__ bfloat16_t *dst = reinterpret_cast<__gm__ bfloat16_t *>(dstStateOutAddr);
      auto bf = b.ReinterpretCast<bfloat16_t>();
      for (uint32_t idx = logicalWorker; idx < seqNum * H; idx += logicalWorkers) {
        const uint32_t s = idx / H;
        const uint32_t h = idx % H;
        const uint64_t dOff = static_cast<uint64_t>(idx) * MAT;
        if (s + 1U == seqNum && canRecv && hasBoundaryActive) {
          const uint64_t rOff = static_cast<uint64_t>(h) * MAT;
          for (uint32_t o = 0U; o < MAT; o += TILE) {
            GlobalTensor<float> rGm;
            GlobalTensor<bfloat16_t> dGm;
            rGm.SetGlobalBuffer(recvB + rOff + o, TILE);
            dGm.SetGlobalBuffer(dst + dOff + o, TILE);
            DataCopy(a, rGm, TILE);
            PipeBarrier<PIPE_ALL>();
            Cast(bf, a, RoundMode::CAST_RINT, TILE);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dGm, bf, TILE);
            PipeBarrier<PIPE_ALL>();
          }
        } else {
          Duplicate(bf.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), TILE);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t o = 0U; o < MAT; o += TILE) {
            GlobalTensor<bfloat16_t> dGm;
            dGm.SetGlobalBuffer(dst + dOff + o, TILE);
            DataCopy(dGm, bf, TILE);
          }
          PipeBarrier<PIPE_ALL>();
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
    return;
  }

  const uint32_t dist = 1U << round;
  const bool canRecv = isBwd ? (cpRank + dist < cpSize) : (cpRank >= dist);
  if (!canRecv) {
    pipe.Destroy();
    return;
  }
  const bool needM = (dist << 1U) < cpSize;
  __gm__ float *curM = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
  __gm__ float *curB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);
  __gm__ float *tmpB = reinterpret_cast<__gm__ float *>(cpScanTmp);
  __gm__ float *tmpM = reinterpret_cast<__gm__ float *>(cpScanTmp) + static_cast<uint64_t>(H) * MAT;

  for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
    const uint64_t off = static_cast<uint64_t>(h) * MAT;
    for (uint32_t o = 0U; o < MAT; o += TILE) {
      GlobalTensor<float> cbGm, tbGm;
      cbGm.SetGlobalBuffer(curB + off + o, TILE);
      tbGm.SetGlobalBuffer(tmpB + off + o, TILE);
      DataCopy(a, cbGm, TILE);
      DataCopy(b, tbGm, TILE);
      PipeBarrier<PIPE_ALL>();
      Add(a, a, b, TILE);
      PipeBarrier<PIPE_ALL>();
      DataCopy(cbGm, a, TILE);
      PipeBarrier<PIPE_ALL>();
      if (needM) {
        GlobalTensor<float> cmGm, tmGm;
        cmGm.SetGlobalBuffer(curM + off + o, TILE);
        tmGm.SetGlobalBuffer(tmpM + off + o, TILE);
        DataCopy(a, tmGm, TILE);
        PipeBarrier<PIPE_ALL>();
        DataCopy(cmGm, a, TILE);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Backward CP init: AIV 0 increments SHMEM gen; all AIVs cast dh0[0] -> sendB (or 0 if !hasInPrefix)
// and transpose saved M_r -> M_r^T into sendM (or 0 if zeroTransition).
__aicore__ inline void RunFsCpBwdInitAiv(
    GM_ADDR cpDh0Addr, GM_ADDR cpTransMSavedAddr,
    GM_ADDR commSend, GM_ADDR commRecv,
    uint32_t H, bool hasInPrefix, bool zeroTransition,
    uint32_t cpSize, uint32_t logicalWorker, uint32_t logicalWorkers) {
  using namespace AscendC;
  if (cpSize <= 1U || logicalWorkers == 0U || logicalWorker >= logicalWorkers) return;

  constexpr uint32_t D = 128U;
  constexpr uint32_t MAT = D * D;
  const FsCpCommLayout cl = ComputeFsCpCommLayout(H);
  if (logicalWorker == 0U) {
    (void)CpIncrementGen(commRecv, cl);
  }

  __gm__ bfloat16_t *dh0   = reinterpret_cast<__gm__ bfloat16_t *>(cpDh0Addr);  // seq 0
  __gm__ float      *mSrc  = reinterpret_cast<__gm__ float *>(cpTransMSavedAddr);
  __gm__ float      *sendM = reinterpret_cast<__gm__ float *>(commSend + cl.sendMOff);
  __gm__ float      *sendB = reinterpret_cast<__gm__ float *>(commSend + cl.sendBOff);

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // UB: srcM[128*128] (64 KiB) + dstM[128*128] (64 KiB) = 128 KiB (fits cleanly in 192 KiB UB!)
  pipe.InitBuffer(buf, 2U * MAT * sizeof(float));
  auto buf0 = buf.GetWithOffset<float>(MAT, 0U);
  auto buf1 = buf.GetWithOffset<float>(MAT, MAT * sizeof(float));

  for (uint32_t h = logicalWorker; h < H; h += logicalWorkers) {
    const uint64_t off = static_cast<uint64_t>(h) * MAT;
    // 1) sendB[h] = hasInPrefix ? float(dh0[0, h]) : 0
    GlobalTensor<float> sbGm;
    sbGm.SetGlobalBuffer(sendB + off, MAT);
    constexpr uint32_t TILE = 4096U;
    if (hasInPrefix) {
      GlobalTensor<bfloat16_t> dhGm;
      dhGm.SetGlobalBuffer(dh0 + off, MAT);
      auto bf = buf0.ReinterpretCast<bfloat16_t>();
      DataCopy(bf, dhGm, MAT);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t o = 0U; o < MAT; o += TILE) {
        Cast(buf1[o], bf[o], RoundMode::CAST_NONE, TILE);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(sbGm, buf1, MAT);
    } else {
      for (uint32_t o = 0U; o < MAT; o += TILE) {
        Duplicate(buf1[o], 0.0f, TILE);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(sbGm, buf1, MAT);
    }
    PipeBarrier<PIPE_ALL>();

    // 2) sendM[h] = zeroTransition ? 0 : transpose(mSrc[h])
    GlobalTensor<float> smGm;
    smGm.SetGlobalBuffer(sendM + off, MAT);
    if (zeroTransition) {
      for (uint32_t o = 0U; o < MAT; o += TILE) {
        Duplicate(buf1[o], 0.0f, TILE);
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(smGm, buf1, MAT);
    } else {
      GlobalTensor<float> msGm;
      msGm.SetGlobalBuffer(mSrc + off, MAT);
      DataCopy(buf0, msGm, MAT);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t r = 0U; r < D; ++r) {
        for (uint32_t c = 0U; c < D; ++c) {
          buf1.SetValue(c * D + r, buf0.GetValue(r * D + c));
        }
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(smGm, buf1, MAT);
    }
    PipeBarrier<PIPE_ALL>();
  }

  PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

#endif  // !HMC_RUNTIME_CUBE

}  // namespace MulticoreKdaFs

#endif  // HYPER_MULTICORE_COMMON_MEGA_KDA_FS_CP_SHMEM_H_

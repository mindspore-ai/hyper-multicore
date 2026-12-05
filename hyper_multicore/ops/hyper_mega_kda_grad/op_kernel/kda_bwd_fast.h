/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0.
 *
 * MegaKDA-Grad: Unified 4-Phase L2-Resident Fused Backward Engine
 * Supports CP=1 and CP>1 (allgather & prefix_sum) with dynamic core-count scaling
 * (Ascend 910B 20-AIC/40-AIV, Ascend 910C 24-AIC/48-AIV).
 *
 *   Phase B0: (CP>1) SHMEM Ready Gen-Barrier + 2N-AIV GatedRMSNorm_bwd
 *   Phase B1: N-AIC <-> 2N-AIV 1:2 FusedBwdH + (CP>1) Reverse Suffix-Scan (AllGather / Tree-Scan)
 *   Phase B2: N-AIC <-> 2N-AIV Double-Buffered L2-Ring FusedBwdIntraWyGate + Q/K L2Norm_bwd
 *   Phase B3: 2N-AIV SiLU_bwd + (CP>1) 36KB Reverse Conv Halo + ShortConv1d_bwd + Weight Reduction + Gen-Barrier
 */
#ifndef HYPER_MEGA_KDA_BWD_FAST_H
#define HYPER_MEGA_KDA_BWD_FAST_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kda_cube_raw.h"
#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/zero_transition.h"
#include "shmem.h"

namespace MulticoreKdaBwd {

using namespace AscendC;

// IO array indices (matching hyper_mega_kda_grad.cpp)
constexpr uint32_t B_DO_NORMED   = 0;
constexpr uint32_t B_Q_IN        = 1;
constexpr uint32_t B_K_IN        = 2;
constexpr uint32_t B_V_IN        = 3;
constexpr uint32_t B_G_IN        = 4;
constexpr uint32_t B_BETA_IN     = 5;
constexpr uint32_t B_G_OUT       = 6;
constexpr uint32_t B_WCONV_Q     = 7;
constexpr uint32_t B_WCONV_K     = 8;
constexpr uint32_t B_WCONV_V     = 9;
constexpr uint32_t B_A_LOG       = 10;
constexpr uint32_t B_DT_BIAS     = 11;
constexpr uint32_t B_O_NORM_W    = 12;
constexpr uint32_t B_BWD_CACHE   = 13;
constexpr uint32_t B_SEND_BUF    = 14;
constexpr uint32_t B_RECV_BUF    = 15;
constexpr uint32_t B_EVENT       = 16;
constexpr uint32_t B_VARLEN_META = 17;
constexpr uint32_t B_DQ_IN       = 18;
constexpr uint32_t B_DK_IN       = 19;
constexpr uint32_t B_DV_IN       = 20;
constexpr uint32_t B_DG_IN       = 21;
constexpr uint32_t B_DBETA_IN    = 22;
constexpr uint32_t B_DG_OUT      = 23;
constexpr uint32_t B_DW_CONV     = 24;
constexpr uint32_t B_DA_LOG      = 25;
constexpr uint32_t B_DDT_BIAS    = 26;
constexpr uint32_t B_DO_NORM_W   = 27;
constexpr uint32_t B_WORKSPACE   = 28;
constexpr uint32_t B_TILING      = 29;

// Phase B1 per-core L2 scratch (512 KB/core; also holds 4x128 KB Phase B2 scratch lanes)
constexpr uint64_t BWDH_OFF_DH       = 0ULL;               // 128*128*4 = 64 KB (FP32)
constexpr uint64_t BWDH_OFF_DHDELTA  = 64ULL * 1024ULL;    // 128*128*4 = 64 KB (FP32)
constexpr uint64_t BWDH_OFF_DVN      = 128ULL * 1024ULL;   // 64*128*4  = 32 KB (FP32)
constexpr uint64_t BWDH_OFF_NEGDVN   = 160ULL * 1024ULL;   // 64*128*4  = 32 KB (FP32)
constexpr uint64_t BWDH_CORE_BYTES   = 512ULL * 1024ULL;

// Phase B2 double-buffered L2 ring (384 KB/lane in wsBwdRingOff + 128 KB/lane in wsBwdHScratchOff)
// True FP32 Cube strip outputs (TQBK/TKNEG) paired with FP32 Cube operands (KREF/QKBREF)
// conserve sum(dG_intra)=0 to FP32 precision without BF16 quantization error!
constexpr uint64_t BWDR_SCRATCH_LANE_BYTES = 128ULL * 1024ULL;
constexpr uint64_t BWDR_SCRATCH_KREF       = 0ULL;             // (96+64)*128*4 = 80 KB (FP32)
constexpr uint64_t BWDR_SCRATCH_QKBREF_OFF = 80ULL * 1024ULL;  // 96*128*4      = 48 KB (FP32)

constexpr uint64_t BWDR_OFF_DKBG        = 0ULL;                // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_DVBETA      = 32ULL * 1024ULL;     // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_QKBREF_DIAG = 64ULL * 1024ULL;     // 128*128*4     = 64 KB (FP32, written in parallel with AIC WY!)
constexpr uint64_t BWDR_OFF_DAKKRAW     = 128ULL * 1024ULL;    // 64*64*4       = 16 KB (FP32, aliases TQBK -> disjoint from QKBREF_DIAG!)
constexpr uint64_t BWDR_OFF_TQBK        = 128ULL * 1024ULL;    // (96+128)*128*4 = 112 KB (FP32, [128K, 240K))
constexpr uint64_t BWDR_OFF_TKNEG       = 240ULL * 1024ULL;    // (96+64)*128*4  = 80 KB (FP32, [240K, 320K))
constexpr uint64_t BWDR_OFF_DASTRIP     = 320ULL * 1024ULL;    // (3072+2048)*4  = 20 KB (FP32, [320K, 340K) disjoint from TKNEG!)
constexpr uint64_t BWDR_OFF_MIXED_DAKK  = 340ULL * 1024ULL;    // 4*256*4        = 4 KB  (FP32, [340K, 344K) saved diag dAkk for mixed varlen blocks!)
constexpr uint64_t BWDR_OFF_STASH_DKNEG = 128ULL * 1024ULL;    // 64*128*4       = 32 KB (FP32, Step 2C)
constexpr uint64_t BWDR_OFF_STASH_DG    = 160ULL * 1024ULL;    // 64*128*4       = 32 KB (FP32, Step 2C)
constexpr uint64_t BWDR_OFF_INTRAGATE   = 192ULL * 1024ULL;    // 64*128*4       = 32 KB (FP32, Step 2C / fallback)
constexpr uint64_t BWDR_LANE_BYTES      = 384ULL * 1024ULL;
constexpr uint64_t BWDR_SLOT_BYTES      = 2ULL * BWDR_LANE_BYTES;
constexpr uint64_t BWDR_CORE_BYTES      = 2ULL * BWDR_SLOT_BYTES;

__aicore__ inline float BitsToFloatBwd(uint32_t u) {
  union { uint32_t i; float f; } v;
  v.i = u;
  return v.f;
}

// ---------------------------------------------------------------------------
// SHMEM helpers (generation-separated dissemination barrier + put_signal)
// ---------------------------------------------------------------------------
__aicore__ inline int32_t BwdShmemGenBarrier(uint32_t wid, GM_ADDR evBuf, uint64_t eventCounterBytes,
                                             uint32_t cpSize, uint32_t cpRank, bool isCompletion) {
  int32_t gen = 1;
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (wid == 0U && cpSize > 1U) {
    constexpr uint64_t kStride = 16ULL;  // 64B cache line
    const uint64_t totalInts = eventCounterBytes / 4ULL;
    const uint64_t base = totalInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * kStride;
    __gm__ int32_t *ready = reinterpret_cast<__gm__ int32_t *>(evBuf) + base;
    if (isCompletion) {
      ready += static_cast<uint64_t>(cpSize + 1U) * kStride;
    }
    GlobalTensor<int32_t> st;
    st.SetGlobalBuffer(ready, static_cast<uint32_t>((cpSize + 1U) * kStride));
    const uint32_t genIdx = cpSize * kStride;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 64);
    LocalTensor<int32_t> lv = buf.Get<int32_t>();
    DataCopy(lv, st[genIdx], 8);
    PipeBarrier<PIPE_ALL>();
    gen = lv.GetValue(0) + 1;
    lv.SetValue(0, gen);
    PipeBarrier<PIPE_ALL>();
    DataCopy(st[genIdx], lv, 8);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();

    uint32_t round = 0U;
    for (uint32_t dist = 1U; dist < cpSize; dist <<= 1, ++round) {
      const int target = static_cast<int>((cpRank + dist) % cpSize);
      __gm__ int32_t *rSig = ready + static_cast<uint64_t>(round) * kStride;
      aclshmemx_signal_op(rSig, gen, ACLSHMEM_SIGNAL_SET, target);
      aclshmem_signal_wait_until(rSig, ACLSHMEM_CMP_GE, gen);
    }
  }
#else
  (void)wid; (void)evBuf; (void)eventCounterBytes; (void)cpSize; (void)cpRank; (void)isCompletion;
#endif
  return gen;
}

__aicore__ inline int32_t BwdReadReadyGen(uint32_t wid, GM_ADDR evBuf, uint64_t eventCounterBytes, uint32_t cpSize) {
  int32_t gen = 1;
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (cpSize > 1U) {
    constexpr uint64_t kStride = 16ULL;
    const uint64_t totalInts = eventCounterBytes / 4ULL;
    const uint64_t base = totalInts - 2ULL * static_cast<uint64_t>(cpSize + 1U) * kStride;
    GlobalTensor<int32_t> st;
    st.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(evBuf) + base,
                       static_cast<uint32_t>((cpSize + 1U) * kStride));
    const uint32_t genIdx = cpSize * kStride;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 64);
    LocalTensor<int32_t> lv = buf.Get<int32_t>();
    DataCopy(lv, st[genIdx], 8);
    PipeBarrier<PIPE_ALL>();
    gen = lv.GetValue(0);
    pipe.Destroy();
  }
#endif
  (void)wid;
  return gen;
}

__aicore__ inline void BwdShmemPutSet(GM_ADDR recvBuf, GM_ADDR sendBuf, GM_ADDR evBuf,
                                      int64_t sigIdx, int32_t sigVal,
                                      int64_t dstByteOff, int64_t srcByteOff,
                                      int64_t numBytes, int64_t dstRank, bool doSignal) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  aclshmem_putmem_nbi(reinterpret_cast<__gm__ uint8_t *>(recvBuf) + dstByteOff,
                      reinterpret_cast<__gm__ uint8_t *>(sendBuf) + srcByteOff,
                      static_cast<size_t>(numBytes), static_cast<int>(dstRank));
  aclshmem_quiet();
  if (doSignal) {
    aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(evBuf) + sigIdx,
                        sigVal, ACLSHMEM_SIGNAL_SET, static_cast<int>(dstRank));
  }
#else
  (void)recvBuf; (void)sendBuf; (void)evBuf; (void)sigIdx; (void)sigVal;
  (void)dstByteOff; (void)srcByteOff; (void)numBytes; (void)dstRank; (void)doSignal;
#endif
}

// ---------------------------------------------------------------------------
// Phase B0 (AIV): 2N-AIV GatedRMSNorm_bwd -> d_g_out, wsDO (head-chunk), partial d_o_norm_w
// ---------------------------------------------------------------------------
__aicore__ inline void RunPhaseB0RmsNormBwd(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t D = H * d;
    constexpr uint32_t R = 32U;
    const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(d));
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    __gm__ bfloat16_t *doNormAll = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DO_NORMED]);
    __gm__ bfloat16_t *gOutAll   = reinterpret_cast<__gm__ bfloat16_t *>(io[B_G_OUT]);
    __gm__ bfloat16_t *dgOutAll  = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DG_OUT]);
    __gm__ bfloat16_t *oAttnAll  = reinterpret_cast<__gm__ bfloat16_t *>(io[B_BWD_CACHE] + cacheL.oAttnOff);
    __gm__ float *oRstdAll       = reinterpret_cast<__gm__ float *>(io[B_BWD_CACHE] + cacheL.oRstdOff);
    __gm__ float *dOAll          = reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsDOOff);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uWNorm    = 0;
    const uint32_t uDwAcc    = uWNorm + d * 4U;
    const uint32_t uRstd     = uDwAcc + d * 4U;
    const uint32_t uCVec     = uRstd + 128U;
    const uint32_t uRstdBrcb = uCVec + 128U;       // 32*8*4 = 1024 B (kept live -> single Brcb!)
    const uint32_t uCBrcb    = uRstdBrcb + 1024U;  // 32*8*4 = 1024 B
    const uint32_t uDoBf     = 3584U;
    const uint32_t uGoBf     = uDoBf + R * d * 2U;
    const uint32_t uOaBf     = uGoBf + R * d * 2U;
    const uint32_t uDoFp     = uOaBf + R * d * 2U;
    const uint32_t uGoFp     = uDoFp + R * d * 4U;
    const uint32_t uOaFp     = uGoFp + R * d * 4U;
    const uint32_t uTmp      = uOaFp + R * d * 4U;
    pipe.InitBuffer(buf, uTmp + R * d * 4U + 64U);

    LocalTensor<float> wNormFp   = buf.GetWithOffset<float>(d, uWNorm);
    LocalTensor<float> dwAcc     = buf.GetWithOffset<float>(d, uDwAcc);
    LocalTensor<float> rstdVec   = buf.GetWithOffset<float>(R, uRstd);
    LocalTensor<float> cVec      = buf.GetWithOffset<float>(R, uCVec);
    LocalTensor<float> rstdBrcb  = buf.GetWithOffset<float>(R * 8U, uRstdBrcb);
    LocalTensor<float> cBrcb     = buf.GetWithOffset<float>(R * 8U, uCBrcb);
    LocalTensor<bfloat16_t> doBf = buf.GetWithOffset<bfloat16_t>(R * d, uDoBf);
    LocalTensor<bfloat16_t> goBf = buf.GetWithOffset<bfloat16_t>(R * d, uGoBf);
    LocalTensor<bfloat16_t> oaBf = buf.GetWithOffset<bfloat16_t>(R * d, uOaBf);
    LocalTensor<float> doFp      = buf.GetWithOffset<float>(R * d, uDoFp);
    LocalTensor<float> goFp      = buf.GetWithOffset<float>(R * d, uGoFp);
    LocalTensor<float> oaFp      = buf.GetWithOffset<float>(R * d, uOaFp);
    LocalTensor<float> tmp       = buf.GetWithOffset<float>(R * d, uTmp);

    {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_O_NORM_W]), d);
      DataCopy(doBf, wGm, d);
      Duplicate(dwAcc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      Cast(wNormFp, doBf, RoundMode::CAST_NONE, d);
      PipeBarrier<PIPE_V>();
    }

    const uint16_t blockLen = static_cast<uint16_t>((d * 2U) / 32U);
    const uint16_t stride = static_cast<uint16_t>(((D - d) * 2U) / 32U);
    const uint32_t totalBlks = H * numChunks * 2U;
    const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
    const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
    const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    const DataCopyParams strP{R, blockLen, stride, 0};
    const DataCopyParams outP{R, blockLen, 0, stride};

    for (uint32_t blk = wid; blk < totalBlks; blk += numAiv) {
      const uint32_t half = blk & 1U;
      const uint32_t hcIdx = blk >> 1;
      const uint32_t h = hcIdx / numChunks;
      const uint32_t c = hcIdx % numChunks;
      const uint64_t rAbs = static_cast<uint64_t>(c) * C + half * R;
      const uint64_t rowOff = rAbs * D + static_cast<uint64_t>(h) * d;
      const uint64_t hcOff = (static_cast<uint64_t>(hcIdx) * C + half * R) * d;

      GlobalTensor<bfloat16_t> doGm, goGm, oaGm, dgoGm;
      GlobalTensor<float> rsGm, doOutGm;
      doGm.SetGlobalBuffer(doNormAll + rowOff, static_cast<uint64_t>(R) * D);
      goGm.SetGlobalBuffer(gOutAll + rowOff, static_cast<uint64_t>(R) * D);
      dgoGm.SetGlobalBuffer(dgOutAll + rowOff, static_cast<uint64_t>(R) * D);
      oaGm.SetGlobalBuffer(oAttnAll + hcOff, R * d);
      doOutGm.SetGlobalBuffer(dOAll + hcOff, R * d);
      rsGm.SetGlobalBuffer(oRstdAll + static_cast<uint64_t>(h) * S + rAbs, R);

      DataCopy(doBf, doGm, strP);
      DataCopy(goBf, goGm, strP);
      DataCopy(oaBf, oaGm, R * d);
      DataCopy(rstdVec, rsGm, R);
      PipeBarrier<PIPE_ALL>();

      Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
      Cast(goFp, goBf, RoundMode::CAST_NONE, R * d);
      Cast(oaFp, oaBf, RoundMode::CAST_NONE, R * d);
      Brcb(rstdBrcb, rstdVec, static_cast<uint8_t>(R / 8U), {1, 8});
      PipeBarrier<PIPE_V>();

      // Compute o_norm = oaFp * rstd ONCE in-place into oaFp, while computing sigmoid(goFp) via Reciprocal
      Mul(oaFp, oaFp, rstdBrcb, 64, R, scaleP);
      Mul(oaFp[64], oaFp[64], rstdBrcb, 64, R, scaleP);
      Muls(goFp, goFp, -1.0f, R * d);
      PipeBarrier<PIPE_V>();
      Mins(goFp, goFp, 80.0f, R * d);
      Mul(tmp, oaFp, wNormFp, 64, R, wMul);
      Mul(tmp[64], oaFp[64], wNormFp[64], 64, R, wMul);
      PipeBarrier<PIPE_V>();
      Maxs(goFp, goFp, -80.0f, R * d);
      Cast(oaBf, tmp, RoundMode::CAST_RINT, R * d);
      PipeBarrier<PIPE_V>();
      Exp(goFp, goFp, R * d);
      Cast(tmp, oaBf, RoundMode::CAST_NONE, R * d);
      PipeBarrier<PIPE_V>();
      Adds(goFp, goFp, 1.0f, R * d);
      Mul(tmp, tmp, doFp, R * d);
      PipeBarrier<PIPE_V>();
      Cast(oaBf, tmp, RoundMode::CAST_RINT, R * d);
      PipeBarrier<PIPE_V>();
      Duplicate(tmp, 1.0f, R * d);
      PipeBarrier<PIPE_V>();
      Div(goFp, tmp, goFp, R * d);
      PipeBarrier<PIPE_V>();
      Cast(goBf, goFp, RoundMode::CAST_RINT, R * d);
      Cast(tmp, oaBf, RoundMode::CAST_NONE, R * d);
      PipeBarrier<PIPE_V>();
      Cast(goFp, goBf, RoundMode::CAST_NONE, R * d);
      PipeBarrier<PIPE_V>();

      // Multiply backward -> BF16 d_sigmoid and BF16 d_rmsnorm
      Mul(tmp, tmp, goFp, R * d);
      Mul(doFp, doFp, goFp, R * d);
      PipeBarrier<PIPE_V>();
      Cast(doBf, doFp, RoundMode::CAST_RINT, R * d);
      Muls(goFp, goFp, -1.0f, R * d);
      PipeBarrier<PIPE_V>();
      Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
      Adds(goFp, goFp, 1.0f, R * d);
      PipeBarrier<PIPE_V>();
      Mul(tmp, tmp, goFp, R * d);
      PipeBarrier<PIPE_V>();
      Cast(goBf, tmp, RoundMode::CAST_RINT, R * d);
      PipeBarrier<PIPE_ALL>();

      // Fire dgoGm MTE3 store and overlap with dw_norm + RMSNorm_bwd (goBf unused until next blk!)
      DataCopy(dgoGm, goBf, outP);

      // dw_norm += sum_r(do_hat * o_norm) using cached oaFp = o_norm
      Mul(tmp, doFp, oaFp, R * d);
      PipeBarrier<PIPE_V>();
      Mul(doFp, doFp, wNormFp, 64, R, wMul);
      Mul(doFp[64], doFp[64], wNormFp[64], 64, R, wMul);
      for (uint32_t st = 16U; st >= 1U; st >>= 1) {
        Add(tmp, tmp, tmp[st * d], st * d);
        PipeBarrier<PIPE_V>();
      }
      Add(dwAcc, dwAcc, tmp, d);
      PipeBarrier<PIPE_V>();

      // d_o_attn = (dw_do - mean_d(dw_do * o_norm) * o_norm) * rstd
      Mul(tmp, doFp, oaFp, R * d);
      PipeBarrier<PIPE_V>();
      Add(tmp, tmp, tmp[64], 64, R, foldP);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(cVec, tmp, 64, static_cast<int32_t>(R), 1, 1, 16);
      PipeBarrier<PIPE_V>();
      Muls(cVec, cVec, invD, R);
      PipeBarrier<PIPE_V>();
      Brcb(cBrcb, cVec, static_cast<uint8_t>(R / 8U), {1, 8});
      PipeBarrier<PIPE_V>();

      Mul(tmp, oaFp, cBrcb, 64, R, scaleP);
      Mul(tmp[64], oaFp[64], cBrcb, 64, R, scaleP);
      PipeBarrier<PIPE_V>();
      Sub(doFp, doFp, tmp, R * d);
      PipeBarrier<PIPE_V>();
      Mul(doFp, doFp, rstdBrcb, 64, R, scaleP);
      Mul(doFp[64], doFp[64], rstdBrcb, 64, R, scaleP);
      PipeBarrier<PIPE_V>();
      Cast(doBf, doFp, RoundMode::CAST_RINT, R * d);
      PipeBarrier<PIPE_V>();
      Cast(doFp, doBf, RoundMode::CAST_NONE, R * d);
      PipeBarrier<PIPE_ALL>();
      DataCopy(doOutGm, doFp, R * d);
      PipeBarrier<PIPE_ALL>();
    }

    GlobalTensor<float> pnGm;
    pnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialNormOff) + wid * d, d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(pnGm, dwAcc, d);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

// ---------------------------------------------------------------------------
// Phase B1 (AIC + AIV 1:2): FusedBwdH (supports summaryOnly for CP>2 middle ranks)
// ---------------------------------------------------------------------------
__aicore__ inline void RunPhaseB1BwdHAic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                         bool summaryOnly, bool paired = false, uint32_t singleHead = 0xFFFFFFFFU) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    const uint32_t slots = paired ? 2U : 1U;
    GM_ADDR scratch = paired ? ws + t->wsBwdRingOff + core * BWDR_CORE_BYTES
                             : ws + t->wsBwdHScratchOff + core * BWDH_CORE_BYTES;
    // Per-slot persistent L1 bank holds dO (32KB) + H_c (64KB) = 96KB;
    // shared transient L1 scratch holds 144KB (Loop 1: Aqk+Kg+DH+Vnew, Loop 2: Qg+W+NegDvn).
    // Total L1 <= 2*96KB + 144KB = 336KB < 512KB!
    constexpr uint32_t l1KeepBytes = 96U * 1024U;
    const uint32_t l1TmpOff = slots * l1KeepBytes;
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(l1TmpOff + 144U * 1024U, 32 * 1024, 64 * 1024, 64 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();
    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = firstHead; h < end; h += slots * numCube) {
      for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const uint32_t keep = slot * l1KeepBytes;
          const uint32_t flag = 4U * slot;
          const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
          GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
          auto l1DO   = cube.L1AtFp32(keep);                 // 32 KB
          auto l1Hc   = cube.L1AtFp32(keep + 32U * 1024U);   // 64 KB
          auto l1Aqk  = cube.L1AtFp32(l1TmpOff);             // 16 KB
          auto l1Kg   = cube.L1AtFp32(l1TmpOff + 16U * 1024U);  // 32 KB
          auto l1DH   = cube.L1AtFp32(l1TmpOff + 48U * 1024U);  // 64 KB
          auto l1Vnew = cube.L1AtFp32(l1TmpOff + 112U * 1024U); // 32 KB
          GlobalTensor<float> dhGm, dvnScGm;
          dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DH), d * d);
          dvnScGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DVN), C * d);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag);

          GlobalTensor<float> doGm, aqkGm, kgGm, vnGm, hcGm;
          doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
          aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aqkOff) + hcIdx * C * C, C * C);
          kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.kgOff) + hcIdx * C * d, C * d);

          cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1Aqk, aqkGm, 64, 64, 64, 64);
          cube.CopyGmToL1NzFp32(l1Kg, kgGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1DH, dhGm, d, d, d, d);
          if (!summaryOnly) {
            vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
            hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) + hcIdx * d * d, d * d);
            cube.CopyGmToL1NzFp32(l1Vnew, vnGm, 64, d, d, 64);
            cube.CopyGmToL1NzFp32(l1Hc, hcGm, d, d, d, d);
          }
          cube.WaitMte2ToMte1();

          // 1+2. dv_new = Aqk^T @ dO + kg @ dH
          cube.LoadL0A_Trans_Fp32(A, l1Aqk, 64, 64, 64, 64);
          cube.LoadL0B_NoT_Fp32(B, l1DO, 64, d, 64, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
          cube.WaitMToMte1();

          cube.LoadL0A_NoT_Fp32(A, l1Kg, 64, d, 64);
          cube.LoadL0B_NoT_Fp32(B, l1DH, d, d, d, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 64, d, d, false);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(dvnScGm, C0, 64, d, d);
          if (!summaryOnly) {
            GlobalTensor<float> dvnOutGm;
            dvnOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDvNewOff) + hcIdx * C * d, C * d);
            cube.StoreFp32Gm(dvnOutGm, C0, 64, d, d);
          }
          cube.WaitFixToM();
          CrossCoreSetFlag<0x2, PIPE_FIX>(flag + 1U);

          if (!summaryOnly) {
            GlobalTensor<float> dAqkGm, dqgGm, dkgGm;
            dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
            dqgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDqgOff) + hcIdx * C * d, C * d);
            dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);

            // 3. dAqk = dO @ V_new^T
            cube.LoadL0A_NoT_Fp32(A, l1DO, 64, d, 64);
            cube.LoadL0B_Trans_Fp32(B, l1Vnew, d, 64);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 64, 64, d, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(dAqkGm, C0, 64, 64, 64);
            cube.WaitFixToM();

            // 4. dqg = dO @ H_c^T
            cube.LoadL0A_NoT_Fp32(A, l1DO, 64, d, 64);
            cube.LoadL0B_Trans_Fp32(B, l1Hc, d, d);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 64, d, d, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(dqgGm, C0, 64, d, d);
            cube.WaitFixToM();

            // 5. dkg = V_new @ dH^T
            cube.LoadL0A_NoT_Fp32(A, l1Vnew, 64, d, 64);
            cube.LoadL0B_Trans_Fp32(B, l1DH, d, d);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 64, d, d, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(dkgGm, C0, 64, d, d);
            cube.WaitFixToM();
          }
          cube.WaitMte1ToMte2();
        }
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const uint32_t keep = slot * l1KeepBytes;
          const uint32_t flag = 4U * slot;
          const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
          GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
          auto l1DO     = cube.L1AtFp32(keep);                 // 32 KB
          auto l1Hc     = cube.L1AtFp32(keep + 32U * 1024U);   // 64 KB
          auto l1Qg     = cube.L1AtFp32(l1TmpOff);             // 32 KB
          auto l1W      = cube.L1AtFp32(l1TmpOff + 32U * 1024U); // 32 KB
          auto l1NegDvn = cube.L1AtFp32(l1TmpOff + 64U * 1024U); // 32 KB
          GlobalTensor<float> qgGm, wGm, negDvnGm, dhDeltaGm;
          qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.qgOff) + hcIdx * C * d, C * d);
          wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.wOff) + hcIdx * C * d, C * d);
          negDvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_NEGDVN), C * d);
          dhDeltaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA), d * d);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 2U);
          cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
          cube.CopyGmToL1NzFp32(l1NegDvn, negDvnGm, 64, d, d, 64);
          cube.WaitMte2ToMte1();

          if (!summaryOnly) {
            // 6. dw = (-dv_new) @ H_c^T
            GlobalTensor<float> dwGm;
            dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + hcIdx * C * d, C * d);
            cube.LoadL0A_NoT_Fp32(A, l1NegDvn, 64, d, 64);
            cube.LoadL0B_Trans_Fp32(B, l1Hc, d, d);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 64, d, d, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(dwGm, C0, 64, d, d);
            cube.WaitFixToM();
          }

          // 7+8. dH_delta = qg^T @ dO + w^T @ (-dv_new)
          cube.LoadL0A_Trans_Fp32(A, l1Qg, d, 64, 64, d);
          cube.LoadL0B_NoT_Fp32(B, l1DO, 64, d, 64, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, d, d, 64, true);
          cube.WaitMToMte1();

          cube.LoadL0A_Trans_Fp32(A, l1W, d, 64, 64, d);
          cube.LoadL0B_NoT_Fp32(B, l1NegDvn, 64, d, 64, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, d, d, 64, false);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(dhDeltaGm, C0, d, d, d);
          cube.WaitFixToM();
          cube.WaitMte1ToMte2();

          CrossCoreSetFlag<0x2, PIPE_FIX>(flag + 3U);
        }
      }
    }
    cube.Destroy();
  }
}

__aicore__ inline void RunPhaseB1BwdHAiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                         bool initFromExcl, bool publishSummary, bool summaryOnly, bool paired = false,
                                         uint32_t singleHead = 0xFFFFFFFFU, bool lean = false, GM_ADDR initial = nullptr,
                                         bool summaryInSend = false) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t halfD = d >> 1;
    const uint32_t halfC = C >> 1;
    const uint32_t sRowOff = sub * halfD;
    const uint32_t vRowOff = sub * halfC;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    const uint32_t slots = paired ? 2U : 1U;
    const bool keepLocalSummary = !summaryInSend && (!lean || t->cpMode == 2U);
    GM_ADDR scratch = paired ? ws + t->wsBwdRingOff + core * BWDR_CORE_BYTES
                             : ws + t->wsBwdHScratchOff + core * BWDH_CORE_BYTES;
    GM_ADDR initialState = initial != nullptr ? initial : ws + t->wsRevExclOff;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uDH    = 0;
    const uint32_t uB1    = uDH + slots * halfD * d * 4U;
    const uint32_t uB2    = uB1 + halfD * d * 4U;
    const uint32_t uExpG  = uB2 + halfD * d * 4U;
    const uint32_t uDgVec = uExpG + 256U;
    const uint32_t uBrcb  = uDgVec + 256U;
    pipe.InitBuffer(buf, uBrcb + halfD * 8U * 4U + 64U);

    LocalTensor<float> b1      = buf.GetWithOffset<float>(halfD * d, uB1);
    LocalTensor<float> b2      = buf.GetWithOffset<float>(halfD * d, uB2);
    LocalTensor<float> expG    = buf.GetWithOffset<float>(halfD, uExpG);
    LocalTensor<float> dgVec   = buf.GetWithOffset<float>(halfD, uDgVec);
    LocalTensor<float> brcb    = buf.GetWithOffset<float>(halfD * 8U, uBrcb);

    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = firstHead; h < end; h += slots * numCube) {
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const uint32_t flag = 4U * slot;
        const uint64_t hStateOff = (static_cast<uint64_t>(h + slot * numCube) * d + sRowOff) * d;
        auto dHUb = buf.GetWithOffset<float>(halfD * d, uDH + slot * halfD * d * 4U);
        auto *dhPtr = reinterpret_cast<__gm__ float *>(scratch + slot * BWDH_CORE_BYTES + BWDH_OFF_DH);
        if (initFromExcl) {
          GlobalTensor<float> exGm;
          exGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState) + hStateOff, halfD * d);
          DataCopy(dHUb, exGm, halfD * d);
          PipeBarrier<PIPE_ALL>();
        } else {
          Duplicate(dHUb, 0.0f, halfD * d);
          PipeBarrier<PIPE_ALL>();
        }
        {
          GlobalTensor<float> dhGm;
          dhGm.SetGlobalBuffer(dhPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
          DataCopy(dhGm, dHUb, halfD * d);
          PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(flag);
      }

      for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const uint32_t flag = 4U * slot;
          const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
          GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
          auto dHUb = buf.GetWithOffset<float>(halfD * d, uDH + slot * halfD * d * 4U);
          auto *dvnPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DVN);
          auto *negDvnPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_NEGDVN);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 1U);
          {
            GlobalTensor<float> srcVn, dstNeg;
            srcVn.SetGlobalBuffer(dvnPtr + vRowOff * d, halfC * d);
            dstNeg.SetGlobalBuffer(negDvnPtr + vRowOff * d, halfC * d);
            DataCopy(b1, srcVn, halfC * d);
            PipeBarrier<PIPE_ALL>();
            Muls(b1, b1, -1.0f, halfC * d);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dstNeg, b1, halfC * d);
            PipeBarrier<PIPE_ALL>();
          }
          CrossCoreSetFlag<0x2, PIPE_MTE3>(flag + 2U);

          if (!summaryOnly) {
            GlobalTensor<float> hcGm, dgGm;
            hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) +
                                     (hcIdx * d + sRowOff) * d,
                                 halfD * d);
            dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDgammaOff) + hcIdx * d + sRowOff, halfD);
            DataCopy(b2, hcGm, halfD * d);
            PipeBarrier<PIPE_ALL>();
            Mul(b2, b2, dHUb, halfD * d);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
            Add(b2, b2, b2[64], 64, static_cast<uint8_t>(halfD), foldP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dgVec, b2, 64, static_cast<int32_t>(halfD), 1, 1, 16);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dgGm, dgVec, halfD);
            PipeBarrier<PIPE_ALL>();
          }
        }
        for (uint32_t slot = 0; slot < slots; ++slot) {
          const uint32_t flag = 4U * slot;
          const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
          const uint64_t hStateOff = (static_cast<uint64_t>(h + slot * numCube) * d + sRowOff) * d;
          GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
          auto dHUb = buf.GetWithOffset<float>(halfD * d, uDH + slot * halfD * d * 4U);
          auto *dhPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DH);
          auto *dhDeltaPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA);
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 3U);

          if (ci > 0 || publishSummary) {
            GlobalTensor<float> egGm, dsGm;
            egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d + sRowOff, halfD);
            dsGm.SetGlobalBuffer(dhDeltaPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
            DataCopy(expG, egGm, halfD);
            DataCopy(b1, dsGm, halfD * d);
            PipeBarrier<PIPE_ALL>();

            Brcb(brcb, expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams sScale{1, 1, 0, 16, 16, 1};
            Mul(dHUb, dHUb, brcb, 64, static_cast<uint8_t>(halfD), sScale);
            Mul(dHUb[64], dHUb[64], brcb, 64, static_cast<uint8_t>(halfD), sScale);
            PipeBarrier<PIPE_V>();
            Add(dHUb, dHUb, b1, halfD * d);
            PipeBarrier<PIPE_ALL>();

            if (ci > 0) {
              GlobalTensor<float> dhGm;
              dhGm.SetGlobalBuffer(dhPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
              DataCopy(dhGm, dHUb, halfD * d);
              PipeBarrier<PIPE_ALL>();
              CrossCoreSetFlag<0x2, PIPE_MTE3>(flag);
            } else {
              GlobalTensor<float> selfDGm, sendDGm;
              selfDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRevSelfOff) + hStateOff, halfD * d);
              sendDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_SEND_BUF] + t->sendScanOff) + hStateOff,
                                      halfD * d);
              PipeBarrier<PIPE_ALL>();
              if (keepLocalSummary) {
                DataCopy(selfDGm, dHUb, halfD * d);
              }
              DataCopy(sendDGm, dHUb, halfD * d);
              if (summaryOnly) {
                GlobalTensor<float> srcAGm, selfAGm, sendAGm;
                srcAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aRankOff) + hStateOff, halfD * d);
                selfAGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float *>(ws + t->wsRevSelfOff + t->scanHalfBytes) + hStateOff, halfD * d);
                sendAGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float *>(io[B_SEND_BUF] + t->sendScanOff + t->scanHalfBytes) + hStateOff,
                    halfD * d);
                DataCopy(b1, srcAGm, halfD * d);
                PipeBarrier<PIPE_ALL>();
                if (keepLocalSummary) {
                  DataCopy(selfAGm, b1, halfD * d);
                }
                DataCopy(sendAGm, b1, halfD * d);
              }
              PipeBarrier<PIPE_ALL>();
            }
          }
        }
      }
    }
    pipe.Destroy();
  }
}

// ---------------------------------------------------------------------------
// Phase B1.5: 1:2 Cube-Accelerated Reverse State Merge
// ---------------------------------------------------------------------------
__aicore__ inline void RunBwdMatmul128Aic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                          GM_ADDR lhsBase, GM_ADDR rhsBase, bool transLhs,
                                          uint32_t singleHead = 0xFFFFFFFFU, uint32_t *cycles = nullptr) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t matrix = d * d;
    const uint32_t fpBytes = matrix * sizeof(float);
    GM_ADDR ws = io[B_WORKSPACE];

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(2U * fpBytes, fpBytes, fpBytes, fpBytes);
    auto l1A = cube.L1AtFp32(0);
    auto l1B = cube.L1AtFp32(fpBytes);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = firstHead; h < end; h += numCube) {
      const uint64_t headOff = static_cast<uint64_t>(h) * matrix;
      GM_ADDR tmpBase = ws + t->wsRevTmpOff + static_cast<uint64_t>(h) * 3ULL * fpBytes;
      GlobalTensor<float> outGm, lhsGm, rhsGm;
      outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase), matrix);
      lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lhsBase) + headOff, matrix);
      rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rhsBase) + headOff, matrix);

      const uint32_t wait = cycles ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
      if (cycles) PipeBarrier<PIPE_ALL>();
      const uint32_t begin = cycles ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
      cube.CopyGmToL1NzFp32(l1A, lhsGm, d, d, d, d);
      cube.CopyGmToL1NzFp32(l1B, rhsGm, d, d, d, d);
      cube.WaitMte2ToMte1();
      if (transLhs) {
        cube.LoadL0A_Trans_Fp32(A, l1A, d, d, d, d);
      } else {
        cube.LoadL0A_NoT_Fp32(A, l1A, d, d, d);
      }
      cube.LoadL0B_NoT_Fp32(B, l1B, d, d, d, d);
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C0, A, B, d, d, d, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(outGm, C0, d, d, d);
      cube.WaitFixToM();
      cube.WaitMte1ToMte2();
      CrossCoreSetFlag<0x2, PIPE_FIX>(1);
      if (cycles) {
        PipeBarrier<PIPE_ALL>();
        const uint32_t endCycle = static_cast<uint32_t>(GetSystemCycle());
        cycles[0] += begin - wait;
        cycles[1] += endCycle - begin;
      }
    }
    cube.Destroy();
  }
}

__aicore__ inline void RunBwdMatmul128Aiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                          GM_ADDR lhsBase, GM_ADDR rhsBase, GM_ADDR addBase, GM_ADDR dstBase, uint32_t singleHead = 0xFFFFFFFFU) {
  (void)lhsBase;
  (void)rhsBase;
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t halfD = d >> 1;
    GM_ADDR ws = io[B_WORKSPACE];

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, halfD * d * 4U * 2U + 64U);
    LocalTensor<float> f1 = buf.GetWithOffset<float>(halfD * d, 0);
    LocalTensor<float> f2 = buf.GetWithOffset<float>(halfD * d, halfD * d * 4U);

    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = firstHead; h < end; h += numCube) {
      const uint64_t hOff = (static_cast<uint64_t>(h) * d + sub * halfD) * d;
      GM_ADDR tmpBase = ws + t->wsRevTmpOff + static_cast<uint64_t>(h) * 3ULL * d * d * 4ULL;
      GlobalTensor<float> outTmpGm, addGm, dstGm;
      outTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase) + sub * halfD * d, halfD * d);
      dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dstBase) + hOff, halfD * d);

      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
      DataCopy(f1, outTmpGm, halfD * d);
      if (addBase != nullptr) {
        addGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(addBase) + hOff, halfD * d);
        DataCopy(f2, addGm, halfD * d);
        PipeBarrier<PIPE_ALL>();
        Add(f1, f1, f2, halfD * d);
        PipeBarrier<PIPE_V>();
      } else {
        PipeBarrier<PIPE_ALL>();
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(dstGm, f1, halfD * d);
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

// D' = A_local^T D_peer + D_local and A' = A_peer A_local read FP32 GM directly into L1.
__aicore__ inline void RunBwdStatePairAic(
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, GM_ADDR local, GM_ADDR peer, uint32_t h, uint32_t *cycles) {
  if ASCEND_IS_AIC {
    const uint32_t d = t->headDim;
    const uint32_t matrix = d * d;
    const uint32_t fpBytes = matrix * sizeof(float);
    const uint64_t headOff = static_cast<uint64_t>(h) * matrix;
    GM_ADDR tmp = io[B_WORKSPACE] + t->wsRevTmpOff + static_cast<uint64_t>(h) * 3U * fpBytes;
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(3U * fpBytes, fpBytes, fpBytes, fpBytes);
    auto localA = cube.L1AtFp32(0);
    auto peerD  = cube.L1AtFp32(fpBytes);
    auto peerA  = cube.L1AtFp32(2U * fpBytes);
    auto l0a = cube.L0AFp32();
    auto l0b = cube.L0BFp32();
    auto l0c = cube.L0C();
    const uint32_t wait = cycles ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    if (cycles) PipeBarrier<PIPE_ALL>();
    const uint32_t begin = cycles ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
    GlobalTensor<float> localAGm, peerDGm, peerAGm;
    localAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(local + t->scanHalfBytes) + headOff, matrix);
    peerDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(peer) + headOff, matrix);
    peerAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(peer + t->scanHalfBytes) + headOff, matrix);
    cube.CopyGmToL1NzFp32(localA, localAGm, d, d, d, d);
    cube.CopyGmToL1NzFp32(peerD, peerDGm, d, d, d, d);
    cube.CopyGmToL1NzFp32(peerA, peerAGm, d, d, d, d);
    cube.WaitMte2ToMte1();
    for (uint32_t result = 0; result < 2U; ++result) {
      if (result == 0U) {
        cube.LoadL0A_Trans_Fp32(l0a, localA, d, d, d, d);
        cube.LoadL0B_NoT_Fp32(l0b, peerD, d, d, d, d);
      } else {
        cube.LoadL0A_NoT_Fp32(l0a, peerA, d, d, d);
        cube.LoadL0B_NoT_Fp32(l0b, localA, d, d, d, d);
      }
      cube.WaitMte1ToM();
      cube.RunMmadFp32(l0c, l0a, l0b, d, d, d, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      GlobalTensor<float> output;
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmp + result * fpBytes), matrix);
      cube.StoreFp32Gm(output, l0c, d, d, d);
      cube.WaitFixToM();
    }
    cube.WaitMte1ToMte2();
    CrossCoreSetFlag<0x2, PIPE_FIX>(1);
    if (cycles) {
      PipeBarrier<PIPE_ALL>();
      const uint32_t end = static_cast<uint32_t>(GetSystemCycle());
      cycles[0] += begin - wait;
      cycles[1] += end - begin;
    }
    cube.Destroy();
  }
}

__aicore__ inline void RunBwdStatePairAiv(uint32_t wid, GM_ADDR *io,
    const HyperMegaKdaGradTilingData *t, GM_ADDR local, GM_ADDR peer, uint32_t h) {
  (void)peer;
  if ASCEND_IS_AIV {
    const uint32_t d = t->headDim;
    const uint32_t matrix = d * d;
    const uint32_t half = matrix / 2U;
    const uint32_t row = (wid & 1U) * half;
    const uint32_t fpBytes = matrix * sizeof(float);
    const uint64_t head = static_cast<uint64_t>(h) * matrix;
    GM_ADDR tmp = io[B_WORKSPACE] + t->wsRevTmpOff + static_cast<uint64_t>(h) * 3U * fpBytes;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t fpTileBytes = half * sizeof(float);
    pipe.InitBuffer(buf, 3U * fpTileBytes + 64U);
    auto values = buf.GetWithOffset<float>(3U * half, 0);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
    GlobalTensor<float> outD, outA, localD, localA;
    outD.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmp) + row, half);
    outA.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmp + fpBytes) + row, half);
    localD.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(local) + head + row, half);
    localA.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(local + t->scanHalfBytes) + head + row, half);
    DataCopy(values, outD, half);
    DataCopy(values[half], localD, half);
    DataCopy(values[2U * half], outA, half);
    PipeBarrier<PIPE_ALL>();
    Add(values, values, values[half], half);
    PipeBarrier<PIPE_ALL>();
    DataCopy(localD, values, half);
    DataCopy(localA, values[2U * half], half);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
  }
}

__aicore__ inline void MergeBwdPrefixStateAiv(uint32_t wid, GM_ADDR *io,
    const HyperMegaKdaGradTilingData *t, GM_ADDR local, GM_ADDR peer, uint32_t h, bool keepA, bool mergePair) {
  if (keepA && mergePair) {
    RunBwdStatePairAiv(wid, io, t, local, peer, h);
  } else {
    RunBwdMatmul128Aiv(wid, io, t, local + t->scanHalfBytes, peer, local, local, h);
    if (keepA) {
      RunBwdMatmul128Aiv(wid, io, t, peer + t->scanHalfBytes, local + t->scanHalfBytes,
                         nullptr, local + t->scanHalfBytes, h);
    }
  }
}

__aicore__ inline void MergeBwdPrefixStateAic(uint32_t core, GM_ADDR *io,
    const HyperMegaKdaGradTilingData *t, GM_ADDR local, GM_ADDR peer, uint32_t h,
    bool keepA, bool mergePair, uint32_t *timing) {
  if (keepA && mergePair) {
    RunBwdStatePairAic(io, t, local, peer, h, timing);
  } else {
    RunBwdMatmul128Aic(core, io, t, local + t->scanHalfBytes, peer, true, h, timing);
    if (keepA) RunBwdMatmul128Aic(core, io, t, peer + t->scanHalfBytes, local + t->scanHalfBytes, false, h, timing);
  }
}

__aicore__ inline void RunBwdCopyStateAiv(uint32_t wid, GM_ADDR srcBase, GM_ADDR dstBase, uint64_t totalFloats,
                                          uint32_t numAiv) {
  if ASCEND_IS_AIV {
    const uint64_t tileF = 4096ULL;
    const uint64_t numTiles = (totalFloats + tileF - 1ULL) / tileF;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, tileF * 4U + 64U);
    LocalTensor<float> tmp = buf.GetWithOffset<float>(tileF, 0);
    for (uint64_t ti = wid; ti < numTiles; ti += numAiv) {
      const uint64_t off = ti * tileF;
      const uint32_t cur = static_cast<uint32_t>((off + tileF <= totalFloats) ? tileF : (totalFloats - off));
      GlobalTensor<float> sGm, dGm;
      sGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(srcBase) + off, cur);
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dstBase) + off, cur);
      DataCopy(tmp, sGm, cur);
      PipeBarrier<PIPE_ALL>();
      DataCopy(dGm, tmp, cur);
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

// ---------------------------------------------------------------------------
// Phase B2 (AIC + AIV Double-Buffered L2-Ring): WY_bwd + Intra_bwd + dG + Gate_bwd + Beta_bwd + L2Norm_bwd
// ---------------------------------------------------------------------------
// B2 profiling occupies cache lines reserved below the CP decision and
// reverse tree signals. One Cube and its two Vector lanes are sampled.
constexpr uint32_t B2_TRACE_BASE = 200U;
constexpr uint32_t B2_TRACE_JOBS = 24U;
constexpr uint32_t B2_TRACE_WORDS = 16U;

__aicore__ inline void StoreBwdCycles(GM_ADDR ev, uint32_t line, const uint32_t *values, uint32_t count);

__aicore__ inline void StampB2(uint32_t *stamps, uint32_t index, bool record) {
  if (record) {
    PipeBarrier<PIPE_ALL>();
    stamps[index] = static_cast<uint32_t>(GetSystemCycle());
  }
}

__aicore__ inline void FlushB2(GM_ADDR events, uint32_t engine,
                              const uint32_t (&stamps)[B2_TRACE_JOBS][B2_TRACE_WORDS], uint32_t count) {
  for (uint32_t j = 0; j < B2_TRACE_JOBS; ++j) {
    StoreBwdCycles(events, B2_TRACE_BASE + engine * B2_TRACE_JOBS + j, stamps[j], count);
  }
}

__aicore__ inline void RunPhaseB2Aic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, uint32_t profileCore) {
  if ASCEND_IS_AIC {
    const bool trace = core == profileCore;
    uint32_t samples[B2_TRACE_JOBS][B2_TRACE_WORDS];
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = numChunks * numPairs;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR ringCore = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(224 * 1024, 32 * 1024, 32 * 1024, 64 * 1024);
    auto l1MInv    = cube.L1AtFp32(0);           // 16 KB (64x64 FP32)
    auto l1Dw      = cube.L1AtFp32(16 * 1024);   // 32 KB (64x128 FP32)
    auto l1DvNew   = cube.L1AtFp32(48 * 1024);   // 32 KB (64x128 FP32)
    auto l1W       = cube.L1AtFp32(80 * 1024);   // 32 KB (64x128 FP32)
    auto l1U       = cube.L1AtFp32(112 * 1024);  // 32 KB (64x128 FP32)
    auto l1Dkbg    = cube.L1AtFp32(144 * 1024);  // 32 KB (64x128 FP32)
    auto l1Dvbeta  = cube.L1AtFp32(176 * 1024);  // 32 KB (64x128 FP32)
    auto l1DAStrip = cube.L1AtFp32(0);           // <= 6 KB (32x48 FP32)
    auto l1KRef    = cube.L1AtFp32(16 * 1024);   // <= 24 KB (48x128 FP32)
    auto l1QKbRef  = cube.L1AtFp32(48 * 1024);   // 16 KB (32x128 FP32)
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    for (uint32_t j = 0, job = core; job < totalJobs; ++j, job += numCube) {
      const bool record = trace && j < B2_TRACE_JOBS;
      uint32_t *stamps = samples[j % B2_TRACE_JOBS];
      StampB2(stamps, 0U, record);
      const uint32_t slot = j & 1U;
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      GM_ADDR slotBase = ringCore + slot * BWDR_SLOT_BYTES;

      if (j >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + slot);
      }

      StampB2(stamps, 1U, record);

      // Step 1: WY_bwd + dAkk_raw (True FP32 Cube)
      for (uint32_t lane = 0; lane < 2U; ++lane) {
        const uint32_t h = (pair << 1) + lane;
        const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
        GM_ADDR laneBase = slotBase + lane * BWDR_LANE_BYTES;

        GlobalTensor<float> mInvGm, dwGm, dvnGm, wGm, uGm, dkbgGm, dvbGm, dAkkGm;
        mInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.mInvOff) + hcIdx * C * C, C * C);
        dwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + hcIdx * C * d, C * d);
        dvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDvNewOff) + hcIdx * C * d, C * d);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.wOff) + hcIdx * C * d, C * d);
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.uOff) + hcIdx * C * d, C * d);
        dkbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DKBG), C * d);
        dvbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DVBETA), C * d);
        dAkkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DAKKRAW), C * C);

        cube.CopyGmToL1NzFp32(l1MInv, mInvGm, 64, 64, 64, 64);
        cube.CopyGmToL1NzFp32(l1Dw, dwGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1DvNew, dvnGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1U, uGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        cube.LoadL0A_Trans_Fp32(A, l1MInv, 64, 64, 64, 64);
        cube.LoadL0B_NoT_Fp32(B, l1Dw, 64, d, 64, d);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(dkbgGm, C0, 64, d, d);
        cube.WaitFixToM();

        cube.LoadL0A_Trans_Fp32(A, l1MInv, 64, 64, 64, 64);
        cube.LoadL0B_NoT_Fp32(B, l1DvNew, 64, d, 64, d);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(dvbGm, C0, 64, d, d);
        PipeBarrier<PIPE_ALL>();
        cube.CopyGmToL1NzFp32(l1Dkbg, dkbgGm, 64, d, d, 64);
        cube.CopyGmToL1NzFp32(l1Dvbeta, dvbGm, 64, d, d, 64);
        cube.WaitMte2ToMte1();

        cube.LoadL0A_NoT_Fp32(A, l1Dkbg, 64, d, 64);
        cube.LoadL0B_Trans_Fp32(B, l1W, d, 64);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, 64, d, true);
        cube.WaitMToMte1();

        cube.LoadL0A_NoT_Fp32(A, l1Dvbeta, 64, d, 64);
        cube.LoadL0B_Trans_Fp32(B, l1U, d, 64);
        cube.WaitMte1ToM();
        cube.RunMmadFp32(C0, A, B, 64, 64, d, false);
        cube.WaitMToMte1();
        cube.WaitMToFix();
        cube.StoreFp32Gm(dAkkGm, C0, 64, 64, 64);
        cube.WaitFixToM();
        cube.WaitMte1ToMte2();
        StampB2(stamps, 2U + lane, record);
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(0U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(2U + slot);

      StampB2(stamps, 4U, record);

      // Step 2: 6 off-diag + 8 diag strip matmuls per lane (True FP32 Cube) -> FP32 GM outputs
      const uint32_t kRefRowOffs[3] = {0U, 16U, 48U};
      const uint32_t dAStrElemOffs[3] = {0U, 32U * 16U, 32U * 16U + 32U * 32U};
      GM_ADDR scratchCore = ws + t->wsBwdHScratchOff + static_cast<uint64_t>(core) * BWDH_CORE_BYTES;
      for (uint32_t lane = 0; lane < 2U; ++lane) {
        GM_ADDR laneBase = slotBase + lane * BWDR_LANE_BYTES;
        GM_ADDR scratchLane = scratchCore + (slot * 2U + lane) * BWDR_SCRATCH_LANE_BYTES;
        __gm__ float *kRefBase     = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_KREF);
        __gm__ float *qKbOffBase   = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_QKBREF_OFF);
        __gm__ float *qKbDiagBase  = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_QKBREF_DIAG);
        __gm__ float *dAStrBase    = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DASTRIP);
        __gm__ float *tQbkBase     = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TQBK);
        __gm__ float *tKnegBase    = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TKNEG);

        for (uint32_t a = 1U; a <= 3U; ++a) {
          const uint32_t cols = a * 16U;
          const uint32_t kRowOff = kRefRowOffs[a - 1U];
          const uint32_t qRowOff = (a - 1U) * 32U;
          const uint32_t daOff = dAStrElemOffs[a - 1U];

          GlobalTensor<float> daGm, krGm, qkrGm, tqOutGm, tkOutGm;
          daGm.SetGlobalBuffer(dAStrBase + daOff, 32U * cols);
          krGm.SetGlobalBuffer(kRefBase + kRowOff * d, cols * d);
          qkrGm.SetGlobalBuffer(qKbOffBase + qRowOff * d, 32U * d);
          tqOutGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 32U * d);
          tkOutGm.SetGlobalBuffer(tKnegBase + kRowOff * d, cols * d);

          cube.CopyGmToL1NzFp32(l1DAStrip, daGm, 32U, cols, cols, 32U);
          cube.CopyGmToL1NzFp32(l1KRef, krGm, cols, d, d, cols);
          cube.CopyGmToL1NzFp32(l1QKbRef, qkrGm, 32U, d, d, 32U);
          cube.WaitMte2ToMte1();

          cube.LoadL0A_NoT_Fp32(A, l1DAStrip, 32U, cols, 32U);
          cube.LoadL0B_NoT_Fp32(B, l1KRef, cols, d, cols, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, 32U, d, cols, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(tqOutGm, C0, 32U, d, d);
          cube.WaitFixToM();

          cube.LoadL0A_Trans_Fp32(A, l1DAStrip, cols, 32U, 32U, cols);
          cube.LoadL0B_NoT_Fp32(B, l1QKbRef, 32U, d, 32U, d);
          cube.WaitMte1ToM();
          cube.RunMmadFp32(C0, A, B, cols, d, 32U, true);
          cube.WaitMToMte1();
          cube.WaitMToFix();
          cube.StoreFp32Gm(tkOutGm, C0, cols, d, d);
          cube.WaitFixToM();
          cube.WaitMte1ToMte2();
        }

        StampB2(stamps, 5U + 2U * lane, record);
        const float lbAic = BitsToFloatBwd(t->lowerBoundBits);
        if (t->hasLowerBound != 0U && lbAic >= -5.5f) {
          for (uint32_t a = 0; a < 4U; ++a) {
            const uint32_t kRowOff = 96U + a * 16U;
            const uint32_t qRowOff = 96U + a * 32U;
            const uint32_t qDiagOff = a * 32U;
            const uint32_t daOff = 3072U + a * 512U;

            GlobalTensor<float> daGm, krGm, qkrGm, tqOutGm, tkOutGm;
            daGm.SetGlobalBuffer(dAStrBase + daOff, 32U * 16U);
            krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);
            qkrGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 32U * d);
            tqOutGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 32U * d);
            tkOutGm.SetGlobalBuffer(tKnegBase + kRowOff * d, 16U * d);

            cube.CopyGmToL1NzFp32(l1DAStrip, daGm, 32U, 16U, 16U, 32U);
            cube.CopyGmToL1NzFp32(l1KRef, krGm, 16U, d, d, 16U);
            cube.CopyGmToL1NzFp32(l1QKbRef, qkrGm, 32U, d, d, 32U);
            cube.WaitMte2ToMte1();

            cube.LoadL0A_NoT_Fp32(A, l1DAStrip, 32U, 16U, 32U);
            cube.LoadL0B_NoT_Fp32(B, l1KRef, 16U, d, 16U, d);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 32U, d, 16U, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(tqOutGm, C0, 32U, d, d);
            cube.WaitFixToM();

            cube.LoadL0A_Trans_Fp32(A, l1DAStrip, 16U, 32U, 32U, 16U);
            cube.LoadL0B_NoT_Fp32(B, l1QKbRef, 32U, d, 32U, d);
            cube.WaitMte1ToM();
            cube.RunMmadFp32(C0, A, B, 16U, d, 32U, true);
            cube.WaitMToMte1();
            cube.WaitMToFix();
            cube.StoreFp32Gm(tkOutGm, C0, 16U, d, d);
            cube.WaitFixToM();
            cube.WaitMte1ToMte2();
          }
        }
        StampB2(stamps, 6U + 2U * lane, record);
      }
      CrossCoreSetFlag<0x2, PIPE_FIX>(4U + slot);
      StampB2(stamps, 9U, record);
    }
    // Drain final in-flight slot flags so CrossCore counters remain 100% balanced!
    uint32_t jobCount = 0U;
    if (core < totalJobs) {
      jobCount = (totalJobs - 1U - core) / numCube + 1U;
    }
    if (jobCount >= 2U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + ((jobCount - 2U) & 1U));
    }
    if (jobCount >= 1U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + ((jobCount - 1U) & 1U));
    }
    cube.Destroy();
    if (trace) {
      FlushB2(io[B_EVENT], 0U, samples, 10U);
    }
  }
}

// A causal pair (i,j) depends on G_i-G_j. Its two gate adjoints must be
// equal and opposite before the reverse scan. Independently rounded BF16
// contractions break that identity and introduce a bias across a whole chunk.
__aicore__ inline void ComputeIntraGateAdjoint(
    const LocalTensor<float>& g, const LocalTensor<float>& q, const LocalTensor<float>& k,
    const LocalTensor<float>& daq, const LocalTensor<float>& dak, const LocalTensor<float>& beta,
    LocalTensor<float> dg, LocalTensor<float> scratch, LocalTensor<float> coefficients,
    LocalTensor<float> broadcast, float scale) {
  constexpr uint32_t rows = 64, dim = 128, tile = 16;
  auto pair = scratch;
  auto decay = scratch[tile * dim];
  const BinaryRepeatParams rowTimesScalar{1, 1, 0, 16, 0, 1};
  const BinaryRepeatParams rowMinusRows{1, 1, 1, 16, 0, 16};
  Duplicate(dg, 0.0f, rows * dim);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t i = 1; i < rows; ++i) {
    Muls(coefficients, daq[i * rows], scale, rows);
    Muls(coefficients[rows], dak[i * rows], beta.GetValue(i), rows);
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0; j < i; j += tile) {
      const uint8_t count = static_cast<uint8_t>(i - j < tile ? i - j : tile);
      Brcb(broadcast, coefficients[j], 2, {1, 8});
      Brcb(broadcast[tile * 8], coefficients[rows + j], 2, {1, 8});
      PipeBarrier<PIPE_V>();
      for (uint32_t col = 0; col < dim; col += 64) {
        Mul(pair[col], q[i * dim + col], broadcast, 64, count, rowTimesScalar);
        Mul(decay[col], k[i * dim + col], broadcast[tile * 8], 64, count, rowTimesScalar);
      }
      PipeBarrier<PIPE_V>();
      Add(pair, pair, decay, count * dim);
      PipeBarrier<PIPE_V>();
      for (uint32_t col = 0; col < dim; col += 64) {
        Sub(decay[col], g[i * dim + col], g[j * dim + col], 64, count, rowMinusRows);
      }
      PipeBarrier<PIPE_V>();
      Mins(decay, decay, 0.0f, count * dim);
      PipeBarrier<PIPE_V>();
      Exp(decay, decay, count * dim);
      PipeBarrier<PIPE_V>();
      Mul(pair, pair, k[j * dim], count * dim);
      PipeBarrier<PIPE_V>();
      Mul(pair, pair, decay, count * dim);
      PipeBarrier<PIPE_V>();
      Sub(dg[j * dim], dg[j * dim], pair, count * dim);
      PipeBarrier<PIPE_V>();
      for (uint32_t n = count; n > 1; n = (n + 1U) / 2U) {
        const uint32_t half = (n + 1U) / 2U;
        Add(pair, pair, pair[half * dim], (n - half) * dim);
        PipeBarrier<PIPE_V>();
      }
      Add(dg[i * dim], dg[i * dim], pair, dim);
      PipeBarrier<PIPE_V>();
    }
  }
}

// A complete key tile is disjoint from both query rows. Run independent
// vector instructions together, but subtract from the shared key gradient in
// the original row order and keep each query's reduction tree.
__aicore__ inline void AccumulateCompleteGateTile(
    const LocalTensor<float>& g, const LocalTensor<float>& q, const LocalTensor<float>& k,
    const LocalTensor<float>& daq, const LocalTensor<float>& dak,
    const LocalTensor<float>& keys, LocalTensor<float> dg, LocalTensor<float> pair0, LocalTensor<float> pair1,
    LocalTensor<float> firstBroadcast, LocalTensor<float> extra, uint32_t j) {
  constexpr uint32_t rows = 64, dim = 128, tile = 16;
  const uint32_t last = j + tile - 1U;
  LocalTensor<float> products[2] = {pair0, pair1};
  LocalTensor<float> broadcasts[2] = {firstBroadcast, extra};
  auto factors = extra[256U];
  const BinaryRepeatParams rowTimesScalar{1, 1, 0, 16, 0, 1};
  const BinaryRepeatParams rowsTimesRow{1, 1, 1, 16, 16, 0};
  for (uint32_t i = last + 1U; i < rows; i += 2U) {
    for (uint32_t r = 0; r < 2U; ++r) {
      Brcb(broadcasts[r], daq[(i + r) * rows + j], 2, {1, 8});
      Brcb(broadcasts[r][tile * 8U], dak[(i + r) * rows + j], 2, {1, 8});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < 2U; ++r) {
      for (uint32_t col = 0; col < dim; col += 64U) {
        Mul(products[r][col], q[(i + r) * dim + col], broadcasts[r], 64, tile, rowTimesScalar);
      }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < 2U; ++r) {
      for (uint32_t col = 0; col < dim; col += 64U) {
        MulAddDst(products[r][col], k[(i + r) * dim + col], broadcasts[r][tile * 8U], 64, tile, rowTimesScalar);
      }
    }
    Sub(factors[0], g[i * dim], g[last * dim], 64, 2, rowsTimesRow);
    Sub(factors[64U], g[i * dim + 64U], g[last * dim + 64U], 64, 2, rowsTimesRow);
    PipeBarrier<PIPE_V>();
    Exp(factors, factors, 2U * dim);
    Mul(pair0, pair0, keys, tile * dim);
    Mul(pair1, pair1, keys, tile * dim);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0; r < 2U; ++r) {
      for (uint32_t col = 0; col < dim; col += 64U) {
        Mul(products[r][col], products[r][col], factors[r * dim + col], 64, tile, rowsTimesRow);
      }
    }
    PipeBarrier<PIPE_V>();
    Sub(dg[j * dim], dg[j * dim], pair0, tile * dim);
    PipeBarrier<PIPE_V>();
    Sub(dg[j * dim], dg[j * dim], pair1, tile * dim);
    PipeBarrier<PIPE_V>();
    for (uint32_t half = tile / 2U; half > 0U; half >>= 1U) {
      Add(pair0, pair0, pair0[half * dim], half * dim);
      Add(pair1, pair1, pair1[half * dim], half * dim);
      PipeBarrier<PIPE_V>();
    }
    Add(dg[i * dim], dg[i * dim], pair0, dim);
    Add(dg[(i + 1U) * dim], dg[(i + 1U) * dim], pair1, dim);
    PipeBarrier<PIPE_V>();
  }
}

// Factor exp(G_i-G_j) at the last key of each complete 16-key tile.
// Both exponents are nonpositive for complete causal tiles. Partial tiles
// keep the direct difference. Each pair still feeds both gate endpoints.
__aicore__ inline void ComputeTiledGateAdjoint(
    const LocalTensor<float>& g, const LocalTensor<float>& q, const LocalTensor<float>& k,
    const LocalTensor<float>& daq, const LocalTensor<float>& dak, const LocalTensor<float>& beta,
    LocalTensor<float> dg, LocalTensor<float> scratch, LocalTensor<float> coefficients,
    LocalTensor<float> broadcast, float scale, bool scaled,
    LocalTensor<float> decayBatch, bool batchDecay,
    LocalTensor<float> pairExtra, LocalTensor<float> gateExtra, bool pairRows) {
  constexpr uint32_t rows = 64, dim = 128, tile = 16, decayRows = 8;
  auto pair = scratch;
  auto keys = scratch[tile * dim];
  auto rowFactor = coefficients[2U * rows];
  const BinaryRepeatParams rowTimesScalar{1, 1, 0, 16, 0, 1};
  const BinaryRepeatParams rowMinusRows{1, 1, 1, 16, 0, 16};
  const BinaryRepeatParams rowsTimesRow{1, 1, 1, 16, 16, 0};
  Duplicate(dg, 0.0f, rows * dim);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t j = 0; j < rows; j += tile) {
    const uint32_t last = j + tile - 1;
    for (uint32_t i = j + 1; i < rows; ++i) {
      const bool complete = i > last;
      const uint8_t count = complete ? tile : static_cast<uint8_t>(i - j);
      if (i == last + 1) {
        for (uint32_t col = 0; col < dim; col += 64)
          Sub(keys[col], g[last * dim + col], g[j * dim + col], 64, tile, rowMinusRows);
        PipeBarrier<PIPE_V>();
        Exp(keys, keys, tile * dim);
        PipeBarrier<PIPE_V>();
        Mul(keys, keys, k[j * dim], tile * dim);
        PipeBarrier<PIPE_V>();
        if (pairRows) {
          AccumulateCompleteGateTile(g, q, k, daq, dak, keys, dg, pair, pairExtra, broadcast, gateExtra, j);
          break;
        }
      }
      if (scaled) {
        Brcb(broadcast, daq[i * rows + j], 2, {1, 8});
        Brcb(broadcast[tile * 8], dak[i * rows + j], 2, {1, 8});
      } else {
        Muls(coefficients, daq[i * rows + j], scale, tile);
        Muls(coefficients[rows], dak[i * rows + j], beta.GetValue(i), tile);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, coefficients, 2, {1, 8});
        Brcb(broadcast[tile * 8], coefficients[rows], 2, {1, 8});
      }
      PipeBarrier<PIPE_V>();
      for (uint32_t col = 0; col < dim; col += 64)
        Mul(pair[col], q[i * dim + col], broadcast, 64, count, rowTimesScalar);
      PipeBarrier<PIPE_V>();
      for (uint32_t col = 0; col < dim; col += 64)
        MulAddDst(pair[col], k[i * dim + col], broadcast[tile * 8], 64, count, rowTimesScalar);
      PipeBarrier<PIPE_V>();
      if (complete) {
        if (batchDecay) {
          const uint32_t batchRow = i % decayRows;
          if (batchRow == 0U) {
            for (uint32_t col = 0; col < dim; col += 64U) {
              Sub(decayBatch[col], g[i * dim + col], g[last * dim + col], 64, decayRows, rowsTimesRow);
            }
            PipeBarrier<PIPE_V>();
            Exp(decayBatch, decayBatch, decayRows * dim);
            PipeBarrier<PIPE_V>();
          }
          Mul(pair, pair, keys, tile * dim);
          PipeBarrier<PIPE_V>();
          for (uint32_t col = 0; col < dim; col += 64U) {
            Mul(pair[col], pair[col], decayBatch[batchRow * dim + col], 64, tile, rowsTimesRow);
          }
        } else {
          Sub(rowFactor, g[i * dim], g[last * dim], dim);
          Mul(pair, pair, keys, tile * dim);
          PipeBarrier<PIPE_V>();
          Exp(rowFactor, rowFactor, dim);
          PipeBarrier<PIPE_V>();
          for (uint32_t col = 0; col < dim; col += 64U) {
            Mul(pair[col], pair[col], rowFactor[col], 64, tile, rowsTimesRow);
          }
        }
      } else {
        for (uint32_t col = 0; col < dim; col += 64)
          Sub(keys[col], g[i * dim + col], g[j * dim + col], 64, count, rowMinusRows);
        PipeBarrier<PIPE_V>();
        Exp(keys, keys, count * dim);
        Mul(pair, pair, k[j * dim], count * dim);
        PipeBarrier<PIPE_V>();
        Mul(pair, pair, keys, count * dim);
      }
      PipeBarrier<PIPE_V>();
      Sub(dg[j * dim], dg[j * dim], pair, count * dim);
      PipeBarrier<PIPE_V>();
      for (uint32_t n = count; n > 1; n = (n + 1U) / 2U) {
        const uint32_t half = (n + 1U) / 2U;
        Add(pair, pair, pair[half * dim], (n - half) * dim);
        PipeBarrier<PIPE_V>();
      }
      Add(dg[i * dim], dg[i * dim], pair, dim);
      PipeBarrier<PIPE_V>();
    }
  }
}

__aicore__ inline void RunPhaseB2Aiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, uint32_t profileCore, uint32_t policy) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t lane = wid & 1U;
    const bool trace = core == profileCore;
    uint32_t samples[B2_TRACE_JOBS][B2_TRACE_WORDS];
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t D = H * d;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = numChunks * numPairs;
    const float scale = BitsToFloatBwd(t->scaleBits);
    const float lowerBound = BitsToFloatBwd(t->lowerBoundBits);
    const bool useCubeDiag = (t->hasLowerBound != 0U) && (lowerBound >= -5.5f);
    const bool uniqueHeadOwner = (numPairs % numCube) == 0U && (numPairs / numCube) <= 2U;
    const uint32_t headsPerAiv = uniqueHeadOwner ? (numPairs / numCube) : 0U;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR ringCore = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;

    const uint64_t aLogStrideF = ((H + 7U) & ~7U);
    __gm__ float *pALogPtr = reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff) + wid * aLogStrideF;
    __gm__ float *pDtBiasPtr = reinterpret_cast<__gm__ float *>(ws + t->wsPartialDtBiasOff) + wid * D;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // Peak UB = 189.1 KB < 192 KB
    const uint32_t uGCum     = 0;
    const uint32_t uDAqk     = 32 * 1024;
    const uint32_t uDAkk     = 48 * 1024;
    const uint32_t uAcc1     = 64 * 1024;
    const uint32_t uAcc2     = 96 * 1024;
    const uint32_t uWork     = 128 * 1024;
    const uint32_t uBf       = 160 * 1024;
    const uint32_t uSmall    = 176 * 1024;
    const uint32_t uBeta     = uSmall;
    const uint32_t uBetaBrcb = uBeta + 256U;
    const uint32_t uGRef     = uBetaBrcb + 2048U;
    const uint32_t uDtBias   = uGRef + 512U;
    const uint32_t uDbTot    = uDtBias + 512U;
    const uint32_t uRstd     = uDbTot + 256U;
    const uint32_t uALogVec  = uRstd + 256U;
    const uint32_t uDgGamma  = uALogVec + 32U;
    const uint32_t uRowTmp   = uDgGamma + 512U;      // 2048 B: aliases dtBiasAcc[2*128] + dtBiasCache[2*128]
    const uint32_t uScal     = uRowTmp + 2048U;
    const uint32_t uScalBrcb = uScal + 256U;
    const uint32_t uBetaSave  = uScalBrcb + 2048U;   // 2*64*4 = 512 B
    const uint32_t uTokMeta   = uBetaSave + 2U * C * sizeof(float);  // 256 B
    const uint32_t uChunkMeta = uTokMeta + C * sizeof(uint32_t);     // 32 B
    const uint32_t uMixedDAqk = uChunkMeta + 32U;                    // 256*4 = 1024 B
    const uint32_t uMixedDAkk = uMixedDAqk + 1024U;                  // 256*4 = 1024 B
    const uint32_t ubEnd      = uMixedDAkk + 1024U;
    pipe.InitBuffer(buf, ubEnd + 64U);

    LocalTensor<float> gCum     = buf.GetWithOffset<float>(C * d, uGCum);
    LocalTensor<float> dAqkFp   = buf.GetWithOffset<float>(C * C, uDAqk);
    LocalTensor<float> dAkkFp   = buf.GetWithOffset<float>(C * C, uDAkk);
    LocalTensor<float> tmpFull  = buf.GetWithOffset<float>(C * d, uDAqk);  // alias of dAqkFp+dAkkFp (32 KB)
    LocalTensor<float> acc1     = buf.GetWithOffset<float>(C * d, uAcc1);
    LocalTensor<float> acc2     = buf.GetWithOffset<float>(C * d, uAcc2);
    LocalTensor<float> work     = buf.GetWithOffset<float>(C * d, uWork);
    LocalTensor<bfloat16_t> bf  = buf.GetWithOffset<bfloat16_t>(C * d, uBf);
    LocalTensor<float> betaFp   = buf.GetWithOffset<float>(C, uBeta);
    LocalTensor<float> betaBrcb = buf.GetWithOffset<float>(C * 8U, uBetaBrcb);
    LocalTensor<float> gRef     = buf.GetWithOffset<float>(d, uGRef);
    LocalTensor<float> dtBias   = buf.GetWithOffset<float>(d, uDtBias);
    LocalTensor<float> dbTot    = buf.GetWithOffset<float>(C, uDbTot);
    LocalTensor<float> rstdFp   = buf.GetWithOffset<float>(C, uRstd);
    LocalTensor<float> aLogTile = buf.GetWithOffset<float>(8, uALogVec);
    LocalTensor<float> dgGamma  = buf.GetWithOffset<float>(d, uDgGamma);
    LocalTensor<float> rowTmp   = buf.GetWithOffset<float>(512, uRowTmp);
    LocalTensor<float> scalVec  = buf.GetWithOffset<float>(C, uScal);
    LocalTensor<float> scalBrcb = buf.GetWithOffset<float>(C * 8U, uScalBrcb);
    LocalTensor<float> betaSave = buf.GetWithOffset<float>(2U * C, uBetaSave);
    LocalTensor<uint32_t> tokMeta = buf.GetWithOffset<uint32_t>(C, uTokMeta);
    LocalTensor<uint32_t> chunkMetaUb = buf.GetWithOffset<uint32_t>(8U, uChunkMeta);
    LocalTensor<float> s0       = bf.ReinterpretCast<float>();
    LocalTensor<float> s1       = s0[16U * d];

    // Head-owned accumulators in UB when uniqueHeadOwner && useCubeDiag
    LocalTensor<float> dtBiasAcc   = buf.GetWithOffset<float>(2U * d, uRowTmp);
    LocalTensor<float> dtBiasCache = buf.GetWithOffset<float>(2U * d, uRowTmp + 2U * d * sizeof(float));
    float aLogAcc[2] = {0.0f, 0.0f};
    float aValCache[2] = {0.0f, 0.0f};
    const bool useHeadOwned = uniqueHeadOwner && useCubeDiag;

    if (useHeadOwned) {
      Duplicate(dtBiasAcc, 0.0f, 2U * d);
      for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
        const uint32_t hOwn = ((core + hs * numCube) << 1) + lane;
        GlobalTensor<float> dtGm;
        dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(hOwn) * d, d);
        DataCopy(dtBiasCache[hs * d], dtGm, d);
        aValCache[hs] = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(io[B_A_LOG]), hOwn, aLogTile);
      }
      PipeBarrier<PIPE_ALL>();
    } else {
      Duplicate(work, 0.0f, C * d);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> pAGm;
      pAGm.SetGlobalBuffer(pALogPtr, static_cast<uint32_t>(aLogStrideF));
      DataCopy(pAGm, work, static_cast<uint32_t>(aLogStrideF));
      for (uint32_t off = 0; off < D; off += C * d) {
        const uint32_t cur = (off + C * d <= D) ? (C * d) : (D - off);
        GlobalTensor<float> pBGm;
        pBGm.SetGlobalBuffer(pDtBiasPtr + off, cur);
        DataCopy(pBGm, work, cur);
      }
      PipeBarrier<PIPE_ALL>();
    }

    const uint16_t dBlockLen = static_cast<uint16_t>((d * 2U) / 32U);
    const uint16_t dRowStride = static_cast<uint16_t>(((D - d) * 2U) / 32U);
    const uint32_t kRefRowOffs[3] = {0U, 16U, 48U};
    const uint32_t dAStrElemOffs[3] = {0U, 32U * 16U, 32U * 16U + 32U * 32U};
    const uint32_t jobCount = (core < totalJobs) ? ((totalJobs - 1U - core) / numCube + 1U) : 0U;
    const bool pipeline = useCubeDiag && jobCount > 1U;
    const uint32_t totalSteps = pipeline ? (jobCount + 1U) : jobCount;

    for (uint32_t step = 0U; step < totalSteps; ++step) {
      const bool doPack = !pipeline || (step < jobCount);
      const bool doFinish = !pipeline || (step > 0U);

      if (doPack) {
      const uint32_t j = step;
      const uint32_t job = core + j * numCube;
      const bool saveBeta = pipeline;
      const bool record = trace && j < B2_TRACE_JOBS;
      uint32_t *stamps = samples[j % B2_TRACE_JOBS];
      const uint32_t slot = j & 1U;
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      const uint32_t h = (pair << 1) + lane;
      const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;
      GM_ADDR laneBase = ringCore + slot * BWDR_SLOT_BYTES + lane * BWDR_LANE_BYTES;
      GM_ADDR scratchLane = ws + t->wsBwdHScratchOff + static_cast<uint64_t>(core) * BWDH_CORE_BYTES +
                            (slot * 2U + lane) * BWDR_SCRATCH_LANE_BYTES;

      StampB2(stamps, 0U, record);

      uint32_t packCFlags = MegaKdaVarlen::CHUNK_CARRY_H | MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG;
      bool packHasInternal = false;
      uint32_t packMixedDiag = 0U;
      if (t->hasVarlen != 0U) {
        const uint32_t cBase = c & ~7U;
        GlobalTensor<uint32_t> cmGm;
        cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + S + cBase, 8U);
        DataCopy(chunkMetaUb, cmGm, 8U);
        PipeBarrier<PIPE_ALL>();
        packCFlags = chunkMetaUb.GetValue(c & 7U);
        packHasInternal = (packCFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
        packMixedDiag = (packCFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
        if (packHasInternal) {
          GlobalTensor<uint32_t> tmGm;
          tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + tStart, C);
          DataCopy(tokMeta, tmGm, C);
          PipeBarrier<PIPE_ALL>();
        }
      }

      // Phase 1 of doPack (100% independent of AIC WY(j)! Runs in parallel with WY(j)!):
      // Load gCum, dAqk, beta, qNorm, kNorm, and write ALL kRef, qKbOff, qKbDiag, and dAqk strips.
      {
        GlobalTensor<float> gcGm, dAqkGm;
        gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
        dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
        DataCopy(gCum, gcGm, C * d);
        DataCopy(dAqkFp, dAqkGm, C * C);
        if (!useHeadOwned) {
          GlobalTensor<float> dtGm;
          dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(h) * d, d);
          DataCopy(dtBias, dtGm, d);
        }
        PipeBarrier<PIPE_ALL>();
        if (packHasInternal) {
          for (uint32_t iRow = 0; iRow < C; ++iRow) {
            const uint32_t segS = (tokMeta.GetValue(iRow) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
            if (segS > 0U) {
              uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
              Duplicate(dAqkFp[iRow * C], 0.0f, clearMask, 1, 1, 8);
            }
          }
          PipeBarrier<PIPE_V>();
        }
        MegaKdaHeadIO::LoadHeadColumn(
            reinterpret_cast<__gm__ bfloat16_t *>(io[B_BETA_IN]) + tStart * H + h,
            H, C, bf, work, betaFp);
        PipeBarrier<PIPE_ALL>();
        // Overlap 32 KB qNorm + kNorm MTE2 burst with beta sigmoid on Vector!
        GlobalTensor<bfloat16_t> qGm, kGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                                (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                                (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
        DataCopy(bf, qGm, C * d);
        DataCopy(work.ReinterpretCast<bfloat16_t>(), kGm, C * d);

        Muls(betaFp, betaFp, -1.0f, C);
        PipeBarrier<PIPE_V>();
        Mins(betaFp, betaFp, 80.0f, C);
        PipeBarrier<PIPE_V>();
        Maxs(betaFp, betaFp, -80.0f, C);
        PipeBarrier<PIPE_V>();
        Exp(betaFp, betaFp, C);
        PipeBarrier<PIPE_V>();
        Adds(betaFp, betaFp, 1.0f, C);
        Duplicate(scalVec, 1.0f, C);
        PipeBarrier<PIPE_V>();
        Div(betaFp, scalVec, betaFp, C);
        PipeBarrier<PIPE_V>();
        if (saveBeta) {
          Adds(betaSave[slot * C], betaFp, 0.0f, C);
        }
        Brcb(betaBrcb, betaFp, static_cast<uint8_t>(C / 8U), {1, 8});
        PipeBarrier<PIPE_ALL>();
        Cast(acc1, bf, RoundMode::CAST_NONE, C * d);
        Cast(acc2, work.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_V>();
      }

      StampB2(stamps, 2U, record);

      __gm__ float *kRefBase    = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_KREF);
      __gm__ float *qKbOffBase  = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_QKBREF_OFF);
      __gm__ float *qKbDiagBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_QKBREF_DIAG);
      __gm__ float *dAStrBase   = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DASTRIP);

      for (uint32_t a = 1U; a <= 3U; ++a) {
        const uint32_t rA = a * 16U;
        const uint32_t cols = rA;
        const uint32_t kRowOff = kRefRowOffs[a - 1U];
        const uint32_t qRowOff = (a - 1U) * 32U;
        const uint32_t daOff = dAStrElemOffs[a - 1U];

        Adds(gRef, gCum[rA * d], 0.0f, d);
        PipeBarrier<PIPE_V>();

        BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
        Sub(work, gRef, gCum, 64, static_cast<uint8_t>(cols), subRef);
        Sub(work[64], gRef[64], gCum[64], 64, static_cast<uint8_t>(cols), subRef);
        PipeBarrier<PIPE_V>();
        Mins(work, work, 0.0f, cols * d);
        PipeBarrier<PIPE_V>();
        Exp(work, work, cols * d);
        PipeBarrier<PIPE_V>();
        Mul(work, work, acc2, cols * d);
        PipeBarrier<PIPE_ALL>();
        {
          GlobalTensor<float> krGm;
          krGm.SetGlobalBuffer(kRefBase + kRowOff * d, cols * d);
          DataCopy(krGm, work, cols * d);
          PipeBarrier<PIPE_ALL>();
        }

        BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
        Sub(work, gCum[rA * d], gRef, 64, 16, subRow);
        Sub(work[64], gCum[rA * d + 64], gRef[64], 64, 16, subRow);
        PipeBarrier<PIPE_V>();
        Mins(work, work, 0.0f, 16U * d);
        PipeBarrier<PIPE_V>();
        Exp(work, work, 16U * d);
        PipeBarrier<PIPE_V>();

        Mul(work[16U * d], acc1[rA * d], work, 16U * d);
        Mul(work[32U * d], acc2[rA * d], work, 16U * d);
        PipeBarrier<PIPE_V>();
        Muls(work[16U * d], work[16U * d], scale, 16U * d);
        BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
        Mul(work[32U * d], work[32U * d], betaBrcb[rA * 8U], 64, 16, bScale);
        Mul(work[32U * d + 64U], work[32U * d + 64U], betaBrcb[rA * 8U], 64, 16, bScale);
        PipeBarrier<PIPE_ALL>();
        {
          GlobalTensor<float> qkrGm;
          qkrGm.SetGlobalBuffer(qKbOffBase + qRowOff * d, 32U * d);
          DataCopy(qkrGm, work[16U * d], 32U * d);
        }

        UnaryRepeatParams packP{1, 1, static_cast<uint8_t>(cols / 8U), 8};
        Adds(work[0], dAqkFp[rA * C], 0.0f, static_cast<uint64_t>(cols), 16, packP);
        PipeBarrier<PIPE_ALL>();
        {
          GlobalTensor<float> daGm;
          daGm.SetGlobalBuffer(dAStrBase + daOff, 16U * cols);
          DataCopy(daGm, work, 16U * cols);
          PipeBarrier<PIPE_ALL>();
        }
      }

      constexpr uint64_t qkClearMask[4] = {
          0xfff0fff8fffcfffeULL, 0xff00ff80ffc0ffe0ULL,
          0xf000f800fc00fe00ULL, 0x00008000c000e000ULL,
      };
      constexpr uint64_t kkClearMask[4] = {
          0xfff8fffcfffeffffULL, 0xff80ffc0ffe0fff0ULL,
          0xf800fc00fe00ff00ULL, 0x8000c000e000f000ULL,
      };

      if (useCubeDiag) {
        BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
        BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
        UnaryRepeatParams pack16P{1, 1, 2, 8};

        for (uint32_t a = 0; a < 4U; ++a) {
          const uint32_t base = a * 16U;
          const uint32_t rMid = base + 8U;
          const uint32_t kRowOff = 96U + a * 16U;
          const uint32_t qDiagOff = a * 32U;
          const uint32_t daOff = 3072U + a * 512U;

          Adds(gRef, gCum[rMid * d], 0.0f, d);
          PipeBarrier<PIPE_V>();

          // Compute expK = exp(gRef - G) in work[0], then expQ = Reciprocal(expK) (safe: |dG| <= 44 < 45)!
          Sub(work, gRef, gCum[base * d], 64, 16, subRef);
          Sub(work[64], gRef[64], gCum[base * d + 64U], 64, 16, subRef);
          PipeBarrier<PIPE_V>();
          Mins(work, work, 45.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Maxs(work, work, -80.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Exp(work, work, 16U * d);
          PipeBarrier<PIPE_V>();
          Mul(work[48U * d], work, acc2[base * d], 16U * d);
          PipeBarrier<PIPE_ALL>();
          {
            GlobalTensor<float> krGm;
            krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);
            DataCopy(krGm, work[48U * d], 16U * d);
          }
          Duplicate(work[16U * d], 1.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Div(work, work[16U * d], work, 16U * d);
          PipeBarrier<PIPE_V>();
          Mul(work[16U * d], acc1[base * d], work, 16U * d);
          Mul(work[32U * d], acc2[base * d], work, 16U * d);
          PipeBarrier<PIPE_V>();
          Muls(work[16U * d], work[16U * d], scale, 16U * d);
          Mul(work[32U * d], work[32U * d], betaBrcb[base * 8U], 64, 16, bScale);
          Mul(work[32U * d + 64U], work[32U * d + 64U], betaBrcb[base * 8U], 64, 16, bScale);
          Adds(work[0], dAqkFp[base * C + base], 0.0f, 16, 16, pack16P);
          PipeBarrier<PIPE_ALL>();
          {
            GlobalTensor<float> qkrGm;
            qkrGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 32U * d);
            DataCopy(qkrGm, work[16U * d], 32U * d);
          }

          if ((packMixedDiag & (1U << a)) != 0U) {
            Duplicate(work, 0.0f, 256U);
          } else {
            for (uint32_t group = 0; group < 4; ++group) {
              uint64_t qkMask[2] = {qkClearMask[group], 0};
              Duplicate(work[group * 64U], 0.0f, qkMask, 1, 1, 8);
            }
          }
          PipeBarrier<PIPE_ALL>();
          {
            GlobalTensor<float> daGm;
            daGm.SetGlobalBuffer(dAStrBase + daOff, 256U);
            DataCopy(daGm, work, 256U);
            PipeBarrier<PIPE_ALL>();
          }
        }
      }

      // Phase 2 of doPack: wait for AIC WY(j) (usually already finished!), then pack ONLY 5 KB dAkk strips!
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(0U + slot);
      StampB2(stamps, 1U, record);
      {
        GlobalTensor<float> dAkkRawGm;
        dAkkRawGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DAKKRAW), C * C);
        DataCopy(dAkkFp, dAkkRawGm, C * C);
        PipeBarrier<PIPE_ALL>();
        Muls(dAkkFp, dAkkFp, -1.0f, C * C);
        PipeBarrier<PIPE_ALL>();
        if (packHasInternal) {
          for (uint32_t iRow = 0; iRow < C; ++iRow) {
            const uint32_t segS = (tokMeta.GetValue(iRow) >> MegaKdaVarlen::TOK_SEG_START_SHIFT) & 0xFFU;
            if (segS > 0U) {
              uint64_t clearMask[2] = {(1ULL << segS) - 1ULL, 0ULL};
              Duplicate(dAkkFp[iRow * C], 0.0f, clearMask, 1, 1, 8);
            }
          }
          PipeBarrier<PIPE_V>();
        }

        // Pack all off-diag (1536) + diag (1024) dAkk halves into contiguous work[0..2560], 1 Cast -> bf!
        uint32_t wOff = 0U;
        for (uint32_t a = 1U; a <= 3U; ++a) {
          const uint32_t rA = a * 16U;
          const uint32_t cols = rA;
          UnaryRepeatParams packP{1, 1, static_cast<uint8_t>(cols / 8U), 8};
          Adds(work[wOff], dAkkFp[rA * C], 0.0f, static_cast<uint64_t>(cols), 16, packP);
          wOff += 16U * cols;
        }
        if (useCubeDiag) {
          UnaryRepeatParams pack16P{1, 1, 2, 8};
          for (uint32_t a = 0; a < 4U; ++a) {
            const uint32_t base = a * 16U;
            Adds(work[wOff + a * 256U], dAkkFp[base * C + base], 0.0f, 16, 16, pack16P);
          }
          PipeBarrier<PIPE_ALL>();
          if (packMixedDiag != 0U) {
            GlobalTensor<float> mixedDAkkGm;
            mixedDAkkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_MIXED_DAKK), 1024U);
            DataCopy(mixedDAkkGm, work[wOff], 1024U);
            PipeBarrier<PIPE_ALL>();
          }
          for (uint32_t a = 0; a < 4U; ++a) {
            if ((packMixedDiag & (1U << a)) != 0U) {
              Duplicate(work[wOff + a * 256U], 0.0f, 256U);
            } else {
              for (uint32_t group = 0; group < 4; ++group) {
                uint64_t kkMask[2] = {kkClearMask[group], 0};
                Duplicate(work[wOff + a * 256U + group * 64U], 0.0f, kkMask, 1, 1, 8);
              }
            }
          }
          wOff += 1024U;
        }
        PipeBarrier<PIPE_ALL>();
        uint32_t bOff = 0U;
        for (uint32_t a = 1U; a <= 3U; ++a) {
          const uint32_t cols = a * 16U;
          const uint32_t daOff = dAStrElemOffs[a - 1U];
          GlobalTensor<float> daGm;
          daGm.SetGlobalBuffer(dAStrBase + daOff + 16U * cols, 16U * cols);
          DataCopy(daGm, work[bOff], 16U * cols);
          bOff += 16U * cols;
        }
        if (useCubeDiag) {
          for (uint32_t a = 0; a < 4U; ++a) {
            const uint32_t daOff = 3072U + a * 512U;
            GlobalTensor<float> daGm;
            daGm.SetGlobalBuffer(dAStrBase + daOff + 256U, 256U);
            DataCopy(daGm, work[bOff + a * 256U], 256U);
          }
        }
      }
      StampB2(stamps, 3U, record);
      CrossCoreSetFlag<0x2, PIPE_MTE3>(2U + slot);
      // Drain work MTE3 stores before doFinish or next doPack overwrites work!
      PipeBarrier<PIPE_ALL>();

      if (!useCubeDiag) {
        GlobalTensor<float> intraGateGmFallback;
        intraGateGmFallback.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d);
        ComputeIntraGateAdjoint(gCum, acc1, acc2, dAqkFp, dAkkFp, betaFp,
                                work, bf.ReinterpretCast<float>(), rowTmp[256], scalBrcb, scale);
        PipeBarrier<PIPE_ALL>();
        DataCopy(intraGateGmFallback, work, C * d);
        PipeBarrier<PIPE_ALL>();
        StampB2(stamps, 4U, record);
        Duplicate(acc1, 0.0f, 2048U);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t a = 0; a < 4U; ++a) {
          const uint32_t base = a * 16U;
          for (uint32_t jj = 0; jj < 16U; ++jj) {
            const uint32_t jRow = base + jj;
            const uint32_t colBase = (a * 16U + jj) * 16U;
            acc1.SetValue(colBase + jj, dAqkFp.GetValue(jRow * C + jRow) * scale);
            for (uint32_t ii = jj + 1U; ii < 16U; ++ii) {
              const uint32_t iRow = base + ii;
              acc1.SetValue(colBase + ii, dAqkFp.GetValue(iRow * C + jRow) * scale);
              acc1.SetValue(1024U + colBase + ii, dAkkFp.GetValue(iRow * C + jRow));
            }
          }
        }
        PipeBarrier<PIPE_ALL>();
        Adds(tmpFull[0], acc1[0], 0.0f, 2048U);
        PipeBarrier<PIPE_V>();
      }
      }  // doPack

      if (doFinish) {
      const uint32_t j = pipeline ? (step - 1U) : step;
      const uint32_t job = core + j * numCube;
      const bool reloadHeader = pipeline;
      const bool record = trace && j < B2_TRACE_JOBS;
      uint32_t *stamps = samples[j % B2_TRACE_JOBS];
      if (useCubeDiag) {
        StampB2(stamps, 4U, record);
      }
      const uint32_t slot = j & 1U;
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      const uint32_t h = (pair << 1) + lane;
      const uint32_t hSlot = useHeadOwned ? (pair / numCube) : 0U;
      const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
      const uint64_t tStart = static_cast<uint64_t>(c) * C;
      GM_ADDR laneBase = ringCore + slot * BWDR_SLOT_BYTES + lane * BWDR_LANE_BYTES;
      GM_ADDR scratchLane = ws + t->wsBwdHScratchOff + static_cast<uint64_t>(core) * BWDH_CORE_BYTES +
                            (slot * 2U + lane) * BWDR_SCRATCH_LANE_BYTES;
      __gm__ float *kRefBase    = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_KREF);
      __gm__ float *qKbOffBase  = reinterpret_cast<__gm__ float *>(scratchLane + BWDR_SCRATCH_QKBREF_OFF);
      __gm__ float *qKbDiagBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_QKBREF_DIAG);
      GlobalTensor<float> intraGateGm;
      intraGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d);

      StampB2(stamps, 5U, record);
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + slot);
      StampB2(stamps, 6U, record);

      if (reloadHeader) {
        GlobalTensor<float> gcGm;
        gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
        DataCopy(gCum, gcGm, C * d);
        if (!useHeadOwned) {
          GlobalTensor<float> dtGm;
          dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(h) * d, d);
          DataCopy(dtBias, dtGm, d);
        }
        Adds(betaFp, betaSave[slot * C], 0.0f, C);
        PipeBarrier<PIPE_V>();
        Brcb(betaBrcb, betaFp, static_cast<uint8_t>(C / 8U), {1, 8});
      }

      uint32_t finCFlags = MegaKdaVarlen::CHUNK_CARRY_H | MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG;
      bool finCarryH = true;
      bool finHasInternal = false;
      uint32_t finMixedDiag = 0U;
      if (t->hasVarlen != 0U) {
        const uint32_t cBase = c & ~7U;
        GlobalTensor<uint32_t> cmGm;
        cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + S + cBase, 8U);
        DataCopy(chunkMetaUb, cmGm, 8U);
        PipeBarrier<PIPE_ALL>();
        finCFlags = chunkMetaUb.GetValue(c & 7U);
        finCarryH = (finCFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U;
        finHasInternal = (finCFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
        finMixedDiag = (finCFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
        if (!finCarryH) {
          GlobalTensor<uint32_t> tmGm;
          tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + tStart, C);
          DataCopy(tokMeta, tmGm, C);
          PipeBarrier<PIPE_ALL>();
        }
      }

      if (useCubeDiag) {
        Duplicate(tmpFull, 0.0f, C * d);
      }
      Duplicate(work, 0.0f, 48U * d);
      PipeBarrier<PIPE_ALL>();

      // 2A. Rescale & accumulate FP32 AIC off-diag outputs + matched-operand dG_intra
      //     Uses free UB regions t0=acc1[0], t1=acc2[0], t2=work[48*d] for 32-row contiguous bursts!
      __gm__ float *tQbkBase  = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TQBK);
      __gm__ float *tKnegBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TKNEG);

      {
        LocalTensor<float> t0 = acc1[0];
        LocalTensor<float> t1 = acc2[0];
        LocalTensor<float> t2 = work[48U * d];
        BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams subRef{1, 1, 1, 16, 0, 16};
        for (uint32_t a = 1U; a <= 3U; ++a) {
          const uint32_t rA = a * 16U;
          const uint32_t cols = rA;
          const uint32_t kRowOff = kRefRowOffs[a - 1U];
          const uint32_t qRowOff = (a - 1U) * 32U;

          Adds(gRef, gCum[rA * d], 0.0f, d);
          PipeBarrier<PIPE_V>();

          GlobalTensor<float> tqbGm, qRefGm, bRefGm;
          tqbGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 32U * d);
          DataCopy(s0, tqbGm, 32U * d);
          if (useCubeDiag) {
            qRefGm.SetGlobalBuffer(qKbOffBase + qRowOff * d, 16U * d);
            DataCopy(t0, qRefGm, 16U * d);
          }
          // Compute exp(G[rA..+16] - gRef) into t1 while MTE2 loads 32 rows tq+tb & 16 rows qRef!
          Sub(t1, gCum[rA * d], gRef, 64, 16, subRow);
          Sub(t1[64], gCum[rA * d + 64], gRef[64], 64, 16, subRow);
          PipeBarrier<PIPE_V>();
          Mins(t1, t1, 0.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Exp(t1, t1, 16U * d);
          PipeBarrier<PIPE_ALL>();

          Mul(acc1[rA * d], s0, t1, 16U * d);
          Mul(acc2[rA * d], s1, t1, 16U * d);
          if (useCubeDiag) {
            Mul(t2, t0, s0, 16U * d);
          }
          PipeBarrier<PIPE_ALL>();
          if (useCubeDiag) {
            bRefGm.SetGlobalBuffer(qKbOffBase + (qRowOff + 16U) * d, 16U * d);
            DataCopy(t0, bRefGm, 16U * d);
            Add(tmpFull[rA * d], tmpFull[rA * d], t2, 16U * d);
          }
          Muls(acc1[rA * d], acc1[rA * d], scale, 16U * d);
          PipeBarrier<PIPE_ALL>();
          if (useCubeDiag) {
            Mul(t1, t0, s1, 16U * d);
            PipeBarrier<PIPE_V>();
            Add(tmpFull[rA * d], tmpFull[rA * d], t1, 16U * d);
            PipeBarrier<PIPE_ALL>();
          }

          for (uint32_t b0 = 0; b0 < cols; b0 += 32U) {
            const uint32_t curR = (cols - b0 >= 32U) ? 32U : 16U;
            GlobalTensor<float> tkGm, krGm0, krGm1;
            tkGm.SetGlobalBuffer(tKnegBase + (kRowOff + b0) * d, curR * d);
            DataCopy(s0, tkGm, curR * d);
            if (useCubeDiag) {
              krGm0.SetGlobalBuffer(kRefBase + (kRowOff + b0) * d, 16U * d);
              DataCopy(t0, krGm0, 16U * d);
            }
            Sub(t1, gRef, gCum[b0 * d], 64, 16, subRef);
            Sub(t1[64], gRef[64], gCum[b0 * d + 64], 64, 16, subRef);
            if (curR == 32U) {
              Sub(t2, gRef, gCum[(b0 + 16U) * d], 64, 16, subRef);
              Sub(t2[64], gRef[64], gCum[(b0 + 16U) * d + 64], 64, 16, subRef);
            }
            PipeBarrier<PIPE_V>();
            Mins(t1, t1, 0.0f, 16U * d);
            if (curR == 32U) { Mins(t2, t2, 0.0f, 16U * d); }
            PipeBarrier<PIPE_V>();
            Exp(t1, t1, 16U * d);
            if (curR == 32U) { Exp(t2, t2, 16U * d); }
            PipeBarrier<PIPE_ALL>();

            Mul(t1, s0, t1, 16U * d);
            if (curR == 32U) { Mul(t2, s1, t2, 16U * d); }
            PipeBarrier<PIPE_V>();
            Add(work[b0 * d], work[b0 * d], t1, 16U * d);
            if (curR == 32U) { Add(work[(b0 + 16U) * d], work[(b0 + 16U) * d], t2, 16U * d); }
            if (useCubeDiag) {
              PipeBarrier<PIPE_V>();
              Mul(t1, t0, s0, 16U * d);
              PipeBarrier<PIPE_ALL>();
              if (curR == 32U) {
                krGm1.SetGlobalBuffer(kRefBase + (kRowOff + b0 + 16U) * d, 16U * d);
                DataCopy(t0, krGm1, 16U * d);
              }
              Sub(tmpFull[b0 * d], tmpFull[b0 * d], t1, 16U * d);
              PipeBarrier<PIPE_ALL>();
              if (curR == 32U) {
                Mul(t2, t0, s1, 16U * d);
                PipeBarrier<PIPE_V>();
                Sub(tmpFull[(b0 + 16U) * d], tmpFull[(b0 + 16U) * d], t2, 16U * d);
              }
            }
            PipeBarrier<PIPE_ALL>();
          }
        }
        if (!useCubeDiag) {
          Duplicate(acc1, 0.0f, 16U * d);
          Duplicate(acc2, 0.0f, 16U * d);
          Duplicate(work[48U * d], 0.0f, 16U * d);
          PipeBarrier<PIPE_V>();
        }
      }

      StampB2(stamps, 7U, record);

      // 2B. 4x(16x16) Diagonal-Block Intra_bwd + matched-operand dG_intra
      //     Uses free t2=work[48*d] to hold expQ -> Reciprocal -> expK (eliminates 4x Exp and overlaps EVERY MTE2!)
      if (useCubeDiag) {
        LocalTensor<float> t2 = work[48U * d];
        BinaryRepeatParams subRow{1, 1, 1, 16, 16, 0};
        for (uint32_t a = 0; a < 4U; ++a) {
          const uint32_t base = a * 16U;
          const uint32_t rMid = base + 8U;
          const uint32_t kRowOff = 96U + a * 16U;
          const uint32_t qRowOff = 96U + a * 32U;
          const uint32_t qDiagOff = a * 32U;

          GlobalTensor<float> tqGm, tbGm, tkGm, qRefGm, bRefGm, krGm;
          tqGm.SetGlobalBuffer(tQbkBase + qRowOff * d, 16U * d);
          tbGm.SetGlobalBuffer(tQbkBase + (qRowOff + 16U) * d, 16U * d);
          tkGm.SetGlobalBuffer(tKnegBase + kRowOff * d, 16U * d);
          qRefGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 16U * d);
          bRefGm.SetGlobalBuffer(qKbDiagBase + (qDiagOff + 16U) * d, 16U * d);
          krGm.SetGlobalBuffer(kRefBase + kRowOff * d, 16U * d);

          // Overlap tqGm (s0) + qRefGm (s1) MTE2 with expQ = exp(G[base..+16] - gRef) into t2!
          DataCopy(s0, tqGm, 16U * d);
          DataCopy(s1, qRefGm, 16U * d);
          Adds(gRef, gCum[rMid * d], 0.0f, d);
          PipeBarrier<PIPE_V>();
          Sub(t2, gCum[base * d], gRef, 64, 16, subRow);
          Sub(t2[64], gCum[base * d + 64U], gRef[64], 64, 16, subRow);
          PipeBarrier<PIPE_V>();
          Mins(t2, t2, 45.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Maxs(t2, t2, -80.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Exp(t2, t2, 16U * d);
          PipeBarrier<PIPE_ALL>();

          Mul(s1, s1, s0, 16U * d);
          PipeBarrier<PIPE_V>();
          Add(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
          Mul(s0, s0, t2, 16U * d);
          PipeBarrier<PIPE_V>();
          if (a == 0U) {
            Muls(acc1[0], s0, scale, 16U * d);
          } else {
            Axpy(acc1[base * d], s0, scale, 16U * d);
          }
          PipeBarrier<PIPE_ALL>();

          DataCopy(s0, tbGm, 16U * d);
          DataCopy(s1, bRefGm, 16U * d);
          PipeBarrier<PIPE_ALL>();

          Mul(s1, s1, s0, 16U * d);
          PipeBarrier<PIPE_V>();
          Add(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
          if (a == 0U) {
            Mul(acc2[0], s0, t2, 16U * d);
          } else {
            Mul(s0, s0, t2, 16U * d);
          }
          PipeBarrier<PIPE_V>();
          if (a != 0U) {
            Add(acc2[base * d], acc2[base * d], s0, 16U * d);
          }
          Duplicate(s1, 1.0f, 16U * d);
          PipeBarrier<PIPE_V>();
          Div(t2, s1, t2, 16U * d);
          PipeBarrier<PIPE_ALL>();

          DataCopy(s0, tkGm, 16U * d);
          DataCopy(s1, krGm, 16U * d);
          PipeBarrier<PIPE_ALL>();

          Mul(s1, s1, s0, 16U * d);
          PipeBarrier<PIPE_V>();
          Sub(tmpFull[base * d], tmpFull[base * d], s1, 16U * d);
          if (a < 3U) {
            Mul(s0, s0, t2, 16U * d);
            PipeBarrier<PIPE_V>();
            Add(work[base * d], work[base * d], s0, 16U * d);
          } else {
            Mul(t2, s0, t2, 16U * d);
          }
          PipeBarrier<PIPE_ALL>();
        }
        DataCopy(intraGateGm, tmpFull, C * d);
        PipeBarrier<PIPE_ALL>();
        if (finMixedDiag != 0U) {
          // Vectorized jj-outer exact FP32 16x16 diagonal computation for mixed sub-blocks
          // (<=16 vector steps/block vs 136 scalar-dispatched pairs, zero overflow/clamp error).
          LocalTensor<float> q16    = buf.GetWithOffset<float>(16U * d, uDAqk);
          LocalTensor<float> k16    = buf.GetWithOffset<float>(16U * d, uDAqk + 8192U);
          LocalTensor<float> dg16   = buf.GetWithOffset<float>(16U * d, uDAqk + 16384U);
          LocalTensor<float> exp16  = buf.GetWithOffset<float>(16U * d, uDAqk + 24576U);
          LocalTensor<float> prodA  = buf.GetWithOffset<float>(16U * d, uBf);
          LocalTensor<float> prodB  = buf.GetWithOffset<float>(16U * d, uBf + 8192U);
          LocalTensor<float> dAqk16 = buf.GetWithOffset<float>(256U, uMixedDAqk);
          LocalTensor<float> dAkk16 = buf.GetWithOffset<float>(256U, uMixedDAkk);
          LocalTensor<float> tmpDAqk = buf.GetWithOffset<float>(16U * C, uBf);
          LocalTensor<bfloat16_t> qkBf = buf.GetWithOffset<bfloat16_t>(32U * d, uBf + 4096U);
          BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
          BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};
          UnaryRepeatParams pack16P{1, 1, 2, 8};

          for (uint32_t a = 0; a < 4U; ++a) {
            if ((finMixedDiag & (1U << a)) == 0U) continue;
            const uint32_t base = a * 16U;
            GlobalTensor<bfloat16_t> qBlkGm, kBlkGm;
            GlobalTensor<float> dgBlkGm, dAqkBlkGm, dAkkBlkGm;
            qBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                                       (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
            kBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                                       (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
            dgBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE) + base * d, 16U * d);
            dAqkBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C + base * C, 16U * C);
            dAkkBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_MIXED_DAKK) + a * 256U, 256U);
            DataCopy(tmpDAqk, dAqkBlkGm, 16U * C);
            DataCopy(qkBf[0], qBlkGm, 16U * d);
            DataCopy(qkBf[16U * d], kBlkGm, 16U * d);
            DataCopy(dg16, dgBlkGm, 16U * d);
            DataCopy(dAkk16, dAkkBlkGm, 256U);
            PipeBarrier<PIPE_ALL>();
            Cast(q16, qkBf[0], RoundMode::CAST_NONE, 16U * d);
            Cast(k16, qkBf[16U * d], RoundMode::CAST_NONE, 16U * d);
            Adds(dAqk16, tmpDAqk[base], 0.0f, 16, 16, pack16P);
            PipeBarrier<PIPE_V>();
            Muls(dAqk16, dAqk16, scale, 256U);
            PipeBarrier<PIPE_ALL>();

            for (uint32_t jj = 0; jj < 16U; ++jj) {
              const uint32_t jRow = base + jj;
              const uint32_t segE = (tokMeta.GetValue(jRow) >> MegaKdaVarlen::TOK_SEG_END_SHIFT) & 0xFFU;
              const uint32_t iEnd = (segE < base + 15U) ? segE : (base + 15U);
              const uint32_t cnt  = iEnd - jRow + 1U;

              Sub(exp16, gCum[jRow * d], gCum[jRow * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
              Sub(exp16[64], gCum[jRow * d + 64U], gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
              PipeBarrier<PIPE_V>();
              Mins(exp16, exp16, 0.0f, cnt * d);
              PipeBarrier<PIPE_V>();
              Exp(exp16, exp16, cnt * d);
              PipeBarrier<PIPE_V>();

              Mul(prodA, exp16, k16[jj * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
              Mul(prodA[64], exp16[64], k16[jj * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
              PipeBarrier<PIPE_V>();

              for (uint32_t r = 0; r < cnt; ++r) {
                scalVec.SetValue(r, dAqk16.GetValue((jj + r) * 16U + jj));
              }
              PipeBarrier<PIPE_ALL>();
              Brcb(scalBrcb, scalVec, 2, {1, 8});
              PipeBarrier<PIPE_V>();

              Mul(prodB, prodA, scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
              Mul(prodB[64], prodA[64], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
              PipeBarrier<PIPE_V>();
              Add(acc1[jRow * d], acc1[jRow * d], prodB, cnt * d);
              PipeBarrier<PIPE_V>();

              Mul(prodB, q16[jj * d], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
              Mul(prodB[64], q16[jj * d + 64U], scalBrcb, 64, static_cast<uint8_t>(cnt), scalP);
              PipeBarrier<PIPE_V>();

              if (cnt > 1U) {
                const uint32_t cntK = cnt - 1U;
                scalVec.SetValue(0, 0.0f);
                for (uint32_t r = 1U; r < cnt; ++r) {
                  scalVec.SetValue(r, dAkk16.GetValue((jj + r) * 16U + jj));
                }
                PipeBarrier<PIPE_ALL>();
                Brcb(scalBrcb, scalVec, 2, {1, 8});
                PipeBarrier<PIPE_V>();

                Mul(prodA[1U * d], prodA[1U * d], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                Mul(prodA[1U * d + 64U], prodA[1U * d + 64U], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                PipeBarrier<PIPE_V>();
                Add(acc2[(jRow + 1U) * d], acc2[(jRow + 1U) * d], prodA[1U * d], cntK * d);
                PipeBarrier<PIPE_V>();

                Mul(prodA[1U * d], k16[(jj + 1U) * d], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                Mul(prodA[1U * d + 64U], k16[(jj + 1U) * d + 64U], scalBrcb[1U * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                PipeBarrier<PIPE_V>();
                Mul(prodA[1U * d], prodA[1U * d], betaBrcb[(jRow + 1U) * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                Mul(prodA[1U * d + 64U], prodA[1U * d + 64U], betaBrcb[(jRow + 1U) * 8U], 64, static_cast<uint8_t>(cntK), scalP);
                PipeBarrier<PIPE_V>();
                Add(prodB[1U * d], prodB[1U * d], prodA[1U * d], cntK * d);
                PipeBarrier<PIPE_V>();
              }

              Mul(prodB, prodB, exp16, cnt * d);
              PipeBarrier<PIPE_V>();

              if (cnt > 1U) {
                const uint32_t cntK = cnt - 1U;
                Mul(prodA[1U * d], prodB[1U * d], k16[jj * d], 64, static_cast<uint8_t>(cntK), rowBrcbP);
                Mul(prodA[1U * d + 64U], prodB[1U * d + 64U], k16[jj * d + 64U], 64, static_cast<uint8_t>(cntK), rowBrcbP);
                PipeBarrier<PIPE_V>();
                Add(dg16[(jj + 1U) * d], dg16[(jj + 1U) * d], prodA[1U * d], cntK * d);
                PipeBarrier<PIPE_V>();
                uint32_t remG = cntK;
                while (remG > 1U) {
                  const uint32_t half = remG >> 1;
                  const uint32_t odd = remG & 1U;
                  Add(prodA[1U * d], prodA[1U * d], prodA[(1U + half + odd) * d], half * d);
                  PipeBarrier<PIPE_V>();
                  remG = half + odd;
                }
                Sub(dg16[jj * d], dg16[jj * d], prodA[1U * d], d);
                PipeBarrier<PIPE_V>();
              }

              uint32_t rem = cnt;
              while (rem > 1U) {
                const uint32_t half = rem >> 1;
                const uint32_t odd = rem & 1U;
                Add(prodB[0], prodB[0], prodB[(half + odd) * d], half * d);
                PipeBarrier<PIPE_V>();
                rem = half + odd;
              }
              Add(work[jRow * d], work[jRow * d], prodB[0], d);
              PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(dgBlkGm, dg16, 16U * d);
            PipeBarrier<PIPE_ALL>();
          }
        }
      } else {
        LocalTensor<float> dAqkDiag = buf.GetWithOffset<float>(1024U, uDAqk);
        LocalTensor<float> dAkkDiag = buf.GetWithOffset<float>(1024U, uDAqk + 4096U);
        LocalTensor<float> q16Fp    = buf.GetWithOffset<float>(16U * d, uDAqk + 8192U);
        LocalTensor<float> k16Fp    = buf.GetWithOffset<float>(16U * d, uDAqk + 16384U);
        LocalTensor<float> exp16Fp  = buf.GetWithOffset<float>(16U * d, uDAqk + 24576U);
        LocalTensor<float> prod16A  = buf.GetWithOffset<float>(16U * d, uBf);
        LocalTensor<float> prod16B  = buf.GetWithOffset<float>(16U * d, uBf + 8192U);
        BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};

        for (uint32_t a = 0; a < 4U; ++a) {
          const uint32_t base = a * 16U;
          GlobalTensor<bfloat16_t> qBlkGm, kBlkGm;
          qBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                                     (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
          kBlkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                                     (static_cast<uint64_t>(h) * S + tStart + base) * d, 16U * d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(bf[0], qBlkGm, 16U * d);
          DataCopy(bf[16U * d], kBlkGm, 16U * d);
          PipeBarrier<PIPE_ALL>();
          Cast(q16Fp, bf[0], RoundMode::CAST_NONE, 16U * d);
          Cast(k16Fp, bf[16U * d], RoundMode::CAST_NONE, 16U * d);
          PipeBarrier<PIPE_V>();

          for (uint32_t jj = 0; jj < 16U; ++jj) {
            const uint32_t jRow = base + jj;
            const uint32_t cnt = 16U - jj;
            const uint32_t off = jj * d;
            const uint32_t colOff = (a * 16U + jj) * 16U;

            Sub(exp16Fp[off], gCum[jRow * d], gCum[jRow * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
            Sub(exp16Fp[off + 64U], gCum[jRow * d + 64U], gCum[jRow * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
            PipeBarrier<PIPE_V>();
            Mins(exp16Fp[off], exp16Fp[off], 0.0f, cnt * d);
            PipeBarrier<PIPE_V>();
            Maxs(exp16Fp[off], exp16Fp[off], -80.0f, cnt * d);
            PipeBarrier<PIPE_V>();
            Exp(exp16Fp[off], exp16Fp[off], cnt * d);
            PipeBarrier<PIPE_V>();

            Mul(prod16A[off], exp16Fp[off], k16Fp[jj * d], 64, static_cast<uint8_t>(cnt), rowBrcbP);
            Mul(prod16A[off + 64U], exp16Fp[off + 64U], k16Fp[jj * d + 64U], 64, static_cast<uint8_t>(cnt), rowBrcbP);
            PipeBarrier<PIPE_V>();

            Brcb(scalBrcb, dAqkDiag[colOff], 2, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(prod16B[off], prod16A[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
            Mul(prod16B[off + 64U], prod16A[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
            PipeBarrier<PIPE_V>();
            Add(acc1[jRow * d], acc1[jRow * d], prod16B[off], cnt * d);
            PipeBarrier<PIPE_V>();

            Mul(prod16B[off], q16Fp[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
            Mul(prod16B[off + 64U], q16Fp[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
            PipeBarrier<PIPE_V>();

            if (cnt > 1U) {
              Brcb(scalBrcb, dAkkDiag[colOff], 2, {1, 8});
              PipeBarrier<PIPE_V>();
              Mul(prod16A[off], prod16A[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              Mul(prod16A[off + 64U], prod16A[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              PipeBarrier<PIPE_V>();
              Add(acc2[jRow * d], acc2[jRow * d], prod16A[off], cnt * d);
              PipeBarrier<PIPE_V>();

              Mul(prod16A[off], k16Fp[off], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              Mul(prod16A[off + 64U], k16Fp[off + 64U], scalBrcb[jj * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              PipeBarrier<PIPE_V>();
              Mul(prod16A[off], prod16A[off], betaBrcb[jRow * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              Mul(prod16A[off + 64U], prod16A[off + 64U], betaBrcb[jRow * 8U], 64, static_cast<uint8_t>(cnt), scalP);
              PipeBarrier<PIPE_V>();
              Add(prod16B[off], prod16B[off], prod16A[off], cnt * d);
              PipeBarrier<PIPE_V>();
            }

            Mul(prod16B[off], prod16B[off], exp16Fp[off], cnt * d);
            PipeBarrier<PIPE_V>();
            uint32_t rem = cnt;
            while (rem > 1U) {
              const uint32_t half = rem >> 1;
              const uint32_t odd = rem & 1U;
              Add(prod16B[off], prod16B[off], prod16B[off + (half + odd) * d], half * d);
              PipeBarrier<PIPE_V>();
              rem = half + odd;
            }
            Add(work[jRow * d], work[jRow * d], prod16B[off], d);
            PipeBarrier<PIPE_V>();
          }
        }
        PipeBarrier<PIPE_ALL>();
      }

      StampB2(stamps, 8U, record);

      // 2C. Combine inter-chunk terms, Q/K L2Norm_bwd, V/beta_bwd, dG, rev cumsum, kda_gate_bwd
      {
        GlobalTensor<float> stashDkNegGm, dGGm, dqgGm;
        stashDkNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DKNEG), C * d);
        dGGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DG), C * d);
        dqgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDqgOff) + hcIdx * C * d, C * d);

        // Overlap stashDkNegGm (MTE3) and exp(G) (V)!
        DataCopy(stashDkNegGm, work, C * d);
        Mins(tmpFull, gCum, 0.0f, C * d);
        PipeBarrier<PIPE_V>();
        Exp(tmpFull, tmpFull, C * d);
        PipeBarrier<PIPE_ALL>();

        // (i) dq_tot = dq_intra + scale * exp(G) * dqg -> acc1; load FP32 dqg directly into work!
        GlobalTensor<bfloat16_t> qGm;
        GlobalTensor<float> qrGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.qNormOff) +
                                (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
        qrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.qRstdOff) +
                                 static_cast<uint64_t>(h) * S + tStart, C);
        DataCopy(work, dqgGm, C * d);
        DataCopy(bf, qGm, C * d);
        DataCopy(rstdFp, qrGm, C);
        PipeBarrier<PIPE_ALL>();
        if (!finCarryH) {
          for (uint32_t r = 0; r < C; ++r) {
            if ((tokMeta.GetValue(r) & MegaKdaVarlen::TOK_IS_FIRST_SEG) == 0U) {
              Duplicate(work[r * d], 0.0f, d);
            }
          }
          PipeBarrier<PIPE_V>();
        }
        Mul(work, work, tmpFull, C * d);
        PipeBarrier<PIPE_V>();
        Axpy(acc1, work, scale, C * d);
        PipeBarrier<PIPE_ALL>();

        // (ii) Q L2Norm_bwd + stash dG_q (no redundant qNorm Cast!)
        Cast(tmpFull, bf, RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_V>();
        Mul(work, work, tmpFull, C * d);
        PipeBarrier<PIPE_V>();
        Muls(work, work, scale, C * d);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dGGm, work, C * d);  // inter-chunk query contribution
        PipeBarrier<PIPE_ALL>();
        Mul(work, tmpFull, acc1, C * d);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
        Add(work, work, work[64], 64, C, foldP);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scalVec, work, 64, static_cast<int32_t>(C), 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams sMul{1, 1, 0, 16, 16, 1};
        Mul(work, tmpFull, scalBrcb, 64, C, sMul);
        Mul(work[64], tmpFull[64], scalBrcb, 64, C, sMul);
        PipeBarrier<PIPE_V>();
        Sub(acc1, acc1, work, C * d);
        PipeBarrier<PIPE_V>();
        Brcb(scalBrcb, rstdFp, static_cast<uint8_t>(C / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(acc1, acc1, scalBrcb, 64, C, sMul);
        Mul(acc1[64], acc1[64], scalBrcb, 64, C, sMul);
        PipeBarrier<PIPE_V>();
        Cast(bf, acc1, RoundMode::CAST_RINT, C * d);
        PipeBarrier<PIPE_ALL>();
        {
          GlobalTensor<bfloat16_t> dqSiluGm;
          dqSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                       tStart * D + static_cast<uint64_t>(h) * d,
                                   static_cast<uint64_t>(C) * D);
          DataCopyParams stP{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
          DataCopy(dqSiluGm, bf, stP);
        }

        // (iii)+(iv) Overlap exp(G) and exp(G_last - G) with dqSiluGm store; load FP32 dkbg/dkg directly into work!
        Mins(tmpFull, gCum, 0.0f, C * d);
        PipeBarrier<PIPE_V>();
        Exp(tmpFull, tmpFull, C * d);
        PipeBarrier<PIPE_ALL>();

        GlobalTensor<float> dkbgGm, dkgGm;
        GlobalTensor<bfloat16_t> kGm;
        dkbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DKBG), C * d);
        dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                                (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
        DataCopy(work, dkbgGm, C * d);
        // Compute exp(G_last - G) into acc1 while loading FP32 dkbgGm into work!
        Adds(gRef, gCum[(C - 1U) * d], 0.0f, d);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams subLast{1, 1, 1, 16, 0, 16};
        Sub(acc1, gRef, gCum, 64, C, subLast);
        Sub(acc1[64], gRef[64], gCum[64], 64, C, subLast);
        PipeBarrier<PIPE_V>();
        Mins(acc1, acc1, 0.0f, C * d);
        PipeBarrier<PIPE_V>();
        Exp(acc1, acc1, C * d);
        PipeBarrier<PIPE_ALL>();

        // gCum is now DEAD for the rest of this job!
        if (!finCarryH) {
          for (uint32_t r = 0; r < C; ++r) {
            if ((tokMeta.GetValue(r) & MegaKdaVarlen::TOK_IS_FIRST_SEG) == 0U) {
              Duplicate(work[r * d], 0.0f, d);
            }
          }
          PipeBarrier<PIPE_V>();
        }
        Mul(work, work, tmpFull, C * d);
        PipeBarrier<PIPE_V>();
        Add(acc2, acc2, work, C * d);
        Mul(tmpFull, work, betaBrcb, 64, C, sMul);
        Mul(tmpFull[64], work[64], betaBrcb, 64, C, sMul);
        PipeBarrier<PIPE_ALL>();

        DataCopy(work, dkgGm, C * d);
        DataCopy(bf, kGm, C * d);
        PipeBarrier<PIPE_ALL>();
        if (finHasInternal) {
          for (uint32_t r = 0; r < C; ++r) {
            if ((tokMeta.GetValue(r) & MegaKdaVarlen::TOK_IS_LAST_SEG) == 0U) {
              Duplicate(work[r * d], 0.0f, d);
            }
          }
          PipeBarrier<PIPE_V>();
        }
        Mul(acc1, acc1, work, C * d);
        PipeBarrier<PIPE_ALL>();

        // Overlap 32 KB dGGm load into work with kNorm Cast + Mul!
        DataCopy(work, dGGm, C * d);
        Cast(gCum, bf, RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_V>();
        Mul(tmpFull, gCum, tmpFull, C * d);
        PipeBarrier<PIPE_ALL>();
        Add(tmpFull, tmpFull, work, C * d);
        PipeBarrier<PIPE_V>();

        // db_k -> dbTot; dk_pos = beta * acc2
        Mul(work, gCum, acc2, C * d);
        PipeBarrier<PIPE_V>();
        Add(work, work, work[64], 64, C, foldP);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dbTot, work, 64, static_cast<int32_t>(C), 1, 1, 16);
        Mul(acc2, acc2, betaBrcb, 64, C, sMul);
        Mul(acc2[64], acc2[64], betaBrcb, 64, C, sMul);
        PipeBarrier<PIPE_V>();

        StampB2(stamps, 9U, record);
        // inter-chunk negative key term: work = kNorm * exp(G_last - G) * dkg
        Mul(work, gCum, acc1, C * d);
        PipeBarrier<PIPE_V>();
        Sub(tmpFull, tmpFull, work, C * d);
        PipeBarrier<PIPE_V>();
        for (uint32_t st = 32U; st >= 1U; st >>= 1) {
          Add(work, work, work[st * d], st * d);
          PipeBarrier<PIPE_V>();
        }
        {
          GlobalTensor<float> egGm, dgamGm, krGm;
          egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d, d);
          dgamGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDgammaOff) + hcIdx * d, d);
          krGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.kRstdOff) +
                                   static_cast<uint64_t>(h) * S + tStart, C);
          DataCopy(gRef, egGm, d);
          DataCopy(dgGamma, dgamGm, d);
          DataCopy(rstdFp, krGm, C);
          PipeBarrier<PIPE_ALL>();
          Mul(dgGamma, dgGamma, gRef, d);
          PipeBarrier<PIPE_V>();
          Add(dgGamma, dgGamma, work[0], d);
          PipeBarrier<PIPE_V>();
          Add(tmpFull[(C - 1U) * d], tmpFull[(C - 1U) * d], dgGamma, d);
          PipeBarrier<PIPE_ALL>();
        }

        // Load stashDkNegGm -> work, combine dk_tot -> acc2
        DataCopy(work, stashDkNegGm, C * d);
        PipeBarrier<PIPE_ALL>();
        Add(work, work, acc1, C * d);
        PipeBarrier<PIPE_V>();
        Add(acc2, acc2, work, C * d);
        PipeBarrier<PIPE_V>();

        // (v) K L2Norm_bwd (gCum still holds kNorm!) -> write dk_silu
        Mul(acc1, gCum, acc2, C * d);
        PipeBarrier<PIPE_V>();
        Add(acc1, acc1, acc1[64], 64, C, foldP);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scalVec, acc1, 64, static_cast<int32_t>(C), 1, 1, 16);
        PipeBarrier<PIPE_V>();
        Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(work, gCum, scalBrcb, 64, C, sMul);
        Mul(work[64], gCum[64], scalBrcb, 64, C, sMul);
        PipeBarrier<PIPE_V>();
        Sub(acc2, acc2, work, C * d);
        PipeBarrier<PIPE_V>();
        Brcb(scalBrcb, rstdFp, static_cast<uint8_t>(C / 8U), {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(acc2, acc2, scalBrcb, 64, C, sMul);
        Mul(acc2[64], acc2[64], scalBrcb, 64, C, sMul);
        PipeBarrier<PIPE_V>();
        Cast(bf, acc2, RoundMode::CAST_RINT, C * d);
        PipeBarrier<PIPE_ALL>();
        // (vi) Overlap dkSiluGm MTE3 + intraGateGm/dvbGm/vGm MTE2 in ONE burst, then release slot to AIC!
        {
          GlobalTensor<bfloat16_t> dkSiluGm, vGm;
          GlobalTensor<float> dvbGm;
          dkSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                       (static_cast<uint64_t>(S) + tStart) * D + static_cast<uint64_t>(h) * d,
                                   static_cast<uint64_t>(C) * D);
          dvbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DVBETA), C * d);
          vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.vConvOff) +
                                  (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
          DataCopyParams stP{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
          auto workBf = work.ReinterpretCast<bfloat16_t>();
          DataCopy(dkSiluGm, bf, stP);
          DataCopy(gCum, intraGateGm, C * d);
          DataCopy(acc1, dvbGm, C * d);
          DataCopy(workBf, vGm, C * d);
          PipeBarrier<PIPE_ALL>();

          // Ring slot (laneBase & scratchLane) is now 100% dead -> release early so AIC runs WY(j+2) in parallel!
          CrossCoreSetFlag<0x2, PIPE_MTE3>(6U + slot);

          Add(tmpFull, tmpFull, gCum, C * d);
          Cast(gCum, workBf, RoundMode::CAST_NONE, C * d);
          PipeBarrier<PIPE_V>();
          Mul(acc2, gCum, acc1, C * d);
          PipeBarrier<PIPE_V>();
          Add(acc2, acc2, acc2[64], 64, C, foldP);
          PipeBarrier<PIPE_V>();
          WholeReduceSum(scalVec, acc2, 64, static_cast<int32_t>(C), 1, 1, 16);
          PipeBarrier<PIPE_V>();
          Add(dbTot, dbTot, scalVec, C);
          PipeBarrier<PIPE_V>();

          Muls(scalVec, betaFp, -1.0f, C);
          PipeBarrier<PIPE_V>();
          Adds(scalVec, scalVec, 1.0f, C);
          PipeBarrier<PIPE_V>();
          Mul(scalVec, scalVec, betaFp, C);
          PipeBarrier<PIPE_V>();
          Mul(dbTot, dbTot, scalVec, C);
          PipeBarrier<PIPE_ALL>();

          GlobalTensor<float> dbHeadGm;
          dbHeadGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) +
                                       static_cast<uint64_t>(h) * S + tStart, C);
          DataCopy(dbHeadGm, dbTot, C);

          Mul(acc1, acc1, betaBrcb, 64, C, sMul);
          Mul(acc1[64], acc1[64], betaBrcb, 64, C, sMul);
          PipeBarrier<PIPE_V>();
          Cast(bf, acc1, RoundMode::CAST_RINT, C * d);
          PipeBarrier<PIPE_ALL>();
          GlobalTensor<bfloat16_t> dvSiluGm;
          dvSiluGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) +
                                       (2ULL * S + tStart) * D + static_cast<uint64_t>(h) * d,
                                   static_cast<uint64_t>(C) * D);
          DataCopy(dvSiluGm, bf, stP);
        }

        // Overlap dvSiluGm MTE3 + gInGm MTE2 with the 6-step parallel reverse inclusive cumsum!
        GlobalTensor<bfloat16_t> gInGm, dgOutGm;
        gInGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_G_IN]) +
                                  tStart * D + static_cast<uint64_t>(h) * d,
                              static_cast<uint64_t>(C) * D);
        dgOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_DG_IN]) +
                                    tStart * D + static_cast<uint64_t>(h) * d,
                                static_cast<uint64_t>(C) * D);
        DataCopyParams inPG{static_cast<uint16_t>(C), dBlockLen, dRowStride, 0};
        DataCopy(work.ReinterpretCast<bfloat16_t>(), gInGm, inPG);

        StampB2(stamps, 10U, record);
        // (vii) Reverse inclusive cumsum on tmpFull (dG -> dg_step), segmented if mixed chunk
        if (!finHasInternal) {
          Adds(acc1[63 * d], tmpFull[63 * d], 0.0f, 1 * d);
          Add(acc1[0], tmpFull[0], tmpFull[1 * d], 63 * d);
          PipeBarrier<PIPE_V>();
          Adds(tmpFull[62 * d], acc1[62 * d], 0.0f, 2 * d);
          Add(tmpFull[0], acc1[0], acc1[2 * d], 62 * d);
          PipeBarrier<PIPE_V>();
          Adds(acc1[60 * d], tmpFull[60 * d], 0.0f, 4 * d);
          Add(acc1[0], tmpFull[0], tmpFull[4 * d], 60 * d);
          PipeBarrier<PIPE_V>();
          Adds(tmpFull[56 * d], acc1[56 * d], 0.0f, 8 * d);
          Add(tmpFull[0], acc1[0], acc1[8 * d], 56 * d);
          PipeBarrier<PIPE_V>();
          Adds(acc1[48 * d], tmpFull[48 * d], 0.0f, 16 * d);
          Add(acc1[0], tmpFull[0], tmpFull[16 * d], 48 * d);
          PipeBarrier<PIPE_V>();
          Adds(tmpFull[32 * d], acc1[32 * d], 0.0f, 32 * d);
          Add(tmpFull[0], acc1[0], acc1[32 * d], 32 * d);
          PipeBarrier<PIPE_ALL>();
        } else {
          // 6-step parallel masked Hillis-Steele segmented reverse inclusive cumsum (replaces 63 serial steps!)
          uint8_t docId[64];
          for (uint32_t r = 0; r < C; ++r) {
            docId[r] = static_cast<uint8_t>((tokMeta.GetValue(r) >> MegaKdaVarlen::TOK_DOC_LOCAL_SHIFT) & 0xFFU);
          }
          for (uint32_t sIdx = 0; sIdx < 6U; ++sIdx) {
            const uint32_t stride = 1U << sIdx;
            const uint32_t nValid = C - stride;
            auto src = ((sIdx & 1U) == 0U) ? tmpFull : acc1;
            auto dst = ((sIdx & 1U) == 0U) ? acc1 : tmpFull;
            for (uint32_t r = 0; r < nValid; ++r) {
              scalVec.SetValue(r, (docId[r] == docId[r + stride]) ? 1.0f : 0.0f);
            }
            for (uint32_t r = nValid; r < C; ++r) {
              scalVec.SetValue(r, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(acc2, src[stride * d], scalBrcb, 64, static_cast<uint8_t>(nValid), sMul);
            Mul(acc2[64], src[stride * d + 64U], scalBrcb, 64, static_cast<uint8_t>(nValid), sMul);
            PipeBarrier<PIPE_V>();
            Add(dst[0], src[0], acc2[0], nValid * d);
            Adds(dst[nValid * d], src[nValid * d], 0.0f, stride * d);
            PipeBarrier<PIPE_V>();
          }
          PipeBarrier<PIPE_ALL>();
        }

        StampB2(stamps, 11U, record);
        // (viii) kda_gate_bwd -> d_g_in + partial d_a_log, d_dt_bias
        const float A = useHeadOwned ? aValCache[hSlot]
            : MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(io[B_A_LOG]), h, aLogTile);
        Cast(acc1, work.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, C * d);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams bAdd{1, 1, 1, 16, 16, 0};
        auto curDtBias = useHeadOwned ? dtBiasCache[hSlot * d] : dtBias;
        Add(acc1, acc1, curDtBias, 64, C, bAdd);
        Add(acc1[64], acc1[64], curDtBias[64], 64, C, bAdd);
        PipeBarrier<PIPE_V>();

        if (t->hasLowerBound != 0U) {
          const float lbA = lowerBound * A;
          Muls(work, acc1, -A, C * d);
          PipeBarrier<PIPE_V>();
          Mins(work, work, 80.0f, C * d);
          PipeBarrier<PIPE_V>();
          Maxs(work, work, -80.0f, C * d);
          PipeBarrier<PIPE_V>();
          Exp(work, work, C * d);
          PipeBarrier<PIPE_V>();
          Adds(work, work, 1.0f, C * d);
          Duplicate(acc2, 1.0f, C * d);
          PipeBarrier<PIPE_V>();
          Div(work, acc2, work, C * d);
          PipeBarrier<PIPE_V>();
          Muls(acc2, work, -lbA, C * d);
          PipeBarrier<PIPE_V>();
          Adds(acc2, acc2, lbA, C * d);
          PipeBarrier<PIPE_V>();
          Mul(acc2, acc2, work, C * d);
          PipeBarrier<PIPE_V>();
          Mul(work, tmpFull, acc2, C * d);
          PipeBarrier<PIPE_V>();
          Mul(acc1, work, acc1, C * d);
          PipeBarrier<PIPE_V>();
        } else {
          Maxs(acc2, acc1, 0.0f, C * d);
          Abs(gCum, acc1, C * d);
          PipeBarrier<PIPE_V>();
          Muls(gCum, gCum, -1.0f, C * d);
          PipeBarrier<PIPE_V>();
          Exp(gCum, gCum, C * d);
          PipeBarrier<PIPE_V>();
          Adds(gCum, gCum, 1.0f, C * d);
          PipeBarrier<PIPE_V>();
          Ln(gCum, gCum, C * d);
          PipeBarrier<PIPE_V>();
          Add(gCum, acc2, gCum, C * d);
          PipeBarrier<PIPE_V>();
          Muls(gCum, gCum, -A, C * d);
          PipeBarrier<PIPE_V>();

          Muls(work, acc1, -1.0f, C * d);
          PipeBarrier<PIPE_V>();
          Mins(work, work, 80.0f, C * d);
          PipeBarrier<PIPE_V>();
          Maxs(work, work, -80.0f, C * d);
          PipeBarrier<PIPE_V>();
          Exp(work, work, C * d);
          PipeBarrier<PIPE_V>();
          Adds(work, work, 1.0f, C * d);
          Duplicate(acc2, 1.0f, C * d);
          PipeBarrier<PIPE_V>();
          Div(work, acc2, work, C * d);
          PipeBarrier<PIPE_V>();
          Muls(work, work, -A, C * d);
          PipeBarrier<PIPE_V>();
          Mul(work, work, tmpFull, C * d);
          PipeBarrier<PIPE_V>();
          Mul(acc1, tmpFull, gCum, C * d);
          PipeBarrier<PIPE_V>();
        }

        Cast(bf, work, RoundMode::CAST_RINT, C * d);
        PipeBarrier<PIPE_ALL>();
        DataCopyParams outPG{static_cast<uint16_t>(C), dBlockLen, 0, dRowStride};
        DataCopy(dgOutGm, bf, outPG);

        // Overlap 64->1 row tree reductions with dgOutGm MTE3 store!
        for (uint32_t st = 32U; st >= 1U; st >>= 1) {
          Add(work, work, work[st * d], st * d);
          Add(acc1, acc1, acc1[st * d], st * d);
          PipeBarrier<PIPE_V>();
        }
        Add(acc1[0], acc1[0], acc1[64], 64);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(scalVec, acc1[0], 64, 1, 1, 1, 16);
        PipeBarrier<PIPE_ALL>();

        if (useHeadOwned) {
          Add(dtBiasAcc[hSlot * d], dtBiasAcc[hSlot * d], work[0], d);
          aLogAcc[hSlot] += scalVec.GetValue(0);
          PipeBarrier<PIPE_V>();
        } else {
          GlobalTensor<float> pbGm;
          pbGm.SetGlobalBuffer(pDtBiasPtr + static_cast<uint64_t>(h) * d, d);
          DataCopy(gRef, pbGm, d);
          PipeBarrier<PIPE_ALL>();
          Add(gRef, gRef, work[0], d);
          PipeBarrier<PIPE_ALL>();
          DataCopy(pbGm, gRef, d);
          PipeBarrier<PIPE_ALL>();
          GlobalTensor<float> paGm;
          paGm.SetGlobalBuffer(pALogPtr, static_cast<uint32_t>(aLogStrideF));
          DataCopy(rowTmp, paGm, static_cast<uint32_t>(aLogStrideF));
          PipeBarrier<PIPE_ALL>();
          rowTmp.SetValue(h, rowTmp.GetValue(h) + scalVec.GetValue(0));
          PipeBarrier<PIPE_ALL>();
          DataCopy(paGm, rowTmp, static_cast<uint32_t>(aLogStrideF));
          PipeBarrier<PIPE_ALL>();
        }
      }
      StampB2(stamps, 12U, record);
      }  // doFinish
    }

    if (useHeadOwned) {
      // Flush head-owned dtBiasAcc directly to io[B_DDT_BIAS], and aLogAcc to 32B-aligned per-AIV slot!
      for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
        const uint32_t hOwn = ((core + hs * numCube) << 1) + lane;
        GlobalTensor<float> dGm;
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DDT_BIAS]) + static_cast<uint64_t>(hOwn) * d, d);
        DataCopy(dGm, dtBiasAcc[hs * d], d);
      }
      Duplicate(aLogTile, 0.0f, 8);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
        aLogTile.SetValue(hs, aLogAcc[hs]);
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> paSlotGm;
      paSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff) + wid * 8U, 8U);
      DataCopy(paSlotGm, aLogTile, 8U);
      PipeBarrier<PIPE_ALL>();
    }

    pipe.Destroy();
    if (trace) {
      FlushB2(io[B_EVENT], 1U + lane, samples, 13U);
    }
  }
}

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

  // The convolution saved preactivation is BF16 in the model.
  Cast(duCur, uFp, RoundMode::CAST_RINT, curT * cols);
  PipeBarrier<PIPE_V>();
  Cast(uFp, duCur, RoundMode::CAST_NONE, curT * cols);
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
      const uint32_t bv = (tokMetaPtr->GetValue(r) >> MegaKdaVarlen::TOK_BWD_VALID_SHIFT) & MegaKdaVarlen::TOK_BWD_VALID_MASK;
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

__aicore__ inline void RunPhaseB3ConvBwdAndReduce(uint32_t wid, int32_t gen, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t numAiv = 2U * t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t D = H * d;
    const uint32_t cp = t->cpSize;
    const uint32_t rank = t->cpRank;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);
    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];

    const uint32_t hTile = ((H & 3U) == 0U && (H / 4U) <= numAiv) ? 4U : 1U;
    const uint32_t numGroups = H / hTile;
    const uint32_t slicesPerGroup = numAiv / numGroups;
    const uint32_t activeAivs = numGroups * slicesPerGroup;
    const uint32_t cols = hTile * d;
    constexpr uint32_t BT = 16U;

    const uint32_t inIdxs[3]    = {B_Q_IN, B_K_IN, B_V_IN};
    const uint32_t wConvIdxs[3] = {B_WCONV_Q, B_WCONV_K, B_WCONV_V};
    const uint32_t dInIdxs[3]   = {B_DQ_IN, B_DK_IN, B_DV_IN};

    // Step B3.1: For CP>1 & rank>0, all sIdx==0 AIVs compute ONLY the 3 halo rows du[0..2]
    if (cp > 1U) {
      if (rank > 0U && wid < activeAivs && (wid % slicesPerGroup) == 0U) {
        const uint32_t g4 = wid / slicesPerGroup;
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

        for (uint32_t which = 0; which < 3U; ++which) {
          {
            GlobalTensor<bfloat16_t> wGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[wConvIdxs[which]]) +
                                    static_cast<uint64_t>(cOff) * 4U, cols * 4U);
            DataCopy(outBf, wGm, cols * 4U);
            PipeBarrier<PIPE_ALL>();
            Cast(tmp, outBf, RoundMode::CAST_NONE, cols * 4U);
            GatherConvTaps(w4, tmp, uFp, cols);
            PipeBarrier<PIPE_ALL>();
          }
          __gm__ bfloat16_t *xBase = reinterpret_cast<__gm__ bfloat16_t *>(io[inIdxs[which]]);
          __gm__ bfloat16_t *fwdHaloBase =
              reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.haloQkvOff) + static_cast<uint64_t>(which) * 3ULL * D;
          __gm__ bfloat16_t *dSiluBase =
              reinterpret_cast<__gm__ bfloat16_t *>(ws + t->wsDSiluOff) + static_cast<uint64_t>(which) * S * D;
          __gm__ bfloat16_t *sendHaloBase =
              reinterpret_cast<__gm__ bfloat16_t *>(io[B_SEND_BUF] + t->sendHaloOff) + static_cast<uint64_t>(which) * 3ULL * D;

          GlobalTensor<bfloat16_t> hGm, xGm;
          hGm.SetGlobalBuffer(fwdHaloBase + cOff, 3ULL * D);
          xGm.SetGlobalBuffer(xBase + cOff, 3ULL * D);
          DataCopyParams cp3{3, blockLen, rowStride, 0};
          DataCopy(outBf, hGm, cp3);
          DataCopy(outBf[3U * cols], xGm, cp3);
          PipeBarrier<PIPE_ALL>();
          Cast(xFp, outBf, RoundMode::CAST_NONE, 6U * cols);
          PipeBarrier<PIPE_V>();

          ComputeConvSiluBwdTileFp(xFp, w4, uFp, sFp, tmp, outBf, dSiluBase, 0ULL, 3U, cOff, D, cols, blockLen, rowStride, wMul,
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

          GlobalTensor<bfloat16_t> shGm;
          shGm.SetGlobalBuffer(sendHaloBase + cOff, 3ULL * D);
          DataCopyParams out3{3, blockLen, 0, rowStride};
          DataCopy(shGm, outBf, out3);
          PipeBarrier<PIPE_ALL>();
        }
        pipe.Destroy();
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();  // Match AIC SyncAll #1 (B3.1)

#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
      if (wid == 0U && rank > 0U) {
        const uint32_t elems3 = 3U * D;
        BwdShmemPutSet(io[B_RECV_BUF], io[B_SEND_BUF], io[B_EVENT], 0, gen,
                       static_cast<int64_t>(t->recvHaloOff), static_cast<int64_t>(t->sendHaloOff),
                       static_cast<int64_t>(3ULL * elems3 * 2ULL), static_cast<int64_t>(rank - 1U), true);
      }
#endif
      PipeBarrier<PIPE_ALL>();
      SyncAll();  // Match AIC SyncAll #2 (B3.2)
    } else {
      PipeBarrier<PIPE_ALL>();
      SyncAll();  // Match AIC SyncAll #1 (B3.1) when cp==1
    }

    // Step B3.3: Single-Pass Fused SiLU_bwd + ShortConv1d_bwd with Single-Cast xFp, MulAddDst, and du Ping-Pong!
    if (wid < activeAivs) {
      const uint32_t g4 = wid / slicesPerGroup;
      const uint32_t sIdx = wid % slicesPerGroup;
      const uint32_t cOff = g4 * cols;
      const uint32_t rowsPerSlice = (((S + slicesPerGroup - 1U) / slicesPerGroup) + 7U) & ~7U;
      const uint32_t rStart = sIdx * rowsPerSlice;
      const uint32_t rEnd = (rStart + rowsPerSlice <= S) ? (rStart + rowsPerSlice) : S;

      // Peak UB = 188.2 KB < 192 KB
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      const uint32_t uXFp   = 0;                                        // 19*512*4 = 38 KB (also reused as duFp!)
      const uint32_t uDu0   = uXFp + (BT + 3U) * cols * 4U;             // 19*512*2 = 19 KB
      const uint32_t uDu1   = uDu0 + (BT + 3U) * cols * 2U + 64U;       // 19*512*2 = 19 KB
      const uint32_t uW4    = uDu1 + (BT + 3U) * cols * 2U + 64U;       // 4*512*4  = 8 KB
      const uint32_t uDwAcc = uW4 + 4U * cols * 4U;                     // 4*512*4  = 8 KB
      const uint32_t uU     = uDwAcc + 4U * cols * 4U;                  // 16*512*4 = 32 KB
      const uint32_t uS     = uU + BT * cols * 4U;                      // 16*512*4 = 32 KB (aliases xPadBf & outBf)
      const uint32_t uTmp    = uS + BT * cols * 4U;                     // 16*512*4 = 32 KB
      const uint32_t uMeta0  = uTmp + BT * cols * 4U;                   // 64 B
      const uint32_t uMeta1  = uMeta0 + BT * 4U;                        // 64 B
      pipe.InitBuffer(buf, uMeta1 + BT * 4U + 64U);

      LocalTensor<float> xFp           = buf.GetWithOffset<float>((BT + 3U) * cols, uXFp);
      LocalTensor<bfloat16_t> duBuf[2] = {
          buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu0),
          buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu1),
      };
      LocalTensor<float> w4            = buf.GetWithOffset<float>(4U * cols, uW4);
      LocalTensor<float> dwAcc         = buf.GetWithOffset<float>(4U * cols, uDwAcc);
      LocalTensor<float> uFp           = buf.GetWithOffset<float>(BT * cols, uU);
      LocalTensor<float> sFp           = buf.GetWithOffset<float>(BT * cols, uS);
      LocalTensor<float> tmp           = buf.GetWithOffset<float>(BT * cols, uTmp);
      LocalTensor<uint32_t> metaBuf[2] = {
          buf.GetWithOffset<uint32_t>(BT, uMeta0),
          buf.GetWithOffset<uint32_t>(BT, uMeta1),
      };
      LocalTensor<bfloat16_t> xPadBf   = sFp.ReinterpretCast<bfloat16_t>();
      LocalTensor<bfloat16_t> outBf    = sFp.ReinterpretCast<bfloat16_t>();

      const uint16_t blockLen = static_cast<uint16_t>((cols * 2U) / 32U);
      const uint16_t rowStride = static_cast<uint16_t>(((D - cols) * 2U) / 32U);
      const uint8_t fpRowBlk = static_cast<uint8_t>((cols * 4U) / 32U);
      BinaryRepeatParams wMul{1, 1, 1, fpRowBlk, fpRowBlk, 0};
      bool haloWaited = false;

      for (uint32_t which = 0; which < 3U; ++which) {
        Duplicate(dwAcc, 0.0f, 4U * cols);
        PipeBarrier<PIPE_V>();

        if (rStart < rEnd) {
          {
            GlobalTensor<bfloat16_t> wGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[wConvIdxs[which]]) +
                                    static_cast<uint64_t>(cOff) * 4U, cols * 4U);
            DataCopy(duBuf[0], wGm, cols * 4U);
            PipeBarrier<PIPE_ALL>();
            Cast(tmp, duBuf[0], RoundMode::CAST_NONE, cols * 4U);
            GatherConvTaps(w4, tmp, uFp, cols);
            PipeBarrier<PIPE_ALL>();
          }

          __gm__ bfloat16_t *xBase = reinterpret_cast<__gm__ bfloat16_t *>(io[inIdxs[which]]);
          __gm__ bfloat16_t *dxBase = reinterpret_cast<__gm__ bfloat16_t *>(io[dInIdxs[which]]);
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
              DataCopy(metaBuf[curSlot], tmGm, mLoad);
              PipeBarrier<PIPE_ALL>();
            }

            // 2. Compute duBuf[curSlot][0..curT-1] using single-cast xFp + MulAddDst!
            ComputeConvSiluBwdTileFp(xFp, w4, uFp, sFp, tmp, duBuf[curSlot], dSiluBase,
                                     static_cast<uint64_t>(bStart), curT, cOff, D, cols, blockLen, rowStride, wMul,
                                     t->hasVarlen != 0U, &metaBuf[curSlot]);

            // 3. Accumulate dwAcc[tau] += sum_t duCur[t] * xFp[t + tau] (ZERO x Cast!)
            Cast(uFp, duBuf[curSlot], RoundMode::CAST_NONE, curT * cols);
            PipeBarrier<PIPE_V>();
            for (uint32_t tau = 0; tau < 4U; ++tau) {
              Mul(tmp, xFp[tau * cols], uFp, curT * cols);
              PipeBarrier<PIPE_V>();
              if (t->hasVarlen != 0U && tau < 3U) {
                for (uint32_t r = 0; r < curT; ++r) {
                  const uint32_t fv = metaBuf[curSlot].GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
                  if (fv < (3U - tau)) {
                    Duplicate(tmp[r * cols], 0.0f, cols);
                  }
                }
                PipeBarrier<PIPE_V>();
              }
              for (uint32_t st = curT >> 1; st >= 1U; st >>= 1) {
                Add(tmp, tmp, tmp[st * cols], st * cols);
                PipeBarrier<PIPE_V>();
              }
              Add(dwAcc[tau * cols], dwAcc[tau * cols], tmp[0], cols);
              PipeBarrier<PIPE_V>();
            }

            // 4. Emit dx for PREVIOUS tile (ZERO duCur->duPrev full copy; only 3 boundary rows copied!)
            if (hasPrev) {
              DataCopy(duBuf[prevSlot][prevT * cols], duBuf[curSlot], 3U * cols);
              PipeBarrier<PIPE_ALL>();
              EmitConvDxTileFp(duBuf[prevSlot], xFp, w4, uFp, outBf, dxBase,
                               static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                               t->hasVarlen != 0U, &metaBuf[prevSlot]);
            }

            hasPrev = true;
            prevSlot = curSlot;
            prevStart = bStart;
            prevT = curT;
          }

          // 5. Emit dx for the LAST tile [prevStart .. rEnd-1]
          if (hasPrev) {
            const uint32_t tmpSlot = prevSlot ^ 1U;
            if (rEnd < S) {
              GlobalTensor<bfloat16_t> xGm;
              xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(rEnd - 3U) * D + cOff, 6ULL * D);
              DataCopyParams cp6{6, blockLen, rowStride, 0};
              DataCopy(xPadBf, xGm, cp6);
              PipeBarrier<PIPE_ALL>();
              Cast(xFp, xPadBf, RoundMode::CAST_NONE, 6U * cols);
              PipeBarrier<PIPE_V>();
              if (t->hasVarlen != 0U) {
                GlobalTensor<uint32_t> tmGm;
                tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + rEnd, 8U);
                DataCopy(metaBuf[tmpSlot], tmGm, 8U);
                PipeBarrier<PIPE_ALL>();
              }
              ComputeConvSiluBwdTileFp(xFp, w4, uFp, sFp, tmp, duBuf[tmpSlot], dSiluBase,
                                       static_cast<uint64_t>(rEnd), 3U, cOff, D, cols, blockLen, rowStride, wMul,
                                       t->hasVarlen != 0U, &metaBuf[tmpSlot]);
              DataCopy(duBuf[prevSlot][prevT * cols], duBuf[tmpSlot], 3U * cols);
              PipeBarrier<PIPE_ALL>();
            } else if (rank + 1U < cp && cp > 1U) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
              if (!haloWaited) {
                aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(io[B_EVENT]), ACLSHMEM_CMP_GE, gen);
                haloWaited = true;
              }
#endif
              GlobalTensor<bfloat16_t> rhGm;
              rhGm.SetGlobalBuffer(revHaloBase + cOff, 3ULL * D);
              DataCopyParams cpH{3, blockLen, rowStride, 0};
              DataCopy(duBuf[prevSlot][prevT * cols], rhGm, cpH);
              PipeBarrier<PIPE_ALL>();
            } else {
              Duplicate(tmp, 0.0f, 3U * cols);
              PipeBarrier<PIPE_V>();
              Cast(duBuf[prevSlot][prevT * cols], tmp, RoundMode::CAST_RINT, 3U * cols);
              PipeBarrier<PIPE_ALL>();
            }
            EmitConvDxTileFp(duBuf[prevSlot], xFp, w4, uFp, outBf, dxBase,
                             static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                             t->hasVarlen != 0U, &metaBuf[prevSlot]);
          }
        }

        // Transpose dwAcc [4, cols] -> tmp [cols, 4] and store to wsPartialWConvOff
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
        ShiftLeft(taps, taps, hTile == 4U ? 11U : 9U, cols * 4U);
        ShiftLeft(channels, channels, uint32_t{2}, cols * 4U);
        PipeBarrier<PIPE_V>();
        Add(indices, indices, taps.ReinterpretCast<int32_t>(), cols * 4U);
        PipeBarrier<PIPE_V>();
        Gather(tmp, dwAcc, channels, 0U, cols * 4U);
        PipeBarrier<PIPE_ALL>();
        {
          GlobalTensor<float> pwGm;
          pwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialWConvOff) +
                                   ((static_cast<uint64_t>(sIdx) * 3ULL + which) * D + cOff) * 4ULL,
                               cols * 4U);
          DataCopy(pwGm, tmp, cols * 4U);
          PipeBarrier<PIPE_ALL>();
        }
      }
      pipe.Destroy();
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    // Step B3.4: Epilogue Reductions + Vectorized 48-AIV d_beta_in Transpose
    {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 8192U * 4U + 4096U * 4U + 4096U * 2U + 1024U * 4U + 64U);
      LocalTensor<float> tmp        = buf.GetWithOffset<float>(8192U, 0);
      LocalTensor<float> acc        = buf.GetWithOffset<float>(4096U, 8192U * 4U);
      LocalTensor<bfloat16_t> bf    = buf.GetWithOffset<bfloat16_t>(4096U, 12288U * 4U);
      LocalTensor<uint32_t> gOffs   = buf.GetWithOffset<uint32_t>(1024U, 12288U * 4U + 4096U * 2U);

      // 1. Reduce d_o_norm_weight [numAiv, d] -> [d] (batched load + tree reduction)
      if (wid == 0U) {
        __gm__ float *pnBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialNormOff);
        if (numAiv * d <= 8192U) {
          GlobalTensor<float> sGm;
          sGm.SetGlobalBuffer(pnBase, numAiv * d);
          DataCopy(tmp, sGm, numAiv * d);
          PipeBarrier<PIPE_ALL>();
          uint32_t rem = numAiv;
          while (rem > 1U) {
            const uint32_t half = rem >> 1;
            const uint32_t odd = rem & 1U;
            Add(tmp, tmp, tmp[(half + odd) * d], half * d);
            PipeBarrier<PIPE_V>();
            rem = half + odd;
          }
          PipeBarrier<PIPE_ALL>();
          GlobalTensor<float> dGm;
          dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
          DataCopy(dGm, tmp, d);
          PipeBarrier<PIPE_ALL>();
        } else {
          Duplicate(acc, 0.0f, d);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t a = 0; a < numAiv; ++a) {
            GlobalTensor<float> sGm;
            sGm.SetGlobalBuffer(pnBase + a * d, d);
            DataCopy(tmp, sGm, d);
            PipeBarrier<PIPE_ALL>();
            Add(acc, acc, tmp, d);
            PipeBarrier<PIPE_ALL>();
          }
          GlobalTensor<float> dGm;
          dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
          DataCopy(dGm, acc, d);
          PipeBarrier<PIPE_ALL>();
        }
      }

      const float lowerBoundB3 = BitsToFloatBwd(t->lowerBoundBits);
      const bool useHeadOwnedB3 = (t->hasLowerBound != 0U) && (lowerBoundB3 >= -5.5f) &&
                                  ((H >> 1) % t->numCubeCores) == 0U && ((H >> 1) / t->numCubeCores) <= 2U;

      // 2. Gather or Reduce d_a_log -> [H]
      if (wid == 1U || numAiv == 1U) {
        if (useHeadOwnedB3) {
          const uint32_t headsPerAiv = (H >> 1) / t->numCubeCores;
          const uint32_t totalSlots = numAiv * 8U;
          GlobalTensor<float> srcAll;
          srcAll.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff), totalSlots);
          DataCopy(tmp, srcAll, totalSlots);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t a = 0; a < numAiv; ++a) {
            const uint32_t cId = a >> 1;
            const uint32_t lId = a & 1U;
            for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
              const uint32_t hOwn = ((cId + hs * t->numCubeCores) << 1) + lId;
              acc.SetValue(hOwn, tmp.GetValue(a * 8U + hs));
            }
          }
          PipeBarrier<PIPE_ALL>();
          GlobalTensor<float> output;
          output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]), H);
          DataCopyExtParams copy{1, H * 4U, 0, 0, 0};
          DataCopyPad(output, acc, copy);
          PipeBarrier<PIPE_ALL>();
        } else {
          const uint32_t aStride = (H + 7U) & ~7U;
          __gm__ float *base = reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff);
          for (uint32_t h0 = 0; h0 < H; h0 += 64U) {
            const uint32_t count = (H - h0 < 64U) ? H - h0 : 64U;
            const uint32_t aligned = (count + 7U) & ~7U;
            Duplicate(acc, 0.0f, aligned);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t a = 0; a < numAiv; ++a) {
              GlobalTensor<float> source;
              source.SetGlobalBuffer(base + static_cast<uint64_t>(a) * aStride + h0, aligned);
              DataCopy(tmp, source, aligned);
              PipeBarrier<PIPE_ALL>();
              Add(acc, acc, tmp, aligned);
              PipeBarrier<PIPE_ALL>();
            }
            GlobalTensor<float> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]) + h0, count);
            DataCopyExtParams copy{1, count * 4U, 0, 0, 0};
            DataCopyPad(output, acc, copy);
            PipeBarrier<PIPE_ALL>();
          }
        }
      }

      // 3. Reduce d_dt_bias [numAiv, D] -> [D] (already written directly in B2 when useHeadOwnedB3)
      if (!useHeadOwnedB3) {
        __gm__ float *pbBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialDtBiasOff);
        for (uint32_t h = wid; h < H; h += numAiv) {
          Duplicate(acc, 0.0f, d);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t a = 0; a < numAiv; ++a) {
            GlobalTensor<float> sGm;
            sGm.SetGlobalBuffer(pbBase + static_cast<uint64_t>(a) * D + static_cast<uint64_t>(h) * d, d);
            DataCopy(tmp, sGm, d);
            PipeBarrier<PIPE_ALL>();
            Add(acc, acc, tmp, d);
            PipeBarrier<PIPE_ALL>();
          }
          GlobalTensor<float> dGm;
          dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DDT_BIAS]) + static_cast<uint64_t>(h) * d, d);
          DataCopy(dGm, acc, d);
          PipeBarrier<PIPE_ALL>();
        }
      }

      // 4. Reduce d_w_conv [slicesPerGroup, 3*D*4] -> [3*D*4]
      const uint64_t totalWConv = 3ULL * D * 4ULL;
      const uint64_t wTile = 2048ULL;
      const uint64_t nWTiles = (totalWConv + wTile - 1ULL) / wTile;
      __gm__ float *pwBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialWConvOff);
      for (uint64_t ti = wid; ti < nWTiles; ti += numAiv) {
        const uint64_t off = ti * wTile;
        const uint32_t cur = static_cast<uint32_t>((off + wTile <= totalWConv) ? wTile : (totalWConv - off));
        Duplicate(acc, 0.0f, cur);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t s = 0; s < slicesPerGroup; ++s) {
          GlobalTensor<float> sGm;
          sGm.SetGlobalBuffer(pwBase + static_cast<uint64_t>(s) * totalWConv + off, cur);
          DataCopy(tmp, sGm, cur);
          PipeBarrier<PIPE_ALL>();
          Add(acc, acc, tmp, cur);
          PipeBarrier<PIPE_ALL>();
        }
        GlobalTensor<float> dGm;
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DW_CONV]) + off, cur);
        DataCopy(dGm, acc, cur);
        PipeBarrier<PIPE_ALL>();
      }

      // 5. Vectorized 48-AIV Transpose d_beta_in [H, S] FP32 -> [S, H] BF16
      __gm__ float *dbHeadBase = reinterpret_cast<__gm__ float *>(ws + t->wsDOOff);
      __gm__ bfloat16_t *dbOutBase = reinterpret_cast<__gm__ bfloat16_t *>(io[B_DBETA_IN]);
      constexpr uint32_t betaHeadTile = 16U;
      const uint32_t numHeadBlks = (H + betaHeadTile - 1U) / betaHeadTile;
      const uint32_t totalBetaTasks = numChunks * numHeadBlks;
      if (wid < totalBetaTasks) {
        auto gIdxI = gOffs.ReinterpretCast<int32_t>();
        auto rTmp  = acc.ReinterpretCast<uint32_t>();
        CreateVecIndex(gIdxI, int32_t{0}, C * betaHeadTile);
        PipeBarrier<PIPE_V>();
        ShiftRight(rTmp, gOffs, uint32_t{4}, C * betaHeadTile);
        ShiftLeft(gOffs, gOffs, uint32_t{28}, C * betaHeadTile);
        PipeBarrier<PIPE_V>();
        ShiftLeft(rTmp, rTmp, uint32_t{2}, C * betaHeadTile);
        ShiftRight(gOffs, gOffs, uint32_t{20}, C * betaHeadTile);
        PipeBarrier<PIPE_V>();
        Add(gIdxI, gIdxI, rTmp.ReinterpretCast<int32_t>(), C * betaHeadTile);
        PipeBarrier<PIPE_V>();

        for (uint32_t task = wid; task < totalBetaTasks; task += numAiv) {
          const uint32_t c = task / numHeadBlks;
          const uint32_t h0 = (task % numHeadBlks) * betaHeadTile;
          const uint32_t heads = (H - h0 < betaHeadTile) ? (H - h0) : betaHeadTile;
          const uint64_t tStart = static_cast<uint64_t>(c) * C;
          for (uint32_t h = 0; h < heads; ++h) {
            GlobalTensor<float> source;
            source.SetGlobalBuffer(dbHeadBase + static_cast<uint64_t>(h0 + h) * S + tStart, C);
            DataCopy(tmp[h * C], source, C);
          }
          PipeBarrier<PIPE_ALL>();
          Gather(acc, tmp, gOffs, 0U, C * betaHeadTile);
          PipeBarrier<PIPE_V>();
          Cast(bf, acc, RoundMode::CAST_RINT, C * betaHeadTile);
          PipeBarrier<PIPE_ALL>();
          GlobalTensor<bfloat16_t> output;
          output.SetGlobalBuffer(dbOutBase + tStart * H + h0, (C - 1U) * H + heads);
          DataCopyExtParams copy{static_cast<uint16_t>(C), heads * 2U, 0, (H - heads) * 2U, 0};
          DataCopyPad(output, bf, copy);
          PipeBarrier<PIPE_ALL>();
        }
      }

      pipe.Destroy();
    }
  }
}

// Separate from the forward wave signals and the invocation barrier lines.
constexpr uint32_t BWD_CP_CONTROL_LINE = 192U;
constexpr uint32_t BWD_CP_PROFILE_LINE = 193U;
constexpr uint32_t BWD_PREFIX_SIGNAL_MIN = 1536U;
constexpr uint32_t FWD_PREFIX_WAVE_BASE = 256U;

// The backward signals follow any forward per-head waves, then the generation barriers.
__aicore__ inline uint32_t BwdPrefixSignalBase(const HyperMegaKdaGradTilingData *t) {
  const uint32_t forwardEnd = FWD_PREFIX_WAVE_BASE + 2U * t->numHeads * (t->scanRounds + 2U);
  return forwardEnd > BWD_PREFIX_SIGNAL_MIN ? forwardEnd : BWD_PREFIX_SIGNAL_MIN;
}
constexpr uint32_t BWD_CP_TAG = 0x42435700U;

__aicore__ inline void StoreBwdCycles(GM_ADDR ev, uint32_t line, const uint32_t *values, uint32_t count) {
  GlobalTensor<uint32_t> st;
  st.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ev) + line * 16U, 16U);
  for (uint32_t i = 0; i < count; ++i) {
    st.SetValue(i, values[i]);
  }
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(st);
}

// Detailed B1 data shares the B2 trace region. The command selects one stage and one Cube.
constexpr uint32_t BWD_PREFIX_TRACE_FIELDS = 28U;
constexpr uint32_t BWD_PREFIX_TRACE_HEADS = 4U;

__aicore__ inline void StampBwdPrefix(uint32_t *row, uint32_t column, bool enabled) {
  if (enabled) row[column] = static_cast<uint32_t>(GetSystemCycle());
}

__aicore__ inline void FlushBwdPrefix(GM_ADDR events, uint32_t engine,
    const uint32_t (&trace)[BWD_PREFIX_TRACE_HEADS][BWD_PREFIX_TRACE_FIELDS]) {
  for (uint32_t head = 0; head < BWD_PREFIX_TRACE_HEADS; ++head) {
    const uint32_t line = B2_TRACE_BASE + (engine * BWD_PREFIX_TRACE_HEADS + head) * 2U;
    StoreBwdCycles(events, line, trace[head], 16U);
    StoreBwdCycles(events, line + 1U, trace[head] + 16U, BWD_PREFIX_TRACE_FIELDS - 16U);
  }
}

__aicore__ inline uint32_t BwdPrefixSignal(const HyperMegaKdaGradTilingData *t,
                                         uint32_t round, uint32_t h, uint32_t sub) {
  return 16U * (BwdPrefixSignalBase(t) + 2U * (round * t->numHeads + h) + sub);
}

__aicore__ inline void CopyBwdPrefixHead(GM_ADDR src, GM_ADDR dst, uint64_t off, uint32_t half,
                                        uint64_t scanHalfBytes, uint32_t matrices = 2U) {
  if ASCEND_IS_AIV {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, half * sizeof(float));
    auto temp = buf.GetWithOffset<float>(half, 0);
    for (uint32_t matrix = 0; matrix < matrices; ++matrix) {
      const uint64_t byteOff = off + matrix * scanHalfBytes;
      GlobalTensor<float> input, output;
      input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src + byteOff), half);
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst + byteOff), half);
      DataCopy(temp, input, half);
      PipeBarrier<PIPE_ALL>();
      DataCopy(output, temp, half);
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

constexpr uint32_t BWD_PREFIX_ROUND_MAJOR = 1U;
constexpr uint32_t BWD_PREFIX_SELF_IN_SEND = 2U;
constexpr uint32_t BWD_PREFIX_PRUNE_TRANSITION = 4U;
constexpr uint32_t BWD_PREFIX_EARLY_PASS2 = 8U;
constexpr uint32_t BWD_PREFIX_MERGE_PAIR = 16U;
constexpr uint32_t BWD_PREFIX_PRUNE_UNUSED_SELF = 32U;
constexpr uint32_t BWD_PREFIX_SPLIT_NEIGHBOR_SUMMARY = 64U;
constexpr uint32_t BWD_PREFIX_DEFAULT_SCHEDULE = BWD_PREFIX_SELF_IN_SEND | BWD_PREFIX_PRUNE_TRANSITION |
    BWD_PREFIX_MERGE_PAIR | BWD_PREFIX_PRUNE_UNUSED_SELF;

__aicore__ inline bool SplitBwdPrefixNeighborSummary(
    const HyperMegaKdaGradTilingData *t, uint32_t schedule, bool twoHeads) {
  // Rank 1 supplies rank 0's first hop. Keep the split local to that sender.
  return (schedule & BWD_PREFIX_SPLIT_NEIGHBOR_SUMMARY) != 0U && twoHeads &&
         t->cpRank == 1U && t->cpRank + 1U < t->cpSize;
}

// The exclusive transition is only read by a later receive. The inclusive transition
// is needed through the round before the last local D update or an outgoing A send.
__aicore__ inline bool KeepBwdPrefixExclA(const HyperMegaKdaGradTilingData *t, uint32_t round, bool prune) {
  return round + 1U < t->scanRounds &&
         (!prune || t->cpRank + (2U << round) < t->cpSize);
}

__aicore__ inline bool KeepBwdPrefixSelfA(
    const HyperMegaKdaGradTilingData *t, uint32_t round, bool prune, bool pruneSelf) {
  return round + (prune ? 2U : 1U) < t->scanRounds &&
         (!pruneSelf || t->cpRank + (2U << round) < t->cpSize);
}

// Work state only feeds the next outgoing D. Ranks with no remaining
// destination use the exclusive state for Pass 2 and may stop updating work state.
__aicore__ inline bool UpdateBwdPrefixSelf(
    const HyperMegaKdaGradTilingData *t, uint32_t round, bool pruneSelf) {
  return round + 1U < t->scanRounds && t->cpRank >= (pruneSelf ? (2U << round) : 1U);
}

__aicore__ inline void SendBwdPrefixRound(GM_ADDR rb, GM_ADDR sb, GM_ADDR ev,
    const HyperMegaKdaGradTilingData *t, uint32_t gen, uint32_t sub, uint32_t head, uint32_t round,
    uint64_t off, uint64_t halfBytes, bool prune, bool pruneSelf, uint32_t *detail,
    bool detailed, uint32_t *coarse, bool record) {
  const uint32_t distance = 1U << round;
  const uint32_t rank = t->cpRank;
  const uint32_t mark = 2U + 6U * round;
  StampBwdPrefix(detail, mark, detailed);
  if (rank >= distance) {
    const uint32_t signal = BwdPrefixSignal(t, round, head, sub);
    const uint64_t src = t->sendScanOff + off;
    const uint64_t dst = t->recvScanOff + round * t->scanSlotBytes + off;
    const uint32_t peer = rank - distance;
    // In the final round the receiver only forms its exclusive D. In the
    // penultimate round A is only used by a receiver with another incoming hop.
    const bool sendA = !prune || (round + 1U < t->scanRounds &&
        ((!pruneSelf && round + 2U < t->scanRounds) || peer + 2U * distance < t->cpSize));
    BwdShmemPutSet(rb, sb, ev, signal, gen, dst, src, halfBytes, peer, !sendA);
    if (sendA) {
      BwdShmemPutSet(rb, sb, ev, signal, gen, dst + t->scanHalfBytes, src + t->scanHalfBytes,
                     halfBytes, peer, true);
    }
  }
  StampBwdPrefix(detail, mark + 1U, detailed);
  StampBwdPrefix(coarse, 2U + 3U * round, record);
}

__aicore__ inline void RunBwdPrefixWavesAiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                           const HyperMegaKdaGradTilingData *t, bool trace, bool paired, uint32_t profileCore,
                                           uint32_t schedule) {
  if ASCEND_IS_AIV {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t sub = wid & 1U;
    const uint32_t half = t->headDim * t->headDim / 2U;
    const uint32_t cores = t->numCubeCores;
    GM_ADDR ev = io[B_EVENT];
    GM_ADDR sb = io[B_SEND_BUF];
    GM_ADDR rb = io[B_RECV_BUF];
    const bool roundMajor = (schedule & BWD_PREFIX_ROUND_MAJOR) != 0U;
    const bool summaryInSend = (schedule & BWD_PREFIX_SELF_IN_SEND) != 0U;
    const bool pruneSelf = (schedule & BWD_PREFIX_PRUNE_UNUSED_SELF) != 0U;
    const bool prune = pruneSelf || (schedule & BWD_PREFIX_PRUNE_TRANSITION) != 0U;
    const bool mergePair = (schedule & BWD_PREFIX_MERGE_PAIR) != 0U;
    // Rank 0 only receives. Its local Pass 2 cannot delay another rank's next hop.
    const bool earlyPass2 = rank == 0U && (schedule & BWD_PREFIX_EARLY_PASS2) != 0U;
    GM_ADDR self = summaryInSend ? sb + t->sendScanOff : io[B_WORKSPACE] + t->wsRevSelfOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    const uint64_t halfBytes = half * sizeof(float);
    const uint64_t matrixBytes = t->scanHalfBytes;
    const uint32_t headsPerGroup = paired ? 2U * cores : cores;
    const bool record = trace && wid == 0U;
    const bool detailed = (wid >> 1U) == profileCore;
    uint32_t details[BWD_PREFIX_TRACE_HEADS][BWD_PREFIX_TRACE_FIELDS]{};
    uint32_t discarded[BWD_PREFIX_TRACE_FIELDS];
    for (uint32_t base = wid >> 1U; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = paired && base + cores < t->numHeads;
      const bool splitSummary = SplitBwdPrefixNeighborSummary(t, schedule, twoHeads);
      const uint32_t slots = twoHeads ? 2U : 1U;
      uint32_t cycles[2][16]{};
      const uint32_t headIndex = base / cores;
      uint32_t *first = detailed ? details[headIndex] : discarded;
      StampBwdPrefix(first, 0U, detailed);
      const uint32_t start = record ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
      if (rank > 0U && !splitSummary) {
        RunPhaseB1BwdHAiv(wid, io, t, false, true, rank + 1U < cp, twoHeads, base, paired, nullptr,
                         summaryInSend);
      }
      const uint32_t ready = record && !splitSummary ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
      if (!splitSummary) StampBwdPrefix(first, 1U, detailed);
      if (detailed && slots == 2U && !splitSummary) {
        details[headIndex + 1U][0] = first[0];
        details[headIndex + 1U][1] = first[1];
      }
      // The split path leaves each summary's TPipe before reusing UB for SHMEM.
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const uint32_t h = base + slot * cores;
        const uint64_t off = (2ULL * h + sub) * halfBytes;
        auto *detail = detailed ? details[headIndex + slot] : discarded;
        if (splitSummary) {
          StampBwdPrefix(detail, 0U, detailed);
          StampBwdPrefix(cycles[slot], 0U, record);
          RunPhaseB1BwdHAiv(wid, io, t, false, true, true, false, h, paired, nullptr, summaryInSend);
          StampBwdPrefix(detail, 1U, detailed);
          StampBwdPrefix(cycles[slot], 1U, record);
        } else if (record) {
          cycles[slot][0] = start;
          cycles[slot][1] = ready;
        }
        SendBwdPrefixRound(rb, sb, ev, t, gen, sub, h, 0U, off, halfBytes, prune, pruneSelf,
                           detail, detailed, cycles[slot], record);
      }
      for (uint32_t step = 0; step < slots * t->scanRounds; ++step) {
        const uint32_t slot = roundMajor ? step % slots : step / t->scanRounds;
        const uint32_t k = roundMajor ? step / slots : step % t->scanRounds;
        const uint32_t h = base + slot * cores;
        const uint64_t off = (2ULL * h + sub) * halfBytes;
        const uint32_t dist = 1U << k;
        const uint32_t signal = BwdPrefixSignal(t, k, h, sub);
        const uint32_t mark = 2U + 6U * k;
        auto &stamps = cycles[slot];
        auto *detail = detailed ? details[headIndex + slot] : discarded;
        if (!roundMajor && k != 0U) {
          SendBwdPrefixRound(rb, sb, ev, t, gen, sub, h, k, off, halfBytes, prune, pruneSelf, detail, detailed, stamps, record);
        }
        StampBwdPrefix(detail, mark + 2U, detailed);
        if (rank + dist < cp) {
          aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + signal, ACLSHMEM_CMP_GE, gen);
          StampBwdPrefix(detail, mark + 3U, detailed);
          if (record) stamps[3U + 3U * k] = static_cast<uint32_t>(GetSystemCycle());
          GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
          if (k == 0U) {
            CopyBwdPrefixHead(peer, excl, off, half, matrixBytes, KeepBwdPrefixExclA(t, k, prune) ? 2U : 1U);
          } else {
            MergeBwdPrefixStateAiv(wid, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k, prune), mergePair);
          }
          StampBwdPrefix(detail, mark + 4U, detailed);
          if (UpdateBwdPrefixSelf(t, k, pruneSelf)) {
            const bool keepSelfA = KeepBwdPrefixSelfA(t, k, prune, pruneSelf);
            MergeBwdPrefixStateAiv(wid, io, t, self, peer, h, keepSelfA, mergePair);
            if (!summaryInSend) {
              CopyBwdPrefixHead(self, sb + t->sendScanOff, off, half, matrixBytes, keepSelfA ? 2U : 1U);
            }
          }
          StampBwdPrefix(detail, mark + 5U, detailed);
          if (record) stamps[4U + 3U * k] = static_cast<uint32_t>(GetSystemCycle());
        }
        if (roundMajor && k + 1U < t->scanRounds) {
          SendBwdPrefixRound(rb, sb, ev, t, gen, sub, h, k + 1U, off, halfBytes, prune, pruneSelf,
                             detail, detailed, stamps, record);
        }
        if (earlyPass2 && k + 1U == t->scanRounds) {
          StampBwdPrefix(detail, 26U, detailed);
          StampBwdPrefix(stamps, 14U, record);
          RunPhaseB1BwdHAiv(wid, io, t, true, false, false, false, h);
          StampBwdPrefix(stamps, 15U, record);
          StampBwdPrefix(detail, 27U, detailed);
        }
      }
      if (!earlyPass2) {
        StampBwdPrefix(first, 26U, detailed);
        const uint32_t outputStart = record ? static_cast<uint32_t>(GetSystemCycle()) : 0U;
        if (rank + 1U < cp) {
          RunPhaseB1BwdHAiv(wid, io, t, true, false, false, twoHeads, base, paired);
        }
        StampBwdPrefix(first, 27U, detailed);
        if (detailed && slots == 2U) {
          details[headIndex + 1U][26] = first[26];
          details[headIndex + 1U][27] = first[27];
        }
        if (record) {
          const uint32_t outputEnd = static_cast<uint32_t>(GetSystemCycle());
          for (uint32_t slot = 0; slot < slots; ++slot) {
            cycles[slot][14] = outputStart;
            cycles[slot][15] = outputEnd;
          }
        }
      }
      if (record) {
        for (uint32_t slot = 0; slot < slots; ++slot) {
          StoreBwdCycles(ev, BWD_CP_PROFILE_LINE + 1U + base / cores + slot, cycles[slot], 16U);
        }
      }
    }
    if (detailed) FlushBwdPrefix(ev, sub + 1U, details);
  }
}

__aicore__ inline void RunBwdPrefixWavesAic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, bool paired, uint32_t profileCore,
                                           uint32_t schedule) {
  if ASCEND_IS_AIC {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t cores = t->numCubeCores;
    const uint32_t headsPerGroup = paired ? 2U * cores : cores;
    const bool detailed = core == profileCore;
    const bool summaryInSend = (schedule & BWD_PREFIX_SELF_IN_SEND) != 0U;
    const bool pruneSelf = (schedule & BWD_PREFIX_PRUNE_UNUSED_SELF) != 0U;
    const bool prune = pruneSelf || (schedule & BWD_PREFIX_PRUNE_TRANSITION) != 0U;
    const bool mergePair = (schedule & BWD_PREFIX_MERGE_PAIR) != 0U;
    const bool earlyPass2 = rank == 0U && (schedule & BWD_PREFIX_EARLY_PASS2) != 0U;
    GM_ADDR self = summaryInSend ? io[B_SEND_BUF] + t->sendScanOff : io[B_WORKSPACE] + t->wsRevSelfOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    GM_ADDR rb = io[B_RECV_BUF];
    uint32_t details[BWD_PREFIX_TRACE_HEADS][BWD_PREFIX_TRACE_FIELDS]{};
    uint32_t discarded[BWD_PREFIX_TRACE_FIELDS];
    for (uint32_t base = core; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = paired && base + cores < t->numHeads;
      const bool splitSummary = SplitBwdPrefixNeighborSummary(t, schedule, twoHeads);
      const uint32_t slots = twoHeads ? 2U : 1U;
      const uint32_t headIndex = base / cores;
      auto *first = detailed ? details[headIndex] : discarded;
      if (splitSummary) {
        for (uint32_t slot = 0; slot < slots; ++slot) {
          auto *detail = detailed ? details[headIndex + slot] : discarded;
          StampBwdPrefix(detail, 0U, detailed);
          RunPhaseB1BwdHAic(core, io, t, true, false, base + slot * cores);
          StampBwdPrefix(detail, 1U, detailed);
        }
      } else {
        StampBwdPrefix(first, 0U, detailed);
        if (rank > 0U) {
          RunPhaseB1BwdHAic(core, io, t, rank + 1U < cp, twoHeads, base);
        }
        StampBwdPrefix(first, 1U, detailed);
        if (detailed && slots == 2U) {
          details[headIndex + 1U][0] = first[0];
          details[headIndex + 1U][1] = first[1];
        }
      }
      const bool roundMajor = (schedule & BWD_PREFIX_ROUND_MAJOR) != 0U;
      for (uint32_t step = 0; step < slots * t->scanRounds; ++step) {
        const uint32_t slot = roundMajor ? step % slots : step / t->scanRounds;
        const uint32_t k = roundMajor ? step / slots : step % t->scanRounds;
        if (rank + (1U << k) >= cp) continue;
        const uint32_t h = base + slot * cores;
        auto *detail = detailed ? details[headIndex + slot] : discarded;
        const uint32_t mark = 2U + 6U * k;
        auto *timing = detailed ? detail + mark + 4U : nullptr;
        GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
        if (k != 0U) {
          StampBwdPrefix(detail, mark, detailed);
          MergeBwdPrefixStateAic(core, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k, prune), mergePair, timing);
          StampBwdPrefix(detail, mark + 1U, detailed);
        }
        if (UpdateBwdPrefixSelf(t, k, pruneSelf)) {
          StampBwdPrefix(detail, mark + 2U, detailed);
          MergeBwdPrefixStateAic(core, io, t, self, peer, h, KeepBwdPrefixSelfA(t, k, prune, pruneSelf), mergePair, timing);
          StampBwdPrefix(detail, mark + 3U, detailed);
        }
        if (earlyPass2 && k + 1U == t->scanRounds) {
          StampBwdPrefix(detail, 26U, detailed);
          RunPhaseB1BwdHAic(core, io, t, false, false, h);
          StampBwdPrefix(detail, 27U, detailed);
        }
      }
      if (!earlyPass2) {
        StampBwdPrefix(first, 26U, detailed);
        if (rank + 1U < cp) {
          RunPhaseB1BwdHAic(core, io, t, false, twoHeads, base);
        }
        StampBwdPrefix(first, 27U, detailed);
        if (detailed && slots == 2U) {
          details[headIndex + 1U][26] = first[26];
          details[headIndex + 1U][27] = first[27];
        }
      }
    }
    if (detailed) FlushBwdPrefix(io[B_EVENT], 0U, details);
  }
}

// ---------------------------------------------------------------------------
// Top-Level Entry: Unified CP=1 and CP>1 (allgather / prefix_sum) Backward
// ---------------------------------------------------------------------------
__aicore__ inline void RunHyperMegaKdaGrad(uint32_t blockIdx, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numCube = t->numCubeCores;
  const uint32_t numAiv = 2U * numCube;
  const bool isPrefix = (t->cpMode == 2U);
  const uint32_t stripes = MegaKdaStateStripe::Count(H, cp, 2U * numCube, isPrefix,
                                                     t->scanRounds, t->eventCounterBytes);
  const bool checkZero = !isPrefix && cp >= 4U && H >= 32U && d == 128U &&
      t->eventCounterBytes / 64U >= MegaKdaZeroTransition::RequiredLines(cp, numAiv, stripes);
  const uint64_t stateFloats = static_cast<uint64_t>(H) * d * d;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  GM_ADDR ev = io[B_EVENT];
  const uint64_t eventLines = t->eventCounterBytes / 64U;
  const uint64_t prefixLines = BwdPrefixSignalBase(t) + 2ULL * H * t->scanRounds + 2ULL * (cp + 1U);
  const bool prefixWaves = isPrefix && cp == 16U && numCube == 24U && d == 128U &&
      t->chunkSize == 64U && eventLines >= prefixLines;
  const bool referenceShape = cp == 16U && H == 96U && d == 128U && numCube == 24U && t->chunkSize == 64U &&
      t->seqLocal == 1024U;
  // Keep the B2 experiment and detailed trace contract limited to the reference
  // shape. The production B1 schedule uses the actual head/wave and sequence tiling.
  uint32_t policy = prefixWaves ? (referenceShape ? 69U : 5U) : 0U;
  uint32_t b2ProfileCore = 0xFFFFFFFFU;
  uint32_t b1ProfileCore = 0xFFFFFFFFU;
  uint32_t b1Schedule = prefixWaves ? BWD_PREFIX_DEFAULT_SCHEDULE : 0U;
  if (prefixWaves || (!isPrefix && referenceShape && eventLines >= 384U)) {
    const uint32_t control = MegaKdaZeroTransition::ReadLine(ev, BWD_CP_CONTROL_LINE);
    if ((control & 0xFFFFFF00U) == BWD_CP_TAG) {
      policy = control & (referenceShape ? 0xFFU : 5U);
      if ((policy & 8U) != 0U || (prefixWaves && (policy & 1U) != 0U)) {
        GlobalTensor<uint32_t> command;
        command.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ev) + BWD_CP_CONTROL_LINE * 16U, 16U);
        if (prefixWaves && (policy & 1U) != 0U) b1Schedule = command.GetValue(3);
        if ((policy & 8U) != 0U) {
          if (isPrefix && command.GetValue(2) == 1U) {
            b1ProfileCore = command.GetValue(1);
          } else {
            b2ProfileCore = command.GetValue(1);
          }
        }
      }
    }
  }
  const bool paired = !isPrefix && (policy & 1U) != 0U;
  const bool waves = isPrefix && (policy & 1U) != 0U;
  const bool lean = (policy & 4U) != 0U;

  if ASCEND_IS_AIV {
    const uint32_t wid = blockIdx;
    const bool trace = (policy & 2U) != 0U;
    const bool record = trace && wid == 0U;
    uint32_t stamps[16]{};
    if (record) stamps[0] = static_cast<uint32_t>(GetSystemCycle());
    int32_t gen = 1;
    if (cp > 1U) {
      BwdShmemGenBarrier(wid, ev, t->eventCounterBytes, cp, rank, false);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      gen = BwdReadReadyGen(wid, ev, t->eventCounterBytes, cp);
    }

    // Phase B0: GatedRMSNorm_bwd -> d_g_out, wsDO, partial d_o_norm_w
    RunPhaseB0RmsNormBwd(wid, io, t);
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    if (record) stamps[1] = static_cast<uint32_t>(GetSystemCycle());

    // Phase B1: Inter-chunk BwdH + (CP>1) Reverse Suffix-Scan
    if (cp == 1U) {
      RunPhaseB1BwdHAiv(wid, io, t, false, false, false);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    } else if (waves) {
      RunBwdPrefixWavesAiv(wid, gen, io, t, trace, lean, b1ProfileCore, b1Schedule);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    } else {
      if (rank + 1U == cp) {
        RunPhaseB1BwdHAiv(wid, io, t, false, true, false, paired, H, lean);
      } else if (rank > 0U) {
        RunPhaseB1BwdHAiv(wid, io, t, false, true, true, paired, H, lean);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      if (record) stamps[2] = static_cast<uint32_t>(GetSystemCycle());
      GM_ADDR initialState = nullptr;

      if (!isPrefix) {
        const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAiv(
            ev, sb + t->sendScanOff, t->eventCounterBytes, wid, numAiv, rank, cp, gen,
            H, d, H, t->scanHalfBytes, rank > 0U, rank + 1U < cp);
        const uint32_t first = zeroTransition && rank + 1U < cp ? rank + 1U : cp - 1U;
        // A proven zero transition consumes only D from the immediate successor.
        if (rank > 0U) {
          const uint32_t dst = wid / stripes;
          const uint32_t stripe = wid % stripes;
          if (dst < rank && (!zeroTransition || dst + 1U == rank)) {
            const bool hasA = (rank + 1U < cp) && !zeroTransition;
            const int64_t nBytes = static_cast<int64_t>(hasA ? t->scanSlotBytes : t->scanHalfBytes);
            const int64_t sigOff = MegaKdaStateStripe::Signal(rank, stripe, cp);
            const int64_t srcOff = static_cast<int64_t>(t->sendScanOff);
            const int64_t dstOff = static_cast<int64_t>(t->recvScanOff + rank * t->scanSlotBytes);
            const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
            const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
            BwdShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                           static_cast<int64_t>(dst), true);
          }
        }
        if (rank + 1U < cp)
          MegaKdaStateStripe::WaitProducer(ev, first, cp, stripes, gen, wid, numAiv);
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (rank + 1U < cp) {
          GM_ADDR lastD = rb + t->recvScanOff + static_cast<uint64_t>(first) * t->scanSlotBytes;
          if (lean && zeroTransition) {
            initialState = lastD;
          } else if (lean) {
            const uint32_t half = d * d / 2U;
            GM_ADDR excl = ws + t->wsRevExclOff;
            for (uint32_t h = wid >> 1U; h < H; h += numCube) {
              const uint64_t off = (2ULL * h + (wid & 1U)) * half * sizeof(float);
              CopyBwdPrefixHead(lastD, excl, off, half, t->scanHalfBytes, 1U);
              for (int32_t k = static_cast<int32_t>(cp) - 2; k > static_cast<int32_t>(rank); --k) {
                MegaKdaStateStripe::WaitProducer(ev, k, cp, stripes, gen, 0U, 1U);
                GM_ADDR slotK = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
                RunBwdMatmul128Aiv(wid, io, t, slotK + t->scanHalfBytes, excl, slotK, excl, h);
              }
            }
          } else {
            RunBwdCopyStateAiv(wid, lastD, ws + t->wsRevExclOff, stateFloats, numAiv);
            if (!zeroTransition && rank + 2U < cp)
              MegaKdaStateStripe::WaitProducer(ev, cp - 2U, cp, stripes, gen, wid, numAiv);
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            for (int32_t k = static_cast<int32_t>(first) - 1; k > static_cast<int32_t>(rank); --k) {
              GM_ADDR slotK = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
              RunBwdMatmul128Aiv(wid, io, t, slotK + t->scanHalfBytes, ws + t->wsRevExclOff, slotK,
                                 ws + t->wsRevExclOff);
              if (k - 1 > static_cast<int32_t>(rank))
                MegaKdaStateStripe::WaitProducer(ev, k - 1, cp, stripes, gen, wid, numAiv);
              PipeBarrier<PIPE_ALL>();
              SyncAll();
            }
          }
        }
      } else {
        // PREFIX_SUM (O(log2(CP))-round Reverse Hillis-Steele Exclusive Suffix Tree-Scan)
        bool hasExcl = false;
        for (uint32_t k = 0; k < t->scanRounds; ++k) {
          const uint32_t dist = 1U << k;
          if (rank >= dist && wid < stripes) {
            const uint32_t dst = rank - dist;
            const int64_t sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
            const int64_t srcOff = static_cast<int64_t>(t->sendScanOff);
            const int64_t dstOff = static_cast<int64_t>(t->recvScanOff + k * t->scanSlotBytes);
            const uint64_t begin = MegaKdaStateStripe::Offset(t->scanSlotBytes, wid, stripes);
            const uint64_t end = MegaKdaStateStripe::Offset(t->scanSlotBytes, wid + 1U, stripes);
            BwdShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                           static_cast<int64_t>(dst), true);
          }
          if (rank + dist < cp && wid < stripes) {
            const auto signal = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
            aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + signal,
                                       ACLSHMEM_CMP_GE, gen);
#endif
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll();

          if (rank + dist < cp) {
            GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
            if (!hasExcl) {
              RunBwdCopyStateAiv(wid, peerSlot, ws + t->wsRevExclOff, 2ULL * stateFloats, numAiv);
              hasExcl = true;
            } else {
              RunBwdMatmul128Aiv(wid, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot,
                                 ws + t->wsRevExclOff, ws + t->wsRevExclOff);
              PipeBarrier<PIPE_ALL>();
              SyncAll();
              if (k + 1U < t->scanRounds) {
                RunBwdMatmul128Aiv(wid, io, t, peerSlot + t->scanHalfBytes,
                                   ws + t->wsRevExclOff + t->scanHalfBytes, nullptr,
                                   ws + t->wsRevExclOff + t->scanHalfBytes);
              }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll();

            if (k + 1U < t->scanRounds && rank > 0U) {
              RunBwdMatmul128Aiv(wid, io, t, ws + t->wsRevSelfOff + t->scanHalfBytes, peerSlot,
                                 ws + t->wsRevSelfOff, ws + t->wsRevSelfOff);
              PipeBarrier<PIPE_ALL>();
              SyncAll();
              RunBwdMatmul128Aiv(wid, io, t, peerSlot + t->scanHalfBytes,
                                 ws + t->wsRevSelfOff + t->scanHalfBytes, nullptr,
                                 ws + t->wsRevSelfOff + t->scanHalfBytes);
              PipeBarrier<PIPE_ALL>();
              SyncAll();
              RunBwdCopyStateAiv(wid, ws + t->wsRevSelfOff, sb + t->sendScanOff, 2ULL * stateFloats, numAiv);
              PipeBarrier<PIPE_ALL>();
              SyncAll();
            }
          }
        }
      }

      if (record) stamps[3] = static_cast<uint32_t>(GetSystemCycle());
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAiv(wid, io, t, true, false, false, paired, H, lean, initialState);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }

    if (record) stamps[4] = static_cast<uint32_t>(GetSystemCycle());

    // Phase B2: Double-Buffered L2-Ring WY_bwd + Intra_bwd + dG + Gate_bwd + Beta_bwd + L2Norm_bwd
    RunPhaseB2Aiv(wid, io, t, b2ProfileCore, policy);
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    if (record) stamps[5] = static_cast<uint32_t>(GetSystemCycle());

    // Phase B3: SiLU_bwd + Reverse Halo + ShortConv1d_bwd + Epilogue Reductions
    RunPhaseB3ConvBwdAndReduce(wid, gen, io, t);
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    if (cp > 1U) {
      BwdShmemGenBarrier(wid, ev, t->eventCounterBytes, cp, rank, true);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
    if (record) {
      stamps[6] = static_cast<uint32_t>(GetSystemCycle());
      StoreBwdCycles(ev, BWD_CP_PROFILE_LINE, stamps, 7U);
    }
  }

  if ASCEND_IS_AIC {
    const uint32_t core = blockIdx;
    if (cp > 1U) {
      SyncAll();  // Match ready barrier
    }
    SyncAll();  // Match Phase B0

    if (cp == 1U) {
      RunPhaseB1BwdHAic(core, io, t, false);
      SyncAll();
    } else if (waves) {
      RunBwdPrefixWavesAic(core, io, t, lean, b1ProfileCore, b1Schedule);
      SyncAll();
    } else {
      if (rank + 1U == cp) {
        RunPhaseB1BwdHAic(core, io, t, false, paired);
      } else if (rank > 0U) {
        RunPhaseB1BwdHAic(core, io, t, true, paired);
      }
      SyncAll();

      if (!isPrefix) {
        const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAic(
            ev, t->eventCounterBytes, cp, numAiv);
        SyncAll();  // Match SHMEM wait
        if (rank + 1U < cp) {
          if (lean && !zeroTransition) {
            for (uint32_t h = core; h < H; h += numCube) {
              for (int32_t k = static_cast<int32_t>(cp) - 2; k > static_cast<int32_t>(rank); --k) {
                GM_ADDR slotK = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
                RunBwdMatmul128Aic(core, io, t, slotK + t->scanHalfBytes, ws + t->wsRevExclOff, true, h);
              }
            }
          } else if (!lean) {
            SyncAll();  // Match copy lastD
            for (int32_t k = static_cast<int32_t>(cp) - 2; !zeroTransition && k > static_cast<int32_t>(rank); --k) {
              GM_ADDR slotK = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
              RunBwdMatmul128Aic(core, io, t, slotK + t->scanHalfBytes, ws + t->wsRevExclOff, true);
              SyncAll();
            }
          }
        }
      } else {
        bool hasExcl = false;
        for (uint32_t k = 0; k < t->scanRounds; ++k) {
          const uint32_t dist = 1U << k;
          SyncAll();  // Match SHMEM round wait
          if (rank + dist < cp) {
            GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
            if (!hasExcl) {
              hasExcl = true;
            } else {
              RunBwdMatmul128Aic(core, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot, true);
              SyncAll();
              if (k + 1U < t->scanRounds) {
                RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                                   ws + t->wsRevExclOff + t->scanHalfBytes, false);
              }
            }
            SyncAll();

            if (k + 1U < t->scanRounds && rank > 0U) {
              RunBwdMatmul128Aic(core, io, t, ws + t->wsRevSelfOff + t->scanHalfBytes, peerSlot, true);
              SyncAll();
              RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                                 ws + t->wsRevSelfOff + t->scanHalfBytes, false);
              SyncAll();
              SyncAll();  // Match stage copy
            }
          }
        }
      }

      if (rank + 1U < cp) {
        RunPhaseB1BwdHAic(core, io, t, false, paired);
      }
      SyncAll();
    }

    // Phase B2 AIC
    RunPhaseB2Aic(core, io, t, b2ProfileCore);
    SyncAll();

    // Match Phase B3 SyncAlls:
    SyncAll();  // Match Step B3.1
    if (cp > 1U) {
      SyncAll();  // Match Step B3.2 Reverse Halo
    }
    SyncAll();  // Match Step B3.3
    SyncAll();  // Match Step B3.4 Epilogue
    if (cp > 1U) {
      SyncAll();  // Match completion barrier
    }
  }
}

}  // namespace MulticoreKdaBwd

#endif  // HYPER_MEGA_KDA_BWD_FAST_H

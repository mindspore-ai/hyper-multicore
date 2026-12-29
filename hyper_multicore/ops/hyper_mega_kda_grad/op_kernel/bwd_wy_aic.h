// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_WY_AIC_H
#define HYPER_MEGA_KDA_BWD_WY_AIC_H

#include "bwd_common.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// Phase B2 (AIC + AIV Double-Buffered L2-Ring): WY_bwd + Intra_bwd + dG + Gate_bwd + Beta_bwd + L2Norm_bwd
// ---------------------------------------------------------------------------
struct PhaseB2AicL1 {
  LocalTensor<float> l1DAStrip;
  LocalTensor<float> l1DO;
  LocalTensor<float> l1DvNew;
  LocalTensor<float> l1Dvbeta;
  LocalTensor<float> l1Hc;
  LocalTensor<float> l1KRef;
  LocalTensor<float> l1MInv;
  LocalTensor<float> l1QKbRef;
  LocalTensor<float> l1VNew;
};

__aicore__ inline void RunPhaseB2Step1WyAic(
    MulticoreKda::KdaRawCubePipe &cube, PhaseB2AicL1 &p,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0,
    uint32_t pair, uint32_t c, uint32_t numChunks, uint32_t C, uint32_t d,
    GM_ADDR slotBase, GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    const HyperMegaKdaGradTilingData *t) {
  auto &l1DO = p.l1DO;
  auto &l1DvNew = p.l1DvNew;
  auto &l1Dvbeta = p.l1Dvbeta;
  auto &l1Hc = p.l1Hc;
  auto &l1MInv = p.l1MInv;
  auto &l1VNew = p.l1VNew;
  // Step 1 (ReWY): WY_bwd + dqg (reuses H_c^T in L0B) + single dAkk_pos = dvb @ vNew^T
  for (uint32_t lane = 0; lane < 2U; ++lane) {
    const uint32_t h = (pair << 1) + lane;
    const uint64_t hcIdx = static_cast<uint64_t>(h) * numChunks + c;
    GM_ADDR laneBase = slotBase + lane * BWDR_LANE_BYTES;

    GlobalTensor<float> mInvGm, hcGm, dvnGm, doGm, dqgGm, vNewGm, dkbgGm, dvbGm, dAkkPosGm;
    mInvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.mInvOff) + hcIdx * C * C, C * C);
    hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) + hcIdx * d * d, d * d);
    dvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDvNewOff) + hcIdx * C * d, C * d);
    doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
    dqgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDqgOff) + hcIdx * C * d, C * d);
    vNewGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
    dkbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DKBG), C * d);
    dvbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DVBETA), C * d);
    dAkkPosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DAKKRAW), C * C);

    cube.CopyGmToL1NzFp32(l1MInv, mInvGm, 64, 64, 64, 64);
    cube.CopyGmToL1NzFp32(l1DvNew, dvnGm, 64, d, d, 64);
    cube.CopyGmToL1NzFp32(l1Hc, hcGm, d, d, d, d);
    cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
    cube.CopyGmToL1NzFp32(l1VNew, vNewGm, 64, d, d, 64);
    cube.WaitMte2ToMte1();

    // 1. dvb = M_inv^T @ dv_new
    cube.LoadL0A_Trans_Fp32(A, l1MInv, 64, 64, 64, 64);
    cube.LoadL0B_NoT_Fp32(B, l1DvNew, 64, d, 64, d);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dvbGm, C0, 64, d, d);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Dvbeta, dvbGm, 64, d, d, 64);
    cube.WaitMte2ToMte1();

    // 2. pos_dkbg = dvb @ H_c^T (= -dkbg)
    cube.LoadL0A_NoT_Fp32(A, l1Dvbeta, 64, d, 64);
    cube.LoadL0B_Trans_Fp32(B, l1Hc, d, d);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, d, d, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dkbgGm, C0, 64, d, d);
    cube.WaitFixToM();

    // 2b. dqg = dO @ H_c^T (H_c^T is ALREADY resident in L0B! Zero extra L0B load!)
    cube.LoadL0A_NoT_Fp32(A, l1DO, 64, d, 64);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, d, d, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dqgGm, C0, 64, d, d);
    cube.WaitFixToM();

    // 3. ReWY: dAkk_pos = dvb @ vNew^T (= -dAkk_raw, negated in B2PackPhase2DAkk before mask/pack)
    cube.LoadL0A_NoT_Fp32(A, l1Dvbeta, 64, d, 64);
    cube.LoadL0B_Trans_Fp32(B, l1VNew, d, 64);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, 64, d, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dAkkPosGm, C0, 64, 64, 64);
    cube.WaitFixToM();
    cube.WaitMte1ToMte2();
  }
}

__aicore__ inline void RunPhaseB2Step2IntraAic(
    MulticoreKda::KdaRawCubePipe &cube, PhaseB2AicL1 &p,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0,
    uint32_t core, uint32_t slot, uint32_t d, GM_ADDR slotBase, GM_ADDR ws,
    const HyperMegaKdaGradTilingData *t) {
  auto &l1DAStrip = p.l1DAStrip;
  auto &l1KRef = p.l1KRef;
  auto &l1QKbRef = p.l1QKbRef;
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
  }
}

__aicore__ inline void RunPhaseB2Aic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR ringCore = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(288 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1MInv    = cube.L1AtFp32(0);           // 16 KB (64x64 FP32)
    auto l1DvNew   = cube.L1AtFp32(16 * 1024);   // 32 KB (64x128 FP32)
    auto l1VNew    = cube.L1AtFp32(80 * 1024);   // 32 KB (64x128 FP32, ReWY)
    auto l1Dvbeta  = cube.L1AtFp32(144 * 1024);  // 32 KB (64x128 FP32)
    auto l1Hc      = cube.L1AtFp32(176 * 1024);  // 64 KB (128x128 FP32)
    auto l1DO      = cube.L1AtFp32(240 * 1024);  // 32 KB (64x128 FP32)
    auto l1DAStrip = cube.L1AtFp32(0);           // <= 6 KB (32x48 FP32)
    auto l1KRef    = cube.L1AtFp32(16 * 1024);   // <= 24 KB (48x128 FP32)
    auto l1QKbRef  = cube.L1AtFp32(48 * 1024);   // 16 KB (32x128 FP32)
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    const auto layout = GetParamGradLayout(t);
    const bool contigAccum = layout.contiguous;
    const uint32_t jobCount = layout.JobCount(core);
    const uint32_t coreJobStart = layout.JobStart(core);
    for (uint32_t j = 0; j < jobCount; ++j) {
      const uint32_t slot = j & 1U;
      const uint32_t job = contigAccum ? (coreJobStart + j) : (core + j * numCube);
      const uint32_t c = contigAccum ? (job % numChunks) : (job / numPairs);
      const uint32_t pair = contigAccum ? (job / numChunks) : (job % numPairs);
      GM_ADDR slotBase = ringCore + slot * BWDR_SLOT_BYTES;

      if (j >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + slot);
      }

      PhaseB2AicL1 l1p{l1DAStrip, l1DO, l1DvNew, l1Dvbeta, l1Hc, l1KRef, l1MInv, l1QKbRef, l1VNew};
      RunPhaseB2Step1WyAic(cube, l1p, A, B, C0, pair, c, numChunks, C, d, slotBase, ws, bc, cacheL, t);
      CrossCoreSetFlag<0x2, PIPE_FIX>(0U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(2U + slot);

      RunPhaseB2Step2IntraAic(cube, l1p, A, B, C0, core, slot, d, slotBase, ws, t);
      CrossCoreSetFlag<0x2, PIPE_FIX>(4U + slot);
    }
    // Drain final in-flight slot flags so CrossCore counters remain 100% balanced!
    if (jobCount >= 2U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + ((jobCount - 2U) & 1U));
    }
    if (jobCount >= 1U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + ((jobCount - 1U) & 1U));
    }
    cube.Destroy();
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

constexpr uint32_t kB2uDAqk = 32U * 1024U + 256U;
constexpr uint32_t kB2uAcc1 = 64U * 1024U + 768U;
constexpr uint32_t kB2uAcc2 = 96U * 1024U + 1280U;
constexpr uint32_t kB2uWork = 128U * 1024U + 2048U;
constexpr uint32_t kB2uBf = 160U * 1024U + 2560U;
constexpr uint32_t kB2uSmall = 176U * 1024U + 2560U;
constexpr uint32_t kB2uMixedDAqk = kB2uSmall + 256U + 2048U + 512U + 512U + 256U + 256U +
                                   32U + 512U + 2048U + 256U + 2048U + 2U * 64U * 4U + 64U * 4U + 32U;
constexpr uint32_t kB2uMixedDAkk = kB2uMixedDAqk + 1024U;
constexpr uint32_t kArch22UbBytes = 192U * 1024U;
static_assert(kB2uDAqk >= 32U * 1024U, "B2 gCum/dAqk overlap");
static_assert(kB2uAcc1 >= kB2uDAqk + 32U * 1024U, "B2 dAqk/acc1 overlap");
static_assert(kB2uAcc2 >= kB2uAcc1 + 32U * 1024U, "B2 acc1/acc2 overlap");
static_assert(kB2uWork >= kB2uAcc2 + 32U * 1024U, "B2 acc2/work overlap");
static_assert(kB2uBf   >= kB2uWork + 32U * 1024U, "B2 work/bf overlap");
static_assert(kB2uSmall >= kB2uBf + 16U * 1024U, "B2 bf(s0+s1)/small overlap");
static_assert(kB2uMixedDAkk + 1024U + 64U <= kArch22UbBytes, "B2 AIV UB exceeds 192 KB arch22 limit");
// B3 worst-case UB (hTile=4 -> cols=512, BT=16) and (hTile=2 -> cols=256, BT=32)
constexpr uint32_t kB3W4RawH4 = (16U + 3U) * 512U * 4U + 2U * ((16U + 3U) * 512U * 2U + 64U);
constexpr uint32_t kB3MaxUbH4 = (((kB3W4RawH4 + 255U) & ~511U) + 256U) + 2U * (4U * 512U * 4U + 256U) +
                                3U * (16U * 512U * 4U) + 2U * 256U + 2U * 16U * 4U + 64U;
constexpr uint32_t kB3W4RawH2 = (32U + 3U) * 256U * 4U + 2U * ((32U + 3U) * 256U * 2U + 64U);
constexpr uint32_t kB3MaxUbH2 = (((kB3W4RawH2 + 255U) & ~511U) + 256U) + 2U * (4U * 256U * 4U + 256U) +
                                3U * (32U * 256U * 4U) + 2U * 256U + 2U * 32U * 4U + 64U;
static_assert(kB3MaxUbH4 <= kArch22UbBytes, "B3 hTile=4 AIV UB exceeds 192 KB arch22 limit");
static_assert(kB3MaxUbH2 <= kArch22UbBytes, "B3 hTile=2 AIV UB exceeds 192 KB arch22 limit");
// B0 worst-case UB (R=32, d=128) and B1 2-slot UB (full+half, d=128)
constexpr uint32_t kB0MaxUb = 3584U + 3U * (32U * 128U * 2U) + 4U * (32U * 128U * 4U) + 1024U + 64U;
constexpr uint32_t kB1FullHalfUb = 3U * (64U * 128U * 4U) + (64U * 64U * 4U) + 3U * 256U + 512U + 64U * 8U * 4U + 64U;
static_assert(kB0MaxUb <= kArch22UbBytes, "B0 AIV UB exceeds 192 KB arch22 limit");
static_assert(kB1FullHalfUb <= kArch22UbBytes, "B1 full+half AIV UB exceeds 192 KB arch22 limit");

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_WY_AIC_H

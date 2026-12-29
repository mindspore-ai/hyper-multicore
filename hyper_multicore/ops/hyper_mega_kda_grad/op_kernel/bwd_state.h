// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_STATE_H
#define HYPER_MEGA_KDA_BWD_STATE_H

#include "bwd_common.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// Phase B1 (AIC + AIV 1:2): FusedBwdH (P0-2: zero negDvn round-trip, dw fused into B2)
// ---------------------------------------------------------------------------
__aicore__ inline void StoreB1AttentionGradAic(
    MulticoreKda::KdaRawCubePipe &cube, LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0,
    uint32_t C, uint32_t d, GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    const HyperMegaKdaGradTilingData *t, uint64_t hcIdx, LocalTensor<float> &l1DO, LocalTensor<float> &l1DH,
    LocalTensor<float> &l1Vnew) {
  cube.WaitMte1ToMte2();
  GlobalTensor<float> vnGm, dAqkGm, dkgGm;
  vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
  dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
  dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);

  cube.CopyGmToL1NzFp32(l1Vnew, vnGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  // 5. dAqk = dO @ V_new^T (dqg hoisted to B2 Step 1 where H_c^T is already in L0B!)
  cube.LoadL0A_NoT_Fp32(A, l1DO, 64, d, 64);
  cube.LoadL0B_Trans_Fp32(B, l1Vnew, d, 64);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, 64, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dAqkGm, C0, 64, 64, 64);
  cube.WaitFixToM();

  // 6. dkg = V_new @ dH^T (reads l1DH already resident in L1!)
  cube.LoadL0A_NoT_Fp32(A, l1Vnew, 64, d, 64);
  cube.LoadL0B_Trans_Fp32(B, l1DH, d, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dkgGm, C0, 64, d, d);
  cube.WaitFixToM();
}

__aicore__ inline void RunPhaseB1SlotAic(
    MulticoreKda::KdaRawCubePipe &cube, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks,
    uint32_t numCube, uint32_t C, uint32_t d, bool summaryOnly, bool wsDoVisible,
    GM_ADDR scratch, GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    const HyperMegaKdaGradTilingData *t) {
  const uint32_t flag = 4U * slot;
  const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
  GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;

  // Compact 240 KB L1 layout:
  // [0..32K) l1DO, [32..96K) l1DH, [96..112K) l1Aqk, [112..144K) l1Kg,
  // [144..176K) l1Qg, [176..208K) l1W, [208..240K) l1Dvn
  // After flag+3 (!summaryOnly), reuse [96..192K) for l1Vnew (32K) + l1Hc (64K).
  auto l1DO   = cube.L1AtFp32(0U);
  auto l1DH   = cube.L1AtFp32(32U * 1024U);
  auto l1Aqk  = cube.L1AtFp32(96U * 1024U);
  auto l1Kg   = cube.L1AtFp32(112U * 1024U);
  auto l1Qg   = cube.L1AtFp32(144U * 1024U);
  auto l1W    = cube.L1AtFp32(176U * 1024U);
  auto l1Dvn  = cube.L1AtFp32(208U * 1024U);
  auto l1Vnew = cube.L1AtFp32(96U * 1024U);

  GlobalTensor<float> dhGm, dvnGm, dhDeltaGm, dhDeltaNegGm;
  dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DH), d * d);
  if (summaryOnly) {
    dvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DVN), C * d);
  } else {
    dvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDvNewOff) + hcIdx * C * d, C * d);
  }
  dhDeltaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA), d * d);
  dhDeltaNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA_NEG), d * d);

  GlobalTensor<float> doGm, aqkGm, kgGm, qgGm, wGm;
  doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
  aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aqkOff) + hcIdx * C * C, C * C);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompKgOff) + hcIdx * C * d, C * d);
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompQgOff) + hcIdx * C * d, C * d);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompWOff) + hcIdx * C * d, C * d);

  // Prefetch cache inputs (Aqk, kg, qg, w) ahead of AIV flag; guard first doGm after flag
  // because wsDOOff is written by AIV Phase B0 and MIX SyncAll is AIC-local!
  if (wsDoVisible) {
    cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
  }
  cube.CopyGmToL1NzFp32(l1Aqk, aqkGm, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Kg, kgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag);
  if (!wsDoVisible) {
    cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
  }
  cube.CopyGmToL1NzFp32(l1DH, dhGm, d, d, d, d);
  cube.WaitMte2ToMte1();

  // 1+2. dv_new = Aqk^T @ dO + kg @ dH (single FIX store!)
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
  cube.StoreFp32Gm(dvnGm, C0, 64, d, d);
  cube.WaitFixToM();

  // 3. T1 = qg^T @ dO (hides dvnGm FIX->GM drain latency!)
  cube.LoadL0A_Trans_Fp32(A, l1Qg, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1DO, 64, d, 64, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, d, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dhDeltaGm, C0, d, d, d);
  cube.WaitFixToM();

  // 4. T2 = w^T @ dv_new (NO AIV negDvn round-trip!)
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(l1Dvn, dvnGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_Trans_Fp32(A, l1W, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1Dvn, 64, d, 64, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, d, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dhDeltaNegGm, C0, d, d, d);
  cube.WaitFixToM();

  // Wake AIV immediately so dH = expG*dH + T1 - T2 overlaps with dAqk/dqg/dkg!
  CrossCoreSetFlag<0x2, PIPE_FIX>(flag + 3U);

  if (!summaryOnly) {
    StoreB1AttentionGradAic(cube, A, B, C0, C, d, ws, bc, cacheL, t, hcIdx, l1DO, l1DH, l1Vnew);

  }
  cube.WaitMte1ToMte2();
}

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
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(240U * 1024U, 32 * 1024, 64 * 1024, 64 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();
    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    bool wsDoVisible = false;
    for (uint32_t h = firstHead; h < end; h += slots * numCube) {
      for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        for (uint32_t slot = 0; slot < slots; ++slot) {
          RunPhaseB1SlotAic(cube, A, B, C0, slot, h, c, numChunks, numCube, C, d,
                            summaryOnly, wsDoVisible, scratch, ws, bc, cacheL, t);
          wsDoVisible = true;
        }
      }
    }
    cube.Destroy();
  }
}

struct PhaseB1AivUb {
  TBuf<TPosition::VECCALC> *buf;
  uint32_t uDH;
  LocalTensor<float> b1;
  LocalTensor<float> b2;
  LocalTensor<float> expG;
  LocalTensor<float> dgVec;
  LocalTensor<float> brcb;
};

__aicore__ inline void RunPhaseB1SlotAiv(
    uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks, uint32_t numCube,
    uint32_t C, uint32_t d, uint32_t halfD, uint32_t sRowOff,
    bool summaryOnly, bool publishSummary, bool keepLocalSummary,
    GM_ADDR scratch, GM_ADDR ws, GM_ADDR bc, GM_ADDR *io,
    const MegaKdaCache::Layout &cacheL, const HyperMegaKdaGradTilingData *t, PhaseB1AivUb &ub) {
  auto &buf = *ub.buf;
  const uint32_t uDH = ub.uDH;
  (void)C;
  const uint32_t flag = 4U * slot;
  const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
  const uint64_t hStateOff = (static_cast<uint64_t>(h + slot * numCube) * d + sRowOff) * d;
  GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
  auto dHUb = buf.GetWithOffset<float>(halfD * d, uDH + slot * halfD * d * 4U);
  auto *dhPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DH);
  auto *dhDeltaPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA);
  auto *dhDeltaNegPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA_NEG);

  // Overlap dgamma = sum_v(H_c * dH[c]) with AIC dv_new/T1/T2 (dHUb is already in UB!)
  if (!summaryOnly) {
    GlobalTensor<float> hcGm, dgGm;
    hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) +
                             (hcIdx * d + sRowOff) * d,
                         halfD * d);
    dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDgammaOff) + hcIdx * d + sRowOff, halfD);
    DataCopy(ub.b2, hcGm, halfD * d);
    PipeBarrier<PIPE_ALL>();
    Mul(ub.b2, ub.b2, dHUb, halfD * d);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    Add(ub.b2, ub.b2, ub.b2[64], 64, static_cast<uint8_t>(halfD), foldP);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(ub.dgVec, ub.b2, 64, static_cast<int32_t>(halfD), 1, 1, 16);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dgGm, ub.dgVec, halfD);
    PipeBarrier<PIPE_ALL>();
  }

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 3U);

  if (c > 0U || publishSummary) {
    GlobalTensor<float> egGm, dsPosGm, dsNegGm;
    egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d + sRowOff, halfD);
    dsPosGm.SetGlobalBuffer(dhDeltaPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
    dsNegGm.SetGlobalBuffer(dhDeltaNegPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
    DataCopy(ub.expG, egGm, halfD);
    DataCopy(ub.b1, dsPosGm, halfD * d);
    DataCopy(ub.b2, dsNegGm, halfD * d);
    PipeBarrier<PIPE_ALL>();

    Brcb(ub.brcb, ub.expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
    Sub(ub.b1, ub.b1, ub.b2, halfD * d);  // dH_delta = T1 - T2 = qg^T@dO - w^T@dv_new
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams sScale{1, 1, 0, 16, 16, 1};
    Mul(dHUb, dHUb, ub.brcb, 64, static_cast<uint8_t>(halfD), sScale);
    Mul(dHUb[64], dHUb[64], ub.brcb, 64, static_cast<uint8_t>(halfD), sScale);
    PipeBarrier<PIPE_V>();
    Add(dHUb, dHUb, ub.b1, halfD * d);
    PipeBarrier<PIPE_ALL>();

    if (c > 0U) {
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
        DataCopy(ub.b1, srcAGm, halfD * d);
        PipeBarrier<PIPE_ALL>();
        if (keepLocalSummary) {
          DataCopy(selfAGm, ub.b1, halfD * d);
        }
        DataCopy(sendAGm, ub.b1, halfD * d);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void RunPhaseB1BwdHAiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                         bool initFromExcl, bool publishSummary, bool summaryOnly, bool paired = false,
                                         uint32_t singleHead = 0xFFFFFFFFU, bool lean = false,
                                             GM_ADDR initial = nullptr,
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
    const uint32_t uB1    = uDH + slots * halfD * d * 4U + 256U;
    const uint32_t uB2    = uB1 + halfD * d * 4U + 256U;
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
        PhaseB1AivUb ub{&buf, uDH, b1, b2, expG, dgVec, brcb};
        (void)halfC; (void)vRowOff;
        for (uint32_t slot = 0; slot < slots; ++slot) {
          RunPhaseB1SlotAiv(slot, h, c, numChunks, numCube, C, d, halfD, sRowOff,
                            summaryOnly, publishSummary, keepLocalSummary,
                            scratch, ws, bc, io, cacheL, t, ub);
        }
      }
    }
    pipe.Destroy();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_STATE_H

// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_STATE_SPLIT_H
#define HYPER_MEGA_KDA_BWD_STATE_SPLIT_H

#include "bwd_state.h"

namespace MulticoreKdaBwd {

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Phase B1 Split-Tail Helpers (P0-1: d_v=64 half-head balance for excess heads)
// ---------------------------------------------------------------------------
__aicore__ inline void RunPhaseB1TailDAqkAic(uint32_t head, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);
    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(64U * 1024U, 32 * 1024, 32 * 1024, 16 * 1024);
    auto l1DO   = cube.L1AtFp32(0U);
    auto l1Vnew = cube.L1AtFp32(32U * 1024U);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();
    for (uint32_t c = 0; c < numChunks; ++c) {
      const uint64_t hcIdx = static_cast<uint64_t>(head) * numChunks + c;
      GlobalTensor<float> doGm, vnGm, dAqkGm;
      doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
      vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
      dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
      cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
      cube.CopyGmToL1NzFp32(l1Vnew, vnGm, 64, d, d, 64);
      cube.WaitMte2ToMte1();
      cube.LoadL0A_NoT_Fp32(A, l1DO, 64, d, 64);
      cube.LoadL0B_Trans_Fp32(B, l1Vnew, d, 64);
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C0, A, B, 64, 64, d, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(dAqkGm, C0, 64, 64, 64);
      cube.WaitFixToM();
      cube.WaitMte1ToMte2();
    }
    PipeBarrier<PIPE_ALL>();
    cube.Destroy();
  }
}

__aicore__ inline void RunB1HalfSlotAic(
    uint32_t hHalf, uint32_t halfIdx, const HyperMegaKdaGradTilingData *t, bool summaryOnly, uint32_t numCube,
    uint32_t d, uint32_t C, uint32_t numChunks, uint32_t dv, uint32_t colOff, const MegaKdaCache::Layout &cacheL,
    GM_ADDR ws, GM_ADDR bc, GM_ADDR sc1, MulticoreKda::KdaRawCubePipe &cube, LocalTensor<float> &A,
    LocalTensor<float> &B, LocalTensor<float> &C0, LocalTensor<float> &l1DO1, LocalTensor<float> &l1DH1,
    LocalTensor<float> &l1Aqk1, LocalTensor<float> &l1Kg1, LocalTensor<float> &l1Qg1, LocalTensor<float> &l1W1,
    LocalTensor<float> &l1Dvn1, LocalTensor<float> &l1Vnew1, uint32_t c) {
  const uint64_t hcIdx = static_cast<uint64_t>(hHalf) * numChunks + c;
  GlobalTensor<float> dhGm, dvnScGm, dvnOutGm, dhDeltaGm, dhDeltaNegGm;
  dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DH), d * dv);
  dvnScGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DVN), C * dv);
  dvnOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDvNewOff) + hcIdx * C * d, C * d);
  dhDeltaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DHDELTA), d * dv);
  dhDeltaNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DHDELTA_NEG), d * dv);

  GlobalTensor<float> doGm, aqkGm, kgGm, qgGm, wGm;
  doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
  aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aqkOff) + hcIdx * C * C, C * C);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompKgOff) + hcIdx * C * d, C * d);
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompQgOff) + hcIdx * C * d, C * d);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRecompWOff) + hcIdx * C * d, C * d);

  cube.CopyGmToL1NzFp32(l1DO1, doGm[colOff], 64, dv, d, 64);
  cube.CopyGmToL1NzFp32(l1Aqk1, aqkGm, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Kg1, kgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Qg1, qgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1W1, wGm, 64, d, d, 64);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U);
  cube.CopyGmToL1NzFp32(l1DH1, dhGm, d, dv, dv, d);
  cube.WaitMte2ToMte1();

  // 1+2. dv_new_half [64, 64] = Aqk^T @ dO_half + kg @ dH_half
  cube.LoadL0A_Trans_Fp32(A, l1Aqk1, 64, 64, 64, 64);
  cube.LoadL0B_NoT_Fp32(B, l1DO1, 64, dv, 64, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, dv, 64, true);
  cube.WaitMToMte1();

  cube.LoadL0A_NoT_Fp32(A, l1Kg1, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1DH1, d, dv, d, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, dv, d, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  if (summaryOnly) {
    cube.StoreFp32Gm(dvnScGm, C0, 64, dv, dv);
  } else {
    cube.StoreFp32Gm(dvnOutGm[colOff], C0, 64, dv, d);
  }
  cube.WaitFixToM();

  // 3. T1_half [128, 64] = qg^T @ dO_half
  cube.LoadL0A_Trans_Fp32(A, l1Qg1, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1DO1, 64, dv, 64, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, dv, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dhDeltaGm, C0, d, dv, dv);
  cube.WaitFixToM();

  // 4. T2_half [128, 64] = w^T @ dv_new_half
  PipeBarrier<PIPE_ALL>();
  if (summaryOnly) {
    cube.CopyGmToL1NzFp32(l1Dvn1, dvnScGm, 64, dv, dv, 64);
  } else {
    cube.CopyGmToL1NzFp32(l1Dvn1, dvnOutGm[colOff], 64, dv, d, 64);
  }
  cube.WaitMte2ToMte1();
  cube.LoadL0A_Trans_Fp32(A, l1W1, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1Dvn1, 64, dv, 64, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, dv, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dhDeltaNegGm, C0, d, dv, dv);
  cube.WaitFixToM();

  CrossCoreSetFlag<0x2, PIPE_FIX>(7U);

  if (!summaryOnly) {
    // 5. dkg_half [64, 128] = V_new_half [64, 64] @ dH_half^T [64, 128]
    cube.WaitMte1ToMte2();
    GlobalTensor<float> vnGm, dkgGm;
    vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
    if (halfIdx == 0U) {
      dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);
    } else {
      const uint64_t tailIdx = static_cast<uint64_t>(hHalf - numCube) * numChunks + c;
      dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + tailIdx * C * d, C * d);
    }
    cube.CopyGmToL1NzFp32(l1Vnew1, vnGm[colOff], 64, dv, d, 64);
    cube.WaitMte2ToMte1();
    cube.LoadL0A_NoT_Fp32(A, l1Vnew1, 64, dv, 64);
    cube.LoadL0B_Trans_Fp32(B, l1DH1, dv, d);
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B, 64, d, dv, true);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreFp32Gm(dkgGm, C0, 64, d, d);
    cube.WaitFixToM();
  }
  cube.WaitMte1ToMte2();
}

__aicore__ inline void RunPhaseB1FullHalfAic(uint32_t core, uint32_t hFull,
                                             uint32_t hHalf, uint32_t halfIdx,
                                             GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                             bool summaryOnly) {
  if ASCEND_IS_AIC {
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numChunks = t->numChunks;
    const uint32_t dv = 64U;
    const uint32_t colOff = halfIdx * dv;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR scratch = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;
    GM_ADDR sc1 = scratch + BWDH_CORE_BYTES;

    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(240U * 1024U, 32 * 1024, 64 * 1024, 64 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    // L1 aliases for Slot 1 (dv=64 half-head, 176 KB <= 240 KB)
    auto l1DO1   = cube.L1AtFp32(0U);
    auto l1DH1   = cube.L1AtFp32(16U * 1024U);
    auto l1Aqk1  = cube.L1AtFp32(48U * 1024U);
    auto l1Kg1   = cube.L1AtFp32(64U * 1024U);
    auto l1Qg1   = cube.L1AtFp32(96U * 1024U);
    auto l1W1    = cube.L1AtFp32(128U * 1024U);
    auto l1Dvn1  = cube.L1AtFp32(160U * 1024U);
    auto l1Vnew1 = cube.L1AtFp32(48U * 1024U);

    bool wsDoVisible = false;
    for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
      const uint32_t c = static_cast<uint32_t>(ci);

      // --- Slot 0: full head (flags 0, 3) ---
      RunPhaseB1SlotAic(cube, A, B, C0, 0U, hFull, c, numChunks, numCube, C, d,
                        summaryOnly, wsDoVisible, scratch, ws, bc, cacheL, t);
      wsDoVisible = true;

      // --- Slot 1: half head dv=64 (flags 4, 7) ---
      {
        RunB1HalfSlotAic(hHalf, halfIdx, t, summaryOnly, numCube, d, C, numChunks, dv, colOff, cacheL, ws, bc, sc1, cube, A,
            B, C0, l1DO1, l1DH1, l1Aqk1, l1Kg1, l1Qg1, l1W1, l1Dvn1, l1Vnew1, c);

      }
    }
    cube.Destroy();
  }
}

__aicore__ inline void RunB1HalfSlotAiv(
    uint32_t hHalf, uint32_t halfIdx, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, bool publishSummary,
    bool summaryOnly, uint32_t numCube, uint32_t d, uint32_t numChunks, uint32_t halfD, uint32_t dv,
    uint32_t sRowOff, uint32_t colOff, uint32_t halfElems, const MegaKdaCache::Layout &cacheL, GM_ADDR ws,
    GM_ADDR bc, bool keepLocalSummary, LocalTensor<float> &dHUb1, LocalTensor<float> &b1, LocalTensor<float> &b2,
    LocalTensor<float> &expG, LocalTensor<float> &dgVec, LocalTensor<float> &brcb, __gm__ float *dhPtr1,
    __gm__ float *dhDeltaPtr1, __gm__ float *dhDeltaNegPtr1, uint64_t hStateRowOff1, const DataCopyParams &cpGm2Ub,
    const DataCopyParams &cpUb2Gm, uint64_t dgamma1Base, uint32_t c) {
  const uint64_t hcIdx = static_cast<uint64_t>(hHalf) * numChunks + c;
  if (!summaryOnly) {
    GlobalTensor<float> hcGm, dgGm;
    hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) +
                             (hcIdx * d + sRowOff) * d + colOff,
                         halfD * d);
    if (halfIdx == 0U) {
      dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDgammaOff) + hcIdx * d + sRowOff, halfD);
    } else {
      const uint64_t tailIdx = static_cast<uint64_t>(hHalf - numCube) * numChunks + c;
      dgGm.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(ws + t->wsDwOff) + dgamma1Base + tailIdx * d + sRowOff, halfD);
    }
    DataCopy(b2, hcGm, cpGm2Ub);
    PipeBarrier<PIPE_ALL>();
    Mul(b2, b2, dHUb1, halfElems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dgVec, b2, 64, static_cast<int32_t>(halfD), 1, 1, 8);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dgGm, dgVec, halfD);
    PipeBarrier<PIPE_ALL>();
  }

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(7U);

  if (c > 0U || publishSummary) {
    GlobalTensor<float> egGm, dsPosGm, dsNegGm;
    egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d + sRowOff, halfD);
    dsPosGm.SetGlobalBuffer(dhDeltaPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfElems);
    dsNegGm.SetGlobalBuffer(dhDeltaNegPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfElems);
    DataCopy(expG, egGm, halfD);
    DataCopy(b1, dsPosGm, halfElems);
    DataCopy(b2, dsNegGm, halfElems);
    PipeBarrier<PIPE_ALL>();

    Brcb(brcb, expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
    Sub(b1, b1, b2, halfElems);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams sScaleHalf{1, 1, 0, 8, 8, 1};
    Mul(dHUb1, dHUb1, brcb, 64, static_cast<uint8_t>(halfD), sScaleHalf);
    PipeBarrier<PIPE_V>();
    Add(dHUb1, dHUb1, b1, halfElems);
    PipeBarrier<PIPE_ALL>();

    if (c > 0U) {
      GlobalTensor<float> dhGm;
      dhGm.SetGlobalBuffer(dhPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfElems);
      DataCopy(dhGm, dHUb1, halfElems);
      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<0x2, PIPE_MTE3>(4U);
    } else {
      GlobalTensor<float> selfDGm, sendDGm;
      selfDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsRevSelfOff) + hStateRowOff1, halfD * d);
      sendDGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_SEND_BUF] + t->sendScanOff) + hStateRowOff1,
                              halfD * d);
      PipeBarrier<PIPE_ALL>();
      if (keepLocalSummary) {
        DataCopy(selfDGm, dHUb1, cpUb2Gm);
      }
      DataCopy(sendDGm, dHUb1, cpUb2Gm);
      if (summaryOnly) {
        GlobalTensor<float> srcAGm, selfAGm, sendAGm;
        srcAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aRankOff) + hStateRowOff1, halfD * d);
        selfAGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(ws + t->wsRevSelfOff + t->scanHalfBytes) + hStateRowOff1, halfD * d);
        sendAGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(io[B_SEND_BUF] + t->sendScanOff + t->scanHalfBytes) + hStateRowOff1,
            halfD * d);
        DataCopy(b1, srcAGm, cpGm2Ub);
        PipeBarrier<PIPE_ALL>();
        if (keepLocalSummary) {
          DataCopy(selfAGm, b1, cpUb2Gm);
        }
        DataCopy(sendAGm, b1, cpUb2Gm);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void InitB1FullStateAiv(
    uint32_t hFull, bool initFromExcl, uint32_t d, uint32_t sRowOff, uint32_t fullElems, GM_ADDR scratch,
    GM_ADDR initialState, LocalTensor<float> &dHUb0) {
  const uint64_t hStateOff0 = (static_cast<uint64_t>(hFull) * d + sRowOff) * d;
  auto *dhPtr0 = reinterpret_cast<__gm__ float *>(scratch + BWDH_OFF_DH);
  if (initFromExcl) {
    GlobalTensor<float> exGm;
    exGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState) + hStateOff0, fullElems);
    DataCopy(dHUb0, exGm, fullElems);
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(dHUb0, 0.0f, fullElems);
    PipeBarrier<PIPE_ALL>();
  }
  GlobalTensor<float> dhGm;
  dhGm.SetGlobalBuffer(dhPtr0 + static_cast<uint64_t>(sRowOff) * d, fullElems);
  DataCopy(dhGm, dHUb0, fullElems);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0U);
}

__aicore__ inline void InitB1HalfStateAiv(
    bool initFromExcl, uint32_t d, uint32_t halfD, uint32_t dv, uint32_t sRowOff, uint32_t halfElems,
    GM_ADDR initialState, LocalTensor<float> &dHUb1, __gm__ float *dhPtr1, uint64_t hStateRowOff1,
    const DataCopyParams &cpGm2Ub) {
  if (initFromExcl) {
    GlobalTensor<float> exGm;
    exGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState) + hStateRowOff1, halfD * d);
    DataCopy(dHUb1, exGm, cpGm2Ub);
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(dHUb1, 0.0f, halfElems);
    PipeBarrier<PIPE_ALL>();
  }
  GlobalTensor<float> dhGm;
  dhGm.SetGlobalBuffer(dhPtr1 + static_cast<uint64_t>(sRowOff) * dv, halfElems);
  DataCopy(dhGm, dHUb1, halfElems);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(4U);
}

__aicore__ inline void RunPhaseB1FullHalfAiv(uint32_t wid, uint32_t hFull,
                                             uint32_t hHalf, uint32_t halfIdx,
                                             GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                             bool initFromExcl, bool publishSummary, bool summaryOnly,
                                             GM_ADDR initial = nullptr, bool summaryInSend = false) {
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
    const uint32_t dv = 64U;
    const uint32_t sRowOff = sub * halfD;
    const uint32_t colOff = halfIdx * dv;
    const uint32_t fullElems = halfD * d;   // 8192 floats (32 KB)
    const uint32_t halfElems = halfD * dv;  // 4096 floats (16 KB)
    const uint32_t excess = H - numCube;
    const auto cacheL = MegaKdaCache::ComputeLayout(S, H, d, C);

    GM_ADDR ws = io[B_WORKSPACE];
    GM_ADDR bc = io[B_BWD_CACHE];
    GM_ADDR scratch = ws + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES;
    GM_ADDR sc1 = scratch + BWDH_CORE_BYTES;
    GM_ADDR initialState = initial != nullptr ? initial : ws + t->wsRevExclOff;
    const bool keepLocalSummary = !summaryInSend && (t->cpMode == 2U);

    // Total UB = 32 (dH0) + 16 (dH1) + 32 (b1) + 32 (b2) + 0.5 + 2 = 114.5 KB (< 192 KB)
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uDH0   = 0U;
    const uint32_t uDH1   = uDH0 + fullElems * 4U + 256U;
    const uint32_t uB1    = uDH1 + halfElems * 4U + 256U;
    const uint32_t uB2    = uB1 + fullElems * 4U + 256U;
    const uint32_t uExpG  = uB2 + fullElems * 4U;
    const uint32_t uDgVec = uExpG + 256U;
    const uint32_t uBrcb  = uDgVec + 256U;
    pipe.InitBuffer(buf, uBrcb + halfD * 8U * 4U + 64U);

    auto dHUb0 = buf.GetWithOffset<float>(fullElems, uDH0);
    auto dHUb1 = buf.GetWithOffset<float>(halfElems, uDH1);
    auto b1    = buf.GetWithOffset<float>(fullElems, uB1);
    auto b2    = buf.GetWithOffset<float>(fullElems, uB2);
    auto expG  = buf.GetWithOffset<float>(halfD, uExpG);
    auto dgVec = buf.GetWithOffset<float>(halfD, uDgVec);
    auto brcb  = buf.GetWithOffset<float>(halfD * 8U, uBrcb);

    // Init Slot 0 (full) -> flag 0
    {
      InitB1FullStateAiv(hFull, initFromExcl, d, sRowOff, fullElems, scratch, initialState, dHUb0);

    }

    // Init Slot 1 (half) -> flag 4
    auto *dhPtr1 = reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DH);
    auto *dhDeltaPtr1 = reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DHDELTA);
    auto *dhDeltaNegPtr1 = reinterpret_cast<__gm__ float *>(sc1 + BWDH_OFF_DHDELTA_NEG);
    const uint64_t hStateRowOff1 = (static_cast<uint64_t>(hHalf) * d + sRowOff) * d + colOff;
    const DataCopyParams cpGm2Ub{static_cast<uint16_t>(halfD), 8, 8, 0};
    const DataCopyParams cpUb2Gm{static_cast<uint16_t>(halfD), 8, 0, 8};
    {
      InitB1HalfStateAiv(initFromExcl, d, halfD, dv, sRowOff, halfElems, initialState, dHUb1, dhPtr1, hStateRowOff1,
          cpGm2Ub);

    }

    const uint64_t dgamma1Base = static_cast<uint64_t>(excess) * numChunks * C * d;
    PhaseB1AivUb ub{&buf, uDH0, b1, b2, expG, dgVec, brcb};

    for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
      const uint32_t c = static_cast<uint32_t>(ci);

      // --- Slot 0 (full, flags 3 -> 0) ---
      RunPhaseB1SlotAiv(0U, hFull, c, numChunks, numCube, C, d, halfD, sRowOff,
                        summaryOnly, publishSummary, keepLocalSummary,
                        scratch, ws, bc, io, cacheL, t, ub);
      PipeBarrier<PIPE_ALL>();

      // --- Slot 1 (half, flags 7 -> 4) ---
      {
        RunB1HalfSlotAiv(hHalf, halfIdx, io, t, publishSummary, summaryOnly, numCube, d, numChunks, halfD, dv, sRowOff,
            colOff, halfElems, cacheL, ws, bc, keepLocalSummary, dHUb1, b1, b2, expG, dgVec, brcb, dhPtr1,
            dhDeltaPtr1, dhDeltaNegPtr1, hStateRowOff1, cpGm2Ub, cpUb2Gm, dgamma1Base, c);

      }
      PipeBarrier<PIPE_ALL>();
    }
    pipe.Destroy();
  }
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_STATE_SPLIT_H

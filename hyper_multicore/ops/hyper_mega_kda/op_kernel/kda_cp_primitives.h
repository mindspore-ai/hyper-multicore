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

#ifndef HYPER_MULTICORE_OPS_HYPER_MEGA_KDA_OP_KERNEL_KDA_CP_PRIMITIVES_H_
#define HYPER_MULTICORE_OPS_HYPER_MEGA_KDA_OP_KERNEL_KDA_CP_PRIMITIVES_H_

#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/kda_cube_raw.h"
#include "common/mega_kda/shmem_rma.h"
#include "common/mega_kda/state_stripe.h"
#include "kernel_operator.h"

#ifndef ASCEND_IS_AIV
#define ASCEND_IS_AIV constexpr (g_coreType == AscendC::AIV)
#endif
#ifndef ASCEND_IS_AIC
#define ASCEND_IS_AIC constexpr (g_coreType == AscendC::AIC)
#endif

namespace MulticoreKda {

using namespace AscendC;  // NOLINT(build/namespaces)

constexpr uint32_t IDX_Q_IN = 0;
constexpr uint32_t IDX_K_IN = 1;
constexpr uint32_t IDX_V_IN = 2;
constexpr uint32_t IDX_G_IN = 3;
constexpr uint32_t IDX_BETA_IN = 4;
constexpr uint32_t IDX_G_OUT = 5;
constexpr uint32_t IDX_WCONV_Q = 6;
constexpr uint32_t IDX_WCONV_K = 7;
constexpr uint32_t IDX_WCONV_V = 8;
constexpr uint32_t IDX_ALOG = 9;
constexpr uint32_t IDX_DTBIAS = 10;
constexpr uint32_t IDX_ONORMW = 11;
constexpr uint32_t IDX_SEND_BUF = 12;
constexpr uint32_t IDX_RECV_BUF = 13;
constexpr uint32_t IDX_RUNTIME_CFG = 14;
constexpr uint32_t IDX_EVENT = 15;
constexpr uint32_t IDX_DIAG = 16;
constexpr uint32_t IDX_BWD_CACHE = 17;
constexpr uint32_t IDX_VARLEN_META = 18;
constexpr uint32_t IDX_OUT = 19;
constexpr uint32_t IDX_WORKSPACE = 20;
constexpr uint32_t IDX_TILING = 21;

constexpr uint32_t CP_MODE_ULYSSES = 0;
constexpr uint32_t CP_MODE_ALLGATHER = 1;
constexpr uint32_t CP_MODE_PREFIX_SUM = 2;

__aicore__ inline float BitsToFloat(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } cvt;
  cvt.u = bits;
  return cvt.f;
}

__aicore__ inline bool KdaDirectBwdCache(const HyperMegaKdaLaunchTilingData *t) {
  return (t->saveForBwd != 0U) && (t->seqEff == t->seqLocal);
}

struct KdaFwdBases {
  GM_ADDR qHat;
  GM_ADDR kHat;
  GM_ADDR vConv;
  GM_ADDR qg;
  GM_ADDR kg;
  GM_ADDR aqk;
  GM_ADDR w;
  GM_ADDR u;
  GM_ADDR expGLast;
  bool directCache;
};

__aicore__ inline KdaFwdBases ResolveKdaFwdBases(GM_ADDR *in, const HyperMegaKdaLaunchTilingData *t) {
  KdaFwdBases b{};
  GM_ADDR ws = in[IDX_WORKSPACE];
  b.directCache = KdaDirectBwdCache(t);
  if (b.directCache) {
    GM_ADDR bc = in[IDX_BWD_CACHE];
    const auto cl = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, t->headDim, t->chunkSize);
    b.qHat = bc + cl.qNormOff;
    b.kHat = bc + cl.kNormOff;
    b.vConv = bc + cl.vConvOff;
    b.qg = ws + t->wsQgOff;
    b.kg = ws + t->wsKgOff;
    b.aqk = bc + cl.aqkOff;
    b.w = ws + t->wsWOff;
    b.u = ws + t->wsUOff;
    b.expGLast = bc + cl.expGLastOff;
  } else {
    b.qHat = ws + t->wsQHatOff;
    b.kHat = ws + t->wsKHatOff;
    b.vConv = ws + t->wsVConvOff;
    b.qg = ws + t->wsQgOff;
    b.kg = ws + t->wsKgOff;
    b.aqk = ws + t->wsAqkOff;
    b.w = ws + t->wsWOff;
    b.u = ws + t->wsUOff;
    b.expGLast = ws + t->wsExpGLastOff;
  }
  return b;
}

__aicore__ inline void RunIntraRawTileFp32(KdaRawCubePipe &cube, LocalTensor<float> &l1A,
                                           LocalTensor<float> &l1B, LocalTensor<float> &A,
                                           LocalTensor<float> &B, LocalTensor<float> &C,
                                           __gm__ float *aPtr, __gm__ float *bPtr,
                                           __gm__ float *cPtr, uint32_t d, uint32_t N) {
  GlobalTensor<float> aGm, bGm, cGm;
  aGm.SetGlobalBuffer(aPtr, 32 * d);
  bGm.SetGlobalBuffer(bPtr, N * d);
  cGm.SetGlobalBuffer(cPtr, 32 * N);
  cube.CopyGmToL1NzFp32(l1A, aGm, 32, d, d, 32);
  cube.CopyGmToL1NzFp32(l1B, bGm, N, d, d, N);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_NoT_Fp32(A, l1A, 32, d, 32);
  cube.LoadL0B_Trans_Fp32(B, l1B, d, N);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 32, N, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(cGm, C, 32, N, N);
  cube.WaitFixToM();
}

__aicore__ inline void RunInterSummaryStepAic(KdaRawCubePipe &cube,
                                              LocalTensor<float> &l1W, LocalTensor<float> &l1B,
                                              LocalTensor<float> &l1M, LocalTensor<float> &A,
                                              LocalTensor<float> &B, LocalTensor<float> &C0,
                                              GlobalTensor<float> &wGm, GlobalTensor<float> &kgGm,
                                              GlobalTensor<float> &bFpGm, GlobalTensor<float> &mFpGm,
                                              GlobalTensor<float> &wBGm, GlobalTensor<float> &wMGm,
                                              GlobalTensor<float> &vBGm, GlobalTensor<float> &vMGm,
                                              GlobalTensor<float> &dBGm, GlobalTensor<float> &dMGm,
                                              uint32_t d) {
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1B, bFpGm, d, d, d, d);
  cube.CopyGmToL1NzFp32(l1M, mFpGm, d, d, d, d);
  cube.WaitMte2ToMte1();

  (void)vMGm;
  // 1. wB = w @ B -> signal AIV immediately so vB = u - wB overlaps with wM + dM!
  cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1B, d, d, d, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wBGm, C0, 64, d, d);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);

  // 2. wM = w @ M (overlapped with AIV vB = u - wB; no vM GM round-trip!)
  cube.LoadL0B_NoT_Fp32(B, l1M, d, d, d, d);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wMGm, C0, 64, d, d);
  PipeBarrier<PIPE_ALL>();

  // 3. dM = kg^T @ wM (still overlapped with AIV vB = u - wB!)
  cube.CopyGmToL1NzFp32(l1W, kgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1M, wMGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_Trans_Fp32(A, l1W, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1M, 64, d, 64, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, d, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dMGm, C0, d, d, d);
  cube.WaitFixToM();

  // 4. dB = kg^T @ vB (A = kg^T already resident in L0A!)
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
  cube.CopyGmToL1NzFp32(l1B, vBGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();
  cube.LoadL0B_NoT_Fp32(B, l1B, 64, d, 64, d);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, d, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dBGm, C0, d, d, d);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(3);
}

__aicore__ inline void ExecuteInterSummaryAic(uint32_t h, GM_ADDR *inputList,
                                              const HyperMegaKdaLaunchTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t coreTile = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t NT = t->numChunks;
    GM_ADDR scBase = inputList[IDX_WORKSPACE] + t->wsFwdHScratchOff + coreTile * t->wsFwdHScratchStride;
    __gm__ float *wBPtr = reinterpret_cast<__gm__ float *>(scBase);
    __gm__ float *dBPtr = reinterpret_cast<__gm__ float *>(scBase + C * d * 4ULL);
    __gm__ float *wMPtr = reinterpret_cast<__gm__ float *>(scBase + (C * d + d * d) * 4ULL);
    __gm__ float *dMPtr = reinterpret_cast<__gm__ float *>(scBase + (2ULL * C * d + d * d) * 4ULL);
    __gm__ float *vBPtr = reinterpret_cast<__gm__ float *>(scBase + (2ULL * C * d + 2ULL * d * d) * 4ULL);
    __gm__ float *vMPtr = vBPtr + C * d;
    __gm__ float *bFpPtr = vMPtr + C * d;
    __gm__ float *mFpPtr = bFpPtr + d * d;

    KdaRawCubePipe cube;
    cube.Init(160 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1W = cube.L1AtFp32(0);
    auto l1B = cube.L1AtFp32(32 * 1024);
    auto l1M = cube.L1AtFp32(96 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    GlobalTensor<float> wBGm, wMGm, dBGm, dMGm, vBGm, vMGm, bFpGm, mFpGm;
    wBGm.SetGlobalBuffer(wBPtr, C * d);
    wMGm.SetGlobalBuffer(wMPtr, C * d);
    dBGm.SetGlobalBuffer(dBPtr, d * d);
    dMGm.SetGlobalBuffer(dMPtr, d * d);
    vBGm.SetGlobalBuffer(vBPtr, C * d);
    vMGm.SetGlobalBuffer(vMPtr, C * d);
    bFpGm.SetGlobalBuffer(bFpPtr, d * d);
    mFpGm.SetGlobalBuffer(mFpPtr, d * d);

    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    for (uint32_t c = 0; c < NT; ++c) {
      const uint64_t hcIdx = static_cast<uint64_t>(h) * NT + c;
      GlobalTensor<float> wGm, kgGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hcIdx * C * d, C * d);
      kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hcIdx * C * d, C * d);
      RunInterSummaryStepAic(cube, l1W, l1B, l1M, A, B, C0, wGm, kgGm, bFpGm, mFpGm,
                             wBGm, wMGm, vBGm, vMGm, dBGm, dMGm, d);
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    cube.Destroy();
  }
}

__aicore__ inline void StoreInterSummaryFinalAiv(uint32_t h, uint32_t sub, GM_ADDR *inputList,
                                                 const HyperMegaKdaLaunchTilingData *t,
                                                 LocalTensor<float> &bUb, LocalTensor<float> &mUb) {
  const uint32_t d = t->headDim;
  const uint32_t halfD = d >> 1;
  const uint32_t g = h / t->headsPerGroup;
  const uint32_t hInG = h % t->headsPerGroup;
  const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
  const uint64_t headElemOff = static_cast<uint64_t>(hInG) * d * d + sub * halfD * d;
  GM_ADDR ws = inputList[IDX_WORKSPACE];
  GM_ADDR sb = inputList[IDX_SEND_BUF];

  GlobalTensor<float> selfBGm, selfMGm, sendBGm, sendMGm;
  selfBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff) + headElemOff,
                          halfD * d);
  selfMGm.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff + t->sendScanGroupHalfBytes) + headElemOff,
      halfD * d);
  sendBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sb + t->sendScanOff + groupOff) + headElemOff,
                          halfD * d);
  sendMGm.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(sb + t->sendScanOff + groupOff + t->sendScanGroupHalfBytes) + headElemOff,
      halfD * d);
  PipeBarrier<PIPE_ALL>();
  DataCopy(selfBGm, bUb, halfD * d);
  DataCopy(selfMGm, mUb, halfD * d);
  DataCopy(sendBGm, bUb, halfD * d);
  DataCopy(sendMGm, mUb, halfD * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunInterSummaryChunkAiv(
    uint64_t hcIdx, uint32_t sub, uint32_t d, uint32_t C, bool hasNext,
    const KdaFwdBases &fwdBases, __gm__ float *wBPtr, __gm__ float *dBPtr,
    __gm__ float *wMPtr, __gm__ float *dMPtr, __gm__ float *vBPtr, __gm__ float *vMPtr,
    GlobalTensor<float> &bBfGm, GlobalTensor<float> &mBfGm,
    LocalTensor<float> &bUb, LocalTensor<float> &mUb, LocalTensor<float> &t1,
    LocalTensor<float> &t2, LocalTensor<float> &expG, LocalTensor<float> &expGBrcb) {
  const uint32_t halfC = C >> 1;
  const uint32_t halfD = d >> 1;
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
  GlobalTensor<float> uGm, wBGm, wMGm, vBGm, vMGm;
  uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.u) + hcIdx * C * d + sub * halfC * d, halfC * d);
  wBGm.SetGlobalBuffer(wBPtr + sub * halfC * d, halfC * d);
  wMGm.SetGlobalBuffer(wMPtr + sub * halfC * d, halfC * d);
  vBGm.SetGlobalBuffer(vBPtr + sub * halfC * d, halfC * d);
  vMGm.SetGlobalBuffer(vMPtr + sub * halfC * d, halfC * d);
  DataCopy(t1, uGm, halfC * d);
  DataCopy(t2, wBGm, halfC * d);
  PipeBarrier<PIPE_ALL>();
  Sub(t1, t1, t2, halfC * d);
  PipeBarrier<PIPE_ALL>();
  (void)wMGm;
  (void)vMGm;
  DataCopy(vBGm, t1, halfC * d);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(2);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);
  GlobalTensor<float> egGm, dBGm, dMGm;
  egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hcIdx * d + sub * halfD, halfD);
  dBGm.SetGlobalBuffer(dBPtr + sub * halfD * d, halfD * d);
  dMGm.SetGlobalBuffer(dMPtr + sub * halfD * d, halfD * d);
  DataCopy(expG, egGm, halfD);
  DataCopy(t1, dBGm, halfD * d);
  PipeBarrier<PIPE_ALL>();
  Brcb(expGBrcb, expG, 8, {1, 8});
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams mulS{1, 1, 0, 16, 16, 1};
  Mul(bUb, bUb, expGBrcb, 64, 64, mulS);
  Mul(bUb[64], bUb[64], expGBrcb, 64, 64, mulS);
  PipeBarrier<PIPE_V>();
  Add(bUb, bUb, t1, halfD * d);
  PipeBarrier<PIPE_ALL>();

  DataCopy(t1, dMGm, halfD * d);
  PipeBarrier<PIPE_ALL>();
  Mul(mUb, mUb, expGBrcb, 64, 64, mulS);
  Mul(mUb[64], mUb[64], expGBrcb, 64, 64, mulS);
  PipeBarrier<PIPE_V>();
  Sub(mUb, mUb, t1, halfD * d);
  PipeBarrier<PIPE_V>();

  if (hasNext) {
    PipeBarrier<PIPE_ALL>();
    DataCopy(bBfGm, bUb, halfD * d);
    DataCopy(mBfGm, mUb, halfD * d);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
  }
}

__aicore__ inline void ExecuteInterSummaryAiv(uint32_t h, GM_ADDR *inputList,
                                              const HyperMegaKdaLaunchTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t wid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreTile = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t halfD = d >> 1;
    const uint32_t NT = t->numChunks;
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);

    GM_ADDR scBase = inputList[IDX_WORKSPACE] + t->wsFwdHScratchOff + coreTile * t->wsFwdHScratchStride;
    __gm__ float *wBPtr = reinterpret_cast<__gm__ float *>(scBase);
    __gm__ float *dBPtr = reinterpret_cast<__gm__ float *>(scBase + C * d * 4ULL);
    __gm__ float *wMPtr = reinterpret_cast<__gm__ float *>(scBase + (C * d + d * d) * 4ULL);
    __gm__ float *dMPtr = reinterpret_cast<__gm__ float *>(scBase + (2ULL * C * d + d * d) * 4ULL);
    __gm__ float *vBPtr = reinterpret_cast<__gm__ float *>(scBase + (2ULL * C * d + 2ULL * d * d) * 4ULL);
    __gm__ float *vMPtr = vBPtr + C * d;
    __gm__ float *bBfPtr = vMPtr + C * d;
    __gm__ float *mBfPtr = bBfPtr + d * d;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uB = 0;
    const uint32_t uM = uB + halfD * d * 4;
    const uint32_t uT1 = uM + halfD * d * 4;
    const uint32_t uT2 = uT1 + halfD * d * 4;
    const uint32_t uExpG = uT2 + halfC * d * 4;
    const uint32_t uExpGBrcb = uExpG + halfD * 4;
    pipe.InitBuffer(buf, uExpGBrcb + halfD * 8 * 4);

    LocalTensor<float> bUb = buf.GetWithOffset<float>(halfD * d, uB);
    LocalTensor<float> mUb = buf.GetWithOffset<float>(halfD * d, uM);
    LocalTensor<float> t1 = buf.GetWithOffset<float>(halfD * d, uT1);
    LocalTensor<float> t2 = buf.GetWithOffset<float>(halfC * d, uT2);
    LocalTensor<float> expG = buf.GetWithOffset<float>(halfD, uExpG);
    LocalTensor<float> expGBrcb = buf.GetWithOffset<float>(halfD * 8, uExpGBrcb);

    Duplicate(bUb, 0.0f, halfD * d);
    Duplicate(mUb, 0.0f, halfD * d);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0; r < halfD; ++r) {
      mUb.SetValue(r * d + (sub * halfD + r), 1.0f);
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<float> bBfGm, mBfGm;
    bBfGm.SetGlobalBuffer(bBfPtr + sub * halfD * d, halfD * d);
    mBfGm.SetGlobalBuffer(mBfPtr + sub * halfD * d, halfD * d);
    DataCopy(bBfGm, bUb, halfD * d);
    DataCopy(mBfGm, mUb, halfD * d);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);

    for (uint32_t c = 0; c < NT; ++c) {
      RunInterSummaryChunkAiv(static_cast<uint64_t>(h) * NT + c, sub, d, C, c + 1U < NT,
                              fwdBases, wBPtr, dBPtr, wMPtr, dMPtr, vBPtr, vMPtr,
                              bBfGm, mBfGm, bUb, mUb, t1, t2, expG, expGBrcb);
    }

    StoreInterSummaryFinalAiv(h, sub, inputList, t, bUb, mUb);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
    pipe.Destroy();
  }
}

__aicore__ inline void RunInterSummaryHalfSlotAic(
    uint32_t hHalf, uint32_t d, uint32_t C, uint32_t NT, uint32_t dv, KdaRawCubePipe &cube, LocalTensor<float> &l1W,
    LocalTensor<float> &l1B, LocalTensor<float> &l1M, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, GlobalTensor<float> &wBGm1, const KdaFwdBases &fwdBases, uint32_t c,
    GlobalTensor<float> &wMGm1, GlobalTensor<float> &dBGm1, GlobalTensor<float> &dMGm1, GlobalTensor<float> &vBGm1,
    GlobalTensor<float> &bFpGm1, GlobalTensor<float> &mFpGm1) {
  const uint64_t hc1 = static_cast<uint64_t>(hHalf) * NT + c;
  GlobalTensor<float> wGm, kgGm;
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hc1 * C * d, C * d);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hc1 * C * d, C * d);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1B, bFpGm1, d, dv, dv, d);
  cube.CopyGmToL1NzFp32(l1M, mFpGm1, d, dv, dv, d);
  cube.WaitMte2ToMte1();

  cube.LoadL0A_NoT_Fp32(A, l1W, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1B, d, dv, d, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, dv, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wBGm1, C0, 64, dv, dv);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(5);

  cube.LoadL0B_NoT_Fp32(B, l1M, d, dv, d, dv);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, dv, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wMGm1, C0, 64, dv, dv);
  PipeBarrier<PIPE_ALL>();

  cube.CopyGmToL1NzFp32(l1W, kgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1M, wMGm1, 64, dv, dv, 64);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_Trans_Fp32(A, l1W, d, 64, 64, d);
  cube.LoadL0B_NoT_Fp32(B, l1M, 64, dv, 64, dv);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, dv, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dMGm1, C0, d, dv, dv);
  cube.WaitFixToM();

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(6);
  cube.CopyGmToL1NzFp32(l1B, vBGm1, 64, dv, dv, 64);
  cube.WaitMte2ToMte1();
  cube.LoadL0B_NoT_Fp32(B, l1B, 64, dv, 64, dv);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, d, dv, 64, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dBGm1, C0, d, dv, dv);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(7);
}

template <bool HalfOnly = false>
__aicore__ inline void RunInterSummaryFullHalfAic(uint32_t core, uint32_t hFull,
                                                  uint32_t hHalf, uint32_t halfIdx,
                                                  GM_ADDR *inputList,
                                                  const HyperMegaKdaLaunchTilingData *t,
                                                  GM_ADDR scratchPair) {
  if ASCEND_IS_AIC {
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t NT = t->numChunks;
    const uint32_t dv = 64U;
    (void)core;
    (void)halfIdx;

    // Slot 0 (full, 384 KB) at scratchPair + 0; Slot 1 (half, <160 KB) at scratchPair + 384 KB
    GM_ADDR sc0 = scratchPair;
    GM_ADDR sc1 = scratchPair + 384ULL * 1024ULL;

    __gm__ float *wB0 = reinterpret_cast<__gm__ float *>(sc0);
    __gm__ float *dB0 = reinterpret_cast<__gm__ float *>(sc0 + C * d * 4ULL);
    __gm__ float *wM0 = reinterpret_cast<__gm__ float *>(sc0 + (C * d + d * d) * 4ULL);
    __gm__ float *dM0 = reinterpret_cast<__gm__ float *>(sc0 + (2ULL * C * d + d * d) * 4ULL);
    __gm__ float *vB0 = reinterpret_cast<__gm__ float *>(sc0 + (2ULL * C * d + 2ULL * d * d) * 4ULL);
    __gm__ float *bF0 = vB0 + C * d;
    __gm__ float *mF0 = bF0 + d * d;

    __gm__ float *wB1 = reinterpret_cast<__gm__ float *>(sc1);
    __gm__ float *dB1 = reinterpret_cast<__gm__ float *>(sc1 + C * dv * 4ULL);
    __gm__ float *wM1 = reinterpret_cast<__gm__ float *>(sc1 + (C * dv + d * dv) * 4ULL);
    __gm__ float *dM1 = reinterpret_cast<__gm__ float *>(sc1 + (2ULL * C * dv + d * dv) * 4ULL);
    __gm__ float *vB1 = reinterpret_cast<__gm__ float *>(sc1 + (2ULL * C * dv + 2ULL * d * dv) * 4ULL);
    __gm__ float *bF1 = vB1 + C * dv;
    __gm__ float *mF1 = bF1 + d * dv;

    KdaRawCubePipe cube;
    cube.Init(160 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    auto l1W = cube.L1AtFp32(0);
    auto l1B = cube.L1AtFp32(32 * 1024);
    auto l1M = cube.L1AtFp32(96 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    GlobalTensor<float> wBGm0, wMGm0, dBGm0, dMGm0, vBGm0, bFpGm0, mFpGm0;
    wBGm0.SetGlobalBuffer(wB0, C * d); wMGm0.SetGlobalBuffer(wM0, C * d);
    dBGm0.SetGlobalBuffer(dB0, d * d); dMGm0.SetGlobalBuffer(dM0, d * d);
    vBGm0.SetGlobalBuffer(vB0, C * d); bFpGm0.SetGlobalBuffer(bF0, d * d); mFpGm0.SetGlobalBuffer(mF0, d * d);

    GlobalTensor<float> wBGm1, wMGm1, dBGm1, dMGm1, vBGm1, bFpGm1, mFpGm1;
    wBGm1.SetGlobalBuffer(wB1, C * dv); wMGm1.SetGlobalBuffer(wM1, C * dv);
    dBGm1.SetGlobalBuffer(dB1, d * dv); dMGm1.SetGlobalBuffer(dM1, d * dv);
    vBGm1.SetGlobalBuffer(vB1, C * dv); bFpGm1.SetGlobalBuffer(bF1, d * dv); mFpGm1.SetGlobalBuffer(mF1, d * dv);

    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);
    for (uint32_t c = 0; c < NT; ++c) {
      // --- Slot 0: full head (flags 0,1,2,3) ---
      if constexpr (!HalfOnly) {
        const uint64_t hc0 = static_cast<uint64_t>(hFull) * NT + c;
        GlobalTensor<float> wGm, kgGm;
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.w) + hc0 * C * d, C * d);
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.kg) + hc0 * C * d, C * d);
        RunInterSummaryStepAic(cube, l1W, l1B, l1M, A, B, C0, wGm, kgGm, bFpGm0, mFpGm0,
                               wBGm0, wMGm0, vBGm0, vBGm0, dBGm0, dMGm0, d);
      }
      // --- Slot 1: half head dv=64 (flags 4,5,6,7) ---
      {
        RunInterSummaryHalfSlotAic(hHalf, d, C, NT, dv, cube, l1W, l1B, l1M, A, B, C0, wBGm1, fwdBases, c, wMGm1, dBGm1,
            dMGm1, vBGm1, bFpGm1, mFpGm1);

      }
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    cube.Destroy();
  }
}

__aicore__ inline void InitInterSummaryFullSlotAiv(
    uint32_t sub, uint32_t d, uint32_t halfD, uint32_t fullState, __gm__ float *bF0, __gm__ float *mF0,
    LocalTensor<float> &bUb0, LocalTensor<float> &mUb0, GlobalTensor<float> &bBfGm0, GlobalTensor<float> &mBfGm0) {
  Duplicate(bUb0, 0.0f, fullState);
  Duplicate(mUb0, 0.0f, fullState);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t r = 0; r < halfD; ++r) {
    mUb0.SetValue(r * d + (sub * halfD + r), 1.0f);
  }
  PipeBarrier<PIPE_ALL>();
  bBfGm0.SetGlobalBuffer(bF0 + sub * fullState, fullState);
  mBfGm0.SetGlobalBuffer(mF0 + sub * fullState, fullState);
  DataCopy(bBfGm0, bUb0, fullState);
  DataCopy(mBfGm0, mUb0, fullState);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
}

__aicore__ inline void RunInterSummaryHalfSlotAiv(
    uint32_t hHalf, uint32_t sub, uint32_t d, uint32_t C, uint32_t halfC, uint32_t halfD, uint32_t colOff,
    uint32_t halfState, uint32_t halfTile1, uint32_t NT, const KdaFwdBases &fwdBases, __gm__ float *wB1,
    __gm__ float *dB1, __gm__ float *dM1, __gm__ float *vB1, LocalTensor<float> &bUb1, LocalTensor<float> &mUb1,
    LocalTensor<float> &t1, LocalTensor<float> &t2, LocalTensor<float> &expG, LocalTensor<float> &expGBrcb,
    GlobalTensor<float> &bBfGm1, const DataCopyParams &cpU2Ub, const BinaryRepeatParams &mulHalf, uint32_t c,
    GlobalTensor<float> &mBfGm1) {
  // --- Slot 1 (half, flags 5,6,7 -> 4) ---
  const uint64_t hc1 = static_cast<uint64_t>(hHalf) * NT + c;
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(5);
  GlobalTensor<float> uGm1, wBGm1, vBGm1;
  uGm1.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(fwdBases.u) + (hc1 * C + sub * halfC) * d + colOff, halfC * d);
  wBGm1.SetGlobalBuffer(wB1 + sub * halfTile1, halfTile1);
  vBGm1.SetGlobalBuffer(vB1 + sub * halfTile1, halfTile1);
  DataCopy(t1, uGm1, cpU2Ub);
  DataCopy(t2, wBGm1, halfTile1);
  PipeBarrier<PIPE_ALL>();
  Sub(t1, t1, t2, halfTile1);
  PipeBarrier<PIPE_ALL>();
  DataCopy(vBGm1, t1, halfTile1);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(6);

  CrossCoreWaitFlag<0x2, PIPE_MTE2>(7);
  GlobalTensor<float> egGm1, dBGm1, dMGm1;
  egGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fwdBases.expGLast) + hc1 * d + sub * halfD, halfD);
  dBGm1.SetGlobalBuffer(dB1 + sub * halfState, halfState);
  dMGm1.SetGlobalBuffer(dM1 + sub * halfState, halfState);
  DataCopy(expG, egGm1, halfD);
  DataCopy(t1, dBGm1, halfState);
  DataCopy(t2, dMGm1, halfState);
  PipeBarrier<PIPE_ALL>();
  Brcb(expGBrcb, expG, 8, {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(bUb1, bUb1, expGBrcb, 64, 64, mulHalf);
  Mul(mUb1, mUb1, expGBrcb, 64, 64, mulHalf);
  PipeBarrier<PIPE_V>();
  Add(bUb1, bUb1, t1, halfState);
  Sub(mUb1, mUb1, t2, halfState);
  PipeBarrier<PIPE_ALL>();

  if (c + 1U < NT) {
    DataCopy(bBfGm1, bUb1, halfState);
    DataCopy(mBfGm1, mUb1, halfState);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
  }
}

template <bool HalfOnly>
__aicore__ inline void StoreInterSummarySlotsAiv(
    uint32_t hFull, uint32_t hHalf, GM_ADDR *inputList, const HyperMegaKdaLaunchTilingData *t, uint32_t sub,
    uint32_t d, uint32_t C, uint32_t halfD, uint32_t colOff, uint32_t fullState, LocalTensor<float> &bUb0,
    LocalTensor<float> &mUb0, LocalTensor<float> &bUb1, LocalTensor<float> &mUb1, const DataCopyParams &cpUb2Gm) {
  // Store final states for Slot 0 (full) + Slot 1 (half) + direct aRankOff for both!
  if constexpr (!HalfOnly) {
    StoreInterSummaryFinalAiv(hFull, sub, inputList, t, bUb0, mUb0);
    if (t->saveForBwd != 0U) {
      const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, d, C);
      GlobalTensor<float> dstA0;
      dstA0.SetGlobalBuffer(
          reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.aRankOff) +
              (static_cast<uint64_t>(hFull) * d + sub * halfD) * d,
          fullState);
      DataCopy(dstA0, mUb0, fullState);
    }
  }
  const uint32_t g1 = hHalf / t->headsPerGroup;
  const uint32_t hInG1 = hHalf % t->headsPerGroup;
  const uint64_t groupOff1 = g1 * 2ULL * t->sendScanGroupHalfBytes;
  const uint64_t headElemOff1 = static_cast<uint64_t>(hInG1) * d * d + sub * halfD * d + colOff;
  GM_ADDR ws = inputList[IDX_WORKSPACE];
  GM_ADDR sb = inputList[IDX_SEND_BUF];
  GlobalTensor<float> selfBGm1, selfMGm1, sendBGm1, sendMGm1;
  selfBGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff1) + headElemOff1,
                           halfD * d);
  selfMGm1.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff1 + t->sendScanGroupHalfBytes) + headElemOff1,
      halfD * d);
  sendBGm1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sb + t->sendScanOff + groupOff1) + headElemOff1,
                           halfD * d);
  sendMGm1.SetGlobalBuffer(
      reinterpret_cast<__gm__ float *>(sb + t->sendScanOff + groupOff1 + t->sendScanGroupHalfBytes) + headElemOff1,
      halfD * d);
  PipeBarrier<PIPE_ALL>();
  DataCopy(selfBGm1, bUb1, cpUb2Gm);
  DataCopy(selfMGm1, mUb1, cpUb2Gm);
  DataCopy(sendBGm1, bUb1, cpUb2Gm);
  DataCopy(sendMGm1, mUb1, cpUb2Gm);
  if (t->saveForBwd != 0U) {
    const auto cacheL = MegaKdaCache::ComputeLayout(t->seqLocal, t->numHeads, d, C);
    GlobalTensor<float> dstA1;
    dstA1.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(inputList[IDX_BWD_CACHE] + cacheL.aRankOff) +
            (static_cast<uint64_t>(hHalf) * d + sub * halfD) * d + colOff,
        halfD * d);
    DataCopy(dstA1, mUb1, cpUb2Gm);
  }
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
}

template <bool HalfOnly = false>
__aicore__ inline void RunInterSummaryFullHalfAiv(uint32_t wid, uint32_t hFull,
                                                  uint32_t hHalf, uint32_t halfIdx,
                                                  GM_ADDR *inputList,
                                                  const HyperMegaKdaLaunchTilingData *t,
                                                  GM_ADDR scratchPair) {
  if ASCEND_IS_AIV {
    const uint32_t sub = wid & 1U;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t halfC = C >> 1;
    const uint32_t halfD = d >> 1;
    const uint32_t dv = 64U;
    const uint32_t colOff = halfIdx * dv;
    const uint32_t fullState = halfD * d;    // 8192 floats (32 KB)
    const uint32_t halfState = halfD * dv;   // 4096 floats (16 KB)
    const uint32_t halfTile1 = halfC * dv;   // 2048 floats (8 KB)
    const uint32_t NT = t->numChunks;
    const KdaFwdBases fwdBases = ResolveKdaFwdBases(inputList, t);

    GM_ADDR sc0 = scratchPair;
    GM_ADDR sc1 = scratchPair + 384ULL * 1024ULL;
    __gm__ float *wB0 = reinterpret_cast<__gm__ float *>(sc0);
    __gm__ float *dB0 = reinterpret_cast<__gm__ float *>(sc0 + C * d * 4ULL);
    __gm__ float *wM0 = reinterpret_cast<__gm__ float *>(sc0 + (C * d + d * d) * 4ULL);
    __gm__ float *dM0 = reinterpret_cast<__gm__ float *>(sc0 + (2ULL * C * d + d * d) * 4ULL);
    __gm__ float *vB0 = reinterpret_cast<__gm__ float *>(sc0 + (2ULL * C * d + 2ULL * d * d) * 4ULL);
    __gm__ float *bF0 = vB0 + C * d;
    __gm__ float *mF0 = bF0 + d * d;

    __gm__ float *wB1 = reinterpret_cast<__gm__ float *>(sc1);
    __gm__ float *dB1 = reinterpret_cast<__gm__ float *>(sc1 + C * dv * 4ULL);
    __gm__ float *wM1 = reinterpret_cast<__gm__ float *>(sc1 + (C * dv + d * dv) * 4ULL);
    __gm__ float *dM1 = reinterpret_cast<__gm__ float *>(sc1 + (2ULL * C * dv + d * dv) * 4ULL);
    __gm__ float *vB1 = reinterpret_cast<__gm__ float *>(sc1 + (2ULL * C * dv + 2ULL * d * dv) * 4ULL);
    __gm__ float *bF1 = vB1 + C * dv;
    __gm__ float *mF1 = bF1 + d * dv;
    (void)wM1;

    // Total UB = 32 + 32 + 16 + 16 + 32 + 16 + 0.25 + 2 = 146.25 KB (< 192 KB)
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const uint32_t uB0 = 0U;
    const uint32_t uM0 = uB0 + fullState * 4U;
    const uint32_t uB1 = uM0 + fullState * 4U;
    const uint32_t uM1 = uB1 + halfState * 4U;
    const uint32_t uT1 = uM1 + halfState * 4U;
    const uint32_t uT2 = uT1 + fullState * 4U;
    const uint32_t uExpG = uT2 + halfState * 4U;
    const uint32_t uExpGBrcb = uExpG + halfD * 4U;
    pipe.InitBuffer(buf, uExpGBrcb + halfD * 8U * 4U + 64U);

    auto bUb0 = buf.GetWithOffset<float>(fullState, uB0);
    auto mUb0 = buf.GetWithOffset<float>(fullState, uM0);
    auto bUb1 = buf.GetWithOffset<float>(halfState, uB1);
    auto mUb1 = buf.GetWithOffset<float>(halfState, uM1);
    auto t1 = buf.GetWithOffset<float>(fullState, uT1);
    auto t2 = buf.GetWithOffset<float>(halfState, uT2);
    auto expG = buf.GetWithOffset<float>(halfD, uExpG);
    auto expGBrcb = buf.GetWithOffset<float>(halfD * 8U, uExpGBrcb);

    GlobalTensor<float> bBfGm0, mBfGm0;
    // Init Slot 0 (full) -> flag 0
    if constexpr (!HalfOnly) {
      InitInterSummaryFullSlotAiv(sub, d, halfD, fullState, bF0, mF0, bUb0, mUb0, bBfGm0, mBfGm0);

    }

    // Init Slot 1 (half) -> flag 4
    Duplicate(bUb1, 0.0f, halfState);
    Duplicate(mUb1, 0.0f, halfState);
    PipeBarrier<PIPE_ALL>();
    if (sub == halfIdx) {
      for (uint32_t r = 0; r < halfD; ++r) {
        mUb1.SetValue(r * dv + r, 1.0f);
      }
      PipeBarrier<PIPE_ALL>();
    }
    GlobalTensor<float> bBfGm1, mBfGm1;
    bBfGm1.SetGlobalBuffer(bF1 + sub * halfState, halfState);
    mBfGm1.SetGlobalBuffer(mF1 + sub * halfState, halfState);
    DataCopy(bBfGm1, bUb1, halfState);
    DataCopy(mBfGm1, mUb1, halfState);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(4);

    const DataCopyParams cpU2Ub{static_cast<uint16_t>(halfC), 8, 8, 0};
    const DataCopyParams cpUb2Gm{static_cast<uint16_t>(halfD), 8, 0, 8};
    const BinaryRepeatParams mulHalf{1, 1, 0, 8, 8, 1};

    for (uint32_t c = 0; c < NT; ++c) {
      // --- Slot 0 (full, flags 1,2,3 -> 0) ---
      if constexpr (!HalfOnly) {
        RunInterSummaryChunkAiv(static_cast<uint64_t>(hFull) * NT + c, sub, d, C, c + 1U < NT,
                                fwdBases, wB0, dB0, wM0, dM0, vB0, vB0,
                                bBfGm0, mBfGm0, bUb0, mUb0, t1, t2, expG, expGBrcb);
        PipeBarrier<PIPE_ALL>();
      }

      RunInterSummaryHalfSlotAiv(hHalf, sub, d, C, halfC, halfD, colOff, halfState, halfTile1, NT, fwdBases, wB1, dB1,
          dM1, vB1, bUb1, mUb1, t1, t2, expG, expGBrcb, bBfGm1, cpU2Ub, mulHalf, c, mBfGm1);

    }

    StoreInterSummarySlotsAiv<HalfOnly>(hFull, hHalf, inputList, t, sub, d, C, halfD, colOff, fullState, bUb0, mUb0, bUb1, mUb1,
        cpUb2Gm);

    pipe.Destroy();
  }
}

__aicore__ inline uint32_t CountScanMergeMatmuls(uint32_t opKind, uint32_t roundK,
                                                 const HyperMegaKdaLaunchTilingData *t,
                                                 bool zeroTransition) {
  if (opKind == 0U) {
    return (!zeroTransition && t->cpRank > 1U) ? (t->cpRank - 1U) : 0U;
  }
  const uint32_t stride = 1U << roundK;
  const uint32_t src = t->cpRank - stride;
  const bool msgHasM = (src >= stride);
  uint32_t count = 0U;
  if (roundK > 0U) {
    count += msgHasM ? 2U : 1U;
  }
  const uint32_t nextStride = stride << 1;
  const bool needIncl = (t->cpRank < t->cpSize - 1U) && (t->cpRank + nextStride < t->cpSize);
  if (needIncl) {
    count += (t->cpRank >= nextStride) ? 2U : 1U;
  }
  return count;
}

__aicore__ inline void ExecuteScanMergeAic(uint32_t h, uint32_t opKind, uint32_t roundK,
                                           GM_ADDR *inputList,
                                           const HyperMegaKdaLaunchTilingData *t,
                                           bool zeroTransition = false) {
  if ASCEND_IS_AIC {
    const uint32_t d = t->headDim;
    const uint32_t numMatmuls = CountScanMergeMatmuls(opKind, roundK, t, zeroTransition);
    if (numMatmuls == 0U) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6);
      return;
    }

    GM_ADDR tmpBase = inputList[IDX_WORKSPACE] + t->wsScanTmpOff +
                      static_cast<uint64_t>(h) * 3ULL * d * d * 4ULL;
    GlobalTensor<float> outGm, lhsGm, rhsGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase), d * d);
    lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase + d * d * 4ULL), d * d);
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase + 2ULL * d * d * 4ULL), d * d);

    KdaRawCubePipe cube;
    cube.Init(128 * 1024, 64 * 1024, 64 * 1024, 64 * 1024);
    auto l1A = cube.L1AtFp32(0);
    auto l1B = cube.L1AtFp32(64 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();

    for (uint32_t m = 0; m < numMatmuls; ++m) {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(4);
      cube.CopyGmToL1NzFp32(l1A, lhsGm, d, d, d, d);
      cube.CopyGmToL1NzFp32(l1B, rhsGm, d, d, d, d);
      cube.WaitMte2ToMte1();
      cube.LoadL0A_NoT_Fp32(A, l1A, d, d, d);
      cube.LoadL0B_NoT_Fp32(B, l1B, d, d, d, d);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C0, A, B, d, d, d, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(outGm, C0, d, d, d);
      cube.WaitFixToM();
      CrossCoreSetFlag<0x2, PIPE_FIX>(5);
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(6);
    cube.Destroy();
  }
}

__aicore__ inline void RunScanCubeMulAiv(LocalTensor<float> &fA,
                                         GlobalTensor<float> &lhsGm, GlobalTensor<float> &rhsGm,
                                         GlobalTensor<float> &tmpOutGm, GlobalTensor<float> &srcLhsGm,
                                         GlobalTensor<float> &srcRhsGm, uint32_t elems) {
  DataCopy(fA, srcLhsGm, elems);
  PipeBarrier<PIPE_ALL>();
  DataCopy(lhsGm, fA, elems);
  PipeBarrier<PIPE_ALL>();
  DataCopy(fA, srcRhsGm, elems);
  PipeBarrier<PIPE_ALL>();
  DataCopy(rhsGm, fA, elems);
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(5);
  DataCopy(fA, tmpOutGm, elems);
  PipeBarrier<PIPE_ALL>();
}

struct ScanMergeBuffers {
  LocalTensor<float> fA;
  LocalTensor<float> fB;
  GlobalTensor<float> tmpOutGm;
  GlobalTensor<float> lhsGm;
  GlobalTensor<float> rhsGm;
  GlobalTensor<float> exclBGm;
  GlobalTensor<float> exclMGm;
  GlobalTensor<float> selfBGm;
  GlobalTensor<float> selfMGm;
};

__aicore__ inline void RunAllGatherScanReduceAiv(uint32_t h, GM_ADDR *inputList,
                                                 const HyperMegaKdaLaunchTilingData *t,
                                                 uint64_t groupOff, uint64_t mOffBytes,
                                                 uint64_t hOff, uint32_t elems,
                                                 uint32_t stripes, int32_t generation,
                                                 bool zeroTransition, ScanMergeBuffers &b) {
  const uint32_t first = zeroTransition ? t->cpRank - 1U : 0U;
  const bool waitHere = h < t->numCubeCores && stripes != 0U;
  if (waitHere) {
    MegaKdaStateStripe::WaitProducer(inputList[IDX_EVENT], first, t->cpSize, stripes, generation, 0, 1);
  }
  GM_ADDR recv0 = inputList[IDX_RECV_BUF] + t->recvScanOff + first * t->sendScanSlotBytes + groupOff;
  GlobalTensor<float> r0Gm;
  r0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(recv0) + hOff, elems);
  DataCopy(b.fA, r0Gm, elems);
  PipeBarrier<PIPE_ALL>();
  DataCopy(b.exclBGm, b.fA, elems);
  PipeBarrier<PIPE_ALL>();

  for (uint32_t src = first + 1U; src < t->cpRank; ++src) {
    if (waitHere) {
      MegaKdaStateStripe::WaitProducer(inputList[IDX_EVENT], src, t->cpSize, stripes, generation, 0, 1);
    }
    GM_ADDR rSlot = inputList[IDX_RECV_BUF] + t->recvScanOff + src * t->sendScanSlotBytes + groupOff;
    GlobalTensor<float> rBGm, rMGm;
    rBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rSlot) + hOff, elems);
    rMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rSlot + mOffBytes) + hOff, elems);
    RunScanCubeMulAiv(b.fA, b.lhsGm, b.rhsGm, b.tmpOutGm, rMGm, b.exclBGm, elems);
    DataCopy(b.fB, rBGm, elems);
    PipeBarrier<PIPE_ALL>();
    Add(b.fA, b.fA, b.fB, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(b.exclBGm, b.fA, elems);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunPrefixRoundScanMergeAiv(uint32_t roundK, GM_ADDR *inputList,
                                                  const HyperMegaKdaLaunchTilingData *t,
                                                  uint64_t groupOff, uint64_t mOffBytes,
                                                  uint64_t hOff, uint32_t elems,
                                                  ScanMergeBuffers &b) {
  const uint32_t stride = 1U << roundK;
  const uint32_t src = t->cpRank - stride;
  const bool msgHasM = (src >= stride);
  GM_ADDR msgSlot = inputList[IDX_RECV_BUF] + t->recvScanOff + roundK * t->sendScanSlotBytes + groupOff;
  GlobalTensor<float> msgBGm, msgMGm;
  msgBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(msgSlot) + hOff, elems);
  msgMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(msgSlot + mOffBytes) + hOff, elems);

  if (roundK == 0U) {
    DataCopy(b.fA, msgBGm, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(b.exclBGm, b.fA, elems);
    if (msgHasM) {
      DataCopy(b.fB, msgMGm, elems);
      PipeBarrier<PIPE_ALL>();
      DataCopy(b.exclMGm, b.fB, elems);
    }
    PipeBarrier<PIPE_ALL>();
  } else {
    RunScanCubeMulAiv(b.fA, b.lhsGm, b.rhsGm, b.tmpOutGm, b.exclMGm, msgBGm, elems);
    DataCopy(b.fB, b.exclBGm, elems);
    PipeBarrier<PIPE_ALL>();
    Add(b.fA, b.fA, b.fB, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(b.exclBGm, b.fA, elems);
    PipeBarrier<PIPE_ALL>();
    if (msgHasM) {
      RunScanCubeMulAiv(b.fA, b.lhsGm, b.rhsGm, b.tmpOutGm, b.exclMGm, msgMGm, elems);
      DataCopy(b.exclMGm, b.fA, elems);
      PipeBarrier<PIPE_ALL>();
    }
  }

  const uint32_t nextStride = stride << 1;
  const bool needIncl = (t->cpRank < t->cpSize - 1U) && (t->cpRank + nextStride < t->cpSize);
  if (needIncl) {
    const uint32_t nextPingPong = (roundK + 1U) & 1U;
    GM_ADDR sendSlot = inputList[IDX_SEND_BUF] + t->sendScanOff + nextPingPong * t->sendScanSlotBytes + groupOff;
    GlobalTensor<float> sendBGm, sendMGm;
    sendBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sendSlot) + hOff, elems);
    sendMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sendSlot + mOffBytes) + hOff, elems);
    RunScanCubeMulAiv(b.fA, b.lhsGm, b.rhsGm, b.tmpOutGm, b.selfMGm, b.exclBGm, elems);
    DataCopy(b.fB, b.selfBGm, elems);
    PipeBarrier<PIPE_ALL>();
    Add(b.fA, b.fA, b.fB, elems);
    PipeBarrier<PIPE_ALL>();
    DataCopy(sendBGm, b.fA, elems);
    PipeBarrier<PIPE_ALL>();
    if (t->cpRank >= nextStride) {
      RunScanCubeMulAiv(b.fA, b.lhsGm, b.rhsGm, b.tmpOutGm, b.selfMGm, b.exclMGm, elems);
      DataCopy(sendMGm, b.fA, elems);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void ExecuteScanMergeAiv(uint32_t h, uint32_t opKind, uint32_t roundK,
                                           GM_ADDR *inputList,
                                           const HyperMegaKdaLaunchTilingData *t,
                                           uint32_t stripes = 0U, int32_t generation = 0,
                                           bool zeroTransition = false) {
  if ASCEND_IS_AIV {
    const uint32_t wid = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t sub = wid & 1U;
    const uint32_t d = t->headDim;
    const uint32_t halfD = d >> 1;
    const uint32_t elems = halfD * d;
    const uint32_t g = h / t->headsPerGroup;
    const uint32_t hInG = h % t->headsPerGroup;
    const uint64_t groupOff = g * 2ULL * t->sendScanGroupHalfBytes;
    const uint64_t mOffBytes = t->sendScanGroupHalfBytes;
    const uint64_t hOff = static_cast<uint64_t>(hInG) * d * d + sub * elems;
    GM_ADDR ws = inputList[IDX_WORKSPACE];

    GM_ADDR tmpBase = ws + t->wsScanTmpOff + static_cast<uint64_t>(h) * 3ULL * d * d * 4ULL;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2U * elems * sizeof(float));

    ScanMergeBuffers b{};
    b.fA = buf.GetWithOffset<float>(elems, 0);
    b.fB = buf.GetWithOffset<float>(elems, elems * sizeof(float));
    b.tmpOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase) + sub * elems, elems);
    b.lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase + d * d * 4ULL) + sub * elems, elems);
    b.rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tmpBase + 2ULL * d * d * 4ULL) + sub * elems, elems);
    b.exclBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanExclOff + groupOff) + hOff, elems);
    b.exclMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanExclOff + groupOff + mOffBytes) + hOff,
                              elems);
    b.selfBGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff) + hOff, elems);
    b.selfMGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsScanSelfOff + groupOff + mOffBytes) + hOff,
                              elems);

    if (opKind == 0U) {
      RunAllGatherScanReduceAiv(h, inputList, t, groupOff, mOffBytes, hOff, elems,
                                stripes, generation, zeroTransition, b);
    } else {
      RunPrefixRoundScanMergeAiv(roundK, inputList, t, groupOff, mOffBytes, hOff, elems, b);
    }
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(6);
    pipe.Destroy();
  }
}

}  // namespace MulticoreKda

#endif  // HYPER_MULTICORE_OPS_HYPER_MEGA_KDA_OP_KERNEL_KDA_CP_PRIMITIVES_H_

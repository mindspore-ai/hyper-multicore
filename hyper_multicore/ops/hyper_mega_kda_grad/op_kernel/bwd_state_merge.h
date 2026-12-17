// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_STATE_MERGE_H
#define HYPER_MEGA_KDA_BWD_STATE_MERGE_H

#include "bwd_common.h"

namespace MulticoreKdaBwd {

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
                                          GM_ADDR lhsBase, GM_ADDR rhsBase, GM_ADDR addBase, GM_ADDR dstBase,
                                              uint32_t singleHead = 0xFFFFFFFFU) {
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

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_STATE_MERGE_H

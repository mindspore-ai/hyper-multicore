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

// Raw BF16/FP32 Cube primitives (CopyNz + LoadData + Mmad + Fixpipe)
// for ascend910b and ascend910_93 (arch22 / dav-2201).
#ifndef HYPER_MEGA_KDA_CUBE_RAW_H
#define HYPER_MEGA_KDA_CUBE_RAW_H

#include "kernel_operator.h"

namespace MulticoreKda {

using namespace AscendC;  // NOLINT(build/namespaces)

struct KdaRawCubePipe {
  TPipe pipe;
  TBuf<TPosition::A1> l1;
  TBuf<TPosition::A2> l0a;
  TBuf<TPosition::B2> l0b;
  TBuf<TPosition::CO1> l0c;
  TEventID evMte2Mte1;
  TEventID evMte1M;
  TEventID evMMte1;
  TEventID evMFix;
  TEventID evFixM;
  TEventID evMte1Mte2;

  __aicore__ inline void Init(uint32_t l1Bytes = 256 * 1024, uint32_t l0aBytes = 64 * 1024,
                              uint32_t l0bBytes = 64 * 1024, uint32_t l0cBytes = 128 * 1024,
                              bool useHf32 = false) {
    SetHF32Mode(useHf32);
    pipe.InitBuffer(l1, l1Bytes);
    pipe.InitBuffer(l0a, l0aBytes);
    pipe.InitBuffer(l0b, l0bBytes);
    pipe.InitBuffer(l0c, l0cBytes);
    evMte2Mte1 = pipe.AllocEventID<HardEvent::MTE2_MTE1>();
    evMte1M = pipe.AllocEventID<HardEvent::MTE1_M>();
    evMMte1 = pipe.AllocEventID<HardEvent::M_MTE1>();
    evMFix = pipe.AllocEventID<HardEvent::M_FIX>();
    evFixM = pipe.AllocEventID<HardEvent::FIX_M>();
    evMte1Mte2 = pipe.AllocEventID<HardEvent::MTE1_MTE2>();
  }

  __aicore__ inline void Destroy() {
    PipeBarrier<PIPE_ALL>();
    SetHF32Mode(false);
    pipe.Destroy();
  }

  __aicore__ inline LocalTensor<float> L0C() { return l0c.Get<float>(); }

  __aicore__ inline void WaitMte2ToMte1() {
    SetFlag<HardEvent::MTE2_MTE1>(evMte2Mte1);
    WaitFlag<HardEvent::MTE2_MTE1>(evMte2Mte1);
  }
  __aicore__ inline void WaitMte1ToM() {
    SetFlag<HardEvent::MTE1_M>(evMte1M);
    WaitFlag<HardEvent::MTE1_M>(evMte1M);
  }
  __aicore__ inline void WaitMToMte1() {
    SetFlag<HardEvent::M_MTE1>(evMMte1);
    WaitFlag<HardEvent::M_MTE1>(evMMte1);
  }
  __aicore__ inline void WaitMToFix() {
    SetFlag<HardEvent::M_FIX>(evMFix);
    WaitFlag<HardEvent::M_FIX>(evMFix);
  }
  __aicore__ inline void WaitFixToM() {
    SetFlag<HardEvent::FIX_M>(evFixM);
    WaitFlag<HardEvent::FIX_M>(evFixM);
  }
  __aicore__ inline void WaitMte1ToMte2() {
    SetFlag<HardEvent::MTE1_MTE2>(evMte1Mte2);
    WaitFlag<HardEvent::MTE1_MTE2>(evMte1Mte2);
  }

  // Fixpipe L0C (FP32) -> GM (FP32 row-major)
  __aicore__ inline void StoreFp32Gm(GlobalTensor<float> dstGm, LocalTensor<float> c,
                                     uint32_t M, uint32_t N, uint32_t dstStride) {
    auto p = FixpipeParamsV220(static_cast<uint16_t>(N), static_cast<uint16_t>(M),
                               static_cast<uint16_t>(M), static_cast<uint32_t>(dstStride), false);
    p.quantPre = QuantMode_t::NoQuant;
    Fixpipe<float, float, CFG_ROW_MAJOR>(dstGm, c, p);
  }

  // Fixpipe L0C (FP32) -> GM (BF16 row-major)
  __aicore__ inline void StoreBf16Gm(GlobalTensor<bfloat16_t> dstGm, LocalTensor<float> c,
                                     uint32_t M, uint32_t N, uint32_t dstStride) {
    auto p = FixpipeParamsV220(static_cast<uint16_t>(N), static_cast<uint16_t>(M),
                               static_cast<uint16_t>(M), static_cast<uint32_t>(dstStride), false);
    p.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(dstGm, c, p);
  }

  // --- FP32 Cube primitives (dav-c220 Mmad<float, float, float>, C0 = 8) ---
  __aicore__ inline LocalTensor<float> L1AtFp32(uint32_t byteOff = 0) {
    return l1.Get<uint8_t>()[byteOff].ReinterpretCast<float>();
  }
  __aicore__ inline LocalTensor<float> L0AFp32() { return l0a.Get<float>(); }
  __aicore__ inline LocalTensor<float> L0BFp32() { return l0b.Get<float>(); }

  __aicore__ inline void CopyGmToL1NzFp32(LocalTensor<float> dstL1, GlobalTensor<float> srcGm,
                                          uint32_t M, uint32_t N, uint32_t srcD, uint32_t dstC0Stride = 0) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = static_cast<uint16_t>(M);
    p.dValue = static_cast<uint16_t>(N);
    p.srcDValue = static_cast<uint16_t>(srcD);
    p.dstNzNStride = 1;
    p.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride == 0 ? M : dstC0Stride);
    DataCopy(dstL1, srcGm, p);
  }

  // L1 NZ FP32 (M x K, pitch l1Pitch, non-transposed) -> L0A (ZZ, fractal 16x8 = 128 floats)
  __aicore__ inline void LoadL0A_NoT_Fp32(LocalTensor<float> dst, LocalTensor<float> src,
                                          uint32_t M, uint32_t K, uint32_t l1Pitch,
                                          uint32_t rowOff = 0, uint32_t colOff = 0) {
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>(K / 8U);
    p.srcStride = static_cast<uint16_t>(l1Pitch / 16U);
    p.ifTranspose = false;
    for (uint32_t r = 0; r < M / 16U; ++r) {
      const uint32_t srcIdx = (colOff / 8U) * (l1Pitch * 8U) + (rowOff + r * 16U) * 8U;
      LoadData(dst[r * (K / 8U) * 128U], src[srcIdx], p);
    }
  }

  // L1 NZ FP32 (K x M, pitch = l1K, cols = l1M) transposed -> L0A (M x K in ZZ)
  __aicore__ inline void LoadL0A_Trans_Fp32(LocalTensor<float> dst, LocalTensor<float> src,
                                            uint32_t M, uint32_t K, uint32_t l1K = 0, uint32_t l1M = 0) {
    const uint16_t rows = static_cast<uint16_t>(l1K == 0 ? K : l1K);
    const uint16_t cols = static_cast<uint16_t>(l1M == 0 ? M : l1M);
    uint8_t padList[4] = {0, 0, 0, 0};
    SetFmatrix(1, rows, padList, FmatrixMode::FMATRIX_LEFT);
    LoadData3DParamsV2Pro p{};
    p.channelSize = cols;
    p.extConfig = (static_cast<uint64_t>(K) << 16) | static_cast<uint64_t>(M);
    p.enTranspose = true;
    p.fMatrixCtrl = false;
    LoadData<float>(dst, src, p);
  }

  // L1 NZ FP32 (K x N, pitch = l1K, cols = l1N, non-transposed) -> L0B (ZN)
  __aicore__ inline void LoadL0B_NoT_Fp32(LocalTensor<float> dst, LocalTensor<float> src,
                                          uint32_t K, uint32_t N, uint32_t l1K, uint32_t l1N,
                                          uint32_t kOff = 0, uint32_t nOff = 0) {
    uint8_t padList[4] = {0, 0, 0, 0};
    SetFmatrix(1, static_cast<uint16_t>(l1K), padList, FmatrixMode::FMATRIX_LEFT);
    LoadData3DParamsV2Pro p{};
    p.channelSize = static_cast<uint16_t>(l1N);
    p.extConfig = (static_cast<uint64_t>(kOff) << 48) | (static_cast<uint64_t>(nOff) << 32) |
                  (static_cast<uint64_t>(K) << 16) | static_cast<uint64_t>(N);
    p.enTranspose = false;
    p.fMatrixCtrl = false;
    LoadData<float>(dst, src, p);
  }

  // L1 NZ FP32 (N x K, pitch = N) transposed -> L0B (K x N in ZN)
  __aicore__ inline void LoadL0B_Trans_Fp32(LocalTensor<float> dst, LocalTensor<float> src,
                                            uint32_t K, uint32_t N) {
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>((K / 8U) * (N / 16U));
    p.srcStride = 1;
    p.ifTranspose = false;
    LoadData(dst, src, p);
  }

  // Single Mmad (FP32/HF32 -> FP32 L0C)
  __aicore__ inline void RunMmadFp32(LocalTensor<float> c, LocalTensor<float> a,
                                     LocalTensor<float> b, uint32_t M, uint32_t N, uint32_t K,
                                     bool initZero = true) {
    MmadParams mm{};
    mm.m = static_cast<uint16_t>(M);
    mm.n = static_cast<uint16_t>(N);
    mm.k = static_cast<uint16_t>(K);
    mm.cmatrixInitVal = initZero;
    Mmad(c, a, b, mm);
  }
  // --- BF16 Cube primitives (dav-c220 Mmad<float, bfloat16_t, bfloat16_t>, C0 = 16) ---
  __aicore__ inline LocalTensor<bfloat16_t> L1AtBf16(uint32_t byteOff = 0) {
    return l1.Get<uint8_t>()[byteOff].ReinterpretCast<bfloat16_t>();
  }
  __aicore__ inline LocalTensor<bfloat16_t> L0ABf16() { return l0a.Get<bfloat16_t>(); }
  __aicore__ inline LocalTensor<bfloat16_t> L0BBf16() { return l0b.Get<bfloat16_t>(); }

  __aicore__ inline void CopyGmToL1NzBf16(LocalTensor<bfloat16_t> dstL1, GlobalTensor<bfloat16_t> srcGm,
                                          uint32_t M, uint32_t N, uint32_t srcD, uint32_t dstC0Stride = 0) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = static_cast<uint16_t>(M);
    p.dValue = static_cast<uint16_t>(N);
    p.srcDValue = static_cast<uint16_t>(srcD);
    p.dstNzNStride = 1;
    p.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride == 0 ? M : dstC0Stride);
    DataCopy(dstL1, srcGm, p);
  }

  // L1 NZ BF16 (M x K, pitch l1Pitch, non-transposed) -> L0A (ZZ, fractal 16x16 = 256 bf16)
  __aicore__ inline void LoadL0A_NoT_Bf16(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                                          uint32_t M, uint32_t K, uint32_t l1Pitch,
                                          uint32_t rowOff = 0, uint32_t colOff = 0) {
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>(K / 16U);
    p.srcStride = static_cast<uint16_t>(l1Pitch / 16U);
    p.ifTranspose = false;
    for (uint32_t r = 0; r < M / 16U; ++r) {
      const uint32_t srcIdx = (colOff / 16U) * (l1Pitch * 16U) + (rowOff + r * 16U) * 16U;
      LoadData(dst[r * K * 16U], src[srcIdx], p);
    }
  }

  // L1 NZ BF16 (K x M, pitch = l1K) transposed -> L0A (M x K in ZZ)
  __aicore__ inline void LoadL0A_Trans_Bf16(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                                            uint32_t M, uint32_t K, uint32_t l1K) {
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>(K / 16U);
    p.srcStride = 1;
    p.ifTranspose = true;
    for (uint32_t r = 0; r < M / 16U; ++r) {
      LoadData(dst[r * K * 16U], src[r * l1K * 16U], p);
    }
  }

  // L1 NZ BF16 (K x N, pitch = l1K, non-transposed) -> L0B (ZN, each 16x16 fractal transposed)
  __aicore__ inline void LoadL0B_NoT_Bf16(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                                          uint32_t K, uint32_t N, uint32_t l1K) {
    LoadData2DParams p{};
    p.repeatTimes = static_cast<uint8_t>(N / 16U);
    p.srcStride = static_cast<uint16_t>(l1K / 16U);
    p.ifTranspose = true;
    for (uint32_t k = 0; k < K / 16U; ++k) {
      LoadData(dst[k * N * 16U], src[k * 256U], p);
    }
  }

  // Single Mmad (BF16 x BF16 -> FP32 L0C)
  __aicore__ inline void RunMmadBf16(LocalTensor<float> c, LocalTensor<bfloat16_t> a,
                                     LocalTensor<bfloat16_t> b, uint32_t M, uint32_t N, uint32_t K,
                                     bool initZero = true) {
    MmadParams mm{};
    mm.m = static_cast<uint16_t>(M);
    mm.n = static_cast<uint16_t>(N);
    mm.k = static_cast<uint16_t>(K);
    mm.cmatrixInitVal = initZero;
    Mmad(c, a, b, mm);
  }
};

}  // namespace MulticoreKda

#endif  // HYPER_MEGA_KDA_CUBE_RAW_H

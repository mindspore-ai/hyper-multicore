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

#ifndef HYPER_MEGA_KDA_DECODE_FAST_H
#define HYPER_MEGA_KDA_DECODE_FAST_H

#include "kernel_operator.h"
#include "runtime/mixed_pipeline_worker.h"
#include "lib/matmul_intf.h"
#include "common/mega_kda/kda_cube_raw.h"
#include "common/mega_kda/head_io.h"

// Standalone source analysis lacks CANN headers; mirror their device-side macros.
// Keep the vendor definitions whenever present, including the CPU-debug variants.
#ifndef ASCEND_IS_AIV
#define ASCEND_IS_AIV constexpr(g_coreType == AscendC::AIV)
#endif
#ifndef ASCEND_IS_AIC
#define ASCEND_IS_AIC constexpr(g_coreType == AscendC::AIC)
#endif

namespace MulticoreKdaDecode {

using namespace AscendC;  // NOLINT(build/namespaces)
using MulticoreKda::KdaRawCubePipe;

// IO indices (matching hyper_mega_kda_decode.cpp)
constexpr uint32_t DEC_IDX_Q_NEW = 0U;
constexpr uint32_t DEC_IDX_K_NEW = 1U;
constexpr uint32_t DEC_IDX_V_NEW = 2U;
constexpr uint32_t DEC_IDX_FB_NEW = 3U;
constexpr uint32_t DEC_IDX_BETA_NEW = 4U;
constexpr uint32_t DEC_IDX_G_NEW = 5U;
constexpr uint32_t DEC_IDX_WCONV_Q = 6U;
constexpr uint32_t DEC_IDX_WCONV_K = 7U;
constexpr uint32_t DEC_IDX_WCONV_V = 8U;
constexpr uint32_t DEC_IDX_ALOG = 9U;
constexpr uint32_t DEC_IDX_DTBIAS = 10U;
constexpr uint32_t DEC_IDX_ONORMW = 11U;
constexpr uint32_t DEC_IDX_H_POOL = 12U;
constexpr uint32_t DEC_IDX_TAIL_QKV = 13U;
constexpr uint32_t DEC_IDX_CHUNK_CACHE = 14U;
constexpr uint32_t DEC_IDX_SLOT_IDX = 15U;
constexpr uint32_t DEC_IDX_CHUNK_POS = 16U;
constexpr uint32_t DEC_IDX_TOK_OFF = 17U;
constexpr uint32_t DEC_IDX_OUT = 18U;
constexpr uint32_t DEC_IDX_WORKSPACE = 19U;

// Persistent per-(slot, head) FP32 chunk_cache layout (57,344 floats = 224 KB)
constexpr uint64_t CC_OFF_GVAL = 0ULL;           // [64, 128] = 8192
constexpr uint64_t CC_OFF_GCUM = 8192ULL;        // [64, 128] = 8192
constexpr uint64_t CC_OFF_VB = 16384ULL;         // [64, 128] = 8192
constexpr uint64_t CC_OFF_KBG = 24576ULL;        // [64, 128] = 8192
constexpr uint64_t CC_OFF_VN = 32768ULL;         // [64, 128] = 8192
constexpr uint64_t CC_OFF_M = 40960ULL;          // [64,  64] = 4096
constexpr uint64_t CC_OFF_AKK = 45056ULL;        // [64,  64] = 4096
constexpr uint64_t CC_OFF_KRHS_OFF = 49152ULL;   // [48, 128] = 6144
constexpr uint64_t CC_OFF_KRHS_DIAG = 55296ULL;  // [16, 128] = 2048
constexpr uint64_t CC_STRIDE_FLOATS = 57344ULL;

// Per-lane core-local L2 scratch layout (192 KB/lane; 2 lanes + 4 KB eye = 388 KB/core)
constexpr uint64_t L_OFF_LHS = 0ULL;                  // 16 KB (32 x 128 FP32)
constexpr uint64_t L_OFF_INTRA_OFF = 16ULL * 1024ULL;  //  8 KB (32 x 48 FP32)
constexpr uint64_t L_OFF_INTRA_DG = 24ULL * 1024ULL;  //  4 KB (32 x 16 FP32)
constexpr uint64_t L_OFF_AQK = 28ULL * 1024ULL;       //  4 KB (16 x 64 FP32)
constexpr uint64_t L_OFF_QG = 32ULL * 1024ULL;        //  8 KB (16 x 128 FP32)
constexpr uint64_t L_OFF_U = 40ULL * 1024ULL;         //  8 KB (16 x 128 FP32)
constexpr uint64_t L_OFF_W = 48ULL * 1024ULL;         //  8 KB (16 x 128 FP32)
constexpr uint64_t L_OFF_WS = 56ULL * 1024ULL;        //  8 KB (16 x 128 FP32)
constexpr uint64_t L_OFF_O = 64ULL * 1024ULL;         //  4 KB (16 x 128 BF16)
constexpr uint64_t L_OFF_WORK16 = 68ULL * 1024ULL;    //  4 KB (4 x 256 FP32)
constexpr uint64_t L_OFF_TMP32 = 72ULL * 1024ULL;     //  4 KB (32 x 32 FP32)
constexpr uint64_t L_OFF_KG = 76ULL * 1024ULL;        // 32 KB (64 x 128 FP32, commit only)
constexpr uint64_t L_OFF_DS = 108ULL * 1024ULL;       // 64 KB (128 x 128 FP32, commit only)
constexpr uint64_t L_LANE_BYTES = 192ULL * 1024ULL;
constexpr uint64_t CORE_OFF_EYE = 2ULL * L_LANE_BYTES;

__aicore__ inline float BitsToFloat(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = bits;
  return v.f;
}

__aicore__ inline int32_t LoadInt32Fresh(GM_ADDR base, uint32_t idx) {
  GlobalTensor<int32_t> g;
  g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(base), idx + 1U);
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[idx]);
  return g.GetValue(idx);
}

// Generic M x N = (M x 128) @ (N x 128)^T FP32 Cube tile (M in {16, 32}, N in {16, 32, 48})
__aicore__ inline void RunIntraTileFp32(KdaRawCubePipe &cube, LocalTensor<float> &l1A,
                                        LocalTensor<float> &l1B, LocalTensor<float> &A,
                                        LocalTensor<float> &B, LocalTensor<float> &C,
                                        __gm__ float *aPtr, __gm__ float *bPtr,
                                        __gm__ float *cPtr, uint32_t M, uint32_t N, uint32_t d) {
  GlobalTensor<float> aGm, bGm, cGm;
  aGm.SetGlobalBuffer(aPtr, M * d);
  bGm.SetGlobalBuffer(bPtr, N * d);
  cGm.SetGlobalBuffer(cPtr, M * N);
  cube.CopyGmToL1NzFp32(l1A, aGm, M, d, d, M);
  cube.CopyGmToL1NzFp32(l1B, bGm, N, d, d, N);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_NoT_Fp32(A, l1A, M, d, M);
  cube.LoadL0B_Trans_Fp32(B, l1B, d, N);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, M, N, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(cGm, C, M, N, N);
  cube.WaitFixToM();
}

// Exact FP32 16x16 inverse (I - A_aa)^{-1} = (I+A)(I+A^2)(I+A^4)(I+A^8) directly from 16x16 L1 tile -> M[base, base]
__aicore__ inline void InvertDiag16LocalToGmFp32(KdaRawCubePipe &cube, LocalTensor<float> &l1A16,
                                                 LocalTensor<float> &l1Eye, LocalTensor<float> l1Work,
                                                 GlobalTensor<float> gmWork, GlobalTensor<float> &gmDst,
                                                 uint32_t dstStride) {
  auto A = cube.L0AFp32();
  auto B = cube.L0BFp32();
  auto C = cube.L0C();
  auto wB1 = l1Work[0];
  auto wP2 = l1Work[256];
  auto wB2 = l1Work[512];
  auto wP4 = l1Work[768];
  auto gB1 = gmWork[0];
  auto gP2 = gmWork[256];
  auto gB2 = gmWork[512];
  auto gP4 = gmWork[768];

  // 1. B1 = A + I
  cube.LoadL0A_NoT_Fp32(A, l1A16, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, l1Eye, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.LoadL0A_NoT_Fp32(A, l1Eye, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gB1, C, 16, 16, 16);
  cube.WaitFixToM();

  // 2. P2 = A @ A
  cube.LoadL0A_NoT_Fp32(A, l1A16, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, l1A16, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gP2, C, 16, 16, 16);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(wB1, gB1, 16, 16, 16, 16);
  cube.CopyGmToL1NzFp32(wP2, gP2, 16, 16, 16, 16);
  cube.WaitMte2ToMte1();

  // 3. B2 = B1 @ P2 + B1 @ I
  cube.LoadL0A_NoT_Fp32(A, wB1, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, wP2, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.LoadL0B_NoT_Fp32(B, l1Eye, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gB2, C, 16, 16, 16);
  cube.WaitFixToM();

  // 4. P4 = P2 @ P2
  cube.LoadL0A_NoT_Fp32(A, wP2, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, wP2, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gP4, C, 16, 16, 16);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(wB2, gB2, 16, 16, 16, 16);
  cube.CopyGmToL1NzFp32(wP4, gP4, 16, 16, 16, 16);
  cube.WaitMte2ToMte1();

  // 5. B4 = B2 @ P4 + B2 @ I -> gB1
  cube.LoadL0A_NoT_Fp32(A, wB2, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, wP4, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.LoadL0B_NoT_Fp32(B, l1Eye, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gB1, C, 16, 16, 16);
  cube.WaitFixToM();

  // 6. P8 = P4 @ P4 -> gP2
  cube.LoadL0A_NoT_Fp32(A, wP4, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, wP4, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gP2, C, 16, 16, 16);
  PipeBarrier<PIPE_ALL>();
  cube.CopyGmToL1NzFp32(wB1, gB1, 16, 16, 16, 16);
  cube.CopyGmToL1NzFp32(wP2, gP2, 16, 16, 16, 16);
  cube.WaitMte2ToMte1();

  // 7. B8 = B4 @ P8 + B4 @ I -> gmDst (stride dstStride)
  cube.LoadL0A_NoT_Fp32(A, wB1, 16, 16, 16, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, wP2, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, true);
  cube.WaitMToMte1();
  cube.LoadL0B_NoT_Fp32(B, l1Eye, 16, 16, 16, 16, 0, 0);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, 16, 16, 16, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gmDst, C, 16, 16, dstStride);
  cube.WaitFixToM();
}

// Helper: small dense FP32 matmul C(M x N, dstStride) = A(M x K) @ B(K x N) from compact L1 buffers
__aicore__ inline void RunCompactMmadToGmFp32(KdaRawCubePipe &cube, LocalTensor<float> &l1A,
                                              LocalTensor<float> &l1B, GlobalTensor<float> &gmDst,
                                              uint32_t M, uint32_t N, uint32_t K, uint32_t dstStride) {
  auto A = cube.L0AFp32();
  auto B = cube.L0BFp32();
  auto C = cube.L0C();
  cube.LoadL0A_NoT_Fp32(A, l1A, M, K, M, 0, 0);
  cube.LoadL0B_NoT_Fp32(B, l1B, K, N, K, N, 0, 0);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C, A, B, M, N, K, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(gmDst, C, M, N, dstStride);
  cube.WaitFixToM();
}

// ---------------------------------------------------------------------------
// Single-Phase Independent Per-Core AIV Worker (sub=0 -> head 2p, sub=1 -> head 2p+1)
// ---------------------------------------------------------------------------
struct DecodeAivBuffers {
  LocalTensor<float> wConvFp;
  LocalTensor<float> dtBias;
  LocalTensor<float> wNormFp;
  LocalTensor<float> maskStrict;
  LocalTensor<float> maskIncl;
  LocalTensor<float> gCum;
  LocalTensor<float> gTmp;
  LocalTensor<float> work1;
  LocalTensor<float> work2;
  LocalTensor<float> work3;
  LocalTensor<bfloat16_t> bfTmp;
  LocalTensor<float> gRef;
  LocalTensor<float> betaVec;
  LocalTensor<float> betaTmp;
  LocalTensor<float> betaBrcb;
  LocalTensor<float> normVec;
  LocalTensor<float> normBrcb;
  LocalTensor<bfloat16_t> outBfSmall;
};

struct DecodeTask {
  uint32_t b;
  uint32_t pair;
  uint32_t h;
  uint64_t slot;
  uint32_t r0;
  uint32_t tok0;
  uint32_t tok1;
  uint32_t m;
  uint32_t r1;
  uint32_t aStart;
  uint32_t aEnd;
  uint32_t mEnd;
  bool isCommit;
  uint64_t shIdx;
  __gm__ float *ccBase;
};

__aicore__ inline void InvalidateInt32Range(GlobalTensor<int32_t> &g, uint32_t count) {
  for (uint32_t i = 0; i < count; i += 16U) {
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[i]);
  }
  if (count > 0U && ((count - 1U) & 15U) != 0U) {
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g[count - 1U]);
  }
}

__aicore__ inline bool HasDuplicateSlot(const GlobalTensor<int32_t> &slotGm, uint32_t B, uint32_t maxSlots) {
  constexpr uint32_t kBitsetMaxSlots = 4096U;
  constexpr uint32_t kBitsetWords = kBitsetMaxSlots / 32U;
  if (maxSlots <= kBitsetMaxSlots) {
    uint32_t seen[kBitsetWords];
    const uint32_t words = (maxSlots + 31U) >> 5;
    for (uint32_t w = 0; w < words; ++w) {
      seen[w] = 0U;
    }
    for (uint32_t b = 0; b < B; ++b) {
      const uint32_t s = static_cast<uint32_t>(slotGm.GetValue(b));
      const uint32_t w = s >> 5;
      const uint32_t mask = 1U << (s & 31U);
      if ((seen[w] & mask) != 0U) {
        return true;
      }
      seen[w] |= mask;
    }
    return false;
  }
  for (uint32_t b = 1; b < B; ++b) {
    const int32_t slot = slotGm.GetValue(b);
    for (uint32_t prev = 0; prev < b; ++prev) {
      if (slotGm.GetValue(prev) == slot) {
        return true;
      }
    }
  }
  return false;
}

__aicore__ inline bool ValidateDecodeBatchMeta(GM_ADDR *in, const HyperMegaKdaDecodeTilingData *t) {
  const uint32_t B = t->batchSize;
  const uint32_t C = t->chunkSize;
  if (B == 0U) {
    return false;
  }
  GlobalTensor<int32_t> slotGm, posGm, offGm;
  slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(in[DEC_IDX_SLOT_IDX]), B);
  posGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(in[DEC_IDX_CHUNK_POS]), B);
  offGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(in[DEC_IDX_TOK_OFF]), B + 1U);
  InvalidateInt32Range(slotGm, B);
  InvalidateInt32Range(posGm, B);
  InvalidateInt32Range(offGm, B + 1U);

  int32_t tok0 = offGm.GetValue(0U);
  if (tok0 != 0 || offGm.GetValue(B) != static_cast<int32_t>(t->totalTokens)) {
    return false;
  }
  for (uint32_t b = 0; b < B; ++b) {
    const int32_t slot = slotGm.GetValue(b);
    const int32_t r0 = posGm.GetValue(b);
    const int32_t tok1 = offGm.GetValue(b + 1U);
    if (slot < 0 || static_cast<uint32_t>(slot) >= t->maxSlots) {
      return false;
    }
    if (r0 < 0 || tok1 <= tok0 || static_cast<uint32_t>(tok1) > t->totalTokens) {
      return false;
    }
    const uint32_t r0u = static_cast<uint32_t>(r0);
    const uint32_t m = static_cast<uint32_t>(tok1 - tok0);
    if (r0u >= C || m > (C - r0u)) {
      return false;
    }
    tok0 = tok1;
  }
  return !HasDuplicateSlot(slotGm, B, t->maxSlots);
}

__aicore__ inline bool LoadDecodeTask(uint32_t b, uint32_t pair, uint32_t h, GM_ADDR *in,
                                      const HyperMegaKdaDecodeTilingData *t, DecodeTask *task) {
  const uint32_t C = t->chunkSize;
  const int32_t slotRaw = LoadInt32Fresh(in[DEC_IDX_SLOT_IDX], b);
  const int32_t r0Raw = LoadInt32Fresh(in[DEC_IDX_CHUNK_POS], b);
  const int32_t tok0Raw = LoadInt32Fresh(in[DEC_IDX_TOK_OFF], b);
  const int32_t tok1Raw = LoadInt32Fresh(in[DEC_IDX_TOK_OFF], b + 1U);
  if (slotRaw < 0 || static_cast<uint32_t>(slotRaw) >= t->maxSlots) {
    return false;
  }
  if (r0Raw < 0 || tok0Raw < 0 || tok1Raw <= tok0Raw) {
    return false;
  }
  const uint32_t tok1 = static_cast<uint32_t>(tok1Raw);
  if (tok1 > t->totalTokens) {
    return false;
  }
  const uint32_t r0 = static_cast<uint32_t>(r0Raw);
  const uint32_t m = static_cast<uint32_t>(tok1Raw - tok0Raw);
  if (r0 >= C || m > (C - r0)) {
    return false;
  }
  task->b = b;
  task->pair = pair;
  task->h = h;
  task->slot = static_cast<uint64_t>(slotRaw);
  task->r0 = r0;
  task->tok0 = static_cast<uint32_t>(tok0Raw);
  task->tok1 = static_cast<uint32_t>(tok1Raw);
  task->m = m;
  task->r1 = r0 + m - 1U;
  task->aStart = r0 >> 4;
  task->aEnd = task->r1 >> 4;
  task->mEnd = (task->aEnd + 1U) * 16U;
  task->isCommit = (task->r1 + 1U == C);
  task->shIdx = task->slot * t->numHeads + h;
  task->ccBase = reinterpret_cast<__gm__ float *>(in[DEC_IDX_CHUNK_CACHE]) + task->shIdx * CC_STRIDE_FLOATS;
  return true;
}

__aicore__ inline DecodeAivBuffers InitDecodeAivState(TPipe &pipe, TBuf<TPosition::VECCALC> &buf,
                                                      uint32_t sub, uint32_t d, uint32_t C,
                                                      GM_ADDR coreBase, GM_ADDR *in) {
  const uint32_t uWConv = 0U;
  const uint32_t uDtBias = uWConv + 2048U;
  const uint32_t uWNorm = uDtBias + 512U;
  const uint32_t uMaskStrict = uWNorm + 512U;
  const uint32_t uMaskIncl = uMaskStrict + 1024U;
  const uint32_t uGCum = uMaskIncl + 1024U;
  const uint32_t uGTmp = uGCum + 32768U;
  const uint32_t uWork1 = uGTmp + 32768U;
  const uint32_t uWork2 = uWork1 + 32768U;
  const uint32_t uWork3 = uWork2 + 16384U;
  const uint32_t uBfTmp = uWork3 + 8192U;
  const uint32_t uSmall = uBfTmp + 17408U;
  pipe.InitBuffer(buf, uSmall + 6144U);

  DecodeAivBuffers ub{
      buf.GetWithOffset<float>(4U * d, uWConv),
      buf.GetWithOffset<float>(d, uDtBias),
      buf.GetWithOffset<float>(d, uWNorm),
      buf.GetWithOffset<float>(256U, uMaskStrict),
      buf.GetWithOffset<float>(256U, uMaskIncl),
      buf.GetWithOffset<float>(C * d, uGCum),
      buf.GetWithOffset<float>(C * d, uGTmp),
      buf.GetWithOffset<float>(C * d, uWork1),
      buf.GetWithOffset<float>(32U * d, uWork2),
      buf.GetWithOffset<float>(16U * d, uWork3),
      buf.GetWithOffset<bfloat16_t>(68U * d, uBfTmp),
      buf.GetWithOffset<float>(d, uSmall),
      buf.GetWithOffset<float>(C, uSmall + 512U),
      buf.GetWithOffset<float>(C, uSmall + 768U),
      buf.GetWithOffset<float>(C * 8U, uSmall + 1024U),
      buf.GetWithOffset<float>(C, uSmall + 3072U),
      buf.GetWithOffset<float>(C * 8U, uSmall + 3328U),
      buf.GetWithOffset<bfloat16_t>(16U * d, uWork3)};

  Duplicate(ub.maskStrict, 0.0f, 256U);
  Duplicate(ub.maskIncl, 0.0f, 256U);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t i = 0; i < 16U; ++i) {
    for (uint32_t j = 0; j <= i; ++j) {
      ub.maskIncl.SetValue(i * 16U + j, 1.0f);
      if (j < i) {
        ub.maskStrict.SetValue(i * 16U + j, 1.0f);
      }
    }
  }
  GlobalTensor<bfloat16_t> wnGm;
  wnGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(in[DEC_IDX_ONORMW]), d);
  DataCopy(ub.bfTmp, wnGm, d);
  PipeBarrier<PIPE_ALL>();
  Cast(ub.wNormFp, ub.bfTmp, RoundMode::CAST_NONE, d);
  PipeBarrier<PIPE_ALL>();
  if (sub == 0U) {
    Duplicate(ub.work3, 0.0f, 256U);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < 16U; ++i) {
      ub.work3.SetValue(i * 16U + i, 1.0f);
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> eyeGm;
    eyeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(coreBase + CORE_OFF_EYE), 256U);
    DataCopy(eyeGm, ub.work3, 256U);
    PipeBarrier<PIPE_ALL>();
  }
  CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
  return ub;
}

__aicore__ inline void RunDecodeShortConvTiles(
    uint32_t which, uint32_t r0, uint32_t m, uint32_t d, uint8_t fpRowBlocks,
    __gm__ bfloat16_t *tqBase, DecodeAivBuffers &ub) {
  auto &wConvFp = ub.wConvFp;
  auto &bfTmp = ub.bfTmp;
  auto &normVec = ub.normVec;
  auto &normBrcb = ub.normBrcb;
  auto &outBfSmall = ub.outBfSmall;
  // Compute ShortConv + SiLU (+ L2Norm for q/k) on ONLY m new rows (in tiles <= 16, pad to 8)
  for (uint32_t b0 = 0; b0 < m; b0 += 16U) {
    const uint32_t cur = (b0 + 16U <= m) ? 16U : (m - b0);
    const uint32_t bt = (cur + 7U) & ~7U;  // 8 or 16
    if (cur < bt) {
      Duplicate(bfTmp[(3U + b0 + cur) * d].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0U),
                (bt - cur) * d);
      PipeBarrier<PIPE_ALL>();
    }
    // work1[0..(bt+3)*d] = inFloat, work2[0..bt*d] = acc, work2[16*d..32*d] = tmp
    LocalTensor<float> inFloat = ub.work1;
    LocalTensor<float> acc = ub.work2[0];
    LocalTensor<float> tmp = ub.work2[16U * d];
    Cast(inFloat, bfTmp[b0 * d], RoundMode::CAST_NONE, (bt + 3U) * d);
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams bMul{1, 1, 1, fpRowBlocks, fpRowBlocks, 0};
    for (uint32_t col = 0; col < d; col += 64U) {
      Mul(acc[col], inFloat[0U * d + col], wConvFp[0U * d + col], 64, static_cast<uint8_t>(bt), bMul);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t tap = 1U; tap < 4U; ++tap) {
      for (uint32_t col = 0; col < d; col += 64U) {
        MulAddDst(acc[col], inFloat[tap * d + col], wConvFp[tap * d + col], 64, static_cast<uint8_t>(bt), bMul);
      }
      PipeBarrier<PIPE_V>();
    }

    Cast(outBfSmall, acc, RoundMode::CAST_RINT, bt * d);
    PipeBarrier<PIPE_V>();
    Cast(acc, outBfSmall, RoundMode::CAST_NONE, bt * d);
    PipeBarrier<PIPE_V>();

    Muls(tmp, acc, -1.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Mins(tmp, tmp, 80.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Maxs(tmp, tmp, -80.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, bt * d);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Div(acc, acc, tmp, bt * d);
    PipeBarrier<PIPE_V>();

    if (which == 0U || which == 1U) {
      Cast(outBfSmall, acc, RoundMode::CAST_RINT, bt * d);
      PipeBarrier<PIPE_V>();
      Cast(acc, outBfSmall, RoundMode::CAST_NONE, bt * d);
      PipeBarrier<PIPE_V>();
      Mul(tmp, acc, acc, bt * d);
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
      Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(bt), foldP);
      PipeBarrier<PIPE_V>();
      WholeReduceSum(normVec, tmp, 64, static_cast<int32_t>(bt), 1, 1, 16);
      PipeBarrier<PIPE_V>();
      Adds(normVec, normVec, 1e-6f, bt);
      PipeBarrier<PIPE_V>();
      Sqrt(normVec, normVec, bt);
      PipeBarrier<PIPE_V>();
      Duplicate(tmp, 1.0f, bt);
      PipeBarrier<PIPE_V>();
      Div(normVec, tmp, normVec, bt);
      PipeBarrier<PIPE_V>();
      Brcb(normBrcb, normVec, static_cast<uint8_t>(bt / 8U), {1, 8});
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
      Mul(acc, acc, normBrcb, 64, static_cast<uint8_t>(bt), scaleP);
      Mul(acc[64], acc[64], normBrcb, 64, static_cast<uint8_t>(bt), scaleP);
      PipeBarrier<PIPE_V>();
    }

    Cast(outBfSmall, acc, RoundMode::CAST_RINT, bt * d);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<bfloat16_t> dHatGm;
    dHatGm.SetGlobalBuffer(tqBase + static_cast<uint64_t>(3U + r0 + b0) * d, cur * d);
    DataCopy(dHatGm, outBfSmall, cur * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunDecodeStage1ShortConv(const DecodeTask &task, GM_ADDR *in,
                                                const HyperMegaKdaDecodeTilingData *t,
                                                __gm__ bfloat16_t *tailQkvAll, DecodeAivBuffers &ub) {
  const uint32_t h = task.h;
  const uint32_t r0 = task.r0;
  const uint32_t tok0 = task.tok0;
  const uint32_t m = task.m;
  const uint64_t shIdx = task.shIdx;
  const uint32_t d = t->headDim;
  const uint32_t totalHeadDim = t->numHeads * d;
  const uint8_t fpRowBlocks = static_cast<uint8_t>((d * 4U) / 32U);
  const uint32_t newQkvIdxs[3] = {DEC_IDX_Q_NEW, DEC_IDX_K_NEW, DEC_IDX_V_NEW};
  const uint32_t wConvIdxs[3] = {DEC_IDX_WCONV_Q, DEC_IDX_WCONV_K, DEC_IDX_WCONV_V};
  auto &wConvFp = ub.wConvFp;
  auto &work2 = ub.work2;
  auto &work3 = ub.work3;
  auto &bfTmp = ub.bfTmp;
  for (uint32_t which = 0; which < 3U; ++which) {
    // Load & transpose 4-tap conv weight for head h (exact match to RunCp1ShortConv)
    {
      GlobalTensor<bfloat16_t> wGm;
      wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(in[wConvIdxs[which]]) +
                              static_cast<uint64_t>(h) * d * 4ULL,
                          4U * d);
      DataCopy(bfTmp, wGm, 4U * d);
      PipeBarrier<PIPE_ALL>();
      Cast(work2, bfTmp, RoundMode::CAST_NONE, 4U * d);
      auto indices = work3.ReinterpretCast<int32_t>();
      auto offsets = work3.ReinterpretCast<uint32_t>();
      CreateVecIndex(indices, int32_t{0}, d);
      PipeBarrier<PIPE_V>();
      ShiftLeft(offsets, offsets, uint32_t{4}, d);
      PipeBarrier<PIPE_V>();
      for (uint32_t tap = 0; tap < 4U; ++tap) {
        Gather(wConvFp[tap * d], work2, offsets, tap * sizeof(float), d);
      }
      PipeBarrier<PIPE_ALL>();
    }

    // Load 3-row rolling raw conv window + m new raw rows
    __gm__ bfloat16_t *tqBase = tailQkvAll + (shIdx * 3ULL + which) * 67ULL * d;
    __gm__ bfloat16_t *newBase = reinterpret_cast<__gm__ bfloat16_t *>(in[newQkvIdxs[which]]);
    {
      GlobalTensor<bfloat16_t> winGm;
      winGm.SetGlobalBuffer(tqBase, 3U * d);
      DataCopy(bfTmp[0], winGm, 3U * d);
      for (uint32_t i = 0; i < m; ++i) {
        GlobalTensor<bfloat16_t> sNew;
        sNew.SetGlobalBuffer(newBase + static_cast<uint64_t>(tok0 + i) * totalHeadDim +
                                 static_cast<uint64_t>(h) * d,
                             d);
        DataCopy(bfTmp[(3U + i) * d], sNew, d);
      }
      PipeBarrier<PIPE_ALL>();
      // Update 3-row rolling raw conv window: bfTmp[m .. m+2] -> tqBase[0..2]
      DataCopy(winGm, bfTmp[m * d], 3U * d);
      PipeBarrier<PIPE_ALL>();
    }

    RunDecodeShortConvTiles(which, r0, m, d, fpRowBlocks, tqBase, ub);
  }
}

__aicore__ inline void RunDecodeGateCumsumPrefix(
    uint32_t r0, uint32_t m, uint32_t mEnd, uint32_t d, __gm__ float *ccBase, DecodeAivBuffers &ub) {
  auto &gCum = ub.gCum;
  auto &gTmp = ub.gTmp;
  // Load g_val[0..mEnd-1] & run exact Prefix-Truncated Hillis-Steele -> gCum[0..mEnd-1]
  GlobalTensor<float> gvAllGm;
  gvAllGm.SetGlobalBuffer(ccBase + CC_OFF_GVAL, mEnd * d);
  DataCopy(gCum, gvAllGm, mEnd * d);
  PipeBarrier<PIPE_ALL>();

  // Exact Hillis-Steele tree order (matches HyperMegaKda bit-for-bit!)
  Adds(gTmp[0], gCum[0], 0.0f, 1U * d);
  Add(gTmp[1U * d], gCum[1U * d], gCum[0], (mEnd - 1U) * d);
  PipeBarrier<PIPE_V>();
  Adds(gCum[0], gTmp[0], 0.0f, 2U * d);
  Add(gCum[2U * d], gTmp[2U * d], gTmp[0], (mEnd - 2U) * d);
  PipeBarrier<PIPE_V>();
  Adds(gTmp[0], gCum[0], 0.0f, 4U * d);
  Add(gTmp[4U * d], gCum[4U * d], gCum[0], (mEnd - 4U) * d);
  PipeBarrier<PIPE_V>();
  Adds(gCum[0], gTmp[0], 0.0f, 8U * d);
  Add(gCum[8U * d], gTmp[8U * d], gTmp[0], (mEnd - 8U) * d);
  PipeBarrier<PIPE_V>();
  if (mEnd >= 32U) {
    Adds(gTmp[0], gCum[0], 0.0f, 16U * d);
    Add(gTmp[16U * d], gCum[16U * d], gCum[0], (mEnd - 16U) * d);
    PipeBarrier<PIPE_V>();
    if (mEnd > 32U) {
      Adds(gCum[0], gTmp[0], 0.0f, 32U * d);
      Add(gCum[32U * d], gTmp[32U * d], gTmp[0], (mEnd - 32U) * d);
      PipeBarrier<PIPE_V>();
    } else {
      Adds(gCum[0], gTmp[0], 0.0f, 32U * d);
      PipeBarrier<PIPE_V>();
    }
  }
  GlobalTensor<float> gcNewGm;
  gcNewGm.SetGlobalBuffer(ccBase + CC_OFF_GCUM + static_cast<uint64_t>(r0) * d, m * d);
  DataCopy(gcNewGm, gCum[r0 * d], m * d);
  PipeBarrier<PIPE_ALL>();

  // Compute vb[r0..r1], kbg[r0..r1] (and kg[0..63] if isCommit)
}

__aicore__ inline void RunDecodeGateValues(
    uint32_t h, uint32_t r0, uint32_t tok0, uint32_t m, uint32_t d, uint32_t totalHeadDim,
    float A, float lowerBound, __gm__ bfloat16_t *fbNewAll, __gm__ float *ccBase,
    const HyperMegaKdaDecodeTilingData *t, DecodeAivBuffers &ub) {
  // Compute g_val[r0..r1] ONLY for m new rows -> store into chunk_cache[CC_OFF_GVAL + r0*d]
  {
    for (uint32_t i = 0; i < m; ++i) {
      GlobalTensor<bfloat16_t> fbGm;
      fbGm.SetGlobalBuffer(fbNewAll + static_cast<uint64_t>(tok0 + i) * totalHeadDim +
                               static_cast<uint64_t>(h) * d,
                           d);
      DataCopy(ub.bfTmp[i * d], fbGm, d);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t rOff = 0; rOff < m; rOff += 32U) {
      const uint32_t cur = (rOff + 32U <= m) ? 32U : (m - rOff);
      LocalTensor<float> s1 = ub.work1[0];
      LocalTensor<float> s2 = ub.work2[0];
      Cast(s1, ub.bfTmp[rOff * d], RoundMode::CAST_NONE, cur * d);
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams bAdd{1, 1, 1, 16, 16, 0};
      Add(s1, s1, ub.dtBias, 64, static_cast<uint8_t>(cur), bAdd);
      Add(s1[64], s1[64], ub.dtBias[64], 64, static_cast<uint8_t>(cur), bAdd);
      PipeBarrier<PIPE_V>();
      if (t->hasLowerBound != 0U) {
        Muls(s1, s1, -A, cur * d);
        PipeBarrier<PIPE_V>();
        Mins(s1, s1, 80.0f, cur * d);
        PipeBarrier<PIPE_V>();
        Maxs(s1, s1, -80.0f, cur * d);
        PipeBarrier<PIPE_V>();
        Exp(s1, s1, cur * d);
        PipeBarrier<PIPE_V>();
        Adds(s1, s1, 1.0f, cur * d);
        PipeBarrier<PIPE_V>();
        Duplicate(s2, lowerBound, cur * d);
        PipeBarrier<PIPE_V>();
        Div(s1, s2, s1, cur * d);
      } else {
        Maxs(s2, s1, 0.0f, cur * d);
        Abs(s1, s1, cur * d);
        PipeBarrier<PIPE_V>();
        Muls(s1, s1, -1.0f, cur * d);
        PipeBarrier<PIPE_V>();
        Exp(s1, s1, cur * d);
        PipeBarrier<PIPE_V>();
        Adds(s1, s1, 1.0f, cur * d);
        PipeBarrier<PIPE_V>();
        Ln(s1, s1, cur * d);
        PipeBarrier<PIPE_V>();
        Add(s1, s2, s1, cur * d);
        PipeBarrier<PIPE_V>();
        Muls(s1, s1, -A, cur * d);
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> gvGm;
      gvGm.SetGlobalBuffer(ccBase + CC_OFF_GVAL + static_cast<uint64_t>(r0 + rOff) * d, cur * d);
      DataCopy(gvGm, s1, cur * d);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void RunDecodeStage2GateCumsum(const DecodeTask &task, GM_ADDR *in,
                                                 const HyperMegaKdaDecodeTilingData *t,
                                                 __gm__ bfloat16_t *fbNewAll, DecodeAivBuffers &ub) {
  const uint32_t h = task.h;
  const uint32_t r0 = task.r0;
  const uint32_t tok0 = task.tok0;
  const uint32_t m = task.m;
  const uint32_t mEnd = task.mEnd;
  __gm__ float *ccBase = task.ccBase;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t totalHeadDim = H * d;
  const float lowerBound = BitsToFloat(t->lowerBoundBits);
  const float A = MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(in[DEC_IDX_ALOG]), h, ub.gRef);
  {
    GlobalTensor<float> dtGm;
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(in[DEC_IDX_DTBIAS]) + static_cast<uint64_t>(h) * d, d);
    DataCopy(ub.dtBias, dtGm, d);
    PipeBarrier<PIPE_ALL>();
  }

  // Compute beta_sig[0..m-1] ONLY for m new tokens
  const uint32_t mPad8 = (m + 7U) & ~7U;
  {
    GlobalTensor<uint16_t> bnU16;
    bnU16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(in[DEC_IDX_BETA_NEW]),
                          static_cast<uint64_t>(task.tok1) * H);
    auto bBfU16 = ub.bfTmp.ReinterpretCast<uint16_t>();
    Duplicate(bBfU16, static_cast<uint16_t>(0U), mPad8);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < m; ++i) {
      const uint64_t bIdx = static_cast<uint64_t>(tok0 + i) * H + h;
      DataCacheCleanAndInvalid<uint16_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(bnU16[bIdx]);
      bBfU16.SetValue(i, bnU16.GetValue(bIdx));
    }
    PipeBarrier<PIPE_ALL>();
    Cast(ub.betaTmp, ub.bfTmp, RoundMode::CAST_NONE, mPad8);
    PipeBarrier<PIPE_V>();
    Muls(ub.betaTmp, ub.betaTmp, -1.0f, mPad8);
    PipeBarrier<PIPE_V>();
    Mins(ub.betaTmp, ub.betaTmp, 80.0f, mPad8);
    PipeBarrier<PIPE_V>();
    Maxs(ub.betaTmp, ub.betaTmp, -80.0f, mPad8);
    PipeBarrier<PIPE_V>();
    Exp(ub.betaTmp, ub.betaTmp, mPad8);
    PipeBarrier<PIPE_V>();
    Adds(ub.betaTmp, ub.betaTmp, 1.0f, mPad8);
    PipeBarrier<PIPE_V>();
    Duplicate(ub.betaVec, 1.0f, mPad8);
    PipeBarrier<PIPE_V>();
    Div(ub.betaVec, ub.betaVec, ub.betaTmp, mPad8);
    PipeBarrier<PIPE_V>();
    Brcb(ub.betaBrcb, ub.betaVec, static_cast<uint8_t>(mPad8 / 8U), {1, 8});
    PipeBarrier<PIPE_ALL>();
  }

  RunDecodeGateValues(h, r0, tok0, m, d, totalHeadDim, A, lowerBound, fbNewAll, ccBase, t, ub);
  RunDecodeGateCumsumPrefix(r0, m, mEnd, d, ccBase, ub);
}

__aicore__ inline void RunDecodeStage2WritePrep(const DecodeTask &task, GM_ADDR laneBase,
                                                const HyperMegaKdaDecodeTilingData *t,
                                                __gm__ bfloat16_t *tailQkvAll, DecodeAivBuffers &ub) {
  const uint32_t r0 = task.r0;
  const uint32_t m = task.m;
  const bool isCommit = task.isCommit;
  const uint64_t shIdx = task.shIdx;
  __gm__ float *ccBase = task.ccBase;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  {
    __gm__ bfloat16_t *kHatAll = tailQkvAll + (shIdx * 3ULL + 1ULL) * 67ULL * d + 3ULL * d;
    __gm__ bfloat16_t *vHatAll = tailQkvAll + (shIdx * 3ULL + 2ULL) * 67ULL * d + 3ULL * d;

    for (uint32_t rOff = 0; rOff < m; rOff += 32U) {
      const uint32_t cur = (rOff + 32U <= m) ? 32U : (m - rOff);
      GlobalTensor<bfloat16_t> kGm, vGm;
      kGm.SetGlobalBuffer(kHatAll + static_cast<uint64_t>(r0 + rOff) * d, cur * d);
      vGm.SetGlobalBuffer(vHatAll + static_cast<uint64_t>(r0 + rOff) * d, cur * d);
      DataCopy(ub.bfTmp[0], kGm, cur * d);
      DataCopy(ub.bfTmp[32U * d], vGm, cur * d);
      PipeBarrier<PIPE_ALL>();

      // work1[0..cur*d] = kFp, work2[0..cur*d] = exp(min(gCum, 80))
      Cast(ub.work1, ub.bfTmp[0], RoundMode::CAST_NONE, cur * d);
      Mins(ub.work2, ub.gCum[(r0 + rOff) * d], 80.0f, cur * d);
      PipeBarrier<PIPE_V>();
      Exp(ub.work2, ub.work2, cur * d);
      PipeBarrier<PIPE_V>();
      Mul(ub.work1, ub.work1, ub.work2, cur * d);
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams bScale{1, 1, 0, 16, 16, 1};
      Mul(ub.work1, ub.work1, ub.betaBrcb[rOff * 8U], 64, static_cast<uint8_t>(cur), bScale);
      Mul(ub.work1[64], ub.work1[64], ub.betaBrcb[rOff * 8U], 64, static_cast<uint8_t>(cur), bScale);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> kbgGm;
      kbgGm.SetGlobalBuffer(ccBase + CC_OFF_KBG + static_cast<uint64_t>(r0 + rOff) * d, cur * d);
      DataCopy(kbgGm, ub.work1, cur * d);

      Cast(ub.work2, ub.bfTmp[32U * d], RoundMode::CAST_NONE, cur * d);
      PipeBarrier<PIPE_V>();
      Mul(ub.work2, ub.work2, ub.betaBrcb[rOff * 8U], 64, static_cast<uint8_t>(cur), bScale);
      Mul(ub.work2[64], ub.work2[64], ub.betaBrcb[rOff * 8U], 64, static_cast<uint8_t>(cur), bScale);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> vbGm;
      vbGm.SetGlobalBuffer(ccBase + CC_OFF_VB + static_cast<uint64_t>(r0 + rOff) * d, cur * d);
      DataCopy(vbGm, ub.work2, cur * d);
      PipeBarrier<PIPE_ALL>();
    }

    if (isCommit) {
      // Compute kg[0..63] = k_hat[0..63] * exp(min(gCum[63] - gCum[0..63], 80.0f)) -> scKg
      Adds(ub.gRef, ub.gCum[(C - 1U) * d], 0.0f, d);
      PipeBarrier<PIPE_V>();
      for (uint32_t half = 0; half < 2U; ++half) {
        GlobalTensor<bfloat16_t> kGm;
        kGm.SetGlobalBuffer(kHatAll + static_cast<uint64_t>(half * 32U) * d, 32U * d);
        DataCopy(ub.bfTmp, kGm, 32U * d);
        BinaryRepeatParams bSubL{1, 1, 1, 16, 0, 16};
        Sub(ub.work2, ub.gRef, ub.gCum[half * 32U * d], 64, 32, bSubL);
        Sub(ub.work2[64], ub.gRef[64], ub.gCum[half * 32U * d + 64U], 64, 32, bSubL);
        PipeBarrier<PIPE_ALL>();
        Cast(ub.work1, ub.bfTmp, RoundMode::CAST_NONE, 32U * d);
        Mins(ub.work2, ub.work2, 80.0f, 32U * d);
        PipeBarrier<PIPE_V>();
        Exp(ub.work2, ub.work2, 32U * d);
        PipeBarrier<PIPE_V>();
        Mul(ub.work1, ub.work1, ub.work2, 32U * d);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<float> kgGm;
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_KG) +
                                 static_cast<uint64_t>(half * 32U) * d,
                             32U * d);
        DataCopy(kgGm, ub.work1, 32U * d);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }
}

__aicore__ inline void RunDecodeBlock3APrep(const DecodeTask &task, uint32_t a, uint32_t base,
                                            uint32_t rLoc0, uint32_t mBlk, uint32_t qRowOff,
                                            uint32_t scLhsM, GM_ADDR laneBase,
                                            const HyperMegaKdaDecodeTilingData *t,
                                            __gm__ bfloat16_t *tailQkvAll, DecodeAivBuffers &ub) {
  const uint32_t r0 = task.r0;
  __gm__ float *ccBase = task.ccBase;
  const uint32_t d = t->headDim;
  auto &gCum = ub.gCum;
  auto &work1 = ub.work1;
  auto &work2 = ub.work2;
  auto &bfTmp = ub.bfTmp;
  auto &gRef = ub.gRef;
  const float scale = BitsToFloat(t->scaleBits);
  __gm__ bfloat16_t *qHatAll = tailQkvAll + (task.shIdx * 3ULL + 0ULL) * 67ULL * d + 3ULL * d;
  __gm__ bfloat16_t *kHatAll = tailQkvAll + (task.shIdx * 3ULL + 1ULL) * 67ULL * d + 3ULL * d;
  (void)r0;

  // 3A. Prepare active-row scLhs, scQg, k_rhs_diag[rLoc0..rLoc1], and (only if a>=1 && rLoc0==0) k_rhs_off
  Adds(gRef, gCum[base * d], 0.0f, d);
  PipeBarrier<PIPE_V>();
  {
    GlobalTensor<bfloat16_t> qGm, kGm;
    qGm.SetGlobalBuffer(qHatAll + static_cast<uint64_t>(base + rLoc0) * d, mBlk * d);
    kGm.SetGlobalBuffer(kHatAll + static_cast<uint64_t>(base + rLoc0) * d, mBlk * d);
    DataCopy(bfTmp[0], qGm, mBlk * d);
    DataCopy(bfTmp[16U * d], kGm, mBlk * d);
    PipeBarrier<PIPE_ALL>();

    // work3 = qFp_blk (mBlk x d), work2[0..16*d] = kFp_blk (mBlk x d)
    Cast(ub.work3, bfTmp[0], RoundMode::CAST_NONE, mBlk * d);
    Cast(work2[0], bfTmp[16U * d], RoundMode::CAST_NONE, mBlk * d);

    // scQg[rLoc0..rLoc1] = qFp_blk * scale * exp(min(gCum[base+rLoc0..], 80.0f))
    Mins(work2[16U * d], gCum[(base + rLoc0) * d], 80.0f, mBlk * d);
    PipeBarrier<PIPE_V>();
    Exp(work2[16U * d], work2[16U * d], mBlk * d);
    PipeBarrier<PIPE_V>();
    Mul(work1[0], ub.work3, work2[16U * d], mBlk * d);
    PipeBarrier<PIPE_V>();
    Muls(work1[0], work1[0], scale, mBlk * d);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> qgGm;
    qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_QG) +
                             static_cast<uint64_t>(rLoc0) * d,
                         mBlk * d);
    DataCopy(qgGm, work1[0], mBlk * d);
    PipeBarrier<PIPE_ALL>();

    // s2 = exp(clamp(gCum[base+rLoc0..] - gRef, -76.0f, 40.0f))
    BinaryRepeatParams bSub{1, 1, 1, 16, 16, 0};
    Sub(work2[16U * d], gCum[(base + rLoc0) * d], gRef, 64, static_cast<uint8_t>(mBlk), bSub);
    Sub(work2[16U * d + 64U], gCum[(base + rLoc0) * d + 64U], gRef[64], 64, static_cast<uint8_t>(mBlk), bSub);
    PipeBarrier<PIPE_V>();
    Mins(work2[16U * d], work2[16U * d], 40.0f, mBlk * d);
    PipeBarrier<PIPE_V>();
    Maxs(work2[16U * d], work2[16U * d], -76.0f, mBlk * d);
    PipeBarrier<PIPE_V>();
    Exp(work2[16U * d], work2[16U * d], mBlk * d);
    PipeBarrier<PIPE_V>();

    // scLhs: [0..mBlk-1] = -k * s2, [qRowOff..qRowOff+mBlk-1] = q * s2
    Duplicate(work1[0], 0.0f, scLhsM * d);
    PipeBarrier<PIPE_V>();
    Mul(work1[0], work2[0], work2[16U * d], mBlk * d);
    Mul(work1[qRowOff * d], ub.work3, work2[16U * d], mBlk * d);
    PipeBarrier<PIPE_V>();
    Muls(work1[0], work1[0], -1.0f, mBlk * d);
    Div(work2[16U * d], work2[0], work2[16U * d], mBlk * d);  // k_rhs_diag = k / s2 (exact!)
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<float> lhsGm, rhsDgGm;
    lhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_LHS), scLhsM * d);
    rhsDgGm.SetGlobalBuffer(ccBase + CC_OFF_KRHS_DIAG + static_cast<uint64_t>(rLoc0) * d, mBlk * d);
    DataCopy(lhsGm, work1[0], scLhsM * d);
    DataCopy(rhsDgGm, work2[16U * d], mBlk * d);
    PipeBarrier<PIPE_ALL>();
  }

  // Compute k_rhs_off[0..16a-1] ONLY ONCE when entering block a (rLoc0 == 0)!
  if (a >= 1U && rLoc0 == 0U) {
    const uint32_t cols = a * 16U;
    for (uint32_t j0 = 0; j0 < cols; j0 += 32U) {
      const uint32_t cur = (j0 + 32U <= cols) ? 32U : (cols - j0);
      GlobalTensor<bfloat16_t> kOffGm;
      kOffGm.SetGlobalBuffer(kHatAll + static_cast<uint64_t>(j0) * d, cur * d);
      DataCopy(bfTmp, kOffGm, cur * d);
      BinaryRepeatParams bSubB{1, 1, 1, 16, 0, 16};
      Sub(work2, gRef, gCum[j0 * d], 64, static_cast<uint8_t>(cur), bSubB);
      Sub(work2[64], gRef[64], gCum[j0 * d + 64U], 64, static_cast<uint8_t>(cur), bSubB);
      PipeBarrier<PIPE_ALL>();
      Cast(work1, bfTmp, RoundMode::CAST_NONE, cur * d);
      Maxs(work2, work2, -40.0f, cur * d);
      PipeBarrier<PIPE_V>();
      Exp(work2, work2, cur * d);
      PipeBarrier<PIPE_V>();
      Mul(work1, work1, work2, cur * d);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> rhsOffGm;
      rhsOffGm.SetGlobalBuffer(ccBase + CC_OFF_KRHS_OFF + static_cast<uint64_t>(j0) * d, cur * d);
      DataCopy(rhsOffGm, work1, cur * d);
      PipeBarrier<PIPE_ALL>();
    }
  }

  // Signal AIC: Intra inputs ready!
}

__aicore__ inline void RunDecodeBlock3BMask(const DecodeTask &task, uint32_t a, uint32_t base,
                                            uint32_t rLoc0, uint32_t mBlk, uint32_t qRowOff,
                                            uint32_t scLhsM, uint32_t betaBlkOff, GM_ADDR laneBase,
                                            const HyperMegaKdaDecodeTilingData *t, DecodeAivBuffers &ub) {
  __gm__ float *ccBase = task.ccBase;
  const uint32_t C = t->chunkSize;
  const float scale = BitsToFloat(t->scaleBits);
  // 3B. Mask & scale mBlk rows into chunk_cache[CC_OFF_AKK] and scAqk
  {
    const uint32_t offCols = a * 16U;
    // Load scIntraDiag (scLhsM x 16) -> work2[0..511], scIntraOff (scLhsM x offCols) -> work2[512..]
    GlobalTensor<float> dgGm;
    dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_INTRA_DG), scLhsM * 16U);
    DataCopy(ub.work2[0], dgGm, scLhsM * 16U);
    if (a >= 1U) {
      GlobalTensor<float> offGm;
      offGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_INTRA_OFF), scLhsM * offCols);
      DataCopy(ub.work2[512U], offGm, scLhsM * offCols);
    }
    // Zero scAqk buffer (16 x 64 = 1024 floats in work3[0..1023]) & akkRows (mBlk x 64 in work1[0..1023])
    Duplicate(ub.work3[0], 0.0f, 1024U);
    Duplicate(ub.work1[0], 0.0f, mBlk * C);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t i = 0; i < mBlk; ++i) {
      const uint32_t rLoc = rLoc0 + i;
      const float betaVal = ub.betaVec.GetValue(betaBlkOff + i);
      // Diag 16 cols (exact maskStrict & maskIncl)
      Mul(ub.work1[i * C + base], ub.work2[i * 16U], ub.maskStrict[rLoc * 16U], 16U);
      Mul(ub.work3[rLoc * C + base], ub.work2[(qRowOff + i) * 16U], ub.maskIncl[rLoc * 16U], 16U);
      // Off-diag cols [0..offCols-1]
      if (a >= 1U) {
        Adds(ub.work1[i * C], ub.work2[512U + i * offCols], 0.0f, offCols);
        Adds(ub.work3[rLoc * C], ub.work2[512U + (qRowOff + i) * offCols], 0.0f, offCols);
      }
      PipeBarrier<PIPE_V>();
      Muls(ub.work1[i * C], ub.work1[i * C], betaVal, C);
      Muls(ub.work3[rLoc * C], ub.work3[rLoc * C], scale, C);
      PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<float> akkDstGm, aqkDstGm;
    akkDstGm.SetGlobalBuffer(ccBase + CC_OFF_AKK + static_cast<uint64_t>(base + rLoc0) * C, mBlk * C);
    aqkDstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_AQK), 16U * C);
    DataCopy(akkDstGm, ub.work1[0], mBlk * C);
    DataCopy(aqkDstGm, ub.work3[0], 16U * C);
    PipeBarrier<PIPE_ALL>();
  }

  // Signal AIC: A_kk & scAqk ready -> AIC runs TriInv + u, w, ws = w @ H
}

__aicore__ inline void RunDecodeBlock3DRmsNorm(const DecodeTask &task, uint32_t rLoc0, uint32_t mBlk,
                                               uint32_t tokBlk0, GM_ADDR laneBase,
                                               const HyperMegaKdaDecodeTilingData *t,
                                               __gm__ bfloat16_t *gNewAll, __gm__ bfloat16_t *outAll,
                                               DecodeAivBuffers &ub) {
  const uint32_t h = task.h;
  const uint32_t d = t->headDim;
  const uint32_t totalHeadDim = t->numHeads * d;
  const float eps = BitsToFloat(t->normEpsBits);
  const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(d));
  auto &wNormFp = ub.wNormFp;
  auto &bfTmp = ub.bfTmp;
  auto &normVec = ub.normVec;
  auto &normBrcb = ub.normBrcb;
  auto &outBfSmall = ub.outBfSmall;
  // 3D. Active-row GatedRMSNorm (ONLY mBlk rows, reads g_new directly!) -> o_normed_out
    const uint32_t bt = (mBlk + 7U) & ~7U;  // 8 or 16
    GlobalTensor<bfloat16_t> oGm;
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(laneBase + L_OFF_O) +
                            static_cast<uint64_t>(rLoc0) * d,
                        mBlk * d);
    DataCopy(bfTmp[0], oGm, mBlk * d);
    for (uint32_t i = 0; i < mBlk; ++i) {
      GlobalTensor<bfloat16_t> gGm;
      gGm.SetGlobalBuffer(gNewAll + static_cast<uint64_t>(tokBlk0 + i) * totalHeadDim +
                              static_cast<uint64_t>(h) * d,
                          d);
      DataCopy(bfTmp[(16U + i) * d], gGm, d);
    }
    if (mBlk < bt) {
      Duplicate(bfTmp[mBlk * d].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0U), (bt - mBlk) * d);
      Duplicate(bfTmp[(16U + mBlk) * d].ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0U), (bt - mBlk) * d);
    }
    PipeBarrier<PIPE_ALL>();

    LocalTensor<float> oFp = ub.work1[0];
    LocalTensor<float> gFp = ub.work2[0];
    LocalTensor<float> tmp = ub.work2[16U * d];
    Cast(oFp, bfTmp[0], RoundMode::CAST_NONE, bt * d);
    Cast(gFp, bfTmp[16U * d], RoundMode::CAST_NONE, bt * d);
    PipeBarrier<PIPE_V>();

    Mul(tmp, oFp, oFp, bt * d);
    Muls(gFp, gFp, -1.0f, bt * d);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
    Add(tmp, tmp, tmp[64], 64, static_cast<uint8_t>(bt), foldP);
    Mins(gFp, gFp, 80.0f, bt * d);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(normVec, tmp, 64, static_cast<int32_t>(bt), 1, 1, 16);
    Maxs(gFp, gFp, -80.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Muls(normVec, normVec, invD, bt);
    Exp(gFp, gFp, bt * d);
    PipeBarrier<PIPE_V>();
    Adds(normVec, normVec, eps, bt);
    Adds(gFp, gFp, 1.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Sqrt(normVec, normVec, bt);
    Duplicate(tmp, 1.0f, bt * d);
    PipeBarrier<PIPE_V>();
    Div(normVec, tmp, normVec, bt);
    Div(gFp, tmp, gFp, bt * d);
    PipeBarrier<PIPE_V>();
    Cast(bfTmp[16U * d], gFp, RoundMode::CAST_RINT, bt * d);
    PipeBarrier<PIPE_V>();
    Brcb(normBrcb, normVec, static_cast<uint8_t>(bt / 8U), {1, 8});
    Cast(gFp, bfTmp[16U * d], RoundMode::CAST_NONE, bt * d);
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
    Mul(oFp, oFp, normBrcb, 64, static_cast<uint8_t>(bt), scaleP);
    Mul(oFp[64], oFp[64], normBrcb, 64, static_cast<uint8_t>(bt), scaleP);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
    Mul(oFp, oFp, wNormFp, 64, static_cast<uint8_t>(bt), wMul);
    Mul(oFp[64], oFp[64], wNormFp[64], 64, static_cast<uint8_t>(bt), wMul);
    PipeBarrier<PIPE_V>();

    Cast(outBfSmall, oFp, RoundMode::CAST_RINT, bt * d);
    PipeBarrier<PIPE_V>();
    Cast(oFp, outBfSmall, RoundMode::CAST_NONE, bt * d);
    PipeBarrier<PIPE_V>();
    Mul(oFp, oFp, gFp, bt * d);
    PipeBarrier<PIPE_V>();
    Cast(outBfSmall, oFp, RoundMode::CAST_RINT, bt * d);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t i = 0; i < mBlk; ++i) {
      GlobalTensor<bfloat16_t> dRowGm;
      dRowGm.SetGlobalBuffer(outAll + static_cast<uint64_t>(tokBlk0 + i) * totalHeadDim +
                                 static_cast<uint64_t>(h) * d,
                             d);
      DataCopy(dRowGm, outBfSmall[i * d], d);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunDecodeStage4Commit(const DecodeTask &task, GM_ADDR laneBase,
                                             const HyperMegaKdaDecodeTilingData *t,
                                             __gm__ bfloat16_t *tailQkvAll, __gm__ float *hPoolAll,
                                             DecodeAivBuffers &ub) {
  const bool isCommit = task.isCommit;
  const uint64_t shIdx = task.shIdx;
  __gm__ float *ccBase = task.ccBase;
  const uint32_t d = t->headDim;
  const uint32_t C = t->chunkSize;
  if (isCommit) {
    // expGLast = exp(min(gCum[63], 80.0f)) in gRef
    Mins(ub.gRef, ub.gCum[(C - 1U) * d], 80.0f, d);
    PipeBarrier<PIPE_V>();
    Exp(ub.gRef, ub.gRef, d);
    PipeBarrier<PIPE_ALL>();

    __gm__ float *dsPtr = reinterpret_cast<__gm__ float *>(laneBase + L_OFF_DS);
    for (uint32_t half = 0; half < 2U; ++half) {
      const uint32_t sRowOff = half * 64U;
      GlobalTensor<float> hGm, dsGm;
      hGm.SetGlobalBuffer(hPoolAll + (shIdx * d + sRowOff) * d, 64U * d);
      dsGm.SetGlobalBuffer(dsPtr + static_cast<uint64_t>(sRowOff) * d, 64U * d);
      DataCopy(ub.gTmp, hGm, 64U * d);
      DataCopy(ub.work1, dsGm, 64U * d);
      PipeBarrier<PIPE_ALL>();

      Brcb(ub.normBrcb, ub.gRef[sRowOff], 8U, {1, 8});
      PipeBarrier<PIPE_V>();
      BinaryRepeatParams sScale{1, 1, 0, 16, 16, 1};
      Mul(ub.gTmp, ub.gTmp, ub.normBrcb, 64, 64, sScale);
      Mul(ub.gTmp[64], ub.gTmp[64], ub.normBrcb, 64, 64, sScale);
      PipeBarrier<PIPE_V>();
      Add(ub.gTmp, ub.gTmp, ub.work1, 64U * d);
      PipeBarrier<PIPE_ALL>();
      DataCopy(hGm, ub.gTmp, 64U * d);
      PipeBarrier<PIPE_ALL>();
    }

    // Zero chunk_cache (GVAL, VB, KBG, VN, M, AKK) for next chunk!
    Duplicate(ub.work1, 0.0f, C * d);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> zGm;
    zGm.SetGlobalBuffer(ccBase + CC_OFF_GVAL, C * d);
    DataCopy(zGm, ub.work1, C * d);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_VB, C * d);
    DataCopy(zGm, ub.work1, C * d);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_KBG, C * d);
    DataCopy(zGm, ub.work1, C * d);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_VN, C * d);
    DataCopy(zGm, ub.work1, C * d);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_M, C * C);
    DataCopy(zGm, ub.work1, C * C);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_AKK, C * C);
    DataCopy(zGm, ub.work1, C * C);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_KRHS_DIAG, 16U * d);
    DataCopy(zGm, ub.work1, 16U * d);
    zGm.SetGlobalBuffer(ccBase + CC_OFF_KRHS_OFF, 48U * d);
    DataCopy(zGm, ub.work1, 48U * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunDecodeSinglePhaseAiv(uint32_t wid, GM_ADDR *in, GM_ADDR config,
                                               const HyperMegaKdaDecodeTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t sub = wid & 1U;
    const uint32_t B = t->batchSize;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = B * numPairs;

    GM_ADDR coreBase = in[DEC_IDX_WORKSPACE] + static_cast<uint64_t>(core) * t->coreScratchBytes;
    GM_ADDR laneBase = coreBase + static_cast<uint64_t>(sub) * L_LANE_BYTES;
    __gm__ bfloat16_t *tailQkvAll = reinterpret_cast<__gm__ bfloat16_t *>(in[DEC_IDX_TAIL_QKV]);
    __gm__ float *hPoolAll = reinterpret_cast<__gm__ float *>(in[DEC_IDX_H_POOL]);
    __gm__ bfloat16_t *outAll = reinterpret_cast<__gm__ bfloat16_t *>(in[DEC_IDX_OUT]);
    __gm__ bfloat16_t *gNewAll = reinterpret_cast<__gm__ bfloat16_t *>(in[DEC_IDX_G_NEW]);
    __gm__ bfloat16_t *fbNewAll = reinterpret_cast<__gm__ bfloat16_t *>(in[DEC_IDX_FB_NEW]);

    if (!ValidateDecodeBatchMeta(in, t)) {
      AscendC::Trap();
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    DecodeAivBuffers ub = InitDecodeAivState(pipe, buf, sub, d, C, coreBase, in);

    auto dispatch = [&](MulticoreRuntime::TaskType stage, uint32_t job) __aicore__ {
      if (stage != MulticoreRuntime::TaskType::TASK_KDA_DECODE || job >= totalJobs) {
        AscendC::Trap();
      }
      const uint32_t b = job / numPairs;
      const uint32_t pair = job % numPairs;
      DecodeTask task{};
      if (!LoadDecodeTask(b, pair, (pair << 1) + sub, in, t, &task)) {
        AscendC::Trap();
      }
      RunDecodeStage1ShortConv(task, in, t, tailQkvAll, ub);
      RunDecodeStage2GateCumsum(task, in, t, fbNewAll, ub);
      RunDecodeStage2WritePrep(task, laneBase, t, tailQkvAll, ub);

      const uint32_t r0 = task.r0;
      const uint32_t r1 = task.r1;
      const uint32_t tok0 = task.tok0;
      __gm__ float *ccBase = task.ccBase;
      auto &work1 = ub.work1;
      auto &work2 = ub.work2;
      for (uint32_t a = task.aStart; a <= task.aEnd; ++a) {
  const uint32_t base = a * 16U;
  const uint32_t rLoc0 = (r0 > base) ? (r0 - base) : 0U;
  const uint32_t rLoc1 = (r1 < base + 15U) ? (r1 - base) : 15U;
  const uint32_t mBlk = rLoc1 - rLoc0 + 1U;
  const uint32_t scLhsM = (mBlk <= 8U) ? 16U : 32U;
  const uint32_t qRowOff = scLhsM >> 1;
  const uint32_t tokBlk0 = tok0 + (base + rLoc0 - r0);
        const uint32_t betaBlkOff = (base + rLoc0) - r0;
        RunDecodeBlock3APrep(task, a, base, rLoc0, mBlk, qRowOff, scLhsM, laneBase, t, tailQkvAll, ub);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(1);
        RunDecodeBlock3BMask(task, a, base, rLoc0, mBlk, qRowOff, scLhsM, betaBlkOff, laneBase, t, ub);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(3);
  // 3C. Compute vn[base+rLoc0 .. base+rLoc1] = u - ws (ONLY mBlk rows!) -> chunk_cache[CC_OFF_VN]
  {
    GlobalTensor<float> uGm, wsGm, vnGm;
    uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_U) +
                            static_cast<uint64_t>(rLoc0) * d,
                        mBlk * d);
    wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_WS) +
                             static_cast<uint64_t>(rLoc0) * d,
                         mBlk * d);
    vnGm.SetGlobalBuffer(ccBase + CC_OFF_VN + static_cast<uint64_t>(base + rLoc0) * d, mBlk * d);
    DataCopy(work1[0], uGm, mBlk * d);
    DataCopy(work2[0], wsGm, mBlk * d);
    PipeBarrier<PIPE_ALL>();
    Sub(work1[0], work1[0], work2[0], mBlk * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(vnGm, work1[0], mBlk * d);
    PipeBarrier<PIPE_ALL>();
  }

  // Signal AIC: vn ready -> AIC runs qg@H + A_qk@vn -> scO (+ ds if isCommit && a==aEnd)
        CrossCoreSetFlag<0x2, PIPE_MTE3>(4);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(5);
        RunDecodeBlock3DRmsNorm(task, rLoc0, mBlk, tokBlk0, laneBase, t, gNewAll, outAll, ub);
      }
      RunDecodeStage4Commit(task, laneBase, t, tailQkvAll, hPoolAll, ub);
    };
    const auto stage = MulticoreRuntime::TaskType::TASK_KDA_DECODE;
    const MulticoreRuntime::MixedPipelinePlan expected{&stage, 1U, totalJobs};
    MulticoreRuntime::RunMixedPipeline(config, t->runtimeConfigBytes, t->numCubeCores, wid, expected, dispatch);
    pipe.Destroy();
  }
}

// ---------------------------------------------------------------------------
// Single-Phase Independent Per-Core AIC Worker (L1-pinned H0 & H1, ZERO SyncAll!)
// ---------------------------------------------------------------------------
struct DecodeAicPipe {
  KdaRawCubePipe cube;
  LocalTensor<float> l1H0;
  LocalTensor<float> l1H1;
  LocalTensor<float> l1A;
  LocalTensor<float> l1B;
  LocalTensor<float> l1Tmp;
  LocalTensor<float> l1Eye;
  LocalTensor<float> l1Work;
  LocalTensor<float> A;
  LocalTensor<float> B0;
  LocalTensor<float> C0;
};

__aicore__ inline void RunDecodeAicPhase1Intra(DecodeAicPipe &cp, uint32_t a, uint32_t scLhsM,
                                               uint32_t d, uint64_t slot, uint32_t pair,
                                               uint32_t H, GM_ADDR coreBase, __gm__ float *ccAll) {
  auto &cube = cp.cube;
  auto &l1A = cp.l1A;
  auto &l1B = cp.l1B;
  auto &A = cp.A;
  auto &B0 = cp.B0;
  auto &C0 = cp.C0;
  // 1. Wait Intra inputs -> run active-row Intra GEMMs (1 or 2 tiny tiles per lane!)
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
  for (uint32_t lane = 0; lane < 2U; ++lane) {
    const uint32_t h = (pair << 1) + lane;
    const uint64_t shIdx = slot * H + h;
    GM_ADDR laneBase = coreBase + static_cast<uint64_t>(lane) * L_LANE_BYTES;
    __gm__ float *ccBase = ccAll + shIdx * CC_STRIDE_FLOATS;
    __gm__ float *lhsPtr = reinterpret_cast<__gm__ float *>(laneBase + L_OFF_LHS);
    if (a >= 1U) {
      RunIntraTileFp32(cube, l1A, l1B, A, B0, C0, lhsPtr, ccBase + CC_OFF_KRHS_OFF,
                       reinterpret_cast<__gm__ float *>(laneBase + L_OFF_INTRA_OFF), scLhsM, a * 16U, d);
    }
    RunIntraTileFp32(cube, l1A, l1B, A, B0, C0, lhsPtr, ccBase + CC_OFF_KRHS_DIAG,
                     reinterpret_cast<__gm__ float *>(laneBase + L_OFF_INTRA_DG), scLhsM, 16U, d);
  }
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);
}

__aicore__ inline void RunDecodeAicPhase2LaneTriInv(DecodeAicPipe &cp, uint32_t a, uint32_t base,
                                                    uint32_t C, GM_ADDR laneBase, __gm__ float *ccBase) {
  auto &cube = cp.cube;
  auto &l1A = cp.l1A;
  auto &l1B = cp.l1B;
  auto &l1Tmp = cp.l1Tmp;
  GlobalTensor<float> akkGm, mGm, work16Gm, tmpGm;
  akkGm.SetGlobalBuffer(ccBase + CC_OFF_AKK, C * C);
  mGm.SetGlobalBuffer(ccBase + CC_OFF_M, C * C);
  work16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_WORK16), 1024);
  tmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_TMP32), 1024);
  // 2A. Exact Block-a Triangular Inverse
  {
    GlobalTensor<float> akkDiagGm, mDiagGm;
    akkDiagGm.SetGlobalBuffer(ccBase + CC_OFF_AKK + static_cast<uint64_t>(base) * C + base, 16U * C);
    mDiagGm.SetGlobalBuffer(ccBase + CC_OFF_M + static_cast<uint64_t>(base) * C + base, 16U * C);
    cube.CopyGmToL1NzFp32(l1A, akkDiagGm, 16, 16, C, 16);
    cube.WaitMte2ToMte1();
    InvertDiag16LocalToGmFp32(cube, l1A, cp.l1Eye, cp.l1Work, work16Gm, mDiagGm, C);
    PipeBarrier<PIPE_ALL>();
  }

  if (a == 1U) {
    GlobalTensor<float> m11Gm, a10Gm, m00Gm, m10Gm;
    m11Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 16U * C + 16U, 16U * C);
    a10Gm.SetGlobalBuffer(ccBase + CC_OFF_AKK + 16U * C, 16U * C);
    m00Gm.SetGlobalBuffer(ccBase + CC_OFF_M, 16U * C);
    m10Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 16U * C, 16U * C);
    cube.CopyGmToL1NzFp32(l1A, m11Gm, 16, 16, C, 16);
    cube.CopyGmToL1NzFp32(l1B, a10Gm, 16, 16, C, 16);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1A, l1B, tmpGm, 16, 16, 16, 16);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Tmp, tmpGm, 16, 16, 16, 16);
    cube.CopyGmToL1NzFp32(l1B, m00Gm, 16, 16, C, 16);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1Tmp, l1B, m10Gm, 16, 16, 16, C);
    PipeBarrier<PIPE_ALL>();
  } else if (a == 2U) {
    GlobalTensor<float> m22Gm, a201Gm, mTopGm, m201Gm;
    m22Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 32U * C + 32U, 16U * C);
    a201Gm.SetGlobalBuffer(ccBase + CC_OFF_AKK + 32U * C, 16U * C);
    mTopGm.SetGlobalBuffer(ccBase + CC_OFF_M, 32U * C);
    m201Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 32U * C, 16U * C);
    cube.CopyGmToL1NzFp32(l1A, m22Gm, 16, 16, C, 16);
    cube.CopyGmToL1NzFp32(l1B, a201Gm, 16, 32, C, 16);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1A, l1B, tmpGm, 16, 32, 16, 32);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Tmp, tmpGm, 16, 32, 32, 16);
    cube.CopyGmToL1NzFp32(l1B, mTopGm, 32, 32, C, 32);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1Tmp, l1B, m201Gm, 16, 32, 32, C);
    PipeBarrier<PIPE_ALL>();
  } else if (a == 3U) {
    // M_32 = (M_33 @ A_32) @ M_22
    GlobalTensor<float> m33Gm, a32Gm, m22Gm, m32Gm;
    m33Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 48U * C + 48U, 16U * C);
    a32Gm.SetGlobalBuffer(ccBase + CC_OFF_AKK + 48U * C + 32U, 16U * C);
    m22Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 32U * C + 32U, 16U * C);
    m32Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 48U * C + 32U, 16U * C);
    cube.CopyGmToL1NzFp32(l1A, m33Gm, 16, 16, C, 16);
    cube.CopyGmToL1NzFp32(l1B, a32Gm, 16, 16, C, 16);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1A, l1B, tmpGm, 16, 16, 16, 16);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Tmp, tmpGm, 16, 16, 16, 16);
    cube.CopyGmToL1NzFp32(l1B, m22Gm, 16, 16, C, 16);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1Tmp, l1B, m32Gm, 16, 16, 16, C);
    PipeBarrier<PIPE_ALL>();

    // M_3[0:32] = ([M_32, M_33] @ [[A_20, A_21], [A_30, A_31]]) @ M_top
    GlobalTensor<float> m323Gm, aBotGm, mTopGm, m301Gm;
    m323Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 48U * C + 32U, 16U * C);
    aBotGm.SetGlobalBuffer(ccBase + CC_OFF_AKK + 32U * C, 32U * C);
    mTopGm.SetGlobalBuffer(ccBase + CC_OFF_M, 32U * C);
    m301Gm.SetGlobalBuffer(ccBase + CC_OFF_M + 48U * C, 16U * C);
    cube.CopyGmToL1NzFp32(l1A, m323Gm, 16, 32, C, 16);
    cube.CopyGmToL1NzFp32(l1B, aBotGm, 32, 32, C, 32);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1A, l1B, tmpGm, 16, 32, 32, 32);
    PipeBarrier<PIPE_ALL>();
    cube.CopyGmToL1NzFp32(l1Tmp, tmpGm, 16, 32, 32, 16);
    cube.CopyGmToL1NzFp32(l1B, mTopGm, 32, 32, C, 32);
    cube.WaitMte2ToMte1();
    RunCompactMmadToGmFp32(cube, l1Tmp, l1B, m301Gm, 16, 32, 32, C);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunDecodeAicPhase2LaneUwWs(DecodeAicPipe &cp, uint32_t lane, uint32_t base,
                                                  uint32_t Kact, uint32_t C, uint32_t d,
                                                  uint64_t shIdx, bool hLoaded,
                                                  GM_ADDR laneBase, __gm__ float *ccBase,
                                                  __gm__ float *hPoolAll) {
  auto &cube = cp.cube;
  auto &l1A = cp.l1A;
  auto &l1B = cp.l1B;
  auto &A = cp.A;
  auto &B0 = cp.B0;
  auto &C0 = cp.C0;
  auto l1H = (lane == 0U) ? cp.l1H0 : cp.l1H1;
  GlobalTensor<float> vbGm, kbgGm, uGm, wGm, wsGm;
  // 2B. Active-block 16-row u = M_blk @ vb, w = M_blk @ kbg
  GlobalTensor<float> mBlkGm;
  mBlkGm.SetGlobalBuffer(ccBase + CC_OFF_M + static_cast<uint64_t>(base) * C, 16U * C);
  vbGm.SetGlobalBuffer(ccBase + CC_OFF_VB, Kact * d);
  kbgGm.SetGlobalBuffer(ccBase + CC_OFF_KBG, Kact * d);
  uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_U), 16U * d);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_W), 16U * d);
  wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_WS), 16U * d);

  cube.CopyGmToL1NzFp32(l1A, mBlkGm, 16, Kact, C, 16);
  cube.CopyGmToL1NzFp32(l1B, vbGm, Kact, d, d, Kact);
  if (!hLoaded) {
    GlobalTensor<float> hGm;
    hGm.SetGlobalBuffer(hPoolAll + shIdx * d * d, d * d);
    cube.CopyGmToL1NzFp32(l1H, hGm, d, d, d, d);
  }
  cube.WaitMte2ToMte1();

  cube.LoadL0A_NoT_Fp32(A, l1A, 16, Kact, 16);
  cube.LoadL0B_NoT_Fp32(B0, l1B, Kact, d, Kact, d);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B0, 16, d, Kact, true);
  cube.CopyGmToL1NzFp32(l1B, kbgGm, Kact, d, d, Kact);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(uGm, C0, 16, d, d);
  cube.WaitFixToM();

  cube.WaitMte2ToMte1();
  cube.LoadL0B_NoT_Fp32(B0, l1B, Kact, d, Kact, d);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B0, 16, d, Kact, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wGm, C0, 16, d, d);
  PipeBarrier<PIPE_ALL>();

  // 2C. ws = w_blk (16 x 128) @ H (128 x 128, pinned in l1H!)
  cube.CopyGmToL1NzFp32(l1A, wGm, 16, d, d, 16);
  cube.WaitMte2ToMte1();
  cube.LoadL0A_NoT_Fp32(A, l1A, 16, d, 16);
  cube.LoadL0B_NoT_Fp32(B0, l1H, d, d, d, d);
  cube.WaitMte1ToMte2();
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B0, 16, d, d, true);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(wsGm, C0, 16, d, d);
  cube.WaitFixToM();
}

__aicore__ inline void RunDecodeAicPhase3Output(DecodeAicPipe &cp, uint32_t a, uint32_t aEnd,
                                                uint32_t base, uint32_t Kact, uint32_t C, uint32_t d,
                                                uint64_t slot, uint32_t pair, uint32_t H,
                                                bool isCommit, GM_ADDR coreBase, __gm__ float *ccAll) {
  auto &cube = cp.cube;
  auto &l1A = cp.l1A;
  auto &l1B = cp.l1B;
  auto &A = cp.A;
  auto &l1Tmp = cp.l1Tmp;
  auto &B0 = cp.B0;
  auto &C0 = cp.C0;
  // 3. Wait vn -> exact L0C accumulation o = qg @ H + A_qk @ vn (+ ds if commit)
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4);
  for (uint32_t lane = 0; lane < 2U; ++lane) {
    const uint32_t h = (pair << 1) + lane;
    const uint64_t shIdx = slot * H + h;
    GM_ADDR laneBase = coreBase + static_cast<uint64_t>(lane) * L_LANE_BYTES;
    __gm__ float *ccBase = ccAll + shIdx * CC_STRIDE_FLOATS;
    auto l1H = (lane == 0U) ? cp.l1H0 : cp.l1H1;

    GlobalTensor<float> qgGm, aqkGm, vnGm;
    GlobalTensor<bfloat16_t> oGm;
    qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_QG), 16U * d);
    aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_AQK), 16U * C);
    vnGm.SetGlobalBuffer(ccBase + CC_OFF_VN, Kact * d);
    oGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(laneBase + L_OFF_O), 16U * d);

    cube.CopyGmToL1NzFp32(l1A, qgGm, 16, d, d, 16);
    cube.CopyGmToL1NzFp32(l1B, vnGm, Kact, d, d, Kact);
    cube.CopyGmToL1NzFp32(l1Tmp, aqkGm, 16, Kact, C, 16);
    cube.WaitMte2ToMte1();

    // C0 = qg (16 x 128) @ H (128 x 128, still in l1H!)
    cube.LoadL0A_NoT_Fp32(A, l1A, 16, d, 16);
    cube.LoadL0B_NoT_Fp32(B0, l1H, d, d, d, d);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B0, 16, d, d, true);
    cube.WaitMToMte1();

    // C0 += A_qk (16 x Kact) @ vn (Kact x 128) -> exact FP32 L0C -> BF16!
    cube.LoadL0A_NoT_Fp32(A, l1Tmp, 16, Kact, 16);
    cube.LoadL0B_NoT_Fp32(B0, l1B, Kact, d, Kact, d);
    cube.WaitMte1ToMte2();
    cube.WaitMte1ToM();
    cube.RunMmadFp32(C0, A, B0, 16, d, Kact, false);
    cube.WaitMToMte1();
    cube.WaitMToFix();
    cube.StoreBf16Gm(oGm, C0, 16, d, d);
    cube.WaitFixToM();

    // Conditional commit ds = kg^T (128 x 64) @ vn (64 x 128) — B0 already holds vn (64 x 128)!
    if (isCommit && a == aEnd) {
      GlobalTensor<float> kgGm, dsGm;
      kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_KG), C * d);
      dsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + L_OFF_DS), d * d);
      cube.CopyGmToL1NzFp32(l1A, kgGm, C, d, d, C);
      cube.WaitMte2ToMte1();
      cube.LoadL0A_Trans_Fp32(A, l1A, d, C, C, d);
      cube.WaitMte1ToMte2();
      cube.WaitMte1ToM();
      cube.RunMmadFp32(C0, A, B0, d, d, C, true);
      cube.WaitMToMte1();
      cube.WaitMToFix();
      cube.StoreFp32Gm(dsGm, C0, d, d, d);
      cube.WaitFixToM();
    }
  }
  CrossCoreSetFlag<0x2, PIPE_FIX>(5);
}

__aicore__ inline void RunDecodeSinglePhaseAic(uint32_t core, GM_ADDR *in, GM_ADDR config,
                                               const HyperMegaKdaDecodeTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t B = t->batchSize;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = B * numPairs;
    GM_ADDR coreBase = in[DEC_IDX_WORKSPACE] + static_cast<uint64_t>(core) * t->coreScratchBytes;
    __gm__ float *ccAll = reinterpret_cast<__gm__ float *>(in[DEC_IDX_CHUNK_CACHE]);
    __gm__ float *hPoolAll = reinterpret_cast<__gm__ float *>(in[DEC_IDX_H_POOL]);

    if (!ValidateDecodeBatchMeta(in, t)) {
      AscendC::Trap();
    }

    DecodeAicPipe cp{};
    cp.cube.Init(224 * 1024, 32 * 1024, 64 * 1024, 64 * 1024);
    cp.l1H0 = cp.cube.L1AtFp32(0);
    cp.l1H1 = cp.cube.L1AtFp32(64 * 1024);
    cp.l1A = cp.cube.L1AtFp32(128 * 1024);
    cp.l1B = cp.cube.L1AtFp32(160 * 1024);
    cp.l1Tmp = cp.cube.L1AtFp32(192 * 1024);
    cp.l1Eye = cp.cube.L1AtFp32(208 * 1024);
    cp.l1Work = cp.cube.L1AtFp32(212 * 1024);
    cp.A = cp.cube.L0AFp32();
    cp.B0 = cp.cube.L0BFp32();
    cp.C0 = cp.cube.L0C();

    CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    GlobalTensor<float> eyeGm;
    eyeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(coreBase + CORE_OFF_EYE), 256);
    cp.cube.CopyGmToL1NzFp32(cp.l1Eye, eyeGm, 16, 16, 16, 16);
    cp.cube.WaitMte2ToMte1();

    auto dispatch = [&](MulticoreRuntime::TaskType stage, uint32_t job) __aicore__ {
      if (stage != MulticoreRuntime::TaskType::TASK_KDA_DECODE || job >= totalJobs) {
        AscendC::Trap();
      }
      const uint32_t b = job / numPairs;
      const uint32_t pair = job % numPairs;
      DecodeTask task{};
      if (!LoadDecodeTask(b, pair, pair << 1, in, t, &task)) {
        AscendC::Trap();
      }
      bool hLoaded = false;
      for (uint32_t a = task.aStart; a <= task.aEnd; ++a) {
        const uint32_t base = a * 16U;
        const uint32_t rLoc0 = (task.r0 > base) ? (task.r0 - base) : 0U;
        const uint32_t rLoc1 = (task.r1 < base + 15U) ? (task.r1 - base) : 15U;
        const uint32_t mBlk = rLoc1 - rLoc0 + 1U;
        const uint32_t scLhsM = (mBlk <= 8U) ? 16U : 32U;
        const uint32_t Kact = (a + 1U) * 16U;
        RunDecodeAicPhase1Intra(cp, a, scLhsM, d, task.slot, pair, H, coreBase, ccAll);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(2);
        for (uint32_t lane = 0; lane < 2U; ++lane) {
          const uint32_t h = (pair << 1) + lane;
          const uint64_t shIdx = task.slot * H + h;
          GM_ADDR laneBase = coreBase + static_cast<uint64_t>(lane) * L_LANE_BYTES;
          __gm__ float *ccBase = ccAll + shIdx * CC_STRIDE_FLOATS;
          RunDecodeAicPhase2LaneTriInv(cp, a, base, C, laneBase, ccBase);
          RunDecodeAicPhase2LaneUwWs(cp, lane, base, Kact, C, d, shIdx, hLoaded, laneBase, ccBase, hPoolAll);
        }
        hLoaded = true;
        CrossCoreSetFlag<0x2, PIPE_FIX>(3);
        RunDecodeAicPhase3Output(cp, a, task.aEnd, base, Kact, C, d, task.slot, pair, H,
                                 task.isCommit, coreBase, ccAll);
      }
    };
    const auto stage = MulticoreRuntime::TaskType::TASK_KDA_DECODE;
    const MulticoreRuntime::MixedPipelinePlan expected{&stage, 1U, totalJobs};
    MulticoreRuntime::RunMixedPipeline(config, t->runtimeConfigBytes, t->numCubeCores, core, expected, dispatch);
    cp.cube.Destroy();
  }
}

__aicore__ inline void RunBatchedDecode(uint32_t blockIdx, GM_ADDR *in, GM_ADDR config,
                                                const HyperMegaKdaDecodeTilingData *t) {
  if ASCEND_IS_AIV {
    RunDecodeSinglePhaseAiv(blockIdx, in, config, t);
  }
  if ASCEND_IS_AIC {
    RunDecodeSinglePhaseAic(blockIdx, in, config, t);
  }
}

}  // namespace MulticoreKdaDecode

#endif  // HYPER_MEGA_KDA_DECODE_FAST_H

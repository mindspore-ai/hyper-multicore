// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MEGA_KDA_BWD_COMMON_H
#define HYPER_MEGA_KDA_BWD_COMMON_H

#include "kernel_operator.h"
#include "bwd_param_layout.h"
#include "lib/matmul_intf.h"
#include "common/mega_kda/kda_cube_raw.h"
#include "common/mega_kda/shmem_rma.h"
#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/zero_transition.h"
#include "data_plane/sync.h"

// Standalone source analysis lacks CANN headers; mirror their device-side macros.
// Keep the vendor definitions whenever present, including the CPU-debug variants.
#ifndef ASCEND_IS_AIV
#define ASCEND_IS_AIV constexpr(g_coreType == AscendC::AIV)
#endif
#ifndef ASCEND_IS_AIC
#define ASCEND_IS_AIC constexpr(g_coreType == AscendC::AIC)
#endif

namespace MulticoreKdaBwd {

using namespace AscendC;  // NOLINT(build/namespaces)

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
constexpr uint64_t BWDH_OFF_DVN         = 128ULL * 1024ULL;   // 64*128*4  = 32 KB (FP32)
constexpr uint64_t BWDH_OFF_DHDELTA_NEG = 160ULL * 1024ULL;   // 128*128*4 = 64 KB (FP32, w^T @ dv_new)
constexpr uint64_t BWDH_CORE_BYTES   = 512ULL * 1024ULL;

// Phase B2 double-buffered L2 ring (384 KB/lane in wsBwdRingOff + 128 KB/lane in wsBwdHScratchOff)
// True FP32 Cube strip outputs (TQBK/TKNEG) paired with FP32 Cube operands (KREF/QKBREF)
// conserve sum(dG_intra)=0 to FP32 precision without BF16 quantization error!
constexpr uint64_t BWDR_SCRATCH_LANE_BYTES = 128ULL * 1024ULL;
constexpr uint64_t BWDR_SCRATCH_KREF       = 0ULL;             // (96+64)*128*4 = 80 KB (FP32)
constexpr uint64_t BWDR_SCRATCH_QKBREF_OFF = 80ULL * 1024ULL;  // 96*128*4      = 48 KB (FP32)

constexpr uint64_t BWDR_OFF_DKBG        = 0ULL;                // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_DVBETA      = 32ULL * 1024ULL;     // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_QKBREF_DIAG = 64ULL * 1024ULL;     // 128*128*4     = 64 KB (FP32, parallel w/ WY)
constexpr uint64_t BWDR_OFF_DAKKRAW     = 128ULL * 1024ULL;    // 64*64*4       = 16 KB (ReWY: dvb @ vNew^T, aliases TQBK)
constexpr uint64_t BWDR_OFF_TQBK        = 128ULL * 1024ULL;    // (96+128)*128*4 = 112 KB (FP32, [128K, 240K))
constexpr uint64_t BWDR_OFF_TKNEG       = 240ULL * 1024ULL;    // (96+64)*128*4  = 80 KB (FP32, [240K, 320K))
constexpr uint64_t BWDR_OFF_DASTRIP     = 320ULL * 1024ULL;    // (3072+2048)*4  = 20 KB (FP32, [320K, 340K))
constexpr uint64_t BWDR_OFF_MIXED_DAKK  = 340ULL * 1024ULL;    // 4*256*4        = 4 KB  (FP32, [340K, 344K))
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

// Separate from the forward wave signals and the invocation barrier lines.
constexpr uint32_t BWD_PREFIX_SIGNAL_MIN = 1536U;
constexpr uint32_t FWD_PREFIX_WAVE_BASE = 256U;

__aicore__ inline uint32_t BwdPrefixSignalBase(const HyperMegaKdaGradTilingData *t) {
  const uint32_t forwardEnd = FWD_PREFIX_WAVE_BASE + 2U * t->numHeads * (t->scanRounds + 2U);
  return forwardEnd > BWD_PREFIX_SIGNAL_MIN ? forwardEnd : BWD_PREFIX_SIGNAL_MIN;
}

__aicore__ inline bool IsBwdPrefixWaves(const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t H = t->numHeads;
  const bool isPrefix = (t->cpMode == 2U);
  const uint64_t eventLines = t->eventCounterBytes / 64U;
  const uint64_t prefixLines = BwdPrefixSignalBase(t) + 2ULL * H * t->scanRounds + 2ULL * (cp + 1U);
  return isPrefix && cp > 1U && t->headDim == 128U && t->chunkSize == 64U && eventLines >= prefixLines;
}

__aicore__ inline bool UseB1SplitTail(const HyperMegaKdaGradTilingData *t, bool prefixWaves) {
  const uint32_t numCube = t->numCubeCores;
  const uint32_t H = t->numHeads;
  return prefixWaves && (H > numCube) && (3U * (H - numCube) <= numCube) &&
         (t->headDim == 128U) && (t->chunkSize == 64U);
}

__aicore__ inline ParamGradLayout GetParamGradLayout(const HyperMegaKdaGradTilingData *t) {
  return MakeParamGradLayout(t->numHeads, t->numChunks, t->numCubeCores,
                             t->hasLowerBound != 0U, BitsToFloatBwd(t->lowerBoundBits));
}

// ---------------------------------------------------------------------------
// SHMEM helpers (generation-separated dissemination barrier + put_signal)
// ---------------------------------------------------------------------------
__aicore__ inline int32_t BwdShmemGenBarrier(uint32_t wid, GM_ADDR evBuf, uint64_t eventCounterBytes,
                                             uint32_t cpSize, uint32_t cpRank, bool isCompletion) {
  if (wid == 0U && cpSize > 1U) {
    return MegaKdaShmem::GenBarrier(evBuf, eventCounterBytes, cpSize, cpRank, isCompletion);
  }
  return 1;
}

__aicore__ inline int32_t BwdShmemAdvanceOrInitBarrier(uint32_t wid, GM_ADDR evBuf, uint64_t eventCounterBytes,
                                                       uint32_t cpSize, uint32_t cpRank) {
  if (wid == 0U && cpSize > 1U) {
    return MegaKdaShmem::AdvanceOrInitBarrier(evBuf, eventCounterBytes, cpSize, cpRank);
  }
  return 1;
}

__aicore__ inline int32_t BwdReadReadyGen(uint32_t wid, GM_ADDR evBuf, uint64_t eventCounterBytes, uint32_t cpSize) {
  (void)wid;
  return MegaKdaShmem::ReadReadyGen(evBuf, eventCounterBytes, cpSize);
}

__aicore__ inline void BwdShmemPutSet(GM_ADDR recvBuf, GM_ADDR sendBuf, GM_ADDR evBuf,
                                      int64_t sigIdx, int32_t sigVal,
                                      int64_t dstByteOff, int64_t srcByteOff,
                                      int64_t numBytes, int64_t dstRank, bool doSignal) {
  MegaKdaShmem::PutSet(recvBuf, sendBuf, evBuf, sigIdx, sigVal, dstByteOff, srcByteOff, numBytes, dstRank, doSignal);
}

}  // namespace MulticoreKdaBwd
#endif  // HYPER_MEGA_KDA_BWD_COMMON_H

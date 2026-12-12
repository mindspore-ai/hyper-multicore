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

// Fused HyperMegaKda Backward Fast Path for ascend910b and ascend910_93.
#ifndef HYPER_MEGA_KDA_BWD_FAST_H
#define HYPER_MEGA_KDA_BWD_FAST_H

#include "kernel_operator.h"
#include "runtime/mixed_pipeline_worker.h"
#include "lib/matmul_intf.h"
#include "common/mega_kda/kda_cube_raw.h"
#include "common/mega_kda/shmem_rma.h"
#include "common/mega_kda/bwd_cache_layout.h"
#include "common/mega_kda/varlen_meta.h"
#include "common/mega_kda/head_io.h"
#include "common/mega_kda/head_schedule.h"
#include "common/mega_kda/state_stripe.h"
#include "common/mega_kda/zero_transition.h"
#include "shmem.h"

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
constexpr uint64_t BWDH_OFF_DVN      = 128ULL * 1024ULL;   // 64*128*4  = 32 KB (FP32)
constexpr uint64_t BWDH_OFF_NEGDVN   = 160ULL * 1024ULL;   // 64*128*4  = 32 KB (FP32)
constexpr uint64_t BWDH_CORE_BYTES   = 512ULL * 1024ULL;

// Save the state after two and four reverse chunks. Each checkpoint has a
// separate [128,128] FP32 matrix per head and two cache lines for lane votes.
constexpr uint32_t BWDH_FIRST_CHECK = 2U;
constexpr uint32_t BWDH_SECOND_CHECK = 4U;
constexpr uint64_t BWDH_STATE_BYTES = 128ULL * 128ULL * sizeof(float);
constexpr uint64_t BWDH_OFF_CHECKPOINT = BWDH_OFF_NEGDVN + 32ULL * 1024ULL;
constexpr uint64_t BWDH_OFF_VOTES = BWDH_OFF_CHECKPOINT + 2ULL * BWDH_STATE_BYTES;
constexpr uint64_t BWDH_VOTE_BYTES = 2ULL * 64ULL;
static_assert(BWDH_OFF_VOTES + 2ULL * BWDH_VOTE_BYTES <= BWDH_CORE_BYTES, "B1 checkpoints exceed slot");
enum class B1Reuse : uint8_t { None, Save, Check };

// Phase B2 double-buffered L2 ring (384 KB/lane in wsBwdRingOff + 128 KB/lane in wsBwdHScratchOff)
// True FP32 Cube strip outputs (TQBK/TKNEG) paired with FP32 Cube operands (KREF/QKBREF)
// conserve sum(dG_intra)=0 to FP32 precision without BF16 quantization error!
constexpr uint64_t BWDR_SCRATCH_LANE_BYTES = 128ULL * 1024ULL;
constexpr uint64_t BWDR_SCRATCH_KREF       = 0ULL;             // (96+64)*128*4 = 80 KB (FP32)
constexpr uint64_t BWDR_SCRATCH_QKBREF_OFF = 80ULL * 1024ULL;  // 96*128*4      = 48 KB (FP32)

constexpr uint64_t BWDR_OFF_DKBG        = 0ULL;                // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_DVBETA      = 32ULL * 1024ULL;     // 64*128*4      = 32 KB (FP32)
constexpr uint64_t BWDR_OFF_QKBREF_DIAG = 64ULL * 1024ULL;     // 128*128*4     = 64 KB (FP32, parallel w/ WY)
constexpr uint64_t BWDR_OFF_DAKKRAW     = 128ULL * 1024ULL;    // 64*64*4       = 16 KB (aliases TQBK)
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
static_assert(2ULL * BWDH_CORE_BYTES <= BWDR_CORE_BYTES, "Paired B1 scratch exceeds the per-core B2 ring");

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
  if (wid == 0U && cpSize > 1U) {
    return MegaKdaShmem::GenBarrier(evBuf, eventCounterBytes, cpSize, cpRank, isCompletion);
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

// ---------------------------------------------------------------------------
// Phase B0 (AIV): 2N-AIV GatedRMSNorm_bwd -> d_g_out, wsDO (head-chunk), partial d_o_norm_w
// ---------------------------------------------------------------------------
struct PhaseB0Buffers {
  LocalTensor<float> wNormFp;
  LocalTensor<float> dwAcc;
  LocalTensor<float> rstdVec;
  LocalTensor<float> cVec;
  LocalTensor<float> rstdBrcb;
  LocalTensor<float> cBrcb;
  LocalTensor<bfloat16_t> doBf;
  LocalTensor<bfloat16_t> goBf;
  LocalTensor<bfloat16_t> oaBf;
  LocalTensor<float> doFp;
  LocalTensor<float> goFp;
  LocalTensor<float> oaFp;
  LocalTensor<float> tmp;
};

__aicore__ inline void FinalizePhaseB0Block(
    uint32_t d, float invD, GlobalTensor<float> &doOutGm, PhaseB0Buffers &ub) {
  constexpr uint32_t R = 32U;
  const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
  const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  (void)invD;
  (void)wMul;
  (void)foldP;
  auto &wNormFp = ub.wNormFp;
  auto &dwAcc = ub.dwAcc;
  auto &cVec = ub.cVec;
  auto &rstdBrcb = ub.rstdBrcb;
  auto &cBrcb = ub.cBrcb;
  auto &doBf = ub.doBf;
  auto &doFp = ub.doFp;
  auto &oaFp = ub.oaFp;
  auto &tmp = ub.tmp;
  (void)wNormFp; (void)dwAcc; (void)cVec;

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

__aicore__ inline void RunPhaseB0Block(
    uint32_t blk, uint32_t S, uint32_t d, uint32_t C, uint32_t numChunks, uint32_t D, float invD,
    const DataCopyParams &strP, const DataCopyParams &outP,
    __gm__ bfloat16_t *doNormAll, __gm__ bfloat16_t *gOutAll, __gm__ bfloat16_t *dgOutAll,
    __gm__ bfloat16_t *oAttnAll, __gm__ float *oRstdAll, __gm__ float *dOAll,
    PhaseB0Buffers &ub) {
  constexpr uint32_t R = 32U;
  const BinaryRepeatParams scaleP{1, 1, 0, 16, 16, 1};
  const BinaryRepeatParams wMul{1, 1, 1, 16, 16, 0};
  const BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16};
  auto &wNormFp = ub.wNormFp;
  auto &rstdVec = ub.rstdVec;
  auto &rstdBrcb = ub.rstdBrcb;
  auto &doBf = ub.doBf;
  auto &goBf = ub.goBf;
  auto &oaBf = ub.oaBf;
  auto &doFp = ub.doFp;
  auto &goFp = ub.goFp;
  auto &oaFp = ub.oaFp;
  auto &tmp = ub.tmp;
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
  FinalizePhaseB0Block(d, invD, doOutGm, ub);
}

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
    const DataCopyParams strP{R, blockLen, stride, 0};
    const DataCopyParams outP{R, blockLen, 0, stride};

    PhaseB0Buffers ub{wNormFp, dwAcc, rstdVec, cVec, rstdBrcb, cBrcb,
                      doBf, goBf, oaBf, doFp, goFp, oaFp, tmp};
    for (uint32_t blk = wid; blk < totalBlks; blk += numAiv) {
      RunPhaseB0Block(blk, S, d, C, numChunks, D, invD, strP, outP,
                      doNormAll, gOutAll, dgOutAll, oAttnAll, oRstdAll, dOAll, ub);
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
// Keep Qg and W beside dO and H_c so part 1 can stage their MTE2 transfers
// without aliasing its transient operands or part 2's negative dv_new.
constexpr uint32_t BWDH_L1_SLOT_BYTES = 160U * 1024U;
constexpr uint32_t BWDH_L1_TMP_BYTES = 144U * 1024U;
static_assert(2U * BWDH_L1_SLOT_BYTES + BWDH_L1_TMP_BYTES <= 512U * 1024U, "B1 exceeds L1");

// The AIV reads the final FP32 gradient directly. Summary-only chunks have
// no final gradient yet, so keep their temporary dv_new in the slot scratch.
__aicore__ inline GM_ADDR B1DvNewAddress(GM_ADDR scBase, GM_ADDR ws, const HyperMegaKdaGradTilingData *t,
                                         uint64_t offset, bool summaryOnly) {
  return summaryOnly ? scBase + BWDH_OFF_DVN : ws + t->wsDvNewOff + offset * sizeof(float);
}

__aicore__ inline void RunPhaseB1SlotPart1Aic(
    MulticoreKda::KdaRawCubePipe &cube, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks,
    uint32_t numCube, uint32_t C, uint32_t d, uint32_t l1TmpOff, bool summaryOnly,
    GM_ADDR scratch, GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    const HyperMegaKdaGradTilingData *t) {
  const uint32_t keep = slot * BWDH_L1_SLOT_BYTES;
  const uint32_t flag = 4U * slot;
  const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
  GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
  auto l1DO   = cube.L1AtFp32(keep);                 // 32 KB
  auto l1Hc   = cube.L1AtFp32(keep + 32U * 1024U);   // 64 KB
  auto l1Aqk  = cube.L1AtFp32(l1TmpOff);             // 16 KB
  auto l1Kg   = cube.L1AtFp32(l1TmpOff + 16U * 1024U);  // 32 KB
  auto l1DH   = cube.L1AtFp32(l1TmpOff + 48U * 1024U);  // 64 KB
  auto l1Vnew = cube.L1AtFp32(l1TmpOff + 112U * 1024U);  // 32 KB
  auto l1Qg = cube.L1AtFp32(keep + 96U * 1024U);
  auto l1W  = cube.L1AtFp32(keep + 128U * 1024U);
  GlobalTensor<float> dhGm, dvnGm;
  dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DH), d * d);
  dvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(B1DvNewAddress(scBase, ws, t, hcIdx * C * d, summaryOnly)),
                        C * d);
  // The first signal also fences dO production by B0.
  const bool first = c + 1U == numChunks;
  if (first) {
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag);
  }

  GlobalTensor<float> doGm, aqkGm, kgGm, vnGm, hcGm;
  doGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDOOff) + hcIdx * C * d, C * d);
  aqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.aqkOff) + hcIdx * C * C, C * C);
  kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.kgOff) + hcIdx * C * d, C * d);

  cube.CopyGmToL1NzFp32(l1DO, doGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1Aqk, aqkGm, 64, 64, 64, 64);
  cube.CopyGmToL1NzFp32(l1Kg, kgGm, 64, d, d, 64);
  cube.WaitMte2ToMte1();

  // 1+2. dv_new = Aqk^T @ dO + kg @ dH. Only dH depends on the preceding chunk.
  cube.LoadL0A_Trans_Fp32(A, l1Aqk, 64, 64, 64, 64);
  cube.LoadL0B_NoT_Fp32(B, l1DO, 64, d, 64, d);
  if (!first) {
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag);
  }
  cube.CopyGmToL1NzFp32(l1DH, dhGm, d, d, d, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, 64, true);
  cube.WaitMToMte1();

  cube.WaitMte2ToMte1();
  if (!summaryOnly) {
    vnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.vNewOff) + hcIdx * C * d, C * d);
    hcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.hChunksOff) + hcIdx * d * d, d * d);
    cube.CopyGmToL1NzFp32(l1Vnew, vnGm, 64, d, d, 64);
    cube.CopyGmToL1NzFp32(l1Hc, hcGm, d, d, d, d);
  }
  cube.LoadL0A_NoT_Fp32(A, l1Kg, 64, d, 64);
  cube.LoadL0B_NoT_Fp32(B, l1DH, d, d, d, d);
  cube.WaitMte1ToM();
  cube.RunMmadFp32(C0, A, B, 64, d, d, false);
  cube.WaitMToMte1();
  cube.WaitMToFix();
  cube.StoreFp32Gm(dvnGm, C0, 64, d, d);
  cube.WaitFixToM();
  CrossCoreSetFlag<0x2, PIPE_FIX>(flag + 1U);

  if (!summaryOnly) {
    cube.WaitMte2ToMte1();  // V_new and H_c
  }
  // Overlap the next two input reads with the remaining independent gradients.
  GlobalTensor<float> qgGm, wGm;
  qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.qgOff) + hcIdx * C * d, C * d);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.wOff) + hcIdx * C * d, C * d);
  cube.CopyGmToL1NzFp32(l1Qg, qgGm, 64, d, d, 64);
  cube.CopyGmToL1NzFp32(l1W, wGm, 64, d, d, 64);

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

    // 4. dqg = dO @ H_c^T, reusing the unchanged L0A from dAqk.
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
__aicore__ inline void RunPhaseB1SlotPart2Aic(
    MulticoreKda::KdaRawCubePipe &cube, LocalTensor<float> &A, LocalTensor<float> &B,
    LocalTensor<float> &C0, uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks,
    uint32_t numCube, uint32_t C, uint32_t d, uint32_t l1TmpOff, bool summaryOnly,
    GM_ADDR scratch, GM_ADDR ws, const HyperMegaKdaGradTilingData *t) {
  const uint32_t keep = slot * BWDH_L1_SLOT_BYTES;
  const uint32_t flag = 4U * slot;
  const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
  GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
  auto l1DO     = cube.L1AtFp32(keep);                    // 32 KB
  auto l1Hc     = cube.L1AtFp32(keep + 32U * 1024U);      // 64 KB
  auto l1Qg     = cube.L1AtFp32(keep + 96U * 1024U);
  auto l1W      = cube.L1AtFp32(keep + 128U * 1024U);
  auto l1NegDvn = cube.L1AtFp32(l1TmpOff);
  GlobalTensor<float> negDvnGm, dhDeltaGm;
  negDvnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_NEGDVN), C * d);
  dhDeltaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_DHDELTA), d * d);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 2U);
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

// The true incoming state always replays the first two reverse chunks, so
// their provisional local gradients would be overwritten even on the first hit.
__aicore__ inline bool B1SkipGradients(bool summaryOnly, B1Reuse reuse, uint32_t processed) {
  return summaryOnly || (reuse == B1Reuse::Save && processed <= BWDH_FIRST_CHECK);
}

__aicore__ inline bool B1IsCheckpoint(uint32_t processed) {
  return processed == BWDH_FIRST_CHECK || processed == BWDH_SECOND_CHECK;
}

__aicore__ inline GM_ADDR B1VoteLines(GM_ADDR scratch, uint32_t processed) {
  return scratch + BWDH_OFF_VOTES + (processed == BWDH_FIRST_CHECK ? 0ULL : BWDH_VOTE_BYTES);
}

// A single decision covers both AIV lanes and all heads of the Cube.
__aicore__ inline bool B1VotesMatch(GM_ADDR votes) {
  return MegaKdaZeroTransition::ReadLine(votes, 0U) != 0U &&
         MegaKdaZeroTransition::ReadLine(votes, 1U) != 0U;
}

__aicore__ inline void RunPhaseB1BwdHAic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                         bool summaryOnly, bool paired = false, uint32_t singleHead = 0xFFFFFFFFU,
                                         B1Reuse reuse = B1Reuse::None) {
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
    // Each slot holds dO, H_c, Qg and W. Both parts share the transient bank.
    const uint32_t l1TmpOff = slots * BWDH_L1_SLOT_BYTES;
    MulticoreKda::KdaRawCubePipe cube;
    cube.Init(l1TmpOff + BWDH_L1_TMP_BYTES, 32 * 1024, 64 * 1024, 64 * 1024);
    auto A = cube.L0AFp32();
    auto B = cube.L0BFp32();
    auto C0 = cube.L0C();
    const uint32_t firstHead = singleHead < H ? singleHead : core;
    const uint32_t end = singleHead < H ? singleHead + 1U : H;
    for (uint32_t h = firstHead; h < end; h += slots * numCube) {
      for (int32_t ci = static_cast<int32_t>(numChunks) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        const uint32_t processed = numChunks - c;
        const bool skipGrad = B1SkipGradients(summaryOnly, reuse, processed);
        for (uint32_t slot = 0; slot < slots; ++slot) {
          RunPhaseB1SlotPart1Aic(cube, A, B, C0, slot, h, c, numChunks, numCube, C, d, l1TmpOff,
                                 skipGrad, scratch, ws, bc, cacheL, t);
          RunPhaseB1SlotPart2Aic(cube, A, B, C0, slot, h, c, numChunks, numCube, C, d, l1TmpOff,
                                 skipGrad, scratch, ws, t);
        }
        if (reuse == B1Reuse::Check && B1IsCheckpoint(processed)) {
          CrossCoreWaitFlag<0x2, PIPE_MTE2>(8);
          PipeBarrier<PIPE_ALL>();
          const bool match = B1VotesMatch(B1VoteLines(scratch, processed));
          CrossCoreSetFlag<0x2, PIPE_FIX>(9);
          if (match) {
            // Part2 already signalled next dH. Drain those flags before leaving B1.
            for (uint32_t slot = 0; slot < slots; ++slot) {
              CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U * slot);
            }
            break;
          }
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

__aicore__ inline void RunPhaseB1SlotPart1Aiv(
    uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks, uint32_t numCube,
    uint32_t C, uint32_t d, uint32_t halfC, uint32_t halfD, uint32_t vRowOff, uint32_t sRowOff,
    bool summaryOnly, GM_ADDR scratch, GM_ADDR ws, GM_ADDR bc,
    const MegaKdaCache::Layout &cacheL, const HyperMegaKdaGradTilingData *t, PhaseB1AivUb &ub) {
  auto &buf = *ub.buf;
  const uint32_t uDH = ub.uDH;
  (void)buf; (void)uDH; (void)halfD; (void)sRowOff; (void)ws;
  (void)bc; (void)cacheL; (void)t; (void)summaryOnly;
  const uint32_t flag = 4U * slot;
  const uint64_t hcIdx = static_cast<uint64_t>(h + slot * numCube) * numChunks + c;
  GM_ADDR scBase = scratch + slot * BWDH_CORE_BYTES;
  auto dHUb = buf.GetWithOffset<float>(halfD * d, uDH + slot * halfD * d * 4U);
  auto *dvnPtr = reinterpret_cast<__gm__ float *>(B1DvNewAddress(scBase, ws, t, hcIdx * C * d, summaryOnly));
  auto *negDvnPtr = reinterpret_cast<__gm__ float *>(scBase + BWDH_OFF_NEGDVN);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 1U);
  {
    GlobalTensor<float> srcVn, dstNeg;
    srcVn.SetGlobalBuffer(dvnPtr + vRowOff * d, halfC * d);
    dstNeg.SetGlobalBuffer(negDvnPtr + vRowOff * d, halfC * d);
    DataCopy(ub.b1, srcVn, halfC * d);
    PipeBarrier<PIPE_ALL>();
    Muls(ub.b1, ub.b1, -1.0f, halfC * d);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dstNeg, ub.b1, halfC * d);
    PipeBarrier<PIPE_ALL>();
  }
  CrossCoreSetFlag<0x2, PIPE_MTE3>(flag + 2U);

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
}

__aicore__ inline void RunPhaseB1SlotPart2Aiv(
    uint32_t slot, uint32_t h, uint32_t c, uint32_t numChunks, uint32_t numCube,
    uint32_t C, uint32_t d, uint32_t halfD, uint32_t sRowOff,
    bool publishA, bool publishSummary, bool keepLocalSummary,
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
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(flag + 3U);

  if (c > 0U || publishSummary) {
    GlobalTensor<float> egGm, dsGm;
    egGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.expGLastOff) + hcIdx * d + sRowOff, halfD);
    dsGm.SetGlobalBuffer(dhDeltaPtr + static_cast<uint64_t>(sRowOff) * d, halfD * d);
    DataCopy(ub.expG, egGm, halfD);
    DataCopy(ub.b1, dsGm, halfD * d);
    PipeBarrier<PIPE_ALL>();

    Brcb(ub.brcb, ub.expG, static_cast<uint8_t>(halfD / 8U), {1, 8});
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
      if (publishA) {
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

// Equal integer halves catch every FP32 bit, including signs of zero and
// subnormals. OR preserves any mismatch without a lossy floating-point sum.
__aicore__ inline bool B1SameState(LocalTensor<float> state, GlobalTensor<float> saved, PhaseB1AivUb &ub) {
  constexpr uint32_t half = 128U * 64U;
  DataCopy(ub.b1, saved, half);
  PipeBarrier<PIPE_ALL>();
  auto diff = ub.b2.ReinterpretCast<int16_t>();
  Sub(diff, state.ReinterpretCast<int16_t>(), ub.b1.ReinterpretCast<int16_t>(), 2U * half);
  PipeBarrier<PIPE_V>();
  for (uint32_t step = half; step >= 16U; step >>= 1U) {
    Or(diff, diff, diff[step], step);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();
  auto words = ub.b2.ReinterpretCast<uint32_t>();
  uint32_t bits = 0U;
  for (uint32_t i = 0; i < 8U; ++i) bits |= words.GetValue(i);
  return bits == 0U;
}

__aicore__ inline bool B1CheckpointAiv(B1Reuse reuse, GM_ADDR scratch, uint32_t sub, uint32_t slots,
                                      uint32_t processed, PhaseB1AivUb &ub) {
  constexpr uint32_t half = 128U * 64U;
  const uint64_t offset = BWDH_OFF_CHECKPOINT + (processed == BWDH_FIRST_CHECK ? 0ULL : BWDH_STATE_BYTES);
  bool same = true;
  for (uint32_t slot = 0; slot < slots; ++slot) {
    auto state = ub.buf->GetWithOffset<float>(half, ub.uDH + slot * half * sizeof(float));
    GlobalTensor<float> saved;
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch + slot * BWDH_CORE_BYTES + offset) +
                              sub * half, half);
    if (reuse == B1Reuse::Save) {
      DataCopy(saved, state, half);
    } else {
      same = same && B1SameState(state, saved, ub);
    }
  }
  PipeBarrier<PIPE_ALL>();
  if (reuse == B1Reuse::Save) return false;
  GM_ADDR votes = B1VoteLines(scratch, processed);
  MegaKdaZeroTransition::StoreLine(votes, sub, ub.b1.ReinterpretCast<uint32_t>(), same ? 1U : 0U);
  CrossCoreSetFlag<0x2, PIPE_MTE3>(8);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(9);
  PipeBarrier<PIPE_ALL>();
  return B1VotesMatch(votes);
}

__aicore__ inline void RunPhaseB1BwdHAiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                         bool initFromExcl, bool publishSummary, bool summaryOnly, bool paired = false,
                                         uint32_t singleHead = 0xFFFFFFFFU, bool lean = false,
                                         GM_ADDR initial = nullptr,
                                         bool summaryInSend = false, B1Reuse reuse = B1Reuse::None) {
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
        const uint32_t processed = numChunks - c;
        const bool skipGrad = B1SkipGradients(summaryOnly, reuse, processed);
        PhaseB1AivUb ub{&buf, uDH, b1, b2, expG, dgVec, brcb};
        for (uint32_t slot = 0; slot < slots; ++slot) {
          RunPhaseB1SlotPart1Aiv(slot, h, c, numChunks, numCube, C, d, halfC, halfD, vRowOff, sRowOff,
                                 skipGrad, scratch, ws, bc, cacheL, t, ub);
        }
        for (uint32_t slot = 0; slot < slots; ++slot) {
          RunPhaseB1SlotPart2Aiv(slot, h, c, numChunks, numCube, C, d, halfD, sRowOff,
                                 summaryOnly || reuse == B1Reuse::Save, publishSummary, keepLocalSummary,
                                 scratch, ws, bc, io, cacheL, t, ub);
        }
        if (reuse != B1Reuse::None && B1IsCheckpoint(processed) &&
            B1CheckpointAiv(reuse, scratch, sub, slots, processed, ub)) {
          break;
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

// ---------------------------------------------------------------------------
// Phase B2 (AIC + AIV Double-Buffered L2-Ring): WY_bwd + Intra_bwd + dG + Gate_bwd + Beta_bwd + L2Norm_bwd
// ---------------------------------------------------------------------------
struct PhaseB2AicL1 {
  LocalTensor<float> l1DAStrip;
  LocalTensor<float> l1Dkbg;
  LocalTensor<float> l1DvNew;
  LocalTensor<float> l1Dvbeta;
  LocalTensor<float> l1Dw;
  LocalTensor<float> l1KRef;
  LocalTensor<float> l1MInv;
  LocalTensor<float> l1QKbRef;
  LocalTensor<float> l1U;
  LocalTensor<float> l1W;
};

__aicore__ inline void RunPhaseB2Step1WyAic(
    MulticoreKda::KdaRawCubePipe &cube, PhaseB2AicL1 &p,
    LocalTensor<float> &A, LocalTensor<float> &B, LocalTensor<float> &C0,
    uint32_t pair, uint32_t c, uint32_t numChunks, uint32_t C, uint32_t d,
    GM_ADDR slotBase, GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    const HyperMegaKdaGradTilingData *t) {
  auto &l1Dkbg = p.l1Dkbg;
  auto &l1DvNew = p.l1DvNew;
  auto &l1Dvbeta = p.l1Dvbeta;
  auto &l1Dw = p.l1Dw;
  auto &l1MInv = p.l1MInv;
  auto &l1U = p.l1U;
  auto &l1W = p.l1W;
  (void)ws; (void)t;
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
      const uint32_t slot = j & 1U;
      const uint32_t c = job / numPairs;
      const uint32_t pair = job % numPairs;
      GM_ADDR slotBase = ringCore + slot * BWDR_SLOT_BYTES;

      if (j >= 2U) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U + slot);
      }


      PhaseB2AicL1 l1p{l1DAStrip, l1Dkbg, l1DvNew, l1Dvbeta, l1Dw, l1KRef, l1MInv, l1QKbRef, l1U, l1W};
      RunPhaseB2Step1WyAic(cube, l1p, A, B, C0, pair, c, numChunks, C, d, slotBase, ws, bc, cacheL, t);
      CrossCoreSetFlag<0x2, PIPE_FIX>(0U + slot);

      CrossCoreWaitFlag<0x2, PIPE_MTE2>(2U + slot);


      RunPhaseB2Step2IntraAic(cube, l1p, A, B, C0, core, slot, d, slotBase, ws, t);
      CrossCoreSetFlag<0x2, PIPE_FIX>(4U + slot);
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
__aicore__ inline void ApplyGateTileDecay(
    const LocalTensor<float> &g, const LocalTensor<float> &k,
    LocalTensor<float> &pair, LocalTensor<float> &keys, LocalTensor<float> &rowFactor,
    LocalTensor<float> &decayBatch, uint32_t i, uint32_t j, uint32_t last,
    uint8_t count, bool complete, bool batchDecay) {
  constexpr uint32_t dim = 128, tile = 16, decayRows = 8;
  const BinaryRepeatParams rowMinusRows{1, 1, 1, 16, 0, 16};
  const BinaryRepeatParams rowsTimesRow{1, 1, 1, 16, 16, 0};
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
}

__aicore__ inline void ComputeTiledGateAdjoint(
    const LocalTensor<float>& g, const LocalTensor<float>& q, const LocalTensor<float>& k,
    const LocalTensor<float>& daq, const LocalTensor<float>& dak, const LocalTensor<float>& beta,
    LocalTensor<float> dg, LocalTensor<float> scratch, LocalTensor<float> coefficients,
    LocalTensor<float> broadcast, float scale, bool scaled,
    LocalTensor<float> decayBatch, bool batchDecay,
    LocalTensor<float> pairExtra, LocalTensor<float> gateExtra, bool pairRows) {
  constexpr uint32_t rows = 64, dim = 128, tile = 16;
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
      ApplyGateTileDecay(g, k, pair, keys, rowFactor, decayBatch, i, j, last, count, complete, batchDecay);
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

constexpr uint32_t kB2uDAqk = 32U * 1024U;
constexpr uint32_t kB2uBf = 160U * 1024U;
constexpr uint32_t kB2uMixedDAqk = 176U * 1024U + 256U + 2048U + 512U + 512U + 256U + 256U +
                                   32U + 512U + 2048U + 256U + 2048U + 2U * 64U * 4U + 64U * 4U + 32U;
constexpr uint32_t kB2uMixedDAkk = kB2uMixedDAqk + 1024U;
constexpr uint32_t kB2uBiasCache = kB2uMixedDAkk + 1024U;
constexpr uint32_t kB2UbBytes = kB2uBiasCache + 4U * 128U * sizeof(float) + 64U;
static_assert(kB2UbBytes <= 192U * 1024U);

struct B2AivCtx;
struct B2JobState;

struct B2AivUb {
  static constexpr uint32_t uDAqk = kB2uDAqk;
  static constexpr uint32_t uBf = kB2uBf;
  static constexpr uint32_t uMixedDAqk = kB2uMixedDAqk;
  static constexpr uint32_t uMixedDAkk = kB2uMixedDAkk;

  TBuf<TPosition::VECCALC> *buf;
  LocalTensor<float> gCum;
  LocalTensor<float> dAqkFp;
  LocalTensor<float> dAkkFp;
  LocalTensor<float> tmpFull;
  LocalTensor<float> acc1;
  LocalTensor<float> acc2;
  LocalTensor<float> work;
  LocalTensor<bfloat16_t> bf;
  LocalTensor<float> betaFp;
  LocalTensor<float> betaBrcb;
  LocalTensor<float> gRef;
  LocalTensor<float> dtBias;
  LocalTensor<float> dbTot;
  LocalTensor<float> rstdFp;
  LocalTensor<float> aLogTile;
  LocalTensor<float> dgGamma;
  LocalTensor<float> rowTmp;
  LocalTensor<float> scalVec;
  LocalTensor<float> scalBrcb;
  LocalTensor<float> betaSave;
  LocalTensor<uint32_t> tokMeta;
  LocalTensor<uint32_t> chunkMetaUb;
  LocalTensor<float> s0;
  LocalTensor<float> s1;
  LocalTensor<float> dtBiasAcc;
  LocalTensor<float> dtBiasCache;
  float aLogAcc[4];
  float aValCache[4];

  __aicore__ inline void B2PackPhase1Load(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase1OffDiag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase1Diag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackDenseStrips(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackPhase2DAkk(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2PackFallbackGate(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeReload(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeOffDiagKCols(
      uint32_t cols, uint32_t kRowOff, LocalTensor<float> &t0,
      LocalTensor<float> &t1, LocalTensor<float> &t2, BinaryRepeatParams subRef,
      const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeOffDiag(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagCube(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagMixedCol(
      uint32_t jj, uint32_t base, LocalTensor<float> &dAqk16, LocalTensor<float> &dAkk16,
      const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagMixed(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ConsumeDiagScalar(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2DenseQProjection(const B2AivCtx &ctx);
  __aicore__ inline void B2DenseKeyTerms(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2LoadKeyTerms(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineQNorm(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKL2NormBwd(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKInterDGamma(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineKNorm(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2ReverseCumsumDG(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2CombineVBetaAndRevCumsum(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2GateBwdCompute(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void B2GateBwdAccum(const B2AivCtx &ctx, const B2JobState &js);
  __aicore__ inline void FlushB2HeadOwned(const B2AivCtx &ctx);
};

struct B2AivCtx {
  uint32_t wid;
  uint32_t core;
  uint32_t lane;
  uint32_t numCube;
  uint32_t S;
  uint32_t H;
  uint32_t d;
  uint32_t C;
  uint32_t D;
  uint32_t numChunks;
  uint32_t numPairs;
  uint32_t headsPerAiv;
  float scale;
  float lowerBound;
  bool useCubeDiag;
  bool useHeadOwned;
  bool cachePartialHeads;
  bool denseLocal;
  bool pipeline;
  uint16_t dBlockLen;
  uint16_t dRowStride;
  uint64_t aLogStrideF;
  MegaKdaCache::Layout cacheL;
  GM_ADDR *io;
  const HyperMegaKdaGradTilingData *t;
  GM_ADDR ws;
  GM_ADDR bc;
  GM_ADDR ringCore;
  __gm__ float *pALogPtr;
  __gm__ float *pDtBiasPtr;
};

struct B2JobState {
  uint32_t j;
  uint32_t slot;
  uint32_t c;
  uint32_t pair;
  uint32_t h;
  uint32_t hSlot;
  uint64_t hcIdx;
  uint64_t tStart;
  GM_ADDR laneBase;
  GM_ADDR scratchLane;
  __gm__ float *kRefBase;
  __gm__ float *qKbOffBase;
  __gm__ float *qKbDiagBase;
  __gm__ float *dAStrBase;
  uint32_t cFlags;
  bool hasInternal;
  uint32_t mixedDiag;
  bool hasAnyFirstSeg;
};

#define KDA_B2_UNPACK_CTX() \
  const uint32_t wid = ctx.wid; const uint32_t core = ctx.core; const uint32_t lane = ctx.lane; \
  const uint32_t numCube = ctx.numCube; const uint32_t S = ctx.S; const uint32_t H = ctx.H; \
  const uint32_t d = ctx.d; const uint32_t C = ctx.C; const uint32_t D = ctx.D; \
  const uint32_t numChunks = ctx.numChunks; const uint32_t headsPerAiv = ctx.headsPerAiv; \
  const float scale = ctx.scale; const float lowerBound = ctx.lowerBound; \
  const bool useCubeDiag = ctx.useCubeDiag; const bool useHeadCache = ctx.useHeadOwned || ctx.cachePartialHeads; \
  const bool pipeline = ctx.pipeline; const bool saveBeta = ctx.pipeline; \
  const uint16_t dBlockLen = ctx.dBlockLen; const uint16_t dRowStride = ctx.dRowStride; \
  const uint64_t aLogStrideF = ctx.aLogStrideF; const auto &cacheL = ctx.cacheL; \
  GM_ADDR *io = ctx.io; const HyperMegaKdaGradTilingData *t = ctx.t; \
  GM_ADDR ws = ctx.ws; GM_ADDR bc = ctx.bc; \
  __gm__ float *pALogPtr = ctx.pALogPtr; __gm__ float *pDtBiasPtr = ctx.pDtBiasPtr; \
  const uint32_t kRefRowOffs[3] = {0U, 16U, 48U}; \
  const uint32_t dAStrElemOffs[3] = {0U, 32U * 16U, 32U * 16U + 32U * 32U}; \
  (void)wid; (void)core; (void)lane; (void)numCube; (void)S; (void)H; (void)d; (void)C; (void)D; \
  (void)numChunks; (void)headsPerAiv; (void)scale; (void)lowerBound; (void)useCubeDiag; \
  (void)useHeadCache; (void)pipeline; (void)saveBeta; (void)dBlockLen; (void)dRowStride; \
  (void)aLogStrideF; (void)cacheL; (void)io; (void)t; (void)ws; (void)bc; (void)pALogPtr; \
  (void)pDtBiasPtr; (void)kRefRowOffs; (void)dAStrElemOffs

#define KDA_B2_UNPACK_JOB() \
  const uint32_t slot = js.slot; const uint32_t c = js.c; const uint32_t h = js.h; \
  const uint32_t hSlot = js.hSlot; const uint64_t hcIdx = js.hcIdx; const uint64_t tStart = js.tStart; \
  GM_ADDR laneBase = js.laneBase; GM_ADDR scratchLane = js.scratchLane; \
  __gm__ float *kRefBase = js.kRefBase; __gm__ float *qKbOffBase = js.qKbOffBase; \
  __gm__ float *qKbDiagBase = js.qKbDiagBase; __gm__ float *dAStrBase = js.dAStrBase; \
  const bool packHasInternal = js.hasInternal; const uint32_t packMixedDiag = js.mixedDiag; \
  const bool finHasInternal = js.hasInternal; const uint32_t finMixedDiag = js.mixedDiag; \
  const bool finHasAnyFirstSeg = js.hasAnyFirstSeg; \
  const bool carryH = (js.cFlags & MegaKdaVarlen::CHUNK_CARRY_H) != 0U; \
  const bool finCarryH = carryH; (void)finCarryH; \
  __gm__ float *tQbkBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TQBK); \
  __gm__ float *tKnegBase = reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_TKNEG); \
  GlobalTensor<float> intraGateGm; \
  intraGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d); \
  BinaryRepeatParams foldP{1, 1, 1, 16, 16, 16}; \
  BinaryRepeatParams sMul{1, 1, 0, 16, 16, 1}; \
  (void)tQbkBase; (void)tKnegBase; (void)intraGateGm; (void)foldP; (void)sMul; \
  (void)slot; (void)c; (void)h; (void)hSlot; (void)hcIdx; (void)tStart; (void)laneBase; \
  (void)scratchLane; (void)kRefBase; (void)qKbOffBase; (void)qKbDiagBase; (void)dAStrBase; \
  (void)packHasInternal; (void)packMixedDiag; (void)finHasInternal; (void)finMixedDiag; \
  (void)finHasAnyFirstSeg; (void)carryH

__aicore__ inline B2AivUb InitB2AivUb(TPipe &pipe, TBuf<TPosition::VECCALC> &buf, const B2AivCtx &ctx) {
  const uint32_t C = ctx.C;
  const uint32_t d = ctx.d;
  const uint32_t D = ctx.D;
  const uint32_t uSmall = 176U * 1024U;
  const uint32_t uBetaBrcb = uSmall + 256U;
  const uint32_t uGRef = uBetaBrcb + 2048U;
  const uint32_t uDtBias = uGRef + 512U;
  const uint32_t uDbTot = uDtBias + 512U;
  const uint32_t uRstd = uDbTot + 256U;
  const uint32_t uALogVec = uRstd + 256U;
  const uint32_t uDgGamma = uALogVec + 32U;
  const uint32_t uRowTmp = uDgGamma + 512U;
  const uint32_t uScal = uRowTmp + 2048U;
  const uint32_t uScalBrcb = uScal + 256U;
  const uint32_t uBetaSave = uScalBrcb + 2048U;
  const uint32_t uTokMeta = uBetaSave + 2U * C * sizeof(float);
  const uint32_t uChunkMeta = uTokMeta + C * sizeof(uint32_t);
  pipe.InitBuffer(buf, kB2UbBytes);

  LocalTensor<bfloat16_t> bf = buf.GetWithOffset<bfloat16_t>(C * d, kB2uBf);
  LocalTensor<float> s0 = bf.ReinterpretCast<float>();
  B2AivUb ub{
      &buf,
      buf.GetWithOffset<float>(C * d, 0),
      buf.GetWithOffset<float>(C * C, 32U * 1024U),
      buf.GetWithOffset<float>(C * C, 48U * 1024U),
      buf.GetWithOffset<float>(C * d, 32U * 1024U),
      buf.GetWithOffset<float>(C * d, 64U * 1024U),
      buf.GetWithOffset<float>(C * d, 96U * 1024U),
      buf.GetWithOffset<float>(C * d, 128U * 1024U),
      bf,
      buf.GetWithOffset<float>(C, uSmall),
      buf.GetWithOffset<float>(C * 8U, uBetaBrcb),
      buf.GetWithOffset<float>(d, uGRef),
      buf.GetWithOffset<float>(d, uDtBias),
      buf.GetWithOffset<float>(C, uDbTot),
      buf.GetWithOffset<float>(C, uRstd),
      buf.GetWithOffset<float>(8U, uALogVec),
      buf.GetWithOffset<float>(d, uDgGamma),
      buf.GetWithOffset<float>(512U, uRowTmp),
      buf.GetWithOffset<float>(C, uScal),
      buf.GetWithOffset<float>(C * 8U, uScalBrcb),
      buf.GetWithOffset<float>(2U * C, uBetaSave),
      buf.GetWithOffset<uint32_t>(C, uTokMeta),
      buf.GetWithOffset<uint32_t>(8U, uChunkMeta),
      s0,
      s0[16U * d],
      // rowTmp is only used by the non-Cube fallback, which never caches heads.
      buf.GetWithOffset<float>(4U * d, uRowTmp),
      buf.GetWithOffset<float>(4U * d, kB2uBiasCache),
      {},
      {}};

  if (ctx.useHeadOwned) {
    Duplicate(ub.dtBiasAcc, 0.0f, 2U * d);
    for (uint32_t hs = 0; hs < ctx.headsPerAiv; ++hs) {
      const uint32_t hOwn = ((ctx.core + hs * ctx.numCube) << 1) + ctx.lane;
      GlobalTensor<float> dtGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ctx.io[B_DT_BIAS]) + static_cast<uint64_t>(hOwn) * d, d);
      DataCopy(ub.dtBiasCache[hs * d], dtGm, d);
      ub.aValCache[hs] = MegaKdaHeadIO::LoadExpALog(
          reinterpret_cast<__gm__ float *>(ctx.io[B_A_LOG]), hOwn, ub.aLogTile);
    }
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(ub.work, 0.0f, C * d);
    PipeBarrier<PIPE_ALL>();
    if (!ctx.cachePartialHeads) {
      GlobalTensor<float> pAGm;
      pAGm.SetGlobalBuffer(ctx.pALogPtr, static_cast<uint32_t>(ctx.aLogStrideF));
      DataCopy(pAGm, ub.work, static_cast<uint32_t>(ctx.aLogStrideF));
    }
    for (uint32_t off = 0; off < D; off += C * d) {
      const uint32_t cur = (off + C * d <= D) ? (C * d) : (D - off);
      GlobalTensor<float> pBGm;
      pBGm.SetGlobalBuffer(ctx.pDtBiasPtr + off, cur);
      DataCopy(pBGm, ub.work, cur);
    }
    PipeBarrier<PIPE_ALL>();
    if (ctx.cachePartialHeads) {
      // FitsBiasCache guarantees that every visited head belongs to this residue class.
      const uint32_t first = ctx.wid & 7U;
      GlobalTensor<float> dtGm, aGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ctx.io[B_DT_BIAS]) + first * d, D - first * d);
      aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ctx.io[B_A_LOG]), ctx.H);
      const uint16_t blocks = static_cast<uint16_t>(d * sizeof(float) / 32U);
      DataCopyParams gather{4, blocks, static_cast<uint16_t>(7U * blocks), 0};
      DataCopy(ub.dtBiasCache, dtGm, gather);
      DataCopy(ub.work, aGm, ctx.H);
      Duplicate(ub.dtBiasAcc, 0.0f, 4U * d);
      PipeBarrier<PIPE_ALL>();
      Exp(ub.work, ub.work, ctx.H);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t hs = 0; hs < 4U; ++hs) {
        ub.aValCache[hs] = ub.work.GetValue(first + hs * 8U);
      }
    }
  }
  return ub;
}

__aicore__ inline B2JobState BuildB2JobState(uint32_t j, const B2AivCtx &ctx, B2AivUb &ub, bool loadTokIfNotCarry) {
  B2JobState js{};
  const uint32_t job = ctx.core + j * ctx.numCube;
  js.j = j;
  js.slot = j & 1U;
  js.c = job / ctx.numPairs;
  js.pair = job % ctx.numPairs;
  js.h = (js.pair << 1) + ctx.lane;
  js.hSlot = ctx.cachePartialHeads ? (js.h >> 3) : (ctx.useHeadOwned ? (js.pair / ctx.numCube) : 0U);
  js.hcIdx = static_cast<uint64_t>(js.h) * ctx.numChunks + js.c;
  js.tStart = static_cast<uint64_t>(js.c) * ctx.C;
  js.laneBase = ctx.ringCore + js.slot * BWDR_SLOT_BYTES + ctx.lane * BWDR_LANE_BYTES;
  js.scratchLane = ctx.ws + ctx.t->wsBwdHScratchOff + static_cast<uint64_t>(ctx.core) * BWDH_CORE_BYTES +
                   (js.slot * 2U + ctx.lane) * BWDR_SCRATCH_LANE_BYTES;
  js.kRefBase = reinterpret_cast<__gm__ float *>(js.scratchLane + BWDR_SCRATCH_KREF);
  js.qKbOffBase = reinterpret_cast<__gm__ float *>(js.scratchLane + BWDR_SCRATCH_QKBREF_OFF);
  js.qKbDiagBase = reinterpret_cast<__gm__ float *>(js.laneBase + BWDR_OFF_QKBREF_DIAG);
  js.dAStrBase = reinterpret_cast<__gm__ float *>(js.laneBase + BWDR_OFF_DASTRIP);
  js.cFlags = MegaKdaVarlen::CHUNK_CARRY_H | MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG;
  js.hasInternal = false;
  js.mixedDiag = 0U;
  js.hasAnyFirstSeg = true;
  if (ctx.t->hasVarlen != 0U) {
    const uint32_t cBase = js.c & ~7U;
    GlobalTensor<uint32_t> cmGm;
    cmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ctx.io[B_VARLEN_META]) + ctx.S + cBase, 8U);
    DataCopy(ub.chunkMetaUb, cmGm, 8U);
    PipeBarrier<PIPE_ALL>();
    js.cFlags = ub.chunkMetaUb.GetValue(js.c & 7U);
    js.hasInternal = (js.cFlags & MegaKdaVarlen::CHUNK_HAS_INTERNAL_BOUNDARY) != 0U;
    js.mixedDiag = (js.cFlags >> MegaKdaVarlen::CHUNK_MIXED_DIAG16_SHIFT) & 0xFU;
    js.hasAnyFirstSeg = (js.cFlags & MegaKdaVarlen::CHUNK_HAS_ANY_FIRST_SEG) != 0U;
    const bool needTok = js.hasInternal ||
                         (loadTokIfNotCarry && (js.cFlags & MegaKdaVarlen::CHUNK_CARRY_H) == 0U);
    if (needTok) {
      GlobalTensor<uint32_t> tmGm;
      tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ctx.io[B_VARLEN_META]) + js.tStart, ctx.C);
      DataCopy(ub.tokMeta, tmGm, ctx.C);
      PipeBarrier<PIPE_ALL>();
    }
  }
  return js;
}

__aicore__ inline void B2AivUb::B2PackPhase1Load(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Phase 1 of doPack (100% independent of AIC WY(j)! Runs in parallel with WY(j)!):
  // Load gCum, dAqk, beta, qNorm, kNorm, and write ALL kRef, qKbOff, qKbDiag, and dAqk strips.
  {
    GlobalTensor<float> gcGm, dAqkGm;
    gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
    dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDAqkOff) + hcIdx * C * C, C * C);
    DataCopy(gCum, gcGm, C * d);
    DataCopy(dAqkFp, dAqkGm, C * C);
    if (!useHeadCache) {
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
}

__aicore__ inline void B2AivUb::B2PackPhase1OffDiag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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

    if (ctx.denseLocal) {
      PipeBarrier<PIPE_ALL>();  // Finish qkrGm before reusing work.
      continue;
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
}

constexpr uint64_t qkClearMask[4] = {
    0xfff0fff8fffcfffeULL, 0xff00ff80ffc0ffe0ULL,
    0xf000f800fc00fe00ULL, 0x00008000c000e000ULL,
};

constexpr uint64_t kkClearMask[4] = {
    0xfff8fffcfffeffffULL, 0xff80ffc0ffe0fff0ULL,
    0xf800fc00fe00ff00ULL, 0x8000c000e000f000ULL,
};

__aicore__ inline void B2AivUb::B2PackPhase1Diag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
      if (!ctx.denseLocal) {
        Adds(work[0], dAqkFp[base * C + base], 0.0f, 16, 16, pack16P);
      }
      PipeBarrier<PIPE_ALL>();
      {
        GlobalTensor<float> qkrGm;
        qkrGm.SetGlobalBuffer(qKbDiagBase + qDiagOff * d, 32U * d);
        DataCopy(qkrGm, work[16U * d], 32U * d);
      }

      if (ctx.denseLocal) {
        PipeBarrier<PIPE_ALL>();  // Finish qkrGm before reusing work.
        continue;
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
}

// Keep dAqk until dAkk arrives. Stack each pair of 16-row strips in
// the 32 KiB work buffer, then publish the contiguous 20 KiB Cube input.
__aicore__ inline void B2AivUb::B2PackDenseStrips(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(slot);
  GlobalTensor<float> raw, strips;
  raw.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DAKKRAW), C * C);
  DataCopy(dAkkFp, raw, C * C);
  PipeBarrier<PIPE_ALL>();
  Muls(dAkkFp, dAkkFp, -1.0f, C * C);
  PipeBarrier<PIPE_V>();
  for (uint32_t a = 1U; a <= 3U; ++a) {
    const uint32_t cols = a * 16U;
    const uint32_t dst = dAStrElemOffs[a - 1U];
    UnaryRepeatParams pack{1, 1, static_cast<uint8_t>(cols / 8U), 8};
    Adds(work[dst], dAqkFp[cols * C], 0.0f, static_cast<uint64_t>(cols), 16, pack);
    Adds(work[dst + 16U * cols], dAkkFp[cols * C], 0.0f, static_cast<uint64_t>(cols), 16, pack);
  }
  UnaryRepeatParams pack16{1, 1, 2, 8};
  for (uint32_t a = 0; a < 4U; ++a) {
    const uint32_t src = a * 16U * (C + 1U);
    const uint32_t dst = 3072U + a * 512U;
    Adds(work[dst], dAqkFp[src], 0.0f, 16, 16, pack16);
    Adds(work[dst + 256U], dAkkFp[src], 0.0f, 16, 16, pack16);
  }
  PipeBarrier<PIPE_V>();
  // Four diagonal strips are 512 floats (64 blocks) apart.
  for (uint32_t group = 0; group < 4U; ++group) {
    const uint32_t off = 3072U + group * 64U;
    uint64_t qkMask[2] = {qkClearMask[group], 0};
    uint64_t kkMask[2] = {kkClearMask[group], 0};
    Duplicate(work[off], 0.0f, qkMask, 4, 1, 64);
    Duplicate(work[off + 256U], 0.0f, kkMask, 4, 1, 64);
  }
  PipeBarrier<PIPE_ALL>();
  strips.SetGlobalBuffer(dAStrBase, 5120U);
  DataCopy(strips, work, 5120U);
  CrossCoreSetFlag<0x2, PIPE_MTE3>(2U + slot);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2PackPhase2DAkk(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Phase 2 of doPack: wait for AIC WY(j) (usually already finished!), then pack ONLY 5 KB dAkk strips!
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(0U + slot);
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
  CrossCoreSetFlag<0x2, PIPE_MTE3>(2U + slot);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2PackFallbackGate(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  if (!useCubeDiag) {
    GlobalTensor<float> intraGateGmFallback;
    intraGateGmFallback.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_INTRAGATE), C * d);
    ComputeIntraGateAdjoint(gCum, acc1, acc2, dAqkFp, dAkkFp, betaFp,
                            work, bf.ReinterpretCast<float>(), rowTmp[256], scalBrcb, scale);
    PipeBarrier<PIPE_ALL>();
    DataCopy(intraGateGmFallback, work, C * d);
    PipeBarrier<PIPE_ALL>();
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
}

__aicore__ inline void B2AivUb::B2ConsumeReload(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();

  if (pipeline) {
    GlobalTensor<float> gcGm;
    gcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bc + cacheL.gCumOff) + hcIdx * C * d, C * d);
    DataCopy(gCum, gcGm, C * d);
    if (!useHeadCache) {
      GlobalTensor<float> dtGm;
      dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DT_BIAS]) + static_cast<uint64_t>(h) * d, d);
      DataCopy(dtBias, dtGm, d);
    }
    Adds(betaFp, betaSave[slot * C], 0.0f, C);
    PipeBarrier<PIPE_V>();
    Brcb(betaBrcb, betaFp, static_cast<uint8_t>(C / 8U), {1, 8});
  }

  if (useCubeDiag) {
    Duplicate(tmpFull, 0.0f, C * d);
  }
  Duplicate(work, 0.0f, 48U * d);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void B2AivUb::B2ConsumeOffDiagKCols(
    uint32_t cols, uint32_t kRowOff, LocalTensor<float> &t0,
    LocalTensor<float> &t1, LocalTensor<float> &t2, BinaryRepeatParams subRef,
    const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
    if (curR == 32U) {
      Mins(t2, t2, 0.0f, 16U * d);
    }
    PipeBarrier<PIPE_V>();
    Exp(t1, t1, 16U * d);
    if (curR == 32U) {
      Exp(t2, t2, 16U * d);
    }
    PipeBarrier<PIPE_ALL>();

    Mul(t1, s0, t1, 16U * d);
    if (curR == 32U) {
      Mul(t2, s1, t2, 16U * d);
    }
    PipeBarrier<PIPE_V>();
    Add(work[b0 * d], work[b0 * d], t1, 16U * d);
    if (curR == 32U) {
      Add(work[(b0 + 16U) * d], work[(b0 + 16U) * d], t2, 16U * d);
    }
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

__aicore__ inline void B2AivUb::B2ConsumeOffDiag(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // 2A. Rescale & accumulate FP32 AIC off-diag outputs + matched-operand dG_intra
  //     Uses free UB regions t0=acc1[0], t1=acc2[0], t2=work[48*d] for 32-row contiguous bursts!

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

      B2ConsumeOffDiagKCols(cols, kRowOff, t0, t1, t2, subRef, ctx, js);
    }
    if (!useCubeDiag) {
      Duplicate(acc1, 0.0f, 16U * d);
      Duplicate(acc2, 0.0f, 16U * d);
      Duplicate(work[48U * d], 0.0f, 16U * d);
      PipeBarrier<PIPE_V>();
    }
  }
}

__aicore__ inline void B2AivUb::B2ConsumeDiagCube(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
}

__aicore__ inline void B2AivUb::B2ConsumeDiagMixedCol(uint32_t jj, uint32_t base,
                                              LocalTensor<float> &dAqk16, LocalTensor<float> &dAkk16,
                                              const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  LocalTensor<float> q16   = buf->GetWithOffset<float>(16U * d, uDAqk);
  LocalTensor<float> k16   = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> dg16  = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16 = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prodA = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prodB = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
  BinaryRepeatParams rowBrcbP{1, 1, 1, 16, 16, 0};
  BinaryRepeatParams scalP{1, 1, 0, 16, 16, 1};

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

__aicore__ inline void B2AivUb::B2ConsumeDiagMixed(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // Vectorized jj-outer exact FP32 16x16 diagonal computation for mixed sub-blocks
  // (<=16 vector steps/block vs 136 scalar-dispatched pairs, zero overflow/clamp error).
  LocalTensor<float> q16    = buf->GetWithOffset<float>(16U * d, uDAqk);
  LocalTensor<float> k16    = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> dg16   = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16  = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prodA  = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prodB  = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
  LocalTensor<float> dAqk16 = buf->GetWithOffset<float>(256U, uMixedDAqk);
  LocalTensor<float> dAkk16 = buf->GetWithOffset<float>(256U, uMixedDAkk);
  LocalTensor<float> tmpDAqk = buf->GetWithOffset<float>(16U * C, uBf);
  LocalTensor<bfloat16_t> qkBf = buf->GetWithOffset<bfloat16_t>(32U * d, uBf + 4096U);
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
      B2ConsumeDiagMixedCol(jj, base, dAqk16, dAkk16, ctx, js);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(dgBlkGm, dg16, 16U * d);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::B2ConsumeDiagScalar(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  LocalTensor<float> dAqkDiag = buf->GetWithOffset<float>(1024U, uDAqk);
  LocalTensor<float> dAkkDiag = buf->GetWithOffset<float>(1024U, uDAqk + 4096U);
  LocalTensor<float> q16Fp    = buf->GetWithOffset<float>(16U * d, uDAqk + 8192U);
  LocalTensor<float> k16Fp    = buf->GetWithOffset<float>(16U * d, uDAqk + 16384U);
  LocalTensor<float> exp16Fp  = buf->GetWithOffset<float>(16U * d, uDAqk + 24576U);
  LocalTensor<float> prod16A  = buf->GetWithOffset<float>(16U * d, uBf);
  LocalTensor<float> prod16B  = buf->GetWithOffset<float>(16U * d, uBf + 8192U);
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

// Keep FP32 dG_q in work until the key terms are ready. Once qNorm is
// cast, its 16 KiB input bank can fold 32 independent rows at a time.
__aicore__ inline void B2AivUb::B2DenseQProjection(const B2AivCtx &ctx) {
  KDA_B2_UNPACK_CTX();
  constexpr uint32_t rows = 32U;
  BinaryRepeatParams fold{1, 1, 1, 16, 16, 16};
  BinaryRepeatParams broadcast{1, 1, 0, 16, 16, 1};
  auto partial = bf.ReinterpretCast<float>();
  for (uint32_t r = 0; r < C; r += rows) {
    Mul(partial, tmpFull[r * d], acc1[r * d], rows * d);
    PipeBarrier<PIPE_V>();
    Add(partial, partial, partial[64], 64, rows, fold);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(scalVec[r], partial, 64, rows, 1, 1, 16);
    PipeBarrier<PIPE_V>();
  }
  Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
  PipeBarrier<PIPE_V>();
  Mul(tmpFull, tmpFull, scalBrcb, 64, C, broadcast);
  Mul(tmpFull[64], tmpFull[64], scalBrcb, 64, C, broadcast);
  PipeBarrier<PIPE_V>();
  Sub(acc1, acc1, tmpFull, C * d);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void B2AivUb::B2CombineQNorm(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
  if (ctx.denseLocal) {
    B2DenseQProjection(ctx);
  } else {
    DataCopy(dGGm, work, C * d);  // inter-chunk query contribution
    PipeBarrier<PIPE_ALL>();
    Mul(work, tmpFull, acc1, C * d);
    PipeBarrier<PIPE_V>();
    Add(work, work, work[64], 64, C, foldP);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(scalVec, work, 64, static_cast<int32_t>(C), 1, 1, 16);
    PipeBarrier<PIPE_V>();
    Brcb(scalBrcb, scalVec, static_cast<uint8_t>(C / 8U), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(work, tmpFull, scalBrcb, 64, C, sMul);
    Mul(work[64], tmpFull[64], scalBrcb, 64, C, sMul);
    PipeBarrier<PIPE_V>();
    Sub(acc1, acc1, work, C * d);
    PipeBarrier<PIPE_V>();
  }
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
}

__aicore__ inline void B2AivUb::B2CombineKL2NormBwd(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
}

__aicore__ inline void B2AivUb::B2CombineKInterDGamma(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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

// acc1 is free after the query store. Reuse it for dkbg, then dkg, while
// gCum changes from G to exp(G_last - G) and work still holds dG_q.
__aicore__ inline void B2AivUb::B2DenseKeyTerms(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> dkbgGm, dkgGm;
  GlobalTensor<bfloat16_t> kGm;
  dkbgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_DKBG), C * d);
  dkgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + t->wsDkgOff) + hcIdx * C * d, C * d);
  kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bc + cacheL.kNormOff) +
                          (static_cast<uint64_t>(h) * S + tStart) * d, C * d);
  DataCopy(acc1, dkbgGm, C * d);
  Mins(tmpFull, gCum, 0.0f, C * d);
  Adds(gRef, gCum[(C - 1U) * d], 0.0f, d);
  PipeBarrier<PIPE_V>();
  Exp(tmpFull, tmpFull, C * d);
  PipeBarrier<PIPE_ALL>();
  Mul(acc1, acc1, tmpFull, C * d);
  PipeBarrier<PIPE_V>();
  Add(acc2, acc2, acc1, C * d);
  Mul(tmpFull, acc1, betaBrcb, 64, C, sMul);
  Mul(tmpFull[64], acc1[64], betaBrcb, 64, C, sMul);
  PipeBarrier<PIPE_ALL>();

  DataCopy(acc1, dkgGm, C * d);
  DataCopy(bf, kGm, C * d);
  BinaryRepeatParams subLast{1, 1, 1, 16, 0, 16};
  Sub(gCum, gRef, gCum, 64, C, subLast);
  Sub(gCum[64], gRef[64], gCum[64], 64, C, subLast);
  PipeBarrier<PIPE_V>();
  Mins(gCum, gCum, 0.0f, C * d);
  PipeBarrier<PIPE_V>();
  Exp(gCum, gCum, C * d);
  PipeBarrier<PIPE_ALL>();
  Mul(acc1, gCum, acc1, C * d);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void B2AivUb::B2LoadKeyTerms(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> dGGm;
  dGGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DG), C * d);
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
}

__aicore__ inline void B2AivUb::B2CombineKNorm(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  GlobalTensor<float> stashDkNegGm;
  stashDkNegGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(laneBase + BWDR_OFF_STASH_DKNEG), C * d);
  if (ctx.denseLocal) {
    B2DenseKeyTerms(ctx, js);
  } else {
    B2LoadKeyTerms(ctx, js);
  }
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

  // inter-chunk negative key term: work = kNorm * exp(G_last - G) * dkg
  Mul(work, gCum, acc1, C * d);
  PipeBarrier<PIPE_V>();
  Sub(tmpFull, tmpFull, work, C * d);
  PipeBarrier<PIPE_V>();
  for (uint32_t st = 32U; st >= 1U; st >>= 1) {
    Add(work, work, work[st * d], st * d);
    PipeBarrier<PIPE_V>();
  }
  B2CombineKInterDGamma(ctx, js);

  // Load stashDkNegGm -> work, combine dk_tot -> acc2
  DataCopy(work, stashDkNegGm, C * d);
  PipeBarrier<PIPE_ALL>();
  Add(work, work, acc1, C * d);
  PipeBarrier<PIPE_V>();
  Add(acc2, acc2, work, C * d);
  PipeBarrier<PIPE_V>();
  B2CombineKL2NormBwd(ctx, js);
}

__aicore__ inline void B2AivUb::B2ReverseCumsumDG(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
}

__aicore__ inline void B2AivUb::B2CombineVBetaAndRevCumsum(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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
  GlobalTensor<bfloat16_t> gInGm;
  gInGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_G_IN]) +
                            tStart * D + static_cast<uint64_t>(h) * d,
                        static_cast<uint64_t>(C) * D);
  DataCopyParams inPG{static_cast<uint16_t>(C), dBlockLen, dRowStride, 0};
  DataCopy(work.ReinterpretCast<bfloat16_t>(), gInGm, inPG);
  B2ReverseCumsumDG(ctx, js);
}

__aicore__ inline void B2AivUb::B2GateBwdCompute(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
  // (viii) kda_gate_bwd -> d_g_in + partial d_a_log, d_dt_bias
  const float A = useHeadCache ? aValCache[hSlot]
      : MegaKdaHeadIO::LoadExpALog(reinterpret_cast<__gm__ float *>(io[B_A_LOG]), h, aLogTile);
  Cast(acc1, work.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, C * d);
  PipeBarrier<PIPE_V>();
  BinaryRepeatParams bAdd{1, 1, 1, 16, 16, 0};
  auto curDtBias = useHeadCache ? dtBiasCache[hSlot * d] : dtBias;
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
  GlobalTensor<bfloat16_t> dgOutGm;
  dgOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[B_DG_IN]) +
                              tStart * D + static_cast<uint64_t>(h) * d,
                          static_cast<uint64_t>(C) * D);
  DataCopy(dgOutGm, bf, outPG);
}

__aicore__ inline void B2AivUb::B2GateBwdAccum(const B2AivCtx &ctx, const B2JobState &js) {
  KDA_B2_UNPACK_CTX();
  KDA_B2_UNPACK_JOB();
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

  if (useHeadCache) {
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
    const uint32_t tileBase = h & ~7U;
    GlobalTensor<float> paGm;
    paGm.SetGlobalBuffer(pALogPtr + tileBase, 8U);
    DataCopy(aLogTile, paGm, 8U);
    PipeBarrier<PIPE_ALL>();
    const uint32_t hInTile = h - tileBase;
    aLogTile.SetValue(hInTile, aLogTile.GetValue(hInTile) + scalVec.GetValue(0));
    PipeBarrier<PIPE_ALL>();
    DataCopy(paGm, aLogTile, 8U);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void B2AivUb::FlushB2HeadOwned(const B2AivCtx &ctx) {
  KDA_B2_UNPACK_CTX();
  if (ctx.cachePartialHeads) {
    // B3 still reduces all AIV partials. Leave other bias heads zero and
    // publish a complete zero-padded A_log row even when this lane had no jobs.
    const uint32_t first = wid & 7U;
    Duplicate(work, 0.0f, H);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t hs = 0; hs < 4U; ++hs) {
      work.SetValue(first + hs * 8U, aLogAcc[hs]);
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> paGm, pbGm;
    paGm.SetGlobalBuffer(pALogPtr, H);
    pbGm.SetGlobalBuffer(pDtBiasPtr + first * d, D - first * d);
    const uint16_t blocks = static_cast<uint16_t>(d * sizeof(float) / 32U);
    DataCopyParams scatter{4, blocks, 0, static_cast<uint16_t>(7U * blocks)};
    DataCopy(paGm, work, H);
    DataCopy(pbGm, dtBiasAcc, scatter);
    PipeBarrier<PIPE_ALL>();
  } else if (ctx.useHeadOwned) {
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
}

#undef KDA_B2_UNPACK_CTX
#undef KDA_B2_UNPACK_JOB

__aicore__ inline void B2PackJobStep(uint32_t step, const B2AivCtx &ctx, B2AivUb &ub) {
  B2JobState pjs = BuildB2JobState(step, ctx, ub, false);
  ub.B2PackPhase1Load(ctx, pjs);
  ub.B2PackPhase1OffDiag(ctx, pjs);
  ub.B2PackPhase1Diag(ctx, pjs);
  if (ctx.denseLocal) {
    ub.B2PackDenseStrips(ctx, pjs);
    return;
  }
  ub.B2PackPhase2DAkk(ctx, pjs);
  if (!ctx.useCubeDiag) {
    ub.B2PackFallbackGate(ctx, pjs);
  }
}

__aicore__ inline void B2ConsumeJobStep(uint32_t fj, const B2AivCtx &ctx, B2AivUb &ub) {
  B2JobState fjs = BuildB2JobState(fj, ctx, ub, true);
  CrossCoreWaitFlag<0x2, PIPE_MTE2>(4U + fjs.slot);
  ub.B2ConsumeReload(ctx, fjs);
  ub.B2ConsumeOffDiag(ctx, fjs);
  if (ctx.useCubeDiag) {
    ub.B2ConsumeDiagCube(ctx, fjs);
    if (fjs.mixedDiag != 0U) {
      ub.B2ConsumeDiagMixed(ctx, fjs);
    }
  } else {
    ub.B2ConsumeDiagScalar(ctx, fjs);
  }
  ub.B2CombineQNorm(ctx, fjs);
  ub.B2CombineKNorm(ctx, fjs);
  ub.B2CombineVBetaAndRevCumsum(ctx, fjs);
  ub.B2GateBwdCompute(ctx, fjs);
  ub.B2GateBwdAccum(ctx, fjs);
}

__aicore__ inline bool UseDenseLocalWave(const HyperMegaKdaGradTilingData *t) {
  return t->cpSize == 1U && t->hasVarlen == 0U && t->seqLocal == 4096U &&
         MegaKdaHeadSchedule::PartialPairWave(t->numHeads, t->numCubeCores) &&
         t->chunkSize == 64U && t->headDim == 128U;
}

__aicore__ inline void RunPhaseB2Aiv(uint32_t wid, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t core = wid >> 1;
    const uint32_t lane = wid & 1U;
    const uint32_t numCube = t->numCubeCores;
    const uint32_t S = t->seqLocal;
    const uint32_t H = t->numHeads;
    const uint32_t d = t->headDim;
    const uint32_t C = t->chunkSize;
    const uint32_t D = H * d;
    const uint32_t numChunks = t->numChunks;
    const uint32_t numPairs = H >> 1;
    const uint32_t totalJobs = numChunks * numPairs;
    const float lowerBound = BitsToFloatBwd(t->lowerBoundBits);
    const bool useCubeDiag = (t->hasLowerBound != 0U) && (lowerBound >= -5.5f);
    const bool uniqueHeadOwner = (numPairs % numCube) == 0U && (numPairs / numCube) <= 2U;
    const uint32_t jobCount = (core < totalJobs) ? ((totalJobs - 1U - core) / numCube + 1U) : 0U;
    const uint64_t aLogStrideF = ((H + 7U) & ~7U);

    B2AivCtx ctx{
        wid, core, lane, numCube, S, H, d, C, D, numChunks, numPairs,
        uniqueHeadOwner ? (numPairs / numCube) : 0U,
        BitsToFloatBwd(t->scaleBits), lowerBound, useCubeDiag,
        uniqueHeadOwner && useCubeDiag, useCubeDiag && MegaKdaHeadSchedule::FitsBiasCache(H, numCube),
        useCubeDiag && UseDenseLocalWave(t),
        useCubeDiag && jobCount > 1U,
        static_cast<uint16_t>((d * 2U) / 32U), static_cast<uint16_t>(((D - d) * 2U) / 32U),
        aLogStrideF, MegaKdaCache::ComputeLayout(S, H, d, C), io, t,
        io[B_WORKSPACE], io[B_BWD_CACHE],
        io[B_WORKSPACE] + t->wsBwdRingOff + static_cast<uint64_t>(core) * BWDR_CORE_BYTES,
        reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialALogOff) + wid * aLogStrideF,
        reinterpret_cast<__gm__ float *>(io[B_WORKSPACE] + t->wsPartialDtBiasOff) + wid * D};

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    B2AivUb ub = InitB2AivUb(pipe, buf, ctx);

    const uint32_t totalSteps = ctx.pipeline ? (jobCount + 1U) : jobCount;
    for (uint32_t step = 0U; step < totalSteps; ++step) {
      if (!ctx.pipeline || step < jobCount) {
        B2PackJobStep(step, ctx, ub);
      }
      if (!ctx.pipeline || step > 0U) {
        B2ConsumeJobStep(ctx.pipeline ? (step - 1U) : step, ctx, ub);
      }
    }
    ub.FlushB2HeadOwned(ctx);
    pipe.Destroy();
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
      const uint32_t bv = (tokMetaPtr->GetValue(r) >> MegaKdaVarlen::TOK_BWD_VALID_SHIFT) &
                          MegaKdaVarlen::TOK_BWD_VALID_MASK;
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

__aicore__ inline void RunB3HaloGroup(uint32_t g4, uint32_t cols, uint32_t S, uint32_t D,
                                      GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
                                      GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  const uint32_t inIdxs[3] = {B_Q_IN, B_K_IN, B_V_IN};
  const uint32_t wConvIdxs[3] = {B_WCONV_Q, B_WCONV_K, B_WCONV_V};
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
        reinterpret_cast<__gm__ bfloat16_t *>(io[B_SEND_BUF] + t->sendHaloOff) +
        static_cast<uint64_t>(which) * 3ULL * D;

    GlobalTensor<bfloat16_t> hGm, xGm;
    hGm.SetGlobalBuffer(fwdHaloBase + cOff, 3ULL * D);
    xGm.SetGlobalBuffer(xBase + cOff, 3ULL * D);
    DataCopyParams cp3{3, blockLen, rowStride, 0};
    DataCopy(outBf, hGm, cp3);
    DataCopy(outBf[3U * cols], xGm, cp3);
    PipeBarrier<PIPE_ALL>();
    Cast(xFp, outBf, RoundMode::CAST_NONE, 6U * cols);
    PipeBarrier<PIPE_V>();

    ComputeConvSiluBwdTileFp(xFp, w4, uFp, sFp, tmp, outBf, dSiluBase, 0ULL, 3U, cOff, D, cols, blockLen, rowStride,
        wMul,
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

struct B3ConvUb {
  LocalTensor<float> xFp;
  LocalTensor<bfloat16_t> duBuf[2];
  LocalTensor<float> w4;
  LocalTensor<float> dwAcc;
  LocalTensor<float> uFp;
  LocalTensor<float> sFp;
  LocalTensor<float> tmp;
  LocalTensor<uint32_t> metaBuf[2];
  LocalTensor<bfloat16_t> xPadBf;
  LocalTensor<bfloat16_t> outBf;
};

__aicore__ inline void RunB3ConvLoadXTile(
    uint32_t bStart, uint32_t curT, uint32_t curSlot, uint32_t cOff, uint32_t cols, uint32_t D,
    uint32_t cp, uint32_t rank, uint16_t blockLen, uint16_t rowStride,
    __gm__ bfloat16_t *xBase, __gm__ bfloat16_t *fwdHaloBase,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  auto &xFp = ub.xFp;
  auto &xPadBf = ub.xPadBf;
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
    DataCopy(ub.metaBuf[curSlot], tmGm, mLoad);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void RunB3ConvLastTile(
    uint32_t prevSlot, uint32_t prevStart, uint32_t prevT, uint32_t rEnd, uint32_t cOff,
    uint32_t cols, uint32_t S, uint32_t D, uint32_t cp, uint32_t rank, int32_t gen,
    uint16_t blockLen, uint16_t rowStride, const BinaryRepeatParams &wMul,
    bool *haloWaitedPtr, __gm__ bfloat16_t *xBase, __gm__ bfloat16_t *dxBase,
    __gm__ bfloat16_t *dSiluBase, __gm__ bfloat16_t *revHaloBase,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  (void)gen; (void)haloWaitedPtr;
  // 5. Emit dx for the LAST tile [prevStart .. rEnd-1]
  const uint32_t tmpSlot = prevSlot ^ 1U;
  if (rEnd < S) {
    GlobalTensor<bfloat16_t> xGm;
    xGm.SetGlobalBuffer(xBase + static_cast<uint64_t>(rEnd - 3U) * D + cOff, 6ULL * D);
    DataCopyParams cp6{6, blockLen, rowStride, 0};
    DataCopy(ub.xPadBf, xGm, cp6);
    PipeBarrier<PIPE_ALL>();
    Cast(ub.xFp, ub.xPadBf, RoundMode::CAST_NONE, 6U * cols);
    PipeBarrier<PIPE_V>();
    if (t->hasVarlen != 0U) {
      GlobalTensor<uint32_t> tmGm;
      tmGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(io[B_VARLEN_META]) + rEnd, 8U);
      DataCopy(ub.metaBuf[tmpSlot], tmGm, 8U);
      PipeBarrier<PIPE_ALL>();
    }
    ComputeConvSiluBwdTileFp(ub.xFp, ub.w4, ub.uFp, ub.sFp, ub.tmp, ub.duBuf[tmpSlot], dSiluBase,
                             static_cast<uint64_t>(rEnd), 3U, cOff, D, cols, blockLen, rowStride, wMul,
                             t->hasVarlen != 0U, &ub.metaBuf[tmpSlot]);
    DataCopy(ub.duBuf[prevSlot][prevT * cols], ub.duBuf[tmpSlot], 3U * cols);
    PipeBarrier<PIPE_ALL>();
  } else if (rank + 1U < cp && cp > 1U) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    if (!(*haloWaitedPtr)) {
      aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(io[B_EVENT]), ACLSHMEM_CMP_GE, gen);
      *haloWaitedPtr = true;
    }
#endif
    GlobalTensor<bfloat16_t> rhGm;
    rhGm.SetGlobalBuffer(revHaloBase + cOff, 3ULL * D);
    DataCopyParams cpH{3, blockLen, rowStride, 0};
    DataCopy(ub.duBuf[prevSlot][prevT * cols], rhGm, cpH);
    PipeBarrier<PIPE_ALL>();
  } else {
    Duplicate(ub.tmp, 0.0f, 3U * cols);
    PipeBarrier<PIPE_V>();
    Cast(ub.duBuf[prevSlot][prevT * cols], ub.tmp, RoundMode::CAST_RINT, 3U * cols);
    PipeBarrier<PIPE_ALL>();
  }
  EmitConvDxTileFp(ub.duBuf[prevSlot], ub.xFp, ub.w4, ub.uFp, ub.outBf, dxBase,
                   static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                   t->hasVarlen != 0U, &ub.metaBuf[prevSlot]);
}

__aicore__ inline void StoreB3PartialWConv(uint32_t which, uint32_t sIdx, uint32_t cOff,
                                           uint32_t cols, uint32_t hTile, uint32_t D,
                                           GM_ADDR ws, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  auto &dwAcc = ub.dwAcc;
  auto &uFp = ub.uFp;
  auto &tmp = ub.tmp;
  auto &outBf = ub.outBf;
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

__aicore__ inline void RunB3ConvBranch(
    uint32_t which, uint32_t sIdx, uint32_t cOff, uint32_t rStart, uint32_t rEnd,
    uint32_t cols, uint32_t hTile, uint32_t S, uint32_t D, uint32_t cp, uint32_t rank, int32_t gen,
    uint16_t blockLen, uint16_t rowStride, const BinaryRepeatParams &wMul, bool *haloWaited,
    GM_ADDR ws, GM_ADDR bc, const MegaKdaCache::Layout &cacheL,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3ConvUb &ub) {
  constexpr uint32_t BT = 16U;
  const uint32_t inIdxs[3] = {B_Q_IN, B_K_IN, B_V_IN};
  const uint32_t wConvIdxs[3] = {B_WCONV_Q, B_WCONV_K, B_WCONV_V};
  const uint32_t dInIdxs[3] = {B_DQ_IN, B_DK_IN, B_DV_IN};
  auto &dwAcc = ub.dwAcc;

  Duplicate(dwAcc, 0.0f, 4U * cols);
  PipeBarrier<PIPE_V>();
  if (rStart < rEnd) {
    GlobalTensor<bfloat16_t> wGm;
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(io[wConvIdxs[which]]) +
                            static_cast<uint64_t>(cOff) * 4U,
                        cols * 4U);
    DataCopy(ub.duBuf[0], wGm, cols * 4U);
    PipeBarrier<PIPE_ALL>();
    Cast(ub.tmp, ub.duBuf[0], RoundMode::CAST_NONE, cols * 4U);
    GatherConvTaps(ub.w4, ub.tmp, ub.uFp, cols);
    PipeBarrier<PIPE_ALL>();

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
      RunB3ConvLoadXTile(bStart, curT, curSlot, cOff, cols, D, cp, rank, blockLen, rowStride,
                         xBase, fwdHaloBase, io, t, ub);
      // 2. Compute duBuf[curSlot][0..curT-1] using single-cast xFp + MulAddDst!
      ComputeConvSiluBwdTileFp(ub.xFp, ub.w4, ub.uFp, ub.sFp, ub.tmp, ub.duBuf[curSlot], dSiluBase,
                               static_cast<uint64_t>(bStart), curT, cOff, D, cols, blockLen, rowStride, wMul,
                               t->hasVarlen != 0U, &ub.metaBuf[curSlot]);

      // 3. Accumulate dwAcc[tau] += sum_t duCur[t] * xFp[t + tau] (ZERO x Cast!)
      Cast(ub.uFp, ub.duBuf[curSlot], RoundMode::CAST_NONE, curT * cols);
      PipeBarrier<PIPE_V>();
      for (uint32_t tau = 0; tau < 4U; ++tau) {
        Mul(ub.tmp, ub.xFp[tau * cols], ub.uFp, curT * cols);
        PipeBarrier<PIPE_V>();
        if (t->hasVarlen != 0U && tau < 3U) {
          for (uint32_t r = 0; r < curT; ++r) {
            const uint32_t fv = ub.metaBuf[curSlot].GetValue(r) & MegaKdaVarlen::TOK_FWD_VALID_MASK;
            if (fv < (3U - tau)) {
              Duplicate(ub.tmp[r * cols], 0.0f, cols);
            }
          }
          PipeBarrier<PIPE_V>();
        }
        for (uint32_t st = curT >> 1; st >= 1U; st >>= 1) {
          Add(ub.tmp, ub.tmp, ub.tmp[st * cols], st * cols);
          PipeBarrier<PIPE_V>();
        }
        Add(dwAcc[tau * cols], dwAcc[tau * cols], ub.tmp[0], cols);
        PipeBarrier<PIPE_V>();
      }

      // 4. Emit dx for PREVIOUS tile (ZERO duCur->duPrev full copy; only 3 boundary rows copied!)
      if (hasPrev) {
        DataCopy(ub.duBuf[prevSlot][prevT * cols], ub.duBuf[curSlot], 3U * cols);
        PipeBarrier<PIPE_ALL>();
        EmitConvDxTileFp(ub.duBuf[prevSlot], ub.xFp, ub.w4, ub.uFp, ub.outBf, dxBase,
                         static_cast<uint64_t>(prevStart), prevT, cOff, D, cols, blockLen, rowStride, wMul,
                         t->hasVarlen != 0U, &ub.metaBuf[prevSlot]);
      }

      hasPrev = true;
      prevSlot = curSlot;
      prevStart = bStart;
      prevT = curT;
    }
    if (hasPrev) {
      RunB3ConvLastTile(prevSlot, prevStart, prevT, rEnd, cOff, cols, S, D, cp, rank, gen,
                        blockLen, rowStride, wMul, haloWaited, xBase, dxBase, dSiluBase, revHaloBase, io, t, ub);
    }
  }
  StoreB3PartialWConv(which, sIdx, cOff, cols, hTile, D, ws, t, ub);
}

__aicore__ inline void RunB3ActiveConvGroups(
    uint32_t wid, uint32_t numAiv, uint32_t hTile, uint32_t numGroups, uint32_t slicesPerGroup,
    bool multiSlice, uint32_t cols, int32_t gen, GM_ADDR ws, GM_ADDR bc,
    const MegaKdaCache::Layout &cacheL, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  constexpr uint32_t BT = 16U;
  const uint32_t S = t->seqLocal;
  const uint32_t D = t->numHeads * t->headDim;
  const uint32_t sIdx = multiSlice ? (wid % slicesPerGroup) : 0U;
  const uint32_t rowsPerSlice = (((S + slicesPerGroup - 1U) / slicesPerGroup) + 7U) & ~7U;
  const uint32_t rStart = sIdx * rowsPerSlice;
  const uint32_t rEnd = (rStart + rowsPerSlice <= S) ? (rStart + rowsPerSlice) : S;

  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  const uint32_t uXFp = 0;
  const uint32_t uDu0 = uXFp + (BT + 3U) * cols * 4U;
  const uint32_t uDu1 = uDu0 + (BT + 3U) * cols * 2U + 64U;
  const uint32_t uW4 = uDu1 + (BT + 3U) * cols * 2U + 64U;
  const uint32_t uDwAcc = uW4 + 4U * cols * 4U;
  const uint32_t uU = uDwAcc + 4U * cols * 4U;
  const uint32_t uS = uU + BT * cols * 4U;
  const uint32_t uTmp = uS + BT * cols * 4U;
  const uint32_t uMeta0 = uTmp + BT * cols * 4U;
  const uint32_t uMeta1 = uMeta0 + BT * 4U;
  pipe.InitBuffer(buf, uMeta1 + BT * 4U + 64U);

  LocalTensor<float> sFp = buf.GetWithOffset<float>(BT * cols, uS);
  B3ConvUb ub{
      buf.GetWithOffset<float>((BT + 3U) * cols, uXFp),
      {buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu0),
        buf.GetWithOffset<bfloat16_t>((BT + 3U) * cols, uDu1)},
      buf.GetWithOffset<float>(4U * cols, uW4),
      buf.GetWithOffset<float>(4U * cols, uDwAcc),
      buf.GetWithOffset<float>(BT * cols, uU),
      sFp,
      buf.GetWithOffset<float>(BT * cols, uTmp),
      {buf.GetWithOffset<uint32_t>(BT, uMeta0), buf.GetWithOffset<uint32_t>(BT, uMeta1)},
      sFp.ReinterpretCast<bfloat16_t>(),
      sFp.ReinterpretCast<bfloat16_t>()};

  const uint16_t blockLen = static_cast<uint16_t>((cols * 2U) / 32U);
  const uint16_t rowStride = static_cast<uint16_t>(((D - cols) * 2U) / 32U);
  const uint8_t fpRowBlk = static_cast<uint8_t>((cols * 4U) / 32U);
  BinaryRepeatParams wMul{1, 1, 1, fpRowBlk, fpRowBlk, 0};
  bool haloWaited = false;
  const uint32_t gStart = multiSlice ? (wid / slicesPerGroup) : wid;
  const uint32_t gStep = multiSlice ? numGroups : numAiv;
  for (uint32_t g4 = gStart; g4 < numGroups; g4 += gStep) {
    for (uint32_t which = 0; which < 3U; ++which) {
      RunB3ConvBranch(which, sIdx, g4 * cols, rStart, rEnd, cols, hTile, S, D, t->cpSize, t->cpRank, gen,
                      blockLen, rowStride, wMul, &haloWaited, ws, bc, cacheL, io, t, ub);
    }
  }
  pipe.Destroy();
}

struct B3EpilogueUb {
  LocalTensor<float> tmp;
  LocalTensor<float> acc;
  LocalTensor<bfloat16_t> bf;
  LocalTensor<uint32_t> gOffs;
};

__aicore__ inline void RunB3EpilogueNorm(
    uint32_t wid, uint32_t numAiv, uint32_t d,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  // 1. Reduce d_o_norm_weight [numAiv, d] -> [d] (batched load + tree reduction)
  if (wid == 0U) {
    __gm__ float *pnBase = reinterpret_cast<__gm__ float *>(ws + t->wsPartialNormOff);
    if (numAiv * d <= 8192U) {
      GlobalTensor<float> sGm;
      sGm.SetGlobalBuffer(pnBase, numAiv * d);
      DataCopy(ep.tmp, sGm, numAiv * d);
      PipeBarrier<PIPE_ALL>();
      uint32_t rem = numAiv;
      while (rem > 1U) {
        const uint32_t half = rem >> 1;
        const uint32_t odd = rem & 1U;
        Add(ep.tmp, ep.tmp, ep.tmp[(half + odd) * d], half * d);
        PipeBarrier<PIPE_V>();
        rem = half + odd;
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
      DataCopy(dGm, ep.tmp, d);
      PipeBarrier<PIPE_ALL>();
    } else {
      Duplicate(ep.acc, 0.0f, d);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t a = 0; a < numAiv; ++a) {
        GlobalTensor<float> sGm;
        sGm.SetGlobalBuffer(pnBase + a * d, d);
        DataCopy(ep.tmp, sGm, d);
        PipeBarrier<PIPE_ALL>();
        Add(ep.acc, ep.acc, ep.tmp, d);
        PipeBarrier<PIPE_ALL>();
      }
      GlobalTensor<float> dGm;
      dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DO_NORM_W]), d);
      DataCopy(dGm, ep.acc, d);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

__aicore__ inline void RunB3EpilogueALog(
    uint32_t wid, uint32_t numAiv, uint32_t H,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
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
      DataCopy(ep.tmp, srcAll, totalSlots);
      PipeBarrier<PIPE_ALL>();
      for (uint32_t a = 0; a < numAiv; ++a) {
        const uint32_t cId = a >> 1;
        const uint32_t lId = a & 1U;
        for (uint32_t hs = 0; hs < headsPerAiv; ++hs) {
          const uint32_t hOwn = ((cId + hs * t->numCubeCores) << 1) + lId;
          ep.acc.SetValue(hOwn, ep.tmp.GetValue(a * 8U + hs));
        }
      }
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<float> output;
      output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]), H);
      DataCopyExtParams copy{1, H * 4U, 0, 0, 0};
      DataCopyPad(output, ep.acc, copy);
      PipeBarrier<PIPE_ALL>();
    } else {
      const uint32_t aStride = (H + 7U) & ~7U;
      __gm__ float *base = reinterpret_cast<__gm__ float *>(ws + t->wsPartialALogOff);
      for (uint32_t h0 = 0; h0 < H; h0 += 64U) {
        const uint32_t count = (H - h0 < 64U) ? H - h0 : 64U;
        const uint32_t aligned = (count + 7U) & ~7U;
        Duplicate(ep.acc, 0.0f, aligned);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t a = 0; a < numAiv; ++a) {
          GlobalTensor<float> source;
          source.SetGlobalBuffer(base + static_cast<uint64_t>(a) * aStride + h0, aligned);
          DataCopy(ep.tmp, source, aligned);
          PipeBarrier<PIPE_ALL>();
          Add(ep.acc, ep.acc, ep.tmp, aligned);
          PipeBarrier<PIPE_ALL>();
        }
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(io[B_DA_LOG]) + h0, count);
        DataCopyExtParams copy{1, count * 4U, 0, 0, 0};
        DataCopyPad(output, ep.acc, copy);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }
}

__aicore__ inline void RunB3EpilogueDtBiasAndWConv(
    uint32_t wid, uint32_t numAiv, uint32_t H, uint32_t d, uint32_t D, uint32_t numChunks,
    uint32_t slicesPerGroup, GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  (void)H; (void)d; (void)numChunks;
  auto &tmp = ep.tmp; (void)tmp;
  auto &acc = ep.acc; (void)acc;
  // 3. Reduce d_dt_bias [numAiv, D] -> [D] (already written directly in B2 when useHeadOwnedB3)
  const float lowerBoundB3 = BitsToFloatBwd(t->lowerBoundBits);
  const bool useHeadOwnedB3 = (t->hasLowerBound != 0U) && (lowerBoundB3 >= -5.5f) &&
                              ((H >> 1) % t->numCubeCores) == 0U && ((H >> 1) / t->numCubeCores) <= 2U;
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
}

__aicore__ inline void RunB3EpilogueBetaTranspose(
    uint32_t wid, uint32_t numAiv, uint32_t S, uint32_t H,
    GM_ADDR ws, GM_ADDR *io, const HyperMegaKdaGradTilingData *t, B3EpilogueUb &ep) {
  auto &tmp = ep.tmp; (void)tmp;
  auto &acc = ep.acc; (void)acc;
  auto &bf = ep.bf; (void)bf;
  auto &gOffs = ep.gOffs; (void)gOffs;
  // 5. Vectorized 48-AIV Transpose d_beta_in [H, S] FP32 -> [S, H] BF16
  const uint32_t C = t->chunkSize;
  const uint32_t numChunks = t->numChunks;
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
}

__aicore__ inline void RunB3HaloExchange(
    uint32_t wid, uint32_t rank, uint32_t activeAivs, uint32_t numGroups, uint32_t slicesPerGroup,
    bool multiSlice, uint32_t cols, uint32_t S, uint32_t D, int32_t gen, GM_ADDR ws, GM_ADDR bc,
    const MegaKdaCache::Layout &cacheL, GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  if (rank > 0U && wid < activeAivs && (!multiSlice || (wid % slicesPerGroup) == 0U)) {
    const uint32_t gStart = multiSlice ? (wid / slicesPerGroup) : wid;
    const uint32_t gStep = multiSlice ? numGroups : (2U * t->numCubeCores);
    for (uint32_t g4 = gStart; g4 < numGroups; g4 += gStep) {
      RunB3HaloGroup(g4, cols, S, D, ws, bc, cacheL, io, t);
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
  if (wid == 0U && rank > 0U) {
    const uint32_t elems3 = 3U * D;
    BwdShmemPutSet(io[B_RECV_BUF], io[B_SEND_BUF], io[B_EVENT], 0, gen,
                   static_cast<int64_t>(t->recvHaloOff), static_cast<int64_t>(t->sendHaloOff),
                   static_cast<int64_t>(3ULL * elems3 * 2ULL), static_cast<int64_t>(rank - 1U), true);
  }
#endif
  PipeBarrier<PIPE_ALL>();
  SyncAll();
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
    const bool multiSlice = (numAiv >= numGroups);
    const uint32_t slicesPerGroup = multiSlice ? (numAiv / numGroups) : 1U;
    const uint32_t activeAivs = multiSlice ? (numGroups * slicesPerGroup) : numAiv;
    const uint32_t cols = hTile * d;

    if (cp > 1U) {
      RunB3HaloExchange(wid, rank, activeAivs, numGroups, slicesPerGroup, multiSlice, cols, S, D,
                        gen, ws, bc, cacheL, io, t);
    } else {
      SyncAll();
    }

    if (wid < activeAivs) {
      RunB3ActiveConvGroups(wid, numAiv, hTile, numGroups, slicesPerGroup, multiSlice, cols,
                            gen, ws, bc, cacheL, io, t);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();

    {
      TPipe pipe;
      TBuf<TPosition::VECCALC> buf;
      pipe.InitBuffer(buf, 8192U * 4U + 4096U * 4U + 4096U * 2U + 1024U * 4U + 64U);
      LocalTensor<float> tmp      = buf.GetWithOffset<float>(8192U, 0);
      LocalTensor<float> acc      = buf.GetWithOffset<float>(4096U, 8192U * 4U);
      LocalTensor<bfloat16_t> bf  = buf.GetWithOffset<bfloat16_t>(4096U, 12288U * 4U);
      LocalTensor<uint32_t> gOffs = buf.GetWithOffset<uint32_t>(1024U, 12288U * 4U + 4096U * 2U);
      B3EpilogueUb ep{tmp, acc, bf, gOffs};
      RunB3EpilogueNorm(wid, numAiv, d, ws, io, t, ep);
      RunB3EpilogueALog(wid, numAiv, H, ws, io, t, ep);
      RunB3EpilogueDtBiasAndWConv(wid, numAiv, H, d, D, numChunks, slicesPerGroup, ws, io, t, ep);
      RunB3EpilogueBetaTranspose(wid, numAiv, S, H, ws, io, t, ep);
      pipe.Destroy();
    }
  }
}

// Separate from the forward wave signals and the invocation barrier lines.
constexpr uint32_t BWD_PREFIX_SIGNAL_MIN = 1536U;
constexpr uint32_t FWD_PREFIX_WAVE_BASE = 256U;

__aicore__ inline uint32_t BwdPrefixSignalBase(const HyperMegaKdaGradTilingData *t) {
  const uint32_t forwardEnd = FWD_PREFIX_WAVE_BASE + 2U * t->numHeads * (t->scanRounds + 2U);
  return forwardEnd > BWD_PREFIX_SIGNAL_MIN ? forwardEnd : BWD_PREFIX_SIGNAL_MIN;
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

__aicore__ inline bool KeepBwdPrefixExclA(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 1U < t->scanRounds && (t->cpRank + (2U << round) < t->cpSize);
}

__aicore__ inline bool KeepBwdPrefixSelfA(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 2U < t->scanRounds && (t->cpRank + (2U << round) < t->cpSize);
}

__aicore__ inline bool UpdateBwdPrefixSelf(const HyperMegaKdaGradTilingData *t, uint32_t round) {
  return round + 1U < t->scanRounds && t->cpRank >= (2U << round);
}

__aicore__ inline void SendBwdPrefixRound(GM_ADDR rb, GM_ADDR sb, GM_ADDR ev,
                                          const HyperMegaKdaGradTilingData *t, int32_t gen,
                                          uint32_t sub, uint32_t head, uint32_t round,
                                          uint64_t off, uint64_t halfBytes) {
  const uint32_t distance = 1U << round;
  const uint32_t rank = t->cpRank;
  if (rank >= distance) {
    const uint32_t signal = BwdPrefixSignal(t, round, head, sub);
    const uint64_t src = t->sendScanOff + off;
    const uint64_t dst = t->recvScanOff + round * t->scanSlotBytes + off;
    const uint32_t peer = rank - distance;
    const bool sendA = (round + 1U < t->scanRounds) && (peer + 2U * distance < t->cpSize);
    BwdShmemPutSet(rb, sb, ev, signal, gen, dst, src, halfBytes, peer, !sendA);
    if (sendA) {
      BwdShmemPutSet(rb, sb, ev, signal, gen, dst + t->scanHalfBytes, src + t->scanHalfBytes,
                     halfBytes, peer, true);
    }
  }
}

__aicore__ inline void RunBwdPrefixHeadScanAiv(uint32_t wid, int32_t gen, uint32_t h, uint32_t sub,
                                               GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                               GM_ADDR self, GM_ADDR excl, uint32_t half,
                                               uint64_t halfBytes) {
  const uint32_t rank = t->cpRank;
  const uint32_t cp = t->cpSize;
  GM_ADDR ev = io[B_EVENT];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  const uint64_t off = (2ULL * h + sub) * halfBytes;
  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    SendBwdPrefixRound(rb, sb, ev, t, gen, sub, h, k, off, halfBytes);
    if (rank + (1U << k) < cp) {
      aclshmem_signal_wait_until(
          reinterpret_cast<__gm__ int32_t *>(ev) + BwdPrefixSignal(t, k, h, sub),
          ACLSHMEM_CMP_GE, gen);
      GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
      if (k == 0U) {
        CopyBwdPrefixHead(peer, excl, off, half, t->scanHalfBytes, KeepBwdPrefixExclA(t, k) ? 2U : 1U);
      } else {
        MergeBwdPrefixStateAiv(wid, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k), true);
      }
      if (UpdateBwdPrefixSelf(t, k)) {
        MergeBwdPrefixStateAiv(wid, io, t, self, peer, h, KeepBwdPrefixSelfA(t, k), true);
      }
    }
  }
}

// On non-final ranks, compute local gradients while building the summary.
// After replay from the true incoming gradient, identical dH implies identical
// earlier chunks. Otherwise replay continues to completion without approximation.
__aicore__ inline bool CanReuseB1Prefix(const HyperMegaKdaGradTilingData *t) {
  return t->cpSize == 8U && t->cpRank + 1U < t->cpSize && t->headDim == 128U &&
         MegaKdaHeadSchedule::PartialPairWave(t->numHeads, t->numCubeCores) &&
         (t->numChunks == 16U || t->numChunks == 32U);
}

__aicore__ inline void RunBwdPrefixWavesAiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                            const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIV {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t sub = wid & 1U;
    const uint32_t half = t->headDim * t->headDim / 2U;
    const uint32_t cores = t->numCubeCores;
    GM_ADDR self = io[B_SEND_BUF] + t->sendScanOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    const uint64_t halfBytes = half * sizeof(float);
    const bool reuse = CanReuseB1Prefix(t);
    const uint32_t headsPerGroup = 2U * cores;
    for (uint32_t base = wid >> 1U; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = base + cores < t->numHeads;
      const uint32_t slots = twoHeads ? 2U : 1U;
      if (rank > 0U || reuse) {
        RunPhaseB1BwdHAiv(wid, io, t, false, rank > 0U, !reuse && rank + 1U < cp, twoHeads, base,
                          true, nullptr, true, reuse ? B1Reuse::Save : B1Reuse::None);
      }
      for (uint32_t slot = 0; slot < slots; ++slot) {
        RunBwdPrefixHeadScanAiv(wid, gen, base + slot * cores, sub, io, t, self, excl, half, halfBytes);
      }
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAiv(wid, io, t, true, false, false, twoHeads, base, true, excl, false,
                          reuse ? B1Reuse::Check : B1Reuse::None);
      }
    }
  }
}

__aicore__ inline void RunBwdPrefixWavesAic(uint32_t core, GM_ADDR *io,
                                            const HyperMegaKdaGradTilingData *t) {
  if ASCEND_IS_AIC {
    const uint32_t rank = t->cpRank;
    const uint32_t cp = t->cpSize;
    const uint32_t cores = t->numCubeCores;
    const bool reuse = CanReuseB1Prefix(t);
    const uint32_t headsPerGroup = 2U * cores;
    GM_ADDR self = io[B_SEND_BUF] + t->sendScanOff;
    GM_ADDR excl = io[B_WORKSPACE] + t->wsRevExclOff;
    GM_ADDR rb = io[B_RECV_BUF];
    for (uint32_t base = core; base < t->numHeads; base += headsPerGroup) {
      const bool twoHeads = base + cores < t->numHeads;
      const uint32_t slots = twoHeads ? 2U : 1U;
      if (rank > 0U || reuse) {
        RunPhaseB1BwdHAic(core, io, t, !reuse && rank + 1U < cp, twoHeads, base,
                          reuse ? B1Reuse::Save : B1Reuse::None);
      }
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const uint32_t h = base + slot * cores;
        for (uint32_t k = 0; k < t->scanRounds; ++k) {
          if (rank + (1U << k) >= cp) {
            continue;
          }
          GM_ADDR peer = rb + t->recvScanOff + k * t->scanSlotBytes;
          if (k != 0U) {
            MergeBwdPrefixStateAic(core, io, t, excl, peer, h, KeepBwdPrefixExclA(t, k), true, nullptr);
          }
          if (UpdateBwdPrefixSelf(t, k)) {
            MergeBwdPrefixStateAic(core, io, t, self, peer, h, KeepBwdPrefixSelfA(t, k), true, nullptr);
          }
        }
      }
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAic(core, io, t, false, twoHeads, base, reuse ? B1Reuse::Check : B1Reuse::None);
      }
    }
  }
}

__aicore__ inline void RunGradAllGatherB1Aiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                             const HyperMegaKdaGradTilingData *t,
                                             uint32_t stripes, bool checkZero,
                                             GM_ADDR *initialStateOut) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  GM_ADDR ev = io[B_EVENT];
  const uint64_t stateFloats = static_cast<uint64_t>(H) * d * d;

  const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAiv(
      ev, sb + t->sendScanOff, t->eventCounterBytes, wid, numAiv, rank, cp, gen,
      H, d, H, t->scanHalfBytes, rank > 0U, rank + 1U < cp);
  const uint32_t first = (zeroTransition && rank + 1U < cp) ? (rank + 1U) : (cp - 1U);
  if (rank > 0U) {
    const uint32_t numDests = zeroTransition ? 1U : rank;
    const uint32_t firstDst = zeroTransition ? (rank - 1U) : 0U;
    const uint32_t totalTasks = numDests * stripes;
    const bool hasA = (rank + 1U < cp) && !zeroTransition;
    const int64_t nBytes = static_cast<int64_t>(hasA ? t->scanSlotBytes : t->scanHalfBytes);
    for (uint32_t task = wid; task < totalTasks; task += numAiv) {
      const uint32_t dst = firstDst + (task / stripes);
      const uint32_t stripe = task % stripes;
      const int64_t sigOff = MegaKdaStateStripe::Signal(rank, stripe, cp);
      const uint64_t begin = MegaKdaStateStripe::Offset(nBytes, stripe, stripes);
      const uint64_t end = MegaKdaStateStripe::Offset(nBytes, stripe + 1U, stripes);
      BwdShmemPutSet(rb, sb, ev, sigOff, gen,
                     t->recvScanOff + rank * t->scanSlotBytes + begin,
                     t->sendScanOff + begin, end - begin, static_cast<int64_t>(dst), true);
    }
  }
  if (rank + 1U < cp) {
    for (uint32_t src = rank + 1U; src <= first; ++src) {
      MegaKdaStateStripe::WaitProducer(ev, src, cp, stripes, gen, wid, numAiv);
    }
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();

  if (rank + 1U < cp) {
    GM_ADDR lastD = rb + t->recvScanOff + first * t->scanSlotBytes;
    if (first == rank + 1U) {
      *initialStateOut = lastD;
    } else {
      RunBwdCopyStateAiv(wid, lastD, ws + t->wsRevExclOff, stateFloats, numAiv);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      for (int32_t src = static_cast<int32_t>(cp) - 2; src >= static_cast<int32_t>(rank) + 1; --src) {
        GM_ADDR slotBase = rb + t->recvScanOff + static_cast<uint64_t>(src) * t->scanSlotBytes;
        RunBwdMatmul128Aiv(wid, io, t, slotBase + t->scanHalfBytes, ws + t->wsRevExclOff,
                           slotBase, ws + t->wsRevExclOff);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
      *initialStateOut = ws + t->wsRevExclOff;
    }
  }
}

__aicore__ inline void RunGradPrefixFallbackRoundSendWait(
    uint32_t wid, int32_t gen, uint32_t k, uint32_t dist, uint32_t stripes,
    GM_ADDR *io, const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  GM_ADDR ev = io[B_EVENT];
  if (rank >= dist && wid < stripes) {
    const uint32_t dst = rank - dist;
    const bool sendHasA = (rank + dist < cp);
    const uint64_t sendBytes = sendHasA ? t->scanSlotBytes : t->scanHalfBytes;
    const int64_t sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
    const int64_t srcOff = static_cast<int64_t>(t->sendScanOff);
    const int64_t dstOff = static_cast<int64_t>(t->recvScanOff + k * t->scanSlotBytes);
    const uint64_t begin = MegaKdaStateStripe::Offset(sendBytes, wid, stripes);
    const uint64_t end = MegaKdaStateStripe::Offset(sendBytes, wid + 1U, stripes);
    BwdShmemPutSet(rb, sb, ev, sigOff, gen, dstOff + begin, srcOff + begin, end - begin,
                   static_cast<int64_t>(dst), true);
  }
  if (rank + dist < cp && wid < stripes) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    const auto sigOff = MegaKdaStateStripe::Signal(k, wid, t->scanRounds);
    aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t *>(ev) + sigOff, ACLSHMEM_CMP_GE, gen);
#endif
  }
  PipeBarrier<PIPE_ALL>();
  SyncAll();
}

__aicore__ inline void RunGradPrefixFallbackB1Aiv(uint32_t wid, int32_t gen, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t,
                                                  uint32_t stripes) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR sb = io[B_SEND_BUF];
  GM_ADDR rb = io[B_RECV_BUF];
  const uint64_t stateFloats = static_cast<uint64_t>(H) * d * d;
  bool hasExcl = false;

  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    const uint32_t dist = 1U << k;
    RunGradPrefixFallbackRoundSendWait(wid, gen, k, dist, stripes, io, t);
    if (rank + dist < cp) {
      GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
      const bool peerHasA = (rank + 2U * dist < cp);
      const uint64_t copyFloats = peerHasA ? (2ULL * stateFloats) : stateFloats;
      if (!hasExcl) {
        RunBwdCopyStateAiv(wid, peerSlot, ws + t->wsRevExclOff, copyFloats, numAiv);
        hasExcl = true;
      } else {
        RunBwdMatmul128Aiv(wid, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot,
                           ws + t->wsRevExclOff, ws + t->wsRevExclOff);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (k + 1U < t->scanRounds && peerHasA) {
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
        if (peerHasA) {
          RunBwdMatmul128Aiv(wid, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevSelfOff + t->scanHalfBytes, nullptr,
                             ws + t->wsRevSelfOff + t->scanHalfBytes);
          PipeBarrier<PIPE_ALL>();
          SyncAll();
        }
        RunBwdCopyStateAiv(wid, ws + t->wsRevSelfOff, sb + t->sendScanOff, copyFloats, numAiv);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
    }
  }
}

__aicore__ inline void RunGradPrefixFallbackB1Aic(uint32_t core, GM_ADDR *io,
                                                  const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR rb = io[B_RECV_BUF];
  bool hasExcl = false;
  for (uint32_t k = 0; k < t->scanRounds; ++k) {
    const uint32_t dist = 1U << k;
    SyncAll();
    if (rank + dist < cp) {
      GM_ADDR peerSlot = rb + t->recvScanOff + static_cast<uint64_t>(k) * t->scanSlotBytes;
      const bool peerHasA = (rank + 2U * dist < cp);
      if (!hasExcl) {
        hasExcl = true;
      } else {
        RunBwdMatmul128Aic(core, io, t, ws + t->wsRevExclOff + t->scanHalfBytes, peerSlot, true);
        SyncAll();
        if (k + 1U < t->scanRounds && peerHasA) {
          RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevExclOff + t->scanHalfBytes, false);
        }
      }
      SyncAll();
      if (k + 1U < t->scanRounds && rank > 0U) {
        RunBwdMatmul128Aic(core, io, t, ws + t->wsRevSelfOff + t->scanHalfBytes, peerSlot, true);
        SyncAll();
        if (peerHasA) {
          RunBwdMatmul128Aic(core, io, t, peerSlot + t->scanHalfBytes,
                             ws + t->wsRevSelfOff + t->scanHalfBytes, false);
          SyncAll();
        }
        SyncAll();
      }
    }
  }
}

__aicore__ inline void RunGradCpFallbackB1Aic(uint32_t core, GM_ADDR *io,
                                              const HyperMegaKdaGradTilingData *t,
                                              bool isPrefix, bool checkZero) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t numAiv = 2U * t->numCubeCores;
  GM_ADDR ev = io[B_EVENT];
  GM_ADDR ws = io[B_WORKSPACE];
  GM_ADDR rb = io[B_RECV_BUF];

  if (rank + 1U == cp) {
    RunPhaseB1BwdHAic(core, io, t, false);
  } else if (rank > 0U) {
    RunPhaseB1BwdHAic(core, io, t, true);
  }
  SyncAll();

  if (!isPrefix) {
    const bool zeroTransition = checkZero && MegaKdaZeroTransition::DecideAic(ev, t->eventCounterBytes, cp, numAiv);
    SyncAll();
    if (rank + 1U < cp && !zeroTransition && (cp - 1U) > (rank + 1U)) {
      SyncAll();
      for (int32_t src = static_cast<int32_t>(cp) - 2; src >= static_cast<int32_t>(rank) + 1; --src) {
        GM_ADDR slotBase = rb + t->recvScanOff + static_cast<uint64_t>(src) * t->scanSlotBytes;
        RunBwdMatmul128Aic(core, io, t, slotBase + t->scanHalfBytes, ws + t->wsRevExclOff, true);
        SyncAll();
      }
    }
  } else {
    RunGradPrefixFallbackB1Aic(core, io, t);
  }
  if (rank + 1U < cp) {
    RunPhaseB1BwdHAic(core, io, t, false);
  }
  SyncAll();
}

// Interleave the two reverse scans only on cores that own a second head.
// A paired iteration advances both heads, so there must be no unpaired tail on that core.
__aicore__ inline bool PairLocalB1Heads(uint32_t core, const HyperMegaKdaGradTilingData *t) {
  return UseDenseLocalWave(t) && core + t->numCubeCores < t->numHeads;
}

__aicore__ inline void RunGradStateAiv(uint32_t wid, int32_t gen, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                          bool isPrefix, bool prefixWaves, uint32_t stripes, bool checkZero) {
  const uint32_t cp = t->cpSize;
  const uint32_t rank = t->cpRank;
  const uint32_t H = t->numHeads;
  if (cp == 1U) {
    RunPhaseB1BwdHAiv(wid, io, t, false, false, false, PairLocalB1Heads(wid >> 1U, t));
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  } else if (prefixWaves) {
    RunBwdPrefixWavesAiv(wid, gen, io, t);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  } else {
    if (rank + 1U == cp) {
      RunPhaseB1BwdHAiv(wid, io, t, false, true, false, false, H, false);
    } else if (rank > 0U) {
      RunPhaseB1BwdHAiv(wid, io, t, false, true, true, false, H, false);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    GM_ADDR initialState = nullptr;
    if (!isPrefix) {
      RunGradAllGatherB1Aiv(wid, gen, io, t, stripes, checkZero, &initialState);
    } else {
      RunGradPrefixFallbackB1Aiv(wid, gen, io, t, stripes);
    }
    if (rank + 1U < cp) {
      RunPhaseB1BwdHAiv(wid, io, t, true, false, false, false, H, false, initialState);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }
}

__aicore__ inline void RunGradStateAic(uint32_t core, GM_ADDR *io, const HyperMegaKdaGradTilingData *t,
                                          bool isPrefix, bool prefixWaves, bool checkZero) {
  const uint32_t cp = t->cpSize;
  if (cp == 1U) {
    RunPhaseB1BwdHAic(core, io, t, false, PairLocalB1Heads(core, t));
    SyncAll();
  } else if (prefixWaves) {
    RunBwdPrefixWavesAic(core, io, t);
    SyncAll();
  } else {
    RunGradCpFallbackB1Aic(core, io, t, isPrefix, checkZero);
  }
}

struct GradCpPlan {
  bool isPrefix;
  bool prefixWaves;
  uint32_t stripes;
  bool checkZero;
};

__aicore__ inline GradCpPlan BuildGradCpPlan(const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const uint32_t H = t->numHeads;
  const uint32_t d = t->headDim;
  const uint32_t numAiv = 2U * t->numCubeCores;
  const bool isPrefix = (t->cpMode == 2U);
  const uint32_t stripes = MegaKdaStateStripe::Count(H, cp, numAiv, isPrefix, t->scanRounds, t->eventCounterBytes);
  const uint64_t eventLines = t->eventCounterBytes / 64U;
  const bool checkZero = !isPrefix && cp >= 4U && H >= 32U && d == 128U &&
                         eventLines >= MegaKdaZeroTransition::RequiredLines(cp, numAiv, stripes);
  const uint64_t prefixLines = BwdPrefixSignalBase(t) + 2ULL * H * t->scanRounds + 2ULL * (cp + 1U);
  const bool prefixWaves = isPrefix && cp > 1U && d == 128U && t->chunkSize == 64U && eventLines >= prefixLines;
  return {isPrefix, prefixWaves, stripes, checkZero};
}

__aicore__ inline void BeginGradPipeline(
    uint32_t blockIdx, GM_ADDR ev, const HyperMegaKdaGradTilingData *t, int32_t &gen) {
  const uint32_t cp = t->cpSize;
  if ASCEND_IS_AIV {
    BwdShmemGenBarrier(blockIdx, ev, t->eventCounterBytes, cp, t->cpRank, false);
    PipeBarrier<PIPE_ALL>();
  }
  SyncAll();
  if ASCEND_IS_AIV {
    gen = BwdReadReadyGen(blockIdx, ev, t->eventCounterBytes, cp);
  }
}

__aicore__ inline void RunHyperMegaKdaGrad(uint32_t blockIdx, GM_ADDR *io, GM_ADDR config,
                                           const HyperMegaKdaGradTilingData *t) {
  const uint32_t cp = t->cpSize;
  const GradCpPlan plan = BuildGradCpPlan(t);
  using MulticoreRuntime::TaskType;
  int32_t gen = 1;
  GM_ADDR ev = io[B_EVENT];
  auto dispatch = [&](TaskType stage, uint32_t) __aicore__ {
    switch (stage) {
      case TaskType::TASK_KDA_GRAD_BEGIN:
        BeginGradPipeline(blockIdx, ev, t, gen);
        break;
      case TaskType::TASK_KDA_GRAD_NORM:
        if ASCEND_IS_AIV {
          RunPhaseB0RmsNormBwd(blockIdx, io, t);
          PipeBarrier<PIPE_ALL>();
        }
        SyncAll();
        break;
      case TaskType::TASK_KDA_GRAD_STATE:
        if ASCEND_IS_AIV {
          RunGradStateAiv(blockIdx, gen, io, t, plan.isPrefix, plan.prefixWaves, plan.stripes, plan.checkZero);
        } else {
          RunGradStateAic(blockIdx, io, t, plan.isPrefix, plan.prefixWaves, plan.checkZero);
        }
        break;
      case TaskType::TASK_KDA_GRAD_PREPARE:
        if ASCEND_IS_AIV {
          RunPhaseB2Aiv(blockIdx, io, t);
          PipeBarrier<PIPE_ALL>();
        } else {
          RunPhaseB2Aic(blockIdx, io, t);
        }
        SyncAll();
        break;
      case TaskType::TASK_KDA_GRAD_CONV:
        if ASCEND_IS_AIV {
          RunPhaseB3ConvBwdAndReduce(blockIdx, gen, io, t);
          PipeBarrier<PIPE_ALL>();
        } else {
          // Match B3's reduction and optional halo barriers on every Cube.
          SyncAll();
          if (cp > 1U) SyncAll();
          SyncAll();
        }
        SyncAll();
        break;
      case TaskType::TASK_KDA_GRAD_END:
        if ASCEND_IS_AIV {
          BwdShmemGenBarrier(blockIdx, ev, t->eventCounterBytes, cp, t->cpRank, true);
          PipeBarrier<PIPE_ALL>();
        }
        SyncAll();
        break;
      default:
        AscendC::Trap();
    }
  };
  const TaskType stages[] = {
      TaskType::TASK_KDA_GRAD_BEGIN, TaskType::TASK_KDA_GRAD_NORM, TaskType::TASK_KDA_GRAD_STATE,
      TaskType::TASK_KDA_GRAD_PREPARE, TaskType::TASK_KDA_GRAD_CONV, TaskType::TASK_KDA_GRAD_END};
  const uint32_t skip = cp > 1U ? 0U : 1U;
  const MulticoreRuntime::MixedPipelinePlan expected{
      stages + skip, 6U - 2U * skip, t->numCubeCores};
  MulticoreRuntime::RunMixedPipeline(config, t->runtimeConfigBytes, t->numCubeCores, blockIdx, expected, dispatch);
}

}  // namespace MulticoreKdaBwd

#endif  // HYPER_MEGA_KDA_BWD_FAST_H

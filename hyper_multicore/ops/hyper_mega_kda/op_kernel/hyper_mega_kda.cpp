/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "arch22/flashserve_kda/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "arch22/flashserve_kda/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"
#include "arch22/flashserve_kda/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h"
#include "arch22/flashserve_kda/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h"
#include "arch22/flashserve_kda/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#include "common/mega_kda/fs_bwd_cache_layout.h"
#include "common/mega_kda/fs_cp_shmem.h"
#include "common/matmul_task.h"
#include "common/mega_kda/kda_fs_tiling.h"
#include "kda_fs_outer_fwd.h"
#include "runtime/worker_kernel.h"

namespace {

using namespace MulticoreRuntime;
using namespace MulticoreKdaFs;

constexpr uint32_t IDX_Q_IN         = 0U;
constexpr uint32_t IDX_K_IN         = 1U;
constexpr uint32_t IDX_V_IN         = 2U;
constexpr uint32_t IDX_G_IN         = 3U;
constexpr uint32_t IDX_BETA_IN      = 4U;
constexpr uint32_t IDX_G_OUT        = 5U;
constexpr uint32_t IDX_W_CONV_Q     = 6U;
constexpr uint32_t IDX_W_CONV_K     = 7U;
constexpr uint32_t IDX_W_CONV_V     = 8U;
constexpr uint32_t IDX_A_LOG        = 9U;
constexpr uint32_t IDX_DT_BIAS      = 10U;
constexpr uint32_t IDX_O_NORM_W     = 11U;
constexpr uint32_t IDX_CU_SEQLENS   = 12U;
constexpr uint32_t IDX_CHUNK_IDX    = 13U;
constexpr uint32_t IDX_KDA_TILING   = 14U;
constexpr uint32_t IDX_RUNTIME_CFG  = 15U;
constexpr uint32_t IDX_EVENTS       = 16U;
constexpr uint32_t IDX_DIAG         = 17U;
constexpr uint32_t IDX_BWD_CACHE    = 18U;
constexpr uint32_t IDX_INIT_STATE   = 19U;
constexpr uint32_t IDX_CONV_STATE   = 20U;
constexpr uint32_t IDX_FINAL_STATE  = 21U;
constexpr uint32_t IDX_FINAL_CONV   = 22U;
constexpr uint32_t IDX_COMM_SEND    = 23U;
constexpr uint32_t IDX_COMM_RECV     = 24U;
constexpr uint32_t IDX_HIDDEN_STATES = 25U;
constexpr uint32_t IDX_W_G_PROJ      = 26U;
constexpr uint32_t IDX_OUT           = 27U;
constexpr uint32_t IDX_WORKSPACE     = 28U;
constexpr uint32_t IDX_TILING        = 29U;

__aicore__ inline void LoadSubtaskRecord(GM_ADDR tableBase, uint32_t byteOffset, KdaFsSubtaskRecord &rec) {
  auto base = reinterpret_cast<__gm__ uint32_t *>(tableBase + byteOffset);
  AscendC::GlobalTensor<uint32_t> gt;
  constexpr uint32_t kWords = sizeof(KdaFsSubtaskRecord) / sizeof(uint32_t);
  gt.SetGlobalBuffer(base, kWords);
  AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(gt[0]);
  AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(gt[16]);
  uint32_t *dst = reinterpret_cast<uint32_t *>(&rec);
  for (uint32_t i = 0U; i < kWords; ++i) {
    dst[i] = gt.GetValue(i);
  }
}

struct FsFwdArena {
  GM_ADDR qNorm;
  GM_ADDR kNorm;
  GM_ADDR vConv;
  GM_ADDR qRstd;
  GM_ADDR kRstd;
  GM_ADDR gHm;
  GM_ADDR betaHm;
  GM_ADDR betaEff;
  GM_ADDR gk;
  GM_ADDR aqk;
  GM_ADDR akk;
  GM_ADDR w;
  GM_ADDR u;
  GM_ADDR qg;
  GM_ADDR kg;
  GM_ADDR qgScaled;
  GM_ADDR h;
  GM_ADDR vNew;
  GM_ADDR oAttn;
  GM_ADDR oRstd;
  GM_ADDR cpInitState;
  GM_ADDR cpFinalState;
  GM_ADDR cpConvState;
  GM_ADDR cpTransMSave;
  GM_ADDR cpScanTmp;
  GM_ADDR coreScratch;
};

__aicore__ inline GM_ADDR PickArenaAddr(GM_ADDR bwdCache, GM_ADDR userWs, uint64_t cOff, uint64_t wOff) {
  return (cOff != FS_INVALID_OFFSET) ? (bwdCache + cOff) : (userWs + wOff);
}

__aicore__ inline FsFwdArena ResolveFwdArena(GM_ADDR bwdCache, GM_ADDR userWs,
                                             uint32_t S, uint32_t H, uint32_t totalChunks,
                                             uint32_t saveMode, uint32_t numCubeCores,
                                             uint32_t seqNum, uint32_t cpSize) {
  const auto c = ComputeFsBwdCacheLayout(S, H, totalChunks, saveMode, cpSize);
  const auto w = ComputeFsFwdWorkspaceLayout(S, H, totalChunks, saveMode, numCubeCores, seqNum, cpSize);
  FsFwdArena a{};
  a.qNorm        = PickArenaAddr(bwdCache, userWs, c.qNormOff, w.qNormOff);
  a.kNorm        = PickArenaAddr(bwdCache, userWs, c.kNormOff, w.kNormOff);
  a.vConv        = PickArenaAddr(bwdCache, userWs, c.vConvOff, w.vConvOff);
  a.qRstd        = (c.qRstdOff != FS_INVALID_OFFSET) ? (bwdCache + c.qRstdOff) : nullptr;
  a.kRstd        = (c.kRstdOff != FS_INVALID_OFFSET) ? (bwdCache + c.kRstdOff) : nullptr;
  a.gHm          = PickArenaAddr(bwdCache, userWs, c.gHmOff, w.gHmOff);
  a.betaHm       = userWs + w.betaHmOff;
  a.betaEff      = PickArenaAddr(bwdCache, userWs, c.betaEffOff, w.betaEffOff);
  a.gk           = PickArenaAddr(bwdCache, userWs, c.gkOff, w.gkOff);
  a.aqk          = PickArenaAddr(bwdCache, userWs, c.aqkOff, w.aqkOff);
  a.akk          = PickArenaAddr(bwdCache, userWs, c.akkOff, w.akkOff);
  a.w            = PickArenaAddr(bwdCache, userWs, c.wOff, w.wOff);
  a.u            = userWs + w.uOff;
  a.qg           = PickArenaAddr(bwdCache, userWs, c.qgOff, w.qgOff);
  a.kg           = PickArenaAddr(bwdCache, userWs, c.kgOff, w.kgOff);
  a.qgScaled     = userWs + w.qgScaledOff;
  a.h            = PickArenaAddr(bwdCache, userWs, c.hOff, w.hOff);
  a.vNew         = PickArenaAddr(bwdCache, userWs, c.vNewOff, w.vNewOff);
  a.oAttn        = PickArenaAddr(bwdCache, userWs, c.oAttnOff, w.oAttnOff);
  a.oRstd        = (c.oRstdOff != FS_INVALID_OFFSET) ? (bwdCache + c.oRstdOff) : nullptr;
  a.cpInitState  = (w.cpInitStateOff != FS_INVALID_OFFSET) ? (userWs + w.cpInitStateOff) : nullptr;
  a.cpFinalState = (w.cpFinalStateOff != FS_INVALID_OFFSET) ? (userWs + w.cpFinalStateOff) : nullptr;
  a.cpConvState  = (c.cpConvStateOff != FS_INVALID_OFFSET)
                       ? (bwdCache + c.cpConvStateOff)
                       : ((w.cpConvStateOff != FS_INVALID_OFFSET) ? (userWs + w.cpConvStateOff) : nullptr);
  a.cpTransMSave = (c.cpTransMOff != FS_INVALID_OFFSET) ? (bwdCache + c.cpTransMOff) : nullptr;
  a.cpScanTmp    = (w.cpScanTmpOff != FS_INVALID_OFFSET) ? (userWs + w.cpScanTmpOff) : nullptr;
  a.coreScratch  = userWs + w.coreScratchOff;
  return a;
}

template <bool STORE_FINAL>
__aicore__ inline void RunP2FwdH(const GDN::FwdHKernelArgs &args) {
  using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, true, true, STORE_FINAL, false>;
  if ASCEND_IS_AIC {
    const bool hasCubeWork = args.tiling.useInitialState || Policy::STORE_FINAL ||
        args.tiling.seqlen > static_cast<uint32_t>(GDN::FWD_H_CHUNK);
    if (hasCubeWork) {
      AscendC::TPipe pipe;
      GDN::ChunkFwdHCubeArch22<Policy, false> cube;
      cube.Init(args);
      cube.Process();
      pipe.Destroy();
    }
  }
  if ASCEND_IS_AIV {
    AscendC::TPipe pipe;
    GDN::ChunkFwdHVecArch22<float, Policy, false> vec;
    vec.Init(args);
    vec.Process();
    pipe.Destroy();
  }
}

class HyperMegaKdaWorker : public KernelWorkerBase<HyperMegaKdaWorker, VectorWorkerPolicy::ALL,
                                                   RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                                   LocalInvocationProtocol, TaskDescriptorPolicy::FULL> {
 public:
  using Tiling = HyperMegaKdaTilingData;
  static constexpr uint32_t TILING_IDX = IDX_TILING;
  static constexpr uint32_t EVENT_IDX = IDX_EVENTS;
  static constexpr uint32_t DIAGNOSTIC_IDX = IDX_DIAG;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = offsetof(Tiling, scheduleBytes);

  uint32_t numCubeCores_ = 0U;
  uint32_t numHeads_ = 0U;
  uint32_t seqLen_ = 0U;
  uint32_t totalChunks_ = 0U;
  uint32_t saveMode_ = 0U;
  uint32_t seqNum_ = 1U;
  uint32_t cpSize_ = 1U;
  uint32_t cpRank_ = 0U;

  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    GM_ADDR *io = this->input_list;
    if (task.task_type == TaskType::TASK_MATMUL) {
      if ASCEND_IS_AIC {
        MulticoreMatmul::ExecuteNT<MM_CFG_NO_PRELOAD>(
            io[IDX_HIDDEN_STATES], io[IDX_W_G_PROJ], io[IDX_G_OUT],
            io[IDX_KDA_TILING] + task.tiling_data_offset + 8U);
      }
      return;
    }
    KdaFsSubtaskRecord rec{};
    LoadSubtaskRecord(io[IDX_KDA_TILING], task.tiling_data_offset, rec);
    const uint32_t logicalCore = task.extra_value_0;
    const uint32_t logicalCount = task.extra_value_1;

    const FsFwdArena arena = ResolveFwdArena(
        io[IDX_BWD_CACHE], io[IDX_WORKSPACE],
        seqLen_, numHeads_, totalChunks_, saveMode_, numCubeCores_, seqNum_, cpSize_);

    const uint64_t headTokenOff128Bf16 =
        static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 128ULL * sizeof(bfloat16_t);
    const uint64_t headTokenOff128Fp32 =
        static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 128ULL * sizeof(float);
    const uint64_t headTokenOff64Bf16 =
        static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 64ULL * sizeof(bfloat16_t);
    const uint64_t headTokenOff1Bf16 =
        static_cast<uint64_t>(rec.headOffset) * rec.seqLen * sizeof(bfloat16_t);
    const uint64_t headTokenOff1Fp32 =
        static_cast<uint64_t>(rec.headOffset) * rec.seqLen * sizeof(float);
    const uint64_t aLogOff = static_cast<uint64_t>(rec.headOffset) * sizeof(float);
    const uint64_t dtBiasOff = static_cast<uint64_t>(rec.headOffset) * 128ULL * sizeof(float);

    switch (task.task_type) {
      case TaskType::TASK_KDA_FS_CP_CONV_HALO: {
#ifndef HMC_RUNTIME_CUBE
        RunFsCpConvHaloFwdAiv(
            io[IDX_Q_IN], io[IDX_K_IN], io[IDX_V_IN],
            rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr,
            arena.cpConvState,
            io[IDX_COMM_SEND], io[IDX_COMM_RECV],
            rec.totalHeads, rec.seqLen, rec.seqNum, rec.isVarLen != 0U,
            (rec.flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX) != 0U,
            cpSize_, cpRank_, logicalCore, logicalCount);
#endif
        break;
      }

      case TaskType::TASK_KDA_CONV: {
#ifndef HMC_RUNTIME_CUBE
        const bool useConvState = (rec.flags & KDA_FS_FLAG_HAS_CONV_STATE) != 0U;
        GM_ADDR convIn = useConvState ? ((cpSize_ > 1U) ? arena.cpConvState : io[IDX_CONV_STATE]) : nullptr;
        RunFsShortConvL2NormAndRepackAiv(
            io[IDX_Q_IN], io[IDX_K_IN], io[IDX_V_IN], io[IDX_G_IN], io[IDX_BETA_IN],
            io[IDX_W_CONV_Q], io[IDX_W_CONV_K], io[IDX_W_CONV_V],
            rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr,
            convIn,
            (rec.flags & KDA_FS_FLAG_STORE_FINAL_CV) ? io[IDX_FINAL_CONV] : nullptr,
            arena.qNorm, arena.kNorm, arena.vConv, arena.gHm, arena.betaHm,
            arena.qRstd, arena.kRstd,
            rec.headOffset, rec.headCount, rec.totalHeads,
            rec.seqLen, rec.seqNum, rec.isVarLen != 0U,
            useConvState,
            (rec.flags & KDA_FS_FLAG_STORE_FINAL_CV) != 0U,
            rec.epsilon, logicalCore, logicalCount);
#endif
        break;
      }

      case TaskType::TASK_KDA_FS_FWD_PREPARE: {
        KdaPrepare::PrepareKernelArgs args{};
        args.q = arena.qNorm + headTokenOff128Bf16;
        args.k = arena.kNorm + headTokenOff128Bf16;
        args.v = arena.vConv + headTokenOff128Bf16;
        args.rawGate = arena.gHm + headTokenOff128Bf16;
        args.beta = arena.betaHm + headTokenOff1Bf16;
        args.aLog = io[IDX_A_LOG] + aLogOff;
        args.dtBias = rec.hasDtBias ? (io[IDX_DT_BIAS] + dtBiasOff) : nullptr;
        args.cuSeqlens = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        args.chunkIndices = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;

        args.gk = arena.gk + headTokenOff128Fp32;
        args.aqk = arena.aqk + headTokenOff64Bf16;
        args.akk = arena.akk + headTokenOff64Bf16;
        args.w = arena.w + headTokenOff128Bf16;
        args.u = arena.u + headTokenOff128Bf16;
        args.qg = arena.qg + headTokenOff128Bf16;
        args.kg = arena.kg + headTokenOff128Bf16;
        args.qgScaled = arena.qgScaled + headTokenOff128Bf16;
        args.qHat = nullptr;
        args.kHat = nullptr;
        args.qRstd = nullptr;
        args.kRstd = nullptr;
        args.betaEff = (arena.betaEff != nullptr) ? (arena.betaEff + headTokenOff1Fp32) : nullptr;
        args.workspace = arena.coreScratch + rec.workspaceByteOffset;

        args.tiling.batch = rec.batch;
        args.tiling.seqNum = rec.seqNum;
        args.tiling.seqLen = rec.seqLen;
        args.tiling.qkHeadNum = rec.headCount;
        args.tiling.valueHeadNum = rec.headCount;
        args.tiling.totalChunks = rec.totalChunks;
        args.tiling.usedCoreNum = logicalCount;
        args.tiling.headsPerPartition = 2U;
        args.tiling.epsilon = rec.epsilon;
        args.tiling.lowerBound = rec.lowerBound;
        args.tiling.scale = rec.scale;
        args.tiling.isVarLen = (rec.isVarLen != 0U);
        args.tiling.inputSequenceMajor = false;
        args.tiling.hasDtBias = (rec.hasDtBias != 0U);
        args.tiling.normMode = 0U;
        args.tiling.betaMode = (rec.flags & KDA_FS_FLAG_BETA_SIGMOID) ? 1U : 0U;
        args.tiling.gateMode = 2U;
        args.tiling.outputMode = rec.outputMode;
        args.tiling.pipelineVariant = 0U;
        args.tiling.useExp2 = (rec.useExp2 != 0U);
        args.logicalCoreId = logicalCore;
        args.causalAnchor = true;

        KdaPrepare::Arch22::Run<0U, 2U, bfloat16_t, bfloat16_t>(args);
        break;
      }

      case TaskType::TASK_KDA_FS_FWD_H: {
        const auto p2ws = ComputeP2Workspace(logicalCount);
        const bool useInit = (rec.flags & KDA_FS_FLAG_USE_INIT_STATE) != 0U;
        const bool storeFinal = (rec.flags & KDA_FS_FLAG_STORE_FINAL_ST) != 0U;
        // opKind == 1 -> Pass 1 CP summary P2 writes finalState into arena.cpFinalState;
        // opKind == 19 -> Pass 2 CP replay P2 reads initialState from arena.cpInitState.
        GM_ADDR initPtr = useInit ? ((cpSize_ > 1U && rec.opKind == 19U) ? arena.cpInitState : io[IDX_INIT_STATE]) : nullptr;
        GM_ADDR finalPtr = storeFinal ? ((cpSize_ > 1U && rec.opKind == 1U) ? arena.cpFinalState : io[IDX_FINAL_STATE]) : nullptr;

        GDN::FwdHKernelArgs args{};
        args.k = arena.kg + headTokenOff128Bf16;
        args.w = arena.w + headTokenOff128Bf16;
        args.u = arena.u + headTokenOff128Bf16;
        args.g = nullptr;
        args.gk = arena.gk + headTokenOff128Fp32;
        args.initialState = initPtr;
        args.cuSeqlens = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        args.chunkIndices = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;
        args.h = arena.h;
        args.vNew = arena.vNew + headTokenOff128Bf16;
        args.finalState = finalPtr;
        args.workspace = arena.coreScratch + rec.workspaceByteOffset;

        // Opt #1: on CP>1 varlen reset ranks (seqNum > 1), Pass 1 already computed docs 1..seqNum-1
        // from zero initial state; Pass 2 (opKind==19) only needs to replay doc 0 with cpInitState[0].
        const bool replayDoc0Only = (cpSize_ > 1U) && ((cpRank_ + 1U) < cpSize_) && (rec.opKind == 19U)
                                    && (rec.isVarLen != 0U) && (rec.seqNum > 1U) && (!storeFinal);
        const uint32_t effSeqNum = replayDoc0Only ? 1U : rec.seqNum;
        args.tiling.batch = rec.isVarLen ? effSeqNum : rec.batch;
        args.tiling.seqlen = rec.seqLen;
        args.tiling.kNumHead = rec.headCount;
        args.tiling.vNumHead = rec.headCount;
        args.tiling.kHeadDim = 128U;
        args.tiling.vHeadDim = 128U;
        args.tiling.chunkSize = 64U;
        args.tiling.shapeBatch = rec.isVarLen ? 1U : rec.batch;
        args.tiling.tokenBatch = rec.isVarLen ? effSeqNum : 1U;
        args.tiling.vWorkspaceOffset = p2ws.vOffset;
        args.tiling.vUpdateWorkspaceOffset = p2ws.vUpdateOffset;
        args.tiling.kDecayWorkspaceOffset = p2ws.kDecayOffset;
        args.tiling.hWorkspaceOffset = p2ws.hOffset;
        args.tiling.useInitialState = useInit;
        args.tiling.storeFinalState = storeFinal;
        args.tiling.isVariedLen = (rec.isVarLen != 0U);
        args.tiling.coreBoundCount = 0U;
        args.tiling.coreBoundsGm = nullptr;
        args.tiling.gatedEngine = 0U;
        args.tiling.stateHeadOffset = rec.headOffset;
        args.tiling.stateHeadStride = rec.totalHeads;
        args.logicalCoreId = logicalCore;
        args.logicalCoreNum = logicalCount;

        if (storeFinal) {
          RunP2FwdH<true>(args);
        } else {
          RunP2FwdH<false>(args);
        }
        break;
      }

      case TaskType::TASK_KDA_FS_CP_TRANSITION: {
        if (rec.opKind == 27U) {
          RunFsCpSummaryMix(
              arena.kg, arena.w, arena.u, arena.gk,
              arena.cpTransMSave, io[IDX_COMM_SEND], arena.coreScratch,
              rec.totalHeads, rec.seqLen, rec.totalChunks,
              logicalCore, logicalCount);
        } else {
          RunFsCpZeroTransitionMix(
              arena.cpFinalState, arena.cpTransMSave, io[IDX_COMM_SEND],
              rec.totalHeads, rec.seqNum,
              (rec.flags & KDA_FS_FLAG_CP_HAS_OUT_SUFF) != 0U,
              logicalCore, logicalCount);
        }
        break;
      }

      case TaskType::TASK_KDA_FS_CP_SCAN_SYNC: {
#ifndef HMC_RUNTIME_CUBE
        RunFsCpScanSyncAiv(
            io[IDX_COMM_RECV],
            rec.totalHeads, cpSize_, cpRank_, rec.cpRound,
            logicalCore);
#endif
        break;
      }

      case TaskType::TASK_KDA_FS_CP_SCAN_CUBE: {
        RunFsCpScanFusedMix(
            nullptr, nullptr,
            io[IDX_COMM_SEND], io[IDX_COMM_RECV], arena.cpScanTmp,
            arena.cpInitState,
            rec.totalHeads, rec.seqNum,
            /*isBwd=*/false,
            (rec.flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX) != 0U,
            (rec.flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX) != 0U,
            (rec.flags & KDA_FS_FLAG_CP_ZERO_TRANS) != 0U,
            cpSize_, cpRank_, logicalCore, logicalCount);
        break;
      }

      case TaskType::TASK_KDA_FS_CP_SCAN_PUT:
      case TaskType::TASK_KDA_FS_CP_SCAN_UPDATE:
        break;

      case TaskType::TASK_KDA_FS_FWD_FINALIZE: {
        KdaFinalize::FinalizeArgs args{};
        args.qgScaled = arena.qgScaled + headTokenOff128Bf16;
        args.aqk = arena.aqk + headTokenOff64Bf16;
        args.vNew = arena.vNew + headTokenOff128Bf16;
        args.h = arena.h;
        args.cuSeqlens = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        args.chunkIndices = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;
        args.attnOut = arena.oAttn + headTokenOff128Bf16;

        args.tiling.batch = rec.batch;
        args.tiling.seqNum = rec.seqNum;
        args.tiling.seqLen = rec.seqLen;
        args.tiling.valueHeadNum = rec.headCount;
        args.tiling.totalChunks = rec.totalChunks;
        args.tiling.usedCoreNum = logicalCount;
        args.tiling.headsPerPartition = 1U;
        args.tiling.isVarLen = (rec.isVarLen != 0U);
        args.tiling.outputSequenceMajor = false;
        args.tiling.stateVFirst = false;
        args.logicalCoreId = logicalCore;
        args.stateHeadOffset = rec.headOffset;
        args.stateHeadStride = rec.totalHeads;

        KdaFinalize::DispatchFinalize<false>(args);
        break;
      }

      case TaskType::TASK_KDA_NORM: {
#ifndef HMC_RUNTIME_CUBE
        RunFsGatedRmsNormAiv(
            arena.oAttn, io[IDX_G_OUT], io[IDX_O_NORM_W],
            io[IDX_OUT], arena.oRstd,
            rec.headOffset, rec.headCount, rec.totalHeads,
            rec.seqLen, rec.normEps,
            logicalCore, logicalCount);
#endif
        break;
      }

      default:
        AscendC::Trap();
        break;
    }
  }
};

}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda(
    GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in, GM_ADDR g_in, GM_ADDR beta_in, GM_ADDR g_out,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR kda_tiling_table, GM_ADDR runtime_config,
    GM_ADDR all_event_counters, GM_ADDR diagnostic_buffer, GM_ADDR bwd_cache,
    GM_ADDR initial_state, GM_ADDR conv_state, GM_ADDR final_state_out, GM_ADDR final_conv_out,
    GM_ADDR comm_send_buf, GM_ADDR comm_recv_buf,
    GM_ADDR hidden_states, GM_ADDR w_g_proj,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
  if (userWorkspace == nullptr || runtime_config == nullptr || all_event_counters == nullptr) {
    return;
  }
  GM_ADDR io[30] = {
      q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v,
      a_log, dt_bias, o_norm_weight,
      cu_seqlens, chunk_indices,
      kda_tiling_table, runtime_config,
      all_event_counters, diagnostic_buffer, bwd_cache,
      initial_state, conv_state, final_state_out, final_conv_out,
      comm_send_buf, comm_recv_buf,
      hidden_states, w_g_proj,
      out, userWorkspace, tiling};
  HyperMegaKdaWorker worker;
  worker.numCubeCores_ = tilingData.numCubeCores;
  worker.numHeads_ = tilingData.numHeads;
  worker.seqLen_ = tilingData.seqLen;
  worker.totalChunks_ = tilingData.totalChunks;
  worker.saveMode_ = tilingData.saveMode;
  worker.seqNum_ = tilingData.seqNum;
  worker.cpSize_ = tilingData.cpSize;
  worker.cpRank_ = tilingData.cpRank;
  worker.Init(GetBlockIdx(), reinterpret_cast<__gm__ uint8_t *>(runtime_config), io);
  worker.Process();
}

/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#define HMC_KDA_FS_EMBEDDED 1
#define DTYPE_RAW_G bfloat16_t
#define DTYPE_D_G bfloat16_t
#define DTYPE_D_BETA bfloat16_t

#include "arch22/flashserve_kda/kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare_struct.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_cube.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_vector.h"
#include "arch22/flashserve_kda/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu_struct.h"
#include "arch22/flashserve_kda/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu_cube.h"
#include "arch22/flashserve_kda/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu_vector.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_finalize/op_kernel/arch22/chunk_kda_bwd_finalize.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute_struct.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute_cube.h"
#include "arch22/flashserve_kda/kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute_vector.h"

#include "common/mega_kda/fs_bwd_cache_layout.h"
#include "common/mega_kda/fs_cp_shmem.h"
#include "common/matmul_task.h"
#include "common/mega_kda/kda_fs_tiling.h"
#include "kda_fs_outer_bwd.h"
#include "runtime/worker_kernel.h"

namespace {

using namespace MulticoreRuntime;
using namespace MulticoreKdaFs;

constexpr uint32_t IDX_D_OUT         = 0U;
constexpr uint32_t IDX_Q_IN          = 1U;
constexpr uint32_t IDX_K_IN          = 2U;
constexpr uint32_t IDX_V_IN          = 3U;
constexpr uint32_t IDX_G_IN          = 4U;
constexpr uint32_t IDX_BETA_IN       = 5U;
constexpr uint32_t IDX_G_OUT         = 6U;
constexpr uint32_t IDX_W_CONV_Q      = 7U;
constexpr uint32_t IDX_W_CONV_K      = 8U;
constexpr uint32_t IDX_W_CONV_V      = 9U;
constexpr uint32_t IDX_A_LOG         = 10U;
constexpr uint32_t IDX_DT_BIAS       = 11U;
constexpr uint32_t IDX_O_NORM_W      = 12U;
constexpr uint32_t IDX_CU_SEQLENS    = 13U;
constexpr uint32_t IDX_CHUNK_IDX     = 14U;
constexpr uint32_t IDX_KDA_TILING    = 15U;
constexpr uint32_t IDX_RUNTIME_CFG   = 16U;
constexpr uint32_t IDX_EVENTS        = 17U;
constexpr uint32_t IDX_DIAG          = 18U;
constexpr uint32_t IDX_BWD_CACHE     = 19U;
constexpr uint32_t IDX_DHT           = 20U;
constexpr uint32_t IDX_DH0_OUT       = 21U;
constexpr uint32_t IDX_COMM_SEND     = 22U;
constexpr uint32_t IDX_COMM_RECV     = 23U;
constexpr uint32_t IDX_HIDDEN_STATES = 24U;
constexpr uint32_t IDX_W_G_PROJ      = 25U;
constexpr uint32_t IDX_D_Y_O         = 26U;
constexpr uint32_t IDX_O_CORE_IN     = 27U;
constexpr uint32_t IDX_D_Q_IN        = 28U;
constexpr uint32_t IDX_D_K_IN        = 29U;
constexpr uint32_t IDX_D_V_IN        = 30U;
constexpr uint32_t IDX_D_G_IN        = 31U;
constexpr uint32_t IDX_D_BETA_IN     = 32U;
constexpr uint32_t IDX_D_G_OUT       = 33U;
constexpr uint32_t IDX_D_W_CONV_Q    = 34U;
constexpr uint32_t IDX_D_W_CONV_K    = 35U;
constexpr uint32_t IDX_D_W_CONV_V    = 36U;
constexpr uint32_t IDX_D_A_LOG       = 37U;
constexpr uint32_t IDX_D_DT_BIAS     = 38U;
constexpr uint32_t IDX_D_O_NORM_W    = 39U;
constexpr uint32_t IDX_D_X_G         = 40U;
constexpr uint32_t IDX_D_W_G         = 41U;
constexpr uint32_t IDX_D_W_O         = 42U;
constexpr uint32_t IDX_WORKSPACE     = 43U;
constexpr uint32_t IDX_TILING        = 44U;

__aicore__ inline void LoadSubtaskRecord(GM_ADDR tableBase, uint32_t byteOffset, KdaFsSubtaskRecord &rec) {
  const __gm__ uint32_t *src = reinterpret_cast<const __gm__ uint32_t *>(tableBase + byteOffset);
  uint32_t *dst = reinterpret_cast<uint32_t *>(&rec);
  constexpr uint32_t kWords = sizeof(KdaFsSubtaskRecord) / sizeof(uint32_t);
  for (uint32_t i = 0U; i < kWords; ++i) {
    dst[i] = src[i];
  }
}

__aicore__ inline uint32_t FloatToU32Bits(float v) {
  union {
    float f;
    uint32_t u;
  } cvt;
  cvt.f = v;
  return cvt.u;
}

struct FsBwdArena {
  GM_ADDR qNorm;
  GM_ADDR kNorm;
  GM_ADDR vConv;
  GM_ADDR qRstd;
  GM_ADDR kRstd;
  GM_ADDR gHm;
  GM_ADDR betaEff;
  GM_ADDR aqk;
  GM_ADDR akk;
  GM_ADDR h;
  GM_ADDR vNew;
  GM_ADDR oAttn;
  GM_ADDR oRstd;
  GM_ADDR gk;
  GM_ADDR w;
  GM_ADDR qg;
  GM_ADDR kg;
  GM_ADDR cpTransMSaved;
  GM_ADDR cpConvState;
  GM_ADDR dOAttn;
  GM_ADDR dNormWPartial;
  GM_ADDR dAqk;
  GM_ADDR dvLocal;
  GM_ADDR dqRaw;
  GM_ADDR dh;
  GM_ADDR dvScan;
  GM_ADDR dqHm;
  GM_ADDR dkHm;
  GM_ADDR dvHm;
  GM_ADDR cpDh0;
  GM_ADDR cpDht;
  GM_ADDR cpScanTmp;
  GM_ADDR cpDzHaloOut;
  GM_ADDR coreScratch;
  uint64_t p6PartialRelOff;
};

__aicore__ inline GM_ADDR PickArenaAddr(GM_ADDR bwdCache, GM_ADDR userWs, uint64_t cOff, uint64_t wOff) {
  return (cOff != FS_INVALID_OFFSET) ? (bwdCache + cOff) : (userWs + wOff);
}

__aicore__ inline FsBwdArena ResolveBwdArena(GM_ADDR bwdCache, GM_ADDR userWs,
                                             uint32_t S, uint32_t H, uint32_t totalChunks,
                                             uint32_t saveMode, uint32_t numCubeCores,
                                             uint32_t seqNum, uint32_t cpSize) {
  const auto c = ComputeFsBwdCacheLayout(S, H, totalChunks, saveMode, cpSize);
  const auto w = ComputeFsBwdWorkspaceLayout(S, H, totalChunks, saveMode, numCubeCores, seqNum, cpSize);
  FsBwdArena a{};
  a.qNorm         = bwdCache + c.qNormOff;
  a.kNorm         = bwdCache + c.kNormOff;
  a.vConv         = bwdCache + c.vConvOff;
  a.qRstd         = bwdCache + c.qRstdOff;
  a.kRstd         = bwdCache + c.kRstdOff;
  a.gHm           = bwdCache + c.gHmOff;
  a.betaEff       = bwdCache + c.betaEffOff;
  a.aqk           = bwdCache + c.aqkOff;
  a.akk           = bwdCache + c.akkOff;
  a.h             = bwdCache + c.hOff;
  a.vNew          = bwdCache + c.vNewOff;
  a.oAttn         = bwdCache + c.oAttnOff;
  a.oRstd         = bwdCache + c.oRstdOff;

  a.gk            = PickArenaAddr(bwdCache, userWs, c.gkOff, w.gkOff);
  a.w             = PickArenaAddr(bwdCache, userWs, c.wOff, w.wOff);
  a.qg            = PickArenaAddr(bwdCache, userWs, c.qgOff, w.qgOff);
  a.kg            = PickArenaAddr(bwdCache, userWs, c.kgOff, w.kgOff);
  a.cpTransMSaved = (c.cpTransMOff != FS_INVALID_OFFSET) ? (bwdCache + c.cpTransMOff) : nullptr;
  a.cpConvState   = (c.cpConvStateOff != FS_INVALID_OFFSET) ? (bwdCache + c.cpConvStateOff) : nullptr;

  a.dOAttn        = userWs + w.dOAttnOff;
  a.dNormWPartial = userWs + w.dNormWPartialOff;
  a.dAqk          = userWs + w.dAqkOff;
  a.dvLocal       = userWs + w.dvLocalOff;
  a.dqRaw         = userWs + w.dqRawOff;
  a.dh            = userWs + w.dhOff;
  a.dvScan        = userWs + w.dvScanOff;
  a.dqHm          = userWs + w.dqHmOff;
  a.dkHm          = userWs + w.dkHmOff;
  a.dvHm          = userWs + w.dvHmOff;
  a.cpDh0         = (w.cpDh0Off != FS_INVALID_OFFSET) ? (userWs + w.cpDh0Off) : nullptr;
  a.cpDht         = (w.cpDhtOff != FS_INVALID_OFFSET) ? (userWs + w.cpDhtOff) : nullptr;
  a.cpScanTmp     = (w.cpScanTmpOff != FS_INVALID_OFFSET) ? (userWs + w.cpScanTmpOff) : nullptr;
  a.cpDzHaloOut   = (w.cpDzHaloOutOff != FS_INVALID_OFFSET) ? (userWs + w.cpDzHaloOutOff) : nullptr;
  a.coreScratch   = userWs + w.coreScratchOff;
  a.p6PartialRelOff = w.p6PartialRelOff;
  return a;
}

class HyperMegaKdaGradWorker : public KernelWorkerBase<HyperMegaKdaGradWorker, VectorWorkerPolicy::ALL,
                                                       RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                                       LocalInvocationProtocol, TaskDescriptorPolicy::FULL> {
 public:
  using Tiling = HyperMegaKdaGradTilingData;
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
        GM_ADDR recBase = io[IDX_KDA_TILING] + task.tiling_data_offset;
        const uint64_t mmKind = *reinterpret_cast<const __gm__ uint64_t *>(recBase);
        if (mmKind == 1ULL) {
          MulticoreMatmul::ExecuteNN<MM_CFG_NO_PRELOAD>(
              io[IDX_D_G_OUT], io[IDX_W_G_PROJ], io[IDX_D_X_G], recBase + 8U);
        } else if (mmKind == 2ULL) {
          MulticoreMatmul::ExecuteTN<MM_CFG_NO_PRELOAD>(
              io[IDX_D_G_OUT], io[IDX_HIDDEN_STATES], io[IDX_D_W_G], recBase + 8U);
        } else if (mmKind == 3ULL) {
          MulticoreMatmul::ExecuteTN<MM_CFG_NO_PRELOAD>(
              io[IDX_D_Y_O], io[IDX_O_CORE_IN], io[IDX_D_W_O], recBase + 8U);
        }
      }
      return;
    }
    KdaFsSubtaskRecord rec{};
    LoadSubtaskRecord(io[IDX_KDA_TILING], task.tiling_data_offset, rec);
    const uint32_t logicalCore = task.extra_value_0;
    const uint32_t logicalCount = task.extra_value_1;

    const FsBwdArena arena = ResolveBwdArena(
        io[IDX_BWD_CACHE], io[IDX_WORKSPACE],
        seqLen_, numHeads_, totalChunks_, saveMode_, numCubeCores_, seqNum_, cpSize_);

    switch (task.task_type) {
      case TaskType::TASK_KDA_NORM_GRAD: {
#ifndef HMC_RUNTIME_CUBE
        RunFsGatedRmsNormBwdAiv(
            io[IDX_D_OUT], arena.oAttn, io[IDX_G_OUT],
            io[IDX_O_NORM_W], arena.oRstd,
            arena.dOAttn, io[IDX_D_G_OUT], arena.dNormWPartial,
            rec.headOffset, rec.headCount, rec.totalHeads,
            rec.seqLen, logicalCore, logicalCount);
#endif
        break;
      }

      case TaskType::TASK_KDA_FS_BWD_RECOMPUTE: {
        KDA::ChunkKdaBwdRecomputeTilingData t{};
        t.B = static_cast<int64_t>(rec.batch);
        t.Hk = static_cast<int64_t>(rec.totalHeads);
        t.Hv = static_cast<int64_t>(rec.totalHeads);
        t.hvPerHk = 1;
        t.T = static_cast<int64_t>(rec.seqLen);
        t.K = 128;
        t.V = 128;
        t.chunkNum = static_cast<int64_t>(rec.totalChunks);
        t.chunkSize = 64;
        t.isVariable = static_cast<int64_t>(rec.isVarLen);
        t.useGateInKernel = 1;
        t.useExp2 = static_cast<int64_t>(rec.useExp2);
        t.hasALog = 1;
        t.hasDtBias = static_cast<int64_t>(rec.hasDtBias);
        t.lowerBoundBits = static_cast<int64_t>(FloatToU32Bits(rec.lowerBound));
        const int64_t p7Work = static_cast<int64_t>(rec.totalChunks) * ((static_cast<int64_t>(rec.totalHeads) + 3) / 4);
        const uint32_t p7Cores = (static_cast<int64_t>(logicalCount) < p7Work)
            ? logicalCount : static_cast<uint32_t>(p7Work);
        if (logicalCore >= p7Cores) {
          break;
        }
        t.vecRow = 32;
        t.usedAic = static_cast<int64_t>(p7Cores);
        t.reserved = 0;

        GM_ADDR cu = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        GM_ADDR ci = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;
        GM_ADDR dtBias = rec.hasDtBias ? io[IDX_DT_BIAS] : nullptr;

        if ASCEND_IS_AIC {
          KDA::ChunkKdaBwdRecomputeCubeProcess<bfloat16_t> cube(
              arena.akk, cu, ci, arena.w, arena.dqHm, arena.coreScratch);
          cube.Init(&t);
          cube.Process(logicalCore);
        }
        if ASCEND_IS_AIV {
          AscendC::TPipe pipe;
          KDA::ChunkKdaBwdRecomputeVectorProcess<bfloat16_t, bfloat16_t, float> vec(
              arena.qNorm, arena.kNorm, arena.vConv, arena.gHm, arena.betaEff,
              io[IDX_A_LOG], dtBias, cu, ci,
              arena.w, arena.dqHm, arena.qg, arena.kg, arena.gk,
              arena.coreScratch, &t);
          vec.Init(&pipe);
          vec.Process(logicalCore);
          pipe.Destroy();
        }
        break;
      }

      case TaskType::TASK_KDA_FS_BWD_PREPARE: {
        KDA::ChunkKdaBwdPrepareTilingData t{};
        t.B = static_cast<int64_t>(rec.batch);
        t.NV = static_cast<int64_t>(rec.totalHeads);
        t.T = static_cast<int64_t>(rec.seqLen);
        t.K = 128;
        t.V = 128;
        t.denseChunkNum = rec.isVarLen ? 0 : static_cast<int64_t>((rec.seqLen + 63U) / 64U);
        t.totalChunkNum = static_cast<int64_t>(rec.totalChunks);
        t.chunkTaskNum = static_cast<int64_t>(rec.totalChunks);
        t.headWindowNum = (static_cast<int64_t>(rec.totalHeads) + 3) / 4;
        t.workTaskNum = t.chunkTaskNum * t.headWindowNum;
        t.seqNum = static_cast<int64_t>(rec.seqNum);
        t.chunkSize = 64;
        t.stateVFirst = 0U;
        t.isVariable = rec.isVarLen;
        t.scale = rec.scale;
        t.inputLayout = rec.isVarLen ? 2U : 0U;
        const uint32_t p4Cores = (static_cast<int64_t>(logicalCount) < t.workTaskNum)
            ? logicalCount : static_cast<uint32_t>(t.workTaskNum);
        if (logicalCore >= p4Cores) {
          break;
        }

        GM_ADDR cu = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        GM_ADDR ci = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;

        AscendC::TPipe pipe;
        if ASCEND_IS_AIC {
          if (rec.isVarLen) {
            KDA::ChunkKdaBwdPrepareCube<2U, false> cube;
            cube.Init(arena.aqk, arena.vNew, arena.dOAttn, arena.h,
                      cu, ci, arena.dvLocal, arena.dqRaw,
                      arena.coreScratch, &t, &pipe, false);
            cube.Process(static_cast<int64_t>(logicalCore), static_cast<int64_t>(p4Cores));
          } else {
            KDA::ChunkKdaBwdPrepareCube<0U, false> cube;
            cube.Init(arena.aqk, arena.vNew, arena.dOAttn, arena.h,
                      cu, ci, arena.dvLocal, arena.dqRaw,
                      arena.coreScratch, &t, &pipe, false);
            cube.Process(static_cast<int64_t>(logicalCore), static_cast<int64_t>(p4Cores));
          }
        }
        if ASCEND_IS_AIV {
          KDA::ChunkKdaBwdPrepareVector vec;
          vec.Init(cu, ci, arena.dAqk, arena.coreScratch, &t, &pipe);
          vec.Process(static_cast<int64_t>(logicalCore), static_cast<int64_t>(p4Cores));
        }
        pipe.Destroy();
        break;
      }

      case TaskType::TASK_KDA_FS_DH0_ZERO: {
#ifndef HMC_RUNTIME_CUBE
        const uint64_t elems = static_cast<uint64_t>(rec.seqNum) * rec.totalHeads * 128ULL * 128ULL;
        GM_ADDR dh0Dst = (cpSize_ > 1U) ? arena.cpDh0 : io[IDX_DH0_OUT];
        RunFsDh0ZeroAiv(dh0Dst, elems, logicalCore, logicalCount);
#endif
        break;
      }

      case TaskType::TASK_KDA_FS_BWD_DHU: {
        GDN::ChunkGatedDeltaRuleBwdDhuTilingData t{};
        t.B = static_cast<int64_t>(rec.batch);
        t.HK = static_cast<int64_t>(rec.totalHeads);
        t.HV = static_cast<int64_t>(rec.totalHeads);
        t.T = static_cast<int64_t>(rec.seqLen);
        t.K = 128;
        t.V = 128;
        t.HRatio = 1;
        t.chunkSize = 64;
        t.chunkNumForT = static_cast<int64_t>((rec.seqLen + 63U) / 64U);
        t.totalChunkNum = static_cast<int64_t>(rec.totalChunks);
        t.chunkTaskNum = static_cast<int64_t>(rec.totalChunks);
        t.seqNum = static_cast<int64_t>(rec.seqNum);
        const bool storeDh0 = (rec.flags & KDA_FS_FLAG_STORE_DH0) != 0U;
        const bool hasDht = (rec.flags & KDA_FS_FLAG_HAS_DHT) != 0U;
        // Opt #1: on CP>1 varlen reset ranks (seqNum > 1), Pass 1 already computed docs 0..seqNum-2
        // with zero terminal dht; Pass 2 only needs to replay the last doc (seqNum - 1) with cpDht.
        const bool replayLastDocOnly = (cpSize_ > 1U) && (cpRank_ > 0U) && hasDht && (!storeDh0)
                                       && (rec.isVarLen != 0U) && (rec.seqNum > 1U);
        const int64_t onlySeqIdx = replayLastDocOnly ? (t.seqNum - 1) : -1;
        const int64_t effSeqCount = replayLastDocOnly ? 1 : t.seqNum;
        const int64_t maxHeads = (t.HV < 4) ? t.HV : 4;
        int64_t bestHeads = maxHeads;
        int64_t bestCost = 0x7FFFFFFFFFFFFFFFLL;
        for (int64_t hpt = 1; hpt <= maxHeads; ++hpt) {
          const int64_t hwn = (t.HV + hpt - 1) / hpt;
          const int64_t tn = effSeqCount * hwn;
          const int64_t effCores = (static_cast<int64_t>(logicalCount) < tn) ? static_cast<int64_t>(logicalCount) : tn;
          const int64_t rounds = (tn + effCores - 1) / effCores;
          const int64_t aivChains = (hpt + 1) / 2;
          const int64_t c0 = 20 * hpt;
          const int64_t c1 = 32 * aivChains;
          const int64_t cost = rounds * (((c0 > c1) ? c0 : c1) + 5);
          if (cost <= bestCost) {
            bestCost = cost;
            bestHeads = hpt;
          }
        }
        t.headsPerTask = bestHeads;
        t.headWindowNum = (t.HV + t.headsPerTask - 1) / t.headsPerTask;
        t.taskNum = t.seqNum * t.headWindowNum;
        const int64_t effTasks = effSeqCount * t.headWindowNum;
        const uint32_t p5Cores = (static_cast<int64_t>(logicalCount) < effTasks)
            ? logicalCount : static_cast<uint32_t>(effTasks);
        if (logicalCore >= p5Cores) {
          break;
        }
        t.isVariable = static_cast<int64_t>(rec.isVarLen);
        t.hasDh0 = storeDh0 ? 1 : 0;
        t.dh0ClearCoreNum = 0;
        t.dh0ClearElemsPerCore = 0;
        t.dh0ClearTailElems = 0;
        t.hasGk = 1;
        t.useExp2 = static_cast<int64_t>(rec.useExp2);
        t.stateVFirst = 0;
        t.qgWorkspaceElems = 64 * 128;
        t.stateWorkspaceElems = 128 * 128 * 2;
        t.dvStateWorkspaceElems = 64 * 128;
        t.termQWorkspaceElems = 128 * 128;
        t.dv2WorkspaceElems = 0;
        t.termWWorkspaceElems = 128 * 128;
        t.qgWorkspaceOffset = 0;
        t.stateWorkspaceOffset = 8192;
        t.dvStateWorkspaceOffset = 8192 + 32768;
        t.termQWorkspaceOffset = 8192 + 32768 + 8192;
        t.dv2WorkspaceOffset = 8192 + 32768 + 8192 + 16384;
        t.termWWorkspaceOffset = t.dv2WorkspaceOffset;
        t.workspaceElemsPerSubBlock = t.termWWorkspaceOffset + 16384;
        t.vecRow = 32;
        t.stateResident = 0;
        t.scale = rec.scale;

        GM_ADDR cu = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        GM_ADDR ci = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;
        GM_ADDR dhtPtr = hasDht ? ((cpSize_ > 1U) ? arena.cpDht : io[IDX_DHT]) : nullptr;
        GM_ADDR dh0Ptr = storeDh0 ? ((cpSize_ > 1U) ? arena.cpDh0 : io[IDX_DH0_OUT]) : nullptr;

        if ASCEND_IS_AIC {
          GDN::ChunkGatedDeltaRuleBwdDhuCube<bfloat16_t, 128> cube;
          cube.Init(arena.qg, arena.kg, arena.w, arena.dOAttn, arena.dh, arena.dvScan,
                    cu, ci, arena.coreScratch, &t, false);
          cube.Process(static_cast<int64_t>(logicalCore), static_cast<int64_t>(p5Cores), onlySeqIdx);
        }
        if ASCEND_IS_AIV {
          AscendC::TPipe pipe;
          GDN::ChunkGatedDeltaRuleBwdDhuVector<bfloat16_t, float, 1> vec;
          vec.Init(arena.qg, arena.gk, arena.dvLocal, dhtPtr,
                   cu, ci, arena.dh, dh0Ptr, arena.dvScan,
                   arena.coreScratch, &t, &pipe);
          vec.Process(static_cast<int64_t>(logicalCore), static_cast<int64_t>(p5Cores), /*skipDh0Clear=*/true, onlySeqIdx);
          pipe.Destroy();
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
            arena.cpDh0, arena.cpTransMSaved,
            io[IDX_COMM_SEND], io[IDX_COMM_RECV], arena.cpScanTmp,
            arena.cpDht,
            rec.totalHeads, rec.seqNum,
            /*isBwd=*/true,
            (rec.flags & KDA_FS_FLAG_CP_HAS_OUT_SUFF) != 0U,
            (rec.flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX) != 0U,
            (rec.flags & KDA_FS_FLAG_CP_ZERO_TRANS) != 0U,
            cpSize_, cpRank_, logicalCore, logicalCount);
        break;
      }

      case TaskType::TASK_KDA_FS_CP_BWD_INIT:
      case TaskType::TASK_KDA_FS_CP_SCAN_PUT:
      case TaskType::TASK_KDA_FS_CP_SCAN_UPDATE:
        break;

      case TaskType::TASK_KDA_FS_BWD_FINALIZE: {
        KDA::Arch22::FinalizeTilingData t{};
        t.batch = static_cast<int64_t>(rec.batch);
        t.heads = static_cast<int64_t>(rec.totalHeads);
        t.tokens = static_cast<int64_t>(rec.seqLen);
        t.chunks = static_cast<int64_t>(rec.totalChunks);
        const int64_t p6Work = ((t.heads + 1) / 2) * t.chunks;
        const uint32_t p6Cores = (static_cast<int64_t>(logicalCount) < p6Work)
            ? logicalCount : static_cast<uint32_t>(p6Work);
        if (logicalCore >= p6Cores) {
          break;
        }
        t.usedCoreNum = p6Cores;
        t.isVariable = rec.isVarLen;
        t.outputTokenMajor = 0U;
        t.hasQkL2Norm = 0U;
        t.qkTokenMajor = 0U;
        t.vTokenMajor = 0U;
        t.rawTokenMajor = 0U;
        t.gateOutputTokenMajor = 1U;
        t.betaMode = (rec.flags & KDA_FS_FLAG_BETA_SIGMOID) ? 1U : 0U;
        t.scale = rec.scale;
        t.lowerBound = rec.lowerBound;
        t.partialOffset = arena.p6PartialRelOff;

        KDA::Arch22::FinalizeTailArgs tail{};
        tail.rawG = reinterpret_cast<uint64_t>(arena.gHm);
        tail.aLog = reinterpret_cast<uint64_t>(io[IDX_A_LOG]);
        tail.dtBias = reinterpret_cast<uint64_t>(rec.hasDtBias ? io[IDX_DT_BIAS] : nullptr);
        tail.kRstd = 0ULL;
        tail.dk = reinterpret_cast<uint64_t>(arena.dkHm);
        tail.dg = reinterpret_cast<uint64_t>(io[IDX_D_G_IN]);
        tail.db = reinterpret_cast<uint64_t>(io[IDX_D_BETA_IN]);
        tail.partial = reinterpret_cast<uint64_t>(arena.coreScratch + arena.p6PartialRelOff);
        tail.dALog = reinterpret_cast<uint64_t>(io[IDX_D_A_LOG]);
        tail.dDtBias = reinterpret_cast<uint64_t>(io[IDX_D_DT_BIAS]);
        tail.lowerBound = rec.lowerBound;
        tail.betaMode = t.betaMode;

        GM_ADDR cu = rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr;
        GM_ADDR ci = rec.isVarLen ? io[IDX_CHUNK_IDX] : nullptr;

        KDA::Arch22::RunFinalize<false, float>(
            arena.kNorm, arena.vConv, arena.gk, arena.akk, arena.vNew,
            arena.h, arena.dh, arena.dvScan, arena.betaEff, arena.dvHm,
            arena.qNorm, arena.dqRaw, t.scale, arena.dAqk, arena.dqHm,
            nullptr, cu, ci, arena.coreScratch, nullptr, nullptr,
            t, tail, logicalCore, /*skipStage12=*/true);
        break;
      }

      case TaskType::TASK_KDA_FS_PARAM_REDUCE: {
#ifndef HMC_RUNTIME_CUBE
        KDA::Arch22::FinalizeTilingData t{};
        t.batch = static_cast<int64_t>(rec.batch);
        t.heads = static_cast<int64_t>(rec.totalHeads);
        t.tokens = static_cast<int64_t>(rec.seqLen);
        t.chunks = static_cast<int64_t>(rec.totalChunks);
        t.usedCoreNum = numCubeCores_;
        t.isVariable = rec.isVarLen;
        t.partialOffset = arena.p6PartialRelOff;

        KDA::Arch22::FinalizeTailArgs tail{};
        tail.partial = reinterpret_cast<uint64_t>(arena.coreScratch + arena.p6PartialRelOff);
        tail.dALog = reinterpret_cast<uint64_t>(io[IDX_D_A_LOG]);
        tail.dDtBias = reinterpret_cast<uint64_t>(io[IDX_D_DT_BIAS]);

        {
          AscendC::TPipe pipe;
          AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
          pipe.InitBuffer(ubBuf, KDA::Arch22::UB_BYTES);
          auto ub = ubBuf.Get<float>();
          KDA::Arch22::FinalizeStage12(tail, t, pipe, ub, logicalCore, logicalCount);
          AscendC::PipeBarrier<PIPE_ALL>();
          pipe.Destroy();
        }
        if (logicalCore == 0U) {
          const uint32_t normWorkers = (rec.aivElems > 0U) ? rec.aivElems : logicalCount;
          RunFsNormWeightReduceAiv(arena.dNormWPartial, io[IDX_D_O_NORM_W], normWorkers);
        }
#endif
        break;
      }

      case TaskType::TASK_KDA_CONV_GRAD: {
#ifndef HMC_RUNTIME_CUBE
        const bool hasConvState = (cpSize_ > 1U) && ((rec.flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX) != 0U);
        RunFsShortConvL2NormBwdAndReduceAiv(
            arena.dqHm, arena.dkHm, arena.dvHm,
            io[IDX_Q_IN], io[IDX_K_IN], io[IDX_V_IN],
            io[IDX_W_CONV_Q], io[IDX_W_CONV_K], io[IDX_W_CONV_V],
            arena.qNorm, arena.kNorm, arena.qRstd, arena.kRstd,
            rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr,
            io[IDX_D_Q_IN], io[IDX_D_K_IN], io[IDX_D_V_IN],
            io[IDX_D_W_CONV_Q], io[IDX_D_W_CONV_K], io[IDX_D_W_CONV_V],
            rec.headOffset, rec.headCount, rec.totalHeads,
            rec.seqLen, rec.seqNum, rec.isVarLen != 0U,
            logicalCore, logicalCount,
            (cpSize_ > 1U) ? arena.cpConvState : nullptr,
            hasConvState,
            (cpSize_ > 1U) ? arena.cpDzHaloOut : nullptr);
        // Opt #2: Fused Stage 12 ParamReduce (d_a_log, d_dt_bias) + NormWeightReduce (d_o_norm_w).
        // Zero dependency on ConvGrad outputs; eliminates an entire 48-AIV launch + event barrier.
        if (rec.opKind == 18U) {
          KDA::Arch22::FinalizeTilingData t{};
          t.batch = static_cast<int64_t>(rec.batch);
          t.heads = static_cast<int64_t>(rec.totalHeads);
          t.tokens = static_cast<int64_t>(rec.seqLen);
          t.chunks = static_cast<int64_t>(rec.totalChunks);
          const int64_t p6Work = ((t.heads + 1) / 2) * t.chunks;
          t.usedCoreNum = (static_cast<int64_t>(numCubeCores_) < p6Work)
              ? numCubeCores_ : static_cast<uint32_t>(p6Work);
          t.isVariable = rec.isVarLen;
          t.partialOffset = arena.p6PartialRelOff;

          KDA::Arch22::FinalizeTailArgs tail{};
          tail.partial = reinterpret_cast<uint64_t>(arena.coreScratch + arena.p6PartialRelOff);
          tail.dALog = reinterpret_cast<uint64_t>(io[IDX_D_A_LOG]);
          tail.dDtBias = reinterpret_cast<uint64_t>(io[IDX_D_DT_BIAS]);
          {
            AscendC::TPipe pipe;
            AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
            pipe.InitBuffer(ubBuf, KDA::Arch22::UB_BYTES);
            auto ub = ubBuf.Get<float>();
            KDA::Arch22::FinalizeStage12(tail, t, pipe, ub, logicalCore, logicalCount);
            AscendC::PipeBarrier<PIPE_ALL>();
            pipe.Destroy();
          }
          if (logicalCore == 0U) {
            const uint32_t normWorkers = (rec.aivElems > 0U) ? rec.aivElems : logicalCount;
            RunFsNormWeightReduceAiv(arena.dNormWPartial, io[IDX_D_O_NORM_W], normWorkers);
          }
        }
#endif
        break;
      }

      case TaskType::TASK_KDA_FS_CP_CONV_HALO_BWD: {
#ifndef HMC_RUNTIME_CUBE
        RunFsCpConvHaloBwdAndParamReduceAiv(
            arena.cpDzHaloOut,
            io[IDX_W_CONV_Q], io[IDX_W_CONV_K], io[IDX_W_CONV_V],
            rec.isVarLen ? io[IDX_CU_SEQLENS] : nullptr,
            io[IDX_D_Q_IN], io[IDX_D_K_IN], io[IDX_D_V_IN],
            io[IDX_D_W_CONV_Q], io[IDX_D_W_CONV_K], io[IDX_D_W_CONV_V],
            io[IDX_D_A_LOG], io[IDX_D_DT_BIAS], io[IDX_D_O_NORM_W],
            io[IDX_COMM_SEND], io[IDX_COMM_RECV],
            rec.totalHeads, rec.seqLen, rec.seqNum, rec.isVarLen != 0U,
            (rec.flags & KDA_FS_FLAG_CP_HAS_OUT_SUFF) != 0U,
            cpSize_, cpRank_, logicalCore, logicalCount);
#endif
        break;
      }

      default:
        break;
    }
  }
};

}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda_grad(
    GM_ADDR d_out, GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in,
    GM_ADDR g_in, GM_ADDR beta_in, GM_ADDR g_out,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR kda_tiling_table, GM_ADDR runtime_config,
    GM_ADDR all_event_counters, GM_ADDR diagnostic_buffer,
    GM_ADDR bwd_cache, GM_ADDR dht, GM_ADDR dh0_out,
    GM_ADDR comm_send_buf, GM_ADDR comm_recv_buf,
    GM_ADDR hidden_states, GM_ADDR w_g_proj,
    GM_ADDR d_y_o, GM_ADDR o_core_in,
    GM_ADDR d_q_in, GM_ADDR d_k_in, GM_ADDR d_v_in,
    GM_ADDR d_g_in, GM_ADDR d_beta_in, GM_ADDR d_g_out,
    GM_ADDR d_w_conv_q, GM_ADDR d_w_conv_k, GM_ADDR d_w_conv_v,
    GM_ADDR d_a_log, GM_ADDR d_dt_bias, GM_ADDR d_o_norm_weight,
    GM_ADDR d_x_g, GM_ADDR d_w_g, GM_ADDR d_w_o,
    GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  AscendC::AscendCUtils::SetOverflow(1);

  GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
  if (userWorkspace == nullptr) {
    return;
  }

  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR inputList[45] = {
      d_out, q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
      cu_seqlens, chunk_indices, kda_tiling_table, runtime_config,
      all_event_counters, diagnostic_buffer, bwd_cache, dht, dh0_out,
      comm_send_buf, comm_recv_buf,
      hidden_states, w_g_proj, d_y_o, o_core_in,
      d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
      d_w_conv_q, d_w_conv_k, d_w_conv_v, d_a_log, d_dt_bias, d_o_norm_weight,
      d_x_g, d_w_g, d_w_o,
      userWorkspace, tiling};

  HyperMegaKdaGradWorker worker;
  worker.numCubeCores_ = tilingData.numCubeCores;
  worker.numHeads_ = tilingData.numHeads;
  worker.seqLen_ = tilingData.seqLen;
  worker.totalChunks_ = tilingData.totalChunks;
  worker.saveMode_ = tilingData.saveMode;
  worker.seqNum_ = tilingData.seqNum;
  worker.cpSize_ = tilingData.cpSize;
  worker.cpRank_ = tilingData.cpRank;
  worker.Init(GetBlockIdx(), reinterpret_cast<__gm__ uint8_t *>(runtime_config), inputList);
  worker.Process();
}

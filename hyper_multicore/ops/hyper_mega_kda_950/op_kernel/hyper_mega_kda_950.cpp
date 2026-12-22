// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define HMC_EMBEDDED_FLA_KERNEL 1
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#ifndef DTYPE_RAW_G
#define DTYPE_RAW_G bfloat16_t
#endif
#ifndef DTYPE_D_G
#define DTYPE_D_G bfloat16_t
#endif
#ifndef DTYPE_BETA
#define DTYPE_BETA float
#endif

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "common/mega_kda/kda950_launch_descriptor.h"
#include "runtime/worker_kernel.h"
#include "hyper_mega_kda_950_tiling_key.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// Non-FLA arch35 headers MUST be included before FLA regbase vector headers
// (FLA vector headers bring AscendC::Reg into scope, which aliases ::internal).
#ifdef __DAV_CUBE__
#include "common/mega_moe/adapters/arch35/gmm/bf16_worker.h"
#endif
#include "common/mega_kda/kda950_cp_shmem.h"
#include "common/mega_kda/kda950_cp_merge.h"

// A1: chunk_kda_fwd_prepare (arch35 MIX 1:2)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_cube.h"
#else
#include "common/mega_kda/kda950_outer_fwd.h"
#include "common/mega_kda/kda950_outer_bwd.h"
#include "common/mega_kda/kda950_conv_state.h"
#include "common/mega_kda/kda950_beta_fold.h"
#include "arch35/fla_npu/kda/chunk_kda_fwd_prepare/op_kernel/arch35/chunk_kda_fwd_prepare_vec.h"
#endif
// A2: chunk_fwd_h (arch35 MIX 1:2, KEY_GK + FP32 state)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_cube.h"
#else
#include "arch35/fla_npu/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_vec.h"
#endif
// A3: chunk_kda_fwd_finalize (arch35 pure AIC or MIX 1:2)
#include "arch35/fla_npu/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
// A4: chunk_kda_bwd_prepare (arch35 MIX 1:2)
#include "arch35/fla_npu/kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare_layout.h"
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/kda/chunk_kda_bwd_prepare/op_kernel/arch35/chunk_kda_bwd_prepare_cube.h"
#else
#include "arch35/fla_npu/kda/chunk_kda_bwd_prepare/op_kernel/arch35/chunk_kda_bwd_prepare_vector.h"
#endif
// A5: chunk_gated_delta_rule_bwd_dhu (arch35 MIX 1:2, skipDh0Clear bypasses SyncAll)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/arch35/chunk_gated_delta_rule_bwd_dhu_cube.h"
#else
#include "arch35/fla_npu/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/arch35/chunk_gated_delta_rule_bwd_dhu_vector.h"
#endif
// A6: chunk_kda_bwd_finalize (arch35 MIX 1:2 + Stage12 pure AIV)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/kda/chunk_kda_bwd_finalize/op_kernel/arch35/chunk_kda_bwd_finalize_cube.h"
#else
#include "arch35/fla_npu/kda/chunk_kda_bwd_finalize/op_kernel/arch35/chunk_kda_bwd_finalize_vector.h"
#endif
// A7: pre_process_fwd_kernel_merged (arch35 MIX 1:2, KDA USE_GK CP forward affine summary)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/cp/pre_process_fwd_kernel_merged/op_kernel/arch35/pre_process_fwd_kernel_merged_cube.h"
#else
#include "arch35/fla_npu/cp/pre_process_fwd_kernel_merged/op_kernel/arch35/pre_process_fwd_kernel_merged_vector.h"
#endif
// A8: pre_process_bwd_kernel_merged (arch35 MIX 1:2, KDA useGateGk + mergeZp CP backward affine summary)
#ifdef __DAV_CUBE__
#include "arch35/fla_npu/cp/pre_process_bwd_kernel_merged/op_kernel/arch35/pre_process_bwd_kernel_merged_cube.h"
#else
#include "arch35/fla_npu/cp/pre_process_bwd_kernel_merged/op_kernel/arch35/pre_process_bwd_kernel_merged_vector.h"
#endif

namespace {

using namespace MulticoreRuntime;
using namespace MulticoreKda950;

static_assert(sizeof(KdaPrepare::PrepareRuntimeTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A1 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950A2FwdHTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A2 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(KdaFinalize::ChunkKdaFwdFinalizeTilingData) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A3 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(KDA::ChunkKdaBwdPrepareTilingData) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A4 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(GDN::ChunkGatedDeltaRuleBwdDhuTilingData) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A5 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(KDA::ChunkKdaBwdFinalizeTilingData) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "A6 tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950ShortConvTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "ShortConv tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950GatedRmsNormTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "GatedRmsNorm tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950Bf16GemmTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "Bf16Gemm tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950CpPreProcessFwdTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "CpPreProcessFwd tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950CpPreProcessBwdTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "CpPreProcessBwd tiling exceeds Kda950SubtaskRecord::tiling_bytes");
static_assert(sizeof(Kda950CpShmemTiling) <= sizeof(Kda950SubtaskRecord::tiling_bytes),
              "CpShmem tiling exceeds Kda950SubtaskRecord::tiling_bytes");

__aicore__ inline void LoadSubtaskRecord(GM_ADDR table, uint32_t byteOffset, Kda950SubtaskRecord &rec) {
  auto *base = reinterpret_cast<__gm__ uint32_t *>(table + byteOffset);
  AscendC::GlobalTensor<uint32_t> gt;
  gt.SetGlobalBuffer(base, KDA950_SUBTASK_SLOT_BYTES / sizeof(uint32_t));
  // Invalidate all 8 x 64B cache lines (512 bytes) before scalar reads.
  for (uint32_t cl = 0; cl < KDA950_SUBTASK_SLOT_BYTES / 64U; ++cl) {
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(gt[cl * 16U]);
  }
  auto *dst = reinterpret_cast<uint32_t *>(&rec);
  for (uint32_t i = 0; i < KDA950_SUBTASK_SLOT_BYTES / sizeof(uint32_t); ++i) {
    dst[i] = gt.GetValue(i);
  }
}

template <typename T>
__aicore__ inline void UnpackTiling(const uint8_t *src, T &dst) {
  auto *out = reinterpret_cast<uint8_t *>(&dst);
  for (size_t i = 0; i < sizeof(T); ++i) {
    out[i] = src[i];
  }
}

__aicore__ inline GM_ADDR OffsetHeadMajorPtr(GM_ADDR p, uint32_t headOffset, uint32_t seqLen,
                                             uint64_t dim, uint64_t elemBytes) {
  return (p != nullptr && headOffset > 0U)
             ? (p + static_cast<uint64_t>(headOffset) * seqLen * dim * elemBytes)
             : p;
}

struct Kda950InvocationProtocol {
  static constexpr uint32_t CUBE_DEPENDENCY_POLL_INTERVAL_US = 0;
  static constexpr uint32_t VECTOR_DEPENDENCY_POLL_INTERVAL_US = 0;

  template <class Worker>
  __aicore__ static inline void Publish(Worker &worker, const ReadyHandshakeMeta &meta, bool completion) {
    if (!completion) worker.TriggerEvent(meta.ready_event);
  }
};

class Kda950Worker : public KernelWorkerBase<Kda950Worker, VectorWorkerPolicy::ALL,
                                             RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                             Kda950InvocationProtocol, false, TaskDescriptorPolicy::FULL> {
 public:
  static constexpr uint32_t RUNTIME_IDX = KDA950_BUFFER_LIMIT;
  static constexpr uint32_t EVENT_IDX = RUNTIME_IDX + 1U;
  static constexpr uint32_t DIAGNOSTIC_IDX = EVENT_IDX + 1U;
  static constexpr uint32_t TILING_IDX = DIAGNOSTIC_IDX + 1U;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = 0U;

  __aicore__ inline void SetBufferCount(uint32_t count) { buffer_count_ = count; }

  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    Kda950SubtaskRecord rec{};
    LoadSubtaskRecord(this->input_list[0], task.tiling_data_offset, rec);
    const uint32_t logicalCore = task.extra_value_0;
    const uint32_t logicalCount = task.extra_value_1;

    switch (task.task_type) {
      case TaskType::TASK_KDA_FS_BETA_FOLD:
        RunFold<false>(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_BETA_FOLD_GRAD:
        RunFold<true>(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_CONV:
        RunShortConvSilu(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_FWD_PREPARE:
        RunA1FwdPrepare(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_FWD_H:
        RunA2FwdH(rec, task.tiling_data_offset, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_FWD_FINALIZE:
        RunA3FwdFinalize(rec, logicalCore);
        break;
      case TaskType::TASK_KDA_NORM:
        RunGatedRmsNorm(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_NORM_GRAD:
        RunGatedRmsNormBwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_BWD_PREPARE:
        RunA4BwdPrepare(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_BWD_DHU:
        RunA5BwdDhu(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_BWD_FINALIZE:
        RunA6BwdFinalize(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_CONV_GRAD:
        RunShortConvSiluBwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_DH0_ZERO:
        RunZeroBufferAiv(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_PARAM_REDUCE:
        RunA6Stage12ReduceAiv(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_MATMUL:
        RunBf16GemmCube(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_CONV_HALO:
        RunCpConvHaloFwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_CONV_HALO_BWD:
        RunCpConvHaloBwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_TRANSITION:
        RunCpPreProcessFwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_BWD_INIT:
        RunCpPreProcessBwd(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_SCAN_UPDATE:
        RunCpUnpackSummary(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_SCAN_PUT:
        RunCpScanPutWaitOrParam(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_SCAN_CUBE:
        RunCpScanGemmCube(rec, logicalCore, logicalCount);
        break;
      case TaskType::TASK_KDA_FS_CP_SCAN_SYNC:
        RunCpScanAccum(rec, logicalCore, logicalCount);
        break;
      default:
        AscendC::Trap();
        break;
    }
  }

 private:
  __aicore__ inline GM_ADDR BufPtr(uint32_t idx) const {
    if (idx == KDA950_INVALID_BUF) {
      return nullptr;
    }
    if (idx >= buffer_count_) {
      AscendC::Trap();
      return nullptr;
    }
    return this->input_list[idx];
  }

#ifndef __DAV_CUBE__
  template <bool BWD>
  __aicore__ inline void RunStateConv(const Kda950SubtaskRecord &rec, const Kda950ShortConvTiling &t,
                                      uint32_t worker, uint32_t workers) {
    constexpr uint32_t slots = BWD ? 27U : 13U;
    GM_ADDR inputs[slots];
    for (uint32_t i = 0; i < slots; ++i) inputs[i] = BufPtr(rec.buf_idx[i]);
    RunKda950StateConvAiv<BWD>(inputs, rec, t, worker, workers);
  }
#endif

  __aicore__ __attribute__((noinline)) void RunShortConvSilu(const Kda950SubtaskRecord &rec,
                                                             uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950ShortConvTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool isVarLen = (rec.flags & KDA950_SHORTCONV_FLAG_VARLEN) != 0U;
    const bool hasConvState = (rec.flags & KDA950_SHORTCONV_FLAG_HAS_CONV_STATE) != 0U;
    const bool storeFinalConv = (rec.flags & KDA950_SHORTCONV_FLAG_STORE_FINAL_CONV) != 0U;
    if (rec.buf_idx[12] != KDA950_INVALID_BUF) {
      RunStateConv<false>(rec, t, logicalWorker, logicalWorkers);
      return;
    }
    RunKda950ShortConvSiluAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
        BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
        BufPtr(rec.buf_idx[9]), BufPtr(rec.buf_idx[10]), BufPtr(rec.buf_idx[11]),
        t.headOffset, t.headCount, t.totalHeads, t.seqLen, t.seqNum,
        isVarLen, hasConvState, storeFinalConv, logicalWorker, logicalWorkers);
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunGatedRmsNorm(const Kda950SubtaskRecord &rec,
                                                            uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950GatedRmsNormTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    RunKda950GatedRmsNormAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]),
        t.headOffset, t.headCount, t.totalHeads, t.seqLen, t.rmsEps,
        t.rowStart, t.rowCount, logicalWorker, logicalWorkers);
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  template <bool Backward>
  __aicore__ __attribute__((noinline)) void RunFold(const Kda950SubtaskRecord &rec,
                                                   uint32_t worker, uint32_t workers) {
#ifndef __DAV_CUBE__
    Kda950FoldTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    constexpr uint32_t count = Backward ? 11U : 7U;
    GM_ADDR inputs[count];
    for (uint32_t i = 0; i < count; ++i) {
      inputs[i] = BufPtr(rec.buf_idx[i]);
    }
    RunBetaFold950<Backward>(inputs, t.rows, t.epsilon, t.multiplier, worker, workers);
#else
    (void)rec;
    (void)worker;
    (void)workers;
#endif
  }

  template <typename Policy, typename Auxiliary = bfloat16_t>
  __aicore__ __attribute__((noinline)) void RunA1WithPolicy(const KdaPrepare::PrepareKernelArgs &args) {
#ifdef __DAV_CUBE__
    KdaPrepare::Arch35::ChunkKdaFwdPrepareCube<Policy> cube;
    cube.Init(args);
    cube.Process();
#else
    KdaPrepare::Arch35::ChunkKdaFwdPrepareVec<Auxiliary, Auxiliary, Policy> vec;
    vec.Init(args);
    vec.Process();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA1FwdPrepare(const Kda950SubtaskRecord &rec,
                                                            uint32_t logicalCore, uint32_t logicalCount) {
    KdaPrepare::PrepareKernelArgs args{};
    UnpackTiling(rec.tiling_bytes, args.tiling);
    args.tiling.usedCoreNum = logicalCount;
    args.logicalCoreId = logicalCore;

    const uint32_t headOffset = static_cast<uint32_t>(rec.extra_u64[1]);
    const uint32_t totalHeads = static_cast<uint32_t>(rec.extra_u64[2]);
    args.inputHeadOffset = headOffset;
    args.inputHeadStride = totalHeads;
    const uint32_t seqLen = args.tiling.seqLen;

    if (args.tiling.inputSequenceMajor) {
      args.q = BufPtr(rec.buf_idx[0]);
      args.k = BufPtr(rec.buf_idx[1]);
      args.v = BufPtr(rec.buf_idx[2]);
      args.rawGate = BufPtr(rec.buf_idx[3]);
      args.beta = BufPtr(rec.buf_idx[4]);
    } else {
      args.q = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[0]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
      args.k = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[1]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
      args.v = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[2]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
      args.rawGate = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[3]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
      args.beta = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[4]), headOffset, seqLen, 1ULL, sizeof(bfloat16_t));
    }

    GM_ADDR aLogBase = BufPtr(rec.buf_idx[5]);
    GM_ADDR dtBiasBase = BufPtr(rec.buf_idx[6]);
    args.aLog = (aLogBase != nullptr && headOffset > 0U)
                    ? (aLogBase + static_cast<uint64_t>(headOffset) * sizeof(float))
                    : aLogBase;
    args.dtBias = (dtBiasBase != nullptr && headOffset > 0U)
                      ? (dtBiasBase + static_cast<uint64_t>(headOffset) * 128ULL * sizeof(float))
                      : dtBiasBase;

    args.cuSeqlens = BufPtr(rec.buf_idx[7]);
    args.chunkIndices = BufPtr(rec.buf_idx[8]);
    args.gk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[9]), headOffset, seqLen, 128ULL, sizeof(float));
    args.aqk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[10]), headOffset, seqLen, 64ULL, sizeof(bfloat16_t));
    args.akk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[11]), headOffset, seqLen, 64ULL, sizeof(bfloat16_t));
    args.w = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[12]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.u = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[13]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.qg = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[14]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.kg = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[15]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.qgScaled = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[16]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.qHat = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[17]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.kHat = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[18]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.qRstd = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[19]), headOffset, seqLen, 1ULL, sizeof(float));
    args.kRstd = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[20]), headOffset, seqLen, 1ULL, sizeof(float));
    args.betaEff = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[21]), headOffset, seqLen, 1ULL, sizeof(float));
    GM_ADDR wsBase = BufPtr(rec.buf_idx[22]);
    args.workspace = wsBase != nullptr ? (wsBase + rec.extra_u64[0]) : nullptr;

    const bool outputSave = (rec.flags & KDA950_A1_FLAG_OUTPUT_SAVE) != 0U;
    const bool normL2 = (rec.flags & KDA950_A1_FLAG_NORM_L2) != 0U;
    const bool betaSigmoid = (rec.flags & KDA950_A1_FLAG_BETA_SIGMOID) != 0U;
    using KdaPrepare::BetaMode;
    using KdaPrepare::GateMode;
    using KdaPrepare::OutputMode;
    using KdaPrepare::PrepareCompilePolicy;
    using KdaPrepare::QkNormMode;

    if ((rec.flags & KDA950_A1_FLAG_EXTERNAL_STEP) != 0U) {
      if (outputSave) {
        RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Raw, GateMode::PrecomputedStep,
                                             false, false, OutputMode::Save>, float>(args);
      } else {
        RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Raw, GateMode::PrecomputedStep,
                                             false, false, OutputMode::Recompute>, float>(args);
      }
    } else if (betaSigmoid) {
      if (normL2) {
        if (outputSave) {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::L2, BetaMode::Sigmoid, GateMode::SafeSigmoid,
                                               true, true, OutputMode::Save>>(args);
        } else {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::L2, BetaMode::Sigmoid, GateMode::SafeSigmoid,
                                               true, true, OutputMode::Recompute>>(args);
        }
      } else {
        if (outputSave) {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Sigmoid, GateMode::SafeSigmoid,
                                               false, true, OutputMode::Save>>(args);
        } else {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Sigmoid, GateMode::SafeSigmoid,
                                               false, true, OutputMode::Recompute>>(args);
        }
      }
    } else {
      if (normL2) {
        if (outputSave) {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::L2, BetaMode::Raw, GateMode::SafeSigmoid,
                                               true, true, OutputMode::Save>>(args);
        } else {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::L2, BetaMode::Raw, GateMode::SafeSigmoid,
                                               true, true, OutputMode::Recompute>>(args);
        }
      } else {
        if (outputSave) {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Raw, GateMode::SafeSigmoid,
                                               false, true, OutputMode::Save>>(args);
        } else {
          RunA1WithPolicy<PrepareCompilePolicy<QkNormMode::Identity, BetaMode::Raw, GateMode::SafeSigmoid,
                                               false, true, OutputMode::Recompute>>(args);
        }
      }
    }
  }

  template <bool STORE_FINAL, bool USE_EXP2>
  __aicore__ __attribute__((noinline)) void RunA2WithPolicy(const GDN::FwdHKernelArgs &args) {
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::KEY_GK, USE_EXP2, true, STORE_FINAL, false>;
#ifdef __DAV_CUBE__
    const bool hasCubeWork = args.tiling.useInitialState || STORE_FINAL ||
                             args.tiling.seqlen > static_cast<uint32_t>(GDN::FWD_H_CHUNK);
    if (!hasCubeWork) {
      return;
    }
    GDN::ChunkFwdHCubeArch35<Policy, false> cube;
    cube.Init(args);
    cube.Process();
#else
    GDN::ChunkFwdHVecArch35<float, Policy, false> vec;
    vec.Init(args);
    vec.Process();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA2FwdH(const Kda950SubtaskRecord &rec, uint32_t recordByteOffset,
                                                      uint32_t logicalCore, uint32_t logicalCount) {
    Kda950A2FwdHTiling t{};
    UnpackTiling(rec.tiling_bytes, t);

    GDN::FwdHKernelArgs args{};
    args.tiling.batch = t.batch;
    args.tiling.seqlen = t.seqlen;
    args.tiling.kNumHead = t.kNumHead;
    args.tiling.vNumHead = t.vNumHead;
    args.tiling.kHeadDim = t.kHeadDim;
    args.tiling.vHeadDim = t.vHeadDim;
    args.tiling.chunkSize = t.chunkSize;
    args.tiling.shapeBatch = t.shapeBatch;
    args.tiling.tokenBatch = t.tokenBatch;
    args.tiling.vWorkspaceOffset = t.vWorkspaceOffset;
    args.tiling.vUpdateWorkspaceOffset = t.vUpdateWorkspaceOffset;
    args.tiling.kDecayWorkspaceOffset = t.kDecayWorkspaceOffset;
    args.tiling.hWorkspaceOffset = t.hWorkspaceOffset;
    args.tiling.useInitialState = t.useInitialState != 0U;
    args.tiling.storeFinalState = t.storeFinalState != 0U;
    args.tiling.isVariedLen = t.isVariedLen != 0U;
    args.tiling.coreBoundCount = t.coreBoundCount;
    args.tiling.coreBoundsGm =
        (t.coreBoundCount > 0U)
            ? reinterpret_cast<const __gm__ int64_t *>(
                  this->input_list[0] + recordByteOffset + offsetof(Kda950SubtaskRecord, tiling_bytes) +
                  offsetof(Kda950A2FwdHTiling, coreTaskBounds))
            : nullptr;
    args.tiling.gatedEngine = 0U;
    args.tiling.stateHeadOffset = t.stateHeadOffset;
    args.tiling.stateHeadStride = t.stateHeadStride;
    args.logicalCoreId = logicalCore;
    args.logicalCoreNum = logicalCount;

    const uint32_t headOffset = t.stateHeadOffset;
    args.k = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[0]), headOffset, t.seqlen, 128ULL, sizeof(bfloat16_t));
    args.w = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[1]), headOffset, t.seqlen, 128ULL, sizeof(bfloat16_t));
    args.u = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[2]), headOffset, t.seqlen, 128ULL, sizeof(bfloat16_t));
    args.g = nullptr;
    args.gk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[3]), headOffset, t.seqlen, 128ULL, sizeof(float));
    args.initialState = BufPtr(rec.buf_idx[4]);
    args.cuSeqlens = BufPtr(rec.buf_idx[5]);
    args.chunkIndices = BufPtr(rec.buf_idx[6]);
    args.h = BufPtr(rec.buf_idx[7]);
    args.vNew = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[8]), headOffset, t.seqlen, 128ULL, sizeof(bfloat16_t));
    args.finalState = BufPtr(rec.buf_idx[9]);
    GM_ADDR wsBase = BufPtr(rec.buf_idx[10]);
    args.workspace = wsBase != nullptr ? (wsBase + rec.extra_u64[0]) : nullptr;

    const bool naturalGk = (rec.flags & KDA950_FLAG_NATURAL_GK) != 0U;
    if ((rec.flags & KDA950_A2_FLAG_STORE_FINAL) != 0U || args.tiling.storeFinalState) {
      args.tiling.storeFinalState = true;
      if (naturalGk) {
        RunA2WithPolicy<true, false>(args);
      } else {
        RunA2WithPolicy<true, true>(args);
      }
    } else {
      if (naturalGk) {
        RunA2WithPolicy<false, false>(args);
      } else {
        RunA2WithPolicy<false, true>(args);
      }
    }
  }

  __aicore__ __attribute__((noinline)) void RunA3FwdFinalize(const Kda950SubtaskRecord &rec, uint32_t logicalCore) {
    KdaFinalize::FinalizeArgs args{};
    UnpackTiling(rec.tiling_bytes, args.tiling);
    args.logicalCoreId = logicalCore;
    const uint32_t headOffset = static_cast<uint32_t>(rec.extra_u64[0]);
    const uint32_t headStride = static_cast<uint32_t>(rec.extra_u64[1]);
    args.stateHeadOffset = headOffset;
    args.stateHeadStride = headStride;
    const uint32_t seqLen = args.tiling.seqLen;

    args.qgScaled = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[0]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.aqk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[1]), headOffset, seqLen, 64ULL, sizeof(bfloat16_t));
    args.vNew = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[2]), headOffset, seqLen, 128ULL, sizeof(bfloat16_t));
    args.h = BufPtr(rec.buf_idx[3]);
    args.cuSeqlens = BufPtr(rec.buf_idx[4]);
    args.chunkIndices = BufPtr(rec.buf_idx[5]);
    GM_ADDR attnOutBase = BufPtr(rec.buf_idx[6]);
    args.attnOut = args.tiling.outputSequenceMajor
                       ? attnOutBase
                       : OffsetHeadMajorPtr(attnOutBase, headOffset, seqLen, 128ULL, sizeof(bfloat16_t));

    if ((rec.flags & KDA950_A3_FLAG_USE_AIV_MOVER) != 0U) {
      KdaFinalize::DispatchFinalize<true>(args);
    } else {
      KdaFinalize::DispatchFinalize<false>(args);
    }
  }

  __aicore__ __attribute__((noinline)) void RunGatedRmsNormBwd(const Kda950SubtaskRecord &rec,
                                                               uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950GatedRmsNormTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    RunKda950GatedRmsNormBwdAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]),
        BufPtr(rec.buf_idx[5]), BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]),
        t.totalHeads, t.seqLen, t.rowStart, t.rowCount, logicalWorker, logicalWorkers);
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunShortConvSiluBwd(const Kda950SubtaskRecord &rec,
                                                                uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950ShortConvTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool isVarLen = (rec.flags & KDA950_CONVBWD_FLAG_VARLEN) != 0U;
    const bool hasConvState = (rec.flags & KDA950_CONVBWD_FLAG_HAS_CONV_STATE) != 0U;
    const uint32_t numTokenBlocks = (t.reserved[0] > 1U) ? t.reserved[0] : 1U;
    if (rec.buf_idx[26] != KDA950_INVALID_BUF) {
      RunStateConv<true>(rec, t, logicalWorker, logicalWorkers);
    } else {
      RunKda950ShortConvSiluBwdAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
          BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
          BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
          BufPtr(rec.buf_idx[9]),
          BufPtr(rec.buf_idx[10]), BufPtr(rec.buf_idx[11]), BufPtr(rec.buf_idx[12]),
          BufPtr(rec.buf_idx[13]), BufPtr(rec.buf_idx[14]), BufPtr(rec.buf_idx[15]),
          BufPtr(rec.buf_idx[24]), BufPtr(rec.buf_idx[25]), hasConvState,
          t.headOffset, t.headCount, t.totalHeads, t.seqLen, t.seqNum, isVarLen,
          numTokenBlocks, logicalWorker, logicalWorkers);
    }

    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_BETA_BWD) != 0U) {
      RunKda950BetaSigmoidBwdAiv(
          BufPtr(rec.buf_idx[16]), BufPtr(rec.buf_idx[17]), BufPtr(rec.buf_idx[18]),
          static_cast<uint64_t>(t.seqLen) * static_cast<uint64_t>(t.totalHeads),
          logicalWorker, logicalWorkers);
    }
    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE) != 0U) {
      const uint32_t normWorkers = static_cast<uint32_t>(rec.extra_u64[4]);
      RunKda950ReduceNormWeightGradAiv(
          BufPtr(rec.buf_idx[19]), BufPtr(rec.buf_idx[20]), normWorkers, logicalWorker);
    }
    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_STAGE12) != 0U) {
      GM_ADDR wsBase = BufPtr(rec.buf_idx[21]);
      if (wsBase != nullptr) {
        KDA::ChunkKdaBwdFinalizeTilingData ftil{};
        ftil.NV = static_cast<int64_t>(t.totalHeads);
        ftil.totalChunkNum = static_cast<int64_t>(rec.extra_u64[1]);
        ftil.gatePartialOffset = rec.extra_u64[2];
        ftil.dtBiasPartialOffset = rec.extra_u64[3];
        KDA::FinalizeStage12(wsBase + rec.extra_u64[0],
                             BufPtr(rec.buf_idx[22]), BufPtr(rec.buf_idx[23]), ftil,
                             static_cast<int64_t>(logicalWorker), static_cast<int64_t>(logicalWorkers));
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA4BwdPrepare(const Kda950SubtaskRecord &rec,
                                                            uint32_t logicalCore, uint32_t logicalCount) {
    KDA::ChunkKdaBwdPrepareTilingData tiling{};
    UnpackTiling(rec.tiling_bytes, tiling);
    const bool doTokenMajor = (rec.flags & KDA950_A4_FLAG_DO_TOKEN_MAJOR) != 0U;

#ifdef __DAV_CUBE__
    if (tiling.isVariable != 0U) {
      KDA::ChunkKdaBwdPrepareCube<KDA::NTD, false> cube;
      cube.Init(BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
                BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
                BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
                &tiling, doTokenMajor, static_cast<int64_t>(logicalCore), static_cast<int64_t>(logicalCount));
      cube.Process();
    } else {
      KDA::ChunkKdaBwdPrepareCube<KDA::BNSD, false> cube;
      cube.Init(BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
                BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
                BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
                &tiling, doTokenMajor, static_cast<int64_t>(logicalCore), static_cast<int64_t>(logicalCount));
      cube.Process();
    }
#else
    (void)doTokenMajor;
    AscendC::TPipe pipe;
    KDA::ChunkKdaBwdPrepareVector vec;
    vec.Init(BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
             BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
             &tiling, &pipe, static_cast<int64_t>(logicalCore), static_cast<int64_t>(logicalCount));
    vec.Process();
    pipe.Destroy();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA5BwdDhu(const Kda950SubtaskRecord &rec,
                                                        uint32_t logicalCore, uint32_t logicalCount) {
    if ((rec.flags & KDA950_A5_FLAG_FP32_PRODUCTS) != 0U) {
      RunA5Products<float>(rec, logicalCore, logicalCount);
    } else {
      RunA5Products<bfloat16_t>(rec, logicalCore, logicalCount);
    }
  }

  template <typename ProductT>
  __aicore__ __attribute__((noinline)) void RunA5Products(const Kda950SubtaskRecord &rec,
                                                         uint32_t logicalCore, uint32_t logicalCount) {
    GDN::ChunkGatedDeltaRuleBwdDhuTilingData tiling{};
    UnpackTiling(rec.tiling_bytes, tiling);
    GM_ADDR wsBase = BufPtr(rec.buf_idx[12]);
    GM_ADDR ws = wsBase != nullptr ? (wsBase + rec.extra_u64[0]) : nullptr;
    const bool doTokenMajor = (rec.flags & KDA950_A5_FLAG_DO_TOKEN_MAJOR) != 0U;
    const bool skipDh0Clear = (rec.flags & KDA950_A5_FLAG_SKIP_DH0_CLEAR) != 0U;

#ifdef __DAV_CUBE__
    (void)skipDh0Clear;
    GDN::ChunkGatedDeltaRuleBwdDhuCube<bfloat16_t, 128, ProductT> cube;
    cube.Init(BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
              BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[9]), BufPtr(rec.buf_idx[11]),
              BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]), ws, &tiling, doTokenMajor,
              static_cast<int64_t>(logicalCore), static_cast<int64_t>(logicalCount));
    cube.Process();
#else
    (void)doTokenMajor;
    AscendC::TPipe pipe;
    GDN::ChunkGatedDeltaRuleBwdDhuVector<bfloat16_t, float, 1, ProductT> vec;
    vec.Init(BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
             BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
             BufPtr(rec.buf_idx[9]), BufPtr(rec.buf_idx[10]), BufPtr(rec.buf_idx[11]),
             ws, &tiling, &pipe, static_cast<int64_t>(logicalCore),
             static_cast<int64_t>(logicalCount), skipDh0Clear,
             (rec.flags & KDA950_A5_FLAG_FP32_BOUNDARY) != 0U);
    vec.Process();
    pipe.Destroy();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA6BwdFinalize(const Kda950SubtaskRecord &rec,
                                                             uint32_t logicalCore, uint32_t logicalCount) {
    KDA::ChunkKdaBwdFinalizeTilingData tiling{};
    UnpackTiling(rec.tiling_bytes, tiling);
    GM_ADDR wsBase = BufPtr(rec.buf_idx[24]);
    GM_ADDR ws = wsBase != nullptr ? (wsBase + rec.extra_u64[0]) : nullptr;

#ifdef __DAV_CUBE__
    KDA::ChunkKdaBwdFinalizeCubeStage10 cube;
    cube.Init(BufPtr(rec.buf_idx[2]), BufPtr(rec.buf_idx[5]), BufPtr(rec.buf_idx[6]),
              BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]), BufPtr(rec.buf_idx[9]),
              BufPtr(rec.buf_idx[22]), BufPtr(rec.buf_idx[23]), ws, &tiling,
              static_cast<int64_t>(logicalCore), static_cast<int64_t>(logicalCount));
    cube.Process();
#else
    AscendC::TPipe pipe;
    KDA::ChunkKdaBwdFinalizeVectorStage12 vec;
    vec.Init(BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
             BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[7]),
             BufPtr(rec.buf_idx[8]), BufPtr(rec.buf_idx[10]), BufPtr(rec.buf_idx[11]),
             BufPtr(rec.buf_idx[12]), BufPtr(rec.buf_idx[13]), BufPtr(rec.buf_idx[14]),
             BufPtr(rec.buf_idx[15]), BufPtr(rec.buf_idx[16]), BufPtr(rec.buf_idx[17]),
             BufPtr(rec.buf_idx[18]), BufPtr(rec.buf_idx[19]), BufPtr(rec.buf_idx[20]),
             BufPtr(rec.buf_idx[21]), BufPtr(rec.buf_idx[22]), BufPtr(rec.buf_idx[23]),
             ws, &tiling, &pipe, static_cast<int64_t>(logicalCore),
             static_cast<int64_t>(logicalCount), (rec.flags & KDA950_A6_FLAG_EXTERNAL_STEP) != 0U);
    vec.Process();
    pipe.Destroy();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunZeroBufferAiv(const Kda950SubtaskRecord &rec,
                                                             uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    if (logicalWorkers == 0U || logicalWorker >= logicalWorkers) return;
    GM_ADDR base = BufPtr(rec.buf_idx[0]);
    if (base == nullptr) return;
    const uint64_t byteOffset = rec.extra_u64[0];
    const uint64_t totalU32 = rec.extra_u64[1] / sizeof(uint32_t);
    if (totalU32 == 0ULL) return;
    const uint64_t begin = (totalU32 * logicalWorker) / logicalWorkers;
    const uint64_t end = (totalU32 * (logicalWorker + 1U)) / logicalWorkers;
    if (end > begin) {
      constexpr uint32_t kZeroTileU32 = 2048U;  // 8 KiB UB tile (32B aligned)
      AscendC::TPipe pipe;
      AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuf;
      pipe.InitBuffer(zeroBuf, kZeroTileU32 * sizeof(uint32_t));
      AscendC::LocalTensor<uint32_t> ub = zeroBuf.Get<uint32_t>();
      AscendC::Duplicate<uint32_t>(ub, 0U, kZeroTileU32);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::GlobalTensor<uint32_t> gm;
      gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(base + byteOffset) + begin);
      uint64_t done = 0ULL;
      const uint64_t count = end - begin;
      while (done < count) {
        const uint32_t cur = static_cast<uint32_t>(
            (count - done) > kZeroTileU32 ? kZeroTileU32 : (count - done));
        AscendC::DataCopyExtParams ext{1U, static_cast<uint32_t>(cur * sizeof(uint32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(gm[done], ub, ext);
        done += cur;
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      pipe.Destroy();
    }
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunA6Stage12ReduceAiv(const Kda950SubtaskRecord &rec,
                                                                  uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    if (rec.flags == 0U) {
      KDA::ChunkKdaBwdFinalizeTilingData tiling{};
      UnpackTiling(rec.tiling_bytes, tiling);
      GM_ADDR wsBase = BufPtr(rec.buf_idx[0]);
      GM_ADDR ws = wsBase != nullptr ? (wsBase + rec.extra_u64[0]) : nullptr;
      KDA::FinalizeStage12(ws, BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]), tiling,
                           static_cast<int64_t>(logicalWorker), static_cast<int64_t>(logicalWorkers));
      AscendC::PipeBarrier<PIPE_ALL>();
      return;
    }
    // Fused deterministic post-conv reduction wave (split-token conv dw + beta sigmoid bwd + norm_w + Stage12).
    Kda950ShortConvTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const uint32_t numTokenBlocks = (t.reserved[0] > 1U) ? t.reserved[0] : 1U;
    const bool packCpParam = (rec.flags & KDA950_CONVBWD_FLAG_PACK_CP_PARAM) != 0U;
    __gm__ float *pSendBase = nullptr;
    __gm__ float *pSendDt = nullptr;
    __gm__ float *pSendNorm = nullptr;
    __gm__ float *pSendALog = nullptr;
    if (packCpParam) {
      GM_ADDR commSend = BufPtr(rec.buf_idx[12]);
      if (commSend != nullptr) {
        const Kda950CpCommLayout cl = ComputeKda950CpCommLayout(t.totalHeads);
        pSendBase = reinterpret_cast<__gm__ float *>(commSend + cl.sendParamOff);
        const uint32_t offDt = 3U * t.totalHeads * 512U;
        const uint32_t offNorm = offDt + t.totalHeads * 128U;
        const uint32_t offALog = offNorm + 128U;
        pSendDt = pSendBase + offDt;
        pSendNorm = pSendBase + offNorm;
        pSendALog = pSendBase + offALog;
      }
    }
    if (numTokenBlocks > 1U) {
      RunKda950ReduceConvWeightGradAiv(
          BufPtr(rec.buf_idx[0]),
          BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]), BufPtr(rec.buf_idx[3]),
          t.totalHeads, numTokenBlocks, logicalWorker, logicalWorkers, pSendBase);
    }
    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_BETA_BWD) != 0U) {
      RunKda950BetaSigmoidBwdAiv(
          BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]), BufPtr(rec.buf_idx[6]),
          static_cast<uint64_t>(t.seqLen) * static_cast<uint64_t>(t.totalHeads),
          logicalWorker, logicalWorkers);
    }
    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE) != 0U) {
      const uint32_t normWorkers = static_cast<uint32_t>(rec.extra_u64[4]);
      RunKda950ReduceNormWeightGradAiv(
          BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]), normWorkers, logicalWorker, pSendNorm);
    }
    if ((rec.flags & KDA950_CONVBWD_FLAG_FUSE_STAGE12) != 0U) {
      GM_ADDR wsBase = BufPtr(rec.buf_idx[9]);
      if (wsBase != nullptr) {
        KDA::ChunkKdaBwdFinalizeTilingData ftil{};
        ftil.NV = static_cast<int64_t>(t.totalHeads);
        ftil.totalChunkNum = static_cast<int64_t>(rec.extra_u64[1]);
        ftil.gatePartialOffset = rec.extra_u64[2];
        ftil.dtBiasPartialOffset = rec.extra_u64[3];
        GM_ADDR aLogDst = (pSendALog != nullptr) ? reinterpret_cast<GM_ADDR>(pSendALog) : BufPtr(rec.buf_idx[10]);
        GM_ADDR dtBiasDst = (pSendDt != nullptr) ? reinterpret_cast<GM_ADDR>(pSendDt) : BufPtr(rec.buf_idx[11]);
        KDA::FinalizeStage12(wsBase + rec.extra_u64[0],
                             aLogDst, dtBiasDst, ftil,
                             static_cast<int64_t>(logicalWorker), static_cast<int64_t>(logicalWorkers));
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunBf16GemmCube(const Kda950SubtaskRecord &rec,
                                                            uint32_t logicalCore, uint32_t logicalCount) {
#ifdef __DAV_CUBE__
    Kda950Bf16GemmTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    if (t.m == 0ULL || t.n == 0ULL || t.k == 0ULL || logicalCount == 0U) return;
    GM_ADDR a = BufPtr(rec.buf_idx[0]) + rec.extra_u64[0];
    GM_ADDR b = BufPtr(rec.buf_idx[1]) + rec.extra_u64[1];
    GM_ADDR c = BufPtr(rec.buf_idx[2]) + rec.extra_u64[2];
    const MulticoreBf16::Problem p{t.m, t.n, t.k, 0ULL, 0ULL, 0ULL};
    AscendC::AscendCUtils::SetOverflow(1);
    using ND = asc::te::nd_ext_layout_ptn;
    using DN = asc::te::dn_ext_layout_ptn;
    if (t.layout == KDA950_BF16_GEMM_NT) {
      MulticoreBf16::RunStandardGmm<ND, DN, bfloat16_t>(p, a, b, c, logicalCore, logicalCount, 0U);
    } else if (t.layout == KDA950_BF16_GEMM_NN) {
      // The B projection input gradient spans all 128 columns. Each Cube owns complete rows.
      MulticoreBf16::GmmTile tile{};
      if (rec.flags == KDA950_BF16_GEMM_TILE_M64_N128) {
        tile = MulticoreBf16::GmmTile{64, 128, 128, 2};
      } else if (rec.flags == KDA950_BF16_GEMM_TILE_M128_N128) {
        tile = MulticoreBf16::GmmTile{128, 128, 128, 2};
      }
      MulticoreBf16::RunStandardGmm<ND, ND, bfloat16_t>(p, a, b, c, logicalCore, logicalCount, 0U, tile);
    } else if (t.layout == KDA950_BF16_GEMM_TN) {
      if (t.outputBytes == 4U) {
        MulticoreBf16::RunStandardGmm<DN, ND, float>(p, a, b, c, logicalCore, logicalCount, 0U);
      } else {
        MulticoreBf16::RunStandardGmm<DN, ND, bfloat16_t>(p, a, b, c, logicalCore, logicalCount, 0U);
      }
    } else {
      AscendC::Trap();
    }
#else
    (void)rec;
    (void)logicalCore;
    (void)logicalCount;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpConvHaloFwd(const Kda950SubtaskRecord &rec,
                                                             uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool hasInPrefix = (rec.flags & KDA950_CP_FLAG_HAS_IN_PREFIX) != 0U;
    RunKda950CpConvHaloFwdAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
        t, hasInPrefix, logicalWorker, logicalWorkers);
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpConvHaloBwd(const Kda950SubtaskRecord &rec,
                                                             uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool hasInPrefix = (rec.flags & KDA950_CP_FLAG_HAS_IN_PREFIX) != 0U;
    const bool hasOutSuffix = (rec.flags & KDA950_CP_FLAG_HAS_OUT_SUFFIX) != 0U;
    RunKda950CpConvHaloBwdAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
        BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
        BufPtr(rec.buf_idx[9]),
        BufPtr(rec.buf_idx[10]), BufPtr(rec.buf_idx[11]), BufPtr(rec.buf_idx[12]),
        BufPtr(rec.buf_idx[13]), BufPtr(rec.buf_idx[14]),
        BufPtr(rec.buf_idx[22]), t, hasInPrefix, hasOutSuffix, logicalWorker, logicalWorkers);
    if (rec.buf_idx[15] != KDA950_INVALID_BUF) {
      float normEps;
      UnpackTiling(rec.tiling_bytes + sizeof(t), normEps);
      RunKda950ShortSuffixBetaAiv(
          BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]), BufPtr(rec.buf_idx[7]), BufPtr(rec.buf_idx[8]),
          BufPtr(rec.buf_idx[15]), BufPtr(rec.buf_idx[16]), BufPtr(rec.buf_idx[17]),
          BufPtr(rec.buf_idx[18]), BufPtr(rec.buf_idx[19]), BufPtr(rec.buf_idx[20]),
          BufPtr(rec.buf_idx[21]), t, normEps, logicalWorker, logicalWorkers);
    }
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpPreProcessFwd(const Kda950SubtaskRecord &rec,
                                                               uint32_t logicalCore, uint32_t logicalCount) {
    Kda950CpPreProcessFwdTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const uint32_t usedCores = (t.usedAicNum > 0U && t.usedAicNum <= logicalCount) ? t.usedAicNum : logicalCount;
    if (logicalCore >= usedCores || t.headCount == 0U || t.eos <= t.bos) {
      return;
    }

    GDN::PreProcessFwdKernelMergedTilingData til{};
    til.B = 1;
    til.Hk = static_cast<int64_t>(t.headCount);
    til.Hv = static_cast<int64_t>(t.headCount);
    til.hvPerHk = 1;
    til.T = static_cast<int64_t>(t.seqLen);
    til.K = 128;
    til.V = 128;
    til.chunkSize = 64;
    til.nSeq = 1;
    til.gateMode = GDN::PPFM_GATE_USE_GK;
    til.gateDtype = GDN::PPFM_DTYPE_FP32;
    til.isVariedLen = 1;
    til.usedAicNum = static_cast<int64_t>(usedCores);
    til.taskNum = static_cast<int64_t>(t.headCount);
    til.colSplit = (t.colSplit > 0U) ? static_cast<int64_t>(t.colSplit) : 1;
    til.hybridS = 0;
    til.hybridBase = 0;

    GDN::PpFwdCtx ctx{};
    ctx.k = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[0]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    ctx.w = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[1]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    ctx.u = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[2]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    ctx.g = nullptr;
    ctx.gk = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[3]), t.headOffset, t.seqLen, 128ULL, sizeof(float));
    ctx.v = ctx.u;
    ctx.cu = nullptr;
    GM_ADDR hmBase = BufPtr(rec.buf_idx[4]);
    ctx.bOnly = (rec.flags & KDA950_CP_FLAG_B_ONLY) != 0U;
    if (ctx.bOnly) hmBase += ComputeKda950CpCommLayout(t.totalHeads).sendBOff;
    ctx.hm = hmBase + static_cast<uint64_t>(t.headOffset) * 128ULL * (ctx.bOnly ? 128ULL : 256ULL) * sizeof(float);
    GM_ADDR wsBase = BufPtr(rec.buf_idx[5]);
    ctx.ws = (wsBase != nullptr) ? (wsBase + rec.extra_u64[0]) : nullptr;
    ctx.tiling = &til;
    ctx.logicalCore = static_cast<int64_t>(logicalCore);
    ctx.bosOverride = static_cast<int64_t>(t.bos);
    ctx.eosOverride = static_cast<int64_t>(t.eos);

#ifdef __DAV_CUBE__
    GDN::PpFwdCube cube(ctx);
    cube.Run();
#else
    GDN::PpFwdVector vec(ctx, (rec.flags & KDA950_FLAG_NATURAL_GK) != 0U);
    vec.Run();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpPreProcessBwd(const Kda950SubtaskRecord &rec,
                                                               uint32_t logicalCore, uint32_t logicalCount) {
    Kda950CpPreProcessBwdTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const uint32_t maxCores = (t.usedCoreNum > 0U && t.usedCoreNum <= logicalCount) ? t.usedCoreNum : logicalCount;
    if (t.headCount == 0U || t.eos <= t.bos || maxCores == 0U) {
      return;
    }

    const uint64_t aivPerBlock = 2ULL;
    const bool halfSplit = (t.halfSplit != 0U);
    const uint64_t blockDim = halfSplit
        ? ((t.headCount < maxCores) ? t.headCount : maxCores)
        : ((((t.headCount + 1U) / 2U) < maxCores) ? ((t.headCount + 1U) / 2U) : maxCores);
    if (logicalCore >= blockDim) {
      return;
    }
    const uint64_t groupHeads = (t.headCount + blockDim - 1ULL) / blockDim;
    constexpr uint64_t K = 128ULL;
    constexpr uint64_t V = 128ULL;
    constexpr uint64_t M = 64ULL;
    constexpr uint64_t WIN = 2ULL;
    constexpr uint64_t MZ = 1ULL;
    const uint64_t wg = blockDim * aivPerBlock;
    const uint64_t slotBytes = AlignUp512U64(M * (3ULL * K + 2ULL * V) * 2ULL + K * 4ULL);
    const uint64_t dhWsBytes = AlignUp512U64(wg * 2ULL * K * V * 4ULL);
    const uint64_t dhBfWsBytes = AlignUp512U64(wg * WIN * K * V * 2ULL);
    const uint64_t dvPreWsBytes = AlignUp512U64(wg * WIN * K * (V + MZ * K) * 4ULL);
    const uint64_t dvHatWsBytes = AlignUp512U64(wg * WIN * K * V * 4ULL);
    const uint64_t qtermWsBytes = 0ULL;
    const uint64_t wtermWsBytes = AlignUp512U64(wg * WIN * K * K * 2ULL);
    const uint64_t t1WsBytes = AlignUp512U64(wg * WIN * K * K * 4ULL);
    const uint64_t aOperWsBytes = AlignUp512U64(wg * WIN * (2ULL * M * K + K * K) * 2ULL);
    const uint64_t bOperWsBytes = AlignUp512U64(wg * WIN * (2ULL * M + MZ * K) * (V + MZ * K) * 2ULL);
    const uint64_t pcWsBytes = 0ULL;
    const uint64_t pWsBytes = AlignUp512U64(wg * 2ULL * K * K * 4ULL);
    const uint64_t pBfWsBytes = 0ULL;
    const uint64_t metaWsBytes = 512ULL;

    CP::PreProcessBwdKernelMergedTilingData til{};
    til.B = 1ULL;
    til.T = static_cast<uint64_t>(t.seqLen);
    til.Hk = static_cast<uint64_t>(t.headCount);
    til.Hv = static_cast<uint64_t>(t.headCount);
    til.K = K;
    til.V = V;
    til.chunkSize = M;
    til.chunkNum = (static_cast<uint64_t>(t.seqLen) + M - 1ULL) / M;
    til.seqNum = 1ULL;
    til.blockSize = 64ULL;
    til.tileV = 2ULL;
    til.tileK = 2ULL;
    til.tileNum = 4ULL;
    til.kGroupNum = 2ULL;
    til.bos = static_cast<uint64_t>(t.bos);
    til.eos = static_cast<uint64_t>(t.eos);
    til.isVarLen = 0ULL;
    til.isScale = 1ULL;
    til.useGateG = 0ULL;
    til.useGateGk = 1ULL;
    til.usedCoreNum = blockDim;
    til.blockDim = blockDim;
    til.splitMode = CP::PRE_PROCESS_BWD_KERNEL_MERGED_SPLIT_BY_HEAD;
    til.groupHeads = groupHeads;
    til.halfSplit = halfSplit ? 1ULL : 0ULL;
    til.mergeZp = MZ;
    til.bOnly = (rec.flags & KDA950_CP_FLAG_B_ONLY) != 0U;
    til.aivPerBlock = aivPerBlock;

    uint64_t off = 0ULL;
    til.metaWsOffset = off; off += metaWsBytes;
    til.slotWsOffset = off; off += wg * WIN * slotBytes;
    til.dhWsOffset = off; off += dhWsBytes;
    til.dhBfWsOffset = off; off += dhBfWsBytes;
    til.dvPreWsOffset = off; off += dvPreWsBytes;
    til.dvHatWsOffset = off; off += dvHatWsBytes;
    til.qtermWsOffset = off; off += qtermWsBytes;
    til.wtermWsOffset = off; off += wtermWsBytes;
    til.t1WsOffset = off; off += t1WsBytes;
    til.aOperWsOffset = off; off += aOperWsBytes;
    til.bOperWsOffset = off; off += bOperWsBytes;
    til.pcWsOffset = off; off += pcWsBytes;
    til.pWsOffset = off; off += pWsBytes;
    til.pBfWsOffset = off; off += pBfWsBytes;
    til.slotNum = WIN;
    til.slotBytes = slotBytes;
    til.dhWsBytes = dhWsBytes;
    til.dhBfWsBytes = dhBfWsBytes;
    til.dvPreWsBytes = dvPreWsBytes;
    til.dvHatWsBytes = dvHatWsBytes;
    til.qtermWsBytes = qtermWsBytes;
    til.wtermWsBytes = wtermWsBytes;
    til.t1WsBytes = t1WsBytes;
    til.aOperWsBytes = aOperWsBytes;
    til.bOperWsBytes = bOperWsBytes;
    til.pcWsBytes = pcWsBytes;
    til.pWsBytes = pWsBytes;
    til.pBfWsBytes = pBfWsBytes;
    til.metaWsBytes = metaWsBytes;
    til.totalWsBytes = off;
    til.scale = t.scale;

    GM_ADDR qPtr = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[0]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    GM_ADDR kPtr = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[1]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    GM_ADDR wPtr = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[2]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    const bool doTokenMajor = (rec.flags & KDA950_CP_FLAG_DO_TOKEN_MAJOR) != 0U;
    GM_ADDR doPtr = doTokenMajor
        ? BufPtr(rec.buf_idx[3])
        : OffsetHeadMajorPtr(BufPtr(rec.buf_idx[3]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    GM_ADDR dvPtr = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[4]), t.headOffset, t.seqLen, 128ULL, sizeof(bfloat16_t));
    GM_ADDR gkPtr = OffsetHeadMajorPtr(BufPtr(rec.buf_idx[5]), t.headOffset, t.seqLen, 128ULL, sizeof(float));
    GM_ADDR dhmBase = BufPtr(rec.buf_idx[6]);
    if (til.bOnly) dhmBase += ComputeKda950CpCommLayout(t.totalHeads).sendBOff;
    GM_ADDR dhmPtr = dhmBase + static_cast<uint64_t>(t.headOffset) * 128ULL *
        (til.bOnly ? 128ULL : 256ULL) * sizeof(float);
    GM_ADDR wsBase = BufPtr(rec.buf_idx[7]);
    GM_ADDR wsPtr = (wsBase != nullptr) ? (wsBase + rec.extra_u64[0]) : nullptr;

#ifdef __DAV_CUBE__
    CP::PreProcessBwdKernelMergedCube<bfloat16_t> cube;
    cube.Init(qPtr, kPtr, wPtr, doPtr, dvPtr, nullptr, dhmPtr, wsPtr, til, static_cast<int32_t>(logicalCore));
    cube.Process();
#else
    AscendC::TPipe pipe;
    CP::PreProcessBwdKernelMergedVector<bfloat16_t, float> vec;
    vec.Init(qPtr, kPtr, wPtr, doPtr, dvPtr, nullptr, gkPtr, nullptr, dhmPtr, wsPtr, til,
             static_cast<int32_t>(logicalCore), doTokenMajor, t.headOffset, t.totalHeads, rec.extra_u64[1] != 0ULL,
             (rec.flags & KDA950_FLAG_NATURAL_GK) != 0U);
    vec.InitBuffer(&pipe);
    vec.Process();
    pipe.Destroy();
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpUnpackSummary(const Kda950SubtaskRecord &rec,
                                                               uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool isBwd = (rec.flags & KDA950_CP_FLAG_IS_BWD) != 0U;
    const bool hasInPrefix = (rec.flags & KDA950_CP_FLAG_HAS_IN_PREFIX) != 0U;
    const bool hasOutSuffix = (rec.flags & KDA950_CP_FLAG_HAS_OUT_SUFFIX) != 0U;
    const bool hasActive = isBwd ? hasInPrefix : hasOutSuffix;
    const bool zeroTrans = (rec.flags & KDA950_CP_FLAG_ZERO_TRANS) != 0U;
    if ((rec.flags & KDA950_CP_RESERVED_FLAGS) != 0U) {
      AscendC::Trap();
      return;
    }
    RunKda950CpUnpackSummaryAiv(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]),
        t, hasActive, zeroTrans, logicalWorker, logicalWorkers);
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpScanPutWaitOrParam(const Kda950SubtaskRecord &rec,
                                                                    uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    if ((rec.flags & KDA950_CP_FLAG_PARAM_DIRECT_AG) != 0U) {
      RunKda950CpDirectParamAllGatherAiv(
          BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]), t, logicalWorker, logicalWorkers);
      return;
    }
    if ((rec.flags & KDA950_CP_FLAG_PARAM_DIRECT_SUM) != 0U) {
      RunKda950CpDirectParamSumUnpackAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
          BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
          BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]),
          t, logicalWorker, logicalWorkers);
      return;
    }
    if ((rec.flags & KDA950_CP_FLAG_PARAM_DIRECT_ACK) != 0U) {
      RunKda950CpDirectParamAckAiv(BufPtr(rec.buf_idx[7]), t, logicalWorker);
      return;
    }
    if ((rec.flags & (KDA950_CP_FLAG_PARAM_PACK | KDA950_CP_FLAG_PARAM_REDUCE |
                      KDA950_CP_FLAG_PARAM_UNPACK | KDA950_CP_FLAG_PARAM_FUSED)) != 0U) {
      RunKda950CpParamAllReduceAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
          BufPtr(rec.buf_idx[3]), BufPtr(rec.buf_idx[4]), BufPtr(rec.buf_idx[5]),
          BufPtr(rec.buf_idx[6]), BufPtr(rec.buf_idx[7]),
          t, rec.flags, logicalWorker, logicalWorkers);
      return;
    }
    const bool isBwd = (rec.flags & KDA950_CP_FLAG_IS_BWD) != 0U;
    const bool isFinalShift = (rec.flags & KDA950_CP_FLAG_FINAL_SHIFT) != 0U;
    const bool hasInPrefix = (rec.flags & KDA950_CP_FLAG_HAS_IN_PREFIX) != 0U;
    const bool hasOutSuffix = (rec.flags & KDA950_CP_FLAG_HAS_OUT_SUFFIX) != 0U;
    const uint32_t peerBase = static_cast<uint32_t>(rec.extra_u64[1]);
    if ((rec.flags & KDA950_CP_FLAG_STATE_READY) != 0U) {
      RunKda950CpStateReadyAiv(BufPtr(rec.buf_idx[1]), t, peerBase, isBwd,
                               (rec.flags & KDA950_CP_FLAG_DIRECT_AG) != 0U, logicalWorker, logicalWorkers);
      return;
    }
    if ((rec.flags & KDA950_CP_FLAG_DIRECT_AG) != 0U) {
      RunKda950CpDirectAllGatherAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), t, peerBase, isBwd, logicalWorker, logicalWorkers);
      return;
    }
    if ((rec.flags & KDA950_CP_FLAG_SHIFT_MAT) != 0U) {
      RunKda950CpShiftMaterializeAiv(
          BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]), BufPtr(rec.buf_idx[3]),
          t, isBwd, hasInPrefix, hasOutSuffix, logicalWorker, logicalWorkers);
      return;
    }
    if ((rec.flags & KDA950_CP_FLAG_UDMA_SCAN) != 0U) {
      RunKda950CpUdmaScanPutWaitAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]),
          t, peerBase, isBwd, isFinalShift, logicalWorker, logicalWorkers);
      return;
    }
    AscendC::Trap();
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpScanGemmCube(const Kda950SubtaskRecord &rec,
                                                              uint32_t logicalCore, uint32_t logicalCount) {
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool isBwd = (rec.flags & KDA950_CP_FLAG_IS_BWD) != 0U;
    if ((rec.flags & KDA950_CP_FLAG_DIRECT_MERGE) != 0U) {
      const bool hasInPrefix = (rec.flags & KDA950_CP_FLAG_HAS_IN_PREFIX) != 0U;
      const bool hasOutSuffix = (rec.flags & KDA950_CP_FLAG_HAS_OUT_SUFFIX) != 0U;
      const bool hasActiveOut = isBwd ? hasOutSuffix : hasInPrefix;
      GM_ADDR wsBase = BufPtr(rec.buf_idx[1]);
      GM_ADDR ws = (wsBase != nullptr) ? (wsBase + rec.extra_u64[0]) : nullptr;
      RunKda950CpDirectMergeMix(
          BufPtr(rec.buf_idx[0]), ws, BufPtr(rec.buf_idx[2]), BufPtr(rec.buf_idx[3]),
          t, isBwd, hasActiveOut, logicalCore, logicalCount);
      return;
    }
#ifdef __DAV_CUBE__
    RunKda950CpScanGemmCube(
        BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
        t, isBwd, logicalCore, logicalCount);
#else
    (void)logicalCore;
    (void)logicalCount;
#endif
  }

  __aicore__ __attribute__((noinline)) void RunCpScanAccum(const Kda950SubtaskRecord &rec,
                                                           uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef __DAV_CUBE__
    Kda950CpShmemTiling t{};
    UnpackTiling(rec.tiling_bytes, t);
    const bool isBwd = (rec.flags & KDA950_CP_FLAG_IS_BWD) != 0U;
    if ((rec.flags & KDA950_CP_FLAG_UDMA_SCAN) != 0U) {
      RunKda950CpUdmaScanAccumAiv(
          BufPtr(rec.buf_idx[0]), BufPtr(rec.buf_idx[1]), BufPtr(rec.buf_idx[2]),
          t, isBwd, logicalWorker, logicalWorkers);
      return;
    }
    AscendC::Trap();
#else
    (void)rec;
    (void)logicalWorker;
    (void)logicalWorkers;
#endif
  }

  uint32_t buffer_count_ = 0U;
};

}  // namespace
#endif  // __NPU_ARCH__ == 3510

template <int8_t KDA_MIX>
__global__ __aicore__ void hyper_mega_kda950(
    GM_ADDR buffers, GM_ADDR runtime, GM_ADDR events, GM_ADDR diagnostic,
    GM_ADDR launch_metadata, GM_ADDR buffers_ref, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  (void)buffers_ref;
  (void)workspace;
  (void)tiling;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
  // Runtime, dynamic tensor lists and document offsets can be rebound at the same
  // addresses between launches. Refresh once before the first scalar GM load.
  AscendC::GlobalTensor<uint8_t> cache;
  AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                    AscendC::DcciDst::CACHELINE_OUT>(cache);
  auto *launch = reinterpret_cast<__gm__ MulticoreKda950::Kda950LaunchDescriptor *>(launch_metadata);
  if (launch == nullptr || launch->magic != MulticoreKda950::KDA950_LAUNCH_MAGIC ||
      launch->version != MulticoreKda950::KDA950_LAUNCH_VERSION ||
      launch->buffer_count == 0U || launch->buffer_count > MulticoreKda950::KDA950_BUFFER_LIMIT) {
    AscendC::Trap();
    return;
  }
  auto *words = reinterpret_cast<__gm__ uint64_t *>(buffers);
  const uint64_t offset = words[0];
  if (!MulticoreKda950::IsKda950ByteListHeaderValid(offset, launch->buffer_count)) {
    AscendC::Trap();
    return;
  }
  auto *pointers = words + offset / sizeof(uint64_t);
  GM_ADDR io[Kda950Worker::TILING_IDX + 1U] = {};
  for (uint32_t i = 0; i < launch->buffer_count; ++i) {
    if (!MulticoreKda950::IsKda950ByteVectorShapeValid(words[1U + 2U * i], words[2U + 2U * i],
                                                       launch->buffer_bytes[i])) {
      AscendC::Trap();
      return;
    }
    io[i] = reinterpret_cast<GM_ADDR>(pointers[i]);
  }
  io[Kda950Worker::RUNTIME_IDX] = runtime;
  io[Kda950Worker::EVENT_IDX] = events;
  io[Kda950Worker::DIAGNOSTIC_IDX] = diagnostic;
  io[Kda950Worker::TILING_IDX] = launch_metadata;

  Kda950Worker worker;
  worker.SetBufferCount(launch->buffer_count);
  worker.Init(AscendC::GetBlockIdx(), reinterpret_cast<__gm__ uint8_t *>(runtime), io);
  worker.Process();
#else
  (void)buffers;
  (void)runtime;
  (void)events;
  (void)diagnostic;
  (void)launch_metadata;
#endif
}

/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "arch22/flashserve_kda/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "arch22/flashserve_kda/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"
#include "arch22/flashserve_kda/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#include "common/mega_kda/kda_fs_tiling.h"
#include "runtime/worker_kernel.h"

namespace {

using namespace MulticoreRuntime;
using namespace MulticoreKdaFs;

constexpr uint32_t IDX_Q = 0U;
constexpr uint32_t IDX_K = 1U;
constexpr uint32_t IDX_V = 2U;
constexpr uint32_t IDX_G = 3U;
constexpr uint32_t IDX_BETA = 4U;
constexpr uint32_t IDX_ALOG = 5U;
constexpr uint32_t IDX_DTBIAS = 6U;
constexpr uint32_t IDX_CUSEQLENS = 7U;
constexpr uint32_t IDX_CHUNKIDX = 8U;
constexpr uint32_t IDX_H = 9U;
constexpr uint32_t IDX_VNEW = 10U;
constexpr uint32_t IDX_GK = 11U;
constexpr uint32_t IDX_AQK = 12U;
constexpr uint32_t IDX_AKK = 13U;
constexpr uint32_t IDX_W = 14U;
constexpr uint32_t IDX_U = 15U;
constexpr uint32_t IDX_QG = 16U;
constexpr uint32_t IDX_KG = 17U;
constexpr uint32_t IDX_QGSCALED = 18U;
constexpr uint32_t IDX_AIV_IN = 19U;
constexpr uint32_t IDX_AIV_OUT = 20U;
constexpr uint32_t IDX_KDA_TILING = 21U;
constexpr uint32_t IDX_RUNTIME_CFG = 22U;
constexpr uint32_t IDX_EVENTS = 23U;
constexpr uint32_t IDX_DIAG = 24U;
constexpr uint32_t IDX_ATTN_OUT = 25U;
constexpr uint32_t IDX_WORKSPACE = 26U;
constexpr uint32_t IDX_TILING = 27U;

__aicore__ inline void LoadSubtaskRecord(GM_ADDR table, uint32_t byteOffset, KdaFsSubtaskRecord &rec) {
  auto base = reinterpret_cast<__gm__ uint32_t *>(table + byteOffset);
  AscendC::GlobalTensor<uint32_t> gt;
  gt.SetGlobalBuffer(base, sizeof(KdaFsSubtaskRecord) / sizeof(uint32_t));
  AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(gt[0]);
  AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(gt[16]);
  auto *dst = reinterpret_cast<uint32_t *>(&rec);
  for (uint32_t i = 0; i < sizeof(KdaFsSubtaskRecord) / sizeof(uint32_t); ++i) {
    dst[i] = gt.GetValue(i);
  }
}

__aicore__ inline void RunSimAivLoad(GM_ADDR inAddr, GM_ADDR outAddr, uint32_t totalElems,
                                     uint32_t logicalWorker, uint32_t logicalWorkers) {
#ifndef HMC_RUNTIME_CUBE
  if (logicalWorkers == 0U || logicalWorker >= logicalWorkers || totalElems == 0U) return;
  constexpr uint32_t TILE = 1024U;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bufIn, bufOut;
  pipe.InitBuffer(bufIn, TILE * sizeof(float));
  pipe.InitBuffer(bufOut, TILE * sizeof(float));
  auto xLocal = bufIn.Get<float>();
  auto yLocal = bufOut.Get<float>();
  AscendC::GlobalTensor<float> xGm, yGm;
  xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inAddr), totalElems);
  yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), totalElems);

  const uint32_t numTiles = (totalElems + TILE - 1U) / TILE;
  for (uint32_t tile = logicalWorker; tile < numTiles; tile += logicalWorkers) {
    const uint32_t off = tile * TILE;
    const uint32_t cnt = (totalElems - off < TILE) ? (totalElems - off) : TILE;
    const uint32_t alignedCnt = (cnt + 7U) & ~7U;
    AscendC::DataCopy(xLocal, xGm[off], alignedCnt);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Muls(yLocal, xLocal, 2.0f, alignedCnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(yLocal, yLocal, 1.0f, alignedCnt);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(yGm[off], yLocal, alignedCnt);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
#else
  (void)inAddr;
  (void)outAddr;
  (void)totalElems;
  (void)logicalWorker;
  (void)logicalWorkers;
#endif
}

class KdaFsCoreWorker : public KernelWorkerBase<KdaFsCoreWorker, VectorWorkerPolicy::ALL,
                                                RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                                LocalInvocationProtocol, TaskDescriptorPolicy::FULL> {
 public:
  using Tiling = HyperMegaKdaFsCoreTilingData;
  static constexpr uint32_t TILING_IDX = IDX_TILING;
  static constexpr uint32_t EVENT_IDX = IDX_EVENTS;
  static constexpr uint32_t DIAGNOSTIC_IDX = IDX_DIAG;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = offsetof(Tiling, scheduleBytes);

  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    GM_ADDR *io = this->input_list;
    KdaFsSubtaskRecord rec{};
    LoadSubtaskRecord(io[IDX_KDA_TILING], task.tiling_data_offset, rec);
    const uint32_t logicalCore = task.extra_value_0;
    const uint32_t logicalCount = task.extra_value_1;

    switch (task.task_type) {
      case TaskType::TASK_KDA_FS_FWD_PREPARE: {
        const uint64_t headTokenOff128Bf16 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 128ULL * sizeof(bfloat16_t);
        const uint64_t headTokenOff128Fp32 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 128ULL * sizeof(float);
        const uint64_t headTokenOff64Bf16 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 64ULL * sizeof(bfloat16_t);
        const uint64_t headTokenOff1Bf16 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * sizeof(bfloat16_t);
        const uint64_t aLogOff = static_cast<uint64_t>(rec.headOffset) * sizeof(float);
        const uint64_t dtBiasOff = static_cast<uint64_t>(rec.headOffset) * 128ULL * sizeof(float);

        KdaPrepare::PrepareKernelArgs args{};
        args.q = io[IDX_Q] + headTokenOff128Bf16;
        args.k = io[IDX_K] + headTokenOff128Bf16;
        args.v = io[IDX_V] + headTokenOff128Bf16;
        args.rawGate = io[IDX_G] + headTokenOff128Bf16;
        args.beta = io[IDX_BETA] + headTokenOff1Bf16;
        args.aLog = io[IDX_ALOG] + aLogOff;
        args.dtBias = rec.hasDtBias ? (io[IDX_DTBIAS] + dtBiasOff) : nullptr;
        args.cuSeqlens = rec.isVarLen ? io[IDX_CUSEQLENS] : nullptr;
        args.chunkIndices = rec.isVarLen ? io[IDX_CHUNKIDX] : nullptr;

        args.gk = io[IDX_GK] + headTokenOff128Fp32;
        args.aqk = io[IDX_AQK] + headTokenOff64Bf16;
        args.akk = io[IDX_AKK] + headTokenOff64Bf16;
        args.w = io[IDX_W] + headTokenOff128Bf16;
        args.u = io[IDX_U] + headTokenOff128Bf16;
        args.qg = io[IDX_QG] + headTokenOff128Bf16;
        args.kg = io[IDX_KG] + headTokenOff128Bf16;
        args.qgScaled = io[IDX_QGSCALED] + headTokenOff128Bf16;
        args.qHat = nullptr;
        args.kHat = nullptr;
        args.qRstd = nullptr;
        args.kRstd = nullptr;
        args.betaEff = nullptr;
        args.workspace = io[IDX_WORKSPACE] + rec.workspaceByteOffset;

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
        args.tiling.inputSequenceMajor = false;  // head-major BNSD/NTD
        args.tiling.hasDtBias = (rec.hasDtBias != 0U);
        args.tiling.normMode = 0U;               // NORM_IDENTITY (external L2Norm)
        args.tiling.betaMode = 0U;               // BETA_RAW
        args.tiling.gateMode = 2U;               // GATE_SAFE_SIGMOID
        args.tiling.outputMode = rec.outputMode; // 1=Recompute, 2=Save
        args.tiling.pipelineVariant = 0U;
        args.tiling.useExp2 = (rec.useExp2 != 0U);
        args.logicalCoreId = logicalCore;

        KdaPrepare::Arch22::Run<0U, 2U, bfloat16_t, bfloat16_t>(args);
        break;
      }
      case TaskType::TASK_KDA_FS_FWD_FINALIZE: {
        const uint64_t headTokenOff128Bf16 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 128ULL * sizeof(bfloat16_t);
        const uint64_t headTokenOff64Bf16 =
            static_cast<uint64_t>(rec.headOffset) * rec.seqLen * 64ULL * sizeof(bfloat16_t);

        KdaFinalize::FinalizeArgs args{};
        args.qgScaled = io[IDX_QGSCALED] + headTokenOff128Bf16;
        args.aqk = io[IDX_AQK] + headTokenOff64Bf16;
        args.vNew = io[IDX_VNEW] + headTokenOff128Bf16;
        args.h = io[IDX_H];  // unshifted base; sliced via stateHeadOffset/stateHeadStride
        args.cuSeqlens = rec.isVarLen ? io[IDX_CUSEQLENS] : nullptr;
        args.chunkIndices = rec.isVarLen ? io[IDX_CHUNKIDX] : nullptr;
        args.attnOut = io[IDX_ATTN_OUT] + headTokenOff128Bf16;

        args.tiling.batch = rec.batch;
        args.tiling.seqNum = rec.seqNum;
        args.tiling.seqLen = rec.seqLen;
        args.tiling.valueHeadNum = rec.headCount;
        args.tiling.totalChunks = rec.totalChunks;
        args.tiling.usedCoreNum = logicalCount;
        args.tiling.headsPerPartition = 1U;
        args.tiling.isVarLen = (rec.isVarLen != 0U);
        args.tiling.outputSequenceMajor = false;  // head-major BNSD/NTD
        args.tiling.stateVFirst = false;
        args.logicalCoreId = logicalCore;
        args.stateHeadOffset = rec.headOffset;
        args.stateHeadStride = rec.totalHeads;

        KdaFinalize::DispatchFinalize<false>(args);
        break;
      }
      case TaskType::TASK_KDA_CONV: {
        RunSimAivLoad(io[IDX_AIV_IN], io[IDX_AIV_OUT], rec.aivElems, logicalCore, logicalCount);
        break;
      }
      default:
        AscendC::Trap();
        break;
    }
  }
};

}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda_fs_core(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR h, GM_ADDR v_new, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR qg_scaled,
    GM_ADDR aiv_in, GM_ADDR aiv_out, GM_ADDR kda_tiling_table,
    GM_ADDR runtime_config, GM_ADDR all_event_counters, GM_ADDR diagnostic_buffer,
    GM_ADDR attn_out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
  if (userWorkspace == nullptr || runtime_config == nullptr || all_event_counters == nullptr) {
    return;
  }
  GM_ADDR io[28] = {
      q, k, v, g, beta, a_log, dt_bias, cu_seqlens, chunk_indices,
      h, v_new, gk, aqk, akk, w, u, qg, kg, qg_scaled,
      aiv_in, aiv_out, kda_tiling_table, runtime_config, all_event_counters, diagnostic_buffer,
      attn_out, userWorkspace, tiling};
  KdaFsCoreWorker worker;
  worker.Init(GetBlockIdx(), reinterpret_cast<__gm__ uint8_t *>(runtime_config), io);
  worker.Process();
}

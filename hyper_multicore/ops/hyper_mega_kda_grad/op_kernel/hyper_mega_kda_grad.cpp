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

#include "kernel_operator.h"
#include "kda_bwd_fast.h"

#include "runtime/worker_kernel.h"

namespace {
using namespace MulticoreRuntime;
using namespace AscendC;

class KdaWorker : public KernelWorkerBase<KdaWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                           LocalInvocationProtocol, false, TaskDescriptorPolicy::PHASE_ONLY> {
 public:
  using Tiling = HyperMegaKdaGradTilingData;
  static constexpr uint32_t TILING_IDX = 29;
  static constexpr uint32_t EVENT_IDX = 31;
  static constexpr uint32_t DIAGNOSTIC_IDX = 30;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = offsetof(Tiling, scheduleBytes);
  int32_t gen = 1;
  const Tiling *t = nullptr;
  __aicore__ inline void RunNormGrad(uint32_t id, GM_ADDR *io) {
    using namespace MulticoreKdaBwd;
    const uint32_t cp = t->cpSize;
    const uint32_t rank = t->cpRank;
    GM_ADDR ev = io[B_EVENT];
    if ASCEND_IS_AIV {
      if (cp > 1U) {
        BwdShmemAdvanceOrInitBarrier(id, ev, t->eventCounterBytes, cp, rank);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        gen = BwdReadReadyGen(id, ev, t->eventCounterBytes, cp);
      }

      RunPhaseB0RmsNormBwd(id, io, t);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
    if ASCEND_IS_AIC {
      if (cp > 1U) {
        SyncAll();
      }
      SyncAll();
    }
  }

  __aicore__ inline void RunRecompute(uint32_t id, GM_ADDR *io) {
    using namespace MulticoreKdaBwd;
    if ASCEND_IS_AIV {
      RunPhaseB05RecomputeAiv(id, io, t);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      CrossCoreSetFlag<0x2, PIPE_MTE3>(6U);
    }
    if ASCEND_IS_AIC {
      RunPhaseB05RecomputeAic(id, io, t);
      SyncAll();
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(6U);
    }
  }

  __aicore__ inline void RunStateVector(uint32_t id, GM_ADDR *io, uint32_t stripes, bool checkZero, bool prefixWaves) {
    using namespace MulticoreKdaBwd;
    const uint32_t cp = t->cpSize;
    const uint32_t H = t->numHeads;
    const bool isPrefix = (t->cpMode == 2U);
    const uint32_t rank = t->cpRank;
    if (cp == 1U) {
      RunPhaseB1BwdHAiv(id, io, t, false, false, false);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    } else if (prefixWaves) {
      RunBwdPrefixWavesAiv(id, gen, io, t);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    } else {
      if (rank + 1U == cp) {
        RunPhaseB1BwdHAiv(id, io, t, false, true, false, false, H, false);
      } else if (rank > 0U) {
        RunPhaseB1BwdHAiv(id, io, t, false, true, true, false, H, false);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
      GM_ADDR initialState = nullptr;
      if (!isPrefix) {
        RunGradAllGatherB1Aiv(id, gen, io, t, stripes, checkZero, &initialState);
      } else {
        RunGradPrefixFallbackB1Aiv(id, gen, io, t, stripes);
      }
      if (rank + 1U < cp) {
        RunPhaseB1BwdHAiv(id, io, t, true, false, false, false, H, false, initialState);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
  }

  __aicore__ inline void RunStateGrad(uint32_t id, GM_ADDR *io) {
    using namespace MulticoreKdaBwd;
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
    if ASCEND_IS_AIV { RunStateVector(id, io, stripes, checkZero, prefixWaves); }
    if ASCEND_IS_AIC {
      if (cp == 1U) {
        RunPhaseB1BwdHAic(id, io, t, false);
        SyncAll();
      } else if (prefixWaves) {
        RunBwdPrefixWavesAic(id, io, t);
        SyncAll();
      } else {
        RunGradCpFallbackB1Aic(id, io, t, isPrefix, checkZero);
      }
      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<0x2, PIPE_FIX>(7U);
    }
  }

  __aicore__ inline void RunWyGrad(uint32_t id, GM_ADDR *io) {
    using namespace MulticoreKdaBwd;
    if ASCEND_IS_AIV {
      CrossCoreWaitFlag<0x2, PIPE_MTE2>(7U);
      PipeBarrier<PIPE_ALL>();
      RunPhaseB2Aiv(id, io, t);
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
    if ASCEND_IS_AIC {
      RunPhaseB2Aic(id, io, t);
      SyncAll();
    }
  }

  __aicore__ inline void RunConvGrad(uint32_t id, GM_ADDR *io) {
    using namespace MulticoreKdaBwd;
    const uint32_t cp = t->cpSize;
    const uint32_t rank = t->cpRank;
    GM_ADDR ev = io[B_EVENT];
    if ASCEND_IS_AIV {
      RunPhaseB3ConvBwdAndReduce(id, gen, io, t);
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      if (cp > 1U) {
        BwdShmemGenBarrier(id, ev, t->eventCounterBytes, cp, rank, true);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
    }
    if ASCEND_IS_AIC {
      SyncAll();
      if (cp > 1U) {
        SyncAll();
      }
      SyncAll();
      SyncAll();
      if (cp > 1U) {
        SyncAll();
      }
    }
  }

  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    GM_ADDR *io = this->input_list;
    const uint32_t id = task.task_index;
    if (id != this->worker_id_) AscendC::Trap();
    switch (task.task_type) {
      case TaskType::TASK_KDA_NORM_GRAD:
        RunNormGrad(id, io);
        break;
      case TaskType::TASK_KDA_RECOMPUTE:
        RunRecompute(id, io);
        break;
      case TaskType::TASK_KDA_STATE_GRAD:
        RunStateGrad(id, io);
        break;
      case TaskType::TASK_KDA_WY_GRAD:
        RunWyGrad(id, io);
        break;
      case TaskType::TASK_KDA_CONV_GRAD:
        RunConvGrad(id, io);
        break;
      default:
        AscendC::Trap();
    }
  }
};
}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda_grad(
    GM_ADDR d_o_normed, GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in,
    GM_ADDR g_in, GM_ADDR beta_in, GM_ADDR g_out,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR bwd_cache, GM_ADDR comm_send_buf, GM_ADDR comm_recv_buf,
    GM_ADDR all_event_counters, GM_ADDR varlen_meta, GM_ADDR runtime_config, GM_ADDR diagnostic_buffer, GM_ADDR local_events,
    GM_ADDR d_q_in, GM_ADDR d_k_in, GM_ADDR d_v_in,
    GM_ADDR d_g_in, GM_ADDR d_beta_in, GM_ADDR d_g_out,
    GM_ADDR d_w_conv, GM_ADDR d_a_log, GM_ADDR d_dt_bias, GM_ADDR d_o_norm_weight,
    GM_ADDR workspace, GM_ADDR tiling) {
  using namespace AscendC;  // NOLINT(build/namespaces)
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = GetUserWorkspace(workspace);
  GM_ADDR bindings[] = {
      d_o_normed, q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
      bwd_cache, comm_send_buf, comm_recv_buf, all_event_counters, varlen_meta,
      d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
      d_w_conv, d_a_log, d_dt_bias, d_o_norm_weight,
      userWorkspace, tiling, diagnostic_buffer, local_events};
  if (MulticoreRuntime::getNumWorkers(runtime_config) != 2U * tilingData.numCubeCores) AscendC::Trap();
  KdaWorker worker;
  worker.t = &tilingData;
  worker.Init(GetBlockIdx(), runtime_config, bindings);
  worker.Process();
}

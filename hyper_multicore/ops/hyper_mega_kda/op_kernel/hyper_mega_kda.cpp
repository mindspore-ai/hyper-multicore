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
#include "lib/matmul_intf.h"
#include "kda_cp1_fast.h"
#include "kda_gate_projection.h"

#include "runtime/worker_kernel.h"

namespace {
using namespace MulticoreRuntime;
using namespace AscendC;

class KdaWorker : public KernelWorkerBase<KdaWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::GRAPH_OWNED,
                                           LocalInvocationProtocol, TaskDescriptorPolicy::FULL> {
 public:
  using Tiling = HyperMegaKdaLaunchTilingData;
  static constexpr uint32_t TILING_IDX = 21;
  static constexpr uint32_t EVENT_IDX = 22;
  static constexpr uint32_t DIAGNOSTIC_IDX = 16;
  static constexpr uint32_t RUNTIME_BOUNDS_OFFSET = offsetof(Tiling, scheduleBytes);
  int32_t gen = 0;
  const Tiling *t = nullptr;
  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    GM_ADDR *io = this->input_list;
    const uint32_t id = task.task_index;
    if (id != this->worker_id_ || task.num_inputs || task.num_outputs ||
        (!this->explicit_queues_ &&
         (task.dependent_event != EVENT_INVALID_ID || task.trigger_event != EVENT_INVALID_ID))) AscendC::Trap();
    using namespace MulticoreKda;
    const bool stateful = t->cpMode >= 8U && t->cpMode < 16U;
    const uint32_t flags = stateful ? t->cpMode - 8U : 0U;
    const uint32_t checkpoint = stateful ? t->cpRank : 0xFFFFFFFFU;
    const bool saveFinal = (flags & 4U) != 0U;
    switch (task.task_type) {
      case TaskType::TASK_KDA_GATES:
        RunGateProjection(id, io, t);
        break;
      case TaskType::TASK_KDA_CONV:
        if ASCEND_IS_AIV { RunCp1ShortConv(id, io, t, (flags & 2U) != 0U || (t->cpSize > 1U && t->cpRank > 0U)); }
        break;
      case TaskType::TASK_KDA_PREPARE: {
        const uint32_t stage = this->explicit_queues_ ? task.extra_value_1 : 0U;
        const uint32_t pair = this->explicit_queues_ ? task.extra_value_0 : 0U;
        uint32_t core = id;
        if ASCEND_IS_AIV { core = id >> 1U; }
        if (this->explicit_queues_) {
          if (stage < 1U || stage > 2U || t->numCubeCores != 24U ||
              (t->numHeads != 32U && t->numHeads != 96U) || pair >= t->numHeads / 2U) AscendC::Trap();
          // These workers already have both heads. Do not enter a second
          // collective while the remaining workers prepare the singletons.
          if (stage == 2U && t->numHeads == 32U && core < 8U) break;
        }
        if ASCEND_IS_AIV { RunCp1FusedPrepareAiv(id, io, t, stage, pair); }
        if ASCEND_IS_AIC {
          RunCp1FusedPrepareAic(id, io, t, stage, pair);
          if (this->explicit_queues_) PipeBarrier<PIPE_ALL>();
        }
        break;
      }
      case TaskType::TASK_KDA_RECURRENCE:
        if ASCEND_IS_AIV {
          RunCp1FusedFwdHAiv(id, io, t, false, saveFinal, 0xFFFFFFFFU, (flags & 1U) != 0U, checkpoint);
        }
        if ASCEND_IS_AIC {
          const bool skipLast = !saveFinal || (stateful && checkpoint + 1U < t->numChunks);
          RunCp1FusedFwdHAic(id, io, t, 0xFFFFFFFFU, skipLast);
        }
        break;
      case TaskType::TASK_KDA_HALO:
        if ASCEND_IS_AIV {
          GM_ADDR events = io[IDX_EVENT];
          if (id == 0U) {
            gen = MegaKdaShmem::AdvanceOrInitBarrier(events, t->eventCounterBytes, t->cpSize, t->cpRank);
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll();
          if (id != 0U) gen = ReadCurrentReadyGen(events, t);
          RunCpFastHaloExchange(id, gen, io, t);
        }
        break;
      case TaskType::TASK_KDA_SCAN: {
        const auto plan = BuildCpFastPlan(t);
        const bool grouped = this->explicit_queues_;
        const uint32_t first = grouped ? task.extra_value_0 : 0U;
        if (grouped) {
          const uint32_t owner = id;
          if (!plan.prefixWaves || !plan.pairSummary || !t->hasVarlen || t->cpSize != 16U ||
              first >= t->numHeads || task.extra_value_1 != (first + t->numCubeCores < t->numHeads ? 2U : 1U)) {
            AscendC::Trap();
          }
          if ASCEND_IS_AIC { if (first % (2U * t->numCubeCores) != owner) AscendC::Trap(); }
          if ASCEND_IS_AIV { if (first % (2U * t->numCubeCores) != owner / 2U) AscendC::Trap(); }
        }
        if ASCEND_IS_AIV {
          if (plan.prefixWaves) {
            RunPrefixPipelineAiv(id, gen, plan.pairSummary, io, t, grouped, first);
          } else {
            RunStatePassingPass1Aiv(id, plan.pairSummary, io, t);
            if (plan.isPrefix) {
              RunFallbackPrefixExchangeAiv(id, gen, plan.stripes, io, t);
            } else {
              RunAllGatherExchangeAiv(id, gen, plan.stripes, plan.checkZero, io, t);
            }
            if (t->cpRank > 0U) RunCp1FusedFwdHAiv(id, io, t, true, false);
          }
        }
        if ASCEND_IS_AIC {
          RunStatePassingCpAic(id, plan.isPrefix, plan.prefixWaves, plan.pairSummary, plan.checkZero, io, t, grouped, first);
        }
        break;
      }
      case TaskType::TASK_KDA_COMPLETE:
        if ASCEND_IS_AIV {
          PipeBarrier<PIPE_ALL>();
          SyncAll();
          if (id == 0U) RunFastDisseminationBarrier(io[IDX_EVENT], t, true);
        }
        break;
      case TaskType::TASK_KDA_CONFIRM:
        if ASCEND_IS_AIV {
          PipeBarrier<PIPE_ALL>();
          SyncAll();
          if (t->cpRank >= 2U && UseAdaptiveReplay(t)) {
            ConfirmAdaptiveAiv(id, gen, io, t);
          } else if (t->cpRank >= 2U && (t->selectivePrefix & 4U)) {
            ConfirmSplitAiv(id, gen, io, t);
          } else {
            ConfirmPrefixAiv(id, gen, io, t);
          }
        }
        if ASCEND_IS_AIC {
          if (UseAdaptiveReplay(t)) {
            ConfirmAdaptiveAic(id, io, t);
          } else if (t->selectivePrefix & 4U) {
            ConfirmSplitAic(id, io, t);
          } else {
            ConfirmPrefixAic(id, io, t);
          }
        }
        break;
      case TaskType::TASK_KDA_OUTPUT:
        if ((t->selectivePrefix & 2U) || UseAdaptiveReplay(t)) {
          if ASCEND_IS_AIV { FinishReplayAiv(id, io, t); }
          if ASCEND_IS_AIC { FinishReplayAic(id, io, t); }
        }
        break;
      default:
        AscendC::Trap();
    }
  }
};
}  // namespace

extern "C" __global__ __aicore__ void hyper_mega_kda(
    GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in,
    GM_ADDR g_in, GM_ADDR beta_in, GM_ADDR g_out,
    GM_ADDR w_conv_q, GM_ADDR w_conv_k, GM_ADDR w_conv_v,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR o_norm_weight,
    GM_ADDR comm_send_buf, GM_ADDR comm_recv_buf,
    GM_ADDR runtime_config, GM_ADDR all_event_counters, GM_ADDR diagnostic_buffer,
    GM_ADDR bwd_cache, GM_ADDR varlen_meta, GM_ADDR local_events,
    GM_ADDR hidden,
    GM_ADDR wfa, GM_ADDR wfb, GM_ADDR wbeta, GM_ADDR wg, GM_ADDR fa_tmp,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(tilingData, tiling);
  GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
  GM_ADDR bindings[] = {
      q_in, k_in, v_in, g_in, beta_in, g_out,
      w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
      comm_send_buf, comm_recv_buf, runtime_config, all_event_counters, diagnostic_buffer,
      bwd_cache, varlen_meta, out, userWorkspace, tiling, local_events,
      hidden, wfa, wfb, wbeta, wg, fa_tmp};
  if (MulticoreRuntime::getNumWorkers(runtime_config) != 2U * tilingData.numCubeCores) AscendC::Trap();
  // The public KDA launch has no per-task trace or tensor dump buffers.
  if (MulticoreRuntime::getDiagnosticMode(runtime_config) != MulticoreRuntime::DeviceDiagnosticMode::DISABLED) {
    AscendC::Trap();
  }
  KdaWorker worker;
  worker.t = &tilingData;
  worker.Init(GetBlockIdx(), runtime_config, bindings);
  worker.Process();
}

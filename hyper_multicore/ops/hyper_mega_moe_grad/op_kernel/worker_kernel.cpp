/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file worker_kernel.cpp
 * @brief MoE-FFN backward — op-specific compute kernels + KernelWorker specialization.
 */

#include <cstddef>

#include "kernel_operator.h"
#include "common/mega_moe/activation.h"
#include "swi_glu_grad/swi_glu_grad.cpp"
#include "grouped_matmul/grouped_matmul.cpp"
#include "put_mem_signal/put_mem_signal_kernel.cpp"
#include "runtime/worker_kernel.h"
#include "common/mega_moe/invocation_protocol.h"
#include "common/mega_moe/transport.h"
#include "common/mega_moe/transport_task.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_CUBE__)
#include "common/mega_moe/adapters/arch35/gmm/bf16_worker.h"
#endif
#include "common/mega_moe/task_options.h"
#include "common/mega_moe/routing_probabilities.h"
#include "common/mega_moe/bf16_replica_prefetch.h"
#include "common/mega_moe/replica_gradient_bands.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && !defined(__DAV_CUBE__)
#include "common/mega_moe/adapters/arch35/swiglu/bf16_grad_worker.h"
#endif

using namespace AscendC;

namespace MulticoreRuntime {

class KernelWorker : public KernelWorkerBase<KernelWorker, VectorWorkerPolicy::LEGACY_ODD,
                                              RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                              MulticoreMoE::InvocationProtocol> {
 public:
  // input_list layout for hyper_mega_moe_grad (backward):
  //   [30] = tiling params  [31] = all_event_counters  [32] = diagnostic_buffer
  //   [25] = gmm_workspace  [26] = swi_glu_grad_workspace
  static constexpr int64_t SWIGLU_DYNAMIC_TAIL_BASE_ROW_LIMIT = 19;
  static constexpr uint32_t TILING_IDX              = 30;
  static constexpr uint32_t EVENT_IDX               = 31;
  static constexpr uint32_t DIAGNOSTIC_IDX          = 32;
  static constexpr uint32_t WORKSPACE_IDX           = ProbabilityLayout::BACKWARD_POSITION;
  static constexpr uint32_t SWIGLU_GRAD_WORKSPACE_IDX = 26;
  static constexpr uint32_t SWIGLU_DYNAMIC_FIELDS_OFFSET =
    static_cast<uint32_t>(offsetof(SwiGluTilingData, rowLen));
  static constexpr int64_t SWIGLU_DYNAMIC_FIELDS_BYTES =
    offsetof(SwiGluTilingData, baseRowLen) + sizeof(uint32_t) - SWIGLU_DYNAMIC_FIELDS_OFFSET;
  static constexpr uint32_t GMM_BASE_M_OFFSET = static_cast<uint32_t>(
    offsetof(GMMTilingData, gmmBaseParams) + offsetof(GMMBaseParams, m));
  static constexpr uint32_t GMM_MATMUL_M_OFFSET = static_cast<uint32_t>(
    offsetof(GMMTilingData, mmTilingData) + offsetof(TCubeTiling, M));
  static constexpr int64_t GMM_MATMUL_M_FIELDS_BYTES =
    offsetof(TCubeTiling, singleCoreM) + sizeof(int32_t) - offsetof(TCubeTiling, M);
  static constexpr uint32_t GMM_MATMUL_K_OFFSET = static_cast<uint32_t>(
    offsetof(GMMTilingData, mmTilingData) + offsetof(TCubeTiling, Ka));
  static constexpr int64_t GMM_MATMUL_K_FIELDS_BYTES =
    offsetof(TCubeTiling, singleCoreK) + sizeof(int32_t) - offsetof(TCubeTiling, Ka);

  __aicore__ inline void PrepareTasks(const ReadyHandshakeMeta &meta, bool has_ready, DeviceDiagnosticMode,
                                      CycleTraceRecorder &) {
    if (has_ready) this->WaitForDeviceReady(meta);
#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
    MulticoreMoE::prefetch::Run(replica_launch_, this->worker_id_, this->core_num, true, replica_trace_);
#endif
  }

  __aicore__ inline void RunBackward() {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
    CycleTraceRecorder recorder;
    if constexpr (AscendC::IsSameType<DTYPE_DISPATCH_TARGET, bfloat16_t>::value) {
      replica_launch_ = MulticoreMoE::GetReplicaLaunch(this->runtimeConfigPtr, input_list[TILING_IDX]);
#if __NPU_ARCH__ == 2201
      const auto protocol = MulticoreMoE::ReplicaGradientProtocol(replica_launch_);
      replica_bf16_partials_ = protocol == MulticoreMoE::kBf16ReplicaGradientTable;
      replica_fp32_owner_ = protocol == MulticoreMoE::kFp32ReplicaGradientTable;
#endif
      gradient_bands_[0] = MulticoreMoE::GetReplicaGradientBands(replica_launch_, 0);
      gradient_bands_[1] = MulticoreMoE::GetReplicaGradientBands(replica_launch_, 1);
      if (replica_launch_ != nullptr &&
          getDiagnosticMode(this->runtimeConfigPtr) == DeviceDiagnosticMode::CYCLE_PROFILE) {
        replica_trace_ = &recorder;
      }
    }
    // Reserved merge lanes still participate in the ordinary entry handshake.
    this->Process(recorder);
#if !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
    ReturnReplicaGradients();
#endif
#else
    this->Process();
#endif
  }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510) && \
    !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
  __aicore__ inline void ReturnReplicaGradients() {
    const auto first = gradient_bands_[0];
    if (first == nullptr || worker_id_ % VECTOR_WORKER_STRIDE != 0) return;
    const uint32_t worker = worker_id_ / VECTOR_WORKER_STRIDE;
    const uint32_t ep = getExtraValueFromTiling(input_list[TILING_IDX], 1);
    uint32_t physical_base = 0;
    if (replica_trace_ != nullptr) {
      const uint32_t rank = getExtraValueFromTiling(input_list[TILING_IDX], 0) % ep;
      const uint32_t local_experts = getExtraValueFromTiling(input_list[TILING_IDX], 2) / ep;
      physical_base = rank * local_experts;
    }
    if (first->owned != 0 || gradient_bands_[1]->owned != 0) {
      // The gradient table stores W2 before W13. Keep a single scalar frame.
#pragma unroll 1
      for (uint32_t projection = 0; projection < 2; ++projection) {
        MulticoreMoE::ReplicaGradientTrace trace{replica_trace_, 1 - projection, physical_base};
#if __NPU_ARCH__ == 2201
        if (replica_bf16_partials_) {
          MulticoreMoE::ReturnBf16ReplicaGradientBands(
              gradient_bands_[projection], input_list[19], worker, core_num, ep, trace);
          continue;
        }
#endif
        MulticoreMoE::ReturnReplicaGradientBands(
            gradient_bands_[projection], input_list[19], worker, core_num, ep, trace);
      }
    }
    if (worker_id_ == 0) {
#pragma unroll 1
      for (uint32_t projection = 0; projection < 2; ++projection) {
        const MulticoreMoE::ReplicaGradientTrace trace{replica_trace_, 1 - projection, physical_base};
        MulticoreMoE::WaitReplicaGradientAcks(gradient_bands_[projection], ep, trace);
      }
    }
  }
#endif

  __aicore__ inline void ExecuteComputeKernel(TaskDesc task_desc) {
    if (!IsMoeTaskOptionsValid(task_desc, WORKSPACE_IDX)) AscendC::Trap();
    ValidateSituLaunch(task_desc, TaskType::TASK_SITU_GLU_GRAD, 24,
                       this->runtimeConfigPtr, input_list[TILING_IDX]);
    switch (task_desc.task_type) {
      case TaskType::TASK_BEGIN_TASK_GRAPH:
        break;
      case TaskType::TASK_MATMUL:
        ExecuteMatmul(task_desc);
        break;
      case TaskType::TASK_GROUPED_MATMUL:
        ExecuteGroupedMatmul(task_desc);
        break;
      case TaskType::TASK_SHMEM_PUT_MEM_SIGNAL:
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        MulticoreMoE::ExecuteTransfer<DTYPE_DISPATCH_TARGET>(task_desc, input_list,
                                                          input_list[TILING_IDX], input_list[EVENT_IDX]);
#else
        ExecuteShmemPutMem(task_desc);
#endif
        break;
      case TaskType::TASK_SHMEM_GET_MEM:
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        MulticoreMoE::ExecuteTransfer<DTYPE_DISPATCH_TARGET>(task_desc, input_list,
                                                          input_list[TILING_IDX], input_list[EVENT_IDX]);
#else
        ExecuteMoeShmemGetMem<DTYPE_DISPATCH_TARGET>(task_desc, input_list, input_list[TILING_IDX]);
#endif
        break;
      case TaskType::TASK_SITU_GLU_GRAD:
      case TaskType::TASK_SWI_GLU_GRAD:
        ExecuteActivationGrad(task_desc);
        break;
      default:
        break;
    }
  }

 private:
  const __gm__ MulticoreMoE::ReplicaLaunch *replica_launch_ = nullptr;
  CycleTraceRecorder *replica_trace_ = nullptr;
  const __gm__ MulticoreMoE::ReplicaGradientBandRecord *gradient_bands_[2] = {nullptr, nullptr};
  bool replica_bf16_partials_ = false;
  bool replica_fp32_owner_ = false;

  __aicore__ inline bool getTransposeData(uint32_t data) { return data == 1; }

  __aicore__ inline void ExecuteMatmul(const TaskDesc &task_desc) {}

  __aicore__ inline void cacheWriteThrough(__gm__ uint8_t *sourceAddr, int64_t length) {
    if (length <= 0) {
      return;
    }
    const int64_t base = reinterpret_cast<int64_t>(sourceAddr);
    auto start = reinterpret_cast<__gm__ uint8_t *>(
      base / AscendC::CACHE_LINE_SIZE * AscendC::CACHE_LINE_SIZE);
    auto end = reinterpret_cast<__gm__ uint8_t *>(
      (base + length - 1) / AscendC::CACHE_LINE_SIZE * AscendC::CACHE_LINE_SIZE);
    AscendC::GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(start);
    for (uint32_t i = 0; i <= end - start; i += AscendC::CACHE_LINE_SIZE) {
      __asm__ __volatile__("");
      AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(global[i]);
      __asm__ __volatile__("");
    }
  }

  __aicore__ inline void ExecuteActivationGrad(const TaskDesc &task) {
    if (!IsSituGluTask(task) && !task.inputs[0].dynamic_shape && !task.outputs[0].dynamic_shape) return;
    const auto range = GetActivationRows(task, task.inputs[0], input_list, this->runtimeConfigPtr);
    for (int64_t row = range.first; row < range.end; row += range.stride) {
      const int64_t rows = range.end - row < task.task_split_value ? range.end - row : task.task_split_value;
      GM_ADDR tiling = input_list[task.tiling_data_position] + task.tiling_data_offset;
      if (!IsSituGluTask(task) && rows < task.task_split_value) {
        tiling = input_list[task.tiling_data_position] + 80 * (AscendC::GetBlockIdx() + 1);
        auto *tail = reinterpret_cast<__gm__ SwiGluTilingData *>(tiling);
        tail->rowLen = rows;
        tail->baseRowLen = rows < SWIGLU_DYNAMIC_TAIL_BASE_ROW_LIMIT ? rows : SWIGLU_DYNAMIC_TAIL_BASE_ROW_LIMIT;
        cacheWriteThrough(tiling + SWIGLU_DYNAMIC_FIELDS_OFFSET, SWIGLU_DYNAMIC_FIELDS_BYTES);
        PipeBarrier<PIPE_ALL>();
      }
      RunActivationTile(task, row, rows, ActivationOperand(input_list, task.inputs[0], row),
                        ActivationOperand(input_list, task.inputs[1], row),
                        ActivationOperand(input_list, task.outputs[0], row), tiling);
    }
  }

  __aicore__ inline void RunActivationTile(const TaskDesc &task, int64_t row, int64_t rows,
                                           GM_ADDR gradient, GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
    const auto params = IsSituGluTask(task) ? ReadSituParameters(tiling) : SituParameters{};
    if (GetMegaMoeActivationWeighting(task) == MegaMoeActivationWeighting::BEFORE_FC2) {
      const auto &aux = task.outputs[task.num_outputs - 1];
      const int64_t width = task.inputs[0].dim[1];
      GM_ADDR activation = input_list[SWIGLU_GRAD_WORKSPACE_IDX] + static_cast<int64_t>(this->worker_id_) *
                                                                       task.task_split_value * width *
                                                                       sizeof(DTYPE_DISPATCH_TARGET);
      // Recompute only a worker tile, not a per-graph activation tensor.
      RunMoeActivationForward(task, input, activation, rows, width, tiling, params);
      {
        RoutingProbabilityTile<DTYPE_DISPATCH_TARGET> operation;
        operation.Backward(
            gradient, activation,
            ProbabilityPlane(input_list[aux.input_position], aux.dim[1], ProbabilityLayout::RECEIVED) +
                row * sizeof(float),
            ProbabilityPlane(input_list[aux.input_position], aux.dim[1], ProbabilityLayout::RECEIVED_GRADIENT) +
                row * sizeof(float), rows, width);
      }
    }
    if (IsSituGluTask(task)) {
      RunSiTUGlu<true>(input, gradient, output, rows, task.inputs[0].dim[1], params);
      return;
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && !defined(__DAV_CUBE__)
    if constexpr (AscendC::IsSameType<DTYPE_DISPATCH_TARGET, bfloat16_t>::value) {
      if (GetSwiGluClampLimit(task) == 0.0f && task.inputs[1].dim[1] % 64 == 0) {
        MulticoreBf16::ExecuteSwiGluGrad(gradient, input, output, rows, task.inputs[1].dim[1] / 2);
        return;
      }
    }
#endif
    swi_glu_grad(gradient, input, output, input_list[SWIGLU_GRAD_WORKSPACE_IDX], tiling,
                 GetSwiGluClampLimit(task), GetSwiGluClampPosition(task) == SwiGluClampPosition::AFTER_SILU);
  }

  __aicore__ inline void PrepareGroupedMatmulList(
      GlobalTensor<int64_t> &groups, GlobalTensor<int64_t> &scratch, GM_ADDR scratch_address,
      int64_t experts, uint32_t index, int64_t rows, bool batched, bool single_group) {
    if (single_group) {
      scratch.SetValue(0, rows);
      cacheWriteThrough(scratch_address, sizeof(int64_t));
    } else {
      for (uint32_t expert = 0; expert < experts; ++expert) {
        scratch.SetValue(expert, batched ? groups.GetValue(expert) : (expert >= index ? rows : 0));
      }
      cacheWriteThrough(scratch_address, experts * sizeof(int64_t));
    }
  }

  __aicore__ inline GM_ADDR PrepareGroupedMatmulInputs(
      GlobalTensor<int64_t> &groups, GM_ADDR tiling, int64_t experts, uint32_t index, int64_t rows,
      bool batched, bool single_group, bool transpose) {
    GM_ADDR scratch = this->runtimeConfigPtr + this->grouped_matmul_group_list_offset_;
    GlobalTensor<int64_t> scratch_groups;
    scratch_groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(scratch), experts);
    PrepareGroupedMatmulList(groups, scratch_groups, scratch, experts, index, rows, batched, single_group);
    auto *data = reinterpret_cast<__gm__ GMMTilingData *>(tiling);
    if (transpose) {
      data->mmTilingData.Ka = rows;
      data->mmTilingData.Kb = rows;
      data->mmTilingData.singleCoreK = rows;
      cacheWriteThrough(tiling + GMM_MATMUL_K_OFFSET, GMM_MATMUL_K_FIELDS_BYTES);
    } else {
      data->gmmBaseParams.m = rows;
      data->mmTilingData.M = rows;
      data->mmTilingData.singleCoreM = rows;
      cacheWriteThrough(tiling + GMM_BASE_M_OFFSET, sizeof(uint32_t));
      cacheWriteThrough(tiling + GMM_MATMUL_M_OFFSET, GMM_MATMUL_M_FIELDS_BYTES);
    }
    PipeBarrier<PIPE_ALL>();
    return scratch;
  }

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  struct GradientBandOutput {
    const __gm__ MulticoreMoE::ReplicaGradientBandRecord *record;
    GM_ADDR flags;
    int32_t epoch;
    uint32_t rows;
  };

  __aicore__ inline GradientBandOutput PrepareGradientBand(const TensorDesc &tensor, bool single_group) {
    const auto output = tensor.input_position;
    const auto bands = (output == 6 || output == 18) ? gradient_bands_[output == 6 ? 0 : 1] : nullptr;
    if (bands == nullptr) return {};
    const auto element_size = replica_bf16_partials_ ? sizeof(bfloat16_t) : sizeof(float);
    if (!single_group || tensor.data_type != element_size) AscendC::Trap();
    return {bands, nullptr, static_cast<int32_t>(bands->epoch), static_cast<uint32_t>(bands->band_rows)};
  }

  __aicore__ inline void BindGradientBandOutput(GradientBandOutput &band, uint32_t index, GM_ADDR &base,
                                               int64_t &offset, bool &fp32) {
    const auto bands = band.record;
    if (bands == nullptr) return;
    const uint64_t elements = bands->rows * bands->columns;
    if (index >= bands->home) {
      base = reinterpret_cast<GM_ADDR>(bands->guest);
      offset = (index - bands->home) * elements * (replica_bf16_partials_ ? sizeof(bfloat16_t) : sizeof(float));
      band.flags = reinterpret_cast<GM_ADDR>(MulticoreMoE::GradientBandExpertFlags(bands, index, core_num));
    } else {
      const uint64_t scratch = MulticoreMoE::GradientBandOwnerScratch(bands, index);
      // Ranks with no outgoing edges have no scratch, even for FP32 partials
      // targeting BF16 roots. Only the explicit protocol determines the stride.
      if (replica_bf16_partials_ || replica_fp32_owner_) {
        // When the public tensor matches the TN output, even a split owner writes it directly.
        offset = index * elements * (replica_bf16_partials_ ? sizeof(bfloat16_t) : sizeof(float));
        if (scratch != 0) {
          band.flags = reinterpret_cast<GM_ADDR>(MulticoreMoE::GradientBandExpertFlags(bands, index, core_num));
        }
      } else if (scratch != 0) {
        base = reinterpret_cast<GM_ADDR>(bands->scratch);
        offset = (scratch - 1) * elements * sizeof(float);
        band.flags = reinterpret_cast<GM_ADDR>(MulticoreMoE::GradientBandExpertFlags(bands, index, core_num));
      } else {
        fp32 = false;
        offset = index * elements * sizeof(bfloat16_t);
      }
    }
  }

  __aicore__ inline void AssertActiveGuestHasRows(const GradientBandOutput &band, uint32_t data_index) {
    if (band.record != nullptr && data_index >= band.record->home &&
        data_index < band.record->home + band.record->slots &&
        MulticoreMoE::GradientBandGuestOwners(band.record)[data_index - band.record->home] != UINT64_MAX) {
      AscendC::Trap();
    }
  }
#endif

  __aicore__ inline GM_ADDR GroupedMatmulWeight(const TaskDesc &task, uint32_t index, int64_t start,
                                               bool single_group) {
    const auto &tensor = task.inputs[1];
    const auto weight = tensor.input_position;
    const int64_t matrix_bytes = static_cast<int64_t>(tensor.dim[1]) * tensor.dim[2] * tensor.data_type;
    const int64_t offset = single_group && tensor.dynamic_shape != 1 ? index * matrix_bytes
                                                                    : GmmRowOffset(tensor, start);
    GM_ADDR base = input_list[weight] + offset;
    if (weight == 7 || weight == 11) {
      base = MulticoreMoE::ReplicaWeight(base, matrix_bytes, index, weight == 11 ? 0 : 1,
                                        replica_launch_, single_group, replica_trace_, task.profile_owner_id);
    }
    return base;
  }

  __aicore__ inline void ExecuteGroupedMatmul(const TaskDesc &task_desc) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_CUBE__)
    if constexpr (AscendC::IsSameType<DTYPE_DISPATCH_TARGET, bfloat16_t>::value) {
      GET_TILING_DATA_MEMBER(GMMTilingData, mmTilingData, task_tiling, input_list[task_desc.tiling_data_position]);
      const auto output = task_desc.outputs[0].input_position;
      const auto gradient = output == 6 ? gradient_bands_[0] : (output == 18 ? gradient_bands_[1] : nullptr);
      const uint32_t projection = task_desc.inputs[1].input_position == 11 ? 0 : 1;
      MulticoreBf16::ExecuteGmmTask<DTYPE_HIDDEN_DW>(
          task_desc, input_list, this->core_num, task_tiling, replica_launch_, projection, gradient, replica_trace_);
      return;
    }
#endif
    if (task_desc.inputs[0].dynamic_shape != 1 && task_desc.inputs[1].dynamic_shape != 1) return;
    DynamicData dynamic_data;
    getDynamicData(this->runtimeConfigPtr, &dynamic_data);
    if (dynamic_data.dynamic_type == DynamicType::DYNAMIC_DSV3_MOE) ExecuteDynamicGroupedMatmul(task_desc);
  }

  __aicore__ inline void ExecuteDynamicGroupedMatmul(const TaskDesc &task_desc) {
    GM_ADDR grouped_list = input_list[task_desc.inputs[2].input_position] +
                           task_desc.inputs[2].base_ptr_offset * task_desc.inputs[2].data_type;
    GlobalTensor<int64_t> grouped_list_tensor;
    int64_t ep = getExtraValueFromTiling(input_list[TILING_IDX], 1);
    int64_t expert_num = getExtraValueFromTiling(input_list[TILING_IDX], 2);
    int64_t expert_num_single_rank = expert_num / ep;
    grouped_list_tensor.SetGlobalBuffer((__gm__ int64_t *)(grouped_list), expert_num_single_rank);

    uint32_t data_index = task_desc.task_index / this->core_num;
    const bool batched = IsBatchedGroupedMatmulTask(task_desc);
    const bool single_group = GetGroupedMatmulTaskMode(task_desc) == GroupedMatmulTaskMode::SINGLE_GROUP;
    if (GetGroupedMatmulTaskMode(task_desc) == GroupedMatmulTaskMode::BATCHED) {
      for (uint32_t expert = 1; expert < expert_num_single_rank; ++expert) {
        this->WaitForDependency(task_desc.dependent_event + expert, task_desc.dependency_poll_interval_us);
      }
    }
    const int64_t start = data_index == 0 ? 0 : grouped_list_tensor.GetValue(data_index - 1);
    const int64_t value = grouped_list_tensor.GetValue(batched ? expert_num_single_rank - 1 : data_index) - start;
    const uint32_t output = task_desc.outputs[0].input_position;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    auto band = PrepareGradientBand(task_desc.outputs[0], single_group);
    if (value == 0) {
      AssertActiveGuestHasRows(band, data_index);
      return;
    }
#else
    if (value == 0) {
      return;
    }
#endif
    GM_ADDR tiling_data_addr = input_list[task_desc.tiling_data_position] + 2016 * AscendC::GetBlockIdx();
    const bool transpose_input = getTransposeData(task_desc.inputs[0].transpose_flag);
    GM_ADDR grouped_list_real = PrepareGroupedMatmulInputs(
        grouped_list_tensor, tiling_data_addr, expert_num_single_rank,
        data_index, value, batched, single_group, transpose_input);

    int64_t input_0_offset = GmmRowOffset(task_desc.inputs[0], start);
    int64_t output_0_offset = GmmRowOffset(task_desc.outputs[0], start);

    if (single_group && task_desc.outputs[0].dynamic_shape != 1) {
      output_0_offset = static_cast<int64_t>(data_index) * task_desc.inputs[0].dim[1] *
                        task_desc.inputs[1].dim[1] * task_desc.outputs[0].data_type;
    }
    GM_ADDR output_base = input_list[output];
    bool fp32_output = task_desc.outputs[0].data_type == sizeof(float);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    BindGradientBandOutput(band, data_index, output_base, output_0_offset, fp32_output);
#endif
    const auto input_1 = GroupedMatmulWeight(task_desc, data_index, start, single_group);
    grouped_matmul(input_list[task_desc.inputs[0].input_position] + input_0_offset,
                   input_1, nullptr, nullptr, nullptr,
                   nullptr, nullptr, grouped_list_real, nullptr,
                   output_base + output_0_offset, input_list[WORKSPACE_IDX],
                   tiling_data_addr, transpose_input,
                   getTransposeData(task_desc.inputs[1].transpose_flag),
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
                   fp32_output, band.flags, band.epoch, band.rows);
#else
                   fp32_output);
#endif
  }

  __aicore__ inline void ExecuteShmemPutMem(const TaskDesc &task_desc) {
    GM_ADDR signal = input_list[EVENT_IDX];

    int64_t ep = getExtraValueFromTiling(input_list[TILING_IDX], 1);
    int64_t expert_num = getExtraValueFromTiling(input_list[TILING_IDX], 2);
    int64_t expert_num_single_rank = expert_num / ep;
    int64_t hidden_size = getExtraValueFromTiling(input_list[TILING_IDX], 3);

    int64_t rank_id = (*(__gm__ int64_t *)(input_list[TILING_IDX])) / ep * ep;
    int64_t single_expert_task_num = task_desc.task_split_num / expert_num;
    int64_t target_pe = rank_id + task_desc.task_index / (expert_num_single_rank * single_expert_task_num);

    int64_t target_offset_ = *((__gm__ int64_t *)(input_list[task_desc.inputs[0].input_position] +
                                                  task_desc.inputs[0].base_ptr_offset * task_desc.inputs[0].data_type));
    int64_t src_offset_ = *((__gm__ int64_t *)(input_list[task_desc.inputs[2].input_position] +
                                               task_desc.inputs[2].base_ptr_offset * task_desc.inputs[2].data_type));
    int32_t size_ = *((__gm__ int32_t *)(input_list[task_desc.inputs[3].input_position] +
                                         task_desc.inputs[3].base_ptr_offset * task_desc.inputs[3].data_type));
    int64_t partition_rows = task_desc.task_split_value;
    if (GetShmemTaskPartition(task_desc) == ShmemTaskPartition::RUNTIME_ROWS) {
      const int64_t rows = static_cast<int64_t>(size_) / hidden_size;
      partition_rows = (rows + single_expert_task_num - 1) / single_expert_task_num;
    }
    int64_t send_data_size_ = partition_rows * hidden_size;
    const int64_t start = (task_desc.task_index % single_expert_task_num) * send_data_size_;
    const int64_t end = start + send_data_size_;
    if (start >= size_) {
      aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(signal) + task_desc.trigger_event, 1, ACLSHMEM_SIGNAL_ADD,
                          target_pe);
      return;
    } else {
      if (end > size_) {
        send_data_size_ = size_ - start;
      }
    }
    target_offset_ = target_offset_ + static_cast<int64_t>(start);
    src_offset_ = src_offset_ + static_cast<int64_t>(start);
    send_data_size_ = static_cast<int64_t>(send_data_size_);

    if (GetMegaMoeTransportPayload(task_desc) != MegaMoeTransportPayload::TOKENS) {
      const auto &aux = task_desc.outputs[task_desc.num_outputs - 1];
      GM_ADDR buffer = input_list[aux.input_position];
      const bool returning =
          GetMegaMoeTransportPayload(task_desc) == MegaMoeTransportPayload::TOKENS_WITH_PROBABILITY_GRADIENTS;
      hyper_multicore::PutMemSignalKernel<float> scalar_transfer;
      scalar_transfer.Init(ProbabilityPlane(buffer, aux.dim[1],
                                           returning ? ProbabilityLayout::RETURNED_GRADIENT
                                                     : ProbabilityLayout::RECEIVED),
                           target_offset_ / hidden_size,
                           ProbabilityPlane(buffer, aux.dim[1],
                                            returning ? ProbabilityLayout::RECEIVED_GRADIENT
                                                      : ProbabilityLayout::SOURCE),
                           src_offset_ / hidden_size, send_data_size_ / hidden_size,
                           signal, task_desc.trigger_event, 0, 1, target_pe, false, nullptr);
      // Only the following X/dX transfer publishes the original completion event.
      scalar_transfer.Process(false);
    }

    put_mem_signal_kernel(input_list[task_desc.outputs[0].input_position] +
                            task_desc.outputs[0].base_ptr_offset * task_desc.outputs[0].data_type,
                          target_offset_,
                          input_list[task_desc.inputs[1].input_position] +
                            task_desc.inputs[1].base_ptr_offset * task_desc.inputs[1].data_type,
                          src_offset_, send_data_size_, signal, static_cast<int64_t>(task_desc.trigger_event), 1,
                          nullptr, 1, target_pe, false);
  }
};

}  // namespace MulticoreRuntime

extern "C" inline __aicore__ void worker_kernel(uint32_t worker_id, __gm__ uint8_t *runtimeConfigPtr,
                                                GM_ADDR *input_list) {
  MulticoreRuntime::KernelWorker worker;
  worker.Init(worker_id, runtimeConfigPtr, input_list);
  worker.RunBackward();
}

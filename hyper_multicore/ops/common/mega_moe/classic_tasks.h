// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both classic kernels include the vendor GMM and activation tilings first.
namespace MulticoreRuntime {
template <bool Backward>
struct ClassicTasks {
  template <class Worker>
  __aicore__ static inline void Prepare(Worker &worker, const ReadyHandshakeMeta &meta, bool has_ready) {
    if (has_ready) worker.WaitForDeviceReady(meta);
#if HMC_BF16_REPLICA_ENABLED && !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
    MulticoreMoE::prefetch::Run(worker.replica_launch_, worker.worker_id_, worker.core_num,
                                Backward, worker.replica_trace_);
#endif
  }

  template <class Worker>
  __aicore__ static inline void Run(Worker &worker) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
    CycleTraceRecorder recorder;
    if constexpr (AscendC::IsSameType<DTYPE_DISPATCH_TARGET, bfloat16_t>::value) {
      worker.replica_launch_ = MulticoreMoE::GetReplicaLaunch(
          worker.runtimeConfigPtr, worker.input_list[Worker::TILING_IDX]);
#if __NPU_ARCH__ == 2201
      worker.frozen_bank_ = MulticoreMoE::GetFrozenExpertBank(
          worker.runtimeConfigPtr, worker.input_list[Worker::TILING_IDX], worker.replica_launch_);
#else
      if constexpr (!Backward) {
        worker.frozen_bank_ = MulticoreMoE::GetFrozenExpertBank(
            worker.runtimeConfigPtr, worker.input_list[Worker::TILING_IDX], worker.replica_launch_);
      }
#endif
      if constexpr (Backward) worker.BindGradientBands();
      if (worker.replica_launch_ && getDiagnosticMode(worker.runtimeConfigPtr) == DeviceDiagnosticMode::CYCLE_PROFILE) {
        worker.replica_trace_ = &recorder;
      }
    }
    worker.Process(recorder);
#if !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
    if constexpr (Backward) worker.ReturnReplicaGradients();
#endif
#else
    worker.Process();
#endif
  }

  template <class Worker>
  __aicore__ static inline void Execute(Worker &worker, const TaskDesc &task) {
    if (!IsMoeTaskOptionsValid(task, Worker::WORKSPACE_IDX)) AscendC::Trap();
    constexpr auto situ = Backward ? TaskType::TASK_SITU_GLU_GRAD : TaskType::TASK_SITU_GLU;
    constexpr auto swiglu = Backward ? TaskType::TASK_SWI_GLU_GRAD : TaskType::TASK_SWI_GLU;
    GM_ADDR tiling = worker.input_list[Worker::TILING_IDX];
    ValidateSituLaunch(task, situ, Backward ? 24 : 18, worker.runtimeConfigPtr, tiling);
    switch (task.task_type) {
      case TaskType::TASK_GROUPED_MATMUL:
        worker.ExecuteGroupedMatmul(task);
        break;
      case situ:
      case swiglu:
        Activation(worker, task);
        break;
      case TaskType::TASK_SHMEM_PUT_MEM_SIGNAL:
      case TaskType::TASK_SHMEM_GET_MEM:
        ExecuteClassicTransfer<DTYPE_DISPATCH_TARGET>(
            task, worker.input_list, tiling, worker.input_list[Worker::EVENT_IDX]);
        break;
      default:
        break;
    }
  }

  template <class Worker>
  __aicore__ static inline void DynamicGmm(Worker &worker, const TaskDesc &task) {
    if (task.inputs[0].dynamic_shape != 1 && task.inputs[1].dynamic_shape != 1) return;
    DynamicData dynamic;
    getDynamicData(worker.runtimeConfigPtr, &dynamic);
    if (dynamic.dynamic_type != DynamicType::DYNAMIC_DSV3_MOE) return;
    const auto &list = task.inputs[2];
    GM_ADDR source = worker.input_list[list.input_position] + list.base_ptr_offset * list.data_type;
    GM_ADDR tiling = worker.input_list[Worker::TILING_IDX];
    const int64_t experts = getExtraValueFromTiling(tiling, 2) / getExtraValueFromTiling(tiling, 1);
    GlobalTensor<int64_t> groups;
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(source), experts);
    const uint32_t index = task.task_index / worker.core_num;
    const bool batched = IsBatchedGroupedMatmulTask(task);
    const auto mode = GetGroupedMatmulTaskMode(task);
    // BATCHED_READY already depends on the aggregate event.
    if (mode == GroupedMatmulTaskMode::BATCHED) {
      for (uint32_t expert = 1; expert < experts; ++expert) {
        worker.WaitForDependency(task.dependent_event + expert, task.dependency_poll_interval_us);
      }
    }
    const int64_t start = index == 0 ? 0 : groups.GetValue(index - 1);
    const int64_t rows = groups.GetValue(batched ? experts - 1 : index) - start;
    // Backward must check the guest band even for a zero-row expert.
    worker.ExecuteDynamicGroupedMatmul(task, groups, experts, index, start, rows, batched,
                                       mode == GroupedMatmulTaskMode::SINGLE_GROUP);
  }

  __aicore__ static inline void PrepareGroupedMatmulList(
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

  __aicore__ static inline GM_ADDR PrepareGroupedMatmulInputs(
      GlobalTensor<int64_t> &groups, GM_ADDR scratch, GM_ADDR tiling, int64_t experts, uint32_t index, int64_t rows,
      bool batched, bool single_group, bool transpose) {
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

 private:
  static constexpr int64_t SWIGLU_DYNAMIC_TAIL_BASE_ROW_LIMIT = 19;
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

  __aicore__ static inline void cacheWriteThrough(__gm__ uint8_t *sourceAddr, int64_t length) {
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
      if constexpr (Backward) __asm__ __volatile__("");
      AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(global[i]);
      if constexpr (Backward) __asm__ __volatile__("");
    }
  }

  template <class Worker>
  __aicore__ static inline void Activation(Worker &worker, const TaskDesc &task) {
    if constexpr (Backward) {
      if (!IsSituGluTask(task) && !task.inputs[0].dynamic_shape && !task.outputs[0].dynamic_shape) return;
    }
    auto input_list = worker.input_list;
    const auto &anchor = Backward ? task.inputs[0] : task.outputs[0];
    const auto range = GetActivationRows(task, anchor, input_list, worker.runtimeConfigPtr);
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
      GM_ADDR x = ActivationOperand(input_list, task.inputs[0], row);
      GM_ADDR y = ActivationOperand(input_list, task.outputs[0], row);
      if constexpr (Backward) {
        worker.RunActivationTile(task, row, rows, x, ActivationOperand(input_list, task.inputs[1], row), y, tiling);
      } else {
        worker.RunActivationTile(task, row, rows, x, y, tiling);
      }
    }
  }
};
}  // namespace MulticoreRuntime

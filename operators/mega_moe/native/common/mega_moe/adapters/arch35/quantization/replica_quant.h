// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLICA_QUANT_WORKER_H_
#define HYPER_MULTICORE_MX_REPLICA_QUANT_WORKER_H_
// Shared packed-axis binding for grouped quant, SwiGLU+quant and gradient+quant.

#include "hmc_sdk/runtime/runtime_config.hpp"
#include "dual_axis_mxfp8_worker.h"
#include "common/mega_moe/contracts/mx_replica_quant_descriptor.h"
#include "replica_quant_row.h"

namespace MulticoreMx::replica {
struct MxProbabilityRows {
  GM_ADDR weights;
  GM_ADDR origin;
  GM_ADDR gradient;
};

__aicore__ inline bool HasProbabilityBuffers(const __gm__ MxLaunchDescriptor* launch, uint32_t port,
                                             uint64_t stride, uint64_t end, bool backward) {
  const bool separate_gradient = backward && !stride;
  return end <= UINT32_MAX && port + 2 + separate_gradient == MxReplicaOperandCount(launch) &&
         (!stride || end <= stride) && launch->buffer_bytes[port] >= (stride ? 4 * stride : end) * sizeof(float) &&
         (!separate_gradient || launch->buffer_bytes[port + 2] >= end * sizeof(float));
}

__aicore__ inline MxProbabilityRows ProbabilityRows(
    const MxQuantDescriptor& r, GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch,
    int64_t start, int64_t count) {
  if (!r.probability_port) return {nullptr, nullptr, nullptr};
  const bool backward = r.task_type == MX_SWIGLU_GRAD_TASK;
  const uint32_t port = r.probability_port;
  const uint64_t stride = r.probability_stride;
  const uint64_t end = static_cast<uint64_t>(start) + count;
  const uint64_t width = backward ? r.columns / 2 : r.columns;
  if (start < 0 || count < 0 || !HasProbabilityBuffers(launch, port, stride, end, backward)) {
    AscendC::Trap();
    return {nullptr, nullptr, nullptr};
  }
  GM_ADDR origin = nullptr;
  if (backward || launch->buffer_bytes[port + 1]) {
    if (end > launch->buffer_bytes[port + 1] / sizeof(bfloat16_t) / width) {
      AscendC::Trap();
      return {nullptr, nullptr, nullptr};
    }
    origin = inputs[port + 1] + start * width * sizeof(bfloat16_t);
  }
  using MulticoreRuntime::ProbabilityLayout;
  using MulticoreRuntime::ProbabilityPlane;
  auto weights = ProbabilityPlane(inputs[port], stride, ProbabilityLayout::RECEIVED);
  GM_ADDR dp = nullptr;
  if (backward) {
    dp = stride ? ProbabilityPlane(inputs[port], stride, ProbabilityLayout::RECEIVED_GRADIENT)
                : inputs[port + 2];
    dp += start * sizeof(float);
  }
  return {weights + start * sizeof(float), origin, dp};
}

template <bool Clamp, typename Axis = SwigluGroupQuantMx::DualAxisPolicy>
__aicore__ inline void ExecuteMxSwiGLU(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                      GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                      GM_ADDR column, GM_ADDR column_scale, MxProbabilityRows probs) {
  SwigluGroupQuantMxTilingData tiling{};
  MxSwiGLUTiling(tiling, r, count);
  const uint32_t flags = (Clamp ? MX_HAS_CLAMP : 0U) | (probs.weights ? MX_HAS_WEIGHT : 0U)
                       | (probs.origin ? MX_OUTPUT_ORIGIN : 0U);
  SwigluGroupQuantMx::SwigluGroupQuantMxKernel<
    bfloat16_t, fp8_e4m3fn_t, TPL_MODE_ROTATE, AscendC::RoundMode::CAST_RINT, 1,
    TPL_NO_GROUP_INDEX, Clamp, Clamp, Axis>
    op(&tiling, &pipe, r.clamp_limit, 1.0f, 0.0f, flags, 2U, r.worker_index);
  op.Init(source, probs.weights, nullptr, row, row_scale, column, column_scale, probs.origin);
  op.template Process<false>();
}

template <bool Clamp, bool Weighted>
__aicore__ inline void ExecuteMxSwiGLUGrad(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                          GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
                                          GM_ADDR column, GM_ADDR column_scale, MxProbabilityRows probs) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  MxSwiGLUGradTiling(tiling, r, count);
  if constexpr (Weighted) {
    const int64_t half_tile = r.block_rows * r.block_columns;
    const int64_t tile = tiling.dimN < half_tile ? tiling.dimN : half_tile;
    tiling.gradWeightTileH = tile;
    tiling.gradWeightTileTokens = half_tile / tile < r.block_rows ? half_tile / tile : r.block_rows;
  }
  SwigluBackwardGroupQuantWithDualAxisMx::SwigluBackwardGroupQuantWithDualAxisMxBase<
    bfloat16_t, fp8_e4m3fn_t, float, TPL_MODE_ROTATE, false, Weighted, Clamp>
    op(&tiling, &pipe, r.worker_index);
  op.Init(source, gradient, probs.weights, probs.origin, nullptr, nullptr, probs.gradient,
          row, row_scale, column, column_scale);
  op.template Process<false>();
}

__aicore__ inline void DispatchSwiGLUGrad(const MxQuantDescriptor &r, AscendC::TPipe &pipe, int64_t count,
                                          GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
                                          GM_ADDR column, GM_ADDR column_scale, MxProbabilityRows probs) {
  if (probs.weights && r.clamp_limit > 0.0f) {
    ExecuteMxSwiGLUGrad<true, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
  } else if (probs.weights) {
    ExecuteMxSwiGLUGrad<false, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
  } else if (r.clamp_limit > 0.0f) {
    ExecuteMxSwiGLUGrad<true, false>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
  } else {
    ExecuteMxSwiGLUGrad<false, false>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
  }
}

__aicore__ inline void ExecuteMxQuantRange(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                         GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale,
                                         int64_t expert_start, int64_t row_begin, int64_t count,
                                         MxProbabilityRows probs) {
  if (count == 0) return;
  const int64_t start = expert_start + row_begin;
  const int64_t width = r.columns;
  const int64_t source_width = r.task_type == MX_SWIGLU_TASK ? 2 * width : width;
  source += start * source_width * sizeof(bfloat16_t);
  if (row) {
    row += start * width;
    row_scale += start * (width / 32);
  }
  column += start * width;
  column_scale += (expert_start / 64 + r.expert_index + row_begin / 64) * width * 2;
#if (__NPU_ARCH__ == 3510)
  const int64_t overflow_mode = AscendC::GetCtrlSpr<60, 60>();
#endif
  AscendC::TPipe pipe;
  if (r.task_type == MX_QUANT_TASK) {
    ExecuteMxDualAxisRange(r, pipe, source, row, row_scale, column, column_scale, nullptr,
                           count, width, row ? MxQuantAxes::DUAL : MxQuantAxes::COLUMN);
  } else if (r.task_type == MX_SWIGLU_TASK) {
    if (!row) {
      // Activation replay feeds only the full-K dW2 and, when weighted, dProbs.
      using Column = SwigluGroupQuantMx::ColumnAxisPolicy;
      if (r.clamp_limit > 0.0f) {
        ExecuteMxSwiGLU<true, Column>(r, pipe, count, source, nullptr, nullptr, column, column_scale, probs);
      } else {
        ExecuteMxSwiGLU<false, Column>(r, pipe, count, source, nullptr, nullptr, column, column_scale, probs);
      }
    } else if (r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLU<true>(r, pipe, count, source, row, row_scale, column, column_scale, probs);
    } else {
      ExecuteMxSwiGLU<false>(r, pipe, count, source, row, row_scale, column, column_scale, probs);
    }
  } else {
    gradient += start * (width / 2) * sizeof(bfloat16_t);
    DispatchSwiGLUGrad(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
  }
#if (__NPU_ARCH__ == 3510)
  AscendC::SetCtrlSpr<60, 60>(overflow_mode);
#endif
}

__aicore__ inline void QuantizeRowOutput(const MxQuantDescriptor &r, GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                         GM_ADDR column, GM_ADDR column_scale, bool packed_input, int64_t start,
                                         int64_t count) {
  if (column || column_scale || r.task_type != MX_QUANT_TASK || count < 0 || start < 0) {
    AscendC::Trap();
    return;
  }
  if (!count) return;
  row += start * r.columns;
  row_scale += start * (r.columns / 32);
  if (packed_input) {
    UnpackMxInputRows(source + start * MxSourcePacketWidth(r.columns), row, row_scale, count, r.columns, r.worker_index,
                      r.worker_count);
  } else {
    QuantizeMxRows(source + start * r.columns * sizeof(bfloat16_t), row, row_scale, count, r.columns, r.worker_index,
                   r.worker_count, 192 * 1024);
  }
}

__aicore__ inline void ExecuteMxQuant(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                     GM_ADDR group_list, GM_ADDR row, GM_ADDR row_scale,
                                     GM_ADDR column, GM_ADDR column_scale, bool packed_input,
                                     GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch) {
  AscendC::GlobalTensor<int64_t> groups;
  groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(group_list));
  groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  const int64_t base = r.expert_index == 0 ? 0 : groups.GetValue(r.expert_index - 1);
  const int64_t rows = groups.GetValue(r.expert_index) - base;
  if (base < 0 || rows < 0) {
    AscendC::Trap();
    return;
  }
  const int64_t cut = r.reserved ? MxRowWaveCut(rows) : rows;
  const int64_t begin = r.reserved == 2 ? cut : 0;
  const int64_t count = r.reserved == 2 ? rows - cut : cut;
  const int64_t start = base + begin;
  if (packed_input || column == nullptr) {
    QuantizeRowOutput(r, source, row, row_scale, column, column_scale, packed_input, start, count);
    return;
  }
  auto probs = ProbabilityRows(r, inputs, launch, start, count);
  ExecuteMxQuantRange(r, source, gradient, row, row_scale, column, column_scale, base, begin, count, probs);
}

__aicore__ inline void ReadQuantDescriptor(const MulticoreRuntime::TaskDesc &task, GM_ADDR *input_list,
                                           uint32_t group_slot, MxQuantDescriptor &record) {
  AscendC::GlobalTensor<uint64_t> records;
  records.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
    input_list[task.inputs[group_slot + 1].input_position]));
  auto values = reinterpret_cast<uint64_t*>(&record);
  for (uint32_t index = 0; index < sizeof(record) / sizeof(uint64_t); ++index)
    values[index] = records.GetValue(task.extra_value_0 * (sizeof(record) / sizeof(uint64_t)) + index);
}

__aicore__ inline bool IsColumnOnlyOutput(const MulticoreRuntime::TaskDesc &task, bool backward) {
  return task.num_outputs == 2 && !backward && task.extra_value_1 == static_cast<uint32_t>(MxQuantAxes::COLUMN);
}

__aicore__ inline void ExecuteMxQuantTask(const MulticoreRuntime::TaskDesc &task, GM_ADDR *input_list,
                                          const __gm__ MxLaunchDescriptor *launch) {
  const bool backward = static_cast<uint32_t>(task.task_type) == MX_SWIGLU_GRAD_TASK;
  const uint32_t group_slot = backward ? 2 : 1;
  MxQuantDescriptor record;
  ReadQuantDescriptor(task, input_list, group_slot, record);
  if (!IsMxQuantDescriptorValid(record) || record.task_type != static_cast<uint32_t>(task.task_type)) {
    AscendC::Trap();
    return;
  }
  const bool column_only = IsColumnOnlyOutput(task, backward);
  const bool row_only = task.num_outputs == 2 && record.task_type == MX_QUANT_TASK && !column_only;
  if (!row_only && !column_only && task.num_outputs != 4) {
    AscendC::Trap();
    return;
  }
  const uint32_t col = column_only ? 0 : 2;
  ExecuteMxQuant(record, input_list[task.inputs[0].input_position],
    backward ? input_list[task.inputs[1].input_position] : nullptr,
    input_list[task.inputs[group_slot].input_position],
    column_only ? nullptr : input_list[task.outputs[0].input_position],
    column_only ? nullptr : input_list[task.outputs[1].input_position],
    row_only ? nullptr : input_list[task.outputs[col].input_position],
    row_only ? nullptr : input_list[task.outputs[col + 1].input_position],
    task.inputs[0].data_type == 1, input_list, launch);
}
}  // namespace MulticoreMx::replica
#endif

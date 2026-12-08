// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_QUANT_WORKER_H_
#define HYPER_MULTICORE_MX_QUANT_WORKER_H_
// Shared packed-axis binding for grouped quant, SwiGLU+quant and gradient+quant.

#include "kernel_operator.h"
#include "runtime/runtime_config.hpp"
#include "common/mega_moe/contracts/mx_quant_descriptor.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/probability_workspace.h"
#define HYPER_MULTICORE_MX_LOGICAL_VECTOR
#ifndef TPL_SCALE_ALG_0
#define TPL_SCALE_ALG_0 0
#endif
#include "dynamic_mx_quant_with_dual_axis/arch35/dynamic_mx_quant_with_dual_axis_base.h"
#include "swiglu_group_quant_with_dual_axis/arch35/swiglu_group_quant_mx_kernel.h"
#include "swiglu_backward_group_quant_with_dual_axis/arch35/swiglu_backward_group_quant_with_dual_axis_regbase.h"
#include "swiglu_backward_mx_quant_with_dual_axis/arch35/swiglu_backward_mx_quant_with_dual_axis_regbase.h"


namespace MulticoreMx {
__aicore__ inline int64_t MxQuantCeil(int64_t value, int64_t block) {
  return (value + block - 1) / block;
}

template <bool Clamp>
__aicore__ inline void ExecuteMxSwiGLU(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                      GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                      GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability, GM_ADDR origin) {
  const int64_t width = r.columns;
  SwigluGroupQuantMxTilingData tiling{};
  tiling.usedCoreNum = r.worker_count;
  tiling.activateLeft = 1;
  tiling.dimM = count;
  tiling.dimN = width;
  tiling.numGroups = 1;
  tiling.dimNBlockNum = MxQuantCeil(width, SwigluGroupQuantMx::ONCE_ROW_LEN);
  tiling.dimNTail = (width - 1) % SwigluGroupQuantMx::ONCE_ROW_LEN + 1;
  SwigluGroupQuantMx::SwigluGroupQuantMxKernel<
    bfloat16_t, fp8_e4m3fn_t, TPL_MODE_ROTATE, AscendC::RoundMode::CAST_RINT, 1,
    TPL_NO_GROUP_INDEX, true, Clamp>
    op(&tiling, &pipe, r.clamp_limit, 1.0f, 0.0f, (Clamp ? MX_HAS_CLAMP : 0U) | (probability ? MX_HAS_WEIGHT | MX_OUTPUT_ORIGIN : 0U),
       2U, r.worker_index);
  op.Init(source, probability, nullptr, row, row_scale, column, column_scale, origin);
  op.Process();
}

template <bool Clamp, bool Weighted = false>
__aicore__ inline void ExecuteMxSwiGLUGrad(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                          GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
                                          GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability = nullptr,
                                          GM_ADDR origin = nullptr, GM_ADDR grad_probability = nullptr) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  tiling.usedCoreNum = r.worker_count;
  tiling.totalRows = count;
  tiling.dimBatch = 1;
  tiling.dimM = count;
  tiling.dimN = r.columns / 2;
  tiling.numGroups = 1;
  tiling.quantMode = 1;
  tiling.tileM = r.block_rows;
  tiling.tileN = r.block_columns;
  tiling.nTiles = MxQuantCeil(tiling.dimN, tiling.tileN);
  tiling.alpha = 1.0f;
  tiling.clampLimit = r.clamp_limit;
  // Match the CANN provider's queue-bounded probability-gradient tiling.
  // A full row avoids per-chunk Vector-to-Scalar reduction synchronization.
  // If a row exceeds the input queue, keep one token per batch: the provider's
  // multi-chunk fallback has one scalar accumulator, not one per token.
  const int64_t half_tile = tiling.tileM * tiling.tileN;
  tiling.gradWeightTileH = tiling.dimN < half_tile ? tiling.dimN : half_tile;
  const int64_t batch_tokens = half_tile / tiling.gradWeightTileH;
  tiling.gradWeightTileTokens = batch_tokens < tiling.tileM ? batch_tokens : tiling.tileM;
  SwigluBackwardGroupQuantWithDualAxisMx::SwigluBackwardGroupQuantWithDualAxisMxBase<
    bfloat16_t, fp8_e4m3fn_t, float, TPL_MODE_ROTATE, false, Weighted, Clamp>
    op(&tiling, &pipe, r.worker_index);
  op.Init(source, gradient, probability, origin, nullptr, nullptr, grad_probability,
          row, row_scale, column, column_scale);
  op.Process();
}

__aicore__ inline void ExecuteDenseMxSwiGLUGrad(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                               GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
                                               GM_ADDR column, GM_ADDR column_scale) {
  SwigluBackwardMxQuantWithDualAxisTilingData tiling{};
  tiling.usedCoreNum = r.worker_count;
  tiling.activateLeft = 1;
  tiling.dimM = count;
  tiling.dimN = r.columns / 2;
  tiling.dimGradX = r.columns;
  tiling.numGroups = tiling.dimBatch = 1;
  tiling.blockW = r.block_columns;
  tiling.splitBlockH = r.block_rows;
  tiling.dimNBlockNum = MxQuantCeil(tiling.dimN, tiling.blockW);
  tiling.dimNTail = (tiling.dimN - 1) % tiling.blockW + 1;
  SwigluBackwardMxQuantWithDualAxis::SwigluBackwardMxQuantWithDualAxisBase<
    bfloat16_t, fp8_e4m3fn_t, TPL_MODE_ROTATE, AscendC::RoundMode::CAST_RINT, 1, TPL_NO_GROUP_INDEX>
    op(&tiling, &pipe, r.worker_index);
  op.Init(source, gradient, nullptr, row, row_scale, column, column_scale);
  op.Process();
}

__aicore__ inline void ExecuteMxQuantRange(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                         GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale,
                                         int64_t expert_start, int64_t row_begin, int64_t count,
                                         GM_ADDR probability = nullptr, GM_ADDR origin = nullptr,
                                         GM_ADDR grad_probability = nullptr, GM_ADDR input_scale = nullptr) {
  if (count == 0) return;
  const int64_t start = expert_start + row_begin;
  const int64_t width = r.columns;
  const int64_t source_width = r.task_type == MX_SWIGLU_TASK ? 2 * width : width;
  source += start * source_width * (input_scale ? 1 : sizeof(bfloat16_t));
  if (input_scale) input_scale += start * (width / 32);
  if (row) row += start * width;
  column += start * width;
  if (row_scale) row_scale += start * (width / 32);
  column_scale += (expert_start / 64 + r.expert_index + row_begin / 64) * width * 2;
#if (__NPU_ARCH__ == 3510)
  const int64_t overflow_mode = AscendC::GetCtrlSpr<60, 60>();
#endif
  if (probability) {
    probability += start * sizeof(float);
    grad_probability += start * sizeof(float);
    origin += start * (r.task_type == MX_SWIGLU_TASK ? width : width / 2) * sizeof(bfloat16_t);
  }
  AscendC::TPipe pipe;
  if (r.task_type == MX_QUANT_TASK) {
    DynamicMxQuantWithDualAxisTilingData tiling{};
    tiling.totalCoreNum = tiling.usedCoreNum = r.worker_count;
    tiling.roundMode = 4;
    tiling.dstType = MX_FP8_E4M3FN_GE_TYPE;
    tiling.scaleAlg = 1;
    tiling.blockSize = 32;
    tiling.dim0 = 1;
    tiling.dimNeg2 = count;
    tiling.dimNeg1 = width;
    tiling.blockW = r.block_columns;
    tiling.splitBlockH = r.block_rows;
    tiling.dimNeg2Tail = (count - 1) % r.block_rows + 1;
    tiling.dimNeg1Tail = (width - 1) % r.block_columns + 1;
    tiling.dimNeg2SplitBlockNum = MxQuantCeil(count, r.block_rows);
    tiling.dimNeg1BlockNum = MxQuantCeil(width, r.block_columns);
    tiling.blockCountPerBatch = tiling.dimNeg2SplitBlockNum * tiling.dimNeg1BlockNum;
    tiling.headCoreNum = tiling.blockCountPerBatch % r.worker_count;
    tiling.blockPerHeadCore = MxQuantCeil(tiling.blockCountPerBatch, r.worker_count);
    tiling.blockPerTailCore = tiling.blockCountPerBatch / r.worker_count;
    tiling.dimNeg2IsOdd = MxQuantCeil(count, 32) % 2;
    tiling.scale1ColCountPerBatch = width / 32;
    tiling.scale2RowCountPerBatch = MxQuantCeil(count, 64) * 2;
    DynamicMxQuantWithDualAxis::DynamicMxQuantWithDualAxisBase<
      bfloat16_t, fp8_e4m3fn_t, fp8_e4m3fn_t, AscendC::RoundMode::CAST_RINT, 1>
      op(&tiling, &pipe, r.worker_index);
#ifdef HMC_MX_INDEXED_BACKWARD
    if (input_scale) op.BindRowMxInput(source, input_scale);
#endif
    op.Init(source, row, row_scale, column, column_scale, input_scale != nullptr);
    op.Process();
  } else if (r.task_type == MX_SWIGLU_TASK) {
    if (r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLU<true>(r, pipe, count, source, row, row_scale, column, column_scale, probability, origin);
    } else {
      ExecuteMxSwiGLU<false>(r, pipe, count, source, row, row_scale, column, column_scale, probability, origin);
    }
  } else {
    gradient += start * (width / 2) * sizeof(bfloat16_t);
    if (r.dense_swiglu_grad) {
      ExecuteDenseMxSwiGLUGrad(r, pipe, count, source, gradient, row, row_scale, column, column_scale);
    } else if (probability) {
      if (r.clamp_limit > 0.0f)
        ExecuteMxSwiGLUGrad<true, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale,
                                      probability, origin, grad_probability);
      else
        ExecuteMxSwiGLUGrad<false, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale,
                                       probability, origin, grad_probability);
    } else if (r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLUGrad<true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale);
    } else {
      ExecuteMxSwiGLUGrad<false>(r, pipe, count, source, gradient, row, row_scale, column, column_scale);
    }
  }
#if (__NPU_ARCH__ == 3510)
  AscendC::SetCtrlSpr<60, 60>(overflow_mode);
#endif
}

__aicore__ inline void ExecuteMxQuant(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                     GM_ADDR group_list, GM_ADDR row, GM_ADDR row_scale,
                                     GM_ADDR column, GM_ADDR column_scale,
                                     int64_t row_begin, int64_t row_count,
                                     GM_ADDR probability, GM_ADDR origin,
                                     GM_ADDR grad_probability, uint64_t origin_rows, GM_ADDR input_scale = nullptr) {
  AscendC::GlobalTensor<int64_t> groups;
  groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(group_list));
  groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  const int64_t start = r.expert_index == 0 ? 0 : groups.GetValue(r.expert_index - 1);
  const int64_t end = groups.GetValue(r.expert_index);
  const int64_t count = end - start;
  if (probability && (start < 0 || count < 0 || static_cast<uint64_t>(end) > origin_rows ||
                      static_cast<uint64_t>(end) > r.probability_stride)) {
    AscendC::Trap();
    return;
  }
  if (row_count == -1 && row_begin == 0) {
    row_count = count;
  } else if (row_begin < 0 || row_count < 0 || row_begin > count || row_count > count - row_begin ||
             row_begin % 64 != 0 || (row_count % 64 != 0 && row_count != count - row_begin)) {
    AscendC::Trap();
    return;
  }
  ExecuteMxQuantRange(r, source, gradient, row, row_scale, column, column_scale,
                      start, row_begin, row_count, probability, origin, grad_probability, input_scale);
}

__aicore__ inline void ExecuteMxQuantTask(const MulticoreRuntime::TaskDesc& task, GM_ADDR* input_list,
                                        const __gm__ MxLaunchDescriptor* launch,
                                        int64_t row_begin = 0, int64_t row_count = -1) {
  const bool backward = static_cast<uint32_t>(task.task_type) == MX_SWIGLU_GRAD_TASK;
  // Two-output restoration keeps only packed column data and scale. Gradient tasks need both axes.
  const bool column_only = task.num_outputs == 2;
  if ((task.num_outputs != 4 && !column_only) || (backward && column_only)) {
    AscendC::Trap();
    return;
  }
  const bool requantize = IsQuantizedBackward(launch->version) &&
      task.task_type == MulticoreRuntime::TaskType::TASK_MX_QUANT && task.num_inputs == 4;
  const uint32_t group_slot = backward || requantize ? 2 : 1;
  AscendC::GlobalTensor<uint64_t> records;
  records.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
    input_list[task.inputs[group_slot + 1].input_position]));
  MxQuantDescriptor record;
  auto values = reinterpret_cast<uint64_t*>(&record);
  for (uint32_t index = 0; index < sizeof(record) / sizeof(uint64_t); ++index)
    values[index] = records.GetValue(task.extra_value_0 * (sizeof(record) / sizeof(uint64_t)) + index);
  if (!IsMxQuantDescriptorValid(record) || record.task_type != static_cast<uint32_t>(task.task_type)) {
    AscendC::Trap();
    return;
  }
  GM_ADDR probability = nullptr;
  GM_ADDR origin = nullptr;
  GM_ADDR grad_probability = nullptr;
  if (record.probability_position) {
    const uint32_t p = record.probability_position, y = record.origin_position;
    const int64_t origin_width = backward ? record.columns / 2 : record.columns;
    if (p >= launch->buffer_count || y >= launch->buffer_count ||
        record.probability_stride > launch->buffer_bytes[p] / (4 * sizeof(float)) ||
        launch->buffer_bytes[y] / (origin_width * sizeof(bfloat16_t)) == 0) {
      AscendC::Trap();
      return;
    }
    const auto stride = record.probability_stride;
    probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 1);
    grad_probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 2);
    origin = input_list[y];
  }
  ExecuteMxQuant(record, input_list[task.inputs[0].input_position],
    backward ? input_list[task.inputs[1].input_position] : nullptr,
    input_list[task.inputs[group_slot].input_position],
    column_only ? nullptr : input_list[task.outputs[0].input_position],
    column_only ? nullptr : input_list[task.outputs[1].input_position],
    input_list[task.outputs[column_only ? 0 : 2].input_position],
    input_list[task.outputs[column_only ? 1 : 3].input_position], row_begin, row_count,
    probability, origin, grad_probability,
    probability ? launch->buffer_bytes[record.origin_position] /
                  ((backward ? record.columns / 2 : record.columns) * sizeof(bfloat16_t)) : 0,
    requantize ? input_list[task.inputs[1].input_position] : nullptr);
}
}  // namespace MulticoreMx
#endif

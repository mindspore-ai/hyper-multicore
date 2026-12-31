// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef HYPER_MULTICORE_MX_QUANT_WORKER_H_
#define HYPER_MULTICORE_MX_QUANT_WORKER_H_
// Shared packed-axis binding for grouped quant, SwiGLU+quant and gradient+quant.

#include "kernel_operator.h"
#include "runtime/runtime_config.hpp"
#include "common/mega_moe/contracts/mx_quant_descriptor.h"
#include "common/mega_moe/contracts/mx_row_wave.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/probability_workspace.h"
#define HYPER_MULTICORE_MX_LOGICAL_VECTOR
#ifndef TPL_SCALE_ALG_0
#define TPL_SCALE_ALG_0 0
#endif
#ifdef HMC_MX_INDEXED_FORWARD
#include "mxfp8_quant_x_row.h"
#endif
#include "dynamic_mx_quant_with_dual_axis/arch35/dynamic_mx_quant_with_dual_axis_base.h"
#include "weighted_swiglu_fp32.h"
#include "swiglu_backward_group_quant_with_dual_axis/arch35/swiglu_backward_group_quant_with_dual_axis_regbase.h"
#include "swiglu_backward_mx_quant_with_dual_axis/arch35/swiglu_backward_mx_quant_with_dual_axis_regbase.h"


namespace MulticoreMx {
__aicore__ inline int64_t MxQuantCeil(int64_t value, int64_t block) {
  return (value + block - 1) / block;
}

// PAIRED_ROW is internal. The wire stores ROW and a flag above the two wave bytes.
enum class MxQuantAxes : uint32_t { DUAL, ROW, COLUMN, PAIRED_ROW };
constexpr uint32_t MX_PAIRED_ROWS = 1U << 25;

template <typename Descriptor>
__aicore__ inline void MxSwiGLUTiling(SwigluGroupQuantMxTilingData& tiling,
                                           const Descriptor& r, int64_t count) {
  const int64_t width = r.columns;
  tiling.usedCoreNum = r.worker_count;
  tiling.activateLeft = 1;
  tiling.dimM = count;
  tiling.dimN = width;
  tiling.numGroups = 1;
  tiling.dimNBlockNum = MxQuantCeil(width, SwigluGroupQuantMx::ONCE_ROW_LEN);
  tiling.dimNTail = (width - 1) % SwigluGroupQuantMx::ONCE_ROW_LEN + 1;
}

template <bool Clamp, typename AxisPolicy = SwigluGroupQuantMx::DualAxisPolicy>
__aicore__ inline void ExecuteMxSwiGLU(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                      GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                      GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability, GM_ADDR origin) {
  SwigluGroupQuantMxTilingData tiling{};
  MxSwiGLUTiling(tiling, r, count);
  SwigluGroupQuantMx::SwigluGroupQuantMxKernel<
    bfloat16_t, fp8_e4m3fn_t, TPL_MODE_ROTATE, AscendC::RoundMode::CAST_RINT, 1,
    TPL_NO_GROUP_INDEX, true, Clamp, AxisPolicy>
    op(&tiling, &pipe, r.clamp_limit, 1.0f, 0.0f, (Clamp ? MX_HAS_CLAMP : 0U) |
        (probability ? MX_HAS_WEIGHT | MX_OUTPUT_ORIGIN : 0U),
       2U, r.worker_index);
  op.Init(source, probability, nullptr, row, row_scale, column, column_scale, origin);
  op.Process();
}

template <bool Clamp>
__aicore__ inline void ExecuteMxSwiGLUAxes(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                          GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                          GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability,
                                          GM_ADDR origin, MxQuantAxes axes) {
#ifdef HMC_MX_INDEXED_FORWARD
  if (axes == MxQuantAxes::ROW) {
    ExecuteMxSwiGLU<Clamp, SwigluGroupQuantMx::SingleAxisPolicy>(
        r, pipe, count, source, row, row_scale, nullptr, nullptr, probability, origin);
    return;
  }
#endif
#ifdef HMC_MX_INDEXED_BACKWARD
  if (axes == MxQuantAxes::COLUMN) {
    ExecuteMxSwiGLU<Clamp, SwigluGroupQuantMx::ColumnAxisPolicy>(
        r, pipe, count, source, nullptr, nullptr, column, column_scale, probability, origin);
    return;
  }
#endif
  ExecuteMxSwiGLU<Clamp>(r, pipe, count, source, row, row_scale, column, column_scale, probability, origin);
}

template <typename Descriptor>
__aicore__ inline void MxSwiGLUGradTiling(SwigluBackwardGroupQuantWithDualAxisMxTilingData& tiling,
                                           const Descriptor& r, int64_t count) {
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
}

template <bool Clamp, bool Weighted, typename Origin>
__aicore__ inline __attribute__((noinline)) void RunMxSwiGLUGrad(
    const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
    GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
    GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability,
    GM_ADDR origin, GM_ADDR grad_probability) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  MxSwiGLUGradTiling(tiling, r, count);
  if constexpr (Weighted) {
    using SwigluBackwardGroupQuantWithDualAxisMx::DB_BUFFER;
    using SwigluBackwardGroupQuantWithDualAxisMx::UB_BLOCK_SIZE;
    // Match CANN's dP reduction order: double-buffered dA and origin, FP32 products and output queue.
    constexpr int64_t bytes_per_column = DB_BUFFER * (sizeof(bfloat16_t) + sizeof(Origin)) + sizeof(float);
    const int64_t row_bytes = tiling.dimN * bytes_per_column + DB_BUFFER * UB_BLOCK_SIZE;
    const int64_t queue_elements = tiling.tileM * tiling.tileN;
    tiling.gradWeightTileH = row_bytes <= AscendC::GetUBSizeInBytes() ? tiling.dimN : queue_elements;
    // Batch only within the existing input queue. Wider rows reuse the UB one row at a time.
    const int64_t rows = tiling.dimN > queue_elements ? 1 : queue_elements / tiling.dimN;
    tiling.gradWeightTileTokens = rows < tiling.tileM ? rows : tiling.tileM;
  }
  SwigluBackwardGroupQuantWithDualAxisMx::SwigluBackwardGroupQuantWithDualAxisMxBase<
    bfloat16_t, fp8_e4m3fn_t, float, TPL_MODE_ROTATE, false, Weighted, Clamp, Origin>
    op(&tiling, &pipe, r.worker_index);
  op.Init(source, gradient, probability, origin, nullptr, nullptr, grad_probability,
          row, row_scale, column, column_scale);
  op.Process();
}

template <bool Clamp, bool Weighted = false>
__aicore__ inline void ExecuteMxSwiGLUGrad(
    const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
    GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
    GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability = nullptr,
    GM_ADDR origin = nullptr, GM_ADDR grad_probability = nullptr) {
  if (r.fp32_swiglu) {
    RunMxSwiGLUGrad<Clamp, Weighted, float>(
        r, pipe, count, source, gradient, row, row_scale, column, column_scale, probability, origin, grad_probability);
  } else {
    RunMxSwiGLUGrad<Clamp, Weighted, bfloat16_t>(
        r, pipe, count, source, gradient, row, row_scale, column, column_scale, probability, origin, grad_probability);
  }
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

__aicore__ inline void ExecuteMxSwiGLUGradRange(const MxQuantDescriptor& r, AscendC::TPipe& pipe,
    int64_t count, GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale, GM_ADDR column,
    GM_ADDR column_scale, GM_ADDR probability, GM_ADDR origin, GM_ADDR grad_probability) {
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

template <typename Descriptor>
__aicore__ inline __attribute__((noinline)) void ExecuteMxDualAxisRange(
    const Descriptor& r, AscendC::TPipe& pipe, GM_ADDR source,
    GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale, GM_ADDR input_scale,
    int64_t count, int64_t width, MxQuantAxes axes) {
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
  #if defined(HMC_MX_INDEXED_FORWARD) || defined(HMC_MX_INDEXED_BACKWARD)
      if (input_scale) op.BindRowMxInput(source, input_scale);
  #endif
      op.Init(source, row, row_scale, column, column_scale, input_scale != nullptr || axes == MxQuantAxes::COLUMN);
      op.Process();
}

__aicore__ inline void ExecuteMxSwiGLUForwardRange(const MxQuantDescriptor& r, AscendC::TPipe& pipe,
    int64_t count, GM_ADDR source, GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale,
    GM_ADDR probability, GM_ADDR origin, MxQuantAxes axes) {
  if (r.fp32_swiglu) {
    const bool paired = axes == MxQuantAxes::PAIRED_ROW;
    weighted::Run(pipe, count, r.columns, r.worker_index, r.worker_count, r.clamp_limit,
                  source, probability, (paired || axes == MxQuantAxes::ROW) ? nullptr : origin,
                  row, row_scale, column, column_scale, paired);
  } else if (r.clamp_limit > 0.0f) {
    ExecuteMxSwiGLUAxes<true>(r, pipe, count, source, row, row_scale, column, column_scale,
                                probability, origin, axes);
  } else {
    ExecuteMxSwiGLUAxes<false>(r, pipe, count, source, row, row_scale, column, column_scale,
                                probability, origin, axes);
  }
}

__aicore__ inline void OffsetMxQuantOutputs(const MxQuantDescriptor& r, int64_t expert_start, int64_t row_begin,
    GM_ADDR& row, GM_ADDR& row_scale, GM_ADDR& column, GM_ADDR& column_scale) {
  const int64_t start = expert_start + row_begin;
  const int64_t width = r.columns;
  if (row) row += start * width;
  if (column) column += start * width;
  if (row_scale) row_scale += start * (width / 32);
  if (column_scale) column_scale += (expert_start / 64 + r.expert_index + row_begin / 64) * width * 2;
}

__aicore__ inline void ExecuteMxQuantRange(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                         GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale,
                                         int64_t expert_start, int64_t row_begin, int64_t count, MxQuantAxes axes,
                                         uint32_t row_quant_ub_bytes,
                                         GM_ADDR probability = nullptr, GM_ADDR origin = nullptr,
                                         GM_ADDR grad_probability = nullptr, GM_ADDR input_scale = nullptr) {
  if (count == 0) return;
  const int64_t start = expert_start + row_begin;
  const int64_t width = r.columns;
  const int64_t source_width = r.task_type == MX_SWIGLU_TASK ? 2 * width : width;
  source += start * source_width * (input_scale ? 1 : sizeof(bfloat16_t));
  if (input_scale) input_scale += start * (width / 32);
  OffsetMxQuantOutputs(r, expert_start, row_begin, row, row_scale, column, column_scale);
#if (__NPU_ARCH__ == 3510)
  const int64_t overflow_mode = AscendC::GetCtrlSpr<60, 60>();
#endif
  if (probability) {
    probability += start * sizeof(float);
    if (grad_probability) grad_probability += start * sizeof(float);
    origin += start * (r.task_type == MX_SWIGLU_TASK ? width : width / 2) * MxOriginBytes(r);
  }
#ifdef HMC_MX_INDEXED_FORWARD
  if (r.task_type == MX_QUANT_TASK && axes == MxQuantAxes::ROW) {
    if (row_quant_ub_bytes < 4096) AscendC::Trap();
    QuantizeMxRows(source, row, row_scale, count, width, r.worker_index, r.worker_count, row_quant_ub_bytes);
    return;
  }
#endif
  AscendC::TPipe pipe;
  if (r.task_type == MX_QUANT_TASK) {
    ExecuteMxDualAxisRange(r, pipe, source, row, row_scale, column, column_scale, input_scale, count, width, axes);
  } else if (r.task_type == MX_SWIGLU_TASK) {
    ExecuteMxSwiGLUForwardRange(r, pipe, count, source, row, row_scale, column, column_scale,
                               probability, origin, axes);
  } else {
    gradient += start * (width / 2) * sizeof(bfloat16_t);
    ExecuteMxSwiGLUGradRange(r, pipe, count, source, gradient, row, row_scale, column, column_scale,
                             probability, origin, grad_probability);
  }
#if (__NPU_ARCH__ == 3510)
  AscendC::SetCtrlSpr<60, 60>(overflow_mode);
#endif
}

__aicore__ inline bool IsMxQuantRangeValid(int64_t begin, int64_t rows, int64_t total) {
  if (begin < 0 || rows < 0 || begin > total || rows > total - begin) return false;
  // Only the final range may end inside a column-scale group.
  return begin % 64 == 0 && (rows % 64 == 0 || rows == total - begin);
}

__aicore__ inline void ExecuteMxQuant(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                     GM_ADDR group_list, GM_ADDR row, GM_ADDR row_scale,
                                     GM_ADDR column, GM_ADDR column_scale,
                                     int64_t row_begin, int64_t row_count, MxQuantAxes axes,
                                     uint32_t row_quant_ub_bytes, GM_ADDR probability, GM_ADDR origin,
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
  } else if (!IsMxQuantRangeValid(row_begin, row_count, count)) {
    AscendC::Trap();
    return;
  }
  ExecuteMxQuantRange(r, source, gradient, row, row_scale, column, column_scale,
                      start, row_begin, row_count, axes, row_quant_ub_bytes,
                      probability, origin, grad_probability, input_scale);
}

// Whole-expert and Wave queues share the quantization provider.
__aicore__ inline bool BindMxQuantProbabilities(const MxQuantDescriptor& record, GM_ADDR* input_list,
    const __gm__ MxLaunchDescriptor* launch, bool backward, GM_ADDR& probability,
    GM_ADDR& origin, GM_ADDR& grad_probability) {
  if (record.probability_position) {
    const uint32_t p = record.probability_position, y = record.origin_position;
    const int64_t origin_width = backward ? record.columns / 2 : record.columns;
    if (p >= launch->buffer_count || y >= launch->buffer_count ||
        record.probability_stride > launch->buffer_bytes[p] / (4 * sizeof(float)) ||
        launch->buffer_bytes[y] / (origin_width * MxOriginBytes(record)) == 0) {
      AscendC::Trap();
      return false;
    }
    const auto stride = record.probability_stride;
    probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 1);
    grad_probability = MulticoreRuntime::ProbabilityPlane(input_list[p], stride, 2);
    origin = input_list[y];
  }
  return true;
}

__aicore__ inline bool ValidateMxQuantPorts(const MulticoreRuntime::TaskDesc& task, MxQuantAxes axes, bool backward) {
  if ((task.num_outputs != 4 && task.num_outputs != 2) ||
      (axes != MxQuantAxes::DUAL && task.num_outputs != 2) ||
      (backward && task.num_outputs != 4)) {
    AscendC::Trap();
    return false;
  }
  return true;
}

__aicore__ inline void RunBoundMxQuant(const MxQuantDescriptor& record, const MulticoreRuntime::TaskDesc& task,
    GM_ADDR* input_list, const __gm__ MxLaunchDescriptor* launch, uint32_t group_slot, bool backward, bool column_only,
    bool row_only, bool requantize, int64_t row_begin, int64_t row_count, MxQuantAxes axes,
    GM_ADDR probability, GM_ADDR origin, GM_ADDR grad_probability) {
  if (row_only && record.task_type == MX_SWIGLU_TASK && (task.extra_value_1 & MX_PAIRED_ROWS)) {
    axes = MxQuantAxes::PAIRED_ROW;
  }
  ExecuteMxQuant(record, input_list[task.inputs[0].input_position],
    backward ? input_list[task.inputs[1].input_position] : nullptr,
    input_list[task.inputs[group_slot].input_position],
    column_only ? nullptr : input_list[task.outputs[0].input_position],
    column_only ? nullptr : input_list[task.outputs[1].input_position],
    row_only ? nullptr : input_list[task.outputs[column_only ? 0 : 2].input_position],
    row_only ? nullptr : input_list[task.outputs[column_only ? 1 : 3].input_position], row_begin, row_count,
    axes, launch->source_quant_ub_bytes, probability, origin, grad_probability,
    probability ? launch->buffer_bytes[record.origin_position] /
                  ((backward ? record.columns / 2 : record.columns) * MxOriginBytes(record)) : 0,
    requantize ? input_list[task.inputs[1].input_position] : nullptr);
}

__aicore__ inline bool ResolveMxQuantWave(const MxQuantDescriptor& record, GM_ADDR groups_addr,
                                         uint32_t wave_idx_plus1, uint32_t wave_count, uint32_t cubes,
                                         int64_t& row_begin, int64_t& row_count) {
  if (wave_count < 2 || wave_count > MX_GMM_WAVE_MAX || wave_idx_plus1 == 0 || wave_idx_plus1 > wave_count) {
    AscendC::Trap();
    return false;
  }
  AscendC::GlobalTensor<int64_t> groups;
  groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groups_addr));
  groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  const int64_t start = record.expert_index == 0 ? 0 : groups.GetValue(record.expert_index - 1);
  const int64_t end = groups.GetValue(record.expert_index);
  if (end < start) {
    AscendC::Trap();
    return false;
  }
  uint64_t rel_begin = 0, rel_end = 0;
  MxRowWaveSlice(static_cast<uint64_t>(end - start), wave_idx_plus1 - 1U, wave_count, cubes, rel_begin, rel_end);
  row_begin = static_cast<int64_t>(rel_begin);
  row_count = static_cast<int64_t>(rel_end - rel_begin);
  return row_count != 0;
}

__aicore__ inline bool LoadMxQuantPartition(const MulticoreRuntime::TaskDesc& task, GM_ADDR* input_list,
    const __gm__ MxLaunchDescriptor* launch, uint32_t group_slot, MxQuantDescriptor& record,
    int64_t& row_begin, int64_t& row_count) {
  if (task.num_inputs <= group_slot + 1 ||
      task.extra_value_0 >= launch->buffer_bytes[task.inputs[group_slot + 1].input_position] / sizeof(record)) {
    AscendC::Trap();
    return false;
  }
  AscendC::GlobalTensor<uint64_t> records;
  records.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
    input_list[task.inputs[group_slot + 1].input_position]));
  auto values = reinterpret_cast<uint64_t*>(&record);
  for (uint32_t index = 0; index < sizeof(record) / sizeof(uint64_t); ++index)
    values[index] = records.GetValue(task.extra_value_0 * (sizeof(record) / sizeof(uint64_t)) + index);
  if (!IsMxQuantDescriptorValid(record) || record.task_type != static_cast<uint32_t>(task.task_type)) {
    AscendC::Trap();
    return false;
  }
  const uint32_t wave_idx_plus1 = (task.extra_value_1 >> 8) & 0xFFU;
  const uint32_t wave_count = (task.extra_value_1 >> 16) & 0xFFU;
  if (wave_count > 0) {
    if (!ResolveMxQuantWave(record, input_list[task.inputs[group_slot].input_position], wave_idx_plus1, wave_count,
                            launch->cube_count, row_begin, row_count)) return false;
  } else if (task.task_split_value > 1) {
    const uint64_t columns = static_cast<uint64_t>(record.columns) * (task.task_type ==
        MulticoreRuntime::TaskType::TASK_MX_SWIGLU_QUANT ? 2 : 1);
    row_begin = task.inputs[0].base_ptr_offset / columns;
    row_count = task.task_split_value - 1;
  }
  return true;
}

#ifdef HMC_MX_INDEXED_BACKWARD
}  // namespace MulticoreMx
#include "mx_replay_gradient.h"
namespace MulticoreMx {
#endif

__aicore__ static __attribute__((noinline)) void ExecuteMxQuantTask(
    const MulticoreRuntime::TaskDesc& task, GM_ADDR* input_list, const __gm__ MxLaunchDescriptor* launch,
    int64_t row_begin = 0, int64_t row_count = -1) {
  const bool backward = static_cast<uint32_t>(task.task_type) == MX_SWIGLU_GRAD_TASK;
  const uint32_t packed_wave = task.extra_value_1;
  const auto axes = static_cast<MxQuantAxes>(packed_wave & 0xFFU);
  const bool row_only = axes == MxQuantAxes::ROW;
  // Saved and replayed input columns use the same packed group layout.
  const bool column_only = task.num_outputs == 2 && !row_only;
  if (!ValidateMxQuantPorts(task, axes, backward)) return;
  // MX row input carries an extra scale port before the group list and descriptor table.
  const bool requantize = task.task_type == MulticoreRuntime::TaskType::TASK_MX_QUANT && task.num_inputs == 4;
  const uint32_t group_slot = backward || requantize ? 2 : 1;
  MxQuantDescriptor record;
  if (!LoadMxQuantPartition(task, input_list, launch, group_slot, record, row_begin, row_count)) return;
  GM_ADDR probability = nullptr;
  GM_ADDR origin = nullptr;
  GM_ADDR grad_probability = nullptr;
  if (!BindMxQuantProbabilities(record, input_list, launch, backward, probability, origin, grad_probability)) return;
#ifdef HMC_MX_INDEXED_BACKWARD
  // If UB is smaller, both tags retain the original COLUMN and DUAL producers and full fences.
  if ((packed_wave & weighted::kReplayGradient) && AscendC::GetUBSizeInBytes() >= weighted::kReplayGradientUb) {
    if (row_begin != 0 || row_count != -1 || !weighted::ValidReplayTask(task, record, launch)) {
      AscendC::Trap();
      return;
    }
    weighted::RunReplay(record, input_list, launch, probability, origin, grad_probability);
    return;
  }
#endif
  RunBoundMxQuant(record, task, input_list, launch, group_slot, backward, column_only, row_only,
                  requantize, row_begin, row_count, axes, probability, origin, grad_probability);
}
}  // namespace MulticoreMx
#endif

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
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/probability_workspace.h"
#include "swi_glu_bf16.hpp"
#include "common/mega_moe/adapters/arch35/swiglu/bf16_grad_worker.h"
#include "common/mega_moe/routing_probabilities.h"
#define HYPER_MULTICORE_MX_LOGICAL_VECTOR
#ifndef TPL_SCALE_ALG_0
#define TPL_SCALE_ALG_0 0
#endif
#ifdef HMC_MX_INDEXED_FORWARD
#include "mxfp8_quant_x_row.h"
#endif
#include "dynamic_mx_quant_with_dual_axis/arch35/dynamic_mx_quant_with_dual_axis_base.h"
#include "swiglu_group_quant_with_dual_axis/arch35/swiglu_group_quant_mx_kernel.h"
#include "swiglu_backward_group_quant_with_dual_axis/arch35/swiglu_backward_group_quant_with_dual_axis_regbase.h"
#include "swiglu_backward_mx_quant_with_dual_axis/arch35/swiglu_backward_mx_quant_with_dual_axis_regbase.h"


namespace MulticoreMx {
__aicore__ inline int64_t MxQuantCeil(int64_t value, int64_t block) {
  return (value + block - 1) / block;
}

enum class MxQuantAxes : uint32_t { DUAL, ROW, COLUMN };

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

template <bool Clamp, bool Weighted = false>
__aicore__ inline __attribute__((noinline)) void ExecuteMxSwiGLUGrad(
    const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
    GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
    GM_ADDR column, GM_ADDR column_scale, GM_ADDR probability = nullptr,
    GM_ADDR origin = nullptr, GM_ADDR grad_probability = nullptr) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  MxSwiGLUGradTiling(tiling, r, count);
  if constexpr (Weighted) {
    using SwigluBackwardGroupQuantWithDualAxisMx::DB_BUFFER;
    using SwigluBackwardGroupQuantWithDualAxisMx::UB_BLOCK_SIZE;
    // Match CANN's dP reduction order: two double-buffered BF16 inputs, FP32 products and output queue.
    constexpr int64_t bytes_per_column = 2 * DB_BUFFER * sizeof(bfloat16_t) + sizeof(float);
    const int64_t row_bytes = tiling.dimN * bytes_per_column + DB_BUFFER * UB_BLOCK_SIZE;
    const int64_t queue_elements = tiling.tileM * tiling.tileN;
    tiling.gradWeightTileH = row_bytes <= AscendC::GetUBSizeInBytes() ? tiling.dimN : queue_elements;
    // Batch only within the existing input queue. Wider rows reuse the UB one row at a time.
    const int64_t rows = tiling.dimN > queue_elements ? 1 : queue_elements / tiling.dimN;
    tiling.gradWeightTileTokens = rows < tiling.tileM ? rows : tiling.tileM;
  }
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
  if (r.clamp_limit > 0.0f) {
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
    grad_probability += start * sizeof(float);
    origin += start * (r.task_type == MX_SWIGLU_TASK ? width : width / 2) * sizeof(bfloat16_t);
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

}  // namespace MulticoreMx
#include "common/mega_moe/indexed_activation.h"
#endif

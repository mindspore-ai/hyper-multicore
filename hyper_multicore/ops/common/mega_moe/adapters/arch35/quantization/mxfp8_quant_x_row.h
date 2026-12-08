// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "dynamic_mx_quant/arch35/dynamic_mx_quant_tail_axis_fp8.h"

namespace MulticoreMx {
__aicore__ inline void QuantizeXRow(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                  uint32_t lane, uint32_t workers) {
  using namespace AscendC;
  const uint32_t hidden_slot = launch->buffer_count - MX_QUANT_X_ROW_OPERANDS;
  const uint32_t scale_slot = hidden_slot + 1;
  const uint64_t width = launch->hidden;
  const uint64_t source_bytes = launch->buffer_bytes[hidden_slot];
  if (width == 0 || width % 64 != 0 || source_bytes % (width * sizeof(bfloat16_t)) != 0 ||
      launch->quant_x_row_ub_bytes < 4096) Trap();
  const uint64_t rows = source_bytes / (width * sizeof(bfloat16_t));
  const uint64_t planned_elements = launch->local_tokens * width;
  if (rows > static_cast<uint64_t>(launch->local_tokens) ||
      launch->buffer_bytes[MX_FORWARD_SOURCE_Q] != planned_elements ||
      launch->buffer_bytes[scale_slot] != planned_elements / 32) Trap();
  const uint64_t rows_per_worker = (rows + workers - 1) / workers;
  const uint64_t row_start = lane * rows_per_worker;
  if (row_start >= rows) return;
  const uint64_t active = (rows + rows_per_worker - 1) / rows_per_worker;

  DynamicMxQuantTailAxisTilingData tiling{};
  tiling.roundMode = 4;  // CANN RINT
  tiling.blockSize = 32;
  tiling.totalCoreNum = workers;
  tiling.usedCoreNum = active;
  tiling.rowTileNum = active;
  tiling.colTileNum = 1;
  tiling.rowNum = rows;
  tiling.colNum = width;
  tiling.colTailLen = width;
  tiling.rowNormalBlockNum = rows_per_worker;
  tiling.rowTailLen = rows - (active - 1) * rows_per_worker;
  // Match the provider's double-buffered BF16-to-FP8 UB sizing.
  constexpr uint32_t kUbReserve = 2048;
  constexpr uint32_t kGroupsPerTile = 8;
  constexpr uint32_t kBytesPerTile = 256 * (2 * sizeof(bfloat16_t) + 2) +
                                     kGroupsPerTile * 2 * (sizeof(bfloat16_t) + 1 + sizeof(uint16_t));
  tiling.maxUbBlockNum = (launch->quant_x_row_ub_bytes - kUbReserve) / kBytesPerTile * kGroupsPerTile;
  const int64_t overflow_mode = GetCtrlSpr<60, 60>();
  {
    DynamicMxQuant::DynamicMxQuantTailAxisFP8<bfloat16_t, fp8_e4m3fn_t, 1> quant;
    quant.Init(inputs[hidden_slot], inputs[MX_FORWARD_SOURCE_Q], inputs[scale_slot], &tiling, lane);
    quant.Process();
    PipeBarrier<PIPE_ALL>();
  }
  SetCtrlSpr<60, 60>(overflow_mode);
}
}  // namespace MulticoreMx

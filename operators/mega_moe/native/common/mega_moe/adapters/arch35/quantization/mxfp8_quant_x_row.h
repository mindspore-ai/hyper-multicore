// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "dynamic_mx_quant/arch35/dynamic_mx_quant_tail_axis_fp8.h"
#include "simt_api/asc_simt.h"

namespace MulticoreMx {
template <typename Word, uint32_t LanesPerRow>
__simt_vf__ __launch_bounds__(128) inline void PackPullScales(
    __gm__ Word *packed, const __gm__ Word *scale, const __gm__ int32_t *mapping,
    uint32_t row_start, uint32_t rows, uint32_t top_k, uint32_t words) {
  for (uint32_t row = threadIdx.x / LanesPerRow; row < rows; row += 128 / LanesPerRow) {
    const uint64_t token = row_start + row;
    const auto row_scale = scale + token * words;
    for (uint32_t word = threadIdx.x % LanesPerRow; word < words; word += LanesPerRow) {
      const Word value = row_scale[word];
      for (uint32_t k = 0; k < top_k; ++k) {
        const uint64_t destination = mapping[token * top_k + k];
        packed[destination * words + word] = value;
      }
    }
  }
  asc_threadfence();
}

template <typename Word, uint32_t LanesPerRow>
__aicore__ inline void PackScaleRows(GM_ADDR packed, GM_ADDR source, GM_ADDR mapping,
                                     uint32_t start, uint32_t rows, uint32_t top_k, uint32_t row_bytes) {
  asc_vf_call<PackPullScales<Word, LanesPerRow>>(dim3(128), reinterpret_cast<__gm__ Word *>(packed),
      reinterpret_cast<const __gm__ Word *>(source), reinterpret_cast<const __gm__ int32_t *>(mapping),
      start, rows, top_k, row_bytes / sizeof(Word));
}

__aicore__ inline uint64_t QuantizeMxRows(GM_ADDR source, GM_ADDR row, GM_ADDR scale,
                                         uint64_t rows, uint64_t width, uint32_t lane,
                                         uint32_t workers, uint32_t ub_bytes) {
  using AscendC::GetCtrlSpr;
  using AscendC::PipeBarrier;
  using AscendC::SetCtrlSpr;
  const uint64_t rows_per_worker = (rows + workers - 1) / workers;
  const uint64_t row_start = lane * rows_per_worker;
  if (row_start >= rows) return 0;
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
  tiling.maxUbBlockNum = (ub_bytes - kUbReserve) / kBytesPerTile * kGroupsPerTile;
  const int64_t overflow_mode = GetCtrlSpr<60, 60>();
  {
    DynamicMxQuant::DynamicMxQuantTailAxisFP8<bfloat16_t, fp8_e4m3fn_t, 1> quant;
    quant.Init(source, row, scale, &tiling, lane);
    quant.Process();
    PipeBarrier<PIPE_ALL>();
  }
  SetCtrlSpr<60, 60>(overflow_mode);
  return rows_per_worker;
}

// Pull publishes scales in route order. Each worker packs only its own completed rows.
__aicore__ inline void PackSourceScales(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                        uint32_t packed_slot, GM_ADDR scale, uint64_t rows,
                                        uint64_t start, uint64_t count) {
  using AscendC::Trap;
  if (start >= rows) return;
  const uint32_t mapping_slot = packed_slot - 1;
  const uint64_t routes = launch->buffer_bytes[mapping_slot] / sizeof(int32_t);
  const uint32_t scale_bytes = launch->hidden / 32;
  if (routes == 0 || routes % rows || routes * scale_bytes > launch->buffer_bytes[packed_slot]) Trap();
  const uint32_t live = count < rows - start ? count : rows - start;
  const uint32_t top_k = routes / rows;
  auto packed = inputs[packed_slot], mapping = inputs[mapping_slot];
  if (scale_bytes % sizeof(uint64_t) == 0) {
    PackScaleRows<uint64_t, 16>(packed, scale, mapping, start, live, top_k, scale_bytes);
  } else {
    PackScaleRows<uint16_t, 32>(packed, scale, mapping, start, live, top_k, scale_bytes);
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

#ifdef HMC_MX_INDEXED_BACKWARD
__aicore__ static __attribute__((noinline)) void PrepareReplayRows(
    GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch, uint32_t lane, uint32_t workers) {
  const uint32_t base = launch->replay_slot;
  const uint64_t width = launch->hidden;
  const auto raw_bytes = launch->buffer_bytes[base + REPLAY_HIDDEN];
  const auto bytes = launch->buffer_bytes[base + REPLAY_SOURCE];
  const uint64_t rows = bytes / width;
  if (rows > launch->local_tokens || bytes % width || (raw_bytes && raw_bytes != bytes * sizeof(bfloat16_t)) ||
      launch->buffer_bytes[base + REPLAY_SOURCE_SCALE] < bytes / 32) AscendC::Trap();
  auto scale = inputs[base + REPLAY_SOURCE_SCALE];
  const auto count = raw_bytes ? QuantizeMxRows(inputs[base + REPLAY_HIDDEN], inputs[base + REPLAY_SOURCE],
      scale, rows, width, lane, workers, launch->source_quant_ub_bytes) : (rows + workers - 1) / workers;
  if (count && !IsIndexedPush(launch->version) && launch->ep > 1)
    PackSourceScales(inputs, launch, base + REPLAY_PACKED_SCALE, scale, rows, lane * count, count);
}
#endif

__aicore__ inline uint64_t SourceRowCount(const __gm__ MxLaunchDescriptor *launch, uint64_t source_bytes,
                                          uint64_t width, uint32_t scale_slot) {
  using AscendC::Trap;
  if (width == 0 || width % 64 != 0 || source_bytes % (width * sizeof(bfloat16_t)) != 0 ||
      launch->source_quant_ub_bytes < 4096)
    Trap();
  const uint64_t rows = source_bytes / (width * sizeof(bfloat16_t));
  const uint64_t planned_elements = launch->local_tokens * width;
  if (rows > static_cast<uint64_t>(launch->local_tokens) ||
      launch->buffer_bytes[MX_FORWARD_SOURCE_Q] != planned_elements ||
      launch->buffer_bytes[scale_slot] != planned_elements / 32)
    Trap();
  return rows;
}

template <class Worker>
__aicore__ __attribute__((noinline)) void QuantizeSourceRows(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                         uint32_t lane, uint32_t workers, Worker &worker) {
  using AscendC::Trap;
  const uint32_t operands = MxOperatorOperandCount(launch->buffer_count, launch->wave_buffer);
  const uint32_t hidden_slot = operands - MX_QUANT_X_ROW_OPERANDS;
  const uint32_t scale_slot = hidden_slot + 1;
  const uint64_t width = launch->hidden;
  const uint64_t source_bytes = launch->buffer_bytes[hidden_slot];
  const uint64_t rows = SourceRowCount(launch, source_bytes, width, scale_slot);
  const uint64_t step = launch->shared_tile_rows ? launch->shared_tile_rows : rows;
  uint32_t event = launch->shared_x_event;
  // Publish local BMM readiness before packing remote scales or waiting for peers.
  for (uint64_t first = 0; first < rows; first += step) {
    const uint64_t count = step < rows - first ? step : rows - first;
    const uint64_t offset = first * width;
    const auto block = QuantizeMxRows(inputs[hidden_slot] + offset * sizeof(bfloat16_t),
        inputs[MX_FORWARD_SOURCE_Q] + offset, inputs[scale_slot] + offset / 32,
        count, width, lane, workers, launch->source_quant_ub_bytes);
    if (event) worker.PublishSharedRows(event++);
    if (block && !launch->route_event && PackedPullScaleOperands(launch)) {
      const uint64_t begin = lane * block;
      PackSourceScales(inputs, launch, PackedPullScaleSlot(launch), inputs[scale_slot], rows,
                       first + begin, block < count - begin ? block : count - begin);
    }
  }
  if (!rows && event) worker.PublishSharedRows(event);
}
}  // namespace MulticoreMx

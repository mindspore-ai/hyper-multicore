// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "indexed_gmm.h"

namespace MulticoreMx {
__aicore__ inline void ExecuteBf16BmmTask(const MulticoreRuntime::TaskDesc& task, GM_ADDR* buffers,
                                        const __gm__ MxLaunchDescriptor* launch, const MxBmmDescriptor& record) {
  const uint64_t m = record.tiling.m, n = record.tiling.n, k = record.tiling.k;
  const uint64_t x_offset = task.inputs[0].base_ptr_offset;
  const auto x_pos = task.inputs[0].input_position, w_pos = task.inputs[1].input_position;
  const auto y_pos = task.outputs[0].input_position;
  const auto transpose = record.key;
  if (transpose > 2 || (transpose == 1) != (record.output_bytes == 4)) AscendC::Trap();
  CheckMxRange(2 * x_offset, 2 * m * k, launch->buffer_bytes[x_pos]);
  CheckMxRange(0, 2 * n * k, launch->buffer_bytes[w_pos]);
  const MxGmmBuffers dense{buffers[x_pos] + 2 * x_offset, buffers[w_pos], nullptr, nullptr,
                           buffers[y_pos] + x_offset / k * n * record.output_bytes};
  const auto layout = transpose == 1 ? MxLayout::TN : (transpose == 2 ? MxLayout::NT : MxLayout::NN);
  MxGmmDescriptor projection{};
  projection.m = record.tiling.m;
  projection.n = record.tiling.n;
  projection.k = record.tiling.k;
  projection.cube_index = task.task_index;
  projection.cube_count = task.task_split_num;
  projection.layout = static_cast<uint32_t>(layout);
  projection.output_dtype = static_cast<uint32_t>(record.output_bytes == 4 ? MxOutput::FP32 : MxOutput::BF16);
  ExecuteProjection(projection, dense, true);
}

__aicore__ inline bool IsMxBmmTaskValid(const MulticoreRuntime::TaskDesc& task, const MxBmmDescriptor& record,
                                        const __gm__ MxLaunchDescriptor* launch) {
  const uint32_t lane = task.task_index, cubes = task.task_split_num;
  const uint32_t transpose = record.key & 0xf;
  return lane < cubes && cubes == launch->cube_count &&
         record.x_scale_position < launch->buffer_count && record.w_scale_position < launch->buffer_count &&
         (record.output_bytes == 2 || (record.output_bytes == 4 && transpose == 1));
}

__aicore__ inline void ExecuteMxBmmTask(const MulticoreRuntime::TaskDesc& task, GM_ADDR* buffers,
                                      const __gm__ MxLaunchDescriptor* launch) {
  if (task.num_inputs != 3 || task.num_outputs != 1) {
    AscendC::Trap();
    return;
  }
  const auto table = task.inputs[2].input_position;
  const uint64_t offset = static_cast<uint64_t>(task.extra_value_0) * sizeof(MxBmmDescriptor);
  CheckMxRange(offset, sizeof(MxBmmDescriptor), launch->buffer_bytes[table]);
  const auto* source = reinterpret_cast<const __gm__ MxBmmDescriptor*>(buffers[table] + offset);
  MxBmmDescriptor record{source->key, source->x_scale_position, source->w_scale_position, source->output_bytes, 0, {}};
  const auto* tiling_bytes = reinterpret_cast<const __gm__ uint8_t*>(&source->tiling);
  auto* local_bytes = reinterpret_cast<uint8_t*>(&record.tiling);
  for (size_t i = 0; i < sizeof(record.tiling); ++i) local_bytes[i] = tiling_bytes[i];

  if (!IsMxBmmTaskValid(task, record, launch)) {
    AscendC::Trap();
    return;
  }

  const auto y_pos = task.outputs[0].input_position;
  const uint64_t m = record.tiling.m, n = record.tiling.n, k = record.tiling.k;
  if (m == 0) return;
  if (k == 0) {
    AscendC::Trap();  // Empty weight gradients complete through a host-initialized no-op task.
    return;
  }
  const uint64_t x_offset = task.inputs[0].base_ptr_offset;
  const uint64_t row_begin = x_offset == 0 ? 0 : x_offset / k;
  const uint64_t y_stride = n * record.output_bytes;
  CheckMxRange(row_begin * y_stride, m * y_stride, launch->buffer_bytes[y_pos]);
#if HMC_INDEXED_SCALED
  if (launch->magic != INDEXED_BF16_MAGIC) {
    return ExecuteScaledBmmTask(task, buffers, launch, record);
  }
#endif
  ExecuteBf16BmmTask(task, buffers, launch, record);
}
}  // namespace MulticoreMx

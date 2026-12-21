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
#pragma once
#include "common/mega_moe/adapters/arch35/mx_matrix.h"
#include "common/mega_moe/contracts/mx_bmm_descriptor.h"
#include "common/mega_moe/adapters/arch35/gmm/mxfp8_worker.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "quant_batch_matmul_v3/qbmm_mx_l0c_pingpong.h"
#include "quant_batch_matmul_v3/qbmm_mx_without_batch_tensor_api_blaze.h"
#include "runtime/runtime_config.hpp"

namespace MulticoreMx {
struct MxBmmDescriptor {
  uint64_t key;
  uint32_t x_scale_position, w_scale_position, output_bytes, reserved;
  DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData tiling;
};
static_assert(sizeof(MxBmmDescriptor) == MX_BMM_SLOT_BYTES &&
                  offsetof(MxBmmDescriptor, tiling) == MX_BMM_HEADER_BYTES,
              "MXFP8 BMM record layout mismatch");

// Share each BMM kernel specialization across the whole-expert and Wave queues.
template <class Out, class A, class B, uint64_t Load, bool PingPong = false>
__aicore__ static __attribute__((noinline)) void RunBmmKernel(
    const MxBmmDescriptor& record, uint32_t lane, uint32_t cubes,
    GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR y) {
  using Fp8 = fp8_e4m3fn_t;
  using ND = asc::te::nd_ext_layout_ptn;
  AscendC::TPipe pipe;
  if constexpr (PingPong) {
    QbmmMxL0CPingpongWithoutBatchTensorApiKernel<Fp8, Fp8, Out, A, B, ND, Load>(
        x, w, ws, nullptr, xs, y, &record.tiling, lane, cubes);
  } else {
    QbmmMxWithoutBatchTensorApiKernel<Fp8, Fp8, Out, A, B, ND, Load>(
        x, w, ws, nullptr, xs, y, &record.tiling, lane, cubes);
  }
}

template <class Out, class A, class B>
__aicore__ inline void RunBmm(const MxBmmDescriptor& record, uint32_t lane, uint32_t cubes,
                              GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR y) {
  using Blaze::Gemm::A_FULL_LOAD_MODE;
  switch ((record.key >> 8) & 0xff) {
    case 0: RunBmmKernel<Out, A, B, 0>(record, lane, cubes, x, w, xs, ws, y); return;
    case 1: RunBmmKernel<Out, A, B, A_FULL_LOAD_MODE>(record, lane, cubes, x, w, xs, ws, y); return;
    case 9:
      if constexpr (sizeof(Out) == 2) {
        RunBmmKernel<Out, A, B, 0, true>(record, lane, cubes, x, w, xs, ws, y);
        return;
      }
      break;
    case 10:
      if constexpr (sizeof(Out) == 2) {
        RunBmmKernel<Out, A, B, A_FULL_LOAD_MODE, true>(record, lane, cubes, x, w, xs, ws, y);
        return;
      }
      break;
  }
  AscendC::Trap();
}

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
  RunBf16Matrix({m, n, k, 0, 0, 0}, layout, dense, task.task_index, task.task_split_num, 0);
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

  const uint32_t lane = task.task_index, cubes = task.task_split_num;
  const uint32_t transpose = record.key & 0xf;
  if (lane >= cubes || cubes != launch->cube_count ||
      record.x_scale_position >= launch->buffer_count || record.w_scale_position >= launch->buffer_count ||
      (record.output_bytes != 2 && (record.output_bytes != 4 || transpose != 1))) {
    AscendC::Trap();
    return;
  }

  const auto x_pos = task.inputs[0].input_position, w_pos = task.inputs[1].input_position;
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
  if (launch->magic == INDEXED_BF16_MAGIC) {
    ExecuteBf16BmmTask(task, buffers, launch, record);
    return;
  }
  const uint64_t scale_k = ((k + 63) / 64) * 2;
  CheckMxRange(x_offset, m * k, launch->buffer_bytes[x_pos]);
  CheckMxRange(0, n * k, launch->buffer_bytes[w_pos]);
  CheckMxRange(row_begin * scale_k, m * scale_k, launch->buffer_bytes[record.x_scale_position]);
  CheckMxRange(0, n * scale_k, launch->buffer_bytes[record.w_scale_position]);
  const auto x = buffers[x_pos] + x_offset;
  const auto w = buffers[w_pos];
  const auto y = buffers[y_pos] + row_begin * y_stride;
  const auto xs = buffers[record.x_scale_position] + row_begin * scale_k;
  const auto ws = buffers[record.w_scale_position];
  using ND = asc::te::nd_ext_layout_ptn;
  using DN = asc::te::dn_ext_layout_ptn;
  if (record.output_bytes == 4) {
    RunBmm<float, DN, ND>(record, lane, cubes, x, w, xs, ws, y);
    return;
  }
  switch (transpose) {
    case 0: RunBmm<bfloat16_t, ND, ND>(record, lane, cubes, x, w, xs, ws, y); break;
    case 1: RunBmm<bfloat16_t, DN, ND>(record, lane, cubes, x, w, xs, ws, y); break;
    case 4: RunBmm<bfloat16_t, ND, DN>(record, lane, cubes, x, w, xs, ws, y); break;
    default: AscendC::Trap();
  }
}
}  // namespace MulticoreMx

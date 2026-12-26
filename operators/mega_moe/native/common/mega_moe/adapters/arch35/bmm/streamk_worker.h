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
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "common/mega_moe/adapters/arch35/mx_matrix.h"
#include "common/mega_moe/contracts/mx_bmm_descriptor.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "blaze/gemm/kernel/kernel_qbmm_streamk.h"
#include "quant_batch_matmul_v3/quant_batch_matmul_v3_tiling_data.h"

namespace MulticoreMx {
struct MxStreamKDescriptor {
  uint64_t key;
  uint32_t x_scale_position, w_scale_position, output_bytes, native_cubes;
  DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData tiling;
};
static_assert(sizeof(MxStreamKDescriptor) == MX_STREAMK_RECORD_BYTES &&
                  offsetof(MxStreamKDescriptor, tiling) == MX_BMM_HEADER_BYTES,
              "MXFP8 Stream-K record layout mismatch");

template <class Out, class A, class B>
#ifdef __DAV_CUBE__
__aicore__ static __attribute__((noinline))
#else
__aicore__ inline
#endif
void RunMxStreamK(const MxStreamKDescriptor &record, uint32_t lane, uint32_t workers,
                  GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR out, GM_ADDR scratch) {
  using Fp8 = fp8_e4m3fn_t;
  using ND = asc::te::nd_ext_layout_ptn;
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using Policy = Blaze::Gemm::MatmulWithScaleMx<0, false, Blaze::Gemm::KernelQbmmMultiBlockStreamK>;
  using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, Fp8, A, Fp8, B, Out, ND, float, ND>;
  using Epilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulStreamK<float, Out,
      Blaze::Gemm::MatmulMultiBlockWithStreamK<>>;
  using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<Shape>;
  using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Epilogue, Scheduler>;
  const auto &tile = record.tiling.matmulTiling;
  const auto &stream = record.tiling.streamKTiling;
  typename Kernel::Params params{{tile.m, tile.n, tile.k, 1},
      {x, w, out, nullptr, xs, ws}, {out, scratch},
      {record.native_cubes, tile.baseM, tile.baseN, tile.baseK, stream.singleCoreK, stream.kL1},
      {tile.scaleKL1, tile.dbL0C, tile.weightMustHitL2}};
  AscendC::TPipe pipe;
  Kernel kernel;
#ifdef __DAV_CUBE__
  kernel.RunAicTask(params, lane, workers);
#else
  constexpr uint32_t nativeTaskRatio = 2;  // The arch35 MX Stream-K key is MIX_AIC_1_2.
  kernel.RunAivTask(params, lane, workers, nativeTaskRatio);
#endif
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void CheckMxStreamKGeometry(const MulticoreRuntime::TaskDesc &task,
                                             const MxStreamKDescriptor &record, uint32_t cube_count,
                                             uint32_t transpose) {
  if (task.task_index >= task.task_split_num || task.task_split_num != cube_count ||
      record.native_cubes == 0 || (record.key & ~0xfULL) != 0x20b10ULL ||
      (record.output_bytes != 2 && (record.output_bytes != 4 || transpose != 1))) AscendC::Trap();
}

__aicore__ inline void ExecuteMxStreamKTask(const MulticoreRuntime::TaskDesc &task, GM_ADDR *buffers,
                                          const __gm__ MxLaunchDescriptor *launch) {
#ifdef __DAV_CUBE__
  if (task.num_inputs != 4 || task.num_outputs != 2) AscendC::Trap();
  const auto table = task.inputs[2].input_position;
  const auto scratch = task.inputs[3].input_position;
#else
  if (task.num_inputs != 2 || task.num_outputs != 1) AscendC::Trap();
  const auto table = task.inputs[1].input_position;
  const auto scratch = task.inputs[0].input_position;
#endif
  const auto y = task.outputs[0].input_position;
  const uint64_t offset = static_cast<uint64_t>(task.extra_value_0) * MX_BMM_SLOT_BYTES;
  CheckMxRange(offset, sizeof(MxStreamKDescriptor), launch->buffer_bytes[table]);
  MxStreamKDescriptor record;
  const auto *source = reinterpret_cast<const __gm__ uint8_t *>(buffers[table] + offset);
  auto *destination = reinterpret_cast<uint8_t *>(&record);
  for (size_t i = 0; i < sizeof(record); ++i) destination[i] = source[i];
  const auto &tile = record.tiling.matmulTiling;
  const uint32_t transpose = record.key & 0xf;
  CheckMxStreamKGeometry(task, record, launch->cube_count, transpose);
  CheckMxRange(0, static_cast<uint64_t>(tile.m) * tile.n * record.output_bytes, launch->buffer_bytes[y]);
  CheckMxRange(0, static_cast<uint64_t>(record.native_cubes) * MX_STREAMK_TILE_EDGE *
                      MX_STREAMK_TILE_EDGE * sizeof(float),
               launch->buffer_bytes[scratch]);
  GM_ADDR x = nullptr;
  GM_ADDR w = nullptr;
  GM_ADDR xs = nullptr;
  GM_ADDR ws = nullptr;
#ifdef __DAV_CUBE__
  if (record.x_scale_position >= launch->buffer_count || record.w_scale_position >= launch->buffer_count)
    AscendC::Trap();
  const uint64_t scale_k = ((static_cast<uint64_t>(tile.k) + 63) / 64) * 2;
  const auto x_pos = task.inputs[0].input_position, w_pos = task.inputs[1].input_position;
  CheckMxRange(0, static_cast<uint64_t>(tile.m) * tile.k, launch->buffer_bytes[x_pos]);
  CheckMxRange(0, static_cast<uint64_t>(tile.n) * tile.k, launch->buffer_bytes[w_pos]);
  CheckMxRange(0, tile.m * scale_k, launch->buffer_bytes[record.x_scale_position]);
  CheckMxRange(0, tile.n * scale_k, launch->buffer_bytes[record.w_scale_position]);
  x = buffers[x_pos];
  w = buffers[w_pos];
  xs = buffers[record.x_scale_position];
  ws = buffers[record.w_scale_position];
#endif
  using ND = asc::te::nd_ext_layout_ptn;
  using DN = asc::te::dn_ext_layout_ptn;
  const auto lane = task.task_index, workers = task.task_split_num;
  if (record.output_bytes == 4) {
    RunMxStreamK<float, DN, ND>(record, lane, workers, x, w, xs, ws, buffers[y], buffers[scratch]);
    return;
  }
  switch (transpose) {
    case 0: RunMxStreamK<bfloat16_t, ND, ND>(record, lane, workers, x, w, xs, ws, buffers[y], buffers[scratch]); break;
    case 1: RunMxStreamK<bfloat16_t, DN, ND>(record, lane, workers, x, w, xs, ws, buffers[y], buffers[scratch]); break;
    case 4: RunMxStreamK<bfloat16_t, ND, DN>(record, lane, workers, x, w, xs, ws, buffers[y], buffers[scratch]); break;
    default: AscendC::Trap();
  }
}
}  // namespace MulticoreMx

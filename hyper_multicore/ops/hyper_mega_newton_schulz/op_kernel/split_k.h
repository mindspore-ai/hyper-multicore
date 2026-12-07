// Copyright 2026 Huawei Technologies Co., Ltd
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once
#include "product.h"
#include "mirror.h"

constexpr int kSplitKTileElements = kVectorTile * kVectorTile;
constexpr int kSplitKPhaseFlag = 11;

template <class T, bool TransA, bool TransB>
__aicore__ inline void split_k_product(GM_ADDR a, GM_ADDR b, GM_ADDR workspace, const SymmetricPlan &gram) {
  const int partial_k = gram.k / gram.k_splits;
  const int tiles = task_count(gram);
  const int64_t split_stride = static_cast<int64_t>(gram.batch) * gram.n * gram.n;
  TPipe pipe;
  using Left = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, TransA>;  // codespell:ignore nd
  using Right = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, TransB>;  // codespell:ignore nd
  using Partial = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, false>;  // codespell:ignore nd
  matmul::MatmulImpl<Left, Right, Partial, Partial, CFG_MDL> mm;
  TCubeTiling tiling;
  load_cube_tiling(tiling, gram.tiling);
  mm.SetSubBlockIdx(0);
  mm.Init(&tiling, &pipe);

  GlobalTensor<T> left, right;
  GlobalTensor<float> partials;
  left.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(a));
  right.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(b));
  partials.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));
  for (int task = GetBlockIdx(); task < tiles * gram.k_splits; task += gram.cores) {
    const int split = task % gram.k_splits;
    const auto region = task_region(gram, task / gram.k_splits);
    const int64_t input_base = static_cast<int64_t>(region.batch) * gram.n * gram.k;
    const int k_offset = split * partial_k;
    const int64_t offset_a = TransA ? static_cast<int64_t>(k_offset) * gram.n + region.row :
                                      static_cast<int64_t>(region.row) * gram.k + k_offset;
    const int64_t offset_b = TransB ? static_cast<int64_t>(region.col) * gram.k + k_offset :
                                      static_cast<int64_t>(k_offset) * gram.n + region.col;
    const int64_t output_base = split * split_stride + static_cast<int64_t>(region.batch) * gram.n * gram.n;
    mm.SetSingleShape(region.rows, region.columns, partial_k);
    mm.SetTensorA(left[input_base + offset_a], TransA);
    mm.SetTensorB(right[input_base + offset_b], TransB);
    mm.IterateAll(partials[output_base + region.row * gram.n + region.col]);
    mm.End();
  }
  pipe.Destroy();

  // Each Vector core can read partials produced by multiple Cube cores.
  CrossCoreSetFlag<0x0, PIPE_FIX>(kSplitKPhaseFlag);
  CrossCoreWaitFlag<0x0>(kSplitKPhaseFlag);
  signal_tile_ready(0);
  wait_tile_consumed(0);
}

template <class T>
__aicore__ inline void reduce_split_k(GM_ADDR workspace, GM_ADDR out, const SymmetricPlan &gram) {
  const int64_t split_stride = static_cast<int64_t>(gram.batch) * gram.n * gram.n;
  const int vector_tiles = gram.tile / kVectorTile;
  const int vectors_per_tile = vector_tiles * vector_tiles;
  const int num_tasks = task_count(gram) * vectors_per_tile;
  const auto float_gap = static_cast<uint16_t>((gram.n - kVectorTile) * sizeof(float) / 32);
  const auto output_gap = static_cast<uint16_t>((gram.n - kVectorTile) * sizeof(T) / 32);
  TPipe pipe;
  TBuf<TPosition::VECCALC> partial_buf, rounded_buf, mirror_buf;
  pipe.InitBuffer(partial_buf, gram.k_splits * kSplitKTileElements * sizeof(float));
  pipe.InitBuffer(rounded_buf, kSplitKTileElements * sizeof(T));
  pipe.InitBuffer(mirror_buf, kSplitKTileElements * sizeof(T));
  auto sums = partial_buf.Get<float>();
  auto rounded = rounded_buf.Get<T>();
  auto transposed = mirror_buf.Get<T>();
  GlobalTensor<float> partials;
  GlobalTensor<T> output;
  partials.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(out));

  wait_tile_ready(0);
  for (int task = GetBlockIdx(); task < num_tasks; task += 2 * gram.cores) {
    const auto region = task_region(gram, task / vectors_per_tile);
    const int row_offset = task % vectors_per_tile / vector_tiles * kVectorTile;
    const int col_offset = task % vector_tiles * kVectorTile;
    if (row_offset >= region.rows || col_offset >= region.columns) continue;
    const int row = region.row + row_offset;
    const int col = region.col + col_offset;
    const int64_t base = static_cast<int64_t>(region.batch) * gram.n * gram.n;
    const int64_t offset = base + row * gram.n + col;
    for (int split = 0; split < gram.k_splits; ++split) {
      DataCopy(sums[split * kSplitKTileElements], partials[offset + split * split_stride],
               {kVectorTile, 8, float_gap, 0});
    }
    PipeBarrier<PIPE_ALL>();
    for (int split = 1; split < gram.k_splits; ++split) {
      Add(sums, sums, sums[split * kSplitKTileElements], kSplitKTileElements);
      PipeBarrier<PIPE_V>();
    }
    Cast(rounded, sums, RoundMode::CAST_RINT, kSplitKTileElements);
    PipeBarrier<PIPE_ALL>();
    DataCopy(output[offset], rounded, {kVectorTile, 4, 0, output_gap});
    if (is_off_diagonal(region)) {
      transpose_tile(rounded, transposed);
      DataCopy(output[base + col * gram.n + row], transposed, {kVectorTile, 4, 0, output_gap});
    }
    PipeBarrier<PIPE_ALL>();
  }
  signal_tile_consumed(0);
  pipe.Destroy();
}

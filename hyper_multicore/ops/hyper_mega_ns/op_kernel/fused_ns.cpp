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
#include <acl/acl_rt.h>
#include "product.h"
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
#include "mirror.h"
#endif

namespace {
using BFloat = bfloat16_t;
constexpr int kTileElements = kVectorTile * kVectorTile;
constexpr int kPhaseFlag = 10;

__aicore__ inline void finish_cube_phase() {
  // Product drains the local mirror or epilogue before other cores read its output.
  CrossCoreSetFlag<0x0, PIPE_FIX>(kPhaseFlag);
  CrossCoreWaitFlag<0x0>(kPhaseFlag);
}

__aicore__ inline int update_task_count(const FusedNsPlan &plan) {
  const int row_tiles = (plan.gram.n + plan.update_rows - 1) / plan.update_rows;
  const int col_tiles = (plan.gram.k + plan.update_columns - 1) / plan.update_columns;
  return plan.gram.batch * row_tiles * col_tiles;
}

__aicore__ inline TaskRegion update_region(const FusedNsPlan &plan, int task) {
  const int row_tiles = (plan.gram.n + plan.update_rows - 1) / plan.update_rows;
  const int col_tiles = (plan.gram.k + plan.update_columns - 1) / plan.update_columns;
  const int index = task % (row_tiles * col_tiles);
  const int row = (plan.update_column_major ? index % row_tiles : index / col_tiles) * plan.update_rows;
  const int col = (plan.update_column_major ? index / row_tiles : index % col_tiles) * plan.update_columns;
  return {task / (row_tiles * col_tiles), row, col, min(plan.update_rows, plan.gram.n - row),
          min(plan.update_columns, plan.gram.k - col)};
}

__aicore__ inline void update_product(GM_ADDR x, GM_ADDR poly, GM_ADDR out, const FusedNsPlan &plan) {
  TPipe pipe;
  using Operand = matmul::MatmulType<TPosition::GM, CubeFormat::ND, BFloat, false>;  // codespell:ignore nd
  matmul::MatmulImpl<Operand, Operand, Operand, Operand, CFG_MDL> mm;
  TCubeTiling tiling;
  load_cube_tiling(tiling, plan.update_tiling);
  mm.SetSubBlockIdx(0);
  mm.Init(&tiling, &pipe);

  GlobalTensor<BFloat> input, coefficients, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(x));
  coefficients.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(poly));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(out));
  const auto &gram = plan.gram;
  const int num_tasks = update_task_count(plan);
  int iteration = 0;
  for (int task = GetBlockIdx(); task < num_tasks; task += gram.cores, ++iteration) {
    const int slot = iteration % 2;
    if (iteration >= 2) {
      wait_tile_consumed(slot);
    }
    const auto region = update_region(plan, task);
    const int matrix_base = region.batch * gram.n * gram.k;
    const int square_base = region.batch * gram.n * gram.n;
    mm.SetSingleShape(region.rows, region.columns, gram.n);
    mm.SetTensorA(coefficients[square_base + region.row * gram.n], false);
    mm.SetTensorB(input[matrix_base + region.col], false);
    mm.IterateAll(output[matrix_base + region.row * gram.k + region.col]);
    mm.End();
    signal_tile_ready(slot);
  }
  for (int slot = 0; slot < 2 && slot < iteration; ++slot) {
    wait_tile_consumed(slot);
  }
  pipe.Destroy();
}

class VectorEpilogue {
 public:
  __aicore__ inline explicit VectorEpilogue(TPipe &pipe) {
    pipe.InitBuffer(first_, kTileElements * sizeof(BFloat));
    pipe.InitBuffer(second_, kTileElements * sizeof(BFloat));
    pipe.InitBuffer(first_float_, kTileElements * sizeof(float));
    pipe.InitBuffer(second_float_, kTileElements * sizeof(float));
  }

  template <bool Polynomial>
  __aicore__ inline void run(GM_ADDR src, GM_ADDR dst, const FusedNsPlan &plan) {
    GlobalTensor<BFloat> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(dst));
    const auto &gram = plan.gram;
    const int stride = Polynomial ? gram.n : gram.k;
    const int count = Polynomial ? task_count(plan.square) : update_task_count(plan);
    int iteration = 0;
    for (int task = GetBlockIdx() / 2; task < count; task += gram.cores, ++iteration) {
      auto region = Polynomial ? task_region(plan.square, task) : update_region(plan, task);
      const int slot = iteration % 2;
      wait_tile_ready(slot);
      int first_row = GetSubBlockIdx() * kVectorTile;
      int row_step = 2 * kVectorTile;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      if (Polynomial && is_off_diagonal(region)) {
        // Fixpipe has published both halves, so each AIV owns one whole tile.
        if (GetSubBlockIdx() != 0) {
          region = {region.batch, region.col, region.row, region.columns, region.rows};
        }
        first_row = 0;
        row_step = kVectorTile;
      }
#endif
      constexpr int stripe = 256;
      if (!Polynomial && plan.update_columns > kCubeTile && region.columns % stripe == 0) {
        constexpr int height = kTileElements / stripe;
        write_region<false, stripe>(input, output, plan, region, GetSubBlockIdx() * height, 2 * height, stride);
      } else {
        write_region<Polynomial>(input, output, plan, region, first_row, row_step, stride);
      }
      signal_tile_consumed(slot);
    }
  }

 private:
  template <bool Polynomial, int Width = kVectorTile>
  __aicore__ inline void write_region(GlobalTensor<BFloat> &input, GlobalTensor<BFloat> &output,
                                      const FusedNsPlan &plan, const TaskRegion &region, int first_row,
                                      int row_step, int stride) {
    constexpr uint16_t rows = kTileElements / Width;
    constexpr uint16_t blocks = Width * sizeof(BFloat) / 32;
    const auto gap = static_cast<uint16_t>((stride - Width) * sizeof(BFloat) / 32);
    const int base = region.batch * plan.gram.n * stride;
    for (int i = first_row; i < region.rows; i += row_step) {
      const int row = region.row + i;
      for (int j = 0; j < region.columns; j += Width) {
        const int col = region.col + j;
        const int offset = base + row * stride + col;
        auto first = first_.Get<BFloat>();
        auto second = second_.Get<BFloat>();
        DataCopy(first, input[offset], {rows, blocks, gap, 0});
        DataCopy(second, output[offset], {rows, blocks, gap, 0});
        PipeBarrier<PIPE_ALL>();
        combine<Polynomial>(first, second, plan);
        // Each tile is consumed once and can be replaced in the Cube output buffer.
        DataCopy(output[offset], first, {rows, blocks, 0, gap});
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
        if (Polynomial && is_off_diagonal(region)) {
          transpose_tile(first, second);
          DataCopy(output[base + col * stride + row], second, {rows, blocks, 0, gap});
        }
#endif
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  template <bool Polynomial>
  __aicore__ inline void combine(LocalTensor<BFloat> &first, LocalTensor<BFloat> &second, const FusedNsPlan &plan) {
    auto lhs = first_float_.Get<float>();
    auto rhs = second_float_.Get<float>();
    Cast(lhs, first, RoundMode::CAST_NONE, kTileElements);
    Cast(rhs, second, RoundMode::CAST_NONE, kTileElements);
    PipeBarrier<PIPE_V>();
    Muls(lhs, lhs, Polynomial ? plan.b : plan.a, kTileElements);
    if (Polynomial) {
      Muls(rhs, rhs, plan.c, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    // The Torch path rounds each scaled operand before the addition.
    Cast(first, lhs, RoundMode::CAST_RINT, kTileElements);
    if (Polynomial) {
      Cast(second, rhs, RoundMode::CAST_RINT, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    Cast(lhs, first, RoundMode::CAST_NONE, kTileElements);
    if (Polynomial) {
      Cast(rhs, second, RoundMode::CAST_NONE, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    Add(lhs, lhs, rhs, kTileElements);
    PipeBarrier<PIPE_V>();
    Cast(first, lhs, RoundMode::CAST_RINT, kTileElements);
    PipeBarrier<PIPE_ALL>();
  }

  TBuf<TPosition::VECCALC> first_, second_, first_float_, second_float_;
};
}  // namespace

// The global phase barriers require all Cube blocks to be scheduled together.
extern "C" __schedmode__(1)
#ifdef HMC_ASCEND_950
  __global__ __mix__(1, 2) void HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)(
#else
  __global__ __aicore__ void HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)(
#endif
    GM_ADDR x, GM_ADDR gram, GM_ADDR poly, GM_ADDR out, FusedNsPlan plan) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
  if ASCEND_IS_AIC {
    product<BFloat, false, true>(x, x, gram, plan.gram);
    finish_cube_phase();
    product<BFloat, false, false, true>(gram, gram, poly, plan.square);
    finish_cube_phase();
    update_product(x, poly, out, plan);
  } else {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
    mirror<BFloat>(gram, plan.gram);
#endif
    TPipe pipe;
    VectorEpilogue epilogue(pipe);
    epilogue.run<true>(gram, poly, plan);
    epilogue.run<false>(x, out, plan);
    pipe.Destroy();
  }
}

extern "C" uint32_t HMC_NS_SYMBOL(HmcLaunchFusedNsStep, HMC_NS_SUFFIX)(uint32_t blocks, void *stream, void *x,
                                                                       void *gram, void *poly, void *out,
                                                                       FusedNsPlan *plan) {
  HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)<<<blocks, nullptr, stream>>>(
    static_cast<uint8_t *>(x), static_cast<uint8_t *>(gram), static_cast<uint8_t *>(poly), static_cast<uint8_t *>(out),
    *plan);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

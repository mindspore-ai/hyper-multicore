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
#include "split_k.h"

namespace {
using BFloat = bfloat16_t;
constexpr int kTileElements = kVectorTile * kVectorTile;
constexpr int kPhaseFlag = 10;

__aicore__ inline void finish_cube_phase() {
  // Product drains the local mirror or epilogue before other cores read its output.
  CrossCoreSetFlag<0x0, PIPE_FIX>(kPhaseFlag);
  CrossCoreWaitFlag<0x0>(kPhaseFlag);
}

__aicore__ inline int update_task_count(const SymmetricPlan &gram) {
  return gram.batch * ((gram.n + gram.tile - 1) / gram.tile) * ((gram.k + kCubeTile - 1) / kCubeTile);
}

template <bool Transposed>
__aicore__ inline TaskRegion update_region(const SymmetricPlan &gram, int task) {
  const int row_tiles = (gram.n + gram.tile - 1) / gram.tile;
  const int col_tiles = (gram.k + kCubeTile - 1) / kCubeTile;
  const int row = (task / col_tiles % row_tiles) * gram.tile;
  const int col = (task % col_tiles) * kCubeTile;
  const int batch = task / col_tiles / row_tiles;
  const int rows = min(gram.tile, gram.n - row);
  const int columns = min(kCubeTile, gram.k - col);
  if constexpr (Transposed) {
    return {batch, col, row, columns, rows};
  }
  return {batch, row, col, rows, columns};
}

template <bool Transposed>
__aicore__ inline void update_product(GM_ADDR x, GM_ADDR poly, GM_ADDR out, const FusedNewtonSchulzPlan &plan) {
  TPipe pipe;
  using Operand = matmul::MatmulType<TPosition::GM, CubeFormat::ND, BFloat, false>;  // codespell:ignore nd
  using Right = matmul::MatmulType<TPosition::GM, CubeFormat::ND, BFloat, Transposed>;  // codespell:ignore nd
  matmul::MatmulImpl<Operand, Right, Operand, Operand, CFG_MDL> mm;
  TCubeTiling tiling;
  load_cube_tiling(tiling, plan.update_tiling);
  mm.SetSubBlockIdx(0);
  mm.Init(&tiling, &pipe);

  GlobalTensor<BFloat> input, coefficients, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(x));
  coefficients.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(poly));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(out));
  const auto &gram = plan.gram;
  const int num_tasks = update_task_count(gram);
  int iteration = 0;
  for (int task = GetBlockIdx(); task < num_tasks; task += gram.cores, ++iteration) {
    const int slot = iteration % 2;
    if (iteration >= 2) {
      wait_tile_consumed(slot);
    }
    const auto region = update_region<Transposed>(gram, task);
    const int64_t matrix_base = static_cast<int64_t>(region.batch) * gram.n * gram.k;
    const int64_t square_base = static_cast<int64_t>(region.batch) * gram.n * gram.n;
    mm.SetSingleShape(region.rows, region.columns, gram.n);
    if constexpr (Transposed) {
      // Compute (poly @ x).T as x.T @ poly.T using physical row stride n.
      const int64_t offset = matrix_base + region.row * gram.n;
      mm.SetTensorA(input[offset], false);
      mm.SetTensorB(coefficients[square_base + region.col * gram.n], true);
      mm.IterateAll(output[offset + region.col]);
    } else {
      mm.SetTensorA(coefficients[square_base + region.row * gram.n], false);
      mm.SetTensorB(input[matrix_base + region.col], false);
      mm.IterateAll(output[matrix_base + region.row * gram.k + region.col]);
    }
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

  template <bool Polynomial, bool Transposed = false>
  __aicore__ inline void run(GM_ADDR src, GM_ADDR dst, const FusedNewtonSchulzPlan &plan) {
    GlobalTensor<BFloat> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(dst));
    const auto &gram = plan.gram;
    const auto &shape = Polynomial ? plan.square : gram;
    const int stride = Transposed ? shape.n : shape.k;
    const int64_t batch_stride = static_cast<int64_t>(shape.n) * shape.k;
    const int count = Polynomial ? task_count(plan.square) : update_task_count(gram);
    const auto gap = static_cast<uint16_t>((stride - kVectorTile) * sizeof(BFloat) / 32);
    int iteration = 0;
    for (int task = GetBlockIdx() / 2; task < count; task += gram.cores, ++iteration) {
      auto region = Polynomial ? task_region(plan.square, task) : update_region<Transposed>(gram, task);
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
      const int64_t base = region.batch * batch_stride;
      for (int i = first_row; i < region.rows; i += row_step) {
        const int row = region.row + i;
        for (int j = 0; j < region.columns; j += kVectorTile) {
          const int col = region.col + j;
          const int64_t offset = base + row * stride + col;
          auto first = first_.Get<BFloat>();
          auto second = second_.Get<BFloat>();
          DataCopy(first, input[offset], {kVectorTile, 4, gap, 0});
          DataCopy(second, output[offset], {kVectorTile, 4, gap, 0});
          PipeBarrier<PIPE_ALL>();
          combine<Polynomial>(first, second, plan);
          // Each tile is consumed once and can be replaced in the Cube output buffer.
          DataCopy(output[offset], first, {kVectorTile, 4, 0, gap});
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
          if (Polynomial && is_off_diagonal(region)) {
            transpose_tile(first, second);
            DataCopy(output[base + col * stride + row], second, {kVectorTile, 4, 0, gap});
          }
#endif
          PipeBarrier<PIPE_ALL>();
        }
      }
      signal_tile_consumed(slot);
    }
  }

 private:
  template <bool Polynomial>
  __aicore__ inline void combine(LocalTensor<BFloat> &first, LocalTensor<BFloat> &second,
                                 const FusedNewtonSchulzPlan &plan) {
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

template <bool SplitK, bool Transposed = false>
__aicore__ inline void run_fused_newton_schulz(GM_ADDR x, GM_ADDR gram, GM_ADDR poly, GM_ADDR out, GM_ADDR workspace,
                                               FusedNewtonSchulzPlan &plan) {
  if ASCEND_IS_AIC {
    if constexpr (SplitK) {
      split_k_product<BFloat, Transposed, !Transposed>(x, x, workspace, plan.gram);
    } else {
      product<BFloat, Transposed, !Transposed>(x, x, gram, plan.gram);
    }
    finish_cube_phase();
    product<BFloat, false, false, true>(gram, gram, poly, plan.square);
    finish_cube_phase();
    update_product<Transposed>(x, poly, out, plan);
  } else {
    if constexpr (SplitK) {
      reduce_split_k<BFloat>(workspace, gram, plan.gram);
#ifndef HMC_ASCEND_950
    } else {
      mirror<BFloat>(gram, plan.gram);
#endif
    }
    TPipe pipe;
    VectorEpilogue epilogue(pipe);
    epilogue.run<true>(gram, poly, plan);
    epilogue.run<false, Transposed>(x, out, plan);
    pipe.Destroy();
  }
}

template <class T>
__aicore__ inline void run_symmetric_split_k(GM_ADDR a, GM_ADDR b, GM_ADDR out, GM_ADDR workspace,
                                            const SymmetricPlan &plan) {
  if ASCEND_IS_AIC {
    if (plan.trans_a) {
      if (plan.trans_b) {
        split_k_product<T, true, true>(a, b, workspace, plan);
      } else {
        split_k_product<T, true, false>(a, b, workspace, plan);
      }
    } else if (plan.trans_b) {
      split_k_product<T, false, true>(a, b, workspace, plan);
    } else {
      split_k_product<T, false, false>(a, b, workspace, plan);
    }
  } else {
    reduce_split_k<T>(workspace, out, plan);
  }
}
}  // namespace

// The cross-core barriers require all participating Cube blocks to be scheduled together.
extern "C" __schedmode__(1)
#ifdef HMC_ASCEND_950
  __global__ __mix__(1, 2)
#else
  __global__ __aicore__
#endif
    void HMC_NEWTON_SCHULZ_SYMBOL(HmcSymmetricGemmSplitK, HMC_NEWTON_SCHULZ_SUFFIX)(GM_ADDR a, GM_ADDR b, GM_ADDR out,
                                                                                    GM_ADDR workspace,
                                                                                    SymmetricPlan plan) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
  if (plan.dtype == 0) {
    run_symmetric_split_k<half>(a, b, out, workspace, plan);
  } else {
    run_symmetric_split_k<BFloat>(a, b, out, workspace, plan);
  }
}

extern "C" uint32_t HMC_NEWTON_SCHULZ_SYMBOL(HmcLaunchSymmetricGemmSplitK,
                                             HMC_NEWTON_SCHULZ_SUFFIX)(uint32_t blocks, void *stream, void *a, void *b,
                                                                       void *out, void *workspace,
                                                                       SymmetricPlan *plan) {
  HMC_NEWTON_SCHULZ_SYMBOL(HmcSymmetricGemmSplitK, HMC_NEWTON_SCHULZ_SUFFIX)<<<blocks, nullptr, stream>>>(
    static_cast<uint8_t *>(a), static_cast<uint8_t *>(b), static_cast<uint8_t *>(out),
    static_cast<uint8_t *>(workspace), *plan);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __schedmode__(1)
#ifdef HMC_ASCEND_950
  __global__ __mix__(1, 2) void HMC_NEWTON_SCHULZ_SYMBOL(HmcFusedNewtonSchulzStep, HMC_NEWTON_SCHULZ_SUFFIX)(
#else
  __global__ __aicore__ void HMC_NEWTON_SCHULZ_SYMBOL(HmcFusedNewtonSchulzStep, HMC_NEWTON_SCHULZ_SUFFIX)(
#endif
    GM_ADDR x, GM_ADDR gram, GM_ADDR poly, GM_ADDR out, FusedNewtonSchulzPlan plan) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  if (plan.gram.trans_a) {
    run_fused_newton_schulz<false, true>(x, gram, poly, out, nullptr, plan);
    return;
  }
#endif
  run_fused_newton_schulz<false>(x, gram, poly, out, nullptr, plan);
}

extern "C" __schedmode__(1)
#ifdef HMC_ASCEND_950
  __global__ __mix__(1, 2)
#else
  __global__ __aicore__
#endif
    void HMC_NEWTON_SCHULZ_SYMBOL(HmcFusedNewtonSchulzSplitKStep,
                                  HMC_NEWTON_SCHULZ_SUFFIX)(GM_ADDR x, GM_ADDR gram, GM_ADDR poly, GM_ADDR out,
                                                            GM_ADDR workspace, FusedNewtonSchulzPlan plan) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  if (plan.gram.trans_a) {
    run_fused_newton_schulz<true, true>(x, gram, poly, out, workspace, plan);
    return;
  }
#endif
  run_fused_newton_schulz<true>(x, gram, poly, out, workspace, plan);
}

extern "C" uint32_t HMC_NEWTON_SCHULZ_SYMBOL(HmcLaunchFusedNewtonSchulzStep,
                                             HMC_NEWTON_SCHULZ_SUFFIX)(uint32_t blocks, void *stream, void *x,
                                                                       void *gram, void *poly, void *out,
                                                                       void *workspace, FusedNewtonSchulzPlan *plan) {
  if (plan->gram.k_splits > 1) {
    HMC_NEWTON_SCHULZ_SYMBOL(HmcFusedNewtonSchulzSplitKStep, HMC_NEWTON_SCHULZ_SUFFIX)<<<blocks, nullptr, stream>>>(
      static_cast<uint8_t *>(x), static_cast<uint8_t *>(gram), static_cast<uint8_t *>(poly),
      static_cast<uint8_t *>(out), static_cast<uint8_t *>(workspace), *plan);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  }
  HMC_NEWTON_SCHULZ_SYMBOL(HmcFusedNewtonSchulzStep, HMC_NEWTON_SCHULZ_SUFFIX)<<<blocks, nullptr, stream>>>(
    static_cast<uint8_t *>(x), static_cast<uint8_t *>(gram), static_cast<uint8_t *>(poly), static_cast<uint8_t *>(out),
    *plan);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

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
#include <algorithm>
#include <cstring>
#include "tiling/matmul/matmul_tiling.h"
#include "../params.h"

namespace {
using CubeTiling = AscendC::tiling::TCubeTiling;

bool make_tiling(int m, int n, int k, int rows, int columns, int dtype, bool trans_a, bool trans_b,
                 CubeTiling &result, int partial_k = 0) {
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  matmul_tiling::MatmulApiTiling tiler(*platform);
  using matmul_tiling::CubeFormat;
  using matmul_tiling::DataType;
  using matmul_tiling::TPosition;
  auto type = dtype == 0 ? DataType::DT_FLOAT16 : DataType::DT_BF16;
  tiler.SetAType(TPosition::GM, CubeFormat::ND, type, trans_a);  // codespell:ignore nd
  tiler.SetBType(TPosition::GM, CubeFormat::ND, type, trans_b);  // codespell:ignore nd
  tiler.SetCType(TPosition::GM, CubeFormat::ND, partial_k ? DataType::DT_FLOAT : type);  // codespell:ignore nd
  tiler.SetShape(rows, columns, partial_k ? partial_k : k);
  tiler.SetOrgShape(m, n, k);
  tiler.SetMatmulConfigParams(1);
  tiler.SetBias(false);
  tiler.SetBufferSpace(-1, -1, -1);
  return tiler.GetTiling(result) == 0;
}

SymmetricPlan make_plan(int n, int k, int batch, int dtype, bool trans_a, bool trans_b, bool allow_split_k,
                        int matrix_arch) {
  SymmetricPlan plan{};
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  if (platform == nullptr) return plan;
  int tile = std::min(n, kCubeTile);
  CubeTiling tiling;
  if (!make_tiling(n, n, k, tile, tile, dtype, trans_a, trans_b, tiling)) return plan;
  plan.n = n;
  plan.k = k;
  plan.batch = batch;
  plan.tile = tile;
  plan.dtype = dtype;
  plan.trans_a = trans_a;
  plan.trans_b = trans_b;
  int tiles = (n + tile - 1) / tile;
  const auto tasks = static_cast<int64_t>(batch) * tiles * (tiles + 1) / 2;
  const int cube_cores = platform->GetCoreNumAic();
  plan.k_splits = 1;
  // For dense BF16 matrices in this region, CANN 9.1's 910B multi-core
  // Split-K test rejects the full 128x128 grid: it already occupies enough
  // cores, exceeds the small-M/N limits, and K is below the long-K threshold.
  const int native_tiles = (n + 127) / 128;
  if (matrix_arch == 2201 && dtype == 1 && n > 256 && k < 27392 &&
      native_tiles * native_tiles >= cube_cores / 2) {
    allow_split_k = false;
  }
  // As in MatMulV3 Stream-K, use idle Cube cores to split long reductions.
  constexpr int max_splits = 4;
  constexpr int min_split_length = 1024;
  if (allow_split_k && k >= max_splits * min_split_length) {
    const int split_limit = std::min<int64_t>(max_splits, cube_cores / tasks);
    for (int splits = split_limit; splits > 1; --splits) {
      const int partial_k = k / splits;
      CubeTiling split_tiling;
      if (k % (splits * kVectorTile) == 0 && partial_k >= min_split_length &&
          make_tiling(n, n, k, tile, tile, dtype, trans_a, trans_b, split_tiling, partial_k)) {
        tiling = split_tiling;
        plan.k_splits = splits;
        break;
      }
    }
  }
  plan.cores = std::min<int64_t>(cube_cores, tasks * plan.k_splits);
  static_assert(sizeof(tiling) <= sizeof(plan.tiling));
  std::memcpy(plan.tiling, &tiling, sizeof(tiling));
  return plan;
}

}  // namespace

SymmetricPlan make_symm_gemm_plan(int n, int k, int batch, int dtype, bool trans_a, bool trans_b, int matrix_arch) {
  // Very small output tiles can cost more to reduce than they save in Cube time.
  constexpr int narrow_output = 2 * kVectorTile;
  constexpr int long_reduction = 8192;
  const bool allow_split_k = n > narrow_output || (n == narrow_output && k >= long_reduction);
  return make_plan(n, k, batch, dtype, trans_a, trans_b, allow_split_k, matrix_arch);
}

FusedNewtonSchulzPlan make_fused_newton_schulz_plan(int n, int k, int batch, bool transposed, int matrix_arch) {
  FusedNewtonSchulzPlan plan{};
  constexpr int bf16 = 1;
  plan.gram = make_plan(n, k, batch, bf16, transposed, !transposed, true, matrix_arch);
  plan.square = make_plan(n, n, batch, bf16, false, false, false, matrix_arch);
  CubeTiling tiling;
  if (plan.gram.cores == 0 || plan.square.cores == 0) {
    plan.gram.cores = 0;
    return plan;
  }
  const int row_tile = plan.gram.tile;
  const int col_tile = std::min(k, kCubeTile);
  const bool update_ok = transposed ? make_tiling(k, n, n, col_tile, row_tile, bf16, false, true, tiling)
                                    : make_tiling(n, k, n, row_tile, col_tile, bf16, false, false, tiling);
  if (!update_ok) {
    plan.gram.cores = 0;
    return plan;
  }
  // A wide update can use more cores than either triangular product.
  const int row_tiles = (n + plan.gram.tile - 1) / plan.gram.tile;
  const int col_tiles = (k + kCubeTile - 1) / kCubeTile;
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  plan.gram.cores = std::min<int64_t>(platform->GetCoreNumAic(), static_cast<int64_t>(batch) * row_tiles * col_tiles);
  plan.square.cores = plan.gram.cores;
  static_assert(sizeof(tiling) <= sizeof(plan.update_tiling));
  std::memcpy(plan.update_tiling, &tiling, sizeof(tiling));
  return plan;
}

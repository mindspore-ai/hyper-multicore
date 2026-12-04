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
                 CubeTiling &result) {
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  matmul_tiling::MatmulApiTiling tiler(*platform);
  using matmul_tiling::CubeFormat;
  using matmul_tiling::DataType;
  using matmul_tiling::TPosition;
  auto type = dtype == 0 ? DataType::DT_FLOAT16 : DataType::DT_BF16;
  tiler.SetAType(TPosition::GM, CubeFormat::ND, type, trans_a);  // codespell:ignore nd
  tiler.SetBType(TPosition::GM, CubeFormat::ND, type, trans_b);  // codespell:ignore nd
  tiler.SetCType(TPosition::GM, CubeFormat::ND, type);           // codespell:ignore nd
  tiler.SetShape(rows, columns, k);
  tiler.SetOrgShape(m, n, k);
  tiler.SetMatmulConfigParams(1);
  tiler.SetBias(false);
  tiler.SetBufferSpace(-1, -1, -1);
  return tiler.GetTiling(result) == 0;
}

}  // namespace

SymmetricPlan make_plan(int n, int k, int batch, int dtype, bool trans_a, bool trans_b, int tile_limit) {
  SymmetricPlan plan{};
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  if (platform == nullptr) return plan;
  const int tile = std::min(n, tile_limit);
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
  plan.cores = std::min<int64_t>(platform->GetCoreNumAic(), static_cast<int64_t>(batch) * tiles * (tiles + 1) / 2);
  static_assert(sizeof(tiling) <= sizeof(plan.tiling));
  std::memcpy(plan.tiling, &tiling, sizeof(tiling));
  return plan;
}

FusedNsPlan make_fused_ns_plan(int n, int k, int batch, bool tune_a3) {
  FusedNsPlan plan{};
  constexpr int bf16 = 1;
  const bool expert_down_b8 = tune_a3 && n == 1408 && k == 4096 && batch == 8;
  const bool expert_down_b4 = tune_a3 && n == 1408 && k == 4096 && batch == 4;
  const bool expert_gate_up = tune_a3 && n == 2816 && k == 4096 && batch == 4;
  const bool dense = tune_a3 && n == 4096 && (k == 12288 || k == 10944) && batch == 1;
  const int gram_tile = (dense && k == 10944) || expert_down_b4 ? 128 : kCubeTile;
  plan.update_rows = std::min(n, kCubeTile);
  plan.update_columns = std::min(k, kCubeTile);
  // Use wider tiles for the rectangular product and write back each
  // 256-column stripe with the same vector scratch capacity.
  if (expert_down_b8) {
    plan.update_rows = 128;
    plan.update_columns = 1024;
  } else if (expert_down_b4 || expert_gate_up || dense) {
    plan.update_columns = 512;
    if (dense) {
      plan.update_rows = 384;
    }
  }
  plan.update_column_major = dense || expert_down_b4;
  plan.gram = make_plan(n, k, batch, bf16, false, true, gram_tile);
  plan.square = make_plan(n, n, batch, bf16, false, false);
  CubeTiling tiling;
  if (plan.gram.cores == 0 || plan.square.cores == 0 ||
      !make_tiling(n, k, n, plan.update_rows, plan.update_columns, bf16, false, false, tiling)) {
    plan.gram.cores = 0;
    return plan;
  }
  // A wide update can use more cores than either triangular product.
  const int row_tiles = (n + plan.update_rows - 1) / plan.update_rows;
  const int col_tiles = (k + plan.update_columns - 1) / plan.update_columns;
  auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  plan.gram.cores = std::min<int64_t>(platform->GetCoreNumAic(), static_cast<int64_t>(batch) * row_tiles * col_tiles);
  plan.square.cores = plan.gram.cores;
  static_assert(sizeof(tiling) <= sizeof(plan.update_tiling));
  std::memcpy(plan.update_tiling, &tiling, sizeof(tiling));
  return plan;
}

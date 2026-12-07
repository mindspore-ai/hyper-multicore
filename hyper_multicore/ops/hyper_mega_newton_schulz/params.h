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
#include <cstdint>

#define HMC_NEWTON_SCHULZ_JOIN(name, suffix) name##suffix
#define HMC_NEWTON_SCHULZ_SYMBOL(name, suffix) HMC_NEWTON_SCHULZ_JOIN(name, suffix)

struct SymmetricPlan {
  uint32_t tiling[128];
  int n;
  int k;
  int batch;
  int tile;
  int cores;
  int dtype;
  int trans_a;
  int trans_b;
  int k_splits;
};

SymmetricPlan make_symm_gemm_plan(int n, int k, int batch, int dtype, bool trans_a, bool trans_b, int matrix_arch = 0);

constexpr int kVectorTile = 64;
constexpr int kCubeTile = 256;

struct FusedNewtonSchulzPlan {
  SymmetricPlan gram;
  SymmetricPlan square;
  uint32_t update_tiling[96];
  float a;
  float b;
  float c;
};

// Ascend 910B limits each kernel's argument payload, including the five GM addresses.
static_assert(sizeof(FusedNewtonSchulzPlan) + 5 * sizeof(uint64_t) <= 1536);

FusedNewtonSchulzPlan make_fused_newton_schulz_plan(int n, int k, int batch, bool transposed, int matrix_arch = 0);

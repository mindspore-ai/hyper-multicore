// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "matmul/mat_mul_v3/op_kernel/mat_mul_base_kernel.h"

namespace MulticoreMatmul {

// CANN 9.1 arch22, ND BF16, no bias, no Split-K.
// MatmulBaseBlock indexes physical AICs; phase owns the full 24-AIC Cube grid.
using NdNoT = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using NdTr  = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
static_assert(sizeof(MatmulTilingData) == 280, "Unexpected MatMulV3 tiling layout");

template <typename AType, typename BType, const MatmulConfig &Config>
__aicore__ inline void ExecuteImpl(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling) {
  MatmulTilingData data;
  auto dst = reinterpret_cast<uint64_t *>(&data);
  auto src = reinterpret_cast<const __gm__ uint64_t *>(tiling);
  for (uint32_t i = 0; i < sizeof(data) / sizeof(uint64_t); ++i) {
    dst[i] = src[i];
  }
  AscendC::TPipe pipe;
  MatmulBaseKernel<AType, BType, NdNoT, NdNoT, MatmulBaseBlock, Config> op;
  op.Init(a, b, c, nullptr, nullptr, nullptr, &data, &pipe);
  op.Process();
  AscendC::PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Forward Linear: Y[M, N] = X[M, K] @ W[N, K]^T (transA=false, transB=true)
template <const MatmulConfig &Config>
__aicore__ inline void ExecuteNT(GM_ADDR x, GM_ADDR weight, GM_ADDR out, GM_ADDR tiling) {
  ExecuteImpl<NdNoT, NdTr, Config>(x, weight, out, tiling);
}

// Backward dX: dX[M, N] = dY[M, K] @ W[K, N] (transA=false, transB=false)
template <const MatmulConfig &Config>
__aicore__ inline void ExecuteNN(GM_ADDR dy, GM_ADDR weight, GM_ADDR dx, GM_ADDR tiling) {
  ExecuteImpl<NdNoT, NdNoT, Config>(dy, weight, dx, tiling);
}

// Backward dW: dW[M, N] = dY[K, M]^T @ X[K, N] (transA=true, transB=false)
template <const MatmulConfig &Config>
__aicore__ inline void ExecuteTN(GM_ADDR dy, GM_ADDR x, GM_ADDR dw, GM_ADDR tiling) {
  ExecuteImpl<NdTr, NdNoT, Config>(dy, x, dw, tiling);
}

}  // namespace MulticoreMatmul

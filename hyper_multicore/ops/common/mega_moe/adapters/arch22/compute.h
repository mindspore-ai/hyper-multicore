// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// CANN also emits a matmul workspace prologue in the generated vector wrapper.
#include "matmul_intf.h"

#ifdef __DAV_CUBE__
#include "gmm.h"
#include "../../indexed_gmm.h"
#include "bmm.h"
namespace MulticoreRuntime {
// Each dense invocation drains FIX in Matrix::Run. There is no cross-tile batch.
template <bool Backward>
struct IndexedWaveBatch {
  __aicore__ inline void Finish() {}
  __aicore__ inline void BeginWave(uint32_t) {}
  __aicore__ inline void Run(const MulticoreMx::MxGmmDescriptor &r, MulticoreMx::MxGmmBuffers b) {
    MulticoreMx::ExecuteProjection(r, b, true);
  }
};
}  // namespace MulticoreRuntime
#else
#include "swiglu.h"
#include "../../indexed_activation.h"
#include "epilogue.h"
#include "../../indexed_gradient.h"
#endif

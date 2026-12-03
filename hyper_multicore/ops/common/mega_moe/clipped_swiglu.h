/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 */
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_

#if !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
#define HMC_CLIPPED_SWIGLU_WORKER
// Both CANN gradient workers consume this record for contiguous gate-first rows.
struct ClippedSwigluGradTilingData {
  int64_t coreNumAll, dimBatchSize, dim2H, isLongH;
  float alpha, limit, bias;
  int64_t ubMaxPair, groupNum;
};

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "adapters/arch35/swiglu/clipped_swiglu_worker.h"
#else
struct ClippedSwigluTilingData {
  int64_t coreNumAll, dimBatchSize, dim2H, isLongH, isGroup, isInterleaved;
  float gluAlpha, gluLimit, gluBias;
  int64_t ubMaxPair, groupNum;
};

#include "../../clipped_swiglu/clipped_swiglu.hpp"
#include "../../clipped_swiglu_grad/clipped_swiglu_grad.h"

namespace MulticoreRuntime {
template <bool Backward>
__aicore__ inline void RunClippedSwiGlu(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows, int64_t width,
                                      float limit, bool clampAfterSilu) {
  // Reserve UB for the vendor double-buffered input and FP32 temporaries.
  constexpr int64_t tilePairs = 3072;
  constexpr int64_t alignedChannels = 32 / sizeof(bfloat16_t);
  const bool longRow = width > tilePairs || width % alignedChannels != 0;
  AscendC::TPipe pipe;
  if constexpr (Backward) {
    ClippedSwigluGradTilingData tiling{1, rows, 2 * width, longRow, 1.0f, limit, 0.0f, tilePairs, 0};
    ClippedSwigluGradOps::ClippedSwigluGradBase<bfloat16_t, false, false> kernel(&tiling, &pipe, clampAfterSilu);
    kernel.Init(gradient, input, nullptr, output);
    kernel.ProcessWorker();
  } else {
    ClippedSwigluTilingData tiling{1, rows, 2 * width, longRow, 0, 0, 1.0f, limit, 0.0f, tilePairs, 0};
    ClippedSwigluOps::ClippedSwigluBase<bfloat16_t> kernel(&pipe, clampAfterSilu);
    kernel.Init(input, nullptr, output, &tiling);
    kernel.Process();
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace MulticoreRuntime
#endif
#endif
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_

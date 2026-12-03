/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 */
#ifndef HYPER_MULTICORE_OPS_MEGA_MOE_ARCH35_CLIPPED_SWIGLU_WORKER_H_
#define HYPER_MULTICORE_OPS_MEGA_MOE_ARCH35_CLIPPED_SWIGLU_WORKER_H_

#include "clipped_swiglu/arch35/clipped_swiglu_kernel.h"
#include "clipped_swiglu_grad/arch35/clipped_swiglu_grad_kernel.h"

namespace MulticoreRuntime {
template <bool Backward, bool AfterSilu>
__aicore__ inline void RunArch35ClippedSwiGlu(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows,
                                            int64_t width, float limit) {
  constexpr int64_t alignedChannels = 32 / sizeof(bfloat16_t);
  AscendC::TPipe pipe;
  if constexpr (Backward) {
    // The gradient kernel reserves 40 bytes per pair across its queues and scratch.
    constexpr int64_t tilePairs = 4096;
    const bool longRow = width > tilePairs || width % alignedChannels != 0;
    ClippedSwigluGradTilingData tiling{1, rows, 2 * width, longRow, 1.0f, limit, 0.0f, tilePairs, 0};
    ClippedSwigluGradArch35Op::ClippedSwigluGradArch35Kernel<bfloat16_t, false, false, AfterSilu>
        kernel(&tiling, &pipe);
    kernel.Init(gradient, input, nullptr, output);
    kernel.ProcessWorker();
  } else {
    // Size the vendor's double-buffered input and output queues and scratch to fit UB.
    constexpr int64_t tilePairs = 8192;
    const int64_t alignedWidth = (width + alignedChannels - 1) / alignedChannels * alignedChannels;
    const int64_t tileWidth = alignedWidth < tilePairs ? alignedWidth : tilePairs;
    const int64_t maxTileRows = tilePairs / tileWidth;
    const int64_t tileRows = rows < maxTileRows ? rows : maxTileRows;
    ClippedSwigluArch35TilingData tiling{1, rows, width, 0, tileRows, tileWidth, 1.0f, limit, 0.0f};
    ClippedSwigluOp::ClippedSwigluKernel<bfloat16_t, false, false, AfterSilu ? 1 : 0> kernel(&tiling, &pipe);
    kernel.Init(input, nullptr, output);
    kernel.Process();
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

template <bool Backward>
__aicore__ inline void RunClippedSwiGlu(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows, int64_t width,
                                      float limit, bool clampAfterSilu) {
  if (clampAfterSilu) {
    RunArch35ClippedSwiGlu<Backward, true>(input, gradient, output, rows, width, limit);
  } else {
    RunArch35ClippedSwiGlu<Backward, false>(input, gradient, output, rows, width, limit);
  }
}

}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_OPS_MEGA_MOE_ARCH35_CLIPPED_SWIGLU_WORKER_H_

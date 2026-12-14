/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under CANN Open Software License Agreement Version 1.0.
 */
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_

#if !defined(__DAV_C220_CUBE__) && !defined(__DAV_CUBE__)
#define HMC_CLIPPED_SWIGLU_WORKER
struct ClippedSwigluGradTilingData {
  int64_t coreNumAll, dimBatchSize, dim2H, isLongH;
  float alpha, limit, bias;
  int64_t ubMaxPair, groupNum;
};

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "clipped_swiglu/arch35/clipped_swiglu_kernel.h"
#include "clipped_swiglu_grad/arch35/clipped_swiglu_grad_kernel.h"
#else
struct ClippedSwigluTilingData {
  int64_t coreNumAll, dimBatchSize, dim2H, isLongH, isGroup, isInterleaved;
  float gluAlpha, gluLimit, gluBias;
  int64_t ubMaxPair, groupNum;
};

// The standalone include names its only projection input x.
#pragma push_macro("ORIG_DTYPE_X")
#undef ORIG_DTYPE_X
#define ORIG_DTYPE_X ORIG_DTYPE_DISPATCH_TARGET
#include "../../clipped_swiglu/clipped_swiglu.hpp"
#pragma pop_macro("ORIG_DTYPE_X")
#include "../../clipped_swiglu_grad/clipped_swiglu_grad.h"
#endif

namespace MulticoreRuntime {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
template <uint64_t Mode>
__aicore__ inline void RunClippedSwiGluForward(GM_ADDR input, GM_ADDR output,
                                               const ClippedSwigluArch35TilingData &tiling, AscendC::TPipe &pipe) {
  ClippedSwigluOp::ClippedSwigluKernel<DTYPE_DISPATCH_TARGET, false, false, Mode> kernel(&tiling, &pipe);
  kernel.Init(input, nullptr, output);
  kernel.Process();
}
#endif

template <bool Backward>
__aicore__ inline void RunClippedSwiGlu(GM_ADDR input, GM_ADDR gradient, GM_ADDR output, int64_t rows, int64_t width,
                                      float limit, bool afterSilu) {
  constexpr int64_t alignment = 32 / sizeof(DTYPE_DISPATCH_TARGET);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  constexpr int64_t gradPairs = 4096;
#else
  constexpr int64_t gradPairs = 3072;
#endif
  const bool longRow = width > gradPairs || width % alignment != 0;
  AscendC::TPipe pipe;
  if constexpr (Backward) {
    ClippedSwigluGradTilingData tiling{1, rows, 2 * width, longRow, 1.0f, limit, 0.0f, gradPairs, 0};
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    ClippedSwigluGradArch35Op::ClippedSwigluGradArch35Kernel<DTYPE_DISPATCH_TARGET, false, false>
        kernel(&tiling, &pipe, afterSilu);
#else
    ClippedSwigluGradOps::ClippedSwigluGradBase<DTYPE_DISPATCH_TARGET, false, false> kernel(&tiling, &pipe, afterSilu);
#endif
    kernel.Init(gradient, input, nullptr, output);
    kernel.ProcessWorker();
  } else {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    constexpr int64_t forwardPairs = 8192;
    const int64_t alignedWidth = (width + alignment - 1) / alignment * alignment;
    const int64_t tileWidth = alignedWidth < forwardPairs ? alignedWidth : forwardPairs;
    const int64_t maxTileRows = forwardPairs / tileWidth;
    ClippedSwigluArch35TilingData tiling{1, rows, width, 0, rows < maxTileRows ? rows : maxTileRows,
                                       tileWidth, 1.0f, limit, 0.0f};
    if (afterSilu) {
      RunClippedSwiGluForward<1>(input, output, tiling, pipe);
    } else {
      RunClippedSwiGluForward<0>(input, output, tiling, pipe);
    }
#else
    ClippedSwigluTilingData tiling{1, rows, 2 * width, longRow, 0, 0, 1.0f, limit, 0.0f, gradPairs, 0};
    ClippedSwigluOps::ClippedSwigluBase<DTYPE_DISPATCH_TARGET> kernel(&pipe, afterSilu);
    kernel.Init(input, nullptr, output, &tiling);
    kernel.Process();
#endif
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace MulticoreRuntime
#endif
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_CLIPPED_SWIGLU_H_

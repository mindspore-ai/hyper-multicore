// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
#include "kernel_operator.h"

// Scalar tiling inputs read by the locked CANN MoeInitRoutingV2Grad kernels.
struct MoeInitRoutingV2GradRegbaseSplitHTilingData {
  int64_t n, kUbFactor, k, activeNum, h, hBlockFactor, hUbFactor, numBlocks;
};
struct MoeInitRoutingV2GradRegbaseFullLoadTilingData {
  int64_t n, nBlockFactor, nUbFactor, k, activeNum, h, hUbFactor, numBlocks;
  int64_t span = 0, partials = 0, firstRow = 0;
};
struct MoeInitRoutingV2GradRegbaseTilingData {
  int64_t n, nBlockFactor, nUbFactor, k, kUbFactor, activeNum, h, hUbFactor, numBlocks;
};

#include "moe_init_routing_v2_grad/moe_init_routing_v2_grad_base_arch35.h"
#include "moe_init_routing_v2_grad/moe_init_routing_v2_grad_arch35.h"
#include "moe_init_routing_v2_grad/moe_init_routing_v2_grad_full_load.h"
#include "moe_init_routing_v2_grad/moe_init_routing_v2_grad_split_h.h"

namespace MulticoreMx {
// Up to this fanout the native tiler uses full-load reduction for any row width.
constexpr int64_t kFullLoadTopK = 10;
struct TokenUnpermuteBlocks {
  int64_t factor, count;
  bool split_hidden;
};

// Align with the arch35 tiler behind aclnnMoeTokenPermuteGrad. Full-load
// and Regbase can group the Top-K sum differently, so keep the selection.
__aicore__ inline TokenUnpermuteBlocks TileTokenUnpermute(
    int64_t rows, int64_t hidden, int64_t top_k, int64_t workers, bool ordered = false) {
  constexpr int64_t kSplitHiddenTopK = 64;
  constexpr int64_t kCacheLineBytes = 512;
  const bool split_hidden = !ordered && top_k <= kSplitHiddenTopK && rows < workers &&
                            rows < hidden / kCacheLineBytes / sizeof(bfloat16_t);
  const int64_t extent = split_hidden ? hidden : rows;
  const int64_t factor = Ops::Base::CeilDiv(extent, workers);
  return {factor, Ops::Base::CeilDiv(extent, factor), split_hidden};
}

template <class Kernel, class Tiling>
__aicore__ inline void RunTokenUnpermute(GM_ADDR input, GM_ADDR mapping, GM_ADDR output,
                                        const Tiling &tiling) {
  AscendC::TPipe pipe;
  Kernel kernel(&tiling);
  kernel.Init(input, mapping, output, &pipe);
  kernel.Process();
  AscendC::PipeBarrier<PIPE_ALL>();
  pipe.Destroy();
}

// Stage all K rows together so H tiling never changes the FP32 addition order.
__aicore__ inline __attribute__((noinline)) void UnpermuteTokensExpertOrder(
    GM_ADDR input, GM_ADDR mapping, GM_ADDR output, int64_t rows, int64_t hidden, int64_t top_k,
    int64_t ub_bytes, int64_t first, int64_t length, int64_t span) {
  using MoeInitRoutingV2Grad::ACTIVE_MODE;
  using MoeInitRoutingV2Grad::BLOCK_SIZE;
  using MoeInitRoutingV2Grad::DOUBLE_BUFFER;
  using MoeInitRoutingV2Grad::MoeInitRoutingV2GradFullLoadCompute;
  constexpr int64_t align = BLOCK_SIZE / sizeof(bfloat16_t);
  const int64_t parts = (span == 1 || span % top_k == 0) ? 0 : Ops::Base::CeilDiv(top_k - 1, span) + 1;
  const int64_t row_bytes = (DOUBLE_BUFFER * top_k + 1) * sizeof(bfloat16_t) + parts * sizeof(float);
  const int64_t width = Ops::Base::CeilAlign(hidden, align);
  const int64_t tile = Ops::Base::FloorAlign(ub_bytes / row_bytes, align);
  if (!tile) AscendC::Trap();
  const MoeInitRoutingV2GradRegbaseFullLoadTilingData tiling{
      rows, length, tile < width ? 1 : tile / width, top_k, rows * top_k, hidden,
      tile < width ? tile : width, 1, span, parts, first};
  using Kernel = MoeInitRoutingV2GradFullLoadCompute<bfloat16_t, ACTIVE_MODE, true>;
  RunTokenUnpermute<Kernel>(input, mapping, output, tiling);
}

__aicore__ inline void UnpermuteTokens(GM_ADDR input, GM_ADDR mapping, GM_ADDR output,
                                      int64_t rows, int64_t hidden, int64_t top_k, int64_t ub_bytes,
                                      const TokenUnpermuteBlocks &blocks) {
  using MoeInitRoutingV2Grad::ACTIVE_MODE;
  using MoeInitRoutingV2Grad::BLOCK_SIZE;
  using MoeInitRoutingV2Grad::DOUBLE_BUFFER;
  using MoeInitRoutingV2Grad::MoeInitRoutingV2GradCompute;
  using MoeInitRoutingV2Grad::MoeInitRoutingV2GradFullLoadCompute;
  using MoeInitRoutingV2Grad::MoeInitRoutingV2GradSplitHCompute;
  using Ops::Base::CeilAlign;
  using Ops::Base::FloorAlign;
  constexpr int64_t kAlign = BLOCK_SIZE / sizeof(bfloat16_t);
  const int64_t active = rows * top_k;
  const int64_t full_row_bytes = (DOUBLE_BUFFER * top_k + 1) * sizeof(bfloat16_t);
  const int64_t extent = blocks.split_hidden ? blocks.factor : hidden;
  const int64_t full_load_bytes = CeilAlign(extent, kAlign) * full_row_bytes;
  const int64_t full_load_rows = ub_bytes / full_load_bytes;
  const int64_t full_load_tile = FloorAlign(ub_bytes / full_row_bytes, kAlign);
  if (blocks.split_hidden) {
    const MoeInitRoutingV2GradRegbaseSplitHTilingData tiling{
        rows, full_load_rows ? full_load_rows : 1, top_k, active, hidden, blocks.factor,
        full_load_rows ? blocks.factor : full_load_tile, blocks.count};
    RunTokenUnpermute<MoeInitRoutingV2GradSplitHCompute<bfloat16_t, ACTIVE_MODE>>(input, mapping, output, tiling);
  } else if (full_load_rows || top_k <= kFullLoadTopK) {
    const MoeInitRoutingV2GradRegbaseFullLoadTilingData tiling{
        rows, blocks.factor, full_load_rows ? full_load_rows : 1, top_k, active, hidden,
        full_load_rows ? CeilAlign(hidden, kAlign) : full_load_tile, blocks.count};
    RunTokenUnpermute<MoeInitRoutingV2GradFullLoadCompute<bfloat16_t, ACTIVE_MODE>>(input, mapping, output, tiling);
  } else {
    constexpr int64_t kStagedRowBytes = DOUBLE_BUFFER * sizeof(bfloat16_t);
    constexpr int64_t kAccumulatedRowBytes = sizeof(bfloat16_t) + sizeof(float);
    constexpr int64_t kRowBytes = kStagedRowBytes + kAccumulatedRowBytes;
    const int64_t aligned = CeilAlign(hidden, kAlign);
    const bool fits = aligned * kRowBytes <= ub_bytes;
    const int64_t hidden_tile = fits ? aligned : FloorAlign(ub_bytes / kRowBytes, kAlign);
    const int64_t top_k_tile = fits ? (ub_bytes - kAccumulatedRowBytes * aligned) / (kStagedRowBytes * aligned) : 1;
    const MoeInitRoutingV2GradRegbaseTilingData tiling{
        rows, blocks.factor, 1, top_k, top_k_tile, active, hidden, hidden_tile, blocks.count};
    RunTokenUnpermute<MoeInitRoutingV2GradCompute<bfloat16_t, ACTIVE_MODE>>(input, mapping, output, tiling);
  }
}
}  // namespace MulticoreMx

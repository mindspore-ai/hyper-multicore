// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#pragma once
#include "kernel_operator.h"

namespace MulticoreMx {
__aicore__ inline void CheckMxRange(uint64_t offset, uint64_t bytes, uint64_t capacity) {
  if (offset > capacity || bytes > capacity - offset) AscendC::Trap();
}

__aicore__ inline void ZeroMxMatrix(GM_ADDR address, uint64_t words, uint32_t lane, uint32_t cubes) {
  constexpr uint64_t words_per_line = 16;
  AscendC::GlobalTensor<uint32_t> output;
  output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(address), words);
  // A lane owns each full cache line, including write-back.
  for (uint64_t start = lane * words_per_line; start < words; start += cubes * words_per_line) {
    for (uint64_t i = start; i < words && i < start + words_per_line; ++i) output.SetValue(i, 0);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                     AscendC::DcciDst::CACHELINE_OUT>(output[start]);
  }
}
}  // namespace MulticoreMx

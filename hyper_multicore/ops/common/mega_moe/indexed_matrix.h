// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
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

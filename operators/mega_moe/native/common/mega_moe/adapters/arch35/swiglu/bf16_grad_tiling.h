// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define MULTICORE_BF16_INLINE __aicore__ inline
#else
#define MULTICORE_BF16_INLINE inline
#endif

namespace MulticoreBf16 {
template <typename Tiling>
MULTICORE_BF16_INLINE Tiling MakeSwiGluGradTiling(int64_t rows, int64_t columns) {
  return {rows, columns, rows, columns, rows, columns, 248 * 1024, 1, 1, 1};
}
}  // namespace MulticoreBf16
#undef MULTICORE_BF16_INLINE

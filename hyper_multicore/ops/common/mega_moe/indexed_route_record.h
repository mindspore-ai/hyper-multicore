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
// Indexed forward Dispatch storage for NPU_ARCH=3510.
#pragma once
#include <cstdint>
#include "contracts/moe_inline.h"
#include "contracts/mx_launch_descriptor.h"

namespace MulticoreMx {
constexpr uint32_t kIndexedSortWordsPerRoute = 6;
constexpr uint32_t kIndexedRecordWords = 2;
constexpr uint32_t kDispatchTileRows = 128;

// Both banks coexist with the index and probability tiles. MX scales are
// stored densely in GM but each UB row starts at a 32-byte boundary.
HMC_MOE_INLINE uint32_t LocalMxBatchSize(uint32_t width) {
  if (!width || width % 64 || width > MX_ROUTE_UB_BYTES / 2) return 0;
  const uint32_t scale_stride = (width / 32 + 31) / 32 * 32;
  constexpr uint32_t reserved = kDispatchTileRows * (kIndexedRecordWords + 1) * sizeof(uint32_t);
  static_assert(reserved < MX_ROUTE_UB_BYTES);
  const uint32_t fit = (MX_ROUTE_UB_BYTES - reserved) / (2 * (width + scale_stride));
  return fit > kDispatchTileRows ? kDispatchTileRows : fit;
}

HMC_MOE_INLINE uint32_t IndexedAlignedRoutes(uint32_t routes) {
    return (routes + 7) / 8 * 8;
}

HMC_MOE_INLINE uint32_t IndexedSortWords(uint32_t routes) {
    return kIndexedSortWordsPerRoute * IndexedAlignedRoutes(routes);
}
}  // namespace MulticoreMx

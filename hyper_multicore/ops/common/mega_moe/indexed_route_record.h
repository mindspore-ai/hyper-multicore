// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Indexed forward Dispatch storage for NPU_ARCH=3510.
#pragma once
#include <cstdint>

namespace MulticoreMx {
constexpr uint32_t kIndexedSortWordsPerRoute = 6;
constexpr uint32_t kIndexedRecordWords = 2;
constexpr uint32_t kDispatchTileRows = 128;

__aicore__ inline uint32_t IndexedAlignedRoutes(uint32_t routes) {
    return (routes + 7) / 8 * 8;
}

__aicore__ inline uint32_t IndexedSortWords(uint32_t routes) {
    return kIndexedSortWordsPerRoute * IndexedAlignedRoutes(routes);
}
}  // namespace MulticoreMx

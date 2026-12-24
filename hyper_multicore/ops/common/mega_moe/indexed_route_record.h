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
// Indexed forward Dispatch storage shared by device route providers.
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

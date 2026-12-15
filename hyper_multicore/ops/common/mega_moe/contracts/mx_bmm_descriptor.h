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
#include <stddef.h>
#include <stdint.h>

namespace MulticoreMx {
// TaskDesc.extra_value_0 indexes an 88-byte slot in the shared BMM table.
constexpr size_t MX_BMM_SLOT_BYTES = 88;
constexpr size_t MX_BMM_HEADER_BYTES = 24;
constexpr size_t MX_STREAMK_RECORD_BYTES = 192;
constexpr uint32_t MX_STREAMK_TILE_EDGE = 256;
}  // namespace MulticoreMx

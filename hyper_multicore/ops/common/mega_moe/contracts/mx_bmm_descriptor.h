// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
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

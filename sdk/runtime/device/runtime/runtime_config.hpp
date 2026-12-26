/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HMC_PRODUCT_RUNTIME_CONFIG_HPP_
#define HMC_PRODUCT_RUNTIME_CONFIG_HPP_
#include <cstdint>
#include "dynamic_type.h"

#if __has_include("core/runtime_config.hpp")
#include "core/runtime_config.hpp"
#else
#include "../../../include/hmc_sdk/runtime/runtime_config.hpp"
#endif

namespace MulticoreRuntime {
constexpr uint32_t EXP_TOKEN_COUNT_FLAG_CNT = EVENT_LANE_COUNT;
constexpr uint32_t DISPATCH_TOKEN_UB_SIZE = EVENT_SCRATCH_BYTES;
}  // namespace MulticoreRuntime
#endif  // HMC_PRODUCT_RUNTIME_CONFIG_HPP_

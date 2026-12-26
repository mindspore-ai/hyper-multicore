/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HMC_PRODUCT_PROGRAM_WORKER_H_
#define HMC_PRODUCT_PROGRAM_WORKER_H_
#include "kernel_operator.h"
#include "runtime_config.hpp"
#if __has_include("core/program_worker.h")
#include "core/program_worker.h"
#else
#include "../../../include/hmc_sdk/runtime/program_worker.h"
#endif
#endif  // HMC_PRODUCT_PROGRAM_WORKER_H_

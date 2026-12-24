// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "swi_glu/swi_glu_bf16.hpp"
// The indexed entry disables compiler-inserted synchronization.
#define HMC_INDEXED_SWIGLU_EXPLICIT_SYNC
#include "swi_glu_grad/swi_glu_grad_bf16.hpp"
#undef HMC_INDEXED_SWIGLU_EXPLICIT_SYNC
#include "common/mega_moe/routing_probabilities.h"

namespace MulticoreMx {
enum class MxQuantAxes : uint32_t { DUAL, ROW, COLUMN };
}  // namespace MulticoreMx

// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The same route and wire contracts run on AIV and in host-side checks.
#ifdef __NPU_ARCH__
#define HMC_MOE_INLINE __aicore__ inline
#else
#define HMC_MOE_INLINE inline
#endif

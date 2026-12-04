/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MHC_LIMITS_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MHC_LIMITS_H_

#include <cstdint>

namespace MegaMhcLimits {
constexpr uint32_t FORWARD_MAX_HIDDEN_SIZE = 12288;
constexpr uint32_t RMS_GRAD_DOUBLE_BUFFER_ELEMENTS = 5760;

// The one-row SplitN task allocates dy, x, dx, gamma, dgamma, and one BF16-aligned rstd queue.
constexpr uint64_t RmsGradSingleBufferUbBytes(uint64_t hiddenSize) {
  return (5 * hiddenSize + 16) * sizeof(float);
}
}  // namespace MegaMhcLimits

#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MHC_LIMITS_H_

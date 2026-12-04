// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdlib>
#include <string_view>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

namespace hmc {
// The native caching allocator orders same-stream reuse and physical release
// with host-queued launches. Other allocators need a retained tensor.
inline bool can_reuse_queued_workspace() {
  static const bool caching_enabled = [] {
    const char *uncached = std::getenv("PYTORCH_NO_NPU_MEMORY_CACHING");
    return uncached == nullptr || std::string_view(uncached) == "0";
  }();
  return caching_enabled && c10_npu::NPUCachingAllocator::name() == "native";
}
}  // namespace hmc

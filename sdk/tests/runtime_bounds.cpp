// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include "hmc_sdk/runtime/runtime_storage_bounds_host.h"

int main() {
  using MulticoreRuntime::AppendRuntimeStorageBounds;
  using MulticoreRuntime::RuntimeStorageBounds;
  using MulticoreRuntime::RuntimeStorageBoundsOffset;
  alignas(8) std::array<unsigned char, 32> data{};
  if (AppendRuntimeStorageBounds(data.data(), data.size(), 9, 64, 4096) != data.size()) return 1;
  RuntimeStorageBounds bounds{};
  std::memcpy(&bounds, data.data() + RuntimeStorageBoundsOffset(9), sizeof(bounds));
  if (bounds.runtime_config_bytes != 64 || bounds.event_counter_bytes != 4096) return 2;
  if (AppendRuntimeStorageBounds(data.data(), data.size() - 1, 9, 64, 4096) != 0) return 3;
  if (AppendRuntimeStorageBounds(data.data(), data.size(), 9, 63, 4096) != 0) return 4;
  if (AppendRuntimeStorageBounds(data.data(), data.size(), 9, 64, 4095) != 0) return 5;
  return 0;
}

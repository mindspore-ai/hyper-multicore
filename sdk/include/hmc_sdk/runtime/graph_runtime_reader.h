// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_SDK_GRAPH_RUNTIME_READER_H_
#define HMC_SDK_GRAPH_RUNTIME_READER_H_
#include "runtime_config.hpp"

namespace MulticoreRuntime {
// The component specifies the byte offset following its native tiling.
struct GraphRuntimeReader {
  template <class Program>
  __aicore__ static inline bool Validate(__gm__ uint8_t *runtime, __gm__ uint8_t *tiling) {
    auto bounds = reinterpret_cast<__gm__ RuntimeStorageBounds *>(tiling + Program::RUNTIME_BOUNDS_OFFSET);
    return isRuntimeStorageValid(runtime, bounds->runtime_config_bytes, bounds->event_counter_bytes);
  }
};
}  // namespace MulticoreRuntime
#endif  // HMC_SDK_GRAPH_RUNTIME_READER_H_

// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_SDK_NATIVE_RUNTIME_READER_H_
#define HMC_SDK_NATIVE_RUNTIME_READER_H_
#include "runtime_config.hpp"

namespace MulticoreRuntime {
template <uint32_t RuntimeSlot, uint32_t EventSlot>
struct NativeStorageReader {
  __aicore__ static inline bool Validate(__gm__ uint8_t *runtime, __gm__ uint8_t *tiling,
                                         uint32_t partitions, uint32_t local_groups) {
    const int64_t runtime_bytes = getExtraValueFromTiling(tiling, RuntimeSlot);
    const int64_t event_bytes = getExtraValueFromTiling(tiling, EventSlot);
    return runtime_bytes > 0 && event_bytes > 0 && partitions > 0 && local_groups > 0 &&
           isRuntimeStorageValid(runtime, runtime_bytes, event_bytes, partitions, local_groups);
  }
};
}  // namespace MulticoreRuntime
#endif  // HMC_SDK_NATIVE_RUNTIME_READER_H_

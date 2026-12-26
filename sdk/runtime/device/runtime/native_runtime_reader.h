// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_PRODUCT_NATIVE_RUNTIME_READER_H_
#define HMC_PRODUCT_NATIVE_RUNTIME_READER_H_
#include "runtime_config.hpp"
#if __has_include("core/native_runtime_reader.h")
#include "core/native_runtime_reader.h"
#else
#include "../../../include/hmc_sdk/runtime/native_runtime_reader.h"
#endif

namespace MulticoreRuntime {
// Adapt the legacy launch slots to an explicit local group count.
template <uint32_t RuntimeSlot, uint32_t EventSlot, uint32_t PartitionSlot, uint32_t GroupSlot>
struct NativeRuntimeReader {
  template <class Program>
  __aicore__ static inline bool Validate(__gm__ uint8_t *runtime, __gm__ uint8_t *tiling) {
    const int64_t partitions = getExtraValueFromTiling(tiling, PartitionSlot);
    const int64_t total = getExtraValueFromTiling(tiling, GroupSlot);
    if (partitions <= 0 || partitions > UINT32_MAX ||
        total < partitions || total > UINT32_MAX || total % partitions != 0) return false;
    return NativeStorageReader<RuntimeSlot, EventSlot>::Validate(
      runtime, tiling, static_cast<uint32_t>(partitions), static_cast<uint32_t>(total / partitions));
  }
};
}  // namespace MulticoreRuntime
#endif  // HMC_PRODUCT_NATIVE_RUNTIME_READER_H_

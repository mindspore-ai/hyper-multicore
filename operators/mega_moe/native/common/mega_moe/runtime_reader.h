// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "hmc_sdk/runtime/native_runtime_reader.h"

namespace MulticoreMoE {
// BF16 and MX share the runtime bytes, event bytes, EP and expert-count slots.
struct RuntimeReader {
  template <class Program>
  __aicore__ static inline bool Validate(__gm__ uint8_t *runtime, __gm__ uint8_t *tiling) {
    const int64_t partitions = MulticoreRuntime::getExtraValueFromTiling(tiling, 1);
    const int64_t experts = MulticoreRuntime::getExtraValueFromTiling(tiling, 2);
    if (partitions <= 0 || partitions > UINT32_MAX || experts < partitions ||
        experts > UINT32_MAX || experts % partitions != 0) {
      return false;
    }
    return MulticoreRuntime::NativeStorageReader<6, 7>::Validate(
        runtime, tiling, static_cast<uint32_t>(partitions), static_cast<uint32_t>(experts / partitions));
  }
};
}  // namespace MulticoreMoE

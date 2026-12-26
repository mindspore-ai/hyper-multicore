// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_OPS_COMMON_SHMEM_TASK_OPTIONS_H_
#define HYPER_MULTICORE_OPS_COMMON_SHMEM_TASK_OPTIONS_H_
#include <cstdint>
#include "hmc_sdk/runtime/runtime_config.hpp"

namespace MulticoreRuntime {
// Mirrors the option definitions in the public SHMEM transfer contract.
enum class ShmemTaskPartition : uint32_t {
  FIXED_ROWS = 0,
  RUNTIME_ROWS = 2,
};
enum class ShmemTransferEngine : uint32_t { MTE = 0, UDMA = 16 };
enum class ShmemTransferOptions : uint32_t { SINGLE = 0, DUAL_QP = 32, PAIR_LEADER = 64, PAIR_FOLLOWER = 128 };
inline __aicore__ bool UsesDualQp(const TaskDesc &task) { return (task.extra_value_1 & 32U) != 0; }
inline __aicore__ uint32_t GetShmemPairRole(const TaskDesc &task) { return task.extra_value_1 & 192U; }
inline __aicore__ ShmemTransferEngine GetShmemTransferEngine(const TaskDesc &task) {
  return static_cast<ShmemTransferEngine>(task.extra_value_1 & 16U);
}
}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_OPS_COMMON_SHMEM_TASK_OPTIONS_H_

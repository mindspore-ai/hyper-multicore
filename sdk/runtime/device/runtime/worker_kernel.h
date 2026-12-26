/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Compatibility entry for existing workers with the original four template arguments.
#pragma once
#include "program_worker.h"
#include "native_runtime_reader.h"

namespace MulticoreRuntime {
enum class RuntimeStorageBoundsPolicy : uint32_t {
  NATIVE_TILING = 0,
  GRAPH_OWNED = 1,
};

template <RuntimeStorageBoundsPolicy Policy>
struct LegacyRuntimeReader : NativeRuntimeReader<6, 7, 1, 2> {};

template <>
struct LegacyRuntimeReader<RuntimeStorageBoundsPolicy::GRAPH_OWNED> : GraphRuntimeReader {};

struct LegacyCompletionPolicy {
  __aicore__ static inline bool WorkerPublishes(TaskType task) {
    return task != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL;
  }
};

template <typename Derived, VectorWorkerPolicy WorkerPolicy = VectorWorkerPolicy::LEGACY_ODD,
          RuntimeStorageBoundsPolicy StorageBoundsPolicy = RuntimeStorageBoundsPolicy::NATIVE_TILING,
          typename InvocationProtocol = LocalInvocationProtocol>
using KernelWorkerBase = ProgramWorkerBase<Derived, WorkerPolicy, LegacyRuntimeReader<StorageBoundsPolicy>,
                                           InvocationProtocol, LegacyCompletionPolicy>;
}  // namespace MulticoreRuntime

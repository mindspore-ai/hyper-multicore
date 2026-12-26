/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <cstdint>

// Stable task numbers. Native assembly places only this program owner's
// declared extensions beside the header. Unrelated components are invisible.
namespace MulticoreRuntime {
enum struct DynamicType : uint32_t {
  DYNAMIC_EMPTY = 0,
  // HMC_LOCAL_DYNAMIC_IDS
};

constexpr uint32_t SITU_RUNTIME_PROTOCOL_VERSION = 2;

enum class TaskType : uint32_t {
  TASK_TERMINATE = 0,
  TASK_BEGIN_TASK_GRAPH = 10,
  // compute task starts from 100
  TASK_ADD_CUSTOM = 101,
  TASK_SWI_GLU = 102,
  TASK_MATMUL = 103,
  TASK_GROUPED_MATMUL = 104,
  TASK_SHMEM_PUT_MEM_SIGNAL = 105,
  TASK_SWI_GLU_GRAD = 106,
  TASK_RMS_NORM = 111,
  TASK_RMS_NORM_GRAD = 113,
  TASK_SHMEM_GET_MEM = 141,
  TASK_SITU_GLU = 147,
  TASK_SITU_GLU_GRAD = 148,
  // HMC_LOCAL_TASK_IDS
};
}  // namespace MulticoreRuntime

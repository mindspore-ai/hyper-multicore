/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_RUNTIME_CONFIG_HPP_
#define HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_RUNTIME_CONFIG_HPP_

#include <cstddef>
#include <cstdint>

#include "runtime_storage_bounds.h"

namespace MulticoreRuntime {

constexpr uint32_t MAX_TENSOR_DIMS = 4;
constexpr uint32_t MAX_INPUTS_PER_TASK = 4;
constexpr uint32_t MAX_OUTPUTS_PER_TASK = 4;

constexpr uint32_t MIN_EVENT_CAPACITY = 1024;
// Minimum Cube worker slots in the serialized runtime.
constexpr uint32_t MIN_CUBE_WORKER_CAPACITY = 24;
constexpr uint32_t MIN_GROUP_LIST_CAPACITY = 512;
constexpr uint32_t ATOMIC_ADD_VALUE_LEN = 8;
constexpr uint32_t SITU_RUNTIME_PROTOCOL_VERSION = 2;
constexpr uint32_t RUNTIME_PROTOCOL_VERSION = 3;

constexpr uint32_t GROUP_LIST_CACHE_LINE_BYTES = 128;

constexpr uint32_t UB_32B_ALIGN = 32;
constexpr uint32_t DATA_CACHE_LINE_SIZE = 64;
constexpr uint32_t EXP_TOKEN_COUNT_FLAG_CNT = UB_32B_ALIGN / sizeof(int32_t);  // 8
constexpr uint32_t DISPATCH_TOKEN_UB_SIZE = 3 * 32;

constexpr uint32_t UINT32_T_SIZE = sizeof(uint32_t);
constexpr uint32_t INT32_T_SIZE = sizeof(int32_t);
constexpr uint32_t INT64_T_SIZE = sizeof(int64_t);

constexpr uint32_t EVENT_INVALID_ID = 0xFFFFFFFF;
constexpr uint32_t EVENT_PAIR_FLAG = 0x80000000;
constexpr uint32_t PROFILE_DESC_INVALID_ID = 0xFFFFFFFF;
constexpr uint64_t RUNTIME_ADDRESS_SPACE_BYTES = 1ULL << 32;
constexpr uint32_t RUNTIME_CAPACITY_ALIGNMENT = 16;
constexpr uint32_t TASK_AICORE_INDEX_TYPE_COUNT = 3;

using TaskId = uint32_t;

enum class DeviceDiagnosticMode : uint32_t {
  DISABLED = 0,
  CYCLE_PROFILE = 1,
  TASK_TENSOR_DUMP = 2,
  WAVE_PROFILE = 3,
  PROFILE_LIGHTWEIGHT = 4,
};

enum class TaskAiCoreType : uint32_t {
  TASK_AICORE_INVALID = 0,
  TASK_AICORE_CUBE = 1,
  TASK_AICORE_VECTOR = 2,
  TASK_AICORE_MIX = 3,
};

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
  TASK_MHC_POST = 107,
  TASK_MHC_NORM_CAST = 108,
  TASK_MHC_PROJECTION = 109,
  TASK_MHC_MAPPING = 110,
  TASK_RMS_NORM = 111,
  TASK_MHC_INPUT_MIX = 112,
  TASK_RMS_NORM_GRAD = 113,
  TASK_MHC_GRAD_PREV_A = 114,
  TASK_MHC_GRAD_MAPPING = 115,
  TASK_MHC_GRAD_PHI_RMS = 116,
  TASK_MHC_GRAD_PREV_X_AND_POST = 117,
  TASK_MHC_POST_GRAD = 118,
  TASK_MHC_GRAD_PREV_A_AND_MAPPING = 119,
  TASK_GATE_SOFTPLUS = 120,
  TASK_GATE_SQRT = 121,
  TASK_GATE_ADD_BIAS = 122,
  TASK_GATE_TOPK = 123,
  TASK_GATE_GATHER = 124,
  TASK_GATE_REDUCE_SUM = 125,
  TASK_GATE_ADD_EPSILON = 126,
  TASK_GATE_DIV = 127,
  TASK_GATE_MUL_SCALE = 128,
  TASK_GATE_CAST_INDEX = 129,
  TASK_GATE_GRAD_MULS_SCALE = 130,
  TASK_GATE_GRAD_BROADCAST_DENOMINATOR = 131,
  TASK_GATE_GRAD_NEG = 132,
  TASK_GATE_GRAD_DIV_SELECTED = 133,
  TASK_GATE_GRAD_DIV_SELECTED_RATIO = 134,
  TASK_GATE_GRAD_MUL_CROSS = 135,
  TASK_GATE_GRAD_DIV_DIRECT = 136,
  TASK_GATE_GRAD_REDUCE_SUM = 137,
  TASK_GATE_GRAD_BROADCAST_ROW_SUM = 138,
  TASK_GATE_GRAD_ADD_SELECTED = 139,
  TASK_GATE_GRAD_ZEROS = 140,
  TASK_SHMEM_GET_MEM = 141,
  TASK_MX_GMM = 142,
  TASK_MX_QUANT = 143,
  TASK_MX_SWIGLU_QUANT = 145,
  TASK_MX_SWIGLU_GRAD_QUANT = 146,
  TASK_SITU_GLU = 147,
  TASK_SITU_GLU_GRAD = 148,
  TASK_MX_BMM = 152,
  TASK_MX_BMM_PARTIAL = 153,
  TASK_MX_BMM_REDUCE = 154,
  TASK_MX_RESTORE_DX = 150,
  TASK_MX_WRITE_WEIGHT_GRAD = 151,
  TASK_KDA_CONV = 160,
  TASK_KDA_PREPARE = 161,
  TASK_KDA_RECURRENCE = 162,
  TASK_KDA_NORM_GRAD = 163,
  TASK_KDA_RECOMPUTE = 164,
  TASK_KDA_STATE_GRAD = 165,
  TASK_KDA_WY_GRAD = 166,
  TASK_KDA_CONV_GRAD = 167,
  TASK_KDA_DECODE = 168,
  TASK_KDA_HALO = 169,
  TASK_KDA_SCAN = 170,
  TASK_KDA_COMPLETE = 171,
  TASK_KDA_CONFIRM = 172,
  TASK_KDA_OUTPUT = 173,
  TASK_KDA_GATES = 175,
  TASK_KDA_NORM = 176,
  TASK_KDA_FS_FWD_PREPARE = 180,
  TASK_KDA_FS_FWD_H = 181,
  TASK_KDA_FS_FWD_FINALIZE = 182,
  TASK_KDA_FS_BWD_PREPARE = 183,
  TASK_KDA_FS_BWD_DHU = 184,
  TASK_KDA_FS_BWD_FINALIZE = 185,
  TASK_KDA_FS_BWD_RECOMPUTE = 186,
  TASK_KDA_FS_DH0_ZERO = 187,
  TASK_KDA_FS_PARAM_REDUCE = 188,
  TASK_KDA_FS_CP_CONV_HALO = 189,
  TASK_KDA_FS_CP_TRANSITION = 190,
  TASK_KDA_FS_CP_SCAN_PUT = 191,
  TASK_KDA_FS_CP_SCAN_SYNC = 192,
  TASK_KDA_FS_CP_SCAN_CUBE = 193,
  TASK_KDA_FS_CP_SCAN_UPDATE = 194,
  TASK_KDA_FS_CP_BWD_INIT = 195,
  TASK_KDA_FS_CP_CONV_HALO_BWD = 196,
  TASK_KDA_FS_BETA_FOLD = 197,
  TASK_KDA_FS_BETA_FOLD_GRAD = 198,
};

enum class EventType : uint32_t {
  EVENT_EMPTY = 900,
  EVENT_LAUNCH_TASKS = 901,
  EVENT_LAUNCH_MASSIVE_TASKS = 902,
  EVENT_LAUNCH_DEPENDENT_TASKS = 903,
  EVENT_END_OF_TASK_GRAPH = 910,
  EVENT_TERMINATION = 911,  // TASK_TERMINATE
  EVENT_INVALID = 999,
};

static_assert(sizeof(TaskAiCoreType) == sizeof(uint32_t), "TaskAiCoreType must remain uint32_t in runtime data.");
static_assert(sizeof(TaskType) == sizeof(uint32_t), "TaskType must remain uint32_t in runtime data.");
static_assert(sizeof(EventType) == sizeof(uint32_t), "EventType must remain uint32_t in runtime data.");

struct TensorDesc {
  uint32_t tensor_type;
  uint32_t num_dims;
  uint32_t dim[MAX_TENSOR_DIMS];
  uint32_t stride[MAX_TENSOR_DIMS];
  uint32_t data_type;
  uint32_t input_position;
  uint32_t base_ptr_offset;
  uint32_t transpose_flag;
  uint32_t dynamic_shape;
  uint32_t dynamic_dim;
};

struct EventDesc {
  uint32_t first_event, second_event;
  uint32_t reserved[2];
};

enum struct DynamicType : uint32_t {
  DYNAMIC_EMPTY = 0,
  DYNAMIC_DSV3_MOE = 101,
};

struct DynamicData {
  DynamicType dynamic_type;
  uint32_t dynamic_input_position;
  uint32_t dynamic_group_size;
  uint32_t dynamic_max_seq_len;
};

struct TaskDesc {
  TaskType task_type;
  TaskAiCoreType task_aicore_type;
  uint32_t num_inputs, num_outputs;
  uint32_t trigger_event;
  uint32_t dependent_event;
  TensorDesc inputs[MAX_INPUTS_PER_TASK];
  TensorDesc outputs[MAX_OUTPUTS_PER_TASK];
  uint32_t tiling_data_position;
  uint32_t tiling_data_offset;
  uint32_t task_index;
  uint32_t task_split_num;
  uint32_t task_split_value;
  uint32_t extra_value_0;
  uint32_t extra_value_1;
  uint32_t dependency_poll_interval_us;
  uint32_t profile_desc_id;
  uint32_t profile_owner_id;
};

struct ReadyHandshakeMeta {
  uint32_t ready_event;
  uint32_t completion_event;
};

struct RuntimeHeader {
  uint32_t task_num;
  uint32_t num_workers;
  uint32_t task_capacity;
  uint32_t event_capacity;
  uint32_t ready_event;
  uint32_t diagnostic_mode;
  uint32_t aic_profile_record_capacity;
  uint32_t aiv_profile_record_capacity;
  uint32_t completion_event;
  uint32_t protocol_version;
  uint32_t queue_layout;
  uint32_t worker_queue_offset;
  uint32_t extension_offset;
  uint32_t extension_version;
  uint32_t padding[2];
};
static_assert(sizeof(RuntimeHeader) == 64);

// One queue contract for contiguous and strided task views.
struct WorkerQueue {
  uint32_t begin;
  uint32_t end;
  uint32_t ready_depth;
  uint32_t stride;
  uint32_t wait_mode;  // 0: wait for head, 1: periodically rescan the window.
  uint32_t poll_interval_us;
};
static_assert(sizeof(WorkerQueue) == 24);
constexpr uint32_t EXPLICIT_WORKER_QUEUES = 2;
constexpr uint32_t SPLIT_WORKER_QUEUES = 3;
constexpr uint32_t PRIORITY_WORKER_QUEUES = 4;
constexpr uint32_t FIFO_CANDIDATE_WORKER_QUEUES = 5;
__aicore__ inline uint32_t getQueueLayout(__gm__ uint8_t *tiling) {
  return reinterpret_cast<__gm__ RuntimeHeader *>(tiling)->queue_layout;
}
__aicore__ inline bool usesExplicitWorkerQueues(__gm__ uint8_t *tiling) {
  const uint32_t layout = getQueueLayout(tiling);
  return layout >= EXPLICIT_WORKER_QUEUES && layout <= FIFO_CANDIDATE_WORKER_QUEUES;
}
__aicore__ inline WorkerQueue getWorkerQueue(__gm__ uint8_t *tiling, uint32_t worker) {
  const uint32_t offset = reinterpret_cast<__gm__ RuntimeHeader *>(tiling)->worker_queue_offset;
  auto r = reinterpret_cast<__gm__ WorkerQueue *>(tiling + offset) + worker;
  return {r->begin, r->end, r->ready_depth, r->stride, r->wait_mode, r->poll_interval_us};
}

// Explicit layouts with candidates append per-worker arrays after the queue records.
__aicore__ inline uint32_t getWorkerQueueField(__gm__ uint8_t *tiling, uint32_t worker, uint32_t field) {
  const auto header = reinterpret_cast<__gm__ RuntimeHeader *>(tiling);
  const uint32_t workers = header->num_workers + header->num_workers / 2;
  const uint32_t offset = header->worker_queue_offset + workers * sizeof(WorkerQueue);
  return reinterpret_cast<__gm__ uint32_t *>(tiling + offset)[field * workers + worker];
}

static_assert(sizeof(RuntimeHeader) == RUNTIME_HEADER_BYTES);
static_assert(sizeof(TensorDesc) == 64);
static_assert(sizeof(TaskDesc) == 576);
static_assert(alignof(RuntimeHeader) == RUNTIME_BUFFER_ALIGNMENT);
static_assert(alignof(TaskDesc) == RUNTIME_BUFFER_ALIGNMENT);

__aicore__ inline uint32_t getTaskNum(__gm__ uint8_t *tiling) { return (*(__gm__ uint32_t *)(tiling)); }

__aicore__ inline uint32_t getNumWorkers(__gm__ uint8_t *tiling) {
  return (*(__gm__ uint32_t *)(tiling + UINT32_T_SIZE));
}

__aicore__ inline uint32_t getCubeWorkerCapacity(__gm__ uint8_t *tiling) {
  const uint32_t workers = (static_cast<uint64_t>(getNumWorkers(tiling)) + 1) / 2;
  return workers > MIN_CUBE_WORKER_CAPACITY ? workers : MIN_CUBE_WORKER_CAPACITY;
}

__aicore__ inline uint32_t getRuntimeTaskCapacity(__gm__ uint8_t *tiling) {
  return (*(__gm__ uint32_t *)(tiling + 2 * UINT32_T_SIZE));
}

__aicore__ inline uint32_t getRuntimeEventCapacity(__gm__ uint8_t *tiling) {
  return (*(__gm__ uint32_t *)(tiling + 3 * UINT32_T_SIZE));
}

__aicore__ inline void getReadyHandshakeMeta(__gm__ uint8_t *tiling, ReadyHandshakeMeta *meta) {
  meta->ready_event = (*(__gm__ uint32_t *)(tiling + 4 * UINT32_T_SIZE));
  meta->completion_event = (*(__gm__ uint32_t *)(tiling + 8 * UINT32_T_SIZE));
}

__aicore__ inline uint32_t getAllEventNumTriggersOffset() { return sizeof(RuntimeHeader); }

__aicore__ inline uint32_t getAllTasksOffset(__gm__ uint8_t *tiling) {
  return getAllEventNumTriggersOffset() + INT32_T_SIZE * getRuntimeEventCapacity(tiling);
}

__aicore__ inline uint32_t getAllEventsOffset(__gm__ uint8_t *tiling) {
  return getAllTasksOffset(tiling) + sizeof(TaskDesc) * getRuntimeTaskCapacity(tiling);
}

__aicore__ inline void getTaskDesc(__gm__ uint8_t *tiling, TaskDesc *tilingData, uint32_t index_size) {
  uint32_t size = getAllTasksOffset(tiling) + index_size * sizeof(TaskDesc);

  tilingData->task_type = (*(__gm__ TaskType *)(tiling + size));
  tilingData->task_aicore_type = (*(__gm__ TaskAiCoreType *)(tiling + size + UINT32_T_SIZE));
  tilingData->num_inputs = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 2));
  tilingData->num_outputs = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 3));
  tilingData->trigger_event = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 4));
  tilingData->dependent_event = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 5));
  uint32_t start_size = size + UINT32_T_SIZE * 6;
  for (uint32_t i = 0; i < MAX_INPUTS_PER_TASK; i++) {
    (tilingData->inputs)[i].tensor_type = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].num_dims = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    for (uint32_t j = 0; j < MAX_TENSOR_DIMS; j++) {
      (tilingData->inputs)[i].dim[j] = (*(__gm__ uint32_t *)(tiling + start_size));
      start_size = start_size + UINT32_T_SIZE;
    }
    for (uint32_t j = 0; j < MAX_TENSOR_DIMS; j++) {
      (tilingData->inputs)[i].stride[j] = (*(__gm__ uint32_t *)(tiling + start_size));
      start_size = start_size + UINT32_T_SIZE;
    }
    (tilingData->inputs)[i].data_type = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].input_position = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].base_ptr_offset = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].transpose_flag = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].dynamic_shape = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->inputs)[i].dynamic_dim = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
  }
  for (uint32_t i = 0; i < MAX_OUTPUTS_PER_TASK; i++) {
    (tilingData->outputs)[i].tensor_type = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].num_dims = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    for (uint32_t j = 0; j < MAX_TENSOR_DIMS; j++) {
      (tilingData->outputs)[i].dim[j] = (*(__gm__ uint32_t *)(tiling + start_size));
      start_size = start_size + UINT32_T_SIZE;
    }
    for (uint32_t j = 0; j < MAX_TENSOR_DIMS; j++) {
      (tilingData->outputs)[i].stride[j] = (*(__gm__ uint32_t *)(tiling + start_size));
      start_size = start_size + UINT32_T_SIZE;
    }
    (tilingData->outputs)[i].data_type = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].input_position = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].base_ptr_offset = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].transpose_flag = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].dynamic_shape = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
    (tilingData->outputs)[i].dynamic_dim = (*(__gm__ uint32_t *)(tiling + start_size));
    start_size = start_size + UINT32_T_SIZE;
  }
  tilingData->tiling_data_position = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size = start_size + UINT32_T_SIZE;
  tilingData->tiling_data_offset = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size = start_size + UINT32_T_SIZE;
  tilingData->task_index = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size = start_size + UINT32_T_SIZE;
  tilingData->task_split_num = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size = start_size + UINT32_T_SIZE;
  tilingData->task_split_value = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size += UINT32_T_SIZE;
  tilingData->extra_value_0 = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size += UINT32_T_SIZE;
  tilingData->extra_value_1 = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size += UINT32_T_SIZE;
  tilingData->dependency_poll_interval_us = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size += UINT32_T_SIZE;
  tilingData->profile_desc_id = (*(__gm__ uint32_t *)(tiling + start_size));
  start_size += UINT32_T_SIZE;
  tilingData->profile_owner_id = (*(__gm__ uint32_t *)(tiling + start_size));
}

__aicore__ inline uint32_t getTaskProfileDescId(__gm__ uint8_t *tiling, uint32_t index_size) {
  uint32_t size = getAllTasksOffset(tiling) + index_size * sizeof(TaskDesc) + offsetof(TaskDesc, profile_desc_id);
  return (*(__gm__ uint32_t *)(tiling + size));
}

__aicore__ inline uint32_t getTaskProfileOwnerId(__gm__ uint8_t *tiling, uint32_t index_size) {
  uint32_t size = getAllTasksOffset(tiling) + index_size * sizeof(TaskDesc) + offsetof(TaskDesc, profile_owner_id);
  return (*(__gm__ uint32_t *)(tiling + size));
}

__aicore__ inline TaskType getTaskType(__gm__ uint8_t *tiling, uint32_t task_id) {
  return *reinterpret_cast<__gm__ TaskType *>(tiling + getAllTasksOffset(tiling) + task_id * sizeof(TaskDesc));
}

__aicore__ inline uint32_t getTaskTilingDataOffset(__gm__ uint8_t *tiling, uint32_t task_id) {
  constexpr uint32_t field_offset = offsetof(TaskDesc, tiling_data_offset);
  return *reinterpret_cast<__gm__ uint32_t *>(tiling + getAllTasksOffset(tiling) + task_id * sizeof(TaskDesc) +
                                              field_offset);
}

__aicore__ inline __gm__ EventDesc *getEventPair(__gm__ uint8_t *tiling, uint32_t index) {
  return reinterpret_cast<__gm__ EventDesc *>(tiling + getAllEventsOffset(tiling)) + index;
}

__aicore__ inline uint32_t getTaskIndexNumOffset(__gm__ uint8_t *tiling) {
  return getAllEventsOffset(tiling) + getRuntimeEventCapacity(tiling) * 4 * UINT32_T_SIZE;
}

__aicore__ inline int32_t getTaskIndexNumByTaskType(__gm__ uint8_t *tiling, TaskAiCoreType task_aicore_type) {
  uint32_t size = getAllEventsOffset(tiling) + getRuntimeEventCapacity(tiling) * 4 * UINT32_T_SIZE;
  if (task_aicore_type == TaskAiCoreType::TASK_AICORE_VECTOR) {
    return (*(__gm__ int32_t *)(tiling + size + INT32_T_SIZE));
  } else if (task_aicore_type == TaskAiCoreType::TASK_AICORE_CUBE) {
    return (*(__gm__ int32_t *)(tiling + size));
  } else {
    return (*(__gm__ int32_t *)(tiling + size + INT32_T_SIZE * 2));
  }
}

__aicore__ inline uint32_t getCubeTaskIndexsOffset(__gm__ uint8_t *tiling) {
  return getTaskIndexNumOffset(tiling) + 4 * INT32_T_SIZE;
}

__aicore__ inline uint32_t getVectorTaskIndexsOffset(__gm__ uint8_t *tiling) {
  return getCubeTaskIndexsOffset(tiling) + getRuntimeTaskCapacity(tiling) * INT32_T_SIZE;
}

__aicore__ inline uint32_t getMixTaskIndexsOffset(__gm__ uint8_t *tiling) {
  return getVectorTaskIndexsOffset(tiling) + getRuntimeTaskCapacity(tiling) * INT32_T_SIZE;
}

// Byte offset one past the vector task index array, the last runtime byte a
// vector worker reads. Call once the buffer holds the complete header. Wide
// arithmetic keeps hostile header capacities from wrapping into a small,
// in-bounds offset.
__aicore__ inline uint64_t getVectorTaskIndexsEnd(__gm__ uint8_t *tiling) {
  const uint64_t capacity = getRuntimeTaskCapacity(tiling);
  const uint64_t events = getRuntimeEventCapacity(tiling);
  return sizeof(RuntimeHeader) + events * (INT32_T_SIZE + sizeof(EventDesc)) +
         capacity * (sizeof(TaskDesc) + 2 * INT32_T_SIZE) + 4 * INT32_T_SIZE;
}

__aicore__ inline uint32_t getDynamicDataOffset(__gm__ uint8_t *tiling) {
  return getMixTaskIndexsOffset(tiling) + getRuntimeTaskCapacity(tiling) * INT32_T_SIZE;
}

__aicore__ inline void getDynamicData(__gm__ uint8_t *tiling, DynamicData *tilingData) {
  uint32_t size = getDynamicDataOffset(tiling);
  tilingData->dynamic_type = (*(__gm__ DynamicType *)(tiling + size));
  tilingData->dynamic_input_position = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE));
  tilingData->dynamic_group_size = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 2));
  tilingData->dynamic_max_seq_len = (*(__gm__ uint32_t *)(tiling + size + UINT32_T_SIZE * 3));
}

__aicore__ inline uint32_t getGroupedMatmulGroupListOffset(__gm__ uint8_t *tiling) {
  return getDynamicDataOffset(tiling) + 4 * UINT32_T_SIZE;
}

__aicore__ inline uint32_t getDynamicGroupSize(__gm__ uint8_t *tiling) {
  return *reinterpret_cast<__gm__ uint32_t *>(tiling + getDynamicDataOffset(tiling) + 2 * UINT32_T_SIZE);
}

__aicore__ inline uint64_t getGroupedMatmulGroupListStride(__gm__ uint8_t *tiling) {
  const uint64_t groups = getDynamicGroupSize(tiling);
  const uint64_t bytes = (groups == 0 ? 1 : groups) * INT64_T_SIZE;
  return (bytes + GROUP_LIST_CACHE_LINE_BYTES - 1) / GROUP_LIST_CACHE_LINE_BYTES * GROUP_LIST_CACHE_LINE_BYTES;
}

__aicore__ inline uint64_t getGroupedMatmulGroupListBytes(__gm__ uint8_t *tiling) {
  const uint64_t bytes = getCubeWorkerCapacity(tiling) * getGroupedMatmulGroupListStride(tiling) +
                         GROUP_LIST_CACHE_LINE_BYTES;
  const uint64_t minimum = MIN_GROUP_LIST_CAPACITY * INT64_T_SIZE;
  return bytes > minimum ? bytes : minimum;
}

__aicore__ inline uint32_t getGroupedMatmulGroupListOffsetById(__gm__ uint8_t *tiling, uint32_t worker_id) {
  // Each worker must own complete cache lines when publishing its group list.
  const uint32_t aligned_offset = (getGroupedMatmulGroupListOffset(tiling) + GROUP_LIST_CACHE_LINE_BYTES - 1) /
                                  GROUP_LIST_CACHE_LINE_BYTES * GROUP_LIST_CACHE_LINE_BYTES;
  return aligned_offset + static_cast<uint32_t>(getGroupedMatmulGroupListStride(tiling)) * worker_id;
}

__aicore__ inline uint32_t getAtomicAddValuesOffset(__gm__ uint8_t *tiling) {
  return getGroupedMatmulGroupListOffset(tiling) + static_cast<uint32_t>(getGroupedMatmulGroupListBytes(tiling));
}

__aicore__ inline bool isTaskProfileMode(DeviceDiagnosticMode mode) {
  return mode == DeviceDiagnosticMode::CYCLE_PROFILE || mode == DeviceDiagnosticMode::PROFILE_LIGHTWEIGHT;
}

__aicore__ inline DeviceDiagnosticMode getDiagnosticMode(__gm__ uint8_t *tiling) {
  return static_cast<DeviceDiagnosticMode>(*(__gm__ uint32_t *)(tiling + 5 * UINT32_T_SIZE));
}

__aicore__ inline bool isCycleProfileEnabled(__gm__ uint8_t *tiling) {
  return isTaskProfileMode(getDiagnosticMode(tiling));
}

__aicore__ inline uint32_t getAicProfileRecordCapacity(__gm__ uint8_t *tiling) {
  return (*(__gm__ uint32_t *)(tiling + 6 * UINT32_T_SIZE));
}

__aicore__ inline uint32_t getAivProfileRecordCapacity(__gm__ uint8_t *tiling) {
  return (*(__gm__ uint32_t *)(tiling + 7 * UINT32_T_SIZE));
}

__aicore__ inline int64_t getExtraValueFromTiling(__gm__ uint8_t *tiling, uint32_t index) {
  return (*(__gm__ int64_t *)(tiling + index * INT64_T_SIZE));
}

__aicore__ inline bool isWorkerQueuePartitionValid(__gm__ uint8_t *tiling, uint32_t layout,
                                                   uint32_t worker, const WorkerQueue &r) {
  if (layout >= SPLIT_WORKER_QUEUES) {
    const uint32_t split = getWorkerQueueField(tiling, worker, 0);
    if (split < r.begin || split > r.end || (split < r.end && (r.stride != 1 || r.wait_mode != 1))) return false;
    if (layout >= PRIORITY_WORKER_QUEUES) {
      const uint32_t depth = getWorkerQueueField(tiling, worker, 1);
      if (depth == 0 || depth > 256) return false;
    }
    if (layout == FIFO_CANDIDATE_WORKER_QUEUES) {
      const uint32_t fifo_begin = getWorkerQueueField(tiling, worker, 2);
      if (fifo_begin < split || fifo_begin > r.end) return false;
    }
  }
  return true;
}

__aicore__ inline bool areWorkerQueuesValid(__gm__ uint8_t *tiling, uint64_t cubes, uint64_t workers) {
  const auto layout = getQueueLayout(tiling);
  for (uint32_t i = 0; i < workers; ++i) {
    const auto r = getWorkerQueue(tiling, i);
    const auto kind = i < cubes ? TaskAiCoreType::TASK_AICORE_CUBE : TaskAiCoreType::TASK_AICORE_VECTOR;
    const uint32_t count = getTaskIndexNumByTaskType(tiling, kind);
    if (r.end > count || r.begin > r.end || r.stride == 0 || r.ready_depth > 256 ||
        r.wait_mode > 1 || (r.wait_mode == 1 && r.poll_interval_us == 0)) return false;
    if (!isWorkerQueuePartitionValid(tiling, layout, i, r)) return false;
  }
  return true;
}

// Call after validating the header, before accessing dynamic metadata or scratch.
__aicore__ inline bool isRuntimeTailValid(__gm__ uint8_t *tiling, uint64_t runtime_bytes, uint64_t local_experts) {
  uint64_t capacity = getRuntimeTaskCapacity(tiling);
  uint64_t events = getRuntimeEventCapacity(tiling);
  uint64_t prefix = sizeof(RuntimeHeader) + events * (INT32_T_SIZE + sizeof(EventDesc)) +
                    capacity * (sizeof(TaskDesc) + TASK_AICORE_INDEX_TYPE_COUNT * INT32_T_SIZE) +
                    4 * INT32_T_SIZE + sizeof(DynamicData);
  if (prefix >= RUNTIME_ADDRESS_SPACE_BYTES || runtime_bytes < prefix) {
    return false;
  }
  if (local_experts != 0 && getDynamicGroupSize(tiling) != local_experts) {
    return false;
  }
  uint64_t required = prefix + getGroupedMatmulGroupListBytes(tiling) + ATOMIC_ADD_VALUE_LEN * INT32_T_SIZE;
  if (required >= RUNTIME_ADDRESS_SPACE_BYTES || runtime_bytes < required) return false;
  auto header = reinterpret_cast<__gm__ RuntimeHeader *>(tiling);
  if (header->queue_layout == 0) return header->worker_queue_offset == 0;
  if (!usesExplicitWorkerQueues(tiling) || header->worker_queue_offset != required || header->num_workers % 2 != 0) {
    return false;
  }
  const uint64_t cubes = header->num_workers / 2;
  const uint64_t workers = cubes + header->num_workers;
  const uint64_t record_bytes = sizeof(WorkerQueue) +
      (header->queue_layout - EXPLICIT_WORKER_QUEUES) * sizeof(uint32_t);
  const uint64_t end = required + workers * record_bytes;
  if (workers == 0 || end >= RUNTIME_ADDRESS_SPACE_BYTES || end > runtime_bytes) return false;
  return areWorkerQueuesValid(tiling, cubes, workers);
}

__aicore__ inline bool isRuntimeCapacityValid(__gm__ uint8_t *tiling, uint64_t event_bytes, uint64_t capacity,
                                              uint64_t events) {
  return capacity % RUNTIME_CAPACITY_ALIGNMENT == 0 && events >= MIN_EVENT_CAPACITY &&
         events % RUNTIME_CAPACITY_ALIGNMENT == 0 && getTaskNum(tiling) <= capacity &&
         event_bytes >= events * INT32_T_SIZE;
}

__aicore__ inline bool isReadyHandshakeStorageValid(__gm__ uint8_t *tiling, uint64_t event_bytes, uint64_t events,
                                                    uint32_t ep_size) {
  ReadyHandshakeMeta meta;
  getReadyHandshakeMeta(tiling, &meta);
  return (meta.ready_event == 0 ||
          (ep_size > 1 && static_cast<uint64_t>(meta.ready_event) + ATOMIC_ADD_VALUE_LEN <= events &&
           event_bytes >= events * INT32_T_SIZE + 2 * (static_cast<uint64_t>(ep_size) + 1) * DATA_CACHE_LINE_SIZE)) &&
         (meta.completion_event == 0 ||
          static_cast<uint64_t>(meta.completion_event) + ATOMIC_ADD_VALUE_LEN <= events);
}

__aicore__ inline bool areTaskIndexCountsValid(__gm__ uint8_t *tiling, uint64_t capacity) {
  __gm__ int32_t *counts = reinterpret_cast<__gm__ int32_t *>(tiling + getTaskIndexNumOffset(tiling));
  for (uint32_t index = 0; index < TASK_AICORE_INDEX_TYPE_COUNT; ++index) {
    if (counts[index] < 0 || static_cast<uint64_t>(counts[index]) > capacity) {
      return false;
    }
  }
  return true;
}

// Check byte and index bounds before reading variable-sized arrays.
__aicore__ inline bool isRuntimeStorageValid(__gm__ uint8_t *tiling, uint64_t runtime_bytes,
                                             uint64_t event_bytes, uint32_t ep_size = 1, uint64_t local_experts = 0) {
  if (runtime_bytes < sizeof(RuntimeHeader) || runtime_bytes >= RUNTIME_ADDRESS_SPACE_BYTES) {
    return false;
  }
  const auto *header = reinterpret_cast<__gm__ RuntimeHeader *>(tiling);
  if (header->protocol_version > RUNTIME_PROTOCOL_VERSION) {
    return false;
  }
  uint64_t capacity = getRuntimeTaskCapacity(tiling);
  uint64_t events = getRuntimeEventCapacity(tiling);
  if (!isRuntimeCapacityValid(tiling, event_bytes, capacity, events) ||
      !isReadyHandshakeStorageValid(tiling, event_bytes, events, ep_size)) {
    return false;
  }
  return isRuntimeTailValid(tiling, runtime_bytes, local_experts) && areTaskIndexCountsValid(tiling, capacity);
}

template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc() {
  uint32_t eventID = static_cast<uint32_t>(GetTPipePtr()->FetchEventID(event));
  AscendC::SetFlag<event>(eventID);
  AscendC::WaitFlag<event>(eventID);
}

}  // namespace MulticoreRuntime

#endif  // HYPER_MULTICORE_CORE_MULTICORE_OPS_RUNTIME_RUNTIME_CONFIG_HPP_

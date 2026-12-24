// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_H_
#include "task_options.h"
#include "transport_task.h"
#include "probability_workspace.h"
#include "../../runtime/get_mem.h"

namespace MulticoreRuntime {
__aicore__ inline int64_t ClassicTileElements(const TaskDesc &task, int64_t size, int64_t hidden, int64_t tiles) {
  if (GetShmemTaskPartition(task) != ShmemTaskPartition::RUNTIME_ROWS) return task.task_split_value * hidden;
  return ((size / hidden + tiles - 1) / tiles) * hidden;
}

// The serialized offsets below count token elements; probability offsets count rows.
template <typename T>
__aicore__ inline void ExecuteMoeShmemGetMem(const TaskDesc &task, GM_ADDR *input_list, GM_ADDR tiling) {
  int64_t ep = getExtraValueFromTiling(tiling, 1);
  int64_t experts = getExtraValueFromTiling(tiling, 2);
  int64_t hidden = getExtraValueFromTiling(tiling, 3);
  int64_t tiles = task.task_split_num / experts;
  int64_t source_pe = task.task_index / ((experts / ep) * tiles);
  int64_t size =
    reinterpret_cast<__gm__ int32_t *>(input_list[task.inputs[3].input_position])[task.inputs[3].base_ptr_offset];
  const int64_t tile_elements = ClassicTileElements(task, size, hidden, tiles);
  const int64_t start = (task.task_index % tiles) * tile_elements;
  if (start >= size) {
    return;
  }
  const int64_t elements = size - start < tile_elements ? size - start : tile_elements;
  int64_t destination_offset =
    reinterpret_cast<__gm__ int64_t *>(input_list[task.inputs[0].input_position])[task.inputs[0].base_ptr_offset];
  int64_t source_offset =
    reinterpret_cast<__gm__ int64_t *>(input_list[task.inputs[2].input_position])[task.inputs[2].base_ptr_offset];
  if (GetMegaMoeTransportPayload(task) == MegaMoeTransportPayload::TOKENS_WITH_PROBABILITIES) {
    const auto &aux = task.outputs[task.num_outputs - 1];
    GM_ADDR buffer = input_list[aux.input_position];
    PullToLocal<float>(
        ProbabilityPlane(buffer, aux.dim[1], ProbabilityLayout::RECEIVED) +
            (destination_offset + start) / hidden * sizeof(float),
        ProbabilityPlane(buffer, aux.dim[1], ProbabilityLayout::SOURCE) +
            (source_offset + start) / hidden * sizeof(float), elements / hidden, source_pe);
  }
  // Long compact GET tiles amortize the MTE loop with a larger burst.
  constexpr uint64_t long_read_bytes = 4UL * 1024 * 1024;
  const bool long_read = GetShmemTaskPartition(task) == ShmemTaskPartition::RUNTIME_ROWS &&
                         static_cast<uint64_t>(elements) * sizeof(T) >= long_read_bytes;
  const uint64_t burst_bytes = long_read ? 32 * 1024 : 4 * 1024;
  PullToLocal<T>(input_list[task.outputs[0].input_position] + (destination_offset + start) * sizeof(T),
                 input_list[task.inputs[1].input_position] + (source_offset + start) * sizeof(T), elements,
                 source_pe, burst_bytes);
}

// Tensor offsets in the original PUT ABI are in elements of the described type.
template <class Tensor>
__aicore__ inline GM_ADDR PutOperand(GM_ADDR *inputs, const Tensor &tensor) {
  return inputs[tensor.input_position] + tensor.base_ptr_offset * tensor.data_type;
}

// Classic PUT publishes exactly one credit, even for an empty runtime partition.
__aicore__ inline void ExecuteMoeShmemPutMem(const TaskDesc &task, GM_ADDR *inputs, GM_ADDR tiling, GM_ADDR signal) {
  const int64_t ep = getExtraValueFromTiling(tiling, 1);
  const int64_t experts = getExtraValueFromTiling(tiling, 2);
  const int64_t hidden = getExtraValueFromTiling(tiling, 3);
  const int64_t rank = *reinterpret_cast<__gm__ int64_t *>(tiling);
  const int64_t tiles = task.task_split_num / experts;
  const int64_t target_pe = rank / ep * ep + task.task_index / ((experts / ep) * tiles);
  const int64_t size = *reinterpret_cast<__gm__ int32_t *>(PutOperand(inputs, task.inputs[3]));
  const int64_t tile_elements = ClassicTileElements(task, size, hidden, tiles);
  const int64_t start = (task.task_index % tiles) * tile_elements;
  if (start >= size) {
    aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(signal) + task.trigger_event, 1, ACLSHMEM_SIGNAL_ADD,
                        target_pe);
    return;
  }
  const int64_t elements = size - start < tile_elements ? size - start : tile_elements;
  const int64_t destination = *reinterpret_cast<__gm__ int64_t *>(PutOperand(inputs, task.inputs[0])) + start;
  const int64_t source = *reinterpret_cast<__gm__ int64_t *>(PutOperand(inputs, task.inputs[2])) + start;
  if (GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS) {
    const auto &aux = task.outputs[task.num_outputs - 1];
    GM_ADDR buffer = inputs[aux.input_position];
    const bool returning =
        GetMegaMoeTransportPayload(task) == MegaMoeTransportPayload::TOKENS_WITH_PROBABILITY_GRADIENTS;
    hyper_multicore::PutMemSignalKernel<float> scalar_transfer;
    scalar_transfer.Init(ProbabilityPlane(buffer, aux.dim[1],
                                         returning ? ProbabilityLayout::RETURNED_GRADIENT
                                                   : ProbabilityLayout::RECEIVED),
                         destination / hidden,
                         ProbabilityPlane(buffer, aux.dim[1],
                                          returning ? ProbabilityLayout::RECEIVED_GRADIENT
                                                    : ProbabilityLayout::SOURCE),
                         source / hidden, elements / hidden,
                         signal, task.trigger_event, 0, 1, target_pe, false, nullptr);
    // Only the following X/dX transfer publishes the original completion event.
    scalar_transfer.Process(false);
  }

  put_mem_signal_kernel(PutOperand(inputs, task.outputs[0]), destination, PutOperand(inputs, task.inputs[1]),
                        source, elements, signal, static_cast<int64_t>(task.trigger_event), 1,
                        nullptr, 1, target_pe, false);
}

template <typename T>
__aicore__ inline void ExecuteClassicTransfer(const TaskDesc &task, GM_ADDR *inputs, GM_ADDR tiling, GM_ADDR events) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  MulticoreMoE::ExecuteTransfer<T>(task, inputs, tiling, events);
#else
  if (task.task_type == TaskType::TASK_SHMEM_PUT_MEM_SIGNAL) {
    ExecuteMoeShmemPutMem(task, inputs, tiling, events);
  } else {
    ExecuteMoeShmemGetMem<T>(task, inputs, tiling);
  }
#endif
}
}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_H_

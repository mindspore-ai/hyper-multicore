/* Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * Licensed under the Apache License, Version 2.0. */
#ifndef HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_TASK_H_
#define HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_TASK_H_
#include "data_plane/rma.h"
#include "runtime/runtime_config.hpp"
#include "common/mega_moe/task_options.h"
#include "common/mega_moe/probability_workspace.h"

namespace MulticoreMoE {
namespace plane = hyper_multicore::shmem::data_plane;

__aicore__ inline void TransferProbability(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                          uint64_t first, int64_t count, int64_t source, int64_t destination,
                                          int64_t hidden, int32_t peer, plane::TransferEngine engine, bool pull) {
  using MulticoreRuntime::MegaMoeTransportPayload;
  using MulticoreRuntime::ProbabilityLayout;
  using MulticoreRuntime::ProbabilityPlane;
  const auto payload = MulticoreRuntime::GetMegaMoeTransportPayload(task);
  if (payload != MegaMoeTransportPayload::TOKENS) {
    if (first % hidden || count % hidden || source % hidden || destination % hidden) AscendC::Trap();
    const auto &aux = task.outputs[task.num_outputs - 1];
    const bool gradient = payload == MegaMoeTransportPayload::TOKENS_WITH_PROBABILITY_GRADIENTS;
    GM_ADDR buffer = inputs[aux.input_position];
    auto scalar_dst = ProbabilityPlane(buffer, aux.dim[1], gradient ? ProbabilityLayout::RETURNED_GRADIENT
                                                                  : ProbabilityLayout::RECEIVED) +
                      (destination + first) / hidden * sizeof(float);
    auto scalar_src = ProbabilityPlane(buffer, aux.dim[1], gradient ? ProbabilityLayout::RECEIVED_GRADIENT
                                                                  : ProbabilityLayout::SOURCE) +
                      (source + first) / hidden * sizeof(float);
    if (pull) plane::get_complete<float>(scalar_dst, scalar_src, count / hidden, peer, engine);
    else plane::put_complete<float>(scalar_dst, scalar_src, count / hidden, peer, engine);
  }
}

template <typename T>
__aicore__ inline void ValidateTransferOffsets(uint64_t first, int64_t source, int64_t destination) {
  const uint64_t limit = ~uint64_t{0} / sizeof(T);
  if (first > limit || source < 0 || destination < 0 || static_cast<uint64_t>(source) > limit - first ||
      static_cast<uint64_t>(destination) > limit - first) {
    AscendC::Trap();
  }
}

__aicore__ inline int64_t TransferFragments(int64_t ep, int64_t experts, int64_t hidden, uint32_t splits) {
  if (ep <= 0 || experts <= 0 || experts % ep || hidden <= 0 || splits == 0 || splits % experts) {
    AscendC::Trap();
  }
  return splits / experts;
}

/** Translate expert routing descriptors; transport mechanisms remain in SHMEM. */
template <typename T>
__aicore__ inline void ExecuteTransfer(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, GM_ADDR metadata,
                                       GM_ADDR events, bool roce = false) {
  using MulticoreRuntime::GetShmemTransferEngine;
  using MulticoreRuntime::TaskType;
  auto topology = reinterpret_cast<__gm__ int64_t *>(metadata);
  const int64_t ep = topology[1], experts = topology[2], hidden = topology[3];
  const int64_t fragments = TransferFragments(ep, experts, hidden, task.task_split_num);
  const int32_t peer = task.task_index / ((experts / ep) * fragments);
  if (peer >= ep) AscendC::Trap();
  const auto engine = roce
                        ? plane::TransferEngine::Roce
                        : static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
  const bool pull = task.task_type == TaskType::TASK_SHMEM_GET_MEM;
  auto sizes = reinterpret_cast<__gm__ int32_t *>(inputs[task.inputs[3].input_position]);
  const int64_t total = sizes[task.inputs[3].base_ptr_offset];
  if (total < 0) AscendC::Trap();
  const uint64_t extent = static_cast<uint64_t>(task.task_split_value) * hidden;
  if (extent == 0) AscendC::Trap();
  const uint64_t tile = task.task_index % fragments;
  const uint64_t valid_tiles = total / extent + (total % extent != 0);
  if (tile < valid_tiles) {
    const uint64_t first = tile * extent;
    const int64_t count = total - first < extent ? total - first : extent;
    auto destination_offsets = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[0].input_position]);
    auto source_offsets = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[2].input_position]);
    const int64_t destination = destination_offsets[task.inputs[0].base_ptr_offset];
    const int64_t source = source_offsets[task.inputs[2].base_ptr_offset];
    ValidateTransferOffsets<T>(first, source, destination);
    const auto &output = task.outputs[0];
    const auto &input = task.inputs[1];
    auto dst = inputs[output.input_position] + ((roce ? output.base_ptr_offset : 0) + destination + first) * sizeof(T);
    auto src = inputs[input.input_position] + ((roce ? input.base_ptr_offset : 0) + source + first) * sizeof(T);
    if (pull) plane::get_complete<T>(dst, src, count, peer, engine);
    else plane::put_complete<T>(dst, src, count, peer, engine);
    // Finish every payload before the original data credit. The RMA provider
    // supplies complete semantics even when token and scalar engines differ.
    TransferProbability(task, inputs, first, count, source, destination, hidden, peer, engine, pull);
  }
  // Empty Push fragments still satisfy the original multi-source ADD contract.
  // Pull completion is published locally by the runtime after this function returns.
  if (!pull && !roce)
    plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + task.trigger_event, 1, plane::SignalOp::Add, peer);
}
}  // namespace MulticoreMoE
#endif  // HYPER_MULTICORE_OPS_COMMON_MEGA_MOE_TRANSPORT_TASK_H_

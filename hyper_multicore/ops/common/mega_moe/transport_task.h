/* Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * Licensed under the Apache License, Version 2.0. */
#pragma once
#include "data_plane/rma.h"
#include "data_plane/dual_qp_rma.h"
#include "common/mega_moe/paired_put.h"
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
__aicore__ inline void CompleteTokenPayload(const MulticoreRuntime::TaskDesc &task, GM_ADDR dst, GM_ADDR src,
                                         int64_t count, int32_t peer, plane::TransferEngine engine, bool pull) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  if (MulticoreRuntime::UsesDualQp(task) && peer != plane::my_pe()) {
    if (engine != plane::TransferEngine::Udma) AscendC::Trap();
    if (pull) plane::transfer_dual_qp_complete<true, T>(dst, src, count, peer);
    else plane::transfer_dual_qp_complete<false, T>(dst, src, count, peer);
  } else {
#endif
    if (pull) plane::get_complete<T>(dst, src, count, peer, engine);
    else plane::put_complete<T>(dst, src, count, peer, engine);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  }
#endif
}

struct TransferSlice {
  uint64_t first;
  int64_t count;
  int64_t source;
  int64_t destination;
  int64_t hidden;
  int32_t peer;
  plane::TransferEngine engine;
  bool pull;
  uint64_t valid_tiles;
};

struct TransferRoute {
  int64_t ep;
  int64_t experts;
  int64_t hidden;
  int64_t fragments;
  int32_t peer;
};

__aicore__ inline TransferRoute ResolveTransferRoute(const MulticoreRuntime::TaskDesc &task, GM_ADDR metadata) {
  auto topology = reinterpret_cast<__gm__ int64_t *>(metadata);
  const int64_t ep = topology[1], experts = topology[2], hidden = topology[3];
  if (ep <= 0 || experts <= 0 || experts % ep || hidden <= 0 || task.task_split_num % experts) AscendC::Trap();
  const int64_t fragments = task.task_split_num / experts;
  if (fragments <= 0) AscendC::Trap();
  const int32_t peer = task.task_index / ((experts / ep) * fragments);
  if (peer >= ep) AscendC::Trap();
  return {ep, experts, hidden, fragments, peer};
}

template <bool CheckSlots = false>
__aicore__ inline TransferSlice ResolveTransferSlice(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                                    const TransferRoute &route, int64_t total,
                                                    uint32_t buffer_count) {
  using MulticoreRuntime::GetShmemTransferEngine;
  using MulticoreRuntime::TaskType;
  const auto engine = static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
  const bool pull = task.task_type == TaskType::TASK_SHMEM_GET_MEM;
  if (total < 0) AscendC::Trap();
  if (task.task_split_value == 0) AscendC::Trap();
  uint64_t extent = static_cast<uint64_t>(task.task_split_value) * route.hidden;
  if (MulticoreRuntime::GetShmemTaskPartition(task) == MulticoreRuntime::ShmemTaskPartition::RUNTIME_ROWS) {
    if (total % route.hidden) AscendC::Trap();
    // Keep an empty route's credit count while avoiding a zero tile extent.
    if (total > 0) {
      const int64_t rows = total / route.hidden;
      extent = ((rows + route.fragments - 1) / route.fragments) * route.hidden;
    }
  }
  if (extent == 0) AscendC::Trap();
  const uint64_t tile = task.task_index % route.fragments;
  const uint64_t valid_tiles = total / extent + (total % extent != 0);
  if (tile >= valid_tiles) {
    return {0, 0, 0, 0, route.hidden, route.peer, engine, pull, valid_tiles};
  }
  const uint64_t first = tile * extent;
  const int64_t count = total - first < extent ? total - first : extent;
  const auto destination_slot = task.inputs[0].input_position;
  const auto source_slot = task.inputs[2].input_position;
  if constexpr (CheckSlots) {
    if (destination_slot >= buffer_count || source_slot >= buffer_count ||
        task.inputs[1].input_position >= buffer_count || task.outputs[0].input_position >= buffer_count)
      AscendC::Trap();
  }
  auto destination = reinterpret_cast<__gm__ int64_t *>(inputs[destination_slot]);
  auto source = reinterpret_cast<__gm__ int64_t *>(inputs[source_slot]);
  return {first, count, source[task.inputs[2].base_ptr_offset], destination[task.inputs[0].base_ptr_offset],
          route.hidden, route.peer, engine, pull, valid_tiles};
}

// A tile scheduler uses the same offsets to release local rows after a GET or read them before a PUT.
template <bool CheckSlots = false>
__aicore__ inline TransferSlice ResolveTransfer(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                               const TransferRoute &route, uint32_t buffer_count = 0) {
  const auto size_slot = task.inputs[3].input_position;
  if constexpr (CheckSlots) {
    if (size_slot >= buffer_count) AscendC::Trap();
  }
  auto sizes = reinterpret_cast<__gm__ int32_t *>(inputs[size_slot]);
  return ResolveTransferSlice<CheckSlots>(task, inputs, route, sizes[task.inputs[3].base_ptr_offset], buffer_count);
}

/** Translate expert routing descriptors; transport mechanisms remain in SHMEM. */
template <typename T>
__aicore__ inline void ExecuteTransfer(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      const TransferSlice &slice, GM_ADDR events) {
  if (slice.count > 0) {
    const uint64_t limit = ~uint64_t{0} / sizeof(T);
    if (slice.first > limit || slice.source < 0 || slice.destination < 0 ||
        static_cast<uint64_t>(slice.source) > limit - slice.first ||
        static_cast<uint64_t>(slice.destination) > limit - slice.first) AscendC::Trap();
    auto dst = inputs[task.outputs[0].input_position] + (slice.destination + slice.first) * sizeof(T);
    auto src = inputs[task.inputs[1].input_position] + (slice.source + slice.first) * sizeof(T);
    const bool compact = MulticoreRuntime::GetShmemTaskPartition(task) ==
                         MulticoreRuntime::ShmemTaskPartition::RUNTIME_ROWS;
    const int64_t chunk = compact ? task.task_split_value * slice.hidden : slice.count;
    for (int64_t offset = 0; offset < slice.count; offset += chunk) {
      const int64_t length = slice.count - offset < chunk ? slice.count - offset : chunk;
      CompleteTokenPayload<T>(task, dst + offset * sizeof(T), src + offset * sizeof(T),
                              length, slice.peer, slice.engine, slice.pull);
    }
    // Finish every payload before the original data credit. The RMA provider
    // supplies complete semantics even when token and scalar engines differ.
    TransferProbability(task, inputs, slice.first, slice.count, slice.source, slice.destination,
                        slice.hidden, slice.peer, slice.engine, slice.pull);
  }
  // Empty Push fragments still satisfy the original multi-source ADD contract.
  // Pull completion is published locally by the runtime after this function returns.
  if (!slice.pull) plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + task.trigger_event,
                                 1, plane::SignalOp::Add, slice.peer);
}

template <typename T>
__aicore__ inline void ExecuteTransfer(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      GM_ADDR metadata, GM_ADDR events) {
  const auto route = ResolveTransferRoute(task, metadata);
  if (MulticoreRuntime::GetShmemPairRole(task)) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    CompletePairedPut<T>(task, inputs, route.ep, route.experts, route.hidden);
    plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + task.trigger_event,
                  1, plane::SignalOp::Add, route.peer);
    return;
#else
    AscendC::Trap();
#endif
  }
  const auto slice = ResolveTransfer(task, inputs, route);
  ExecuteTransfer<T>(task, inputs, slice, events);
}
}  // namespace MulticoreMoE

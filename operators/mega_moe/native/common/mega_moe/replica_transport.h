/* Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * Licensed under the Apache License, Version 2.0. */
#pragma once
#include "hmc_sdk/comm/data_plane/sync.h"
#include "hmc_sdk/runtime/task_ids.h"
#include "hmc_sdk/comm/data_plane/rma.h"
#include "hmc_sdk/comm/data_plane/dual_qp_put.h"
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "common/mega_moe/task_options.h"
#include "common/mega_moe/probability_workspace.h"

namespace MulticoreMoE::replica {
namespace plane = hyper_multicore::shmem::data_plane;

struct CompletePut {
  static constexpr bool kDeferred = false;

  template <typename T>
  __aicore__ static inline void Issue(GM_ADDR dst, GM_ADDR src, int64_t count, int32_t peer,
                                     plane::TransferEngine engine) {
    plane::put_complete<T>(dst, src, count, peer, engine);
  }
};

template <class Put = CompletePut>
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
    else Put::template Issue<float>(scalar_dst, scalar_src, count / hidden, peer, engine);
  }
}

// Keep token transport separate from the scalar plane. The caller publishes
// the original credit after both planes have drained, including split rows.
template <typename T, class Put = CompletePut>
__aicore__ inline void TransferPayload(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      GM_ADDR dst, GM_ADDR src, uint64_t first, int64_t count,
                                      int64_t source, int64_t destination, int64_t hidden, int32_t peer,
                                      plane::TransferEngine engine, bool pull = false) {
  if (pull) {
    plane::get_complete<T>(dst, src, count, peer, engine);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  } else if ((task.extra_value_1 & (1U << 7)) && peer != plane::my_pe()) {
    if (engine != plane::TransferEngine::Udma || count <= 0) AscendC::Trap();
    // Replica helpers reserve QP1 through QP4 during both projections.
    const uint32_t other = (task.extra_value_1 & (1U << 9)) ? 5 : 1;
    plane::put_striped<Put::kDeferred>(dst, src, count * sizeof(T), peer, other);
#endif
  } else {
    Put::template Issue<T>(dst, src, count, peer, engine);
  }
  TransferProbability<Put>(task, inputs, first, count, source, destination, hidden, peer, engine, pull);
}

template <typename T, class Put>
__aicore__ inline bool TransferTile(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, uint64_t first,
                                    int64_t count, int64_t hidden, int64_t unit, int32_t peer,
                                    plane::TransferEngine engine, bool pull) {
  auto destination_offsets = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[0].input_position]);
  auto source_offsets = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[2].input_position]);
  const int64_t destination_offset = destination_offsets[task.inputs[0].base_ptr_offset];
  const int64_t source_offset = source_offsets[task.inputs[2].base_ptr_offset];
  constexpr uint64_t limit = INT64_MAX / sizeof(T);
  if (first > limit || source_offset < 0 || destination_offset < 0 ||
      static_cast<uint64_t>(source_offset) > (limit - first) / unit ||
      static_cast<uint64_t>(destination_offset) > (limit - first) / unit) {
    AscendC::Trap();
    return false;
  }
  const int64_t source = source_offset * unit, destination = destination_offset * unit;
  auto dst = inputs[task.outputs[0].input_position] + (destination + first) * sizeof(T);
  auto src = inputs[task.inputs[1].input_position] + (source + first) * sizeof(T);
  TransferPayload<T, Put>(task, inputs, dst, src, first, count, source, destination, hidden, peer, engine, pull);
  return true;
}

__aicore__ inline void SignalPush(const MulticoreRuntime::TaskDesc &task, GM_ADDR events, int32_t peer,
                                 int64_t ep, int64_t experts, int64_t total, int64_t fragments, uint64_t tile,
                                 uint64_t valid_tiles, bool fold_empty_push, GM_ADDR incoming_sizes) {
  // Tile zero can add the credits of all empty fragments on the same peer and event.
  // Pull completion is published locally by the runtime after this function returns.
  uint32_t credits = 1;
  if (fold_empty_push) {
    credits = tile < valid_tiles;
    if (tile == 0 && valid_tiles < static_cast<uint64_t>(fragments)) {
      credits += static_cast<uint32_t>(fragments - valid_tiles);
    }
  }
  if (incoming_sizes) {
    if (peer == plane::my_pe()) {
      // The self task always owes one credit. The receiver knows which
      // remote senders owe no bytes to this slot, including the scalar plane.
      auto incoming = reinterpret_cast<__gm__ const int32_t *>(incoming_sizes);
      const int64_t width = experts / ep, slot = task.task_index % width;
      const bool tail = task.inputs[3].base_ptr_offset >= experts;
      for (int64_t src = 0; src < ep; ++src) {
        if (src != peer && incoming[tail ? experts + src : src * width + slot] == 0) ++credits;
      }
    } else if (total == 0) {
      return;
    }
  }
  if (credits != 0) {
    plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + task.trigger_event,
                  credits, plane::SignalOp::Add, peer);
  }
}

__aicore__ inline int32_t TransferPeer(const MulticoreRuntime::TaskDesc &task, int64_t ep, int64_t experts,
                                       int64_t hidden) {
  if (ep <= 0 || experts <= 0 || experts % ep || hidden <= 0 || task.task_split_num % experts) AscendC::Trap();
  const int64_t fragments = task.task_split_num / experts;
  if (fragments <= 0) AscendC::Trap();
  const int32_t peer = task.task_index / ((experts / ep) * fragments);
  if (peer >= ep) AscendC::Trap();
  return peer;
}

template <class Put>
__aicore__ inline void ValidateCreditMode(bool pull, int64_t fragments, plane::TransferEngine engine,
                                          bool fold_empty_push, GM_ADDR incoming_sizes) {
  if (incoming_sizes && (pull || fragments != 1 || engine != plane::TransferEngine::Udma)) AscendC::Trap();
  if constexpr (Put::kDeferred) {
    if (pull || fragments != 1 || fold_empty_push || incoming_sizes) AscendC::Trap();
  }
}

/** Translate expert routing descriptors; transport mechanisms remain in SHMEM. */
template <typename T, bool OffsetsInRows = false, class Put = CompletePut>
__aicore__ inline void ExecuteTransfer(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs,
                                      GM_ADDR metadata, GM_ADDR events, int64_t row_width = 0,
                                      bool fold_empty_push = false, GM_ADDR incoming_sizes = nullptr) {
  using MulticoreRuntime::GetShmemTransferEngine;
  using MulticoreRuntime::TaskType;
  auto topology = reinterpret_cast<__gm__ int64_t *>(metadata);
  const int64_t ep = topology[1], experts = topology[2], hidden = row_width == 0 ? topology[3] : row_width;
  const int32_t peer = TransferPeer(task, ep, experts, hidden);
  const int64_t fragments = task.task_split_num / experts;
  const auto engine = static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
  const bool pull = task.task_type == TaskType::TASK_SHMEM_GET_MEM;
  ValidateCreditMode<Put>(pull, fragments, engine, fold_empty_push, incoming_sizes);
  auto sizes = reinterpret_cast<__gm__ int32_t *>(inputs[task.inputs[3].input_position]);
  const int64_t unit = OffsetsInRows ? hidden : 1;
  const int64_t total = static_cast<int64_t>(sizes[task.inputs[3].base_ptr_offset]) * unit;
  if (total < 0) AscendC::Trap();
  const uint64_t extent = static_cast<uint64_t>(task.task_split_value) * hidden;
  if (extent == 0) AscendC::Trap();
  const uint64_t tile = task.task_index % fragments;
  const uint64_t valid_tiles = total / extent + (total % extent != 0);
  if constexpr (Put::kDeferred) {
    if (valid_tiles > 1) AscendC::Trap();
  }
  if (tile < valid_tiles) {
    const uint64_t first = tile * extent;
    const int64_t count = total - first < extent ? total - first : extent;
    if (!TransferTile<T, Put>(task, inputs, first, count, hidden, unit, peer, engine, pull)) return;
  }
  // The sole owner of a deferred queue publishes the sum of its credits
  // after both token and scalar payloads on that peer have completed.
  if constexpr (Put::kDeferred) return;
  if (!pull) {
    SignalPush(task, events, peer, ep, experts, total, fragments, tile, valid_tiles, fold_empty_push, incoming_sizes);
  }
}
}  // namespace MulticoreMoE::replica

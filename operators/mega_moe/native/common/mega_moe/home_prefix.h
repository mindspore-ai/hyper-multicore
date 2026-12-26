// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hmc_sdk/comm/data_plane/sync.h"
#include "hmc_sdk/comm/data_plane/rma.h"
#include "hmc_sdk/runtime/runtime_config.hpp"
#include "hmc_sdk/runtime/task_ids.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/replica_transport.h"

namespace MulticoreMoE::replica {
constexpr uint32_t kHomePrefix = 1U << 30;
// FIFO Push may issue the two halves as distinct tasks on the same owner.
// These bits are outside the event range, so older workers reject them.
constexpr uint32_t kHeadOnly = 1U << 28;
constexpr uint32_t kTailOnly = 1U << 27;
constexpr uint32_t kHalfMask = kHeadOnly | kTailOnly;

__aicore__ inline bool HasHomePrefixStorage(const MulticoreRuntime::TaskDesc &task,
                                            const __gm__ MulticoreMx::MxLaunchDescriptor *launch, int64_t stride,
                                            int64_t pitch, int64_t p, int64_t e) {
  return !(launch->buffer_bytes[4] < (stride + 2 * p * pitch) * sizeof(int32_t) ||
           launch->buffer_bytes[task.inputs[0].input_position] < e * sizeof(int64_t) ||
           launch->buffer_bytes[task.inputs[2].input_position] < e * sizeof(int64_t) ||
           task.trigger_event >= launch->event_bytes / sizeof(int32_t));
}

__aicore__ inline bool ValidHomePrefix(const MulticoreRuntime::TaskDesc &task,
                                      const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                      int64_t width, plane::TransferEngine engine) {
  const int64_t p = launch->ep, e = launch->experts;
  const int64_t local = e / p, pitch = (local + 7) / 8 * 8, stride = (e + p + 31) / 32 * 32;
  const uint64_t offset = task.inputs[3].base_ptr_offset;
  const uint32_t piece = task.extra_value_0 & kHalfMask;
  const uint32_t tail = (task.extra_value_0 ^ kHomePrefix) & ~kHalfMask;
  return !(task.task_type != MulticoreRuntime::TaskType::TASK_SHMEM_PUT_MEM_SIGNAL || piece == kHalfMask ||
           task.num_inputs != 4 || !task.num_outputs || task.inputs[3].input_position != 4 ||
           task.task_split_num != e || offset != task.task_index || offset >= static_cast<uint64_t>(e) ||
           offset % local == local - 1 || task.inputs[0].base_ptr_offset != offset ||
           task.inputs[2].base_ptr_offset != offset || width <= 0 || engine != plane::TransferEngine::Udma ||
           !HasHomePrefixStorage(task, launch, stride, pitch, p, e) || tail >= launch->event_bytes / sizeof(int32_t));
}

template <typename T>
__aicore__ inline void SendHomePrefix(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, GM_ADDR events,
                                     const __gm__ MulticoreMx::MxLaunchDescriptor *launch, int32_t peer,
                                     int64_t src, int64_t dst, int64_t width, int64_t total, int64_t split,
                                     uint32_t credits, plane::TransferEngine engine) {
  const int64_t p = launch->ep;
  const uint32_t piece = task.extra_value_0 & kHalfMask;
  const uint32_t tail = (task.extra_value_0 ^ kHomePrefix) & ~kHalfMask;
  for (int32_t h = piece == kTailOnly; h < (piece == kHeadOnly ? 1 : 2); ++h) {
    const uint32_t credit = h ? credits >> 16 : credits & 0xffffU;
    const int64_t first = h ? split : 0, count = h ? total - split : split;
    if (credit > p || (count && !credit) || (credit && !count && peer != launch->rank)) {
      AscendC::Trap();
      return;
    }
    if (count) {
      auto target = inputs[task.outputs[0].input_position] + (dst + first) * sizeof(T);
      auto source = inputs[task.inputs[1].input_position] + (src + first) * sizeof(T);
      TransferPayload<T>(task, inputs, target, source, first, count, src, dst, width, peer, engine);
    }
    if (credit) {
      plane::signal(reinterpret_cast<__gm__ int32_t *>(events) + (h ? tail : task.trigger_event),
                    credit, plane::SignalOp::Add, peer);
    }
  }
}

// Keep both puts on the same sender and QP. Only the source crossing the
// wave boundary needs two puts. A credit always follows the scalar plane too.
template <typename T>
__aicore__ inline void DispatchHomePrefix(const MulticoreRuntime::TaskDesc &task, GM_ADDR *inputs, GM_ADDR events,
                                          __gm__ MulticoreMx::MxLaunchDescriptor *launch, int64_t width,
                                          int64_t unit) {
  const int64_t p = launch->ep, e = launch->experts;
  const int64_t local = e / p, pitch = (local + 7) / 8 * 8, stride = (e + p + 31) / 32 * 32;
  const uint64_t offset = task.inputs[3].base_ptr_offset;
  const auto engine = static_cast<plane::TransferEngine>(
      static_cast<uint32_t>(MulticoreRuntime::GetShmemTransferEngine(task)) >> 4);
  if (!ValidHomePrefix(task, launch, width, engine)) {
    AscendC::Trap();
    return;
  }
  const int32_t peer = offset / local;
  const auto sizes = reinterpret_cast<__gm__ const int32_t *>(inputs[4]);
  const auto part = sizes + stride + 2 * (peer * pitch + offset % local);
  const int64_t total = static_cast<int64_t>(sizes[offset]) * unit;
  const int64_t split = static_cast<int64_t>(part[0]) * width;
  const uint32_t credits = part[1];
  if (total < 0 || split < 0 || split > total || total > static_cast<int64_t>(task.task_split_value) * width) {
    AscendC::Trap();
    return;
  }
  if (!credits && !total) return;
  const int64_t src = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[2].input_position])[offset];
  const int64_t dst = reinterpret_cast<__gm__ int64_t *>(inputs[task.inputs[0].input_position])[offset];
  const int64_t limit = (INT64_MAX / static_cast<int64_t>(sizeof(T)) - total) / unit;
  if (src < 0 || dst < 0 || src > limit || dst > limit) {
    AscendC::Trap();
    return;
  }
  SendHomePrefix<T>(task, inputs, events, launch, peer, src * unit, dst * unit, width, total, split, credits, engine);
}
}  // namespace MulticoreMoE::replica

// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "runtime/runtime_config.hpp"
#include "contracts/mx_launch_descriptor.h"
#include "contracts/mx_replica_edges.h"

namespace MulticoreRuntime {
// A queue view reuses the immutable tasks, descriptor IDs and event pairs. Only
// the trigger counts, two index arrays and explicit worker queues are replaced.
constexpr uint32_t kIndexedHomeQueues = 0x4D585101;

constexpr uint32_t kIndexedSingleGuest = kIndexedHomeQueues + 1;
enum class GuestUsage { Empty, Last, Full };

__aicore__ inline GuestUsage InspectGuests(const __gm__ MulticoreMx::MxLaunchDescriptor *launch,
                                       GM_ADDR *inputs) {
  constexpr uint32_t port = MulticoreMx::kIndexedBackwardWeightPort;
  if (!MulticoreMx::IsMxDeviceWeight(launch->buffer_bytes[port], port)) AscendC::Trap();
  const auto plan = reinterpret_cast<const __gm__ MulticoreMx::MxWeightReady *>(inputs[port]);
  if (!launch->ep || !plan->copies || !plan->slots || plan->home != launch->replica_operands ||
      plan->home >= launch->experts / launch->ep ||
      plan->slots != launch->experts / launch->ep - plan->home) AscendC::Trap();
  const auto copies = reinterpret_cast<const __gm__ int32_t *>(plan->copies);
  const uint32_t count = launch->ep * plan->slots;
  auto usage = GuestUsage::Empty;
  for (uint32_t i = 0; i < count; ++i) {
    if (copies[i] < 0) continue;
    if ((i + 1) % plan->slots != 0) return GuestUsage::Full;
    usage = GuestUsage::Last;
  }
  return usage;
}

__aicore__ inline uint64_t WorkerTableEnd(const __gm__ RuntimeHeader *header) {
  const uint64_t workers = header->num_workers + header->num_workers / 2;
  const uint64_t record = sizeof(WorkerQueue) + (header->queue_layout - EXPLICIT_WORKER_QUEUES) * sizeof(uint32_t);
  return header->worker_queue_offset + workers * record;
}

__aicore__ inline GM_ADDR SelectGuestView(GM_ADDR runtime, const __gm__ RuntimeHeader *header, uint64_t &bytes,
                                           GuestUsage usage) {
  const uint32_t offset = header->extension_offset;
  if (offset != ((WorkerTableEnd(header) + 63) & ~63ULL) || offset + sizeof(RuntimeHeader) > bytes) AscendC::Trap();
  const auto view = runtime + offset;
  bytes -= offset;
  if (header->extension_version == kIndexedHomeQueues) return view;
  const uint64_t first = WorkerTableEnd(reinterpret_cast<__gm__ RuntimeHeader *>(view));
  const uint64_t next = (first + 63) & ~63ULL;
  if (first < sizeof(RuntimeHeader) || next + sizeof(RuntimeHeader) > bytes) AscendC::Trap();
  const bool single = usage == GuestUsage::Last;
  bytes = single ? bytes - next : first;
  return single ? view + next : view;
}

__aicore__ inline bool IsHomeQueueValid(GM_ADDR image, uint32_t worker, uint32_t tasks) {
  const auto q = getWorkerQueue(image, worker);
  return q.begin <= q.end && q.end <= tasks && q.stride == 1 && q.ready_depth <= 256 && q.wait_mode == 1 &&
         q.poll_interval_us && isWorkerQueuePartitionValid(image, getQueueLayout(image), worker, q);
}

__aicore__ inline void ValidateHomeQueues(GM_ADDR image, uint64_t bytes, uint32_t tasks, uint32_t events,
                                         uint32_t vectors, uint32_t worker) {
  const uint64_t offset = sizeof(RuntimeHeader) + sizeof(uint32_t) * (2ULL * tasks + events);
  if (bytes < offset || !usesExplicitWorkerQueues(image)) AscendC::Trap();
  const auto header = reinterpret_cast<__gm__ RuntimeHeader *>(image);
  const uint64_t workers = vectors + vectors / 2;
  if (header->task_capacity != tasks || header->event_capacity != events || header->num_workers != vectors ||
      header->worker_queue_offset != offset || bytes != WorkerTableEnd(header) || worker >= workers) AscendC::Trap();
  if (!IsHomeQueueValid(image, worker, tasks)) AscendC::Trap();
}
}  // namespace MulticoreRuntime

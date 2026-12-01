// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_OPS_RUNTIME_WORKER_READY_QUEUE_H_
#define HYPER_MULTICORE_OPS_RUNTIME_WORKER_READY_QUEUE_H_
#include <cstdint>

namespace MulticoreRuntime {
// Each worker scans its primary window in [first, split) before checking the
// FIFO candidate at the head of [split, end). The bitmap tracks primary slots.
template <typename Queue>
__aicore__ inline void RunWorkerQueue(Queue &queue, uint32_t first, uint32_t end,
                                    uint32_t stride, uint32_t depth, uint32_t split) {
  if (first >= end) return;
  const uint32_t slots = (split - first + stride - 1) / stride;
  uint32_t candidate = split;
  uint64_t completed[4] = {};
  uint32_t head = 0;
  while (head < slots || candidate < end) {
    uint32_t selected = slots;
    if (head < slots && depth == 0) {
      if (candidate == end || queue.IsReady(queue.TaskAt(first + head * stride))) {
        selected = head;
      }
    } else if (head < slots) {
      const uint32_t head_bit = head % 256;
      if (completed[head_bit / 64] & (1ULL << (head_bit % 64))) {
        completed[head_bit / 64] &= ~(1ULL << (head_bit % 64));
        ++head;
        continue;
      }
      const uint32_t limit = slots - head < depth ? slots : head + depth;
      for (uint32_t i = head; i < limit; ++i) {
        const uint32_t bit = i % 256;
        if (completed[bit / 64] & (1ULL << (bit % 64))) continue;
        if (queue.IsReady(queue.TaskAt(first + i * stride))) { selected = i; break; }
      }
    }
    if (selected == slots) {
      if (candidate == end || !queue.IsReady(queue.TaskAt(candidate))) {
        queue.Wait(queue.TaskAt(head < slots ? first + head * stride : candidate));
        continue;
      }
    }
    // Keep a single dispatch site for the inlined task kernels.
    queue.Execute(queue.TaskAt(selected == slots ? candidate : first + selected * stride));
    if (selected == slots) {
      ++candidate;
    } else if (depth == 0) {
      ++head;
    } else {
      const uint32_t bit = selected % 256;
      completed[bit / 64] |= 1ULL << (bit % 64);
    }
  }
}
}  // namespace MulticoreRuntime
#endif

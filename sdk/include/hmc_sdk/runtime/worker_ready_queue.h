// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HYPER_MULTICORE_OPS_RUNTIME_WORKER_READY_QUEUE_H_
#define HYPER_MULTICORE_OPS_RUNTIME_WORKER_READY_QUEUE_H_
#include <cstdint>

namespace MulticoreRuntime {
struct ReadyWindow {
  uint32_t head = 0;
  uint64_t completed[4] = {};

  __aicore__ inline bool IsComplete(uint32_t slot) const {
    return completed[slot % 256 / 64] & (1ULL << (slot % 64));
  }

  __aicore__ inline void Complete(uint32_t slot) {
    completed[slot % 256 / 64] |= 1ULL << (slot % 64);
    while (IsComplete(head)) {
      completed[head % 256 / 64] &= ~(1ULL << (head % 64));
      ++head;
    }
  }

  template <typename Queue>
  __aicore__ inline uint32_t Select(Queue &queue, uint32_t first, uint32_t count,
                                    uint32_t stride, uint32_t depth) const {
    const uint32_t limit = count - head < depth ? count : head + depth;
    for (uint32_t i = head; i < limit; ++i) {
      if (!IsComplete(i) && queue.IsReady(queue.TaskAt(first + i * stride))) return i;
    }
    return count;
  }
};

template <typename Queue>
__aicore__ inline uint32_t SelectSecondaryTask(Queue &queue, ReadyWindow &secondary, uint32_t split,
                                               uint32_t candidates, uint32_t candidate_depth, uint32_t fifo,
                                               uint32_t end) {
  uint32_t position = end;
  const uint32_t candidate = secondary.Select(queue, split, candidates, 1, candidate_depth);
  if (candidate < candidates)
    position = split + candidate;
  else if (fifo < end && queue.IsReady(queue.TaskAt(fifo)))
    position = fifo;
  return position;
}

__aicore__ inline bool HasPendingWork(const ReadyWindow &primary, uint32_t slots, const ReadyWindow &secondary,
                                      uint32_t candidates, uint32_t fifo, uint32_t end) {
  return primary.head < slots || secondary.head < candidates || fifo < end;
}

// The two windows and optional FIFO advance independently in priority order.
template <typename Queue>
__aicore__ inline void RunWorkerQueue(Queue &queue, uint32_t first, uint32_t end,
                                    uint32_t stride, uint32_t depth, uint32_t split,
                                    uint32_t candidate_depth = 1, uint32_t fifo_count = 0) {
  if (first >= end) return;
  const uint32_t slots = (split - first + stride - 1) / stride;
  const uint32_t fifo_begin = end - fifo_count;
  const uint32_t candidates = fifo_begin - split;
  ReadyWindow primary, secondary;
  uint32_t fifo = fifo_begin;
  while (HasPendingWork(primary, slots, secondary, candidates, fifo, end)) {
    const uint32_t slot = depth == 0 && secondary.head == candidates && fifo == end
        ? primary.head : primary.Select(queue, first, slots, stride, depth == 0 ? 1 : depth);
    uint32_t position = slot < slots ? first + slot * stride : end;
    if (position == end) {
      position = SelectSecondaryTask(queue, secondary, split, candidates, candidate_depth, fifo, end);
    }
    if (position == end) {
      const uint32_t next_candidate = secondary.head < candidates ? split + secondary.head : fifo;
      queue.Wait(queue.TaskAt(primary.head < slots ? first + primary.head * stride : next_candidate));
      continue;
    }
    // Keep a single dispatch site for the inlined task kernels.
    queue.Execute(queue.TaskAt(position));
    if (position < split) primary.Complete(slot);
    else if (position < fifo_begin) secondary.Complete(position - split);
    else ++fifo;
  }
}
}  // namespace MulticoreRuntime
#endif

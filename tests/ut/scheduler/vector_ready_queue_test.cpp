// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#include "hyper_multicore/ops/runtime/worker_ready_queue.h"

struct Queue {
  std::vector<uint32_t> executed;
  uint32_t unlocked = 0;
  uint32_t records = 0;
  bool profile = false;
  uint32_t TaskAt(uint32_t index) { return index; }
  bool IsReady(uint32_t task) { return task % 13 != 0 || task <= unlocked; }
  void Execute(uint32_t task) {
    executed.push_back(task);
    if (profile) ++records;
  }
  void Wait(uint32_t task) { unlocked = task; }
};

struct CandidateQueue {
  std::vector<bool> ready;
  std::vector<uint32_t> executed;
  std::vector<uint32_t> waited;
  uint32_t TaskAt(uint32_t index) { return index; }
  bool IsReady(uint32_t task) { return ready[task]; }
  void Execute(uint32_t task) {
    assert(ready[task]);
    executed.push_back(task);
    ready[task] = false;
    if (task == 0 && ready.size() == 302) ready[301] = true;
  }
  void Wait(uint32_t task) {
    assert(waited.empty());
    waited.push_back(task);
    for (uint32_t i = 0; i < 300 && i < ready.size(); ++i) {
      bool done = false;
      for (const auto previous : executed) done |= previous == i;
      ready[i] = !done;
    }
  }
};

void CheckCandidates(uint32_t depth) {
  CandidateQueue queue{std::vector<bool>(302), {}, {}};
  queue.ready[1] = queue.ready[299] = queue.ready[300] = true;
  MulticoreRuntime::RunWorkerQueue(queue, 0, 302, 1, depth, 300);
  assert(queue.executed.size() == 302 && queue.executed.back() == 301);
  assert(queue.waited == std::vector<uint32_t>{0});
  assert(queue.executed[0] == (depth > 1 ? 1 : 300));
  if (depth > 1) assert(queue.executed[1] == 300);

  CandidateQueue only_candidates{{false, true}, {}, {}};
  MulticoreRuntime::RunWorkerQueue(only_candidates, 0, 2, 1, depth, 0);
  assert((only_candidates.executed == std::vector<uint32_t>{0, 1}));
  assert(only_candidates.waited == std::vector<uint32_t>{0});

  CandidateQueue priority{{false, false, true}, {}, {}};
  MulticoreRuntime::RunWorkerQueue(priority, 0, 3, 1, depth, 1, 2);
  assert((priority.executed == std::vector<uint32_t>{2, 0, 1}));
  assert(priority.waited == std::vector<uint32_t>{0});
}

void CheckCandidateFifo() {
  CandidateQueue priority{{true, true, true, true, true, true}, {}, {}};
  MulticoreRuntime::RunWorkerQueue(priority, 0, 6, 1, 8, 1, 1, 2);
  assert((priority.executed == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
  assert(priority.waited.empty());

  CandidateQueue blocked_fifo{{false, true, true, true, false, true}, {}, {}};
  MulticoreRuntime::RunWorkerQueue(blocked_fifo, 0, 6, 1, 8, 1, 1, 2);
  assert((blocked_fifo.executed == std::vector<uint32_t>{1, 2, 3, 0, 4, 5}));
  assert(blocked_fifo.waited == std::vector<uint32_t>{0});

  CandidateQueue blocked_windows{{false, false, true}, {}, {}};
  MulticoreRuntime::RunWorkerQueue(blocked_windows, 0, 3, 1, 8, 1, 1, 1);
  assert((blocked_windows.executed == std::vector<uint32_t>{2, 0, 1}));
  assert(blocked_windows.waited == std::vector<uint32_t>{0});
}

int main() {
  CheckCandidateFifo();
  for (uint32_t depth : {0U, 1U, 8U, 32U, 256U}) {
  CheckCandidates(depth);
  for (uint32_t tasks : {0U, 1U, 255U, 256U, 257U, 18001U}) {
    for (uint32_t stride : {1U, 20U, 40U}) {
      std::vector<uint32_t> covered(tasks);
      for (uint32_t first = 0; first < stride; ++first) {
        Queue normal, profile;
        profile.profile = true;
        MulticoreRuntime::RunWorkerQueue(normal, first, tasks, stride, depth, tasks);
        MulticoreRuntime::RunWorkerQueue(profile, first, tasks, stride, depth, tasks);
        assert(normal.executed == profile.executed);
        assert(normal.records == 0 && profile.records == profile.executed.size());
        for (auto task : normal.executed) {
          assert(task % stride == first);
          ++covered[task];
        }
      }
      for (auto count : covered) assert(count == 1);
    }
  }
  }
}

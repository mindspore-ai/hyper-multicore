# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise the device rendezvous against a CPU model of symmetric signal words."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.common.native_sources import native_source

_SYNC = r'''
#pragma once
#include <cassert>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#define __aicore__
#define __gm__
constexpr int PIPE_ALL = 0;
namespace AscendC {
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
template<typename T> struct GlobalTensor {
  T *buffer;
  void SetGlobalBuffer(T *p, uint32_t) { buffer = p; }
  T &operator[](uint32_t i) { return buffer[i]; }
  T GetValue(uint32_t i) { return buffer[i]; }
  void SetValue(uint32_t i, T value) { buffer[i] = value; }
};
template<typename T, CacheLine, DcciDst> void DataCacheCleanAndInvalid(T &) {}
template<int> void PipeBarrier() {}
inline void Trap() { throw std::overflow_error("generation"); }
}

namespace hyper_multicore::shmem::data_plane {
constexpr uint32_t kSignalSlotBytes = 64;
enum class CompareOp { GreaterEqual };
inline std::mutex lock;
inline std::condition_variable changed;
inline std::vector<std::vector<int32_t>> storage;
inline thread_local int local_rank;
inline void signal_set(int32_t *word, int32_t epoch, int peer) {
  std::lock_guard<std::mutex> guard(lock);
  const auto slot = word - storage[local_rank].data();
  auto &remote = storage.at(peer).at(slot);
  assert(peer != local_rank && remote < epoch);
  remote = epoch;
  changed.notify_all();
}
inline void signal_wait(int32_t *word, CompareOp, int32_t epoch) {
  std::unique_lock<std::mutex> guard(lock);
  changed.wait(guard, [&] { return *word >= epoch; });
}
}
'''

_PROGRAM = r'''
#include "data_plane/generation.h"
#include <atomic>
using namespace hyper_multicore::shmem::data_plane;

void check(int size) {
  const auto span = generation_words(size);
  assert(span == (size + 1) * 16);
  storage.assign(size, std::vector<int32_t>(2 * span));
  std::vector<std::thread> ranks;
  std::atomic<int> readers{0}, retired{0};
  for (int rank = 0; rank < size; ++rank) {
    ranks.emplace_back([&, rank] {
      local_rank = rank;
      auto *ready = storage[rank].data();
      auto *completion = ready + span;
      for (int epoch = 1; epoch <= 16; ++epoch) {
        assert(advance_generation(ready, size, rank) == epoch);
        assert(current_generation(completion, size) == epoch - 1);
        if (rank == epoch % size) {
          while (readers.load() < epoch * size - 1) std::this_thread::yield();
          assert(retired.load() == (epoch - 1) * size);
        }
        ++readers;
        assert(advance_generation(completion, size, rank) == epoch);
        assert(readers.load() >= epoch * size);
        ++retired;
      }
    });
  }
  for (auto &rank : ranks) rank.join();
  assert(retired == 16 * size);
  auto *ready = storage.front().data();
  ready[size * kGenerationStride] = INT32_MAX;
  try {
    advance_generation(ready, size, 0);
    assert(false);
  } catch (const std::overflow_error &) {
    assert(current_generation(ready, size) == INT32_MAX);
  }
}

int main() {
  for (int size : {1, 2, 3, 5, 8}) check(size);
}
'''


def test_generation_rendezvous(tmp_path):
    """Delay a different reader each round, separating readiness from reuse and checking overflow."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ required for signal protocol replay")
    stub = tmp_path / "data_plane"
    stub.mkdir()
    (stub / "sync.h").write_text(_SYNC, encoding="utf-8")
    header = native_source(Path("sdk/include/hmc_sdk/comm/data_plane/generation.h"), stub)
    if header.parent != stub:
        shutil.copy2(header, stub)
    source, binary = tmp_path / "test.cpp", tmp_path / "test"
    source.write_text(_PROGRAM, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-I", str(tmp_path), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)

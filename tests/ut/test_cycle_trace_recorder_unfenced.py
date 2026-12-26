# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Compile the real recorder: explicit lightweight mode controls profiling fences."""
from pathlib import Path
import shutil
import subprocess

import pytest

from tests.common.native_sources import native_source

@pytest.mark.parametrize("cube", [False, True])
@pytest.mark.parametrize("lightweight", [False, True])
def test_recorder_mode_preserves_complete_bounded_records(tmp_path, cube, lightweight):
    """Check recorder mode preserves complete bounded records."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("A C++ compiler is required for the actual-header recorder test")
    header = native_source(Path("sdk/include/hmc_sdk/runtime/cycle_trace_recorder.h"), tmp_path)
    (tmp_path / "runtime_config.hpp").write_text("#pragma once\n")
    (tmp_path / "kernel_operator.h").write_text(r'''
#pragma once
#include <cstdint>
#include <stdexcept>
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
enum { PIPE_ALL };
namespace AscendC {
inline unsigned barriers = 0;
inline uint64_t cycles = 10;
template <int> inline void PipeBarrier() { ++barriers; }
inline uint64_t GetSystemCycle() { return ++cycles; }
inline void Trap() { throw std::runtime_error("trap"); }
}
''')
    # Copy the actual recorder so adjacent includes resolve to the minimal SDK
    # stubs. Record layout, bounds checks, publication and timing code stay real.
    if header.parent != tmp_path:
        shutil.copyfile(header, tmp_path / header.name)
    (tmp_path / "test.cpp").write_text(r'''
#include "cycle_trace_recorder.h"
#include <cassert>
#include <vector>
int main() {
  using namespace MulticoreRuntime;
  constexpr unsigned capacity = 16;
  constexpr unsigned stride = sizeof(CycleTraceCoreHeader) + capacity * sizeof(CycleTraceRecord);
  std::vector<uint8_t> bytes(4 * stride);
  CycleTraceRecorder recorder;
  recorder.Init(1, bytes.data(), capacity, capacity, 2, LIGHTWEIGHT);
#ifdef __DAV_CUBE__
  auto* header = reinterpret_cast<CycleTraceCoreHeader*>(bytes.data() + stride);
  assert(header->coreType == 1);
#else
  auto* header = reinterpret_cast<CycleTraceCoreHeader*>(bytes.data() + 3 * stride);
  assert(header->coreType == 2);
#endif
  assert(header->blockId == 1 && header->entryCycle == 11);
  assert(AscendC::barriers == (LIGHTWEIGHT ? 0u : 1u));
  for (unsigned i = 0; i < capacity; ++i) {
    auto begin = recorder.Now();
    auto end = recorder.Now();
    recorder.Record(0x30001, i, i + 2, 5, begin, end);
    assert(header->recordCount == i + 1);
  }
  recorder.Record(0x30001, 99, 0, 0, 50, 51);
  assert(header->droppedCount == 1 && header->recordCount == capacity);
  auto* records = reinterpret_cast<CycleTraceRecord*>(reinterpret_cast<uint8_t*>(header) + sizeof(*header));
  for (unsigned i = 0; i < capacity; ++i) {
    assert(records[i].taskId == i && records[i].stageTaskIndex == i + 2);
    assert(records[i].ownerId == 5 && records[i].descId == 0x30001);
    assert(records[i].endCycle == records[i].startCycle + 1);
  }
  recorder.Flush();
  assert(AscendC::barriers == (LIGHTWEIGHT ? 0u : 1u + capacity * 4u + 2u));
}
''')
    command = [compiler, f"-DLIGHTWEIGHT={int(lightweight)}", "-std=c++17", "-Wall", "-Werror",
               "-Wno-unused-variable", "-I", str(tmp_path)]
    if cube:
        command.append("-D__DAV_CUBE__")
    command += [str(tmp_path / "test.cpp"), "-o", str(tmp_path / "test")]
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(tmp_path / "test")], check=True)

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
"""Check the device assignment directly, including empty and non-contiguous masks."""

from pathlib import Path
import subprocess


def test_replay_value_slices(tmp_path):
    """Check replay ownership across partitioned value columns."""
    include = Path(__file__).resolve().parents[4] / "hyper_multicore/ops/common/mega_kda"
    (tmp_path / "kernel_operator.h").write_text("#define __aicore__\n", encoding="utf-8")
    source = tmp_path / "value_slice.cpp"
    source.write_text(r"""
#include <cassert>
#include "value_slice.h"

static void Verify(uint32_t mask, uint32_t cores) {
    const uint32_t n = __builtin_popcount(mask);
    assert(n <= cores);
    uint32_t covered[32] = {};
    for (uint32_t id = 0; id < cores; ++id) {
        const auto part = MulticoreKda::ReplayValueSlice(mask, id, cores);
        if (!part.width) continue;
        assert(part.width == 32 || part.width == 64 || part.width == 128);
        assert(part.width == (4 * n <= cores ? 32 : 2 * n <= cores ? 64 : 128));
        assert(part.head < 32 && (mask & (1U << part.head)));
        assert(part.column * part.width == covered[part.head]);
        covered[part.head] += part.width;
    }
    for (uint32_t h = 0; h < 32; ++h) {
        assert(covered[h] == ((mask & (1U << h)) ? 128 : 0));
    }
}

int main() {
    for (uint32_t mask = 0; mask < 65536; ++mask) Verify(mask, 24);
    for (uint32_t n = 1; n <= 24; ++n) {
        const uint32_t active = (1U << n) - 1U;
        Verify(active << (24 - n), 24);
        Verify(active, n);
    }
}
""", encoding="utf-8")
    exe = tmp_path / "value_slice"
    subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(tmp_path), "-I", str(include), str(source),
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

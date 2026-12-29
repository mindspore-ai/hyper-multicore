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
"""Check B2 writer ownership and the inverse mapping used by the B3 epilogue."""

from pathlib import Path
import subprocess


def test_param_grad_layout(tmp_path):
    """Compile and check parameter-gradient writer offsets."""
    include = Path(__file__).resolve().parents[4] / "hyper_multicore/ops/hyper_mega_kda_grad/op_kernel"
    (tmp_path / "kernel_operator.h").write_text("#define __aicore__\n", encoding="utf-8")
    source = tmp_path / "layout.cpp"
    source.write_text(r"""
#include <cassert>
#include <initializer_list>
#include <vector>
#include "bwd_param_layout.h"

using namespace MulticoreKdaBwd;

static void Check(uint32_t h, uint32_t n, uint32_t cores, bool bounded, float lower) {
    const auto p = MakeParamGradLayout(h, n, cores, bounded, lower);
    const uint32_t pairs = h / 2, total = pairs * n;
    const bool diag = bounded && lower >= -5.5f;
    const bool owner = diag && (pairs == cores || pairs == cores * 2);
    assert(p.owned == owner);
    assert(p.contiguous == (diag && !owner && total <= cores * (n + 1)));
    std::vector<unsigned> seen(total);
    for (uint32_t c = 0; c < cores; ++c) {
        const uint32_t slots = p.SlotCount(c);
        assert(slots <= 2);
        unsigned used = 0;
        for (uint32_t i = 0; i < p.JobCount(c); ++i) {
            const auto job = p.JobStart(c) + i * (p.contiguous ? 1 : cores);
            assert(job < total && !seen[job]++);
            if (p.contiguous) assert(p.CoreForJob(job) == c);
            if (!owner && !p.contiguous) continue;
            const auto pair = p.contiguous ? job / n : job % pairs;
            const auto slot = owner ? pair / cores : pair - p.FirstPair(c);
            assert(slot < slots);
            used |= 1U << slot;
            for (unsigned lane : {0U, 1U}) {
                assert(ParamHead(p.FirstPair(c), owner ? cores : 1, slot, lane) == 2 * pair + lane);
                assert(ParamBiasSlot(2 * c + lane, slot) < 2 * cores * h);
            }
        }
        assert(used == (1U << slots) - 1U);
    }
    for (auto x : seen) assert(x == 1);
}

int main() {
    for (auto cores : {1U, 3U, 8U, 24U, 32U})
        for (auto n : {1U, 2U, 3U, 16U, 17U, 64U})
            for (auto h : {2U, 6U, 8U, 16U, 30U, 32U, 48U, 50U, 64U, 96U, 128U, 1024U}) {
                Check(h, n, cores, true, -5.5f);
                Check(h, n, cores, true, -6.0f);
                Check(h, n, cores, false, -5.0f);
            }
}
""", encoding="utf-8")
    exe = tmp_path / "layout"
    subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(tmp_path), "-I", str(include), str(source),
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

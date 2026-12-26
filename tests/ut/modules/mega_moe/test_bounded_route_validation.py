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
"""Check the production bounded-route validator against an independent count oracle."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.common.native_sources import native_source


def _expected(payload, peers, experts, capacity, tokens, topk, bound):
    """Evaluate the bounded routing checks independently on the host."""
    rows = [payload[i * (experts + 3):(i + 1) * (experts + 3)] for i in range(peers)]
    mask = rows[0][2]
    if mask & ~(0x1f | (3 << 12) | (3 << 14)):
        return False
    for row in rows:
        source_tokens = row[1]
        valid_tokens = 0 <= source_tokens <= bound if bound else source_tokens == tokens
        if row[0] or row[2] != mask or not valid_tokens or sum(row[3:]) != source_tokens * topk:
            return False
        if any(n < 0 or n > source_tokens for n in row[3:]):
            return False
    local = experts // peers
    return all(sum(sum(row[3 + dest * local:3 + (dest + 1) * local]) for row in rows) <= capacity
               for dest in range(peers))


def _compile_validator(tmp_path):
    """Build the real scalar validator with a minimal CPU AscendC mock."""
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ is required for the device validation logic check')
    # Compile the real policy; the harness emulates independent source and
    # destination owners without an NPU runtime or a duplicate validator.
    (tmp_path / 'kernel_operator.h').write_text('''#pragma once
#include <cstdint>
#include <climits>
#include <stdexcept>
#include <vector>
#define __aicore__
namespace AscendC {
template<typename T> struct LocalTensor {
    std::vector<T>& values;
    T GetValue(int64_t index) { return values.at(index); }
};
inline void Trap() { throw std::runtime_error("invalid bounded route"); }
}
''')
    policy = native_source(Path('operators/mega_moe/native/common/mega_moe/route_validation.h'), tmp_path)
    program = tmp_path / 'validate.cpp'
    program.write_text('#include "' + str(policy) + '"\n' + '''
#include <iostream>
using namespace hyper_multicore::moe_route;
int main() {
    int32_t p, e, t, k, bound;
    int64_t capacity;
    while (std::cin >> p >> e >> capacity >> t >> k >> bound) {
        std::vector<int32_t> counts(p * (e + 3));
        for (auto& value : counts) std::cin >> value;
        try {
            BoundedRouteValidation validation{capacity, t, k, bound};
            for (int source = 0; source < p; ++source) {
                const auto base = source * (e + 3);
                validation.Source({counts}, base);
                int64_t total = 0;
                for (int expert = 0; expert < e; ++expert) {
                    const auto n = counts[base + 3 + expert];
                    validation.Count(n);
                    total += n;
                }
                validation.SourceTotal(total);
            }
            for (int dest = 0; dest < p; ++dest) {
                int64_t total = 0;
                for (int source = 0; source < p; ++source)
                    for (int j = 0; j < e / p; ++j)
                        total += counts[source * (e + 3) + 3 + dest * (e / p) + j];
                validation.DestinationTotal(total);
            }
            std::cout << 1 << '\\n';
        } catch (const std::runtime_error&) {
            std::cout << 0 << '\\n';
        }
    }
}
''')
    executable = tmp_path / 'validate'
    subprocess.run([compiler, '-std=c++17', '-O2', '-I', str(tmp_path), str(program), '-o', str(executable)],
                   check=True, capture_output=True, text=True)
    return executable


def _sample_count_rows(peers, experts, tokens, rng, topk):
    rows = []
    for _ in range(peers):
        counts = [0] * experts
        for _ in range(tokens):
            for expert in rng.sample(range(experts), topk):
                counts[expert] += 1
        rows.extend([0, tokens, 15, *counts])
    return rows


def _validation_cases():
    """Build inputs covering valid routing and each rejected count condition."""
    rng = random.Random(20261128)
    cases = []
    for peers, local in ((1, 1), (2, 3), (3, 7), (8, 6), (16, 3), (64, 6)):
        experts = peers * local
        for tokens in (0, 1, 127, 257):
            topk = min(experts, 3)
            rows = _sample_count_rows(peers, experts, tokens, rng, topk)
            capacity = max(sum(sum(rows[s * (experts + 3) + 3 + d * local:
                                          s * (experts + 3) + 3 + (d + 1) * local])
                               for s in range(peers)) for d in range(peers))
            args = (peers, experts, capacity, tokens, topk, 0)
            cases.append((args, rows))
            # Every header/count condition is tested on the final source, not
            # just on this rank's portion of the exchanged count table.
            for index, value in ((0, 1), (1, tokens + 1), (2, 7), (3, -1), (3, tokens + 1)):
                changed = rows.copy()
                changed[(peers - 1) * (experts + 3) + index] = value
                cases.append((args, changed))
            invalid_mask = rows.copy()
            invalid_mask[2] = 32
            cases.append((args, invalid_mask))
            for flag in (1 << 16, 1 << 14):
                flagged = rows.copy()
                for pos in range(2, len(rows), experts + 3):
                    flagged[pos] |= flag
                cases.append((args, flagged))
            if peers > 1:
                mixed = rows.copy()
                mixed[-experts - 1] |= 1 << 14
                cases.append((args, mixed))
            if tokens:
                cases.append(((peers, experts, capacity - 1, tokens, topk, 0), rows))
                changed = rows.copy()
                index = next(i for i in range(3, experts + 3) if changed[i] > 0)
                changed[index] -= 1
                cases.append((args, changed))
    # VLM FixRouter restarts the cyclic assignment on each rank, and actual
    # receive demand can exceed the shortest source's aligned average load.
    peers, experts, topk, bound = 32, 256, 8, 4096
    rows = []
    source_lengths = [4045, 4088, 4089, 4090] + [4096] * (peers - 4)
    for tokens in source_lengths:
        whole, extra = divmod(tokens * topk, experts)
        rows.extend([0, tokens, 15 | (3 << 14), *(whole + (expert < extra) for expert in range(experts))])
    cases.append(((peers, experts, bound * topk, source_lengths[0], topk, bound), rows))
    cases.append(((peers, experts, bound * topk, source_lengths[0], topk, 0), rows))
    cases.append(((peers, experts, source_lengths[0] * topk, source_lengths[0], topk, bound), rows))
    cases.append(((peers, experts, bound * topk, source_lengths[0], topk, bound - 1), rows))
    empty = rows.copy()
    empty[:experts + 3] = [0, 0, 15 | (3 << 14), *([0] * experts)]
    cases.append(((peers, experts, bound * topk, 0, topk, bound), empty))
    negative = rows.copy()
    negative[1] = -1
    cases.append(((peers, experts, bound * topk, source_lengths[0], topk, bound), negative))
    return cases


def test_bounded_route_validation_preserves_all_checks(tmp_path):
    """Exercise actual scalar device logic, including non-local overflow and empty ranks."""
    executable = _compile_validator(tmp_path)
    cases = _validation_cases()
    text = '\n'.join(' '.join(map(str, (*args, *rows))) for args, rows in cases)
    result = subprocess.run([str(executable)], input=text, check=True, capture_output=True, text=True)
    observed = [bool(int(value)) for value in result.stdout.splitlines()]
    expected = [_expected(rows, *args) for args, rows in cases]
    assert observed == expected
    assert any(expected) and not all(expected)

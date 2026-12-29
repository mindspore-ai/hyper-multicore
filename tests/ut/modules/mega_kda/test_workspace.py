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
"""Keep cache and communication layouts compatible with the arch22 baseline."""
import pytest
import torch

from hyper_multicore.modules.mega_kda.graph import resolve_schedule_spec
from hyper_multicore.modules.mega_kda.varlen import cached_varlen_meta, clear_varlen_meta_cache
from hyper_multicore.modules.mega_kda.workspace import (
    compute_bwd_cache_bytes, compute_comm_buffer_bytes, compute_event_elements,
)


@pytest.mark.parametrize("length, heads, cp, mode, cache, comm, events", [
    (64, 2, 1, "auto", 596992, (4096, 4096), 352),
    (1024, 32, 16, "prefix_sum", 120266752, (8462336, 16850944), 29216),
    (256, 8, 4, "allgather", 7923712, (2115584, 4212736), 6144),
    (256, 8, 4, "ulysses", 7923712, (4096, 4096), 448),
])
def test_buffer_sizes(length, heads, cp, mode, cache, comm, events):
    """Check communication, activation and event capacities for the schedule."""
    spec = resolve_schedule_spec(length, heads, 128, cp_size=cp, cp_mode=mode, num_cube_cores=24)
    assert compute_bwd_cache_bytes(length, heads, 128) == cache
    assert compute_comm_buffer_bytes(spec) == comm
    assert compute_event_elements(spec) == events


def test_varlen_cache_reuse_and_clear():
    """Verify cache hits and explicit invalidation of packed metadata."""
    args = ((0, 65, 111, 128), 64, 1, 2, 64, torch.device("cpu"))
    clear_varlen_meta_cache()
    try:
        with torch.inference_mode():
            first = cached_varlen_meta(*args)
        assert not first.is_inference()
        assert cached_varlen_meta(*args) is first
        clear_varlen_meta_cache()
        rebuilt = cached_varlen_meta(*args)
        assert rebuilt is not first
        assert torch.equal(rebuilt, first)
    finally:
        clear_varlen_meta_cache()

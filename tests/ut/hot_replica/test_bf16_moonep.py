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
"""Quota conservation, ordered splits, and deterministic BF16 MoonEP choices."""
from dataclasses import replace

import numpy as np
import pytest

from hyper_multicore.experimental import BF16MoonEPPlanner, PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.placement import validate_quotas


def _request(counts):
    src = np.asarray(counts)
    return PlacementRequest(tuple(map(tuple, src.tolist())), int(src.sum(axis=0).max()),
                            int(src.sum()), 0, 8192, 2048, 24, True)


@pytest.mark.parametrize("size", [2, 4, 16, 128])
@pytest.mark.parametrize("aligned", [False, True])
def test_conservation(size, aligned):
    """Independently reconstruct every logical count and check rank invariance."""
    source = np.random.default_rng(size).integers(0, 20, size=(size, size))
    source[:, 0] += 123
    request = _request(source)
    policy = BF16MoonEPPlanner(aligned)
    placement = policy.plan(request)
    assert placement is not None
    assert policy.plan(replace(request, rank=size - 1)) == placement
    plan = validate_quotas(placement, request, slots=1)
    assert plan is not None
    assert sum(plan.destination_loads) == request.total_rows
    if not aligned:
        assert max(plan.destination_loads) - min(plan.destination_loads) <= 1


def test_aligned_boundaries():
    """A final, non-multiple tail stays with the last destination."""
    request = _request([[200, 20], [310, 0]])
    planner = BF16MoonEPPlanner()
    result = planner.plan(request)
    assert result.copies_by_rank == ((-1,), (0,))
    assert result.dispatch_counts == ((200, 0, 20, 0), (56, 0, 0, 254))
    assert BF16MoonEPPlanner(False).plan(request).dispatch_counts[1] == (65, 0, 0, 245)
    # Below the tolerance all guests disappear. Retry with exact quotas.
    small = _request([[210, 190], [0, 0]])
    assert planner.plan(small).dispatch_counts == ((200, 0, 190, 10), (0, 0, 0, 0))


def test_single_donor_and_tie_order():
    """Two small excesses must not create a two-guest destination."""
    request = _request([[6, 6, 0], [0, 0, 0], [0, 0, 0]])
    placement = BF16MoonEPPlanner(False).plan(request)
    assert placement.copies_by_rank == ((1,), (-1,), (0,))
    assert placement.dispatch_counts[0] == (2, 2, 4, 0, 0, 4)


def test_shape_and_count_guards():
    planner = BF16MoonEPPlanner()
    assert planner.plan(_request([[0, 0], [0, 0]])) is None
    assert planner.plan(_request([[0, 2], [2, 0]])) is None
    assert planner.configuration_key() != BF16MoonEPPlanner(False).configuration_key()
    with pytest.raises(ValueError, match="home expert"):
        planner.plan(_request([[0, 3, 1, 2], [2, 1, 1, 2]]))
    for n in (-1, 0.5, 2**31 - 1):
        with pytest.raises(ValueError, match="INT32"):
            planner.plan(_request([[0, n], [2, 0]]))
    with pytest.raises(TypeError, match="bool"):
        BF16MoonEPPlanner(1)

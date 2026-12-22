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
import torch

from hyper_multicore.experimental import BF16MoonEPPlanner, MergedOutput, PlacementRequest
from hyper_multicore.modules.mega_moe.backends.bf16 import selective
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import _validated_plan
from hyper_multicore.modules.mega_moe.hot_replica.placement import validate_quotas
from hyper_multicore.modules.mega_moe.hot_replica.planner.bf16_moonep import _validate_arrays
from hyper_multicore.modules.mega_moe.module import _placement_options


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
    assert _validated_plan(policy, request, 1) == plan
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


def test_array_validation():
    """Equal aggregate sums cannot hide a wrong source, empty slot or owner."""
    request = _request([[6, 0], [2, 0]])
    guests = np.array([-1, 0], dtype=np.int64)
    dispatch = np.array([[4, 0, 0, 2], [0, 0, 0, 2]], dtype=np.int64)
    assert _validate_arrays(request, guests, dispatch) is not None
    with pytest.raises(ValueError, match="ownership"):
        _validate_arrays(request, guests[::-1], dispatch)
    with pytest.raises(ValueError, match="dtype"):
        _validate_arrays(request, guests, dispatch.astype(np.float32))
    with pytest.raises(ValueError, match="conserve"):
        _validate_arrays(request, guests, dispatch[::-1])
    with pytest.raises(ValueError, match="empty slot"):
        _validate_arrays(request, guests, dispatch[:, [0, 3, 2, 1]])
    with pytest.raises(ValueError, match="physical quota"):
        _validate_arrays(request, guests, -dispatch)


def test_subclasses_still_use_public_contract():
    class Custom(BF16MoonEPPlanner):
        def plan(self, request):
            return None

    assert _validated_plan(Custom(), _request([[8, 0], [0, 0]]), 1) is None


@pytest.mark.parametrize("change", ["none", "counts", "rank", "policy"])
def test_invocation_cache(change):
    """An exact hit reuses only CPU metadata and consumes it once."""
    request = _request([[8, 0], [2, 0]])
    module = torch.nn.Identity()
    value = torch.ones((2, 3), dtype=torch.bfloat16)
    plans = []

    def route():
        plans.append(_validated_plan(policy, current, 1))
        selective.bind_invocation(module)
        if selective.current_replay() is not None:
            return selective.replay_output(2, 3, value)
        return value

    policy, current = BF16MoonEPPlanner(), request
    merged, record = MergedOutput.capture(route, lambda: value)
    assert torch.equal(merged, 2 * value)
    if change == "counts":
        current = _request([[7, 0], [3, 0]])
    if change == "rank":
        current = replace(request, rank=1)
    if change == "policy":
        policy = BF16MoonEPPlanner(False)
    assert record.replay(route, lambda: value).data_ptr() == merged.data_ptr()
    assert (plans[0] is plans[1]) == (change == "none")
    assert record.invocation is None
    assert _validated_plan(policy, current, 1) is not plans[1]


def test_mismatched_module_and_early_exit():
    module = torch.nn.Identity()
    value = torch.ones(1, dtype=torch.bfloat16)

    def route():
        selective.bind_invocation(module)
        return value

    _, record = MergedOutput.capture(route, lambda: value)
    with pytest.raises(RuntimeError, match="captured MegaMoE module"):
        record.replay(lambda: selective.bind_invocation(torch.nn.Identity()), lambda: value)
    assert record.invocation is None and selective.current_replay() is None
    with pytest.raises(RuntimeError, match="repeated"):
        record.replay(route, lambda: value)
    with pytest.raises(RuntimeError, match="single BF16"):
        MergedOutput.capture(lambda: route() + route(), lambda: value)
    with pytest.raises(RuntimeError, match="during capture"):
        MergedOutput.capture(lambda: value, lambda: value)


def test_planner_resource_contract():
    """Reject unsupported geometry before acquiring a workspace or communicating."""
    planner = BF16MoonEPPlanner()
    options = _placement_options(planner, "shared", "bf16", 128, 128)
    assert options["planner_key"][-1] == planner.configuration_key()
    with pytest.raises(ValueError, match="one home expert"):
        _placement_options(planner, "shared", "bf16", 2, 4)
    with pytest.raises(ValueError, match="MXFP8"):
        _placement_options(planner, "shared", "mxfp8", 128, 128)

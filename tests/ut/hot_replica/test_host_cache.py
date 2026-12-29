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
"""Built-in host placement must not cache token order or skip custom planner agreement."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import HotReplicaPlanner, _collective
from hyper_multicore.experimental import PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.bf16.host import HostBF16Placement, _host_counts
from hyper_multicore.modules.mega_moe.hot_replica.placement import validate_lowered_ids
from hyper_multicore.modules.mega_moe.route import _summarize_host_route


def _placement():
    """Use a two-rank placement without initializing native resources."""
    placement = object.__new__(HostBF16Placement)
    placement.pool = None
    placement.route_spec = SimpleNamespace(
        rank_id=0, ep_size=2, ep_group=None, hidden_size=128, dispatch_mode="push",
        num_experts=4, local_experts=2, top_k=1, batch_experts=False,
        dynamic_tokens=True, auto_tokens=True, max_local_num_tokens=1024,
    )
    placement.receive_percent = 100
    placement.replica_slots_per_rank = 2
    return placement


def _request(rows=((6, 2, 0, 0), (6, 2, 0, 0))):
    return PlacementRequest(rows, 16, 16, 0, 128, 256, 24, True, device_route_receive_factor=1.0)


def _call(owner, request, policy, ids):
    return owner._select(request, policy, torch.empty(ids.numel(), 128), ids)  # pylint: disable=protected-access


def test_builtin_reuses_only_geometry_and_releases_it():
    """Source order changes on a hit. Redistributing rows or switching mode requires a fresh upload."""
    owner, policy = _placement(), HotReplicaPlanner()
    ids = torch.tensor([0] * 6 + [1] * 2).reshape(-1, 1)
    request = _request()
    with patch.object(_collective, "exchange", side_effect=AssertionError("redundant vote")):
        first = _call(owner, request, policy, ids)
        second = _call(owner, request, policy, ids.flip(0))
        assert second.placement is first.placement
        assert second.geometry.width == 1
        assert not torch.equal(first.virtual_ids, second.virtual_ids)
        rebuilt = second.geometry.lower(ids.float(), ids.flip(0), None)
        assert torch.equal(rebuilt.virtual_ids, second.virtual_ids)
        assert torch.equal(torch.tensor(policy.plan(request).dispatch_counts), second.placement.counts_by_source)
        changed = torch.tensor([0] * 5 + [1] * 3).reshape(-1, 1)
        third = _call(owner, _request(((5, 3, 0, 0), (7, 1, 0, 0))), policy, changed)
        assert third.placement is not second.placement
        fourth = _call(owner, request, policy, ids)
        fifth = _call(owner, replace(request, training=False), policy, ids)
        assert fourth.placement is not fifth.placement
        with torch.inference_mode():
            assert _call(owner, replace(request, training=False), policy, ids).placement is not fifth.placement
        owner.close()
        assert owner._last_geometry is None  # pylint: disable=protected-access


def test_builtin_home_plan_is_cached_and_hard_bounds_hold():
    """Reusing an ordinary decision must not suppress a later mandatory placement."""
    owner, policy = _placement(), HotReplicaPlanner()
    ids = torch.tensor([0] * 6 + [1] * 2).reshape(-1, 1)
    home = replace(_request(((6, 2, 0, 0), (0, 0, 6, 2))), maximum_received=8)
    with patch.object(HotReplicaPlanner, "_execution_plan", return_value=None) as plan:
        assert _call(owner, home, policy, ids) is None
        assert _call(owner, home, policy, ids) is None
        assert plan.call_count == 1
        with pytest.raises(ValueError, match="receive limit"):
            _call(owner, _request(), policy, ids)


def test_subclass_never_skips_quota_checks_or_ep_agreement():
    """Even a subclass that delegates to the built-in planner can change policy between calls."""
    class Custom(HotReplicaPlanner):
        """A caller-owned policy."""

    owner, policy = _placement(), Custom()
    ids = torch.tensor([0] * 6 + [1] * 2).reshape(-1, 1)
    with patch.object(_collective, "exchange", side_effect=lambda value, **_: [value] * 2) as vote:
        for _ in range(2):
            result = _call(owner, _request(), policy, ids)
            validate_lowered_ids(ids, result.virtual_ids, result.geometry.plan, 0)
        with pytest.raises(ValueError, match="rejected input"):
            _call(owner, _request(), policy, ids + 1)
        assert vote.call_count == 3
        vote.return_value = [("a", None), ("b", None)]
        vote.side_effect = None
        with pytest.raises(ValueError, match="differs across EP"):
            _call(owner, _request(), policy, ids)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_supplied_counts_match_current_ids_before_guest_remap(dtype):
    """Reject a stale count vector even when its total still matches the source size."""
    spec, policy = _placement().route_spec, HotReplicaPlanner()
    ids = torch.tensor([[0], [0], [1]])
    counts = torch.tensor([2, 1, 0, 0], dtype=dtype)
    assert torch.equal(_host_counts(ids, counts, spec, 0, policy), counts)
    invalid = _host_counts(ids, counts.flip(0), spec, 0, policy)
    with pytest.raises(RuntimeError, match="actual distinct"):
        _summarize_host_route([[0, 3, 0, *counts.tolist()], [0, 3, 0, *invalid.tolist()]], spec)


def test_ordinary_descriptors_follow_stream_counts_mode_and_validity():
    """Reuse only the same validated table, even when no expert is replicated."""
    owner = _placement()
    spec, cache = owner.route_spec, owner.wire_cache
    payload = torch.tensor([[0, 2, 0, 1, 1, 0, 0], [0, 2, 0, 0, 0, 1, 1]], dtype=torch.int32)
    hidden = torch.empty(2, spec.hidden_size)
    wire = cache.read(payload, spec, 1)
    descriptor = wire.ordinary_metadata(spec, hidden)
    assert cache.read(payload.clone(), spec, 1).ordinary_metadata(spec, hidden) is descriptor
    assert cache.read(payload, spec, 2).ordinary_metadata(spec, hidden) is not descriptor
    with torch.inference_mode():
        inference = cache.read(payload, spec, 2)
        assert inference.ordinary_metadata(spec, hidden).group_list.is_inference()
    assert cache.read(payload, spec, 2) is not inference
    payload[0, 3:5] = torch.tensor([0, 2])
    changed = cache.read(payload, spec, 2)
    assert changed.counts_by_source[0] == (0, 2, 0, 0)
    assert wire.counts_by_source[0] == (1, 1, 0, 0)
    payload[1, 2] = 1
    with pytest.raises(RuntimeError, match="participation"):
        cache.read(payload, spec, 2)
    owner.close()
    assert cache.snapshot is None


def test_host_rejects_device_routing_before_starting_count_exchange():
    """Host and device placements share a call signature but have distinct route capabilities."""
    owner = _placement()
    args = (None, None, None, None, 0, None, HotReplicaPlanner())
    with pytest.raises(ValueError, match="Only device placement"):
        owner.prepare_route(*args, joint_owner=owner)
    with pytest.raises(ValueError, match="Only device placement"):
        owner.prepare_route(*args, receive_bound=0)

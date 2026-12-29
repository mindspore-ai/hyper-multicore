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
"""Per-invocation capacity planning on shape-only CPU groups."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.experimental import bounded_push
from hyper_multicore.modules.mega_moe import bounded


def _spec(indexed=False, percent=125):
    return {
        "precision": "bf16", "device_replica_planner": True, "dispatch_mode": "push",
        "route_mode": "bounded_device", "num_experts": 16, "ordered_replica": False, "indexed_joint": False,
        "shared_intermediate_size": None, "fuse_token_permute": indexed, "fuse_route_metadata": indexed,
        "compute_split": None, "device_route_token_bound": 8192, "top_k": 2, "ep_size": 2, "ep_group": object(),
        "max_receive_rows": 20480, "receive_percent": percent, "replica_slots_per_rank": 4,
        "device_route_receive_factor": percent / 100,
    }


@pytest.fixture(name="cpu_group")
def _cpu_group(monkeypatch):
    """Use the real CPU agreement code, changing only the simulated peer's contribution."""
    group = object()
    monkeypatch.setattr(bounded.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(bounded.dist, "get_process_group_ranks", lambda _: [6, 3])
    return group


@pytest.mark.parametrize("changed", range(9))
def test_shape_policy_disagreement(cpu_group, monkeypatch, changed):
    """Reject a failure or a different policy from any peer before allocation."""
    def _peer(incoming, outgoing, *, group):
        assert group is cpu_group and outgoing.device.type == "cpu"
        assert outgoing.shape == incoming.shape == (20,)
        incoming.copy_(outgoing)
        incoming.view(2, -1)[1, changed] += 1
    monkeypatch.setattr(bounded.dist, "all_to_all_single", _peer)
    with pytest.raises(ValueError, match="Incompatible"):
        bounded._agree_bound(_spec(), 1000, cpu_group)  # pylint: disable=protected-access


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("percent", [125, 150])
def test_scoped_receive_limit(cpu_group, monkeypatch, indexed, percent):
    """One failed dispatch, one small and one full dispatch cannot share a stale bound."""
    def _peer(incoming, outgoing, *, group):
        assert group is cpu_group
        incoming.copy_(outgoing)
    monkeypatch.setattr(bounded.dist, "all_to_all_single", _peer)
    seen = []
    spec = _spec(indexed, percent)

    @contextmanager
    def _prepare(*args, receive_bound):
        seen.append(receive_bound)
        yield (args[0], (), None, None)

    forward = Mock(side_effect=[RuntimeError("failed launch"), "small", "large"])
    expert = SimpleNamespace(_resource_group=SimpleNamespace(specification=spec), _prepare_invocation=_prepare,
                             _backend=SimpleNamespace(forward=forward))

    def _call(tokens):
        ids = torch.empty((tokens, 2), dtype=torch.int32)
        return bounded_push(expert, ids, ids, ids, expert_weights=(), shape_group=cpu_group)
    with pytest.raises(RuntimeError, match="failed launch"):
        _call(2048)
    assert _call(1) == "small"
    assert _call(8192) == "large"
    assert seen == [6144, 2048, 20480]
    assert "receive_bound" not in spec
    with pytest.raises(ValueError, match="Incompatible"):
        _call(8193)


@pytest.mark.parametrize("live,reserved,slots,percent,expected", [
    (0, 65536, 4, 125, 0), (45, 45, 3, 128, 45), (45, 50, 4, 125, 50),
    (1601, 16384, 4, 125, 1920), (1601, 16384, 4, 150, 1920),
    (2100, 16384, 4, 150, 2100), (2000, 65536, 2, 150, 2190),
    (2000, 65536, 2, 100, 3189), (200, 65536, 3, 160, 1536),
])
def test_device_repair_limit(live, reserved, slots, percent, expected):
    """Check both K64 slack regimes and clamping to the actual unpadded reservation."""
    assert bounded._repair_rows(live, reserved, slots, percent) == expected  # pylint: disable=protected-access


@pytest.mark.parametrize("indexed", [False, True])
def test_moon_capacity_accounts_for_k64_cuts(indexed):
    """Automatic MoonEP allows rounding above its small-shape threshold."""
    spec = _spec(indexed)
    spec.update(ordered_replica=True, receive_percent=200, device_route_receive_factor=None)
    # pylint: disable=protected-access
    assert bounded._receive_bound(spec, 0) == 2048
    assert bounded._receive_bound(spec, 3070) == 2048
    assert bounded._receive_bound(spec, 3072) == 4096
    assert bounded._receive_bound(spec, 40000) == 20480

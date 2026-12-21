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
"""MoonEP balancing and ordered Top8 reduction on the MegaMoE route."""
# pylint: disable=protected-access
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions, MoonEPPlanner
from hyper_multicore.modules.mega_moe import module
from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_execution
from hyper_multicore.modules.mega_moe.hot_replica.config import _placement_options
from tests.common.native_sources import native_source


def _module(monkeypatch, planner, top_k=8, before=True, factor=None, bound=4096, dispatch="push", home=6):
    monkeypatch.setattr(module, "_resolve_ep_size", lambda _: 8)
    return MegaMoeExperts(
        hidden_size=5120, intermediate_size=1792, num_experts=8 * home, top_k=top_k, precision="mxfp8",
        ep_group=object(),
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=before, partial_weight_grad_dtype="float32"),
        tuning_options=MegaMoeTuningOptions(
            expert_placement=planner, dispatch_mode=dispatch, device_route_receive_factor=factor,
            device_route_token_bound=bound, route_mode="exact" if bound is None else "bounded_device"))


def test_moon_policy_identity_and_full_slot_budget(monkeypatch):
    """A common budget does not imply a common physical route."""
    native = _module(monkeypatch, MoonEPPlanner(), factor=2.0)
    hot = _module(monkeypatch, HotReplicaPlanner(replica_slots_per_rank=6), factor=2.0)
    spec = native._resource_group.specification
    assert spec["replica_slots_per_rank"] == 6
    assert spec["max_receive_rows"] == 65536
    assert spec["planner_key"] != hot._resource_group.specification["planner_key"]
    with pytest.raises(ValueError, match="preweighting"):
        _module(monkeypatch, MoonEPPlanner(), before=False)
    with pytest.raises(ValueError, match="device_route_receive_factor"):
        _module(monkeypatch, MoonEPPlanner(), factor=1.0, bound=None)
    with pytest.raises(ValueError, match="Top-K"):
        _module(monkeypatch, MoonEPPlanner(), top_k=513, home=80)


@pytest.mark.parametrize("top_k", [1, 2, 3, 6, 7, 9, 16])
def test_ordered_choices(monkeypatch, top_k):
    """Keep slot order when the router arity changes."""
    layer = _module(monkeypatch, MoonEPPlanner(), top_k=top_k)
    assert layer.top_k == top_k
    layer.close()


@pytest.mark.parametrize("dispatch", ["push", "pull"])
@pytest.mark.parametrize("bound,home,factor,rows", [
    (None, 6, None, None), (143, 6, None, 1144), (144, 6, None, 1914),
    (4096, 6, None, 33530), (4096, 8, None, 33784),
    (4096, 6, 1.0, 32768), (4096, 6, 1.05, 34407), (127, 8, 1.125, 1143),
])
def test_moon_workspace_is_independent_of_live_policy(monkeypatch, dispatch, bound, home, factor, rows):
    """The explicit ceiling must not spread or shrink the live MoonEP quotas."""
    layer = _module(monkeypatch, MoonEPPlanner(), factor=factor, bound=bound, dispatch=dispatch, home=home)
    try:
        spec = layer._resource_group.specification
        assert spec["max_receive_rows"] == rows
        assert spec["device_route_receive_factor"] == factor
        assert spec["receive_percent"] == 200
        assert spec["replica_slots_per_rank"] == home
    finally:
        layer.close()


@pytest.mark.parametrize("factor", [True, 0.99, float("inf"), float("nan"), 1e308, 65536])
def test_moon_rejects_invalid_reservation(monkeypatch, factor):
    with pytest.raises(ValueError, match="device_route_receive_factor|INT32"):
        _module(monkeypatch, MoonEPPlanner(), factor=factor)


def test_hot_order_preserves_limits_and_changes_collective_key(monkeypatch):
    """Ranks agree on transfer order before sharing a device route."""
    hot = HotReplicaPlanner()
    stable = HotReplicaPlanner(preserve_token_order=True)
    assert not hot.preserve_token_order and stable.preserve_token_order
    a, b = (_module(monkeypatch, policy, factor=2.0)._resource_group.specification for policy in (hot, stable))
    assert a["planner_key"] != b["planner_key"]
    assert a["replica_slots_per_rank"] == b["replica_slots_per_rank"]
    assert a["max_receive_rows"] == b["max_receive_rows"]
    with pytest.raises(TypeError, match="preserve_token_order"):
        HotReplicaPlanner(preserve_token_order=1)
    bf16 = _placement_options(stable, "shared", "bf16", 8, 48)
    assert bf16["planner_key"] == b["planner_key"]


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("bound", [None, 512])
@pytest.mark.parametrize("planner", [HotReplicaPlanner(preserve_token_order=True), MoonEPPlanner()])
def test_bf16_device_planners(monkeypatch, mode, bound, planner):
    """Both policies preserve the same physical order for exact and bounded BF16 routing."""
    monkeypatch.setattr(module, "_resolve_ep_size", lambda _: 4)
    tuning = MegaMoeTuningOptions(expert_placement=planner, dispatch_mode=mode,
                                 device_route_token_bound=bound,
                                 route_mode="exact" if bound is None else "bounded_device")
    expert = MegaMoeExperts(
        hidden_size=512, intermediate_size=256, num_experts=32, top_k=8, tuning_options=tuning,
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
    )
    try:
        spec = expert._resource_group.specification
        assert spec["device_replica_planner"] and spec["dispatch_mode"] == mode
        assert not spec["indexed_moonep"]
        assert spec["replica_slots_per_rank"] == (8 if isinstance(planner, MoonEPPlanner) else 5)
    finally:
        expert.close()


def test_device_policy_on_host(tmp_path):
    """Run the same allocation code against tie, alignment and reachability cases."""
    base = Path("hyper_multicore/ops/common/mega_moe")
    for rel in ("contracts/moe_inline.h", "contracts/mx_row_wave.h", "guest_bands.h",
                "replica_capacity.h", "replica_balance.h", "moon_ep_plan.h"):
        dest = tmp_path / base.name / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(native_source(base / rel, tmp_path).read_bytes())
    binary = tmp_path / "placement"
    subprocess.run(["g++", "-std=c++17", "-I", str(tmp_path),
                    str(Path(__file__).with_name("moon_plan_test.cpp")), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_ordered_reduction_never_falls_back_to_pairwise(monkeypatch):
    """Forward output and backward dX share the same reduction selector."""
    ops = replica_execution.multicore_ops
    ordered, paired = Mock(), Mock()
    monkeypatch.setattr(ops, "mx_top8_ordered_sum", ordered)
    monkeypatch.setattr(ops, "mx_top8_rows", paired)
    spec = SimpleNamespace(architecture=3510, hidden_size=64, top_k=8)
    rows, mapping = torch.empty((8, 64), dtype=torch.bfloat16), torch.arange(8, dtype=torch.int32)
    assert replica_execution._reduce_topk(spec, rows, mapping) is ordered.return_value
    ordered.assert_called_once_with(rows, mapping)
    paired.assert_not_called()
    fallback = Mock()
    monkeypatch.setattr(ops, "moe_token_permute_grad", fallback)
    spec.top_k = 6
    assert replica_execution._reduce_topk(spec, rows[:6], mapping[:6]) is fallback.return_value
    ordered.assert_called_once()
    strict = Mock()
    monkeypatch.setattr(ops, "ordered_route_sum", strict)
    assert replica_execution._reduce_topk(spec, rows, mapping, ordered_reduction=True) is strict.return_value
    strict.assert_called_once_with(rows, mapping, 6)
    spec.top_k = 8
    strict.side_effect = RuntimeError("invalid mapping")
    with pytest.raises(RuntimeError, match="invalid mapping"):
        replica_execution._reduce_topk(spec, rows, mapping.long(), ordered_reduction=True)
    fallback.assert_called_once()

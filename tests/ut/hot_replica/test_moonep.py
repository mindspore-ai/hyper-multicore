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
    with pytest.raises(ValueError, match="Top8"):
        _module(monkeypatch, MoonEPPlanner(), top_k=6)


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
    with pytest.raises(ValueError, match="MXFP8"):
        module._placement_options(stable, None, "bf16", 8, 48)


def test_device_policy_on_host(tmp_path):
    """Run the same allocation code against tie, alignment and reachability cases."""
    base = Path("hyper_multicore/ops/common/mega_moe")
    for rel in ("contracts/moe_inline.h", "contracts/mx_row_wave.h", "guest_bands.h",
                "replica_capacity.h", "moon_ep_plan.h", "moon_device_plan.h"):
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
    spec.top_k = 8
    ordered.side_effect = RuntimeError("invalid mapping")
    with pytest.raises(RuntimeError, match="invalid mapping"):
        replica_execution._reduce_topk(spec, rows, mapping.long(), strict_top8=True)
    fallback.assert_called_once()


@pytest.mark.parametrize("k", [2, 4, 6, 8, 12])
def test_independent_k64_planner(monkeypatch, k):
    """The public route reuses topology and never selects the ordered Top8 ABI."""
    from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route

    monkeypatch.setattr(mx_fixed_route, "device_ub_bytes", lambda _: 192 * 1024)
    wire = torch.zeros(8, 35, dtype=torch.int32)
    copies = torch.full((8, 2), -1, dtype=torch.int32)
    prepare = Mock(return_value=(wire, copies, None, None))
    monkeypatch.setattr(mx_fixed_route.multicore_ops, "capacity_replica_route", prepare)
    plan = HotReplicaPlanner(replica_slots_per_rank=2).bind_device(
        ep_size=8, num_experts=16, top_k=k, hidden_size=5120, token_bound=4096,
        receive_factor=1.3, device="cpu")
    counts = torch.full((8, 16), k, dtype=torch.int32)
    placement = plan.plan(counts, 3)
    assert placement.copies_by_rank is copies and placement.dispatch_counts.shape == (8, 32)
    args, kwargs = prepare.call_args
    assert torch.equal(args[0][:, 3:], counts) and args[0][:, 1].tolist() == [16] * 8
    assert args[3:] == (3, 192 * 1024, (4096 * k * 130 + 99) // 100, 4096, k, 5120, 130, 2, False)
    assert not kwargs["moon"]
    with pytest.raises(ValueError, match="INT32"):
        plan.plan(counts.long(), 3)
    with pytest.raises(ValueError, match="rank"):
        plan.plan(counts, 8)


@pytest.mark.parametrize("k", [1, 2, 6, 8])
def test_external_moon_status(monkeypatch, k):
    """An unsuccessful search must remain observable without a launch of route metadata."""
    from hyper_multicore.experimental import MoonEPDevicePlanner
    from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route

    monkeypatch.setattr(mx_fixed_route, "device_ub_bytes", lambda _: 192 * 1024)
    wire = torch.zeros(8, 35, dtype=torch.int32)
    copies = torch.full((8, 2), -1, dtype=torch.int32)
    submit = Mock(return_value=(wire, copies))
    monkeypatch.setattr(mx_fixed_route.multicore_ops, "moonep_device_plan", submit)
    planner = MoonEPDevicePlanner(2).bind_device(
        ep_size=8, num_experts=16, top_k=k, hidden_size=5120, token_bound=4096,
        receive_factor=1.3, device="cpu", rank_nodes=(42,) * 4 + (97,) * 4)
    assert planner.requires_status_check(64)
    assert not planner.requires_status_check(4096 * k)
    result = planner.plan(torch.zeros((8, 16), dtype=torch.int32), 3)
    assert result.status.item() == 0 and result.rank_loads.tolist() == [0] * 8
    copies[0, 0] = -2
    assert result.status.item() == 1
    assert submit.call_args.args[-4:] == (k, 5120, 130, 2)


@pytest.mark.parametrize("peers,home,k", [(2, 3, 1), (4, 2, 3), (8, 2, 6)])
def test_moon_vote_packet(monkeypatch, peers, home, k):
    """Uneven sources must produce exactly the legacy native input, including empty ranks."""
    from hyper_multicore.experimental import MoonEPDevicePlanner
    from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route

    monkeypatch.setattr(mx_fixed_route, "device_ub_bytes", lambda _: 192 * 1024)
    submit = Mock(return_value=(torch.zeros(peers, 3 + 2 * peers * home), torch.full((peers, home), -1)))
    monkeypatch.setattr(mx_fixed_route.multicore_ops, "moonep_device_plan", submit)
    planner = MoonEPDevicePlanner(home).bind_device(
        ep_size=peers, num_experts=peers * home, top_k=k, hidden_size=4096,
        token_bound=1024, receive_factor=1.2, device="cpu")
    vote = torch.zeros(peers, 3 + peers * home, dtype=torch.int32)
    vote[:, 1] = torch.arange(peers) * 17
    vote[:, 3:3+k] = vote[:, 1:2]
    planner.plan(vote[:, 3:], 0)
    reference = submit.call_args.args[0]
    _, valid = planner.plan_vote(vote, 0)
    assert valid and torch.equal(submit.call_args.args[0], reference)
    for col, value in ((1, -1), (1, 1025), (3, 1)):
        bad = vote.clone()
        bad[0, col] = value
        _, valid = planner.plan_vote(bad, 0)
        assert not valid and not submit.call_args.args[0].any()


@pytest.mark.parametrize("costs", [(32, 0, 0), (0, 32, 0), (0, 0, 32), (16, 8, 8)])
def test_moon_exposed_costs(costs):
    """Drop a cheap-to-revert pair, preserving mandatory migration and every source quota."""
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MoonDevicePlacement

    counts = torch.tensor([[48, 16, 36, 28]] * 4, dtype=torch.int32)
    wire = torch.tensor([[32, 0, 16, 16, 32, 0, 28, 4]] * 4, dtype=torch.int32)
    copies = torch.tensor([[-1], [0], [-1], [2]], dtype=torch.int32)
    plan = MoonDevicePlacement(wire, copies)
    result = plan.price_replicas(counts, home=1, percent=125, costs=costs)
    assert result.copies_by_rank.tolist() == [[-1], [0], [-1], [-1]]
    assert result.dispatch_counts.tolist() == [[32, 0, 16, 16, 36, 0, 28, 0]] * 4
    assert result.rank_loads.max() <= 160
    keep = plan.price_replicas(counts, home=1, percent=125, costs=(1, 0, 0))
    assert torch.equal(keep.dispatch_counts, wire)
    local = plan.price_replicas(counts, home=1, percent=150, costs=(64, 32, 32))
    assert torch.equal(local.dispatch_counts[:, ::2], counts)
    assert (local.copies_by_rank == -1).all()
    copies[0, 0] = -2
    failed = plan.price_replicas(counts, home=1, percent=150, costs=(64, 32, 32))
    assert failed.status.item() == 1


def _readiness(monkeypatch, peers, factor=1.3, costs=(0, 0, 0), overlap=0, **kwargs):
    from hyper_multicore.experimental import MoonEPReadinessPlanner
    from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route

    monkeypatch.setattr(mx_fixed_route, "device_ub_bytes", lambda _: 192 * 1024)
    return MoonEPReadinessPlanner(1, costs, overlap).bind_device(
        ep_size=peers, num_experts=peers, top_k=1, hidden_size=1024,
        token_bound=2048, receive_factor=factor, device="cpu", **kwargs)


def test_readiness_depends_on_source_links_and_exposed_gradient(monkeypatch):
    """Equal compute queues can have different last Dispatch and Combine times."""
    tables = torch.zeros(2, 3, 3, 2, dtype=torch.int32)
    tables[0, :, 0, 0] = torch.tensor([0, 64, 64])
    tables[1, :, 0, 0] = torch.tensor([0, 128, 0])
    degree = torch.ones(2, 3, dtype=torch.long)
    full = _readiness(monkeypatch, 3, costs=(0, 0, 32)).score(tables, degree)
    hidden = _readiness(monkeypatch, 3, costs=(0, 0, 32), overlap=64).score(tables, degree)
    assert full[0] < full[1]
    assert (full - hidden).tolist() == [32, 32]


def test_readiness_moves_whole_intervals_and_preserves_failure(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MoonDevicePlacement

    policy = _readiness(monkeypatch, 4, factor=1.5)
    ids = torch.tensor([[-1], [-1], [0], [1]], dtype=torch.int32)
    table = torch.tensor([[256, 0, 256, 0, 192, 192, 64, 64]] * 4, dtype=torch.int32)
    counts = torch.tensor([[448, 320, 192, 64]] * 4, dtype=torch.int32)
    result = policy.select(counts, MoonDevicePlacement(table, ids))
    assert result.copies_by_rank.tolist() == [[-1], [-1], [1], [0]]
    assert result.dispatch_counts.tolist() == [[256, 0, 256, 0, 192, 64, 64, 192]] * 4
    assert result.rank_loads.max() <= 1536
    ids[0, 0] = -2
    assert policy.select(counts, MoonDevicePlacement(table, ids)).status.item() == 1


def test_topology_permutation_cannot_override_faster_schedule(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MoonDevicePlacement

    policy = _readiness(monkeypatch, 4, factor=1.5, rank_nodes=(0, 0, 1, 1))
    ids = torch.tensor([[-1], [-1], [1], [0]], dtype=torch.int32)
    table = torch.tensor([[256, 0, 256, 0, 192, 64, 64, 192]] * 4, dtype=torch.int32)
    counts = torch.tensor([[448, 320, 192, 64]] * 4, dtype=torch.int32)
    policy.link_candidate = lambda slots, wire: (slots[[0, 1, 3, 2]], wire[:, [0, 1, 2, 3, 4, 7, 6, 5]])
    result = policy.select(counts, MoonDevicePlacement(table, ids))
    assert torch.equal(result.dispatch_counts, table)
    assert torch.equal(result.copies_by_rank, ids)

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
"""Exercise the placement and resource cleanup without starting a device runtime."""

from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hyper_multicore.experimental import ExpertPlacement
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank, resources as replica_resources
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ExpertWeightBinding, ReplicaExecutionMode
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import PlacementResources
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint
from hyper_multicore.modules.mega_moe import invocation, resources as resource_module, route
from hyper_multicore.modules.mega_moe.hot_replica import device_route, mx_adapter
from hyper_multicore.modules.mega_moe.heap_manager import _HeapCapacityError
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


# These regressions drive the private placement agreement and allocation boundaries.
# pylint: disable=protected-access


def test_retry_free_skips_an_already_released_symmetric_allocation(monkeypatch):
    pool = SimpleNamespace(weights=("first", "second"), pipeline=None)
    free = Mock(side_effect=[None, RuntimeError("busy"), None])
    monkeypatch.setattr("hyper_multicore.shmem.free", free)
    with pytest.raises(RuntimeError, match="busy"):
        bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert pool.weights == ("second",)
    bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert [c.args for c in free.call_args_list] == [("first",), ("second",), ("second",)]
    assert not pool.weights


def _exercise_quota_agreement(rank, rendezvous):
    """Exercise quota and error consensus in both ranks of the Gloo group."""
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        spec = SimpleNamespace(rank_id=rank, ep_size=2, ep_group=dist.group.WORLD, local_experts=1,
                               architecture=2201, num_experts=2, num_cube_cores=24, batch_experts=False,
                               hidden_size=64, intermediate_size=32, expert_weight_layout="EOI",
                               transport_engine="mte", dispatch_mode="push", partial_weight_grad_dtype="native",
                               apply_probs_before_fc2=True)
        resources = PlacementResources(SimpleNamespace(spec=spec, workspace=SimpleNamespace(capacity_floor=384)),
                                       {}, False)
        ids = torch.tensor([[0, 1]], dtype=torch.int32)
        hidden = torch.zeros((1, 64), dtype=torch.bfloat16)
        wire = torch.tensor([[0, 2, 1, 1, 1]] * 2, dtype=torch.int32)
        with ReplayCheckpoint(lambda: 1).scope(False), patch.object(resources, "_select_custom", return_value=None) as select:
            resources.select(hidden, ids, wire, route._RouteSummary(2, 128, 2), [2, 2], None, 0, planner=Mock())
        request = select.call_args.args[1]
        assert request.training and request.checkpointing and request.ordinary_receive_capacity == 384
        good = ExpertPlacement(((1,), (0,)), ((1, 1, 0, 0), (0, 0, 1, 1)))
        mismatched = replace(good, dispatch_counts=tuple(reversed(good.dispatch_counts)))
        wrong_expert = replace(good, dispatch_counts=((2, 0, 0, 0), (0, 0, 1, 1)))
        cases = (
            (mismatched, "differs across EP ranks"),
            (None, "differs across EP ranks"),
            (RuntimeError("planner failed"), "rank=1.*planner failed"),
            (wrong_expert, "rank=1.*conserve every source/logical-expert count"),
        )
        planner = Mock()
        for rejected, match in cases:
            planner.plan.return_value = good if rank == 0 else rejected
            planner.plan.side_effect = rejected if rank == 1 and isinstance(rejected, Exception) else None
            with pytest.raises(ValueError, match=match):
                resources._select_custom(planner, request, hidden, ids, None, None, mandatory=False)
            assert resources.pool is None

        lower = replica_resources._Geometry.lower

        def _wrong_position(geometry, *args):
            result = lower(geometry, *args)
            return replace(result, virtual_ids=result.virtual_ids.flip(-1)) if rank == 0 else result

        planner.plan.return_value = good
        with (
            patch.object(replica_resources._Geometry, "lower", _wrong_position),
            pytest.raises(ValueError, match="rank=0.*logical expert at a source Top-K position"),
        ):
            resources._select_custom(planner, request, hidden, ids, None, None, mandatory=False)
        result = resources._select_custom(planner, request, hidden, ids, None, None, mandatory=False)
        assert result.virtual_ids.tolist() == ([[0, 1]] if rank == 0 else [[3, 2]])
        assert result.counts_by_source.tolist() == [[1, 1, 0, 0], [0, 0, 1, 1]]
        assert result.copies.tolist() == [[1], [0]]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU/Gloo")
def test_custom_planner_converges_quota_and_token_errors(tmp_path):
    """Reject asymmetric dispatch and wrong token identities before binding a bank."""
    mp.start_processes(_exercise_quota_agreement, args=((tmp_path / "rendezvous").as_uri(),),
                       nprocs=2, start_method="fork")


@pytest.mark.parametrize("mandatory", [False, True])
def test_existing_bank_growth_respects_hard_receive_limit(mandatory):
    """A failed placed growth may retry the original route only when allowed."""
    hidden = torch.empty((1, 4))
    ids = torch.zeros((1, 1), dtype=torch.int32)
    spec = SimpleNamespace(dispatch_mode="push", auto_tokens=True, route_mode="exact", fuse_route_metadata=False)
    binding = SimpleNamespace(placement=SimpleNamespace(receive_capacity=4), mandatory=mandatory)
    prepare = Mock(side_effect=[_HeapCapacityError("fixed heap"), None])
    original = route._RouteSummary(2, 128, 2)
    home = SimpleNamespace(tensor_dump=False, weight_binding=None)
    owner = SimpleNamespace(
        spec=spec, workspace=object(), prepare_auto_workspace=prepare,
        placement=SimpleNamespace(select=Mock(return_value=binding), wire_cache=None,
                                  statistics={"heap_rejections": 0, "placements": 0}),
    )

    def _exchanged(*_args, **options):
        return route._prepare_placed_route(
            hidden, ids, spec, None, None, None, None, None, None,
            options["prepare_workspace"], options["select_placement"],
        )

    with (
        patch.object(invocation, "prepare_topk_route", side_effect=_exchanged),
        patch.object(route, "_read_cached_route", return_value=(original, None, None)),
        patch.object(route, "_materialize_route_permutation", return_value=(hidden, ids)),
        patch.object(route, "_finalize_dynamic_route", return_value=home) as finalize,
    ):
        call = invocation.prepare_expert_invocation(hidden, ids, hidden, None, (hidden, hidden), owner, planner=Mock())
        if mandatory:
            with pytest.raises(_HeapCapacityError, match="fixed heap"), call:
                pytest.fail("required placement exceeded the heap")
            prepare.assert_called_once_with(128, 4)
            finalize.assert_not_called()
        else:
            with call as prepared:
                assert prepared is home
            assert [entry.args for entry in prepare.call_args_list] == [(128, 4), (128, 2)]
    assert owner.placement.statistics == {"heap_rejections": 1, "placements": 0}


@pytest.mark.parametrize("placement_wire", [False, True])
def test_mismatched_dump_mode_rejects_cached_counts_before_placement(placement_wire):
    """Both route readers revalidate control flags even when counts repeat."""
    spec = MegaMoeSpec(128, 8, 4, 4, 1, 1.25, 256, 2, None, 0, 24)
    spec = replace(spec, auto_tokens=True)
    workspace = SimpleNamespace()
    hidden, ids = torch.empty(2, 8), torch.zeros(2, 1, dtype=torch.int32)
    gathered = torch.tensor([[0, 2, 1, 2, 0, 0, 0], [0, 2, 1, 0, 0, 0, 2]])
    cache = route.PlacementWireCache() if placement_wire else None
    if cache is not None:
        initial = cache.read(gathered, spec, None)
        assert cache.read(gathered, spec, None) is initial
        gathered[0, 3], gathered[0, 4] = 0, 2
        latest = cache.read(gathered, spec, None)
        assert latest is not initial and initial.wire[0, 3] == 2
    else:
        summary = route._summarize_host_route(gathered.tolist(), spec)
        route._cache_host_route(workspace, spec, gathered.tolist(), summary, None, hidden.device)
    gathered[1, 2] |= route._TENSOR_DUMP_MASK
    prepare, select = Mock(), Mock()
    with pytest.raises(RuntimeError, match="Tensor Dump mode differs across EP ranks"):
        route._prepare_placed_route(
            hidden, ids, spec, workspace, None, gathered[0, 3:], gathered, None,
            None, prepare, select, placement_wire_cache=cache,
        )
    prepare.assert_not_called()
    select.assert_not_called()
    if cache is not None:
        assert cache.snapshot is latest


@pytest.mark.parametrize("mode", [ReplicaExecutionMode.STAGED, ReplicaExecutionMode.BF16_BAND])
@pytest.mark.parametrize("replay", [False, True])
def test_active_replica_dump_is_rejected_before_forward(mode, replay):
    """Reject both protocols without launching or mutating the binding, including on replay."""
    pool = Mock()
    snapshot = object()
    binding = ExpertWeightBinding(pool, Mock(), "EOI", snapshot=snapshot, execution_mode=mode)
    hidden, ids = torch.empty(2, 8), torch.zeros(2, 1, dtype=torch.int32)
    prepared = route.PreparedTopKRoute(hidden, ids, ids, Mock(), weight_binding=binding, tensor_dump=True)
    record = SimpleNamespace(route=replace(prepared, tensor_dump=False), allow_activation=True) if replay else None
    workspace = Mock()
    placement = SimpleNamespace(statistics={"placements": 0, "route_replays": 0})
    resources = SimpleNamespace(spec=SimpleNamespace(dispatch_mode="pull", auto_tokens=False,
                                                     fuse_route_metadata=False),
                                workspace=workspace, placement=placement)
    launch = Mock()
    with (
        patch.object(invocation, "is_tensor_dump_active", return_value=True),
        patch.object(invocation, "route_record", return_value=(record, replay)),
        patch.object(invocation, "agree_replay", return_value=True),
        patch.object(invocation, "prepare_topk_route", return_value=prepared),
        pytest.raises(RuntimeError, match="Active HotReplica does not support Tensor Dump"),
    ):
        with invocation.prepare_expert_invocation(hidden, ids, hidden, None, (hidden, hidden), resources):
            launch()
    launch.assert_not_called()
    pool.claim.assert_not_called()
    assert binding.mode is mode and binding.snapshot is snapshot
    assert placement.statistics["placements"] == 0
    if replay:
        assert record.allow_activation and record.route.weight_binding is binding
        workspace.claim.assert_not_called()
        workspace.release.assert_not_called()
    else:
        workspace.claim.assert_called_once()
        workspace.release.assert_called_once()


def test_root_serializes_copy_lanes_before_another_bank_submits(monkeypatch):
    """A second bank waits for the first bank's auxiliary streams before its release."""
    root, current = Mock(), Mock()
    first, second = (Mock(root=root, access=nullcontext), Mock(root=root, access=nullcontext))
    copy_done, root_done = Mock(), Mock()
    npu = SimpleNamespace(current_stream=Mock(return_value=current), Event=Mock(return_value=root_done))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    with bank._ordered_transfers(first, SimpleNamespace(transfers=(copy_done,))):
        pass
    with bank._ordered_transfers(second):
        assert [call.args[0] for call in current.wait_event.call_args_list] == [root_done, copy_done]


@pytest.mark.parametrize("bands", [False, True])
@pytest.mark.parametrize("supply_counts", (False, True))
@pytest.mark.parametrize("shared_votes", range(4))
def test_mx_bounded_route_keeps_logical_counts_and_workspace_contract(monkeypatch, bands, supply_counts, shared_votes):
    """Exercise real resource signatures and result construction, with a padded token bound."""
    parent = create_autospec(resource_module._MegaMoeExecutionResources, instance=True)
    parent.spec = SimpleNamespace(ep_size=2, rank_id=1, local_num_tokens=128, max_local_num_tokens=64,
                                  hidden_size=64, fuse_token_permute=False, max_receive_rows=512,
                                  route_mode="bounded_device", device_route_token_bound=64,
                                  dispatch_mode="push", num_experts=4, auto_tokens=True, dynamic_tokens=True)
    parent.workspace = Mock()
    parent.route_spec.return_value = SimpleNamespace(receive_capacity=512, local_num_tokens=128)
    adapter = mx_adapter.MXPlacementResources(parent, replica_slots_per_rank=1, dedicated_bank=False,
                                              receive_percent=200, rank_nodes=None, mte_edges=None)
    adapter.pool = Mock()
    wire = torch.arange(18, dtype=torch.int32).view(2, 9)
    copies = torch.tensor([[-1], [1]], dtype=torch.int32)
    planner = adapter._device_route = Mock(width=3)
    planner.prepare.return_value = (wire, copies, None, None)
    meta = Mock(group_list=torch.zeros(3), combine_size=torch.arange(8 if bands else 6))
    meta.with_active_experts.return_value = meta
    hidden = torch.empty(32, 64)
    ids = torch.arange(4, dtype=torch.int32).reshape(2, 2).repeat(16, 1)
    counts = torch.full((4,), 16, dtype=torch.int32)
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    monkeypatch.setattr(adapter, "_home_prefix", lambda spec: bands)
    monkeypatch.setattr(adapter, "_permute_input", Mock(return_value=(hidden, ids)))
    monkeypatch.setattr(device_route, "_start_dynamic_gather", Mock(return_value=(wire, None)))
    monkeypatch.setattr(device_route, "_unpack_route_offsets", Mock(return_value=meta))

    payload = Mock(wraps=device_route._dynamic_route_payload)
    monkeypatch.setattr(device_route, "_dynamic_route_payload", payload)
    callbacks = 3 << 17
    mask = (shared_votes << 12) | callbacks
    prepared = adapter.prepare_route(hidden, ids, ids.float(), counts if supply_counts else None, mask,
                                     parent.prepare_auto_workspace)
    expected_mask = callbacks | (shared_votes << 19) | (1 << 8) | (device_route.HOME_PREFIX if bands else 0)
    assert payload.call_args.args[4] == expected_mask
    assert torch.equal(prepared.tokens_per_expert, counts)
    parent.prepare_auto_workspace.assert_called_once_with(128, 512)
    assert prepared.metadata is meta and prepared.maximum_received_slots == 512
    assert prepared.weight_binding.placement.copies is copies
    expected = wire[:, 6:] if bands else meta.combine_size.view(2, 3)
    assert torch.equal(prepared.received_counts, expected)

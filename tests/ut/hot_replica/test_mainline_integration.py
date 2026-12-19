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
"""Regression coverage for single-backend placement and original-route fallback."""

# These integration tests inspect private route metadata and collective state.
# pylint: disable=protected-access

from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import invocation, module, route, resources as resource_module
from hyper_multicore.modules.mega_moe.hot_replica import checkpoint as replay
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank, native
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import resources as placement_module
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ReplicaExecutionMode
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import ExpertWeightBinding, PlacementResources
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
@pytest.mark.parametrize(("precision", "mode", "planner", "ranks", "error", "message"), [
    ("bf16", "push", True, 2, TypeError, "expert_placement"),
    ("bf16", "push", HotReplicaPlanner(), 1, ValueError, "EP group"),
    ("mxfp8", "push", HotReplicaPlanner(), 2, ValueError, "float32"),
    ("mxfp8", "pull", HotReplicaPlanner(), 2, ValueError, "float32"),
])
def test_unsupported_configuration_fails_before_binding(precision, mode, planner, ranks, error, message):
    """Reject unsupported placement options before device resource binding."""
    with patch.object(module, "_resolve_ep_size", return_value=ranks), pytest.raises(error, match=message):
        MegaMoeExperts(
            hidden_size=128, intermediate_size=128, num_experts=4, top_k=2, precision=precision,
            tuning_options=MegaMoeTuningOptions(dispatch_mode=mode, expert_placement=planner),
        )


@pytest.mark.parametrize("mode", [None, "push", "pull"])
def test_bf16_transports_accept_the_same_placement_limits(mode):
    """Both transports bind explicit topology, receive and guest-slot settings."""
    with patch.object(module, "_resolve_ep_size", return_value=2):
        planner = HotReplicaPlanner(replica_slots_per_rank=7, cross_node_cost=1.5)
        expert = MegaMoeExperts(
            hidden_size=128, intermediate_size=128, num_experts=16, top_k=2,
            tuning_options=MegaMoeTuningOptions(dispatch_mode=mode, expert_placement=planner,
                                                device_route_receive_factor=1.02),
        )
    try:
        spec = expert._resource_group.specification  # pylint: disable=protected-access
        assert spec["dispatch_mode"] == (mode or "push") and spec["hot_replica"]
        limits = spec["replica_slots_per_rank"], spec["receive_percent"], spec["cross_node_cost"]
        owner = SimpleNamespace(spec=MegaMoeSpec(128, 128, 128, 16, 2, None, 256, 2, None, 0, 24))
        owner.placement = PlacementResources(owner, spec, False)
        assert resource_module._MegaMoeExecutionResources.lifecycle_signature(owner)[1] == (False, *limits)
        assert limits == (7, 102, 1.5)
    finally:
        expert.close()


def test_host_auto_and_explicit_balance_require_separate_resources():
    """An explicit factor of one imposes a hard limit even when the planner is shared."""
    planner = HotReplicaPlanner()
    shape = {"hidden_size": 128, "intermediate_size": 128, "num_experts": 16, "top_k": 2}
    with patch.object(module, "_resolve_ep_size", return_value=2):
        auto = MegaMoeExperts(**shape, tuning_options=MegaMoeTuningOptions(expert_placement=planner))
        fixed = MegaMoeExperts(**shape, tuning_options=MegaMoeTuningOptions(
            expert_placement=planner, device_route_receive_factor=1.0))
    try:
        with pytest.raises(ValueError, match="identical configuration"):
            MegaMoeExperts.share_execution_resources([auto, fixed])
    finally:
        auto.close()
        fixed.close()


@pytest.mark.parametrize("runtime_rows", [False, True])
@pytest.mark.parametrize("manifest_capabilities", [False, True])
def test_a3_bf16_pull_requires_runtime_row_get(tmp_path, runtime_rows, manifest_capabilities):
    """Check capability agreement against both legacy and current ascend910_93 wheels."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    artifacts = {"soc": "ascend910_93", "bridge": "bridge.so", "kernels": "kernels.so"}
    (tmp_path / artifacts["bridge"]).touch()
    (tmp_path / artifacts["kernels"]).touch()
    build_info = {"a3_replica_bf16_partials": True}
    if runtime_rows:
        build_info["a3_bf16_pull_runtime_rows"] = True
    selected = {"root": tmp_path, "variant": {"hot_replica": artifacts}, "build_info": build_info}
    architecture = {"npu_arch": 2201, "shmem_root": "shmem/lib/arch22"}
    if manifest_capabilities:
        architecture["capabilities"] = {"bf16_replica_partials": True, "bf16_pull_runtime_rows": runtime_rows}
        build_info.clear()
    selected["manifest"] = {"architectures": {"arch22": architecture}}
    native._selection.cache_clear()
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=2201),
        patch.object(torch.npu, "get_device_name", return_value="Ascend910_9391"),
        patch.object(native, "validate_native_compatibility", return_value=selected),
        patch.object(resource_module._collective, "exchange", side_effect=lambda value, **_: [value, value]),
    ):
        assert resource_module.require_capability(tensor, None) == (True, (0, 0))
        expected = nullcontext() if runtime_rows else pytest.raises(RuntimeError, match="runtime-row GET support")
        with expected:
            assert resource_module.require_capability(tensor, None, dispatch_mode="pull") == (True, (0, 0))
    native._selection.cache_clear()


@pytest.mark.parametrize(("name", "arch", "message"), [
    ("Ascend910B2", 2201, "ascend910_93"),
    ("Ascend950", 3510, "ascend910_93"),
    ("Ascend910_9391", 2201, "no arch22 BF16 HotReplica"),
])
def test_placement_requires_a3_and_the_optional_native_artifacts(name, arch, message):
    """Require both ascend910_93 hardware and a framework adapter that carries HotReplica."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=5), dtype=torch.bfloat16)
    native._selection.cache_clear()
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=arch),
        patch.object(torch.npu, "get_device_name", return_value=name) as device_name,
        patch.object(native, "validate_native_compatibility", return_value={
            "variant": {}, "manifest": {"architectures": {"arch22": {"npu_arch": 2201}}},
        }) as manifest,
        pytest.raises((RuntimeError, ValueError), match=message),
    ):
        resource_module._require_a3(tensor)
    device_name.assert_called_once_with(5)
    assert manifest.called == name.startswith("Ascend910_93")


def test_failed_weight_publication_releases_bank():
    pool = Mock()
    pool.prefetch.side_effect = RuntimeError("launch failed")
    binding = ExpertWeightBinding(pool, SimpleNamespace(copies=object(), borrowed_capacity=1), "EOI")
    with pytest.raises(RuntimeError, match="launch failed"):
        binding.acquire((object(), object()))
    pool.release.assert_called_once()


def test_failed_split_publication_drains_streams_before_bank_release():
    pool = Mock()
    pool.pipeline.begin.side_effect = RuntimeError("peer copy failed")
    binding = ExpertWeightBinding(pool, Mock(), "EIO", execution_mode=ReplicaExecutionMode.FP32_BAND)
    with patch.object(bank, "_ordered_transfers",
               return_value=nullcontext()), pytest.raises(RuntimeError, match="peer copy failed"):
        binding.acquire((object(), object()))
    assert [name for name, _, _ in pool.method_calls][-2:] == ["pipeline.complete", "release"]
    assert pool.pipeline.resident is None


def test_staged_binding_rejects_gradient_return():
    """Staged weights are forward-only and cannot claim a backward lease."""
    pool = Mock()
    binding = ExpertWeightBinding(pool, Mock(), "EOI")
    with pytest.raises(RuntimeError, match="requires a fused dW band protocol"):
        binding.acquire((torch.empty(1),), backward=True)
    pool.claim.assert_not_called()


def test_configuration_mismatch_fails_before_optional_capability_collective():
    """A disagreement on custom planner settings must precede HotReplica collectives."""
    cls = resource_module._MegaMoeExecutionResources
    group = object()
    spec = SimpleNamespace(local_num_tokens=128, ep_size=2, ep_group=group, expert_weight_layout="EIO",
                           architecture=2201)
    specification = {"hot_replica": True, "ep_group": group, "planner_key": ("example", "Skew", 1.5)}
    owner = cls.__new__(cls)
    owner.spec = spec

    def _agree(results, local, **_kwargs):
        """Capture one valid resource report to replay as the other EP rank."""
        results[:] = [local, local]

    with patch.object(resource_module.dist, "all_gather_object", side_effect=_agree) as gather:
        owner._validate_distributed_configuration((specification,))
    remote = gather.call_args.args[1]

    def _disagree(results, local, **_kwargs):
        results[:] = [local, remote]

    with (
        patch.object(resource_module, "bind_mega_moe_spec", return_value=spec),
        patch.object(resource_module.dist, "is_initialized", return_value=True),
        patch.object(resource_module.dist, "all_gather_object", side_effect=_disagree),
        patch.object(resource_module, "require_capability") as gate,
        patch.object(resource_module, "_get_heap_manager") as heap,
        pytest.raises(ValueError, match="configurations differ"),
    ):
        local = dict(specification, planner_key=("example", "Skew", 2.0))
        cls(local, torch.empty(1, 1), expert_weight_layout="EIO", shared=False, active_specifications=(local,))
    gate.assert_not_called()
    heap.assert_not_called()


@pytest.mark.parametrize(("case", "error", "message"), [
    ("reuse", None, ""),
    ("changed_input", None, ""),
    ("changed_version", None, ""),
    ("dump_mismatch", None, ""),
    ("changed_counts", RuntimeError, "original expert layout"),
    ("bad_local_counts", ValueError, "tokens_per_expert"),
    ("bad_peer_weight", ValueError, "expert weights"),
])
def test_checkpoint_vote(monkeypatch, case, error, message):
    """Agree on reuse, or converge rank-local failures without preparing a new layout."""
    monkeypatch.setattr(torch.npu, "current_stream", lambda _device: "stream")
    hidden, probs, ids = torch.ones(1, 4), torch.ones(1, 2), torch.tensor([[0, 1]], dtype=torch.int32)
    counts = torch.ones(2, dtype=torch.int32)
    spec = SimpleNamespace(ep_size=2, ep_group=object(), num_experts=2)
    meta = route.PreparedTopKRoute(hidden, ids, counts, object())
    tape = replay.ReplayCheckpoint(Mock(side_effect=(0, int(case == "changed_version"))))
    owner = object()
    with tape.scope(False):
        record, _ = replay.route_record(owner)
        invocation._record_checkpoint_route(meta, record, counts, ids, 15)
        record.inputs, record.input_versions = (hidden, probs), (0, 0)
        record.activation = object()
    assert record.supplied_counts.data_ptr() != counts.data_ptr()

    def _gather(out, flag, **_kwargs):
        out.copy_(flag.expand_as(out))
        if case == "dump_mismatch":
            out[1] |= route._TENSOR_DUMP_MASK
        if case == "bad_peer_weight":
            out[1] = route._INVALID_WEIGHT_MASK

    monkeypatch.setattr(replay.dist, "all_gather_into_tensor", _gather)
    if case == "changed_input":
        hidden.add_(1)
    if case == "changed_counts":
        counts.add_(1)
    expected = nullcontext() if error is None else pytest.raises(error, match=message)
    with tape.scope(True, non_reentrant=case == "changed_counts"), expected:
        restored, _ = replay.route_record(owner)
        ok = replay.agree_replay(restored, hidden, ids, probs,
                                 counts[:1] if case == "bad_local_counts" else counts, spec, 15)
        assert ok == (case in ("reuse", "changed_input"))
        assert restored.allow_activation == (case == "reuse")


def test_nonreentrant_checkpoint_context_can_replay_a_retained_graph():
    """Reset the replay cursor for each retained backward through the same checkpoint."""
    tape = replay.ReplayCheckpoint(lambda: 0)
    owner = object()
    phases = []

    def layer(value: torch.Tensor) -> torch.Tensor:
        """Record the checkpoint phase before returning the CPU result."""
        record, is_replay = replay.route_record(owner)
        assert record.owner is owner
        phases.append(is_replay)
        return value.square()

    value = torch.tensor([2.0], device="cpu", requires_grad=True)
    # An installed NPU backend can become the checkpoint fallback even for CPU inputs.
    with patch.object(DefaultDeviceType, "get_device_type", return_value="cpu"):
        result = checkpoint(layer, value, use_reentrant=False, context_fn=tape.contexts)
        result.backward(retain_graph=True)
        result.backward()
    torch.testing.assert_close(value.grad, value.new_tensor([8.0]))
    assert phases == [False, True, True] and not replay.is_checkpointing()


@pytest.mark.parametrize("batch_experts", [False, True])
def test_a3_wide_receive_limit_uses_the_same_plan_as_auto(batch_experts):
    """Keep the same geometry across checkpoint phases, nonbinding caps and heap growth."""
    spec = MegaMoeSpec(128, 4096, 1408, 8, 2, 1.25, 384, 2, None, 0, 24,
                       expert_weight_layout="EOI", batch_experts=batch_experts, auto_tokens=True)
    parent = SimpleNamespace(spec=spec, workspace=SimpleNamespace(capacity_floor=384))
    tokens = 12288
    hidden = torch.empty(1, spec.hidden_size, dtype=torch.bfloat16).expand(tokens, -1)
    ids = torch.arange(2, dtype=torch.int32).expand(tokens, -1).contiguous()
    counts = [tokens, tokens, 0, 0, 0, 0, 0, 0]
    wire = torch.tensor([[0, tokens, 13, *counts]]*2, dtype=torch.int32)
    snapshot = route.PlacementWireCache().read(wire, spec, None)

    def _select(percent, checkpointing, mask):
        planner = HotReplicaPlanner()
        options = {"planner_key": (type(planner).__module__, type(planner).__qualname__),
                   "receive_percent": percent}
        resources = PlacementResources(parent, options, False, bf16_partials=True, rank_nodes=(0, 0))
        with (
            patch.object(resources, "bind", side_effect=lambda _, placement, **_kwargs: placement),
            patch.object(placement_module, "is_checkpointing", return_value=checkpointing),
        ):
            placed = resources.select(hidden, ids, wire, snapshot.summary, snapshot.source_rows, None,
                                      mask, planner=planner, snapshot=snapshot)
            geometry = resources.bounded.geometry
            with patch.object(parent.workspace, "capacity_floor", snapshot.summary.maximum):
                grown = resources.select(hidden, ids, wire, snapshot.summary, snapshot.source_rows, None,
                                          mask, planner=planner, snapshot=snapshot)
            assert geometry is not None and resources.bounded.geometry is geometry
            torch.testing.assert_close(grown.virtual_ids, placed.virtual_ids)
            return placed
    auto = _select(None, False, 13)
    assert auto is not None
    for percent, checkpointing, mask in ((None, True, 0), (200, False, 13), (200, True, 0)):
        placed = _select(percent, checkpointing, mask)
        assert placed is not None
        assert (placed.receive_capacity, placed.borrowed_capacity) == (auto.receive_capacity, auto.borrowed_capacity)
        for field in ("virtual_ids", "counts_by_source", "copies"):
            torch.testing.assert_close(getattr(placed, field), getattr(auto, field))

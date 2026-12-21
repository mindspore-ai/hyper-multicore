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

from hyper_multicore import (
    HotReplicaPlanner, MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRoutingOptions, MoonEPPlanner,
)
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import invocation, module, route, resources as resource_module
from hyper_multicore.modules.mega_moe.hot_replica import checkpoint as replay, device_route
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank, native, pipeline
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


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("factor,slots,capacity", [(None, 5, 5120), (1.6, 3, 6554), (2.0, 2, 8192)])
def test_device_bf16_budget_matches_common_planner(mode, factor, slots, capacity):
    """Use the same capacity and slot calculation for BF16 and MXFP8."""
    tuning = MegaMoeTuningOptions(
        dispatch_mode=mode, expert_placement=HotReplicaPlanner(), route_mode="bounded_device",
        device_route_token_bound=512, device_route_receive_factor=factor,
    )
    with patch.object(module, "_resolve_ep_size", return_value=4):
        expert = MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=32, top_k=8, tuning_options=tuning)
    try:
        spec = expert._resource_group.specification
        assert spec["device_replica_planner"] and not spec["fuse_token_permute"]
        assert spec["dispatch_mode"] == mode
        assert (spec["replica_slots_per_rank"], spec["max_receive_rows"]) == (slots, capacity)
    finally:
        expert.close()


def test_single_rank_error_joins_only_the_current_device_protocol():
    """Use the first binding vote before construction and the count wire afterwards."""
    options = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=64)
    with patch.object(module, "_resolve_ep_size", return_value=2):
        layer = MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=16, top_k=8,
                               routing_options=options)
    try:
        hidden = torch.empty(65, 512)
        ids = torch.empty(65, 8, dtype=torch.int32)
        layer._pending_layout = "EIO"
        layer._resource_group.compatibility_key = (layer._base_compatibility_key, "EIO")
        with patch.object(layer, "_reject_execution_binding") as reject:
            with pytest.raises(ValueError, match="token_bound"):
                layer._prepare_forward_inputs(hidden, ids, ids.float(), ())
            assert layer._pending_layout is None
            assert layer._resource_group.compatibility_key == (layer._base_compatibility_key, None)
            reject.assert_called_once()
            reject.reset_mock()
            with pytest.raises(ValueError, match="offload requires MXFP8"):
                layer.forward(hidden, ids, ids.float(), expert_weights=(), routed_up_offload=lambda _: None)
            reject.assert_called_once()
            reject.reset_mock()
            placement = Mock()
            with patch.object(layer._resource_group, "resources", SimpleNamespace(placement=placement)):
                with pytest.raises(ValueError, match="topk_ids"):
                    layer._prepare_forward_inputs(hidden, ids[:-1], ids.float(), ())
            placement.reject_input.assert_called_once()
            reject.assert_not_called()
    finally:
        layer.close()


def test_rejected_shared_weights_on_one_rank_release_the_first_layout():
    """Ordinary single-rank execution has no binding vote to undo tentative storage."""
    with patch.object(module, "_resolve_ep_size", return_value=1):
        layer = MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=8, top_k=8)
    hidden = torch.ones(64, 512)
    layer._pending_layout = "EIO"
    layer._resource_group.compatibility_key = (layer._base_compatibility_key, "EIO")
    try:
        with (
            patch.object(layer, "_validate_forward_inputs", return_value=(hidden, (hidden, hidden))),
            pytest.raises(ValueError, match="shared_intermediate_size"),
        ):
            layer._prepare_forward_inputs(hidden, None, None, (), (hidden, hidden))
        assert layer._pending_layout is None
        assert layer._resource_group.compatibility_key == (layer._base_compatibility_key, None)
    finally:
        layer.close()


@pytest.mark.parametrize("bound", [False, True])
def test_capture_rejection_preserves_only_a_bound_layout(bound):
    """Allow a cold retry to choose its first layout without undoing a warm binding."""
    options = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=64)
    with patch.object(module, "_resolve_ep_size", return_value=2):
        layers = [MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=16, top_k=8,
                                 routing_options=options) for _ in range(2)]
    layer = layers[0]
    group = layer._resource_group
    hidden = torch.ones(64, 512)
    weights = (hidden, hidden)
    layer._pending_layout = "EIO"
    group.compatibility_key = (layer._base_compatibility_key, "EIO")
    try:
        with (
            patch.object(group, "resources", Mock() if bound else None),
            patch.object(layer, "_prepare_forward_inputs", return_value=(hidden, weights, None)),
            patch.object(layer, "_get_execution_resources") as bind,
            patch.object(torch, "npu", create=True, is_current_stream_capturing=Mock(return_value=True)),
            pytest.raises(RuntimeError, match="graph capture"),
            layer._prepare_invocation(hidden, None, None, None, weights),
        ):
            pytest.fail("graph capture reached the executor")
        bind.assert_not_called()
        layout = "EIO" if bound else None
        assert layer._pending_layout == layout
        assert group.compatibility_key == (layer._base_compatibility_key, layout)
        if not bound:
            MegaMoeExperts.share_execution_resources(layers)
    finally:
        for item in layers:
            item.close()


@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
@pytest.mark.parametrize("mode", ["push", "pull"])
def test_shared_tiling_error_preserves_device_replica_local_cause(planner, mode):
    """Reject a bad shared tiling on the active count wire before claiming any workspace."""
    routing = MegaMoeRoutingOptions(planner=planner, dispatch_mode=mode)
    with patch.object(module, "_resolve_ep_size", return_value=2):
        layer = MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=16, top_k=8,
                               precision="mxfp8", shared_intermediate_size=128, routing_options=routing,
                               numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True))
    hidden = torch.ones(64, 512)
    weights = (hidden, hidden)
    error = ValueError("bad shared tiling")
    resources = SimpleNamespace(spec=SimpleNamespace(fuse_route_metadata=False, device_replica_planner=True),
                                placement=Mock())
    try:
        assert not layer._resource_group.specification["fuse_route_metadata"]
        with (
            patch.object(layer._resource_group, "resources", resources),
            patch.object(layer, "_prepare_forward_inputs", return_value=(hidden, weights, weights)),
            patch.object(layer, "_get_execution_resources", return_value=resources),
            patch.object(torch, "npu", create=True, is_current_stream_capturing=Mock(return_value=False)),
            patch.object(module, "get_backend", return_value=Mock(prepare_shared_tilings=Mock(side_effect=error))),
            patch.object(module, "prepare_expert_invocation") as prepare,
            pytest.raises(ValueError, match="bad shared tiling") as exc,
            layer._prepare_invocation(hidden, hidden, hidden, None, weights, weights),
        ):
            pytest.fail("bad tiling reached the executor")
        assert exc.value is error
        resources.placement.reject_input.assert_called_once_with(error)
        prepare.assert_not_called()
    finally:
        layer.close()


def test_malformed_replica_shape_still_exchanges_a_failed_header():
    """After first binding, notify every peer without copying device counts to Host."""
    spec = SimpleNamespace(num_experts=16)
    manager = SimpleNamespace(device=torch.device("cpu"))
    placement = SimpleNamespace(route_spec=spec, parent=SimpleNamespace(heap_manager=manager))
    stream, work = Mock(), Mock()
    error = ValueError("bad shape")
    with (
        patch.object(torch, "npu", create=True, current_stream=Mock(return_value=stream)),
        patch.object(device_route, "_start_dynamic_gather", return_value=(torch.empty(2, 19), work)) as gather,
    ):
        device_route.DevicePlacement.reject_input(placement, error)
        gather.assert_called_once()
        payload, got = gather.call_args.args
        assert got is spec and payload.dtype == torch.int32 and payload.tolist() == [1] + [0] * 18
        work.wait.assert_called_once()
        stream.synchronize.assert_called_once()
        work.wait.side_effect = RuntimeError("device fault")
        with pytest.raises(ValueError, match="bad shape") as exc:
            device_route.DevicePlacement.reject_input(placement, error)
        assert exc.value.__cause__ is work.wait.side_effect


def test_ordered_replica_requires_a_compatible_provider():
    """An old Top8-only build must reject Top6 before the first fused launch."""
    namespace = SimpleNamespace(capacity_replica_route_k64=Mock(), mx_top8_ordered_sum=Mock())
    with (
        patch.object(resource_module.multicore_ops, "_load_native"),
        patch.object(torch, "ops", SimpleNamespace(hyper_multicore=namespace)),
    ):
        resource_module._require_device_route_ops(False, 6)
        resource_module._require_device_route_ops(True, 8)
        with pytest.raises(RuntimeError, match="ordered Top-6"):
            resource_module._require_device_route_ops(True, 6)
        namespace.ordered_route_sum = Mock()
        resource_module._require_device_route_ops(True, 6)
        del namespace.capacity_replica_route_k64
        with pytest.raises(RuntimeError, match="K64"):
            resource_module._require_device_route_ops(True, 8)


def test_device_bands_probe_rejects_old_boolean_bridge():
    """Fail before publication on ranks without owner scratch as well as on owners."""
    spec = SimpleNamespace(precision="bf16", architecture=2201, transport_engine="mte", hidden_size=2560,
                           intermediate_size=768, local_experts=64, partial_weight_grad_dtype="float32", ep_size=8)
    bridge = SimpleNamespace(replica_role_words=Mock(), replica_bands=Mock())
    with patch.object(resource_module, "load_bridge", return_value=bridge):
        with pytest.raises(RuntimeError, match="device BF16 replica execution"):
            resource_module._require_device_replica(spec, False, 4)
        bridge.replica_role_words.assert_not_called()
        bridge.replica_gradient_bands = Mock()
        resource_module._require_device_replica(spec, False, 4)
        bridge.replica_role_words.assert_called_once_with(8, 64, 4)


@pytest.mark.parametrize("arch,name", [(2201, "Ascend910_9391"), (3510, "Ascend950")])
def test_device_bf16_requires_current_backend(arch, name):
    """An older bridge might exist without device planning or the FP32 return protocol."""
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu", index=5), dtype=torch.bfloat16)
    capabilities = {"bf16_pull_runtime_rows": True, "bf16_replica_partials": True}
    with (
        patch.object(resource_module, "load_torch_npu"),
        patch.object(resource_module, "query_npu_arch", return_value=arch),
        patch.object(torch, "npu", SimpleNamespace(get_device_name=lambda _: name), create=True),
        patch.object(resource_module, "load_replica_capabilities", return_value=capabilities) as load,
    ):
        with pytest.raises(RuntimeError, match="device placement"):
            resource_module._require_bf16(tensor, dispatch_mode="pull", device=True)
        load.assert_called_once_with(arch, host_planner=False)
        capabilities["bf16_device_placement"] = True
        if arch == 3510:
            with pytest.raises(RuntimeError, match="gradient return"):
                resource_module._require_bf16(tensor, device=True)
            capabilities["bf16_replica_fp32_return"] = True
        assert resource_module._require_bf16(tensor, dispatch_mode="pull", device=True) == (arch == 2201)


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
        patch.object(torch, "npu", SimpleNamespace(get_device_name=lambda _: "Ascend910_9391"), create=True),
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
        patch.object(torch, "npu", SimpleNamespace(get_device_name=Mock(return_value=name)), create=True) as npu,
        patch.object(native, "validate_native_compatibility", return_value={
            "variant": {}, "manifest": {"architectures": {"arch22": {"npu_arch": 2201}}},
        }) as manifest,
        pytest.raises((RuntimeError, ValueError), match=message),
    ):
        resource_module._require_bf16(tensor)
    npu.get_device_name.assert_called_once_with(5)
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


def test_device_binding_failure_joins_the_configuration_vote():
    """Both the failing device and a healthy peer reject before capability or heap setup."""
    group = object()
    options = {"ep_group": group, "ep_size": 2, "hot_replica": True, "device_replica_planner": True}
    valid = SimpleNamespace(local_num_tokens=128, ep_size=2, ep_group=group, expert_weight_layout="EIO",
                            architecture=2201)
    reports = []

    def exchange(output: list, local: tuple, **kwargs: object) -> None:
        """Record the local binding vote and simulate the peer's response."""
        assert kwargs["group"] is group
        reports.append(local)
        output[:] = [reports[0], local if len(reports) == 2 else (("peer",), True, None)]

    error = RuntimeError("device probe failed")
    with (
        patch.object(resource_module, "bind_mega_moe_spec", side_effect=[error, valid]),
        patch.object(resource_module, "device_ub_bytes", return_value=256 * 1024),
        patch.object(resource_module.dist, "all_gather_object", side_effect=exchange),
        patch.object(resource_module, "require_capability") as gate,
        patch.object(resource_module, "_get_heap_manager") as heap,
    ):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="device binding failed on rank=0.*device probe failed"):
                resource_module._MegaMoeExecutionResources(
                    options, SimpleNamespace(device="cpu:0"), expert_weight_layout="EIO",
                    shared=False, active_specifications=(options,),
                )
    assert len(reports) == 2
    gate.assert_not_called()
    heap.assert_not_called()


@pytest.mark.parametrize("stage", ["manager", "bank", "layout"])
def test_replica_workspace_failure_joins_capability_vote(stage):
    """Do not let peers enter a Heap collective after local sizing fails."""
    group, manager = object(), Mock()
    options = {"ep_group": group, "ep_size": 2, "hot_replica": True, "device_replica_planner": True}
    spec = SimpleNamespace(local_num_tokens=128, ep_size=2, ep_group=group, architecture=3510,
                           precision="bf16", device_replica_planner=True, dispatch_mode="push")
    owner = resource_module._MegaMoeExecutionResources
    reports = []

    def exchange(local: tuple, **kwargs: object) -> list:
        """Return the peer and local capability reports in rank order."""
        assert kwargs["group"] is group
        reports.append(local)
        return [reports[0], local if len(reports) == 2 else (False, "peer", None)]

    def attempt(step: str, result: object) -> list:
        """Fail the selected stage on one simulated rank."""
        return [RuntimeError("sizing failed"), result] if step == stage else [result, result]

    with (
        patch.object(resource_module, "bind_mega_moe_spec", return_value=spec),
        patch.object(owner, "_validate_distributed_configuration", return_value=True),
        patch.object(resource_module, "_require_bf16", return_value=False),
        patch.object(resource_module, "_get_heap_manager", side_effect=attempt("manager", manager)),
        patch.object(resource_module.DeviceBF16Placement, "initial_bank_bytes", side_effect=attempt("bank", 4096)),
        patch.object(resource_module, "_workspace_layout", side_effect=attempt("layout", object())),
        patch.object(resource_module._collective, "exchange", side_effect=exchange),
    ):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="HotReplica capability failed on rank=0.*sizing failed"):
                owner(options, torch.empty(1, 1), expert_weight_layout="EIO",
                      shared=False, active_specifications=(options,))
    assert len(reports) == 2
    manager.reserve.assert_not_called()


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
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _device: "stream"), raising=False)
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


@pytest.mark.parametrize("dtype,partial,protocol", [
    (torch.bfloat16, False, 2), (torch.bfloat16, True, 3), (torch.float32, False, 4),
])
def test_gradient_protocol_preserves_root_stride(dtype, partial, protocol):
    """A rank with no owner scratch still needs the actual width of the destination."""
    outputs = (torch.empty(0, dtype=dtype), torch.empty(0, dtype=dtype))
    assert pipeline._gradient_protocol(outputs, partial) == protocol


def test_reject_inconsistent_projections():
    """A shared table cannot safely express two different destination types."""
    bf16 = torch.empty(0, dtype=torch.bfloat16)
    fp32 = torch.empty(0, dtype=torch.float32)
    with pytest.raises(ValueError, match="same BF16 or FP32"):
        pipeline._gradient_protocol((bf16, fp32), False)
    with pytest.raises(ValueError, match="BF16 owner output"):
        pipeline._gradient_protocol((fp32, fp32), True)


@pytest.mark.parametrize("bound,expected", [(1, 128), (128, 128), (129, 256), (383, 384)])
def test_replica_plan_ignores_heap_headroom(bound, expected):
    """Increasing Pull source capacity must not increase the number of scheduled transfer tiles."""
    spec = SimpleNamespace(route_mode="bounded_device", ep_size=4, rank_id=1, hidden_size=512,
                           device_route_token_bound=bound, local_num_tokens=2 * expected, max_receive_rows=2048)
    owner = SimpleNamespace(parent=Mock(), route_spec=spec)
    owner.parent.route_spec.return_value = SimpleNamespace(receive_capacity=2048)
    planner = Mock(width=12)
    _, _, _, summary = device_route.DevicePlacement._plan_geometry(owner, planner, Mock(), False, False, Mock())
    assert summary.plan_tokens == expected
    assert summary.maximum == 2048

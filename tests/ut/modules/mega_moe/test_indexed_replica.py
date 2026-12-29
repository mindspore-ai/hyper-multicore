# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Test the indexed replica path independently of the size of a particular model."""
import struct
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, SwiGLUParameters
from hyper_multicore.experimental import (
    HotReplicaPlanner, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    MoonEPPlanner, PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore.modules.mega_moe import spec as spec_module
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend, fused_route
from hyper_multicore.modules.mega_moe.backends.mxfp8.fused_route import _slot_policy_mask
from hyper_multicore.modules.mega_moe.backends.mxfp8.execution import _reduction_span
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import _mx_gradient_ready_events, build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import use_balanced_indexed_push, with_home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import (
    finalize_backward_vector_schedule, share_forward_tail, task_ranges,
)
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import MXPlacementResources, _fused_stores, _indexed_records
from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import (
    MXGradientStorage, pack_mx_gradient_return, replica_qp_count,
)
from hyper_multicore.modules.mega_moe.transport import bind_runtime_transport
from hyper_multicore.modules.mega_moe.module import _check_indexed_scratch
from hyper_multicore.modules.mega_moe.resources import _MegaMoeExecutionResources
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.runtime import copy_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import worker_queue_bounds
from hyper_multicore.tasks.quantization_mxfp8 import MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK


class _InspectableExperts(MegaMoeExperts):
    """Expose the specification resolved by the public tuning constructor."""

    @property
    def specification(self) -> dict:
        """Return the resource group's final choices, including automatic fusion."""
        return self._resource_group.specification


def _replica_options(**overrides):
    tuning = MegaMoeTuningOptions(route_mode="bounded_device", device_route_token_bound=8192,
                                  expert_placement=HotReplicaPlanner())
    return replace(tuning, **overrides)


def _replica_layer(tuning, *, preweight=True, reduction=None, **kwargs):
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=32):
        return _InspectableExperts(
            hidden_size=3584, intermediate_size=1792, num_experts=256, top_k=8, precision="mxfp8",
            shared_intermediate_size=1792, tuning_options=tuning,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=preweight, token_reduction=reduction,
                                                    partial_weight_grad_dtype="float32"),
            **kwargs)


def _bind_indexed_spec(config):
    cores = SimpleNamespace(num_cube_cores=32, num_vector_cores=64)
    with (patch.object(spec_module.torch, "device", return_value=SimpleNamespace(type="npu", index=0)),
          patch.object(spec_module, "_bind_ep_rank", return_value=0),
          patch.object(spec_module, "get_device_core_spec", return_value=cores),
          patch.object(spec_module, "query_npu_arch", return_value=3510)):
        return spec_module.bind_mega_moe_spec(config, SimpleNamespace(device=None, dtype=torch.bfloat16))


@pytest.mark.parametrize("planner,reduction", [
    (HotReplicaPlanner(), "expert_order_fp32"), (MoonEPPlanner(), "default"),
])
@pytest.mark.parametrize("mode,replay", [(None, True), ("push", False)])
def test_replica_inherits_indexed_push(monkeypatch: pytest.MonkeyPatch, mode: str | None, replay: bool,
                                       planner: HotReplicaPlanner | MoonEPPlanner, reduction: str) -> None:
    """Omitted communication options should match the explicitly tuned EP32 executor."""
    monkeypatch.delenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", raising=False)
    monkeypatch.delenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", raising=False)
    tuning = _replica_options(dispatch_mode=mode, expert_placement=planner)
    manual = replace(tuning, dispatch_mode="push", forward_dispatch_dtype="mxfp8", fuse_route_metadata=True,
                     backward_dispatch_dtype="bf16", input_replay_dtype="bf16")
    policy = MegaMoeRecomputeOptions(permute=replay, activation=True)
    with (
        closing(_replica_layer(tuning, recompute_options=policy)) as implicit,
        closing(_replica_layer(manual, recompute_options=policy)) as explicit,
        closing(_replica_layer(tuning, recompute_options=policy, preset=None)) as base,
    ):
        assert implicit.specification == explicit.specification
        assert implicit.token_reduction == reduction
        assert implicit.specification["fuse_route_metadata"]
        assert implicit.specification["fuse_token_permute"] and implicit.specification["fuse_token_unpermute"]
        MegaMoeExperts.share_execution_resources([implicit, explicit])
        assert base.specification["forward_dispatch_dtype"] == "bf16"
        assert not base.specification["fuse_token_permute"] and base.token_reduction == "default"


@pytest.mark.parametrize("options,preweight,engine", [
    ({"forward_dispatch_dtype": "bf16"}, True, "mte_udma"),
    ({"dispatch_mode": "pull"}, True, "mte_udma"),
    ({"expert_placement": MoonEPPlanner(), "forward_dispatch_dtype": "bf16"}, True, "mte_udma"),
    ({"expert_placement": MoonEPPlanner(), "dispatch_mode": "pull"}, True, "mte_udma"),
    ({"expert_placement": MoonEPPlanner(), "route_mode": "exact", "device_route_token_bound": None}, True, "mte_udma"),
    ({"route_mode": "exact", "device_route_token_bound": None}, True, "mte_udma"),
    ({}, False, "mte_udma"),
    ({}, True, "mte"),
])
def test_replica_keeps_base_transport(monkeypatch, options, preweight, engine):
    """Non-indexed replicas must retain BF16 communication and the original reduction order."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", engine)
    tuning = _replica_options(**options)
    with (
        closing(_replica_layer(tuning, preweight=preweight)) as layer,
        closing(_replica_layer(tuning, preweight=preweight, preset=None)) as base,
    ):
        assert layer.specification == base.specification
        assert layer.specification["forward_dispatch_dtype"] == "bf16"
        assert not layer.specification["fuse_token_permute"] and not layer.specification["fuse_route_metadata"]


@pytest.mark.parametrize("planner,forward,preset", [
    (HotReplicaPlanner(), "bf16", "aiv_bound"),
    (HotReplicaPlanner(), None, None),
    (MoonEPPlanner(), "bf16", "aiv_bound"),
    (MoonEPPlanner(), None, None),
])
@pytest.mark.parametrize("fusion", [None, True, False])
def test_replica_mxfp8_dy_keeps_bf16_forward(monkeypatch, planner, forward, preset, fusion):
    """Changing only dY must preserve X, input replay and the original reduction order."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(expert_placement=planner, forward_dispatch_dtype=forward,
                              backward_dispatch_dtype="mxfp8", fuse_route_metadata=fusion)
    policy = MegaMoeRecomputeOptions(permute=True)
    with closing(_replica_layer(tuning, preset=preset, recompute_options=policy)) as layer:
        spec = layer.specification
        assert spec["dispatch_mode"] == "push" and spec["fuse_token_permute"] and spec["fuse_token_unpermute"]
        assert spec["forward_dispatch_dtype"] == spec["input_replay_dtype"] == "bf16"
        assert spec["backward_dispatch_dtype"] == "mxfp8" and spec["fuse_backward_epilogue"]
        assert spec["fuse_route_metadata"] is (fusion is True)
        assert spec["indexed_moonep"] is isinstance(planner, MoonEPPlanner)
        assert layer.token_reduction == "default"


@pytest.mark.parametrize("options", [
    {"dispatch_mode": "pull"},
    {"route_mode": "exact", "device_route_token_bound": None},
])
def test_replica_mxfp8_dy_requires_bounded_push(monkeypatch, options):
    """The separate replica queues still carry BF16 gradients."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(forward_dispatch_dtype="bf16", backward_dispatch_dtype="mxfp8", **options)
    with pytest.raises(ValueError, match="MXFP8 backward Dispatch"):
        _replica_layer(tuning)


@pytest.mark.parametrize("fusion", [None, True, False])
@pytest.mark.parametrize("dy,replay", [("bf16", "bf16"), ("bf16", "mxfp8"), ("mxfp8", "bf16"), ("mxfp8", "mxfp8")])
def test_moon_indexed_push(monkeypatch, fusion, dy, replay):
    """Keep the MoonEP reservation and one serial reduction segment, even for ragged inputs."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(expert_placement=MoonEPPlanner(), forward_dispatch_dtype="mxfp8",
                              backward_dispatch_dtype=dy, input_replay_dtype=replay, fuse_route_metadata=fusion)
    policy = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")
    with closing(_replica_layer(tuning, recompute_options=policy)) as layer:
        config = layer.specification
        assert config["replica_slots_per_rank"] == 8 and config["max_receive_rows"] == 66552
        assert config["receive_percent"] == 200 and config["device_route_receive_factor"] is None
        assert config["fuse_route_metadata"] is (fusion is not False)
        assert config["fuse_token_permute"] and config["fuse_token_unpermute"] and config["fuse_backward_epilogue"]
        assert config["backward_dispatch_dtype"] == dy and config["input_replay_dtype"] == replay
        assert layer.token_reduction == "default"
        spec = _bind_indexed_spec(config)
        assert spec.indexed_moonep and spec.recompute == policy
        assert _reduction_span(spec, torch.empty(129 * 8)) == 129 * 8


def test_moon_rejects_expert_order(monkeypatch):
    """An explicit request cannot silently reorder MoonEP's Top8 choices."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(expert_placement=MoonEPPlanner(), forward_dispatch_dtype="mxfp8")
    with pytest.raises(ValueError, match="Top8 slot order"):
        _replica_layer(tuning, reduction="expert_order_fp32")


@pytest.mark.parametrize("moon", [True, False])
def test_fused_replica_policy_wire(moon):
    """Distinguish planners even when both reserve full slots and the same receive percentage."""
    spec = MegaMoeSpec(128, 512, 128, 48, 8, None, 2048, 8, None, 0, 32,
                       route_mode="bounded_device", device_replica_planner=True, indexed_moonep=moon,
                       device_route_token_bound=128, reduction_cores=1 if moon else 64, max_receive_rows=2048)
    parent = SimpleNamespace(spec=spec, route_spec=lambda n: replace(spec, num_experts=n),
                             prepare_auto_workspace=lambda *_: None)
    resources = MXPlacementResources(parent, replica_slots_per_rank=6, dedicated_bank=False,
                                     receive_percent=200, rank_nodes=(0,) * 8, mte_edges=())
    parent.placement = resources
    resources.pool = SimpleNamespace(prefetch=None)
    ids = torch.arange(8, dtype=torch.int32).repeat(31, 1)
    buffers = ([None] * 14, [torch.empty_like(ids.flatten()) for _ in range(6)])
    with (patch("hyper_multicore.modules.mega_moe.hot_replica.mx_adapter._upload_route_tensor",
                side_effect=lambda tensor, device: tensor),
          patch.object(fused_route, "mx_route_buffers", return_value=buffers),
          patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: None), create=True)):
        route = fused_route.allocate_route(parent, torch.empty(31, 512), ids, ids.float(), None, 0, None)
    assert (route.reduction_mapping is route.unpermute_mapping) is moon
    nodes, edges, _ = route.weight_binding.planner_inputs
    assert nodes.tolist() == [0] * 8 + ([200, 2] if moon else [200])
    assert edges.shape == (8, 8)


@pytest.mark.parametrize("fusion", [None, True, False])
@pytest.mark.parametrize("factor,rows,slots", [(None, 5120, 5), (2.0, 8192, 2)])
def test_indexed_replica_keeps_forward_and_backward_fusions(monkeypatch, fusion, factor, rows, slots):
    """Planner selection must not disable indexed transfers or input replay."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    schedule = MegaMoeSchedulerOptions(priority=MegaMoePriorityOptions(routed=True))
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
        device_route_token_bound=2048, expert_placement=HotReplicaPlanner(),
        device_route_receive_factor=factor,
        fuse_route_metadata=fusion, scheduler=schedule)
    with patch('hyper_multicore.modules.mega_moe.module._resolve_ep_size', return_value=8):
        module = _InspectableExperts(
            hidden_size=512, intermediate_size=128, num_experts=48, top_k=2, precision='mxfp8', ep_group=None,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype='float32'),
            tuning_options=tuning, recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True))
    try:
        spec = module.specification
        assert spec['fuse_route_metadata'] == (fusion is not False)
        assert spec['fuse_token_permute'] and spec['fuse_token_unpermute']
        assert spec['fuse_backward_epilogue'] and spec['device_replica_planner']
        assert spec['max_receive_rows'] == rows
        assert spec['replica_slots_per_rank'] == slots
        assert spec['receive_percent'] == (125 if factor is None else 200)
        assert spec['prioritize_routed']
    finally:
        module.close()


@pytest.mark.parametrize("peers,home,slots", [(8, 6, 1), (16, 8, 3), (32, 6, 2), (64, 8, 3)])
def test_indexed_route_private_storage(peers, home, slots):
    """Counts are strided physical rows and must never overwrite the copy map."""
    data, counts, copies = _fused_stores(torch.empty(1), home * peers, peers, slots)
    copies.fill_(-1)
    counts.fill_(9)
    assert counts.shape == (peers, (home + slots) * peers)
    assert counts.stride(0) % 16 == 0
    assert counts.storage_offset() % 16 == 3
    assert copies.data_ptr() == data.data_ptr()
    assert copies.shape == (peers, slots)
    assert (copies == -1).all()


def test_indexed_route_preset_falls_back_outside_scratch_budget(monkeypatch):
    """A preset enabling fusion must not turn a supported large EP into a hard failure."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
        device_route_token_bound=2048, expert_placement=HotReplicaPlanner())
    with patch('hyper_multicore.modules.mega_moe.module._resolve_ep_size', return_value=128):
        module = _InspectableExperts(
            hidden_size=512, intermediate_size=128, num_experts=1024, top_k=2, precision='mxfp8', ep_group=None,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype='float32'),
            tuning_options=tuning, recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True))
    try:
        assert not module.specification['fuse_route_metadata']
        assert module.specification['device_replica_planner'] and module.specification['fuse_token_permute']
    finally:
        module.close()


def test_indexed_route_scratch_limit():
    """Large planner tables retain device routing outside the fused prologue."""
    spec = {"ep_size": 128, "num_experts": 1024, "replica_slots_per_rank": 4, "fuse_route_metadata": True}
    with pytest.raises(ValueError, match='UB budget'):
        _check_indexed_scratch(spec, True)
    _check_indexed_scratch(spec, None)
    assert not spec['fuse_route_metadata']
    # At EP88 the three interval planes fit, but MoonEP's additional cursor exceeds 48 KiB.
    spec.update(ep_size=88, num_experts=704, replica_slots_per_rank=8, fuse_route_metadata=True)
    _check_indexed_scratch(spec, None)
    assert spec["fuse_route_metadata"]
    spec.update(indexed_moonep=True)
    with pytest.raises(ValueError, match="UB budget"):
        _check_indexed_scratch(spec, True)
    _check_indexed_scratch(spec, None)
    assert not spec["fuse_route_metadata"]


@pytest.mark.parametrize("cores,moon", [(0, False), (64, False), (1, True)])
def test_indexed_route_uses_sorted_records_without_mutating_the_wire(cores, moon):
    """Only the private sort payload clears the replica participation bits."""
    spec = SimpleNamespace(compute_split=None, ep_size=8, rank_id=3, hidden_size=512, max_receive_rows=8192,
                           top_k=8, num_cube_cores=32, max_local_num_tokens=2048, reduction_cores=cores,
                           indexed_moonep=moon)
    planner = SimpleNamespace(native_inputs=(None, None, 256 * 1024))
    wire = torch.full((8, 67), 42, dtype=torch.int32)
    ids = torch.zeros(256, dtype=torch.int32)
    with patch('hyper_multicore.torch.ops.bounded_indexed_route') as launch:
        launch.return_value = (ids,)
        mapping, records, order = _indexed_records(ids, torch.ones(32, 8), spec, planner, wire)
    assert launch.call_args.kwargs["expert_order"] is (bool(cores) and not moon)
    assert order is (mapping if moon else ids if cores else None)
    payload = launch.call_args.args[0]
    assert not payload[:, 2].any()
    assert (wire == 42).all()
    assert mapping.shape == ids.shape and records.numel() == 2 * ids.numel()


@pytest.mark.parametrize("home,topk", [(8, 8), (6, 6)])
@pytest.mark.parametrize("dy", ["bf16", "mxfp8"])
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("slots", [1, 5])
@pytest.mark.parametrize("fp32", [False, True])
def test_indexed_replica_backward_schedules(home, topk, dy, wave, slots, fp32):
    """Resolve every guest TN producer after adding the replay and vector schedules."""
    spec = MegaMoeSpec(
        128, 512, 128, 8 * (home + slots), topk, None, 2048, 8, None, 0, 32,
        activation_parameters=SwiGLUParameters(fp32=fp32),
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=4, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine='udma', udma_dual_qp=False, pair_peer_puts=False, indexed_home_experts=home,
        device_replica_planner=True, fuse_route_metadata=True, device_route_token_bound=128,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype=dy,
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True,
        early_replay_quant_experts=2, backward_schedule=PhaseScheduleOptions(
            vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    if wave:
        spec = replace(spec, early_replay_quant_experts=0, schedule_policy="token_wave", compute_split=256,
                       backward_schedule=None, fuse_route_metadata=False)
    forward = build_mxfp8_runtime(spec, forward=True)
    backward = build_mxfp8_runtime(spec, forward=False)
    if not wave:
        backward = fuse_input_replay(backward, spec)
    backward = finalize_backward_vector_schedule(backward, spec)
    swiglu_tasks = (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK)
    for host in (forward, backward):
        records = list(struct.iter_unpack("<IHBB10I2Q", host.quant_descriptors))
        assert any(record[10] in swiglu_tasks for record in records)
        assert all(record[3] == (fp32 and record[10] in swiglu_tasks) for record in records)
    _check_home_queues(backward, spec, wave)
    first = forward.row_plan.route_event
    if wave:
        assert first == 0
    else:
        assert first > 0
        assert all(forward.config.all_event_num_triggers[first + i] == 32 for i in range(7))
    ready = _mx_gradient_ready_events(backward.config, home + slots, 32, indexed=True)
    if not wave:
        _check_weight_join(backward, home + slots, ready)
    for projection in ready:
        assert len(projection) == home + slots
        assert all(backward.config.all_event_num_triggers[event] == 32 for event in projection)


def _check_weight_join(backward, experts, ready):
    """Each dW has its own fence, and its join credit stays behind any deferred X producer."""
    cfg = backward.config
    ranges = task_ranges(backward.graph)
    join = ranges['routed_cube_done']
    weight_credits = join[experts:]
    producers = {cfg.all_tasks[t].dependent_event for t in weight_credits}
    assert len(producers) == len(weight_credits) == 2 * experts
    assert producers == set(ready[0] + ready[1])
    final = cfg.all_tasks[join.start].trigger_event
    assert all(cfg.all_tasks[t].trigger_event == final for t in join)
    assert cfg.all_event_num_triggers[final] == 3 * experts
    visited = set()
    for i in range(cfg.num_workers // 2, len(cfg.worker_queues)):
        begin, end = worker_queue_bounds(cfg, i)
        seen = False
        for tid in cfg.vector_task_indices[begin:end]:
            if tid in weight_credits:
                visited.add(tid)
                seen = True
            elif tid in ranges['restore_input_quant']:
                assert not seen
    assert visited == set(weight_credits)


def test_replica_qp_agreement_uses_the_managed_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit eight and an unset peer agree, but explicit two must fail before initialization."""
    group = object()
    resources = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resources.spec = SimpleNamespace(ep_size=2, ep_group=group, expert_weight_layout="EIO", architecture=3510)
    specs = ({}, {"device_replica_planner": True})
    reports = []

    def exchange(output: list, report: tuple, **_kwargs: object) -> None:
        """Keep one peer on its initial configuration as the local override changes."""
        reports.append(report)
        output[:] = [reports[0], report]

    name = "HYPER_MULTICORE_SHMEM_UDMA_QP_NUM"
    agree = resources._agree_distributed_configuration  # pylint: disable=protected-access
    with patch.object(spec_module.dist, "all_gather_object", side_effect=exchange):
        monkeypatch.delenv(name, raising=False)
        assert agree(specs, True, None)
        monkeypatch.setenv(name, "8")
        assert agree(specs, True, None)
        monkeypatch.setenv(name, "2")
        with pytest.raises(ValueError, match="configurations differ"):
            agree(specs, True, None)


@pytest.mark.parametrize("engine,queues", [("mte", 2), ("mte_udma", 1), ("mte_udma", 3)])
def test_replica_requires_dedicated_queue(engine: str, queues: int) -> None:
    """A replica must not post on the token queue or use an unsupported SHMEM configuration."""
    with pytest.raises(ValueError, match="mte_udma"):
        replica_qp_count({"data_engine": engine, "udma_qp_count": queues})


@pytest.mark.parametrize("queues,dual", [(2, False), (4, False), (5, False), (8, True), (16, True), (32, True)])
def test_indexed_replica_qp_partition(queues: int, dual: bool) -> None:
    """Every logical stripe belongs to one reader and never uses a token queue."""
    assert replica_qp_count({"data_engine": "mte_udma", "udma_qp_count": queues}) == queues
    spec = MegaMoeSpec(128, 512, 128, 48, 2, None, 2048, 8, None, 0, 32,
                       precision='mxfp8', architecture=3510, dispatch_mode='push', transport_engine='udma',
                       fuse_token_permute=True, fuse_token_unpermute=True, forward_dispatch_dtype='mxfp8',
                       device_replica_planner=True)
    with patch('hyper_multicore.modules.mega_moe.transport._runtime_transport', return_value=('udma', queues)), \
            patch('hyper_multicore.modules.mega_moe.transport.require_queue_backend'):
        spec = bind_runtime_transport(spec, dual_qp=None, paired_put=None)
    assert spec.udma_dual_qp is dual and spec.pair_peer_puts is dual
    placement = SimpleNamespace(borrowed_capacity=1, copies=torch.full((8, 1), -1, dtype=torch.int32))
    storage = MXGradientStorage(64, 128, 192, 256, 320, 384, 512)
    blob = pack_mx_gradient_return(placement, 0, 6, (1,) * 7, 1024, storage, 1, queues, indexed=True)
    qps = struct.unpack('<32Q', blob[-256:])
    lanes = min(4, queues - 1)
    for lane in range(lanes):
        assert set(qps[:4][lane::lanes]) == {1 + dual + lane}
    assert qps == qps[:4] * 8
    assert max(qps) < queues


def _check_return_queues(original, active, spec):
    """Only the active local tail may change worker. Every event and descriptor survives."""
    before, after = original.config, active.config
    ranges = task_ranges(original.graph)
    join, restore = ranges['routed_cube_done'], ranges['backward_restore_dx']
    moved = set(join) | set(restore)
    assert bytes(before.all_tasks) == bytes(after.all_tasks)
    assert bytes(before.all_events) == bytes(after.all_events)
    assert bytes(before.all_event_num_triggers) == bytes(after.all_event_num_triggers)
    assert bytes(before.cube_task_indices) == bytes(after.cube_task_indices)
    count = before.task_index_num[1]
    assert sorted(before.vector_task_indices[:count]) == sorted(after.vector_task_indices[:count])
    for lane in range(2 * spec.num_cube_cores):
        worker = spec.num_cube_cores + lane
        left, right = before.worker_queues[worker], after.worker_queues[worker]
        old = before.vector_task_indices[left.begin:left.end]
        new = after.vector_task_indices[right.begin:right.end]
        if active.config.schedule_info.get('mx_reserved_prefetch_helpers') in (4, 'all'):
            if lane in (0, 2, 4, 6):
                assert new == []
            elif lane % 2 == 1:
                assert [t for t in old if t not in moved] == [t for t in new if t not in moved]
        else:
            assert [t for t in old if t not in moved] == [t for t in new if t not in moved]
        if lane in (0, 2, 4, 6) or lane in range(3, 27, 2):
            assert moved.isdisjoint(new)
    ready = _mx_gradient_ready_events(after, spec.local_experts, spec.num_cube_cores, indexed=True)
    _check_weight_join(active, spec.local_experts, ready)


def _check_home_queues(phase, spec, wave):
    """Only the compact view may omit guest slots or lower aggregate event targets."""
    primary = serialize_runtime_config(phase.config)
    runtime = with_home_queues(phase, spec)
    payload = serialize_runtime_config(runtime.config)
    if wave:
        assert payload == primary
        return
    offset, version = struct.unpack_from('<II', payload, 48)
    slots = spec.local_experts - spec.indexed_home_experts
    assert offset == (len(primary) + 63) // 64 * 64
    assert version == (0x4D585101 if slots == 1 else 0x4D585102)
    assert payload[:48] == primary[:48]
    _check_return_queues(phase, runtime, spec)
    cfg = phase.config
    tasks, events = struct.unpack_from('<II', payload, 8)
    view = memoryview(payload)[offset:]
    diagnostic = copy_runtime_config(runtime.config)
    diagnostic.diagnostic_mode = 1
    clone = serialize_runtime_config(diagnostic)
    assert clone[offset:] == view and clone[:20] == payload[:20] and clone[24:offset] == payload[24:offset]
    assert struct.unpack_from('<I', clone, 20)[0] == 1
    assert struct.unpack_from('<I', view, 44)[0] == 64 + 4 * (events + 2 * tasks)
    ranges = task_ranges(phase.graph)
    hit = {cfg.all_tasks[t.start].trigger_event: len(t) // spec.local_experts
           for name, t in ranges.items() if name in ('combine', 'routed_cube_done') and t}
    assert serialize_runtime_config(cfg) == primary
    for keep in range(min(slots, 2)):
        expected = [target - hit.get(i, 0) * (slots - keep) for i, target in enumerate(cfg.all_event_num_triggers)]
        assert list(struct.unpack_from(f'<{events}i', view, 64)) == expected
        _check_home_task_ids(view, ranges, spec, tasks, events, keep)
        layout, table = struct.unpack_from("<II", view, 40)
        end = table + (24 + 4 * (layout - 2)) * 3 * spec.num_cube_cores
        view = view[(end + 63) // 64 * 64:]
    assert not view


def _check_home_task_ids(view, ranges, spec, tasks, events, keep):
    """Check the exact physical slots retained by each serialized view."""
    base = 64 + 4 * (events + 2 * tasks)
    cores = spec.num_cube_cores
    indices = []
    for worker in range(3 * cores):
        begin, end, _, stride = struct.unpack_from('<4I', view, base + 24 * worker)
        assert stride == 1 and begin <= end <= tasks
        address = 64 + 4 * (events + (worker >= cores) * tasks + begin)
        indices.extend(struct.unpack_from(f'<{end - begin}I', view, address))
    assert len(indices) == len(set(indices))
    for name, ids in ranges.items():
        if name == 'backward_restore_dx':
            assert set(ids) <= set(indices)
        elif ids:
            transfer = name in ("dispatch", "restore_input_dispatch", "combine")
            groups = spec.num_experts if transfer else spec.local_experts
            if name == "routed_cube_done":
                groups = len(ids)
            expected = {t for j, t in enumerate(ids) if not spec.indexed_home_experts <=
                        (j // (len(ids) // groups)) % spec.local_experts < spec.local_experts - keep}
            assert set(ids).intersection(indices) == expected


@pytest.mark.parametrize("shared,expected", [
    (None, "activation"), ("none", "none"), ("full", "full"), ("activation", "activation"),
])
def test_preset_preserves_explicit_shared_replay(monkeypatch, shared, expected):
    """Shared replay inherits the preset unless the caller requests a specific mode."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
                              input_replay_dtype="mxfp8", device_route_receive_factor=1.25)
    replay = MegaMoeRecomputeOptions(permute=True, activation=True, shared=shared)
    activation = SwiGLUParameters(fp32=True, clamp_limit=10.0)
    with closing(_replica_layer(tuning, recompute_options=replay, activation=activation)) as layer:
        spec = layer.specification
        assert spec["recompute"].shared == expected and replay.shared == shared
        assert (spec["dispatch_mode"], spec["dispatch_split"], spec["combine_split"]) == ("push", 4096, 4096)
        defaults = spec["indexed_defaults"]
        assert (defaults.fwd_guest_waves, defaults.fwd_wave_scope, defaults.planner_tight_fill) == (4, "all", 3)


@pytest.mark.parametrize("preset,rows,fp32,activation", [
    (None, 8192, True, True), ("aiv_bound", 4096, True, True), ("aiv_bound", 8192, False, True),
    ("aiv_bound", 8192, True, False),
])
def test_indexed_preset_scope(monkeypatch, preset, rows, fp32, activation):
    """Only the existing preset selection controls defaults, independent of bounds, precision and routed replay."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    tuning = _replica_options(forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
                              input_replay_dtype="mxfp8", device_route_receive_factor=1.25,
                              device_route_token_bound=rows, fuse_route_metadata=True)
    replay = MegaMoeRecomputeOptions(permute=True, activation=activation)
    with closing(_replica_layer(tuning, recompute_options=replay, preset=preset,
                                activation=SwiGLUParameters(fp32=fp32))) as layer:
        spec = layer.specification
        if preset is None:
            assert spec["recompute"].shared == "none"
            assert spec["indexed_defaults"] == spec_module.BASE_INDEXED
        else:
            assert spec["recompute"].shared == "activation"
            defaults = spec["indexed_defaults"]
            assert (defaults.fwd_guest_waves, defaults.fwd_wave_scope, defaults.planner_tight_fill) == (4, "all", 3)


@pytest.mark.parametrize("shared_width", [None, 512])
def test_indexed_preset_other_layout(monkeypatch, shared_width):
    """Use the same preset with EP8, other dimensions and no routed replay."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
    tuning = _replica_options(device_route_token_bound=2048, device_route_receive_factor=1.5)
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=8), closing(
        _InspectableExperts(hidden_size=1024, intermediate_size=512, num_experts=64, top_k=8, precision="mxfp8",
                            shared_intermediate_size=shared_width, tuning_options=tuning, numerics_options=numerics)
    ) as layer:
        spec = layer.specification
        assert spec["recompute"].shared == ("activation" if shared_width else "none")
        assert not spec["recompute"].permute and not spec["recompute"].activation
        assert spec["indexed_defaults"].fwd_guest_waves == 4
        assert spec["indexed_defaults"].planner_tight_fill == 3


@pytest.mark.parametrize("early,automatic", [(None, True), (0, False), (2, False), (8, False)])
def test_indexed_preset_respects_replay_override(monkeypatch, early, automatic):
    """A caller-provided count wins even if it equals the usual preset value."""
    monkeypatch.delenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", raising=False)
    tuning = _replica_options(backward_dispatch_dtype="mxfp8", input_replay_dtype="mxfp8",
                              scheduler=MegaMoeSchedulerOptions(early_replay_quant_experts=early))
    policy = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")
    with closing(_replica_layer(tuning, recompute_options=policy)) as layer:
        assert layer.specification["auto_indexed_schedule"] is automatic
        assert layer.specification["early_replay_quant_experts"] == (2 if automatic else early)


class _IndexedResources(backend.Resources):
    """Bind schedules without allocating device buffers."""

    def resolve(self, spec: MegaMoeSpec, config: dict, qps: int) -> MegaMoeSpec:
        """Run the same capability check and slot expansion as a bounded invocation."""
        self.spec = replace(spec, udma_dual_qp=True, pair_peer_puts=True)
        self._auto_indexed_schedule = config["auto_indexed_schedule"]
        self.placement = SimpleNamespace(replica_slots_per_rank=config["replica_slots_per_rank"])
        with (patch.object(backend, "_require_mxfp8_capability"), patch.object(backend, "require_queue_backend"),
              patch.object(backend.shmem, "debug_state", return_value={"config": {"udma_qp_count": qps}})):
            self._initial_plan(None)
        return self._plan_spec(1024, config["max_receive_rows"])


@pytest.mark.parametrize("depth,routed,early,qps,expected", [
    (4, None, None, 8, True), (2, True, None, 8, True), (23, None, None, 8, True),
    (1, True, None, 8, False), (4, False, None, 8, False), (8, False, None, 8, False),
    (4, None, 2, 8, False), (4, None, 0, 8, False), (4, True, None, 4, False),
])
def test_indexed_auto_replay_window(monkeypatch, depth, routed, early, qps, expected):
    """Resolve the public preset first, including caller overrides and transport fallback."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    schedule = MegaMoeSchedulerOptions(queue_ready_lookahead=depth, early_replay_quant_experts=early,
                                       priority=MegaMoePriorityOptions(routed=routed))
    tuning = _replica_options(backward_dispatch_dtype="mxfp8", input_replay_dtype="mxfp8", scheduler=schedule)
    policy = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")
    with closing(_replica_layer(tuning, recompute_options=policy)) as layer:
        config = layer.specification
        spec = _bind_indexed_spec(config)
        resources = object.__new__(_IndexedResources)
        plan = resources.resolve(spec, config, qps)
        assert plan.balanced_indexed_push is expected
        assert plan.ready_depth == depth
        assert plan.prioritize_routed is (expected or spec.prioritize_routed)
        assert plan.early_replay_quant_experts == (spec.local_experts if expected else spec.early_replay_quant_experts)


@pytest.mark.parametrize("ep,rank,fp32,home,guests,top_k", [
    (32, 0, False, 8, 5, 8), (32, 31, True, 8, 5, 8),
    (28, 27, True, 4, 2, 4), (32, 17, False, 6, 3, 2),
    (8, 7, True, 4, 2, 2), (10, 9, False, 4, 3, 4),
    (14, 1, True, 6, 2, 4), (16, 0, True, 8, 5, 4), (24, 9, False, 5, 1, 2),
])
def test_indexed_push_partitions_and_peer_owners(ep, rank, fp32, home, guests, top_k):
    """Cover rank wraparound, physical slots, dX reader exclusion and both precisions."""
    spec = MegaMoeSpec(
        128, 512, 128, 256, 8, None, 8192, 32, None, rank, 32,
        activation_parameters=SwiGLUParameters(fp32=fp32), precision='mxfp8', architecture=3510,
        dispatch_mode='push', ready_depth=8, prioritize_routed=True, apply_probs_before_fc2=True,
        fuse_token_permute=True, fuse_token_unpermute=True, transport_engine='udma', udma_dual_qp=True,
        pair_peer_puts=True, device_replica_planner=True, fuse_route_metadata=True, device_route_token_bound=128,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8', input_replay_dtype='mxfp8',
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True, reduction_cores=64,
        backward_schedule=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing='swiglu_grad_quant')),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    spec = replace(spec, ep_size=ep, num_cube_cores=ep, num_experts=ep * home, top_k=top_k, reduction_cores=2 * ep)
    assert use_balanced_indexed_push(spec, 8)
    assert not use_balanced_indexed_push(spec, 4)
    assert use_balanced_indexed_push(replace(spec, ready_depth=4), 8)
    assert not use_balanced_indexed_push(replace(spec, ready_depth=1), 8)
    for size in (2, 4, 6, 9, 27, 31):
        incompatible = replace(spec, ep_size=size, num_cube_cores=size, num_experts=size * home,
                               reduction_cores=2 * size, rank_id=0)
        assert not use_balanced_indexed_push(incompatible, 8)
    assert use_balanced_indexed_push(replace(spec, top_k=4), 8)
    for change in ({"reduction_cores": 1}, {"input_replay_dtype": "bf16"},
                   {"compute_split": 256}, {"backward_schedule": None}, {"indexed_moonep": True}):
        assert not use_balanced_indexed_push(replace(spec, **change), 8)

    spec = replace(spec, balanced_indexed_push=True, num_experts=ep * (home + guests),
                   indexed_home_experts=home, early_replay_quant_experts=home)
    forward = build_mxfp8_runtime(spec, forward=True)
    shared = share_forward_tail(forward, spec)
    assert shared.config.schedule_info['vector_tasks_moved'] == 2 * ep
    assert bytes(shared.config.all_tasks) == bytes(forward.config.all_tasks)
    assert bytes(shared.config.all_event_num_triggers) == bytes(forward.config.all_event_num_triggers)
    backward = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    scheduled = finalize_backward_vector_schedule(backward, spec)
    moved = (home + guests - 2) if fp32 else (home + guests) // 2
    assert scheduled.config.schedule_info['vector_tasks_moved'] == ep * moved
    cfg = with_home_queues(scheduled, spec).config
    assert serialize_runtime_config(cfg)
    assert bytes(cfg.all_tasks) == bytes(backward.config.all_tasks)
    assert bytes(cfg.all_event_num_triggers) == bytes(backward.config.all_event_num_triggers)
    ranges = task_ranges(backward.graph)
    restored, push = {}, set()
    for lane, queue in enumerate(cfg.worker_queues[ep:]):
        for tid in cfg.vector_task_indices[queue.begin:queue.end:queue.stride]:
            if tid in ranges['backward_restore_dx']:
                assert lane not in restored
                restored[lane] = tid
            if tid in ranges['dispatch'] or tid in ranges['restore_input_dispatch']:
                task = cfg.all_tasks[tid]
                expert = task.task_index // (task.task_split_num // spec.num_experts)
                peer, slot = divmod(expert, spec.local_experts)
                replay = tid in ranges['restore_input_dispatch']
                offset = ep // 2 if fp32 and slot % 2 == int(replay) else 0
                assert lane == 2 * ((peer - rank + offset) % ep) + 1
                assert tid not in push
                push.add(tid)
    assert push == set(ranges['dispatch']).union(ranges['restore_input_dispatch'])
    assert set(restored.values()) == set(ranges['backward_restore_dx'])
    # The second team starts on odd worker 3. Four teams need workers through 25.
    excluded = {0, 2, 4, 6, *range(3, 27 if 2 * ep >= 26 else 11, 2)}
    assert set(range(2 * ep)) - restored.keys() == excluded
    for lane in excluded:
        queue = cfg.worker_queues[ep + lane]
        tasks = cfg.vector_task_indices[queue.begin:queue.end:queue.stride]
        assert set(tasks).isdisjoint(ranges['routed_cube_done'])


@pytest.mark.parametrize("ep,home,top_k,tokens", [(8, 4, 2, 1570), (16, 10, 4, 8193), (32, 8, 8, 8192)])
def test_indexed_policy_independent_capabilities(ep, home, top_k, tokens):
    """Quota producers, tight filling and ordering have separate requirements."""
    spec = SimpleNamespace(indexed_moonep=False, ep_size=ep, num_experts=home * ep, num_cube_cores=ep,
                           forward_dispatch_dtype="mxfp8", top_k=top_k)
    placement = SimpleNamespace(indexed_policy=2, indexed_tight_fill=3, sort_fwd_dispatch=True,
                                sort_fwd_combine=False, sort_fwd_cube=True)
    binding = SimpleNamespace(pack_mask=0)
    ordering = (3 << 25) | (1 << 27) | (1 << 29)
    assert _slot_policy_mask(spec, placement, binding, tokens) == (2 << 21) | ordering
    spec.num_cube_cores = 1
    assert _slot_policy_mask(spec, placement, binding, tokens) == ordering
    spec.indexed_moonep = True
    assert _slot_policy_mask(spec, placement, binding, tokens) == 0

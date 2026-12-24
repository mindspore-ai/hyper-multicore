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
"""Protect explicit schedule selection and normal/profile queue identity."""

# The assertions verify internal ownership and the native ABI.
# pylint: disable=protected-access
from contextlib import closing, nullcontext
from dataclasses import replace
import json
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions
from hyper_multicore.experimental import (
    CubeScheduleOptions, HotReplicaPlanner, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore.modules.mega_moe import preset
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.indexed.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.schedule import (
    describe_schedule_policy, explain_schedule, list_schedule_policies, validate_schedule_options,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.resources import _MegaMoeExecutionResources
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.backends.bf16 import resources as bf16
from hyper_multicore.scheduler.config import EVENT_PAIR_FLAG, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.alltoall import ShmemTaskPartition


@pytest.mark.parametrize('options,message', [
    (MegaMoeSchedulerOptions(forward={}), "must be PhaseScheduleOptions"),
    (MegaMoeSchedulerOptions(backward=PhaseScheduleOptions(cube="builder_order")), "CubeScheduleOptions"),
    (MegaMoeSchedulerOptions(forward=PhaseScheduleOptions(cube=CubeScheduleOptions(order="token_wave"))), "order"),
    (MegaMoeSchedulerOptions(backward=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="always"))), "comm_aiv_work_sharing"),
    (MegaMoeSchedulerOptions(forward=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant"))), "backward plan"),
    (MegaMoeSchedulerOptions(policy="token_wave", forward=PhaseScheduleOptions(
        cube=CubeScheduleOptions(order="builder_order"))), "joint Cube/Vector"),
])
def test_phase_schedule_rejects_invalid_overrides(options, message):
    """Reject unsupported phase or worker options while keeping the old joint policies."""
    with pytest.raises((TypeError, ValueError), match=message):
        validate_schedule_options(options)


def test_aiv_bound_matches_explicit_options(monkeypatch):
    """A sparse model configuration must match the explicitly tuned EP32 executor."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
    tuning = MegaMoeTuningOptions(route_mode="bounded_device", device_route_token_bound=8192)
    model = {
        "hidden_size": 3584, "intermediate_size": 1792, "num_experts": 256, "top_k": 8, "precision": "mxfp8",
        "shared_intermediate_size": 1792, "recompute_options": MegaMoeRecomputeOptions(permute=True, activation=True),
    }
    scheduler = MegaMoeSchedulerOptions(
        priority=MegaMoePriorityOptions(shared={"forward": "down", "backward": "dx"}),
        early_replay_quant_experts=2,
        backward=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
    )
    manual = replace(tuning, dispatch_mode="push", forward_dispatch_dtype="mxfp8", fuse_route_metadata=True,
                     device_route_receive_factor=1.25, scheduler=scheduler)
    with (
        patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=32),
        closing(MegaMoeExperts(**model, numerics_options=numerics, tuning_options=tuning)) as implicit,
        closing(MegaMoeExperts(**model, preset=None, tuning_options=manual,
                               numerics_options=replace(numerics, token_reduction="expert_order_fp32"))) as explicit,
        closing(MegaMoeExperts(**model, preset=None, numerics_options=numerics, tuning_options=tuning)) as base,
    ):
        assert implicit._resource_group.specification == explicit._resource_group.specification
        MegaMoeExperts.share_execution_resources([implicit, explicit])
        spec = base._resource_group.specification
        assert (spec["dispatch_mode"], spec["forward_dispatch_dtype"]) == ("pull", "bf16")
        assert base.token_reduction == "default"
        assert not spec["fuse_route_metadata"] and spec["device_route_receive_factor"] == 1.25
        assert spec["shared_stage_endpoints"] == (None, None)
        assert spec["early_replay_quant_experts"] == 0 and spec["backward_schedule"] is None


def test_aiv_bound_respects_explicit_base_values(monkeypatch):
    """Opting out of individual defaults keeps the other preset choices."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    scheduler = MegaMoeSchedulerOptions(priority=MegaMoePriorityOptions(shared={}), early_replay_quant_experts=0)
    tuning = MegaMoeTuningOptions(
        dispatch_mode="pull", forward_dispatch_dtype="bf16", scheduler=scheduler,
        route_mode="bounded_device", fuse_route_metadata=False, device_route_receive_factor=1.0,
    )
    with closing(MegaMoeExperts(
        hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, precision="mxfp8",
        shared_intermediate_size=128, recompute_options=MegaMoeRecomputeOptions(permute=True),
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, token_reduction="default"),
        tuning_options=tuning,
    )) as layer:
        spec = layer._resource_group.specification
        assert (spec["dispatch_mode"], spec["forward_dispatch_dtype"]) == ("pull", "bf16")
        assert layer.token_reduction == "default"
        assert not spec["fuse_route_metadata"] and spec["device_route_receive_factor"] == 1.0
        assert spec["shared_stage_endpoints"] == (None, None)
        assert spec["early_replay_quant_experts"] == 0
        assert spec["backward_schedule"].vector.comm_aiv_work_sharing == "swiglu_grad_quant"


def test_preset_payloads_and_windows_are_configurable(monkeypatch):
    """Changing YAML defaults must affect omitted fields only, including BF16 and False overrides."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    alternative = preset._make_preset(numerics_options={}, tuning_options={
        "forward_dispatch_dtype": "mxfp8",
        "backward_dispatch_dtype": "mxfp8", "input_replay_dtype": "mxfp8", "dispatch_split": 512, "combine_split": 256,
        "scheduler": {"queue_ready_lookahead": 4, "priority": {"routed": False}},
    })
    tuning = MegaMoeTuningOptions(backward_dispatch_dtype="bf16", combine_split=4096)
    with (
        patch.object(preset, "_load_preset", return_value=alternative),
        closing(MegaMoeExperts(
            hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, precision="mxfp8",
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
            recompute_options=MegaMoeRecomputeOptions(permute=True), tuning_options=tuning,
        )) as layer,
    ):
        spec = layer._resource_group.specification
        assert (spec["backward_dispatch_dtype"], spec["input_replay_dtype"]) == ("bf16", "mxfp8")
        assert (spec["dispatch_split"], spec["combine_split"]) == (512, 4096)
        assert spec["ready_depth"] == 4 and not spec["prioritize_routed"]


def test_preset_is_cached_outside_forward(monkeypatch):
    """Load once across constructors. No preset resolution is permitted in forward."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    model = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 4, "top_k": 2, "precision": "mxfp8",
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
    }
    preset._load_preset.cache_clear()
    with pytest.raises(ValueError, match="Unknown MegaMoE preset"):
        MegaMoeExperts(**model, preset="unknown")
    with closing(MegaMoeExperts(**model, preset=None)):
        assert preset._load_preset.cache_info().misses == 0
    with (
        closing(MegaMoeExperts(**model)) as layer,
        closing(MegaMoeExperts(**model, preset="aiv_bound")),
        patch.object(layer, "_prepare_invocation", return_value=nullcontext((None, None, None, None))),
        patch.object(layer._backend, "forward"),
        patch("hyper_multicore.modules.mega_moe.configuration.resolve_preset", side_effect=AssertionError),
    ):
        assert preset._load_preset.cache_info().misses == 1
        for _ in range(3):
            layer.forward(None, None, None, expert_weights=())


def test_empty_phase_overrides_inherit_defaults():
    """An explicitly empty phase has the same resource identity as the default."""
    options = MegaMoeSchedulerOptions(forward=PhaseScheduleOptions(), backward=PhaseScheduleOptions())
    assert validate_schedule_options(options) == validate_schedule_options(None)


def test_swiglu_grad_quant_rejects_bf16_math():
    """The new placement is supported for whole-expert MXFP8 backward only."""
    options = MegaMoeSchedulerOptions(backward=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")))
    with pytest.raises(ValueError, match="requires staged backward"):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=4, top_k=2,
                       tuning_options=MegaMoeTuningOptions(scheduler=options))


def test_phase_schedule_separates_resources_and_lifecycle(monkeypatch):
    """The immutable phase plan participates in resource identity."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    phase = PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="default"))
    options = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 4, "top_k": 2, "precision": "mxfp8"}
    options["numerics_options"] = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
    with closing(MegaMoeExperts(**options)) as base:
        with closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(
                scheduler=MegaMoeSchedulerOptions(backward=phase)))) as changed:
            assert base._resource_group is not changed._resource_group
            backward = base._resource_group.specification["backward_schedule"]
            assert backward.vector.comm_aiv_work_sharing == "swiglu_grad_quant"
            assert changed._resource_group.specification["backward_schedule"] is None
    resources = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resources.placement = None
    resources.spec = MegaMoeSpec(128, 512, 128, 4, 2, None, 1024, 1, None, 0, 4)
    before = resources.lifecycle_signature()
    resources.spec = replace(resources.spec, backward_schedule=phase)
    assert resources.lifecycle_signature() != before


def test_replay_receive_participates_in_allocation_identity():
    """All ranks must bind the same symmetric receive planes before the first allocation."""
    resources = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resources.placement = None
    resources.spec = MegaMoeSpec(128, 512, 128, 4, 2, None, 1024, 2, None, 0, 4)
    before = resources.lifecycle_signature()
    resources.spec = replace(resources.spec, separate_replay_receive=True)
    assert resources.lifecycle_signature() != before
    votes = []

    def gather(output: list, value: tuple, **_kwargs: object) -> None:
        """Model the peer retaining the first allocation specification."""
        votes.append(value)
        output[:] = [value, votes[0]]

    with patch("hyper_multicore.modules.mega_moe.resources.dist.all_gather_object", side_effect=gather):
        resources._agree_distributed_configuration(({},), True, None)
        with pytest.raises(ValueError, match="configurations differ"):
            resources._agree_distributed_configuration(({"separate_replay_receive": True},), True, None)


@pytest.mark.parametrize("dispatch", ["push", "pull"])
def test_mxfp8_replica_keeps_its_backward_queues(dispatch):
    """Ordinary MX defaults must not become explicit overrides on the replica path."""
    tuning = MegaMoeTuningOptions(dispatch_mode=dispatch, route_mode="bounded_device", device_route_token_bound=4096,
                                  device_route_receive_factor=2.0, expert_placement=HotReplicaPlanner())
    options = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 24, "top_k": 8, "precision": "mxfp8",
        "numerics_options": MegaMoeNumericsOptions(partial_weight_grad_dtype="float32"),
        "recompute_options": MegaMoeRecomputeOptions(permute=True, activation=True),
    }
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=4):
        with closing(MegaMoeExperts(**options, tuning_options=tuning)) as layer:
            spec = layer._resource_group.specification
            assert spec["backward_schedule"] is None and spec["early_replay_quant_experts"] == 0
            assert spec["fuse_route_metadata"] is False and spec["max_receive_rows"] == 65536
        phase = PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant"))
        override = replace(tuning, scheduler=MegaMoeSchedulerOptions(backward=phase))
        with pytest.raises(ValueError, match="without custom schedules"):
            MegaMoeExperts(**options, tuning_options=override)


def test_phase_schedule_requires_ep_agreement():
    """Converge differences before allocating symmetric memory."""
    resources = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resources.spec = SimpleNamespace(ep_size=2, ep_group=None, expert_weight_layout='EIO', architecture=3510)
    phase = PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant"))

    def gather(reports: list, value: tuple, **_kwargs: object) -> None:
        manifest, has_ub, failure = value
        fields = manifest[-1][0]
        assert fields.count(phase) == 1
        peer = tuple(None if field == phase else field for field in fields)
        reports[:] = [value, ((*manifest[:-1], (peer,)), has_ub, failure)]

    with patch('hyper_multicore.modules.mega_moe.resources.dist.all_gather_object', side_effect=gather):
        with pytest.raises(ValueError, match='configurations differ'):
            resources._validate_distributed_configuration(({'backward_schedule': phase},))


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("role", ["cube", "vector"])
def test_phase_order_isolation(direction, role):
    """Changing one role preserves descriptors and the other phase's serialized plan."""
    phase = PhaseScheduleOptions(**{role: (CubeScheduleOptions if role == "cube" else VectorScheduleOptions)(
        order="builder_order")})
    baseline = MegaMoeSpec(128, 512, 128, 8, 2, None, 1024, 2, None, 0, 4,
        precision="mxfp8", architecture=3510, dispatch_mode="pull", ready_depth=8)
    changed = replace(baseline, **{f"{direction}_schedule": phase})
    for current in ("forward", "backward"):
        a = build_mxfp8_runtime(baseline, forward=current == "forward")
        b = build_mxfp8_runtime(changed, forward=current == "forward")
        payloads = [serialize_runtime_config(runtime.config) for runtime in (a, b)]
        assert bytes(a.config.all_tasks) == bytes(b.config.all_tasks)
        assert bytes(a.config.all_event_num_triggers) == bytes(b.config.all_event_num_triggers)
        if current != direction:
            assert payloads[0] == payloads[1]
        else:
            assert b.config.schedule_info[f"{role}_order"] == "builder_order"
            assert b.config.schedule_info[f"{'vector' if role == 'cube' else 'cube'}_order"] == "two_expert_pipeline"
            # The other resource's execution order is unchanged within the selected phase.
            if role == "cube":
                assert bytes(a.config.vector_task_indices) == bytes(b.config.vector_task_indices)
            else:
                assert bytes(a.config.cube_task_indices) == bytes(b.config.cube_task_indices)


@pytest.mark.parametrize('dispatch_mode', ['pull', 'push'])
@pytest.mark.parametrize('top_k', [512, 513])
@pytest.mark.parametrize('preweight', [True, False])
def test_mxfp8_output_restore_limit_before_binding(dispatch_mode, top_k, preweight, monkeypatch):
    """Check both indexed directions at the output restoration limit."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    options = {
        "hidden_size": 64, "intermediate_size": 64, "num_experts": 640, "top_k": top_k, "precision": "mxfp8",
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=preweight),
        "recompute_options": MegaMoeRecomputeOptions(permute=True),
        "tuning_options": MegaMoeTuningOptions(
            dispatch_mode=None if dispatch_mode == 'pull' else 'push',
            forward_dispatch_dtype='bf16' if not preweight or dispatch_mode == 'pull' else 'mxfp8',
        ),
    }
    if preweight and top_k == 513:
        with pytest.raises(ValueError, match="top_k <= 512 for output restoration"):
            MegaMoeExperts(**options)
    else:
        layer = MegaMoeExperts(**options)
        try:
            assert layer._resource_group.specification['fuse_token_unpermute'] is preweight
        finally:
            layer.close()


def test_only_implemented_policies_are_available():
    """Expose only the implemented scheduling policies."""
    assert list_schedule_policies() == ('two_expert_pipeline', 'builder_order', 'token_wave')
    assert describe_schedule_policy('two_expert_pipeline')['transport_fifo']
    with pytest.raises(ValueError, match='Unknown'):
        validate_schedule_options(MegaMoeSchedulerOptions(policy='half16'))


@pytest.mark.parametrize('value', [-1, True, 1.5, '3', 'first_expert'])
def test_early_replay_quant_experts_rejects_invalid_counts(value):
    with pytest.raises(ValueError, match='early_replay_quant_experts'):
        validate_schedule_options(MegaMoeSchedulerOptions(early_replay_quant_experts=value))


@pytest.mark.parametrize('precision,replay,lookahead,policy', [
    ('bf16', False, 8, None), ('mxfp8', False, 8, None),
    ('mxfp8', True, 8, 'token_wave'),
])
def test_early_replay_quant_experts_requires_whole_expert_routed_replay(precision, replay, lookahead, policy):
    with pytest.raises(ValueError, match='early_replay_quant_experts requires'):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, precision=precision,
                       recompute_options=MegaMoeRecomputeOptions(permute=replay),
                       tuning_options=MegaMoeTuningOptions(dispatch_mode='pull', scheduler=MegaMoeSchedulerOptions(
                           policy=policy, queue_ready_lookahead=lookahead, early_replay_quant_experts=3)))


@pytest.mark.parametrize("depth", [1, 2, 4, 16, 256])
def test_early_replay_quant_experts_preserves_base_window(depth):
    """Early X columns only resize the local replay queue, not the public window."""
    scheduler = MegaMoeSchedulerOptions(queue_ready_lookahead=depth, early_replay_quant_experts=2)
    options = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 4, "top_k": 2, "precision": "mxfp8",
        "recompute_options": MegaMoeRecomputeOptions(permute=True),
    }
    with closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(scheduler=scheduler))) as model:
        spec = model._resource_group.specification
        assert spec["prioritize_routed"] and spec["ready_depth"] == depth
    disabled = replace(scheduler, priority=MegaMoePriorityOptions(routed=False))
    with pytest.raises(ValueError, match="early_replay_quant_experts requires"):
        MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(scheduler=disabled))


def test_early_replay_quant_experts_separates_resource_groups(monkeypatch):
    """Check the early replay expert count separates resource groups."""
    monkeypatch.setattr('hyper_multicore.modules.mega_moe.module._resolve_ep_size', lambda _: 64)
    layers = [MegaMoeExperts(hidden_size=3584, intermediate_size=1792, num_experts=256, top_k=8,
                            precision='mxfp8', recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True),
                            tuning_options=MegaMoeTuningOptions(dispatch_mode='pull', scheduler=MegaMoeSchedulerOptions(
                                queue_ready_lookahead=8, early_replay_quant_experts=count)))
              for count in (0, 2, 3)]
    try:
        assert len({id(layer._resource_group) for layer in layers}) == 3
        assert [layer._resource_group.specification['early_replay_quant_experts'] for layer in layers] == [0, 2, 3]
    finally:
        for layer in layers:
            layer.close()


def test_early_replay_quant_experts_must_agree_across_ep_ranks():
    """Check the early replay expert count must agree across ep ranks."""
    resources = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resources.spec = SimpleNamespace(ep_size=2, ep_group=None, expert_weight_layout='EIO', architecture=3510)
    def gather(manifests: list, value: tuple, **_kwargs: object) -> None:
        """Supply a peer with a different replay policy before allocation."""
        manifest, has_ub, failure = value
        fields = manifest[-1][0]
        assert 2 in fields
        peer_fields = tuple(3 if item == 2 else item for item in fields)
        peer = (*manifest[:-1], (peer_fields,))
        manifests[:] = [value, (peer, has_ub, failure)]
    with patch('hyper_multicore.modules.mega_moe.resources.dist.all_gather_object', side_effect=gather):
        with pytest.raises(ValueError, match='configurations differ'):
            resources._validate_distributed_configuration(({'early_replay_quant_experts': 2},))


@pytest.mark.parametrize("route_mode", ["exact", "bounded_device"])
@pytest.mark.parametrize("before_fc2, transport, expected", [
    (True, "mte_udma", True), (False, "mte_udma", False), (True, "mte", False),
])
def test_permutation_fusion_follows_effective_capability(monkeypatch, route_mode, before_fc2, transport, expected):
    """Select indexed routing only when the configured math and transport support it."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", transport)
    with closing(MegaMoeExperts(
        hidden_size=7168, intermediate_size=2560, num_experts=64, top_k=8, precision="mxfp8",
        tuning_options=MegaMoeTuningOptions(dispatch_mode="pull", route_mode=route_mode),
        numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2),
    )) as layer:
        spec = layer._resource_group.specification
        assert (spec["fuse_token_permute"], spec["fuse_token_unpermute"]) == (expected, expected)
        assert spec["route_mode"] == route_mode
        assert spec["forward_dispatch_dtype"] == ("mxfp8" if expected else "bf16")
        assert layer.token_reduction == ("expert_order_fp32" if expected else "default")
        assert spec["fuse_route_metadata"] == (expected and route_mode == "bounded_device")


@pytest.mark.parametrize("name", ["fuse_token_permute", "fuse_token_unpermute"])
def test_permutation_fusion_has_no_public_toggle(name):
    with pytest.raises(TypeError, match=name):
        MegaMoeTuningOptions(**{name: True})


@pytest.mark.parametrize('mode, dtype, before_fc2, replay, engine, error', [
    ('pull', 'bf16', False, False, 'mte', None),
    ('push', 'bf16', True, False, 'mte_udma', None),
    ('push', 'bf16', True, True, 'mte', 'indexed Push'),
    ('push', 'bf16', False, True, 'mte_udma', 'indexed Push'),
    ('pull', 'mxfp8', True, True, 'mte_udma', None),
    ('push', 'mxfp8', True, True, 'mte_udma', None),
    ('push', 'mxfp8', False, True, 'mte_udma', 'requires MXFP8'),
    ('push', 'mxfp8', True, False, 'mte_udma', None),
    ('pull', 'mxfp8', True, False, 'mte_udma', None),
    ('pull', 'mxfp8', True, True, 'mte', 'requires MXFP8'),
    ('pull', 'fp16', True, True, 'mte_udma', 'forward_dispatch_dtype'),
])
def test_forward_dispatch_dtype_configuration(monkeypatch, mode, dtype, before_fc2, replay, engine, error):
    """Check forward dispatch dtype configuration."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', engine)
    options = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 4, "top_k": 2, "precision": 'mxfp8',
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2),
        "recompute_options": MegaMoeRecomputeOptions(permute=replay),
        "tuning_options": MegaMoeTuningOptions(
            dispatch_mode=mode, route_mode='bounded_device',
            forward_dispatch_dtype=dtype, scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=8),
        ),
    }
    if error:
        with pytest.raises(ValueError, match=error):
            MegaMoeExperts(**options)
        return
    layer = MegaMoeExperts(**options)
    try:
        spec = layer._resource_group.specification
        assert spec['dispatch_mode'] == mode and spec['forward_dispatch_dtype'] == dtype
        if mode == 'push':
            assert spec['fuse_token_permute'] and spec['fuse_token_unpermute']
            assert spec['prioritize_routed'] is replay
    finally:
        layer.close()


@pytest.mark.parametrize('mode,forward,backward,error', [
    ('pull', 'bf16', 'mxfp8', None),
    ('push', 'bf16', 'mxfp8', None),
    ('pull', 'mxfp8', 'fp16', 'backward_dispatch_dtype'),
    ('pull', 'mxfp8', 'mxfp8', None),
    ('push', 'mxfp8', 'mxfp8', None),
])
def test_backward_dispatch_dtype_configuration(monkeypatch, mode, forward, backward, error):
    """Check backward dispatch dtype configuration."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    options = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 4, "top_k": 2, "precision": 'mxfp8',
                   "recompute_options": MegaMoeRecomputeOptions(permute=True),
                   "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
                   "tuning_options": MegaMoeTuningOptions(dispatch_mode=mode, route_mode='bounded_device',
                                                       forward_dispatch_dtype=forward,
                                     backward_dispatch_dtype=backward)}
    if error:
        with pytest.raises(ValueError, match=error):
            MegaMoeExperts(**options)
        return
    layer = MegaMoeExperts(**options)
    try:
        assert layer._resource_group.specification['backward_dispatch_dtype'] == 'mxfp8'
    finally:
        layer.close()


@pytest.mark.parametrize('policy', ['two_expert_pipeline', 'token_wave'])
def test_invalid_transport_without_input_replay(monkeypatch, policy):
    """A requested MX input replay requires permutation recomputation."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    tuning = MegaMoeTuningOptions(dispatch_mode='pull', forward_dispatch_dtype='mxfp8',
                                  backward_dispatch_dtype='bf16', input_replay_dtype='mxfp8',
                                  scheduler=MegaMoeSchedulerOptions(policy=policy))
    with pytest.raises(ValueError, match="input replay requires permute=True"):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, precision='mxfp8',
                       numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True), tuning_options=tuning)


@pytest.mark.parametrize('mode', ['push', 'pull'])
@pytest.mark.parametrize('forward,backward', [('mxfp8', 'bf16'), ('bf16', 'mxfp8'), ('bf16', 'bf16')])
def test_wave_transport_independent_of_replay(monkeypatch, mode, forward, backward):
    """A Wave can save columns and choose each indexed transport precision independently."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    tuning = MegaMoeTuningOptions(dispatch_mode=mode, forward_dispatch_dtype=forward,
                                  backward_dispatch_dtype=backward,
                                  scheduler=MegaMoeSchedulerOptions(policy='token_wave'))
    layer = MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=4, top_k=2, precision='mxfp8',
                           numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True), tuning_options=tuning)
    try:
        spec = layer._resource_group.specification
        assert spec['fuse_token_permute'] and spec['compute_split'] == 256
        assert (spec['forward_dispatch_dtype'], spec['backward_dispatch_dtype']) == (forward, backward)
        assert not spec['recompute'].permute
    finally:
        layer.close()


@pytest.mark.parametrize('forward,replay,error', [
    ('bf16', 'mxfp8', 'requires MXFP8 forward Dispatch'), ('mxfp8', 'fp16', 'input_replay_dtype'),
    ('mxfp8', 'mxfp8', None),
])
def test_input_replay_dtype_is_independent_of_dy(monkeypatch, forward, replay, error):
    """Check X replay precision independently of the default BF16 dY transport."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    tuning = MegaMoeTuningOptions(dispatch_mode='pull',
                                  forward_dispatch_dtype=forward, input_replay_dtype=replay)
    options = {
        'hidden_size': 512, 'intermediate_size': 128, 'num_experts': 4, 'top_k': 2, 'precision': 'mxfp8',
        'recompute_options': MegaMoeRecomputeOptions(permute=True),
        'numerics_options': MegaMoeNumericsOptions(apply_probs_before_fc2=True),
        'tuning_options': tuning,
    }
    if error:
        with pytest.raises(ValueError, match=error):
            MegaMoeExperts(**options)
        return
    layer = MegaMoeExperts(**options)
    try:
        spec = layer._resource_group.specification
        assert (spec['backward_dispatch_dtype'], spec['input_replay_dtype']) == ('bf16', 'mxfp8')
    finally:
        layer.close()


@pytest.mark.parametrize('split, expected', [(None, 256), (256, 256), (512, 512)])
def test_token_wave_normalizes_compute_split(split, expected):
    """Check token wave normalizes compute split."""
    layer = MegaMoeExperts(
        hidden_size=7168, intermediate_size=3072, num_experts=56, top_k=6, precision='mxfp8',
        tuning_options=MegaMoeTuningOptions(dispatch_mode='pull', compute_split=split,
                                           scheduler=MegaMoeSchedulerOptions(policy='token_wave')),
    )
    try:
        assert layer._resource_group.specification['compute_split'] == expected
        assert not layer._resource_group.specification['pair_peer_puts']
    finally:
        layer.close()


@pytest.mark.parametrize('tuning, match', [
    (MegaMoeTuningOptions(compute_split=256), 'requires MegaMoE policy'),
    (MegaMoeTuningOptions(dispatch_mode='push', scheduler=MegaMoeSchedulerOptions(policy='token_wave')),
     'requires staged Pull'),
    (MegaMoeTuningOptions(dispatch_mode='pull', compute_split=384,
                          scheduler=MegaMoeSchedulerOptions(policy='token_wave')), '256 or 512'),
    (MegaMoeTuningOptions(dispatch_mode='pull', scheduler=MegaMoeSchedulerOptions(
        policy='token_wave', queue_ready_lookahead=0)), 'integer in'),
])
def test_token_wave_rejects_incompatible_tuning(tuning, match):
    """Check token wave rejects incompatible tuning."""
    with pytest.raises(ValueError, match=match):
        MegaMoeExperts(hidden_size=7168, intermediate_size=3072, num_experts=56, top_k=6,
                       precision='mxfp8', tuning_options=tuning)


def test_token_reduction_contract(monkeypatch):
    """Expert order requires indexed, preweighted MXFP8."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    args = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 8, "top_k": 4, "precision": "mxfp8"}
    ordered = MegaMoeNumericsOptions(apply_probs_before_fc2=True, token_reduction="expert_order_fp32")
    with pytest.raises(ValueError, match="token_reduction"):
        MegaMoeExperts(**args, numerics_options=MegaMoeNumericsOptions(token_reduction="invalid"))
    with pytest.raises(ValueError, match="preweighting"):
        MegaMoeExperts(**args, numerics_options=MegaMoeNumericsOptions(token_reduction="expert_order_fp32"))
    with closing(MegaMoeExperts(**args, numerics_options=ordered,
                                tuning_options=MegaMoeTuningOptions(dispatch_mode="push"))) as push:
        assert push.token_reduction == "expert_order_fp32"
    layer = MegaMoeExperts(**args, numerics_options=ordered)
    try:
        assert layer.token_reduction == "expert_order_fp32"
        assert MegaMoeNumericsOptions().token_reduction is None
    finally:
        layer.close()
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    with pytest.raises(ValueError, match="UDMA"):
        MegaMoeExperts(**args, numerics_options=ordered)


def test_token_wave_accepts_pre_fc2_weighting():
    tuning = MegaMoeTuningOptions(dispatch_mode='pull',
                                  scheduler=MegaMoeSchedulerOptions(policy='token_wave'))
    layer = MegaMoeExperts(hidden_size=7168, intermediate_size=3072, num_experts=56, top_k=6,
                           precision='mxfp8', tuning_options=tuning,
                           numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True))
    try:
        assert layer.apply_probs_before_fc2
    finally:
        layer.close()


def test_only_explicit_options_apply(monkeypatch):
    """Check that scheduler choices are explicit and scoped to the instance."""
    monkeypatch.setenv("HYPER_MULTICORE_MEGAMOE_READY_DEPTH", "1")
    assert validate_schedule_options(None).queue_ready_lookahead == 8
    options = MegaMoeSchedulerOptions(queue_ready_lookahead=8)
    layer = MegaMoeExperts(hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
                           tuning_options=MegaMoeTuningOptions(scheduler=options))
    try:
        assert layer._resource_group.specification['ready_depth'] == 8
        assert layer._resource_group.specification['schedule_policy'] == 'auto'
        with pytest.raises(AttributeError):
            layer.precision = 'mxfp8'
    finally:
        layer.close()


def test_prioritize_shared_snapshots_endpoints_in_direction_order():
    """Check prioritize shared snapshots endpoints in direction order."""
    priority = {'backward': 'da', 'forward': 'up'}
    layer = MegaMoeExperts(
        hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
        precision='mxfp8', shared_intermediate_size=64,
        recompute_options=MegaMoeRecomputeOptions(permute=True),
        tuning_options=MegaMoeTuningOptions(scheduler=MegaMoeSchedulerOptions(
            priority=MegaMoePriorityOptions(shared=priority, routed=False),
        )),
    )
    try:
        priority.clear()
        assert layer._resource_group.specification['shared_stage_endpoints'] == ('up', 'da')
        assert not layer._resource_group.specification['prioritize_routed']
    finally:
        layer.close()


@pytest.mark.parametrize('priority, expected', [
    (None, (None, None)),
    ({}, (None, None)),
    ({'forward': 'quant_x'}, ('quant_x', None)),
    ({'backward': 'quant_dy'}, (None, 'quant_dy')),
])
def test_prioritize_shared_uses_tail_for_omitted_directions(priority, expected):
    """Check prioritize shared uses tail for omitted directions."""
    scheduler = MegaMoeSchedulerOptions(priority=MegaMoePriorityOptions(shared=priority))
    layer = MegaMoeExperts(
        hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
        precision='mxfp8', shared_intermediate_size=64,
        tuning_options=MegaMoeTuningOptions(scheduler=scheduler),
    )
    try:
        assert layer._resource_group.specification['shared_stage_endpoints'] == expected
    finally:
        layer.close()


@pytest.mark.parametrize('priority, endpoints', [({}, (None, None)), ({'forward': 'up'}, ('up', None)),
                                                ({'forward': 'down', 'backward': 'dx'}, ('down', 'dx'))])
def test_token_wave_resolves_shared_priority(priority, endpoints):
    """Check token wave resolves shared priority."""
    options = MegaMoeTuningOptions(dispatch_mode='pull', scheduler=MegaMoeSchedulerOptions(
        policy='token_wave', priority=MegaMoePriorityOptions(shared=priority)))
    kwargs = {"hidden_size": 7168, "intermediate_size": 3072, "num_experts": 56, "top_k": 6,
                  "precision": 'mxfp8', "shared_intermediate_size": 3072, "tuning_options": options,
                  "recompute_options": MegaMoeRecomputeOptions(permute=True)}
    layer = MegaMoeExperts(**kwargs)
    try:
        assert layer._resource_group.specification['shared_stage_endpoints'] == endpoints
        assert layer._resource_group.specification['prioritize_routed']
    finally:
        layer.close()


@pytest.mark.parametrize('priority, shared, error, match', [
    ([], 64, TypeError, 'must map'),
    ({'sideways': 'up'}, 64, ValueError, 'Unknown scheduler.priority.shared direction'),
    ({'backward': 'up'}, 64, ValueError, r"backward stage 'up'"),
    ({'forward': 'tail'}, 64, ValueError, r"forward stage 'tail'"),
    ({'forward': 'up'}, None, ValueError, 'requires an enabled MXFP8 shared expert'),
])
def test_invalid_prioritize_shared_fails_on_construction(priority, shared, error, match):
    """Reject unsupported shared stages and missing shared experts."""
    scheduler = MegaMoeSchedulerOptions(priority=MegaMoePriorityOptions(shared=priority))
    with pytest.raises(error, match=match):
        MegaMoeExperts(
            hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
            precision='mxfp8', shared_intermediate_size=shared,
            tuning_options=MegaMoeTuningOptions(scheduler=scheduler),
        )


def test_wave_ignores_public_lookahead_after_validation():
    """Normalize distinct legal Wave window values before configuring resources."""
    assert describe_schedule_policy("token_wave")["queue_ready_lookahead"] is None
    normalized = [
        validate_schedule_options(MegaMoeSchedulerOptions(policy="token_wave", queue_ready_lookahead=value))
        for value in (1, 8, 256)
    ]
    assert all(item.queue_ready_lookahead == 8 for item in normalized)
    assert normalized[0] == normalized[1] == normalized[2]


@pytest.mark.parametrize('value', [True, -1, 0, 257, 1.0, '8'])
def test_unsupported_lookahead_rejected(value):
    """Reject values outside the allowed lookahead set."""
    with pytest.raises(ValueError, match='integer in'):
        validate_schedule_options(MegaMoeSchedulerOptions(queue_ready_lookahead=value))


@pytest.mark.parametrize('priority, match', [
    ({"routed": False}, r'scheduler\.priority must be MegaMoePriorityOptions'),
    (MegaMoePriorityOptions(routed='on'), r'scheduler\.priority\.routed must be a boolean'),
])
def test_priority_rejects_invalid_types(priority, match):
    """Reject invalid priority values through the public scheduler options."""
    with pytest.raises(TypeError, match=match):
        validate_schedule_options(MegaMoeSchedulerOptions(priority=priority))


@pytest.mark.parametrize('precision,dispatch_mode,lookahead,permute,activation,overrides,expected', [
    pytest.param('mxfp8', 'pull', 8, True, False, {}, True, id='input-replay'),
    pytest.param('mxfp8', 'pull', 8, True, True, {}, True, id='both-replays'),
    pytest.param('mxfp8', 'pull', 8, False, True, {}, False, id='activation-only'),
    pytest.param('mxfp8', 'pull', 8, False, False, {}, False, id='no-replay'),
    pytest.param('mxfp8', 'pull', 8, True, True,
                 {'priority': MegaMoePriorityOptions(routed=False)}, False, id='explicit-off'),
    pytest.param('mxfp8', 'pull', 8, True, False, {}, True, id='default-window'),
    pytest.param('mxfp8', 'pull', 8, True, False, {"policy": 'token_wave'}, True, id='token-wave-replay'),
    pytest.param('mxfp8', 'pull', 8, True, False,
                 {'policy': 'token_wave', 'priority': MegaMoePriorityOptions(routed=False)},
                 False, id='token-wave-explicit-off'),
    pytest.param('mxfp8', 'pull', 1, True, False, {}, False, id='head-only-window'),
    pytest.param('mxfp8', 'push', 8, True, False, {}, False, id='push'),
    pytest.param('bf16', 'pull', 8, False, False, {}, False, id='bf16'),
])
def test_routed_priority_is_effective_for_mxfp8_pull_input_replay(
    precision, dispatch_mode, lookahead, permute, activation, overrides, expected,
):
    """Check routed priority is effective for MXFP8 pull input replay."""
    scheduler = MegaMoeSchedulerOptions(queue_ready_lookahead=lookahead, **overrides)
    layer = MegaMoeExperts(
        hidden_size=64, intermediate_size=64, num_experts=4, top_k=2, precision=precision,
        recompute_options=MegaMoeRecomputeOptions(activation=activation, permute=permute),
        tuning_options=MegaMoeTuningOptions(dispatch_mode=dispatch_mode, scheduler=scheduler),
    )
    try:
        spec = layer._resource_group.specification
        assert spec['prioritize_routed'] is expected
        assert spec['ready_depth'] == lookahead
        # Post-FC2 weighting uses the base schedule even when routed priority is active.
        assert spec['early_replay_quant_experts'] == 0
        assert spec['fuse_route_metadata'] is False
        if precision == 'bf16' or overrides.get('policy') == 'token_wave':
            assert spec['backward_schedule'] is None
    finally:
        layer.close()


@pytest.mark.parametrize('options', [MegaMoeSchedulerOptions(lowering='compact'),
                                    MegaMoeSchedulerOptions(batch_experts=True),
                                    MegaMoeSchedulerOptions(nominal_schedule=True)])
def test_mx_rejects_unsupported_lowering_at_construction(options):
    """Reject unsupported MX lowering before device binding."""
    with pytest.raises(ValueError, match='dense per-expert lowering'):
        MegaMoeExperts(hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
                       precision='mxfp8', tuning_options=MegaMoeTuningOptions(scheduler=options))


def test_arch22_rejects_ineffective_explicit_options():
    """Reject scheduler choices without an implementation on arch22."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24)
    with pytest.raises(ValueError, match='Named MegaMoE schedule policies require NPU_ARCH=3510'):
        _build_runtime_artifacts(replace(spec, schedule_policy='builder_order'))
    with pytest.raises(ValueError, match='compact lowering is unavailable'):
        _build_runtime_artifacts(replace(spec, lowering='compact', dispatch_mode='pull'))


@pytest.mark.parametrize("compact_pull", [False, True])
def test_arch22_compact_get_descriptors_require_bound_pull_support(compact_pull):
    """Use runtime GET rows only for the qualified ascend910_93 Pull schedule."""
    spec = MegaMoeSpec(4096, 5120, 1792, 192, 8, None, 8192, 32, None, 0, 24,
                       dispatch_mode="pull", compact_pull=compact_pull)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    partition = ShmemTaskPartition.RUNTIME_ROWS if compact_pull else ShmemTaskPartition.FIXED_ROWS
    for config in (forward, backward):
        transfers = [task for task in config.all_tasks[:config.task_num]
                     if task.task_type == TaskType.TASK_SHMEM_GET_MEM]
        assert transfers
        assert all((task.extra_value_1 & ShmemTaskPartition.RUNTIME_ROWS) == partition for task in transfers)


def test_bf16_token_bucket_preserves_bound_lowering_options():
    """Keep BF16 lowering options when selecting a token bucket."""
    resources = bf16.BF16Resources.__new__(bf16.BF16Resources)
    resources.spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24,
                                 batch_experts=True, nominal_schedule=True)
    resources._token_capacity = 512
    resources._plans = {}
    with patch.object(bf16, 'build_mega_moe_plan', side_effect=lambda spec, _, **kwargs: SimpleNamespace(spec=spec)):
        plan = resources.plan_for_tokens(384, 'cpu')
        assert plan.spec.batch_experts and plan.spec.nominal_schedule
        assert resources.plan_for_tokens(384, 'cpu') is plan
        fused = resources.plan_for_tokens(384, 'cpu', replica_pipeline=True)
        assert not fused.spec.batch_experts and fused.spec.nominal_schedule
        assert resources.plan_for_tokens(384, 'cpu', replica_pipeline=True) is fused
        assert resources.plan_for_tokens(384, 'cpu') is plan


@pytest.mark.parametrize('lookahead', [None, 0, 8])
def test_arch22_compact_batched_plan_preserves_vector_ready_queues(lookahead):
    """Verify that compact batched plans retain arch22 vector queues."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24,
                       batch_experts=True, nominal_schedule=True, ready_depth=lookahead)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    for config in (forward, backward):
        assert config.queue_layout == 2
        assert all(q.ready_depth == 0 for q in config.worker_queues[:24])
        assert len(config.worker_queues[24:]) == 48
        assert all(q.ready_depth == (256 if lookahead is None else lookahead)
                   for q in config.worker_queues[24:])
        assert serialize_runtime_config(config)


@pytest.mark.parametrize('with_candidates', [False, True])
def test_explain_is_read_only_and_profile_uses_same_queues(with_candidates):
    """Check queue identity in schedule explanation and profiling."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       architecture=3510, transport_engine='udma', ready_depth=8, precision='mxfp8',
                       dispatch_split=512, combine_split=512)
    if with_candidates:
        spec = replace(spec, shared_intermediate_size=128, shared_stage_endpoints=('quant_x', None))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=False) if with_candidates else None
    plan = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    cfg = plan.config
    ordinary = explain_schedule(cfg)
    cfg.diagnostic_mode = 1
    profiled = explain_schedule(cfg)
    assert ordinary['queues'] == profiled['queues']
    assert ordinary['tasks'] == profiled['tasks']
    assert ordinary['plan_sha256'] == profiled['plan_sha256']
    assert ordinary['runtime_sha256'] != profiled['runtime_sha256']
    assert json.loads(json.dumps(profiled))['layout'] == 'explicit'
    assert any(queue.get('fifo_candidate_tasks') for queue in profiled['queues']) == with_candidates
    # Every odd communication-owner queue remains FIFO, even with math ready selection.
    assert all(queue['queue_ready_lookahead'] == 0 for queue in profiled['queues']
               if queue['kind'] == 'aiv' and queue['worker'] % 2)
    alternative = build_mxfp8_runtime(replace(spec, ready_depth=1), forward=True, shared_tilings=tilings)
    assert ordinary['queues'] != explain_schedule(alternative.config)['queues']


def test_explain_exports_both_dependencies_and_hashes_their_values():
    """Check explain exports both dependencies and hashes their values."""
    spec = MegaMoeSpec(512, 512, 128, 8, 2, None, 8192, 2, None, 0, 4,
                       architecture=3510, ready_depth=8, precision='mxfp8', dispatch_mode='pull',
                       recompute=MegaMoeRecomputeOptions(activation=True), prioritize_routed=True)
    cfg = build_mxfp8_runtime(spec, forward=False).config
    before = explain_schedule(cfg)
    tid = next(tid for tid, task in before['tasks'].items() if 'dependent_events' in task)
    pair = cfg.all_events[cfg.all_tasks[tid].dependent_event & ~EVENT_PAIR_FLAG]
    first, second = pair.first_event, pair.second_event
    assert first != second
    assert before['tasks'][tid]['dependent_events'] == [first, second]
    pair.second_event = first
    after = explain_schedule(cfg)
    assert after['tasks'][tid]['dependent_events'] == [first, first]
    assert after['queues'] == before['queues']
    assert after['plan_sha256'] != before['plan_sha256']


@pytest.mark.parametrize('precision,mode', [('bf16', 'push'), ('bf16', 'pull'),
                                           ('mxfp8', 'push'), ('mxfp8', 'pull')])
def test_builder_order_preserves_task_owners_events_and_transport(precision, mode):
    """Check that builder ordering preserves ownership and dependencies."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       precision=precision, dispatch_mode=mode, architecture=3510, transport_engine='udma',
                       dispatch_split=512, combine_split=512)

    def _configs(selected):
        if precision == 'bf16':
            _, fwd, _, bwd = _build_runtime_artifacts(selected)
            return fwd, bwd
        return tuple(build_mxfp8_runtime(selected, forward=value).config for value in (True, False))

    baseline = _configs(spec)
    candidate = _configs(replace(spec, schedule_policy='builder_order'))
    changed = False
    for left, right in zip(baseline, candidate):
        a, b = explain_schedule(left), explain_schedule(right)
        assert a['tasks'] == b['tasks']
        assert a['event_triggers'] == b['event_triggers']
        assert a['layout'] == b['layout']
        for first, second in zip(a['queues'], b['queues']):
            assert sorted(first['tasks']) == sorted(second['tasks'])
            if first['kind'] == 'aiv' and first['worker'] % 2:
                assert first == second
            changed |= first['tasks'] != second['tasks']
        assert serialize_runtime_config(right)
    assert changed


@pytest.mark.parametrize('policy,local_experts', [
    ('auto', 1), ('two_expert_pipeline', 3), ('builder_order', 3), ('token_wave', 3),
])
def test_mxfp8_backward_policies_prioritize_combine_producers(policy, local_experts):
    """Release Combine per expert and gate whole-expert dW on rank-local dX completion."""
    spec = MegaMoeSpec(512, 7168, 3072, 8 * local_experts, 2, None, 2048, 8, None, 1, 32,
                       precision='mxfp8', dispatch_mode='pull', architecture=3510, transport_engine='udma',
                       schedule_policy=policy, compute_split=256 if policy == 'token_wave' else None)
    runtime = build_mxfp8_runtime(spec, forward=False)
    cfg = runtime.config
    plan = explain_schedule(cfg)
    stages = plan['schedule']['template_stages' if runtime.wave_descriptor else 'stages']

    def task_id(stage, expert, lane=0):
        start, count = stages[stage]
        return start + expert * (count // local_experts) + lane

    producers = [('quant_input', 'da'), ('activation_grad', 'dx')]
    if runtime.wave_descriptor:
        producers.extend((('quant_input', 'dw_down'), ('activation_grad', 'dw_up')))
    for expert in range(local_experts):
        for producer, consumer in producers:
            event = cfg.all_tasks[task_id(producer, expert)].trigger_event
            assert all(cfg.all_tasks[task_id(consumer, expert, lane)].dependent_event == event
                       for lane in range(spec.num_cube_cores))

    for tid, task in plan['tasks'].items():
        if task['type'] == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
            put = cfg.all_tasks[tid]
            expert = put.inputs[0].base_ptr_offset % local_experts
            assert put.dependent_event == cfg.all_tasks[task_id('dx', expert)].trigger_event

    if runtime.wave_descriptor:
        roles = ('quant_input', 'da', 'activation_grad', 'dx', 'dw_down', 'dw_up')
        assert struct.unpack_from('<12I', runtime.wave_descriptor)[6:] == tuple(stages[role][0] for role in roles)
        return

    joins = [cfg.all_tasks[tid] for tid, task in plan['tasks'].items()
             if task['type'] == TaskType.TASK_BEGIN_TASK_GRAPH]
    assert [task.dependent_event for task in joins] == [cfg.all_tasks[task_id('dx', expert)].trigger_event
                                                        for expert in range(local_experts)]
    join_event = joins[0].trigger_event
    assert all(task.trigger_event == join_event for task in joins)
    assert cfg.all_event_num_triggers[join_event] == local_experts

    expected = []
    if policy == 'builder_order':
        expected.extend((stage, expert) for stage in ('da', 'dx')
                        for expert in range(local_experts))
    else:
        expected.append(('da', 0))
        for expert in range(local_experts):
            if expert + 1 < local_experts:
                expected.append(('da', expert + 1))
            expected.append(('dx', expert))
    for stage in ('dw_down', 'dw_up'):
        for expert in range(local_experts):
            expected.append((stage, expert))
            assert all(cfg.all_tasks[task_id(stage, expert, lane)].dependent_event == join_event
                       for lane in range(spec.num_cube_cores))
    for lane, queue in enumerate(plan['queues'][:spec.num_cube_cores]):
        assert queue['tasks'] == [task_id(stage, expert, lane) for stage, expert in expected]


@pytest.mark.parametrize('lookahead', [0, 1, 8, 37, 256])
@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_selective_pipeline_prepares_next_expert_without_changing_work(lookahead, mode):
    """Replay must preserve transport/credits and feed the next expert's Cube work."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 8, None, 0, 32,
                       precision='mxfp8', dispatch_mode=mode, architecture=3510,
                       transport_engine='udma', ready_depth=lookahead,
                       dispatch_split=512, combine_split=512,
                       recompute=MegaMoeRecomputeOptions(activation=True))
    candidate = explain_schedule(build_mxfp8_runtime(spec, forward=False).config)
    original = explain_schedule(build_mxfp8_runtime(
        replace(spec, schedule_policy='builder_order'), forward=False).config)
    assert candidate['tasks'] == original['tasks']
    assert candidate['event_triggers'] == original['event_triggers']
    for before, after in zip(original['queues'], candidate['queues']):
        assert sorted(before['tasks']) == sorted(after['tasks'])
        if before['kind'] == 'aiv' and before['worker'] % 2:
            assert before == after
    stages = candidate['schedule']['stages']
    queue = next(q['tasks'] for q in candidate['queues'] if q['kind'] == 'aiv' and q['worker'] == 0)

    def _positions(role, expert):
        start, total = stages[role]
        width = total // spec.local_experts
        return [i for i, task in enumerate(queue) if start + expert * width <= task < start + (expert + 1) * width]

    for expert in range(spec.local_experts - 1):
        prepared = _positions('quant_input', expert + 1) + _positions('restore_activation', expert + 1)
        assert prepared and max(prepared) < min(_positions('activation_grad', expert))

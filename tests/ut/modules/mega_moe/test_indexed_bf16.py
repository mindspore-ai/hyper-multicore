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
"""Test the indexed replica path with dense BF16 operands."""
import weakref
from contextlib import closing
from dataclasses import replace
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest
import torch

from hyper_multicore import (
    MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, MegaMoeRoutingOptions, SwiGLUParameters,
)
from hyper_multicore.experimental import (
    HotReplicaPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions, MoonEPPlanner, PhaseScheduleOptions,
    VectorScheduleOptions,
)
from hyper_multicore.modules.mega_moe.indexed.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.indexed.backend import _prepare_backward_runtime
from hyper_multicore.modules.mega_moe.indexed.graph import MXFP8Runtime, build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.indexed.shared_expert import prepare_shared_tilings
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import worker_queue_bounds
from hyper_multicore.modules.mega_moe.indexed.weights import BF16ExpertWeightBinding
from hyper_multicore.modules.mega_moe.execution import InputReplay, input_replay, task_ranges
from hyper_multicore.modules.mega_moe.spec import (
    MegaMoeSpec, _bind_execution_options, expert_event_layout, staged_event_layout,
)


@pytest.fixture(name="options")
def _options(monkeypatch):
    """Keep transport and input precision explicit in a four-rank group."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=4):
        yield {
            "hidden_size": 512, "intermediate_size": 128, "num_experts": 32, "top_k": 8,
            "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
            "tuning_options": MegaMoeTuningOptions(indexed_bf16=True, expert_placement=HotReplicaPlanner(),
                                                   route_mode="bounded_device", device_route_token_bound=320),
        }


@pytest.mark.parametrize("planner", [HotReplicaPlanner(), MoonEPPlanner()])
@pytest.mark.parametrize("engine", ["mte", "mte_udma"])
@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("wave", [False, True])
def test_indexed_bf16_policy(options, mode, wave, engine, monkeypatch, planner):
    """Indexed execution never changes the input, replay, or gradient representation."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", engine)
    options["tuning_options"] = replace(options["tuning_options"], dispatch_mode=mode, expert_placement=planner,
                                        scheduler=MegaMoeSchedulerOptions(policy="token_wave") if wave else None)
    with closing(MegaMoeExperts(**options, shared_intermediate_size=128,
                                recompute_options=MegaMoeRecomputeOptions(permute=True, shared="full"))) as layer:
        spec = layer._resource_group.specification  # pylint: disable=protected-access
        arch, wire = (2201, "mte") if engine == "mte" else (3510, "udma")
        assert _bind_execution_options(spec, arch)[0] == wire
        assert spec["indexed_moonep"] is isinstance(planner, MoonEPPlanner)
        assert layer.precision == "bf16" and spec["partial_weight_grad_dtype"] == "float32"
        assert spec["fuse_token_permute"] and spec["fuse_token_unpermute"] and spec["fuse_backward_epilogue"]
        assert all(spec[key] == "bf16" for key in ("forward_dispatch_dtype", "backward_dispatch_dtype",
                                                   "input_replay_dtype"))
        assert spec["fuse_route_metadata"] is not wave
        assert spec["dispatch_mode"] == mode and spec["compute_split"] == (256 if wave else None)


@pytest.mark.parametrize("enabled", [True, False])
def test_bf16_routing_defaults(options, enabled):
    """Opting in selects the indexed preset without changing the legacy BF16 default."""
    options["routing_options"] = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=320)
    options["tuning_options"] = MegaMoeTuningOptions(indexed_bf16=enabled)
    with closing(MegaMoeExperts(**options)) as layer:
        spec = layer._resource_group.specification  # pylint: disable=protected-access
        assert spec["dispatch_mode"] == ("pull" if enabled else "push")
        assert spec["token_reduction"] == ("expert_order_fp32" if enabled else "default")
        assert spec["fuse_token_permute"] is enabled
        assert spec["forward_dispatch_dtype"] == "bf16"


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_bf16_exact_stays_indexed(options, mode):
    """Exact routing uses independent metadata without disabling indexed execution."""
    options["tuning_options"] = MegaMoeTuningOptions(
        expert_placement=HotReplicaPlanner(), dispatch_mode=mode, route_mode="exact",
        indexed_bf16=True, fuse_route_metadata=False,
    )
    options["numerics_options"] = replace(options["numerics_options"], token_reduction="default")
    with closing(MegaMoeExperts(**options)) as layer:
        spec = layer._resource_group.specification  # pylint: disable=protected-access
        assert spec["fuse_token_permute"] and not spec["fuse_route_metadata"]
        assert spec["dispatch_mode"] == mode and spec["token_reduction"] == "default"


@pytest.mark.parametrize("settings, reason", [
    ({"numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=False)}, "FC2 preweighting"),
    ({"numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True,
                                                partial_weight_grad_dtype="native")}, "float32 partial"),
    ({"activation": SwiGLUParameters(clamp_limit=3.0)}, "unclamped"),
    ({"hidden_size": 544}, "aligned to 64"),
    ({"precision": "mxfp8"}, "requires BF16"),
])
def test_bf16_invalid_configuration(options, settings, reason):
    """Unsupported settings fail at construction instead of selecting an incompatible graph."""
    with pytest.raises(ValueError, match=reason):
        MegaMoeExperts(**{**options, **settings})


@pytest.mark.parametrize("field", ["forward_dispatch_dtype", "backward_dispatch_dtype", "input_replay_dtype"])
def test_indexed_bf16_rejects_mixed_payload(options, field):
    """Catch accidental quantization before allocating distributed state."""
    options["tuning_options"] = replace(options["tuning_options"], **{field: "mxfp8"})
    with pytest.raises(ValueError, match="requires BF16 Dispatch"):
        MegaMoeExperts(**options)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["EOI", "EIO"])
def test_indexed_weights_resolve_current_roots_and_restore_gradients(options, dtype, layout):
    """A new unshard replaces both matrices between forward and backward."""
    options["numerics_options"] = replace(options["numerics_options"], partial_weight_grad_dtype="float32")
    options.update(hidden_size=128, intermediate_size=64)
    x = torch.ones((3, 128), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((3, 8), requires_grad=True)
    shapes = ((8, 128, 128), (8, 64, 128))
    gradients = [torch.arange(plane[1] * plane[2]).reshape(plane[1:]).expand(plane).float() for plane in shapes]

    def _orient(tensor):
        return tensor.transpose(1, 2).contiguous() if layout == "EOI" else tensor

    roots = tuple(torch.nn.Parameter(_orient(torch.zeros(shape, dtype=dtype))) for shape in shapes)

    class Execution:
        """Inspect both phases of the ordinary indexed binding."""

        def forward(self, hidden: torch.Tensor, route: Any, router: torch.Tensor, first: Any,
                    second: Any, retain: bool, shared: Any) -> MXFP8ForwardState:
            """Inspect both compute views without retaining them for backward."""
            assert route is None and router is probs and retain and shared is None
            assert all(w.col_data.is_contiguous() and not w.col_data.count_nonzero() for w in (first, second))
            return MXFP8ForwardState(hidden.clone(), (), None)

        def backward(self, grad: torch.Tensor, saved: tuple, metadata: Any, first: Any,
                     second: Any, shared: Any) -> tuple:
            """Read refreshed roots and return nonuniform gradients in logical layout."""
            assert not saved and metadata is None and shared is None
            for w, root in zip((first, second), roots):
                assert w.row_data.is_contiguous() and torch.equal(w.row_data, _orient(root).bfloat16())
            return grad, torch.zeros_like(probs), *gradients, None

    with closing(MegaMoeExperts(**options)) as layer:
        with patch.object(torch.Tensor, "is_npu", new_callable=PropertyMock, return_value=True, create=True):
            weights = layer._validate_tensors(x, roots)  # pylint: disable=protected-access
        assert all(b.root is root for b, root in zip(weights.bindings, roots))
        views = [weakref.ref(w.col_data) for w in weights.physical]
        y = execute_mxfp8_experts(x, None, probs, weights, Execution())
        del weights
        assert all(view() is None for view in views)
        for root, values in zip(roots, gradients):
            with torch.no_grad():
                root.copy_(_orient(values.to(dtype)))
        for grad, values in zip(torch.autograd.grad(y.sum(), roots), gradients):
            assert grad.dtype == dtype and torch.equal(grad, _orient(values.to(dtype)))


def test_indexed_bf16_views():
    """The two axes can share dense BF16 storage and have no scale payload."""
    root = torch.randn((2, 8, 64), dtype=torch.bfloat16)
    binding = BF16ExpertWeightBinding(root, tuple(root.shape))
    forward = binding.resolve("forward")
    backward = binding.resolve("backward")
    assert forward.col_data.data_ptr() == backward.row_data.data_ptr() == root.data_ptr()
    assert forward.col_scale.numel() == backward.row_scale.numel() == 0


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("arch,engine,cores", [(2201, "mte", 24), (3510, "udma", 32)])
def test_indexed_bf16_backward(mode, wave, shared, arch, engine, cores):
    """Replay into dW1 input storage without destroying the dY operand shared by dA and dW2."""
    spec = MegaMoeSpec(
        320, 512, 128, 36, 8, None, 4096, 4, None, 0, cores,
        precision="bf16", architecture=arch, dispatch_mode=mode, ready_depth=4, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine=engine, indexed_home_experts=8, device_replica_planner=True,
        fuse_route_metadata=not wave, device_route_token_bound=320,
        partial_weight_grad_dtype="float32", fuse_backward_epilogue=True,
        shared_intermediate_size=128 if shared else None, shared_single_axis=shared,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared="full" if shared else "none"))
    if wave:
        spec = replace(spec, schedule_policy="token_wave", compute_split=256)
    assert input_replay(spec) == (InputReplay.WAVE if wave else InputReplay.EXPERT)
    assert staged_event_layout(spec) == expert_event_layout(
        spec.num_experts, spec.ep_size, spec.graph_kind, spec.shared_intermediate_size)
    assert staged_event_layout(spec) == expert_event_layout(
        spec.num_experts, spec.ep_size, "staged", spec.shared_intermediate_size)
    tilings = prepare_shared_tilings(spec, 256, torch.device("cpu"), with_backward=True) if shared else None
    forward = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    runtime = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    backward = _prepare_backward_runtime(runtime, spec, not wave)
    assert bool(forward.row_plan.route_event) is not wave
    assert bool(backward.gradient_ready_events)
    assert ("w1_restore" in backward.shared_buffer_names) is shared
    ranges = task_ranges(backward.graph)
    replay = ranges["restore_input_dispatch"]
    ports = {backward.config.all_tasks[i].outputs[0].input_position for i in replay}
    assert len(ports) == 1
    assert ports == {17} if mode == "pull" else min(ports) >= 35


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("arch,engine,cores", [(2201, "mte", 24), (3510, "udma", 32)])
def test_replica_input_replay_cube_order(mode, arch, engine, cores):
    """Mapped replay groups ready dY consumers without changing dependencies or transfer ownership."""
    spec = MegaMoeSpec(
        256, 512, 128, 24, 8, None, 4096, 4, None, 0, cores,
        architecture=arch, dispatch_mode=mode, transport_engine=engine, ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        indexed_home_experts=4, device_replica_planner=True, fuse_route_metadata=True,
        device_route_token_bound=256, partial_weight_grad_dtype="float32", fuse_backward_epilogue=True,
        recompute=MegaMoeRecomputeOptions(permute=True), early_replay_quant_experts=2,
        backward_schedule=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")))

    def build(plan: MegaMoeSpec) -> MXFP8Runtime:
        """Bind input replay and resolve the final worker queues before comparing them."""
        return _prepare_backward_runtime(build_mxfp8_runtime(plan, forward=False), plan, True)

    runtime = build(spec)
    explicit = build(replace(spec, schedule_policy="two_expert_pipeline"))
    cfg = runtime.config
    assert explicit.config.worker_queues[0].ready_depth == 8
    for depth in (1, 2, 32):
        custom = replace(spec, ready_depth=depth)
        original = build(replace(custom, schedule_policy="two_expert_pipeline"))
        assert serialize_runtime_config(build(custom).config) == serialize_runtime_config(original.config)
    if engine == "udma":
        assert serialize_runtime_config(cfg) == serialize_runtime_config(explicit.config)
        return
    assert runtime.gradient_ready_events == explicit.gradient_ready_events
    assert bytes(cfg.all_tasks) == bytes(explicit.config.all_tasks)
    assert bytes(cfg.all_event_num_triggers) == bytes(explicit.config.all_event_num_triggers)
    assert bytes(cfg.vector_task_indices) == bytes(explicit.config.vector_task_indices)
    stages = task_ranges(runtime.graph)
    expected = []
    for slot in range(spec.local_experts):
        expected.extend((stages["dw2"][slot * cores], stages["da"][slot * cores]))
        if mode == "pull" and slot:
            expected.append(stages["dx"][(slot - 1) * cores])
    expected.extend(stages["dx"][::cores] if mode == "push" else [stages["dx"][-cores]])
    expected.extend(stages["dw1"][::cores])
    for lane, queue in enumerate(cfg.worker_queues[:cores]):
        assert queue.ready_depth == 1 and worker_queue_bounds(cfg, lane) == (queue.end, queue.end)
        assert cfg.cube_task_indices[queue.begin:queue.end:queue.stride] == [t + lane for t in expected]


@pytest.mark.parametrize("arch,engine,cores", [(2201, "mte", 24), (3510, "udma", 32)])
def test_staged_restoration_is_independent_of_dispatch_and_backward(arch, engine, cores):
    """Toggle one epilogue at a time on the same exact Pull graph."""
    spec = MegaMoeSpec(
        256, 512, 128, 32, 8, None, 4096, 4, None, 0, cores, graph_kind="staged",
        precision="bf16", architecture=arch, transport_engine=engine, dispatch_mode="pull",
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        fuse_backward_epilogue=True, partial_weight_grad_dtype="float32")
    forward = build_mxfp8_runtime(spec, forward=True)
    backward = build_mxfp8_runtime(spec, forward=False)
    standalone = replace(spec, fuse_token_unpermute=False)
    plain = build_mxfp8_runtime(standalone, forward=True)
    tail = forward.graph.get_op("token_unpermute")
    assert tail.predecessors == [forward.graph.get_op("combine")]
    assert tail.param_positions[1:] == [plain.buffer_count, plain.buffer_count + 1]
    assert forward.buffer_count == plain.buffer_count + 2
    assert serialize_runtime_config(forward.config) == serialize_runtime_config(plain.config)
    assert serialize_runtime_config(backward.config) == serialize_runtime_config(
        build_mxfp8_runtime(standalone, forward=False).config)
    separate_dx = replace(spec, fuse_backward_epilogue=False)
    assert serialize_runtime_config(forward.config) == serialize_runtime_config(
        build_mxfp8_runtime(separate_dx, forward=True).config)
    assert backward.buffer_count > build_mxfp8_runtime(separate_dx, forward=False).buffer_count


@pytest.mark.parametrize("experts,explicit,fused", [
    (512, None, True), (512, False, False), (2048, None, False), (2048, True, None),
])
def test_route_fusion_budget_preserves_explicit_request(experts, explicit, fused):
    """Only an implicit request can fall back when the metadata exceeds 48 KiB."""
    args = {
        "hidden_size": 512,
        "intermediate_size": 128,
        "num_experts": experts,
        "top_k": 8,
        "preset": 'aiv_bound',
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
        "routing_options": MegaMoeRoutingOptions(planner=HotReplicaPlanner(), token_bound=320),
        "tuning_options": MegaMoeTuningOptions(indexed_bf16=True, fuse_route_metadata=explicit),
    }
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=32):
        if fused is None:
            with pytest.raises(ValueError, match="fused planner UB budget"):
                MegaMoeExperts(**args)
            return
        with closing(MegaMoeExperts(**args)) as layer:
            spec = layer._resource_group.specification  # pylint: disable=protected-access
            assert spec["graph_kind"] == "staged" and spec["fuse_token_permute"]
            assert spec["fuse_route_metadata"] is fused

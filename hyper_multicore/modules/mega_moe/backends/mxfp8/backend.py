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
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import SPLIT_QUEUE_LAYOUT
from hyper_multicore.tasks.gmm_mxfp8 import prezeroed_weight_grad_descriptors
from ...resources import _MegaMoeExecutionResources
from ...schedule import TWO_EXPERT_PIPELINE
from ...transport import require_queue_backend
from .diagnostics import prepare_mx_diagnostics
from .execution import MXFP8Execution, _ForwardBuffers, _prepare_forward_buffers, prepare_shared_forward_buffers
from .autograd import execute_mxfp8_experts
from .graph import MXFP8Runtime, build_mxfp8_runtime
from .recompute import build_input_recompute_runtime
from .token_wave import (token_wave_route_scratch_bytes, token_wave_storage_bytes, uses_wave_input_replay,
                         validate_token_wave_device)
from .input_pipeline import fuse_input_replay
from .launch import require_mxfp8_backend
from .shared_expert import SharedMatmulTilings
# The backend entry point exposes the shared-expert tiler to the model-facing executor.
from .shared_expert import prepare_shared_tilings  # pylint: disable=unused-import
from .vector_schedule import finalize_backward_vector_schedule
from .weights import MXFP8ExpertWeightBinding, MXFP8SharedForwardWeights


if TYPE_CHECKING:
    from ...module import MegaMoeExperts
    from ...route import PreparedTopKRoute


def _device_bytes(data, device):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device=device)


@dataclass
class _DeviceRuntime:
    """Hold device copies of an immutable MX runtime and its descriptors."""
    runtime: torch.Tensor
    gmm: torch.Tensor
    quant: torch.Tensor
    bmm: torch.Tensor | None
    event_capacity: int
    host: MXFP8Runtime
    spec: object
    shared_group: torch.Tensor | None
    wave: torch.Tensor | None = None
    wave_scratch_bytes: int = 0

    @cached_property
    def prezeroed_gmm(self) -> torch.Tensor:
        """Bind a separate descriptor table for managed, batch-cleared dW storage."""
        return _device_bytes(prezeroed_weight_grad_descriptors(self.host.gmm_descriptors), self.runtime.device)

    @cached_property
    def diagnostics(self) -> Any:
        """Build the diagnostic binding only on first use."""
        return prepare_mx_diagnostics(self.host, self.spec, self.runtime.device)


def _shared_group(rows, device):
    if rows is None:
        return None
    with torch.inference_mode(False):
        return torch.full((1,), rows, dtype=torch.int64, device=device)


def _device_runtime(host, device, spec):
    shared_group = _shared_group(host.shared_rows, device)
    wave = _device_bytes(host.wave_descriptor, device) if host.wave_descriptor else None
    scratch = token_wave_storage_bytes(host.wave_descriptor, spec.local_experts, spec.num_cube_cores, spec.ep_size) \
        if wave is not None else 0
    return _DeviceRuntime(_device_bytes(serialize_runtime_config(host.config), device),
                          _device_bytes(host.gmm_descriptors, device),
                          _device_bytes(host.quant_descriptors, device),
                          _device_bytes(host.bmm_descriptors, device) if host.bmm_descriptors else None,
                          host.config.event_capacity, host, spec, shared_group, wave, scratch)


def _bind_shared_tilings(template: _DeviceRuntime, matmuls, rows: int) -> _DeviceRuntime:
    """Reuse whole-expert queues while binding exact local Dense tilings."""
    host = template.host
    records = bytearray(host.bmm_descriptors)
    for stage, tiling in matmuls.items():
        suffix = "_partial" if tiling.native_cubes else ""
        op = host.graph.get_op(f"shared_{stage.value}{suffix}")
        op.fill_config.bind(records, tiling, op.outputs[0].dtype_size)
    shared_rows = rows if host.shared_rows is not None else None
    device = template.runtime.device
    host = replace(host, bmm_descriptors=bytes(records), shared_rows=shared_rows)
    return replace(template, host=host, bmm=_device_bytes(records, device),
                   shared_group=_shared_group(shared_rows, device))


@dataclass(frozen=True)
class _MXFP8Plan:
    spec: object
    forward: _DeviceRuntime
    backward: _DeviceRuntime | None = None
    input_recompute: _DeviceRuntime | None = None


class Resources(_MegaMoeExecutionResources):
    """Own MX execution plans for the bound workspace."""
    def __init__(
        self,
        specification: dict[str, Any],
        tensor: torch.Tensor,
        *,
        expert_weight_layout: str,
        shared: bool,
        active_specifications: tuple[Mapping[str, Any], ...],
    ) -> None:
        """Initialize MXFP8 execution and launch caches."""
        super().__init__(
            specification, tensor, expert_weight_layout=expert_weight_layout, shared=shared,
            active_specifications=active_specifications,
        )
        self._plans = OrderedDict()
        self._shared_templates = OrderedDict()
        # Only immutable launch bounds are cached; route contents and pointers
        # belong to each invocation and never participate in this cache.
        self.launch_cache = OrderedDict()

    def close(self) -> None:
        """Release shared resources and clear the launch cache."""
        super().close()
        self.launch_cache.clear()
        self._plans.clear()
        self._shared_templates.clear()

    def _initial_plan(self, tensor):
        # Capability rejection participates in the common construction collective.
        if self.spec.architecture != 3510:
            raise ValueError("MXFP8 experts require NPU_ARCH=3510")
        if self.spec.compute_split is not None:
            validate_token_wave_device(self.spec)
        require_mxfp8_backend()
        if any(self.spec.shared_stage_endpoints):
            require_queue_backend(SPLIT_QUEUE_LAYOUT)

    def prepare_indexed_push(self, tokens, capacity, rows):
        """Allocate invocation-owned buffers only. Event counters remain consumer-owned."""
        plan = self.plan_for_capacity(capacity, rows.device, tokens=tokens)
        buffers = _prepare_forward_buffers(self, capacity, rows, exact_physical=True)
        return (self, self.workspace.expert_buffer, torch.npu.current_stream(rows.device),
                tokens, capacity, (plan, (buffers, None)))

    def prepare_forward(
        self, tokens: int, capacity: int, rows: torch.Tensor, *, shared_tilings: SharedMatmulTilings | None = None,
    ) -> tuple[_MXFP8Plan, tuple[_ForwardBuffers, torch.Tensor]]:
        """Prepare one bounded invocation while count metadata remains on Device."""
        plan = self.plan_for_capacity(capacity, rows.device, tokens=tokens, shared_tilings=shared_tilings)
        buffers = _prepare_forward_buffers(self, capacity, rows)
        events = self.workspace.prepare_event_counters(forward=True)
        return plan, (buffers, events)

    def bounded_wave_scratch_bytes(self, tokens: int) -> int:
        """Size Wave scratch for initialization by the device metadata kernel."""
        capacity = min(self.spec.ep_size * tokens * self.spec.top_k, (1 << 32) - 1)
        return token_wave_route_scratch_bytes(self.spec, capacity)

    def prepare_bounded_shared(self, hidden: torch.Tensor, shared_tilings: SharedMatmulTilings) -> Any:
        """Allocate shared operands on the caller stream without reading route counts."""
        scratch_bytes = max(tiling.scratch_bytes for tiling in shared_tilings.forward.values())
        return prepare_shared_forward_buffers(
            hidden, self.spec, scratch_bytes, retain_backward=shared_tilings.backward is not None, bounded=True)

    def _build_phase_runtime(self, spec, device, shared_tilings, is_forward, fuse_expert_replay):
        """Create a phase runtime or bind its shared tilings to a cached template."""
        if shared_tilings is not None and shared_tilings.rows and spec.compute_split is None:
            matmuls = shared_tilings.forward if is_forward else shared_tilings.backward
            topology = tuple(tiling.native_cubes for tiling in matmuls.values())
            retain_columns = self.spec.shared_single_axis and shared_tilings.backward is not None
            template_key = spec.local_num_tokens, spec.receive_capacity, is_forward, retain_columns, topology
            template = self._shared_templates.get(template_key)
            if template is not None:
                self._shared_templates.move_to_end(template_key)
                return _bind_shared_tilings(template, matmuls, shared_tilings.rows)
        else:
            template_key = None
        host = build_mxfp8_runtime(spec, forward=is_forward, shared_tilings=shared_tilings)
        if not is_forward:
            if fuse_expert_replay:
                host = fuse_input_replay(host, spec)
            host = finalize_backward_vector_schedule(host, spec)
        runtime = _device_runtime(host, device, spec)
        if template_key is not None:
            self._shared_templates[template_key] = runtime
            if len(self._shared_templates) > 8:
                self._shared_templates.popitem(last=False)
        return runtime

    def _with_standalone_replay(self, plan, spec, device, fuse_expert_replay, fuse_wave_replay):
        """Build standalone replay only when the phase plans do not include it."""
        if spec.recompute.permute and not (fuse_expert_replay or fuse_wave_replay) and plan.input_recompute is None:
            # Standalone replay uses the whole-expert Dispatch and column quantization queues.
            replay_spec = (replace(spec, schedule_policy=TWO_EXPERT_PIPELINE, compute_split=None)
                           if spec.compute_split is not None else spec)
            replay = _device_runtime(build_input_recompute_runtime(replay_spec), device, replay_spec)
            plan = replace(plan, input_recompute=replay)
        return plan

    def plan_for_capacity(
        self, capacity: int, device: torch.device, *, tokens: int | None = None,
        shared_tilings: SharedMatmulTilings | None = None,
    ) -> _MXFP8Plan:
        """Cache pointer-free plans independently of the live per-expert loads."""
        coverage = self.spec.local_num_tokens if tokens is None else tokens
        if coverage > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        active_spec = replace(self.spec, local_num_tokens=coverage)
        if active_spec.dispatch_mode == 'pull':
            limit = min(active_spec.ep_size * active_spec.routed_slots, (1 << 32) - 1)
            if not 1 <= capacity <= limit:
                raise ValueError(f"Pull receive capacity must be in [1, {limit}]")
            capacity = limit
        shared_key = None if shared_tilings is None else shared_tilings.plan_key()
        key = (coverage, capacity, shared_key)
        plan = self._plans.get(key)
        spec = replace(active_spec, receive_capacity=capacity) if plan is None else plan.spec
        fuse_expert_replay = (spec.recompute.permute and spec.compute_split is None
                              and (spec.dispatch_mode == 'pull' or spec.fuse_token_permute))
        fuse_wave_replay = uses_wave_input_replay(spec)

        if plan is None:
            forward_runtime = self._build_phase_runtime(spec, device, shared_tilings, True, fuse_expert_replay)
            plan = _MXFP8Plan(spec, forward_runtime)
        if plan.backward is None and (shared_tilings is None or shared_tilings.backward is not None):
            backward = self._build_phase_runtime(spec, device, shared_tilings, False, fuse_expert_replay)
            plan = replace(plan, backward=backward)
        plan = self._with_standalone_replay(plan, spec, device, fuse_expert_replay, fuse_wave_replay)
        self._plans[key] = plan
        self._plans.move_to_end(key)
        while len(self._plans) > 4:
            self._plans.popitem(last=False)
        return plan


def validate_weights(module: MegaMoeExperts, weights: tuple[torch.Tensor, torch.Tensor],
                     hidden: torch.Tensor) -> None:
    """Check logical shapes and physical forward inputs."""
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    for root, shape in zip(weights, shapes):
        binding = MXFP8ExpertWeightBinding(root, shape)
        physical = binding.resolve("forward")
        if any(t.device != hidden.device for t in (root, physical.col_data, physical.col_scale)):
            raise ValueError("MX physical weights and hidden states must share a device")


def prepare_shared_weights(module: MegaMoeExperts, weights: tuple[torch.Tensor, torch.Tensor],
                           hidden: torch.Tensor) -> MXFP8SharedForwardWeights:
    """Check and borrow the current Dense forward views before route agreement."""
    h, width = module.hidden_size, module.shared_intermediate_size
    weight1, weight2 = weights

    def bind(root, shape):
        if not isinstance(root, torch.Tensor) or tuple(root.shape) != shape:
            raise ValueError(
                f"shared_expert_weights must contain Dense roots of shapes {(2 * width, h)} and {(h, width)}"
            )
        if root.device != hidden.device:
            raise ValueError("MX shared expert weights and hidden states must share a device")
        binding = MXFP8ExpertWeightBinding(root, (1, *shape), forward_axis="row")
        return binding, binding.resolve("forward")

    first, first_physical = bind(weight1, (2 * width, h))
    second, second_physical = bind(weight2, (h, width))
    return MXFP8SharedForwardWeights((first, second), (first_physical, second_physical))


def forward(
    module: MegaMoeExperts, hidden_states: torch.Tensor, hidden_flat: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor],
    resources: Resources, route: PreparedTopKRoute, *,
    shared_weights: MXFP8SharedForwardWeights | None = None,
    shared_tilings: SharedMatmulTilings | None = None,
    weight_grad_buffers: Callable | None = None,
    routed_up_offload: Callable | None = None,
    managed: bool = False,
) -> torch.Tensor:
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone,
                               shared_tilings=shared_tilings)
    args = (hidden_states, *weights, route, topk_weights, shapes, execution)
    extras = {}
    if weight_grad_buffers is not None:
        extras["direct_weight_grad"] = resources.spec.partial_weight_grad_dtype == "float32"
    if shared_weights is not None:
        extras["shared_weights"] = shared_weights
    if weight_grad_buffers is not None:
        extras["weight_grad_buffers"] = weight_grad_buffers
    if routed_up_offload is not None:
        extras["routed_up_offload"] = routed_up_offload
    output = execute_mxfp8_experts(*args, **extras)
    if managed:
        route.weight_binding.finish_forward(output.requires_grad)
    return output

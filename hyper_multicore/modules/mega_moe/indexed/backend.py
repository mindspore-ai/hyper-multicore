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
from ..resources import _MegaMoeExecutionResources
from ..schedule import TWO_EXPERT_PIPELINE
from ..capabilities import indexed_extensions, require_indexed_features
from ..execution import InputReplay, input_replay
from ..formats import operands, scaled
from ..numerics import SiTUGLUParameters
from ..transport import require_queue_backend, require_scaled_arch
from .diagnostics import prepare_mx_diagnostics
from .execution import MXFP8Execution, _ForwardBuffers, _prepare_forward_buffers, prepare_shared_forward_buffers
from .autograd import execute_mxfp8_experts
from .graph import MXFP8Runtime, _mx_gradient_ready_events, build_mxfp8_runtime
from .recompute import build_input_recompute_runtime
from .token_wave import (token_wave_route_scratch_bytes, token_wave_storage_bytes,
                         validate_token_wave_device)
from .input_pipeline import fuse_input_replay
from .launch import _require_mxfp8_capability, require_mxfp8_backend
from .fused_route import allocate_route, reject_input
from .indexed_queues import with_home_queues
from .shared_expert import SharedMatmulTilings
# The backend entry point exposes the shared-expert tiler to the model-facing executor.
from .shared_expert import prepare_shared_tilings  # pylint: disable=unused-import
from .vector_schedule import finalize_backward_vector_schedule
from .weights import BF16ExpertWeightBinding, ExpertWeightBinding, MXFP8ExpertWeightBinding, MXFP8ForwardWeights


if TYPE_CHECKING:
    from ..module import MegaMoeExperts
    from ..route import PreparedTopKRoute
    from ..spec import MegaMoeSpec


def _check_indexed_replica(spec: MegaMoeSpec) -> None:
    """Check the indexed transport and scheduling features requested by this placement."""
    for extension in indexed_extensions(spec):
        _require_mxfp8_capability(extension)
    if spec.compute_split is not None:
        validate_token_wave_device(spec)


def _prepare_backward_runtime(host: MXFP8Runtime, spec: MegaMoeSpec, fuse_expert_replay: bool) -> MXFP8Runtime:
    """Bind replay before assigning vector queues and gradient readiness events."""
    if fuse_expert_replay:
        host = fuse_input_replay(host, spec)
    if scaled(spec.input_replay_dtype) and not (spec.recompute.permute and host.row_plan.replay_slot):
        raise RuntimeError("An MXFP8 input replay requires a bound backward source")
    host = finalize_backward_vector_schedule(host, spec)
    if spec.indexed_home_experts:
        events = _mx_gradient_ready_events(host.config, spec.local_experts, spec.num_cube_cores, indexed=True)
        host = replace(with_home_queues(host, spec), gradient_ready_events=events)
    return host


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
    scratch = token_wave_storage_bytes(
        host.wave_descriptor, spec.local_experts, spec.num_cube_cores, spec.ep_size,
        architecture=spec.architecture) if wave is not None else 0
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


class _MXResources(_MegaMoeExecutionResources):
    """Own MX execution plans for the bound workspace."""

    def __init__(
        self,
        specification: dict[str, Any],
        tensor: torch.Tensor,
        *,
        expert_weight_layout: str,
        shared: bool,
        active_specifications: tuple[Mapping[str, Any], ...],
        joint_weight_source: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize MXFP8 execution and launch caches."""
        super().__init__(
            specification, tensor, expert_weight_layout=expert_weight_layout, shared=shared,
            active_specifications=active_specifications, joint_weight_source=joint_weight_source,
        )
        # Only serial layers with full shared replay can discard all shared forward intermediates.
        self.reuse_shared_buffers = (shared and self.spec.recompute.shared == "full"
                                     and self.spec.route_mode == "bounded_device"
                                     and (self.spec.dispatch_mode == "push" or self.spec.fuse_route_metadata))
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

    def _check_replica_backend(self):
        """Reject incompatible native builds before exchanging route counts."""
        if self.spec.fuse_token_permute:
            _check_indexed_replica(self.spec)
        shared = self.spec.shared_intermediate_size is not None
        if shared or (self.spec.recompute.permute and self.spec.dispatch_mode == "push"):
            # The same operand boundary selects auxiliary MX quantization records.
            _require_mxfp8_capability("replica_shared")
        if shared and any(self.spec.shared_stage_endpoints):
            require_queue_backend(SPLIT_QUEUE_LAYOUT)
        if self.spec.recompute.activation or self.spec.recompute.permute:
            _require_mxfp8_capability("replica_column_replay")
        if self.spec.apply_probs_before_fc2:
            _require_mxfp8_capability("before_fc2")

    def _check_row_provider(self):
        """Check the bound engine and operand tails before acquiring a plan."""
        scaled_math = operands(self.spec).uses_scales
        if not scaled_math and not self.spec.fuse_token_permute:
            raise ValueError("The staged BF16 worker requires indexed Dispatch")
        if self.spec.fuse_route_metadata and not (self.spec.fuse_token_permute and self.spec.fuse_token_unpermute):
            raise ValueError("Fused route metadata requires indexed forward restoration")
        if self.spec.reduction_cores and not (self.spec.fuse_token_permute and self.spec.fuse_token_unpermute):
            raise ValueError("Ordered reduction requires indexed forward restoration")
        if self.spec.fuse_token_permute:
            if require_indexed_features(self.spec).mapped:
                _require_mxfp8_capability("indexed_mte")
        else:
            require_scaled_arch(self.spec)
        if not scaled_math:
            _require_mxfp8_capability("indexed_bf16")

    def _initial_plan(self, tensor):
        # Capability rejection participates in the common construction collective.
        self._check_row_provider()
        if self.spec.device_replica_planner:
            self._check_replica_backend()
            return
        if self.spec.compute_split is not None:
            validate_token_wave_device(self.spec)
        if self.spec.reduction_cores and self.spec.num_experts - 1 > 2**24:
            raise ValueError("expert_order_fp32 requires expert IDs exactly representable in FP32")
        require_mxfp8_backend()
        if any(self.spec.shared_stage_endpoints):
            require_queue_backend(SPLIT_QUEUE_LAYOUT)


class Resources(_MXResources):
    """Build ordinary routed and shared plans."""

    def prepare_forward(
        self, tokens: int, capacity: int, rows: torch.Tensor, *, shared_tilings: SharedMatmulTilings | None = None,
        retain_backward: bool = True,
    ) -> tuple[_MXFP8Plan, tuple[_ForwardBuffers, torch.Tensor]]:
        """Prepare one bounded invocation while count metadata remains on Device."""
        plan = self.plan_for_capacity(capacity, rows.device, tokens=tokens, shared_tilings=shared_tilings,
                                      retain_backward=retain_backward)
        buffers = _prepare_forward_buffers(self.workspace, plan.spec, capacity, rows,
                                           save_x_columns=plan.forward.host.save_x_columns)
        events = self.workspace.prepare_event_counters(forward=True)
        return plan, (buffers, events)

    def reject_fused_route(self, hidden: torch.Tensor, error: Exception) -> None:
        """Notify peers of an input error before route allocation."""
        reject_input(self, hidden, error)

    def prepare_fused_route(
        self, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, counts: torch.Tensor | None,
        mask: int, prepare_local: Callable[[], Any] | None, *, receive_bound: int | None = None,
    ) -> PreparedTopKRoute:
        """Bind this invocation's input and output planes without a separate metadata kernel."""
        return allocate_route(self, hidden, ids, probs, counts, mask, prepare_local, receive_bound=receive_bound)

    def bounded_wave_scratch_bytes(self, tokens: int) -> int:
        """Size Wave scratch for initialization by the device metadata kernel."""
        capacity = min(self.spec.ep_size * tokens * self.spec.top_k, (1 << 32) - 1)
        return token_wave_route_scratch_bytes(self.spec, capacity)

    def prepare_bounded_shared(self, hidden: torch.Tensor, shared_tilings: SharedMatmulTilings) -> Any:
        """Allocate shared operands on the caller stream without reading route counts."""
        if self.reuse_shared_buffers and shared_tilings.backward is not None:
            # The workspace lease starts after route preparation.
            return None
        scratch_bytes = max(tiling.scratch_bytes for tiling in shared_tilings.forward.values())
        return prepare_shared_forward_buffers(
            hidden, self.spec, scratch_bytes, retain_backward=shared_tilings.backward is not None, bounded=True)

    def _build_phase_runtime(self, spec, device, shared_tilings, is_forward, fuse_expert_replay, *,
                             retain_backward=True):
        """Create a phase runtime or bind its shared tilings to a cached template."""
        if shared_tilings is not None and shared_tilings.rows and spec.compute_split is None:
            matmuls = shared_tilings.matmuls_for(spec, is_forward)
            topology = tuple((stage, tiling.native_cubes) for stage, tiling in matmuls.items())
            retain_columns = ((spec.shared_single_axis or scaled(spec.forward_dispatch_dtype))
                              and shared_tilings.backward is not None)
            template_key = spec.local_num_tokens, spec.receive_capacity, is_forward, retain_columns, topology
            template = self._shared_templates.get(template_key)
            if template is not None:
                self._shared_templates.move_to_end(template_key)
                return _bind_shared_tilings(template, matmuls, shared_tilings.rows)
        else:
            template_key = None
        host = build_mxfp8_runtime(spec, forward=is_forward, shared_tilings=shared_tilings,
                                    retain_backward=retain_backward, compact_transport=spec.compact_transport)
        if not is_forward:
            host = _prepare_backward_runtime(host, spec, fuse_expert_replay)
        runtime = _device_runtime(host, device, spec)
        if template_key is not None:
            self._shared_templates[template_key] = runtime
            if len(self._shared_templates) > 8:
                self._shared_templates.popitem(last=False)
        return runtime

    def _with_standalone_replay(self, plan, spec, device):
        """Build standalone replay only when the phase plans do not include it."""
        if plan.input_recompute is None:
            # Standalone replay uses the whole-expert Dispatch and column quantization queues.
            replay_spec = (replace(spec, schedule_policy=TWO_EXPERT_PIPELINE, compute_split=None)
                           if spec.compute_split is not None else spec)
            replay = _device_runtime(build_input_recompute_runtime(replay_spec), device, replay_spec)
            plan = replace(plan, input_recompute=replay)
        return plan

    def _plan_spec(self, coverage, capacity):
        """Expand logical experts into home and guest slots only for the graph."""
        spec = self.spec
        if spec.device_replica_planner:
            guests = self.placement.replica_slots_per_rank * spec.ep_size
            return replace(spec, local_num_tokens=coverage, receive_capacity=capacity,
                           indexed_home_experts=spec.local_experts, num_experts=spec.num_experts + guests)
        return replace(spec, local_num_tokens=coverage, receive_capacity=capacity)

    def plan_for_capacity(
        self, capacity: int, device: torch.device, *, tokens: int | None = None,
        shared_tilings: SharedMatmulTilings | None = None, retain_backward: bool = True,
        replay_route: bool = False,
    ) -> _MXFP8Plan:
        """Cache pointer-free plans independently of the live per-expert loads."""
        coverage = self.spec.local_num_tokens if tokens is None else tokens
        if coverage > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        if self.spec.dispatch_mode == 'pull':
            limit = min(self.spec.ep_size * coverage * self.spec.top_k, (1 << 32) - 1)
            if not 1 <= capacity <= limit:
                raise ValueError(f"Pull receive capacity must be in [1, {limit}]")
            capacity = limit
        # Checkpoint replay needs saved columns even if a no-grad plan was cached first.
        need_backward = retain_backward if shared_tilings is None else shared_tilings.backward is not None
        key = (coverage, capacity, need_backward if shared_tilings is None else shared_tilings.plan_key())
        if replay_route:
            key += ("joint_replay",)
        plan = self._plans.get(key)
        if plan is not None:
            self._plans.move_to_end(key)
            return plan
        spec = self._plan_spec(coverage, capacity) if plan is None else plan.spec
        if replay_route:
            spec = replace(spec, fuse_route_metadata=False)
        replay = input_replay(spec)
        fuse_expert_replay = replay is InputReplay.EXPERT

        forward_runtime = self._build_phase_runtime(
            spec, device, shared_tilings, True, fuse_expert_replay, retain_backward=need_backward)
        plan = _MXFP8Plan(spec, forward_runtime)
        if need_backward:
            backward = self._build_phase_runtime(spec, device, shared_tilings, False, fuse_expert_replay)
            plan = replace(plan, backward=backward)
            if replay is InputReplay.STANDALONE:
                plan = self._with_standalone_replay(plan, spec, device)
        self._plans[key] = plan
        self._plans.move_to_end(key)
        while len(self._plans) > 4:
            self._plans.popitem(last=False)
        return plan


def _forward_weights(first: ExpertWeightBinding, second: ExpertWeightBinding,
                     hidden: torch.Tensor) -> MXFP8ForwardWeights:
    if first.root.device != hidden.device or second.root.device != hidden.device:
        raise ValueError("MX physical weights and hidden states must share a device")
    return MXFP8ForwardWeights((first, second), (first.resolve("forward"), second.resolve("forward")))


def _weight_binding(module):
    """Legacy providers expose only the physical MX axes."""
    return MXFP8ExpertWeightBinding if operands(module).uses_scales else BF16ExpertWeightBinding


def prepare_weights(module: MegaMoeExperts, weights: tuple[torch.Tensor, torch.Tensor],
                    hidden: torch.Tensor, *, layout: str = "EIO") -> MXFP8ForwardWeights:
    """Resolve both routed forward axes once, before collective error agreement."""
    e, h, width = module.local_experts, module.hidden_size, module.intermediate_size
    binding = _weight_binding(module)
    if binding is MXFP8ExpertWeightBinding:
        block_fp8 = getattr(module, "precision", "mxfp8") == "block_fp8"
        first = binding(weights[0], (e, h, 2 * width), block_fp8=block_fp8)
        second = binding(weights[1], (e, width, h), block_fp8=block_fp8)
    elif layout == "EOI" and isinstance(module.activation, SiTUGLUParameters) and module.activation.piecewise:
        # Single-bank piecewise execution is A3-only. Bind EOI roots without a transposed copy.
        first, second = (binding(weight, tuple(weight.shape)) for weight in weights)
    else:
        first = binding(weights[0], (e, h, 2 * width), layout=layout)
        second = binding(weights[1], (e, width, h), layout=layout)
    return _forward_weights(first, second, hidden)


def prepare_shared_weights(module: MegaMoeExperts, weights: tuple[torch.Tensor, torch.Tensor],
                           hidden: torch.Tensor) -> MXFP8ForwardWeights:
    """Check and borrow the current Dense forward views before route agreement."""
    h, width = module.hidden_size, module.shared_intermediate_size
    weight1, weight2 = weights

    if (not isinstance(weight1, torch.Tensor) or tuple(weight1.shape) != (2 * width, h)
            or not isinstance(weight2, torch.Tensor) or tuple(weight2.shape) != (h, width)):
        raise ValueError(f"shared_expert_weights must contain Dense roots of shapes {(2 * width, h)} and {(h, width)}")
    binding = _weight_binding(module)
    first = binding(weight1, (1, 2 * width, h), forward_axis="row")
    second = binding(weight2, (1, h, width), forward_axis="row")
    return _forward_weights(first, second, hidden)


def forward(
    module: MegaMoeExperts, hidden_states: torch.Tensor, hidden_flat: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, weights: MXFP8ForwardWeights,
    resources: Resources, route: PreparedTopKRoute, *,
    shared_weights: MXFP8ForwardWeights | None = None,
    shared_tilings: SharedMatmulTilings | None = None,
    weight_grad_buffers: Callable | None = None,
    routed_up_offload: Callable | None = None,
) -> torch.Tensor:
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone,
                               shared_tilings=shared_tilings)
    args = (hidden_states, route, topk_weights, weights, execution)
    extras = {}
    if weight_grad_buffers is not None:
        extras["direct_weight_grad"] = resources.spec.partial_weight_grad_dtype == "float32"
    if shared_weights is not None:
        extras["shared_weights"] = shared_weights
    if weight_grad_buffers is not None:
        extras["weight_grad_buffers"] = weight_grad_buffers
    if routed_up_offload is not None:
        extras["routed_up_offload"] = routed_up_offload
    return execute_mxfp8_experts(*args, **extras)

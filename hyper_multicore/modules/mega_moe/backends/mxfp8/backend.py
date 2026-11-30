# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property

import torch

from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import SPLIT_QUEUE_LAYOUT
from ...resources import _MegaMoeExecutionResources
from ...transport import require_queue_backend
from .diagnostics import prepare_mx_diagnostics
from .execution import MXFP8Execution
from .autograd import execute_mxfp8_experts
from .graph import build_mxfp8_runtime
from .launch import require_mxfp8_backend
from .shared_expert import prepare_shared_tilings as prepare_shared_tilings
from .weights import MXFP8ExpertWeightBinding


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
    host: object
    spec: object
    shared_group: torch.Tensor | None

    @cached_property
    def diagnostics(self):
        """Build the diagnostic binding only on first use."""
        return prepare_mx_diagnostics(self.host, self.spec, self.runtime.device)


def _device_runtime(host, device, spec):
    shared_group = None
    if host.shared_rows is not None:
        with torch.inference_mode(False):
            shared_group = torch.full((1,), host.shared_rows, dtype=torch.int64, device=device)
    return _DeviceRuntime(_device_bytes(serialize_runtime_config(host.config), device),
                          _device_bytes(host.gmm_descriptors, device),
                          _device_bytes(host.quant_descriptors, device),
                          _device_bytes(host.bmm_descriptors, device) if host.bmm_descriptors else None,
                          host.config.event_capacity, host, spec, shared_group)


@dataclass(frozen=True)
class _MXFP8Plan:
    spec: object
    forward: _DeviceRuntime
    backward: _DeviceRuntime | None = None


class Resources(_MegaMoeExecutionResources):
    """Own MX execution plans for the bound workspace."""
    def __init__(self, specification, tensor, *, expert_weight_layout, shared, active_specifications):
        super().__init__(
            specification, tensor, expert_weight_layout=expert_weight_layout, shared=shared,
            active_specifications=active_specifications,
        )
        self._plans = OrderedDict()

    def _initial_plan(self, tensor):
        # Capability rejection participates in the common construction collective.
        if self.spec.architecture != 3510:
            raise ValueError("MXFP8 experts require arch35")
        require_mxfp8_backend()
        if any(self.spec.shared_stage_endpoints):
            require_queue_backend(SPLIT_QUEUE_LAYOUT)

    def plan_for_capacity(self, capacity, device, *, tokens=None, shared_tilings=None):
        """Cache pointer-free Pull plans independently of the live per-expert loads."""
        coverage = self.spec.local_num_tokens if tokens is None else tokens
        if coverage > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        active_spec = replace(self.spec, local_num_tokens=coverage)
        if active_spec.dispatch_mode == 'pull':
            limit = min(active_spec.ep_size * active_spec.routed_slots, (1 << 32) - 1)
            if not 1 <= capacity <= limit:
                raise ValueError(f"Pull receive capacity must be in [1, {limit}]")
            capacity = limit
        key = (coverage, capacity, None if shared_tilings is None else shared_tilings.rows)
        plan = self._plans.get(key)
        spec = replace(active_spec, receive_capacity=capacity) if plan is None else plan.spec

        def build(forward):
            return _device_runtime(build_mxfp8_runtime(spec, forward=forward, shared_tilings=shared_tilings),
                                   device, spec)

        if plan is None:
            plan = _MXFP8Plan(spec, build(True))
        if plan.backward is None and (shared_tilings is None or shared_tilings.backward is not None):
            plan = replace(plan, backward=build(False))
        self._plans[key] = plan
        self._plans.move_to_end(key)
        while len(self._plans) > 4:
            self._plans.popitem(last=False)
        return plan


def validate_weights(module, weights, hidden):
    """Check logical shapes and physical forward inputs."""
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    for root, shape in zip(weights, shapes):
        binding = MXFP8ExpertWeightBinding(root, shape)
        physical = binding.resolve("forward")
        if any(t.device != hidden.device for t in (root, physical.col_data, physical.col_scale)):
            raise ValueError("MX physical weights and hidden states must share a device")


def validate_shared_weights(module, weights, hidden):
    """Check the local Dense weights in their original output-by-input layout."""
    h, width = module.hidden_size, module.shared_intermediate_size
    weight1, weight2 = weights
    for root, shape in ((weight1, (2 * width, h)), (weight2, (h, width))):
        if not isinstance(root, torch.Tensor) or tuple(root.shape) != shape:
            raise ValueError(f"shared_expert_weights must contain Dense roots of shapes {(2 * width, h)} and {(h, width)}")
        if root.device != hidden.device:
            raise ValueError("MX shared expert weights and hidden states must share a device")
        MXFP8ExpertWeightBinding(root, (1, *shape), forward_axis="row").resolve("forward")


def forward(module, hidden_states, hidden_flat, topk_ids, topk_weights, weights, resources, route,
            *, shared_expert_weights=None, shared_tilings=None):
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone,
                               shared_tilings=shared_tilings)
    args = (hidden_states, *weights, route, topk_weights, shapes, execution)
    if shared_expert_weights is None:
        return execute_mxfp8_experts(*args)
    return execute_mxfp8_experts(*args, shared_expert_weights=shared_expert_weights)

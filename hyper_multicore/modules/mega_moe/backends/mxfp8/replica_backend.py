# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
from collections.abc import Callable
from dataclasses import replace

from hyper_multicore import shmem
from .autograd import execute_mxfp8_experts
from .backend import (_device_runtime, _MXFP8Plan, Resources as RoutedResources, prepare_shared_tilings,
                      prepare_shared_weights, prepare_weights)
from .recompute import build_input_recompute_runtime
from .replica_execution import IndexedReplicaExecution, MXFP8Execution
from .replica_graph import _mx_gradient_ready_events, build_mxfp8_runtime
from .replica_input_pipeline import fuse_replica_input_replay


__all__ = ["Resources", "forward", "prepare_weights", "prepare_shared_weights", "prepare_shared_tilings"]


class Resources(RoutedResources):
    """Cache the FIFO plans for the physical home and guest slots."""

    def _build_phase_runtime(self, spec, device, shared_tilings, is_forward, fuse_expert_replay, *,
                             retain_backward=True):
        runtime = super()._build_phase_runtime(
            spec, device, shared_tilings, is_forward, fuse_expert_replay, retain_backward=retain_backward)
        if is_forward:
            return runtime
        events = _mx_gradient_ready_events(runtime.host.config, spec.local_experts, spec.num_cube_cores, indexed=True)
        return replace(runtime, host=replace(runtime.host, gradient_ready_events=events))

    def plan_for_capacity(self, capacity, device, *, tokens=None, shared_tilings=None, retain_backward=True,
                          route_experts=None, row_only_input=False, packed_input=False, guest_bands=False):
        """Select capacity and format without caching placement contents."""
        if self.spec.fuse_token_permute:
            return super().plan_for_capacity(capacity, device, tokens=tokens, shared_tilings=shared_tilings,
                                             retain_backward=retain_backward)
        tokens = self.spec.local_num_tokens if tokens is None else tokens
        if tokens > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        shared_key = retain_backward if shared_tilings is None else shared_tilings.plan_key()
        key = tokens, capacity, route_experts, row_only_input, packed_input, guest_bands, shared_key
        if key not in self._plans:
            spec = replace(self.route_spec(route_experts), local_num_tokens=tokens, receive_capacity=capacity)
            # Token QP0 can stripe onto QP5 only after reserving QP1..4 for replica traffic.
            stripe = shmem.debug_state()['config']['udma_qp_count'] > 5
            common = {"home_experts": self.spec.local_experts, "guest_bands": guest_bands, "stripe": stripe}
            forward_plan = build_mxfp8_runtime(spec, forward=True, row_only_input=row_only_input,
                                               packed_input=packed_input, shared_tilings=shared_tilings, **common)
            backward = None
            restore = spec.recompute.permute and not packed_input
            need_backward = retain_backward if shared_tilings is None else shared_tilings.backward is not None
            if need_backward:
                host = build_mxfp8_runtime(spec, forward=False, shared_tilings=shared_tilings, **common)
                if restore and spec.dispatch_mode == "push":
                    host = fuse_replica_input_replay(host, spec)
                backward = _device_runtime(host, device, spec)
            replay = None
            if restore and backward is not None and not backward.host.replica_replay:
                # Preserve the shared event layout, but replay only the routed input columns.
                columns = replace(spec, apply_probs_before_fc2=False, shared_single_axis=False)
                plain = build_mxfp8_runtime(columns, forward=True, include_shared=False, **common)
                replay = _device_runtime(build_input_recompute_runtime(columns, replica_forward=plain), device, columns)
            self._plans[key] = _MXFP8Plan(spec, _device_runtime(forward_plan, device, spec),
                                         backward, input_recompute=replay)
        self._plans.move_to_end(key)
        while len(self._plans) > 8:
            self._plans.popitem(last=False)
        return self._plans[key]


def forward(module, hidden_states, hidden_flat, topk_ids, topk_weights, weights, resources, route, *,
            shared_weights=None, shared_tilings=None,
            weight_grad_buffers: Callable | None = None, routed_up_offload: Callable | None = None):
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    executor = IndexedReplicaExecution if getattr(route, "indexed_dispatch", False) else MXFP8Execution
    execution = executor(resources, route.weight_binding, module.nograd_no_clone, shared_tilings)
    return execute_mxfp8_experts(
        hidden_states, route, topk_weights, weights, execution, shared_weights=shared_weights,
        weight_grad_buffers=weight_grad_buffers, direct_weight_grad=True, routed_up_offload=routed_up_offload,
    )

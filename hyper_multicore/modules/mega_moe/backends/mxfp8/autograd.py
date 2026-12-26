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
"""Autograd handoff between current MXFP8 root Parameters and physical execution."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ...route import PreparedTopKRoute
from .weights import MXFP8ForwardWeights


@dataclass(frozen=True)
class MXFP8ForwardState:
    """Owned output, ordinary saved activations and execution metadata for backward."""

    output: torch.Tensor
    saved_tensors: tuple[torch.Tensor, ...]
    metadata: Any
    workspace: Any = None
    routed_up: torch.Tensor | None = None
    routed_up_rows: int | None = None


def _weight_gradient_destinations(provider, bindings, physical_weights, direct_weight_grad):
    """Validate the per-backward external destinations before launch."""
    roots = tuple(binding.root for binding in bindings)
    external = provider(roots)
    if external is None:
        return None
    destinations, accumulate_mask, commit = external
    if len(destinations) != len(roots):
        raise ValueError("Each MXFP8 weight requires a corresponding gradient destination")
    for target, root in zip(destinations, roots):
        if (target.shape != root.shape or target.device != root.device or target.requires_grad
                or target.dtype != torch.float32 or not target.is_contiguous()):
            raise ValueError("MXFP8 weight-gradient destinations must be contiguous FP32 root-shaped tensors")
    if (not isinstance(accumulate_mask, int) or isinstance(accumulate_mask, bool)
            or not 0 <= accumulate_mask < (1 << len(destinations))):
        raise ValueError("Invalid MXFP8 weight-gradient accumulation mask")
    if direct_weight_grad and accumulate_mask:
        raise ValueError("Direct FP32 weight-gradient outputs require a zero accumulation mask")
    if not callable(commit):
        raise TypeError("MXFP8 weight-gradient commit must be callable")
    _validate_gradient_storage(destinations, roots, physical_weights)
    return external


def _validate_gradient_storage(destinations, roots, physical_weights):
    """Check the actual MX weight operands and retain logical-root alias protection."""
    operands = (tensor for weight in physical_weights
                for tensor in (weight.row_data, weight.row_scale, weight.col_data, weight.col_scale)
                if tensor is not None and tensor.numel())
    occupied = [_contiguous_range(tensor) for tensor in operands]
    for target in destinations:
        if not target.numel():
            continue
        start, end = _contiguous_range(target)
        # FSDP wrappers expose a logical parameter without addressable storage.
        # Storage identity also protects ordinary roots without dereferencing wrappers.
        # pylint: disable-next=protected-access,c-extension-no-member
        aliases_root = any(torch._C._is_alias_of(target, root) for root in roots)
        if aliases_root or any(start < other_end and other_start < end for other_start, other_end in occupied):
            raise ValueError("MXFP8 weight-gradient destinations must not overlap weights or each other")
        occupied.append((start, end))


def _contiguous_range(tensor):
    """Use the logical byte span of a contiguous view into physical storage."""
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _offload_activations(ctx, state, callback):
    """Replace the saved FC1 output with this invocation's restore handle."""
    saved = state.saved_tensors
    tensor = state.routed_up
    if tensor is None:
        return saved
    rows = state.routed_up_rows
    if rows is not None and not 0 < rows <= tensor.shape[0]:
        raise ValueError("MXFP8 GMM1 local rows exceed the physical buffer")
    # Offload engines can release the entire allocation. Never pass them a view.
    value = tensor if rows is None or rows == tensor.shape[0] else tensor[:rows].clone()
    restore = callback(value)
    if restore is None:
        return saved
    if not callable(restore):
        raise TypeError("MXFP8 GMM1 offload must return a callable restore or None")
    slot = next(index for index, value in enumerate(saved) if value is tensor)
    ctx.routed_up_restore = (slot, restore, value.shape, tensor.dtype, tensor.device, tensor.shape[0])
    return (*saved[:slot], None, *saved[slot + 1:])


def _restore_up(value, shape, dtype, device, capacity):
    """Restore the original execution stride after checking the callback's logical result."""
    if (not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype
            or value.device != device or not value.is_contiguous()):
        raise ValueError("MXFP8 GMM1 restore must return a contiguous tensor matching the saved activation")
    if shape[0] == capacity:
        return value
    physical = value.new_empty((capacity, *shape[1:]))
    physical[:shape[0]].copy_(value)
    physical[shape[0]:].zero_()
    return physical


def _resolve_backward_weights(ctx):
    """Resolve phase-local physical weights after framework materialization."""
    weight1 = ctx.weight1.resolve('backward')
    weight2 = ctx.weight2.resolve('backward')
    shared = None
    replay = {}
    if ctx.shared_weights is not None:
        shared_w1, shared_w2 = ctx.shared_weights
        shared = shared_w1.resolve('backward'), shared_w2.resolve('backward')
        if ctx.execution.resources.spec.recompute.shared == "full":
            replay['shared_forward_weight1'] = shared_w1.resolve('forward')
    return weight1, weight2, shared, replay


def _prepare_backward(ctx):
    """Resolve current physical weights and restore saved state before submission."""
    if getattr(ctx, "managed_weights", None) is not None:
        ctx.managed_weights.begin_backward()
        saved = ctx.saved_tensors
        weight1, weight2 = ctx.managed_weights.acquire(None)
        options = {}
        if getattr(ctx.execution_metadata, "exact_physical", False):
            take = getattr(ctx.managed_weights, "take_zeroed_grads", None)
            if take is not None:
                gradients = take()
                if gradients is not None:
                    _validate_gradient_storage(gradients, (), (weight1, weight2))
                    options["zeroed_grads"] = gradients
        return weight1, weight2, None, options, None, saved
    weight1, weight2, shared_weights, replay = _resolve_backward_weights(ctx)
    saved = ctx.saved_tensors
    external = None
    if ctx.weight_grad_buffers is not None:
        bindings = (ctx.weight1, ctx.weight2, *(ctx.shared_weights or ()))
        physical_weights = (weight1, weight2, *(shared_weights or ()), *replay.values())
        external = _weight_gradient_destinations(ctx.weight_grad_buffers, bindings, physical_weights,
                                                 ctx.direct_weight_grad)
        if external is not None:
            destinations, accumulate_mask, _ = external
            replay.update(weight_grad_destinations=destinations, accumulate_mask=accumulate_mask)
    if ctx.routed_up_restore is not None:
        slot, restore, shape, dtype, device, capacity = ctx.routed_up_restore
        routed_up = _restore_up(restore(), shape, dtype, device, capacity)
        saved = (*saved[:slot], routed_up, *saved[slot + 1:])
        # The original restore handle may be consumed by this call.
        # pylint: disable-next=protected-access,c-extension-no-member
        retain = torch._C._autograd._get_current_graph_task_keep_graph()
        ctx.routed_up_restore = (
            (slot, lambda: routed_up, routed_up.shape, dtype, device, capacity) if retain else None
        )
    return weight1, weight2, shared_weights, replay, external, saved


class _MXFP8ExpertsFunction(torch.autograd.Function):
    """Retain one MX invocation for autograd and resolve current weights by phase."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        root1: torch.Tensor,
        root2: torch.Tensor,
        route: PreparedTopKRoute,
        probs: torch.Tensor,
        weights: MXFP8ForwardWeights | tuple[torch.Tensor, torch.Tensor],
        execution: Any,
        grad_enabled: bool,
        shared_root1: torch.Tensor | None,
        shared_root2: torch.Tensor | None,
        shared_weights: MXFP8ForwardWeights | None,
        weight_grad_buffers: Callable | None,
        routed_up_offload: Callable[[torch.Tensor], Callable[[], torch.Tensor] | None] | None,
        direct_weight_grad: bool,
    ) -> torch.Tensor:
        """Run the MX graph and retain this invocation when gradients are required."""
        ctx.managed_weights = route.weight_binding if isinstance(weights, tuple) else None
        del shared_root1, shared_root2  # Explicit tensor inputs carry the shared weight gradients.
        ctx.shared_weights = shared_weights.bindings if shared_weights is not None else None
        retain_backward = grad_enabled and any(ctx.needs_input_grad)
        if ctx.managed_weights is None:
            ctx.weight1, ctx.weight2 = weights.bindings
            physical = weights.physical
        else:
            physical = ctx.managed_weights.acquire((root1, root2))
        try:
            state = execution.forward(hidden, route, probs, *physical, retain_backward,
                                      shared_weights.physical if shared_weights is not None else None)
        finally:
            if ctx.managed_weights is not None:
                ctx.managed_weights.release()
        ctx.execution = execution
        ctx.weight_grad_buffers = weight_grad_buffers
        ctx.execution_metadata = state.metadata
        ctx.direct_weight_grad = direct_weight_grad
        ctx.routed_up_restore = None
        ctx.backward_failed = False
        saved = state.saved_tensors
        if retain_backward and routed_up_offload is not None:
            saved = _offload_activations(ctx, state, routed_up_offload)
        ctx.save_for_backward(*saved)
        ctx.workspace = state.workspace if retain_backward else None
        if ctx.workspace is not None:
            ctx.workspace.track_graph(ctx)
        return state.output

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[Any, ...]:
        """Resolve backward weight storage and return logical gradients."""
        if ctx.backward_failed:
            raise RuntimeError("MegaMoE backward already failed for this output. Run forward again before backward.")
        completed = False
        try:
            weight1, weight2, shared_weights, replay, external, saved = _prepare_backward(ctx)
            managed = ctx.managed_weights
            try:
                dx, dp, dw1, dw2, shared_grads = ctx.execution.backward(
                    gradient, saved, ctx.execution_metadata, weight1, weight2, shared_weights, **replay,
                )
                if managed is not None:
                    dw1, dw2 = managed.gradients((dw1, dw2), None)
            finally:
                if managed is not None:
                    managed.release()
            if managed is not None:
                managed.finish_backward()
            dw_shared1, dw_shared2 = None, None
            if external is not None:
                external[2]()
                dw1 = dw2 = None
            elif shared_grads is not None:
                dw_shared1, dw_shared2 = (grad.reshape(binding.root.shape).to(dtype=binding.root.dtype)
                                          for binding, grad in zip(ctx.shared_weights, shared_grads))
            if dw1 is not None and managed is None:
                dw1 = dw1.reshape(ctx.weight1.root.shape).to(dtype=ctx.weight1.root.dtype)
                dw2 = dw2.reshape(ctx.weight2.root.shape).to(dtype=ctx.weight2.root.dtype)
            completed = True
            return dx, dw1, dw2, None, dp, None, None, None, dw_shared1, dw_shared2, None, None, None, None
        finally:
            if not completed:
                # Preparation may already have consumed a one-shot restore handle.
                ctx.backward_failed = True
                ctx.routed_up_restore = None
                if ctx.managed_weights is not None:
                    ctx.managed_weights.fail()
            # The native autograd task owns the retain_graph flag.
            if ctx.workspace is not None and (
                not completed or not torch._C._autograd._get_current_graph_task_keep_graph()  # pylint: disable=protected-access
            ):
                ctx.workspace.release_graph(ctx)


def execute_mxfp8_experts(
    hidden: torch.Tensor,
    route: PreparedTopKRoute,
    probs: torch.Tensor,
    weights: MXFP8ForwardWeights | tuple[torch.Tensor, torch.Tensor],
    execution: Any,
    *,
    shared_weights: MXFP8ForwardWeights | None = None,
    weight_grad_buffers: Callable | None = None,
    routed_up_offload: Callable[[torch.Tensor], Callable[[], torch.Tensor] | None] | None = None,
    direct_weight_grad: bool = False,
) -> torch.Tensor:
    """Keep root identity across phases and expose physical execution to autograd.

    Pass checked forward views without retaining them for backward.
    Keep the trainable roots as explicit autograd inputs.
    """
    roots = weights if isinstance(weights, tuple) else tuple(
        binding.root for binding in weights.bindings
    )
    shared_roots = tuple(binding.root for binding in shared_weights.bindings) if shared_weights else (None, None)
    return _MXFP8ExpertsFunction.apply(
        hidden, *roots, route, probs, weights, execution, torch.is_grad_enabled(),
        *shared_roots, shared_weights, weight_grad_buffers, routed_up_offload, direct_weight_grad,
    )

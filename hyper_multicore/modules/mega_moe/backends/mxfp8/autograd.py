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
import torch.distributed as dist

from ...route import PreparedTopKRoute
from .weights import MXFP8ExpertWeightBinding, MXFP8SharedForwardWeights


@dataclass(frozen=True)
class MXFP8ForwardState:
    """Owned output, ordinary saved activations and execution metadata for backward."""

    output: torch.Tensor
    saved_tensors: tuple[torch.Tensor, ...]
    metadata: Any
    workspace: Any = None
    routed_up: torch.Tensor | None = None


def _weight_gradient_destinations(provider, bindings, direct_weight_grad):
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
    storages = [root.untyped_storage() for root in roots if root.numel()]
    occupied = [(storage.data_ptr(), storage.data_ptr() + storage.nbytes()) for storage in storages]
    for target in destinations:
        if target.numel():
            start, end = target.data_ptr(), target.data_ptr() + target.numel() * target.element_size()
            if any(start < other_end and other_start < end for other_start, other_end in occupied):
                raise ValueError("MXFP8 weight-gradient destinations must not overlap weights or each other")
            occupied.append((start, end))
    return external


def _agree_callback_failure(group, device, error, stage):
    """Converge an opt-in framework failure before a peer can enter dependent work."""
    if group is not None:
        status = torch.tensor(int(error is not None), device=device, dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
        if status.item() and error is None:
            raise RuntimeError(f"MegaMoE {stage} failed on another EP rank")
    if error is not None:
        raise error


def _offload_activations(ctx, state, callback, device):
    """Store the restore handle only after every participating rank has prepared it."""
    saved = state.saved_tensors
    handle = error = None
    try:
        if callback is not None and state.routed_up is not None:
            tensor = state.routed_up
            restore = callback(tensor)
            if restore is not None:
                if not callable(restore):
                    raise TypeError("MXFP8 GMM1 offload must return a callable restore or None")
                slot = next(index for index, value in enumerate(saved) if value is tensor)
                handle = (slot, restore, tensor.shape, tensor.dtype, tensor.device)
                saved = (*saved[:slot], None, *saved[slot + 1:])
    except Exception as cause:  # pylint: disable=broad-exception-caught
        error = cause
    _agree_callback_failure(ctx.callback_group, device, error, "activation offload")
    ctx.routed_up_restore = handle
    return saved


def _prepare_framework_backward(ctx, gradient, saved, replay):
    """Validate the local buffers and restore required activations before device submission."""
    external = error = None
    next_restore = ctx.routed_up_restore
    try:
        if ctx.weight_grad_buffers is not None:
            bindings = (ctx.weight1, ctx.weight2, *(ctx.shared_weights or ()))
            external = _weight_gradient_destinations(ctx.weight_grad_buffers, bindings, ctx.direct_weight_grad)
            if external is not None:
                destinations, accumulate_mask, _ = external
                replay.update(weight_grad_destinations=destinations, accumulate_mask=accumulate_mask)
        if next_restore is not None:
            slot, restore, shape, dtype, device = next_restore
            routed_up = restore()
            if (not isinstance(routed_up, torch.Tensor) or routed_up.shape != shape
                    or routed_up.dtype != dtype or routed_up.device != device or not routed_up.is_contiguous()):
                raise ValueError("MXFP8 GMM1 restore must return a contiguous tensor matching the saved activation")
            saved = (*saved[:slot], routed_up, *saved[slot + 1:])
            # The original restore handle may be consumed by this call.
            retain = torch._C._autograd._get_current_graph_task_keep_graph()  # pylint: disable=protected-access
            next_restore = (slot, lambda: routed_up, shape, dtype, device) if retain else None
    except Exception as cause:  # pylint: disable=broad-exception-caught
        error = cause
    _agree_callback_failure(ctx.callback_group, gradient.device, error, "backward callback preparation")
    ctx.routed_up_restore = next_restore
    return external, saved


def _commit_framework_backward(ctx, gradient, external):
    """Commit on the submission stream and converge failures in the opt-in path."""
    error = None
    try:
        if external is not None:
            external[2]()
    except Exception as cause:  # pylint: disable=broad-exception-caught
        error = cause
    _agree_callback_failure(ctx.callback_group, gradient.device, error, "weight-gradient commit")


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
        shapes: tuple[tuple[int, int, int], tuple[int, int, int]],
        execution: Any,
        grad_enabled: bool,
        shared_root1: torch.Tensor | None,
        shared_root2: torch.Tensor | None,
        shared_weights: MXFP8SharedForwardWeights | None,
        weight_grad_buffers: Callable | None,
        routed_up_offload: Callable[[torch.Tensor], Callable[[], torch.Tensor] | None] | None,
        callback_group: Any,
        direct_weight_grad: bool,
    ) -> torch.Tensor:
        """Run the MX graph and retain this invocation when gradients are required."""
        ctx.weight1 = MXFP8ExpertWeightBinding(root1, shapes[0])
        ctx.weight2 = MXFP8ExpertWeightBinding(root2, shapes[1])
        del shared_root1, shared_root2  # Explicit tensor inputs carry the shared weight gradients.
        ctx.shared_weights = shared_weights.bindings if shared_weights is not None else None
        retain_backward = grad_enabled and any(ctx.needs_input_grad)
        state = execution.forward(
            hidden, route, probs, ctx.weight1.resolve('forward'), ctx.weight2.resolve('forward'),
            retain_backward, shared_weights.physical if shared_weights is not None else None,
        )
        ctx.execution = execution
        ctx.weight_grad_buffers = weight_grad_buffers
        ctx.execution_metadata = state.metadata
        ctx.callback_group = callback_group
        ctx.direct_weight_grad = direct_weight_grad
        ctx.has_offload_callback = routed_up_offload is not None
        ctx.routed_up_restore = None
        saved = state.saved_tensors
        if retain_backward and routed_up_offload is not None:
            saved = _offload_activations(ctx, state, routed_up_offload, hidden.device)
        ctx.save_for_backward(*saved)
        ctx.workspace = state.workspace if retain_backward else None
        if ctx.workspace is not None:
            ctx.workspace.track_graph(ctx)
        return state.output

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[Any, ...]:
        """Resolve backward weight storage and return logical gradients."""
        # Parameter materialization hooks replace physical fields on the retained roots.
        # Never reuse the forward-only physical views held by native launch code.
        weight1 = ctx.weight1.resolve('backward')
        weight2 = ctx.weight2.resolve('backward')
        shared_weights = None
        if ctx.shared_weights is not None:
            shared_w1, shared_w2 = ctx.shared_weights
            shared_weights = shared_w1.resolve('backward'), shared_w2.resolve('backward')
        replay = {}
        if ctx.shared_weights is not None and ctx.execution.resources.spec.recompute.shared == "full":
            # FSDP must rematerialize this phase's forward axis; no gathered view survives forward.
            replay['shared_forward_weight1'] = ctx.shared_weights[0].resolve('forward')
        external, saved = None, ctx.saved_tensors
        completed = False
        try:
            if ctx.weight_grad_buffers is not None or ctx.has_offload_callback:
                external, saved = _prepare_framework_backward(ctx, gradient, saved, replay)
            dx, dp, dw1, dw2, shared_grads = ctx.execution.backward(
                gradient, saved, ctx.execution_metadata, weight1, weight2, shared_weights, **replay,
            )
            if ctx.weight_grad_buffers is not None:
                _commit_framework_backward(ctx, gradient, external)
            dw_shared1, dw_shared2 = None, None
            if external is not None:
                dw1 = dw2 = None
            elif shared_grads is not None:
                dw_shared1, dw_shared2 = (grad.reshape(binding.root.shape).to(dtype=binding.root.dtype)
                                          for binding, grad in zip(ctx.shared_weights, shared_grads))
            if dw1 is not None:
                dw1 = dw1.reshape(ctx.weight1.root.shape).to(dtype=ctx.weight1.root.dtype)
                dw2 = dw2.reshape(ctx.weight2.root.shape).to(dtype=ctx.weight2.root.dtype)
            completed = True
            return dx, dw1, dw2, None, dp, None, None, None, dw_shared1, dw_shared2, None, None, None, None, None
        finally:
            # The native autograd task owns the retain_graph flag.
            if ctx.workspace is not None and (
                not completed or not torch._C._autograd._get_current_graph_task_keep_graph()  # pylint: disable=protected-access
            ):
                ctx.workspace.release_graph(ctx)


def execute_mxfp8_experts(
    hidden: torch.Tensor,
    root1: torch.Tensor,
    root2: torch.Tensor,
    route: PreparedTopKRoute,
    probs: torch.Tensor,
    shapes: tuple[tuple[int, int, int], tuple[int, int, int]],
    execution: Any,
    *,
    shared_weights: MXFP8SharedForwardWeights | None = None,
    weight_grad_buffers: Callable | None = None,
    routed_up_offload: Callable[[torch.Tensor], Callable[[], torch.Tensor] | None] | None = None,
    callback_group: Any = None,
    direct_weight_grad: bool = False,
) -> torch.Tensor:
    """Keep root identity across phases and expose physical execution to autograd.

    Pass checked shared forward views without retaining them for backward.
    Keep the trainable roots as explicit autograd inputs.
    """
    shared_roots = tuple(binding.root for binding in shared_weights.bindings) if shared_weights else (None, None)
    return _MXFP8ExpertsFunction.apply(
        hidden, root1, root2, route, probs, shapes, execution, torch.is_grad_enabled(),
        *shared_roots, shared_weights, weight_grad_buffers, routed_up_offload, callback_group, direct_weight_grad,
    )

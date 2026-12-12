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
from .weights import MXFP8ExpertWeightBinding, MXFP8SharedForwardWeights


@dataclass(frozen=True)
class MXFP8ForwardState:
    """Owned output, ordinary saved activations and execution metadata for backward."""

    output: torch.Tensor
    saved_tensors: tuple[torch.Tensor, ...]
    metadata: Any
    workspace: Any = None
    routed_up: torch.Tensor | None = None


def _weight_gradient_destinations(provider, bindings):
    roots = tuple(binding.root for binding in bindings)
    external = provider(roots)
    if external is None:
        return None
    destinations, accumulate_mask, _ = external
    if len(destinations) != len(roots):
        raise ValueError("Each MXFP8 weight requires a corresponding gradient destination")
    for target, root in zip(destinations, roots):
        if (target.shape != root.shape or target.device != root.device or target.requires_grad
                or target.dtype != torch.float32 or not target.is_contiguous()):
            raise ValueError("MXFP8 weight-gradient destinations must be contiguous FP32 root-shaped tensors")
    if not 0 <= accumulate_mask < (1 << len(destinations)):
        raise ValueError("Invalid MXFP8 weight-gradient accumulation mask")
    return external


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
        saved = state.saved_tensors
        ctx.routed_up_restore = None
        if retain_backward and routed_up_offload is not None and state.routed_up is not None:
            restore = routed_up_offload(state.routed_up)
            if restore is not None:
                slot = next(index for index, tensor in enumerate(saved) if tensor is state.routed_up)
                saved = (*saved[:slot], None, *saved[slot + 1:])
                ctx.routed_up_restore = (slot, restore)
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
        external = None
        if ctx.weight_grad_buffers is not None:
            bindings = (ctx.weight1, ctx.weight2, *(ctx.shared_weights or ()))
            external = _weight_gradient_destinations(ctx.weight_grad_buffers, bindings)
        if external is not None:
            destinations, accumulate_mask, commit = external
            replay.update(weight_grad_destinations=destinations, accumulate_mask=accumulate_mask)
        saved = ctx.saved_tensors
        if ctx.routed_up_restore is not None:
            slot, restore = ctx.routed_up_restore
            routed_up = restore()
            saved = (*saved[:slot], routed_up, *saved[slot + 1:])
            # An offload handle may be consumed on first restore. Retained graphs reuse the tensor.
            # pylint: disable-next=protected-access
            retain = torch._C._autograd._get_current_graph_task_keep_graph()
            ctx.routed_up_restore = (slot, lambda: routed_up) if retain else None
        dx, dp, dw1, dw2, shared_grads = ctx.execution.backward(
            gradient, saved, ctx.execution_metadata, weight1, weight2, shared_weights, **replay,
        )
        dw_shared1, dw_shared2 = None, None
        if external is not None:
            commit()
            dw1 = dw2 = None
        elif shared_grads is not None:
            dw_shared1, dw_shared2 = (grad.reshape(binding.root.shape).to(dtype=binding.root.dtype)
                                      for binding, grad in zip(ctx.shared_weights, shared_grads))
        if dw1 is not None:
            dw1 = dw1.reshape(ctx.weight1.root.shape).to(dtype=ctx.weight1.root.dtype)
            dw2 = dw2.reshape(ctx.weight2.root.shape).to(dtype=ctx.weight2.root.dtype)
        # The native autograd task owns the retain_graph flag.
        # pylint: disable-next=protected-access
        if ctx.workspace is not None and not torch._C._autograd._get_current_graph_task_keep_graph():
            ctx.workspace.release_graph(ctx)
        return dx, dw1, dw2, None, dp, None, None, None, dw_shared1, dw_shared2, None, None, None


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
) -> torch.Tensor:
    """Keep root identity across phases and expose physical execution to autograd.

    Pass checked shared forward views without retaining them for backward.
    Keep the trainable roots as explicit autograd inputs.
    """
    shared_roots = tuple(binding.root for binding in shared_weights.bindings) if shared_weights else (None, None)
    return _MXFP8ExpertsFunction.apply(
        hidden, root1, root2, route, probs, shapes, execution, torch.is_grad_enabled(),
        *shared_roots, shared_weights, weight_grad_buffers, routed_up_offload,
    )

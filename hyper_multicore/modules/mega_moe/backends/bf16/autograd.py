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
"""Differentiable autograd function for the low-level MegaMoe ABI."""

from __future__ import annotations

import os

from dataclasses import dataclass, replace
from typing import Any

import torch

from hyper_multicore._loader import load_torch_npu
from hyper_multicore.torch import ops as multicore_ops

from ...probability import PROBABILITY_PLANES, probability_stride
from .plan import MegaMoePlan, record_plan_stream
from ...route import PreparedTopKRoute, RouteMetadata, restore_topk_output
from ...workspace import MegaMoeWorkspace


@dataclass(frozen=True)
class _ForwardIntermediates:
    """Forward tensors owned by one autograd invocation."""

    up_proj: Any
    activation: Any
    down_proj: Any


@dataclass(frozen=True)
class _SavedBackwardState:
    """Forward tensors and route metadata restored by backward."""

    dispatch: Any
    up_proj: Any
    activation: Any
    weight1: Any
    weight2: Any
    group_list: Any
    dispatch_src_off: Any
    dispatch_target_off: Any
    dispatch_size: Any
    combine_src_off: Any
    combine_target_off: Any
    combine_size: Any


@dataclass(frozen=True)
class _BackwardIntermediates:
    """Backward tensors owned by one autograd invocation."""

    grad_weight1: Any
    grad_weight2: Any
    act_grad: Any
    swiglu_grad: Any
    gate_dx: Any


@dataclass(frozen=True)
class _ForwardExecution:
    """Borrowed workspace and event state for one forward launch."""

    dispatch: Any
    source: Any
    combine: Any
    event_counters: Any
    gmm_workspace: Any
    intermediates: _ForwardIntermediates


@dataclass(frozen=True)
class _BackwardExecution:
    """Borrowed workspace and event state for one backward launch."""

    dispatch: Any
    grad_x: Any
    event_counters: Any
    gmm_workspace: Any
    swiglu_workspace: Any
    intermediates: _BackwardIntermediates


@dataclass(frozen=True)
class TokenContext:
    """Input token-routing context for integrated gradient restoration."""

    routed_tokens: torch.Tensor | None
    unpermute_mapping: torch.Tensor
    token_rows: int
    top_k: int
    real_rows: int
    total_rows: int


@dataclass(frozen=True)
class OutputContext:
    """Output weighting and identity-passthrough context for integrated restoration."""

    unpermute_mapping: torch.Tensor
    real_rows: int
    total_rows: int
    identity_tokens: torch.Tensor | None = None


def _workspace_tensor(tensor: Any | None, name: str) -> Any:
    """Return an initialized workspace tensor or raise an invariant error."""
    if tensor is None:
        raise RuntimeError(f"MegaMoe workspace {name} is not initialized.")
    return tensor


def _dispatch_and_source(spec: Any, workspace: Any, rows: Any, capacity: int) -> tuple[Any, Any]:
    """Select transport storage while retaining a source-ready stream dependency."""
    if getattr(spec, "dispatch_mode", "push") == "push":
        return _workspace_tensor(workspace.expert_buffer, "expert_buffer"), rows
    source = _workspace_tensor(workspace.source_buffer, "source_buffer")[:rows.shape[0]]
    if source.data_ptr() != rows.data_ptr():
        source.copy_(rows)
    dispatch = torch.empty((capacity, spec.hidden_size), dtype=rows.dtype, device=rows.device)
    return dispatch, source


def _kernel_workspace(workspace: MegaMoeWorkspace, spec: Any) -> torch.Tensor:
    """Use the reserved native scratch port for declared probability planes."""
    if spec.apply_probs_before_fc2:
        return workspace.probabilities(spec).raw
    return _workspace_tensor(workspace.gmm_workspace, "gmm_workspace")


def _stage_probabilities(
    workspace: MegaMoeWorkspace, mapping: torch.Tensor, probs: torch.Tensor, spec: Any,
) -> None:
    """Publish source probabilities in the current expert-major permutation."""
    if probs.numel():
        # Preserve local input bounds: the upstream scatter tiling depends on this shape.
        load_torch_npu().npu_scatter_nd_update_(
            workspace.probabilities(spec).slice(probs.numel()),
            mapping.view(-1, 1), probs.reshape(-1))


def _restore_unweighted_output(rows: torch.Tensor, mapping: torch.Tensor, top_k: int) -> torch.Tensor:
    """The transpose of token expansion sums Top-K rows without weighting again."""
    return multicore_ops.moe_token_permute_grad(rows, mapping, rows.shape[0] // top_k, top_k)


def _assemble_context_output(combine: torch.Tensor, output_context: OutputContext) -> torch.Tensor:
    """Build the owned [total_rows, hidden] buffer from SHMEM combine and optional identity suffix."""
    real_rows = output_context.real_rows
    total_rows = output_context.total_rows
    if total_rows == 0:
        return combine[:0].clone()
    identity = output_context.identity_tokens
    if real_rows == 0:
        if identity is None:
            raise ValueError("OutputContext requires identity_tokens when real_rows == 0 and total_rows > 0.")
        return identity.contiguous()
    if identity is None or real_rows == total_rows:
        return combine[:real_rows].clone()
    assembled = combine.new_empty((total_rows, combine.shape[1]))
    assembled[:real_rows].copy_(combine[:real_rows])
    assembled[real_rows:].copy_(identity)
    return assembled


def _stage_output_context_backward(
    ctx: Any,
    grad_output: Any,
    permutation_inputs: tuple[Any, ...],
    output_ctx: OutputContext,
) -> tuple[Any, Any]:
    """Run fused unpermute backward and stage real gradients directly into kernel source storage."""
    mapping, expert_output, probs = permutation_inputs
    real_rows = output_ctx.real_rows
    total_rows = output_ctx.total_rows
    zero_rows = total_rows - real_rows
    pull = getattr(ctx.plan.spec, "dispatch_mode", "push") == "pull"
    grad_probs = torch.empty_like(probs)
    if total_rows == 0:
        source = (
            _workspace_tensor(ctx.workspace.source_buffer, "source_buffer")[:0]
            if pull else grad_output.new_empty((0, grad_output.shape[1]))
        )
        ctx._backward_identity_grad = None
    elif pull:
        source_buf = _workspace_tensor(ctx.workspace.source_buffer, "source_buffer")
        if source_buf.shape[0] >= total_rows:
            grad_all = source_buf[:total_rows]
            multicore_ops.mega_moe_unpermute_grad_out(
                expert_output, grad_output, mapping, probs, grad_all, grad_probs
            )
            source = grad_all[:real_rows]
            ctx._backward_identity_grad = grad_all[real_rows:] if zero_rows > 0 else None
        else:
            grad_all = grad_output.new_empty((total_rows, grad_output.shape[1]))
            multicore_ops.mega_moe_unpermute_grad_out(
                expert_output, grad_output, mapping, probs, grad_all, grad_probs
            )
            source = source_buf[:real_rows]
            if real_rows > 0:
                source.copy_(grad_all[:real_rows])
            ctx._backward_identity_grad = grad_all[real_rows:] if zero_rows > 0 else None
    else:
        grad_all = grad_output.new_empty((total_rows, grad_output.shape[1]))
        multicore_ops.mega_moe_unpermute_grad_out(
            expert_output, grad_output, mapping, probs, grad_all, grad_probs
        )
        source = grad_all[:real_rows]
        ctx._backward_identity_grad = grad_all[real_rows:] if zero_rows > 0 else None
    return source, grad_probs.to(ctx.topk_dtype) if ctx.needs_input_grad[7] else None


def _stage_backward_source(ctx: Any, grad_output: Any, permutation_inputs: tuple[Any, ...]) -> tuple[Any, Any]:
    """Stage backward tokens and probabilities before expert scratch allocation."""
    output_ctx = getattr(ctx, "output_context", None)
    if isinstance(output_ctx, OutputContext):
        return _stage_output_context_backward(ctx, grad_output, permutation_inputs, output_ctx)
    if ctx.plan.spec.apply_probs_before_fc2:
        mapping, probs = permutation_inputs
        source = (ctx.workspace.source_buffer[:ctx.source_rows]
                  if ctx.plan.spec.dispatch_mode == "pull" else grad_output.new_empty(
                      (ctx.source_rows, ctx.plan.spec.hidden_size)))
        if ctx.source_rows:
            # Consume the saved exact permutation instead of sorting expert IDs again.
            multicore_ops.moe_token_permute_from_mapping_out(
                grad_output.contiguous(), mapping, probs, source,
                ctx.workspace.probabilities(ctx.plan.spec).slice(ctx.source_rows))
        return source, None
    if getattr(ctx.plan.spec, "dispatch_mode", "push") == "push":
        return grad_output, None
    source = _workspace_tensor(ctx.workspace.source_buffer, "source_buffer")[:ctx.source_rows]
    if not ctx.has_unpermute:
        source.copy_(grad_output)
        return source, None
    mapping, expert_output, probs = permutation_inputs
    grad_probs = torch.empty_like(probs)
    if ctx.source_rows:
        multicore_ops.mega_moe_unpermute_grad_out(expert_output, grad_output, mapping, probs, source, grad_probs)
    return source, grad_probs.to(ctx.topk_dtype) if ctx.needs_input_grad[7] else None


def _allocate_forward_intermediates(
    spec: Any,
    capacity: int,
    routed_tokens: Any,
    dispatch: Any,
) -> _ForwardIntermediates:
    """Allocate outputs whose received rows are overwritten before use."""
    # GMM and SwiGLU cover the received prefix; an empty rank reads no rows.
    up_proj = torch.empty(
        (capacity, spec.intermediate_size * 2),
        dtype=routed_tokens.dtype,
        device=routed_tokens.device,
    )
    activation = torch.empty(
        (capacity, spec.intermediate_size),
        dtype=routed_tokens.dtype,
        device=routed_tokens.device,
    )
    return _ForwardIntermediates(up_proj, activation, torch.empty_like(dispatch[:capacity]))


def _allocate_backward_intermediates(
    spec: Any,
    capacity: int,
    grad_output: Any,
    weight1: Any,
    weight2: Any,
    reusable_dispatch: Any | None = None,
    *, weight_grad_dtype: torch.dtype | None = None,
    group_list: torch.Tensor | None = None,
    all_experts_active: bool = False,
) -> _BackwardIntermediates:
    """Allocate overwritten activations and zero-safe expert gradients."""
    if group_list is None:
        # Without count metadata, cold rows cannot be identified; initialize every expert.
        grad_weight1 = torch.zeros_like(weight1, dtype=weight_grad_dtype)
        grad_weight2 = torch.zeros_like(weight2, dtype=weight_grad_dtype)
    else:
        grad_weight1 = torch.empty_like(weight1, dtype=weight_grad_dtype, memory_format=torch.contiguous_format)
        grad_weight2 = torch.empty_like(weight2, dtype=weight_grad_dtype, memory_format=torch.contiguous_format)
        if not all_experts_active:
            multicore_ops.zero_empty_expert_gradients(grad_weight1, grad_weight2, group_list)
    act_grad = torch.empty(
        (capacity, spec.intermediate_size),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    swiglu_grad = torch.empty(
        (capacity, spec.intermediate_size * 2),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    gate_dx = reusable_dispatch if reusable_dispatch is not None else torch.empty(
        (capacity, spec.hidden_size),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    # Empty experts must retain exact zero gradients on the baseline kernel.
    return _BackwardIntermediates(grad_weight1, grad_weight2, act_grad, swiglu_grad, gate_dx)


def _native_weight_operand(weight: torch.Tensor, plan: MegaMoePlan) -> torch.Tensor:
    """Prepare one expert operand without copying native EOI storage."""
    if plan.spec.expert_weight_layout == "EOI":
        return weight
    return weight.contiguous()


def _saved_backward_state(saved_tensors: tuple[Any, ...]) -> _SavedBackwardState:
    """Restore named kernel state from the flat autograd tensor tuple."""
    return _SavedBackwardState(*saved_tensors[:12])


def _plan_events(workspace: MegaMoeWorkspace, plan: MegaMoePlan, *, forward: bool) -> torch.Tensor:
    """Keep the persistent ready generations at one address for every route width."""
    events = workspace.prepare_event_counters(forward=forward)
    if plan.event_counter_bytes is None:
        return events
    offset = workspace.event_counter_bytes - plan.event_counter_bytes
    if offset < 0:
        raise ValueError("HotReplica event counters exceed the reserved workspace")
    return events[offset:]


def _prepare_forward_execution(
    workspace: MegaMoeWorkspace,
    plan: MegaMoePlan,
    routed_tokens: Any,
    capacity: int,
) -> _ForwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for forward."""
    dispatch, source = _dispatch_and_source(plan.spec, workspace, routed_tokens, capacity)
    combine = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    return _ForwardExecution(
        dispatch=dispatch,
        source=source,
        combine=combine,
        event_counters=_plan_events(workspace, plan, forward=True),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        intermediates=_allocate_forward_intermediates(
            plan.spec,
            capacity,
            routed_tokens,
            dispatch,
        ),
    )


def _prepare_backward_execution(
    workspace: MegaMoeWorkspace,
    plan: MegaMoePlan,
    saved: _SavedBackwardState,
    grad_output: Any,
    *, all_experts_active: bool = False,
) -> _BackwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for backward."""
    dispatch = (torch.empty_like(saved.dispatch) if plan.spec.dispatch_mode == "pull"
                else _workspace_tensor(workspace.expert_buffer, "expert_buffer"))
    grad_x = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    return _BackwardExecution(
        dispatch=dispatch,
        grad_x=grad_x,
        event_counters=_plan_events(workspace, plan, forward=False),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        swiglu_workspace=_workspace_tensor(
            workspace.swiglu_grad_workspace,
            "swiglu_grad_workspace",
        ),
        intermediates=_allocate_backward_intermediates(
            plan.spec,
            saved.dispatch.shape[0],
            grad_output,
            saved.weight1,
            saved.weight2,
            dispatch[:saved.dispatch.shape[0]] if plan.reuse_backward_dispatch else None,
            weight_grad_dtype=plan.weight_grad_dtype,
            group_list=saved.group_list,
            all_experts_active=all_experts_active,
        ),
    )


def _restore_input_gradient(ctx: Any, grad_x: Any, permutation_inputs: tuple[Any, ...]) -> Any:
    """Return an owned input gradient while the workspace lease is held."""
    token_ctx = getattr(ctx, "token_context", None)
    if isinstance(token_ctx, TokenContext):
        grad_zero = getattr(ctx, "_backward_identity_grad", None)
        ctx._backward_identity_grad = None
        if not ctx.needs_input_grad[0]:
            return None
        if token_ctx.token_rows == 0:
            return grad_x[:0].clone()
        (unpermute_mapping,) = permutation_inputs
        real_rows = token_ctx.real_rows
        total_rows = token_ctx.total_rows
        if real_rows == 0:
            if grad_zero is None:
                raise ValueError("TokenContext requires identity gradients when real_rows == 0.")
            return multicore_ops.moe_token_permute_grad(
                grad_zero.contiguous(), unpermute_mapping, token_ctx.token_rows, token_ctx.top_k
            )
        if grad_zero is None or real_rows == total_rows:
            return multicore_ops.moe_token_permute_grad(
                grad_x[:real_rows], unpermute_mapping, token_ctx.token_rows, token_ctx.top_k
            )
        if grad_x.shape[0] >= total_rows:
            grad_x[real_rows:total_rows].copy_(grad_zero)
            return multicore_ops.moe_token_permute_grad(
                grad_x[:total_rows], unpermute_mapping, token_ctx.token_rows, token_ctx.top_k
            )
        grad_all = torch.cat((grad_x[:real_rows], grad_zero), dim=0)
        return multicore_ops.moe_token_permute_grad(
            grad_all, unpermute_mapping, token_ctx.token_rows, token_ctx.top_k
        )
    if not ctx.needs_input_grad[0]:
        return None
    grad_x = grad_x[:ctx.source_rows]
    if not ctx.has_permutation:
        return grad_x.clone()
    (unpermute_mapping,) = permutation_inputs
    spec = ctx.plan.spec
    if ctx.token_rows == 0:
        return grad_x[:0].clone()
    # Consume the shared gradient before release records completion.
    # The permutation gradient owns its reduced [T, H] output.
    return multicore_ops.moe_token_permute_grad(
        grad_x, unpermute_mapping, ctx.token_rows, spec.top_k
    )


def _save_forward_state(
    ctx: Any,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    saved_dispatch: Any,
    up_proj: Any,
    activation: Any,
    weight1: Any,
    weight2: Any,
    metadata: RouteMetadata,
    permutation_inputs: tuple[Any, ...],
    output: Any,
    topk_weights: torch.Tensor | None,
) -> Any:
    """Restore the owned output and save its backward state in the existing call."""
    if ctx.has_unpermute:
        spec = plan.spec
        if not spec.apply_probs_before_fc2:
            probs = topk_weights.float().contiguous()
            permutation_inputs += (output, probs)
        ctx.topk_dtype = topk_weights.dtype
        if spec.apply_probs_before_fc2:
            output = _restore_unweighted_output(output, permutation_inputs[0], spec.top_k)
        else:
            output_ctx = getattr(ctx, "output_context", None)
            unpermute_rows = output_ctx.total_rows if isinstance(output_ctx, OutputContext) else ctx.source_rows
            output = (load_torch_npu().npu_moe_token_unpermute(output, permutation_inputs[0], probs=probs)
                      if unpermute_rows else output[:0])
    ctx.plan = plan
    ctx.all_experts_active = metadata.all_experts_active
    ctx.workspace = workspace
    ctx.save_for_backward(
        saved_dispatch,
        up_proj,
        activation,
        weight1,
        weight2,
        metadata.group_list,
        metadata.dispatch_src_off,
        metadata.dispatch_target_off,
        metadata.dispatch_size,
        metadata.combine_src_off,
        metadata.combine_target_off,
        metadata.combine_size,
        *permutation_inputs,
    )
    workspace.track_graph(ctx)
    if ctx.weight_binding is not None:
        ctx.weight_binding.track_graph(ctx)
    return output


_CAPTURED_WEIGHT_GRADS: tuple[torch.Tensor, torch.Tensor] | None = None


def _release_completed_graph(ctx: Any, workspace: MegaMoeWorkspace) -> None:
    """Keep retained graphs alive; older engines conservatively wait for context GC."""
    # The engine's retention flag avoids unpacking saved tensors or guessing from output references.
    keep_graph = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)  # pylint: disable=protected-access
    if keep_graph is not None and not keep_graph():
        workspace.release_graph(ctx)


def _diagnostic_parameters(
    plan: MegaMoePlan, parameters: tuple[Any, ...], workspace: torch.Tensor,
    tilings: tuple[Any, ...] = (),
) -> tuple[Any, ...]:
    """Expose the existing scalar scratch at its real native ABI position."""
    if not plan.spec.apply_probs_before_fc2:
        return parameters
    stride = probability_stride(plan.spec)
    planes = workspace.view(torch.float32).reshape(-1)[:PROBABILITY_PLANES * stride].view(
        PROBABILITY_PLANES, stride)
    return (*parameters, *tilings, planes)


def _launch_forward_kernel(
    plan: MegaMoePlan,
    metadata: RouteMetadata,
    routed_tokens: Any,
    weight1: Any,
    weight2: Any,
    execution: _ForwardExecution,
    *, stream: Any = None,
) -> None:
    """Launch the internal forward ABI with prepared buffers and metadata."""
    spec = plan.spec
    kernel_parameters = (
        execution.dispatch,
        metadata.dispatch_target_off,
        _native_source(routed_tokens),
        metadata.dispatch_src_off,
        metadata.dispatch_size,
        weight1,
        metadata.group_list,
        execution.intermediates.up_proj,
        execution.intermediates.activation,
        weight2,
        metadata.group_list,
        execution.intermediates.down_proj,
        execution.combine,
        metadata.combine_target_off,
        metadata.combine_src_off,
        metadata.combine_size,
    )
    if not plan.fwd_diagnostics.requires_diagnostic_launch:
        record_plan_stream(plan, plan.fwd_runtime_config_tensor, stream=stream)
        multicore_ops.mega_moe(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            plan.fwd_runtime_config_tensor,
            execution.event_counters,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )
        return

    with plan.fwd_diagnostics.launch(
        _diagnostic_parameters(plan, kernel_parameters, execution.gmm_workspace),
        direction="forward",
        event_counters=execution.event_counters,
    ) as diagnostic_call:
        record_plan_stream(plan, diagnostic_call.runtime_config_tensor, stream=stream)
        multicore_ops.mega_moe_with_diagnostic_buffer(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            diagnostic_call.runtime_config_tensor,
            diagnostic_call.event_counters,
            diagnostic_call.diagnostic_buffer,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )


def _launch_backward_kernel(
    plan: MegaMoePlan,
    saved: _SavedBackwardState,
    grad_output: Any,
    execution: _BackwardExecution,
    *, stream: Any = None,
) -> None:
    """Launch the internal backward ABI with prepared buffers and metadata."""
    spec = plan.spec
    gradients = execution.intermediates
    kernel_parameters = (
        execution.dispatch,
        saved.dispatch_target_off,
        _native_source(grad_output),
        saved.dispatch_src_off,
        saved.dispatch_size,
        saved.activation,
        gradients.grad_weight2,
        saved.weight2,
        gradients.act_grad,
        saved.up_proj,
        gradients.swiglu_grad,
        saved.weight1,
        gradients.gate_dx,
        execution.grad_x,
        saved.combine_target_off,
        saved.combine_src_off,
        saved.combine_size,
        saved.dispatch,
        gradients.grad_weight1,
        saved.group_list,
    )
    if not plan.bwd_diagnostics.requires_diagnostic_launch:
        record_plan_stream(plan, plan.bwd_runtime_config_tensor, stream=stream)
        multicore_ops.mega_moe_grad(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            plan.bwd_runtime_config_tensor,
            execution.event_counters,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )
        return

    with plan.bwd_diagnostics.launch(
        _diagnostic_parameters(plan, kernel_parameters, execution.gmm_workspace, (
            plan.act_grad_tiling, plan.gate_grad_tiling, plan.w1_grad_tiling,
            plan.w2_grad_tiling, plan.swiglu_grad_tiling)),
        direction="backward",
        event_counters=execution.event_counters,
    ) as diagnostic_call:
        record_plan_stream(plan, diagnostic_call.runtime_config_tensor, stream=stream)
        multicore_ops.mega_moe_grad_with_diagnostic_buffer(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            diagnostic_call.runtime_config_tensor,
            diagnostic_call.event_counters,
            diagnostic_call.diagnostic_buffer,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )


def _native_source(tensor: torch.Tensor) -> torch.Tensor:
    """Keep a non-null ABI pointer and preserve empty symmetric source storage."""
    if tensor.shape[0] == 0:
        row_elements = tensor.shape[1]
        required_bytes = (tensor.storage_offset() + row_elements) * tensor.element_size()
        if tensor.untyped_storage().nbytes() >= required_bytes:
            # Pull derives remote addresses from this local symmetric base even on empty ranks.
            return tensor.as_strided((1, row_elements), (row_elements, 1))
        return tensor.new_empty((1, tensor.shape[1]))
    return tensor.contiguous()


# Torch declares variadic autograd hooks; concrete functions use operator-specific signatures.
def _validate_forward_probabilities(spec, permutation, topk_weights, output_context=None):
    """Check the selected probability placement before leasing a workspace."""
    if isinstance(output_context, OutputContext):
        if topk_weights is None:
            raise ValueError("OutputContext requires router topk_weights.")
        if spec.apply_probs_before_fc2:
            raise ValueError("OutputContext does not support apply_probs_before_fc2.")
        return
    if topk_weights is not None and (
        permutation is None or (spec.dispatch_mode != "pull" and not spec.apply_probs_before_fc2)
    ):
        raise ValueError("Integrated output unpermutation requires pull dispatch or pre-FC2 weighting, "
                         "and an input permutation.")
    if spec.apply_probs_before_fc2 and topk_weights is None:
        raise ValueError("Pre-FC2 weighting requires the original Top-K probabilities and permutation.")


class _MegaMoeFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Autograd bridge for the in-place forward/backward custom ops."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(
        ctx: Any,
        routed_tokens: Any,
        weight1: Any,
        weight2: Any,
        route: RouteMetadata,
        plan: MegaMoePlan,
        workspace: MegaMoeWorkspace,
        permutation: tuple[Any, Any, Any] | None,
        topk_weights: torch.Tensor | None,
        workspace_claimed: bool,
        weight_binding: Any = None,
        token_context: TokenContext | None = None,
        output_context: OutputContext | None = None,
    ) -> Any:
        """Launch the BF16 forward op and save owned backward inputs.

        Args:
            ctx: Autograd context for saved backward state.
            routed_tokens: Expert-major token rows.
            weight1: Local gate and up-projection weights.
            weight2: Local down-projection weights.
            route: Route offsets, sizes and group metadata.
            plan: Shape-specific forward and backward descriptors.
            workspace: Reusable directional execution buffers.
            permutation: Optional routed rows, expert IDs and inverse mapping
                when the first tensor argument contains original token rows.
            topk_weights: Optional Router weights for pull source-output gradients.
            workspace_claimed: Whether the caller owns the forward workspace lease.

        Returns:
            Owned token-major rows with integrated unpermutation, otherwise expert-major rows.
        """
        spec = plan.spec
        if (token_context is not None or output_context is not None) and permutation is not None:
            raise ValueError("token_context/output_context cannot be combined with legacy permutation.")
        _validate_forward_probabilities(spec, permutation, topk_weights, output_context)
        metadata = route.for_kernel(spec.hidden_size)
        permutation_inputs = ()
        ctx.token_context = None
        ctx.output_context = None
        ctx._backward_identity_grad = None
        if isinstance(token_context, TokenContext):
            if token_context.routed_tokens is None:
                raise ValueError("TokenContext.routed_tokens is required in forward.")
            routed_tokens = token_context.routed_tokens
            ctx.source_rows = token_context.real_rows
            ctx.token_rows = token_context.token_rows
            ctx.has_permutation = True
            # Strip large forward tensor references before storing lightweight metadata on ctx.
            ctx.token_context = replace(token_context, routed_tokens=None)
            if ctx.needs_input_grad[0] or isinstance(output_context, OutputContext):
                permutation_inputs = (token_context.unpermute_mapping,)
        else:
            if permutation is not None:
                routed_tokens, _, unpermute_mapping = permutation
                if ctx.needs_input_grad[0] or topk_weights is not None:
                    permutation_inputs = (unpermute_mapping,)
            ctx.source_rows = routed_tokens.shape[0]
            ctx.token_rows = ctx.source_rows // spec.top_k
            ctx.has_permutation = permutation is not None
        if isinstance(output_context, OutputContext):
            ctx.has_unpermute = True
            ctx.output_context = replace(output_context, identity_tokens=None)
            if not permutation_inputs:
                permutation_inputs = (output_context.unpermute_mapping,)
        else:
            ctx.has_unpermute = topk_weights is not None
        if workspace_claimed:
            if not workspace.in_use:
                raise RuntimeError("MegaMoe forward requires the caller-held workspace lease.")
        else:
            if not spec.auto_tokens:
                workspace.ensure(spec, routed_tokens.dtype, routed_tokens.device)
            workspace.claim()
        execution = None
        ctx.weight_binding = weight_binding
        owner_weights = weight1, weight2
        acquired = False
        try:
            if weight_binding is not None:
                weight1, weight2 = weight_binding.acquire(owner_weights)
                acquired = True
            # Dispatch and combine overwrite disjoint route ranges before consumers run.
            capacity = metadata.expert_capacity
            execution = _prepare_forward_execution(
                workspace,
                plan,
                routed_tokens,
                capacity,
            )
            if spec.apply_probs_before_fc2:
                probs = topk_weights.float().contiguous()
                _stage_probabilities(workspace, unpermute_mapping, probs, spec)
                permutation_inputs += (probs,)
            _launch_forward_kernel(
                plan,
                metadata,
                execution.source,
                weight1,
                weight2,
                execution, stream=workspace.lease_stream)
            if isinstance(output_context, OutputContext):
                output = _assemble_context_output(execution.combine, output_context)
            else:
                output = execution.combine[:ctx.source_rows]
                if not spec.apply_probs_before_fc2:
                    output = output.clone()
            if spec.dispatch_mode == "pull":
                saved_dispatch = execution.dispatch
            else:
                # Combine has consumed down_proj before SHMEM dispatch is reused.
                execution.intermediates.down_proj.copy_(execution.dispatch[:capacity])
                saved_dispatch = execution.intermediates.down_proj
            return _save_forward_state(
                ctx,
                plan,
                workspace,
                saved_dispatch,
                execution.intermediates.up_proj,
                execution.intermediates.activation,
                owner_weights[0],
                owner_weights[1],
                metadata, permutation_inputs, output, topk_weights,
            )
        finally:
            if acquired:
                weight_binding.release()
            if not workspace_claimed:
                workspace.release(stream=workspace.lease_stream)

    @staticmethod
    # pylint: disable-next=arguments-differ
    def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
        """Launch the BF16 backward op into zero-safe gradient buffers.

        Args:
            ctx: Autograd context populated by ``forward``.
            grad_output: Expert-major output gradient rows.

        Returns:
            Gradients aligned with the differentiable forward inputs.
        """
        plan = ctx.plan
        workspace = ctx.workspace
        # Non-reentrant checkpoint hooks allow each saved tensor to be unpacked only once.
        saved_tensors = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        saved = _saved_backward_state(saved_tensors)
        permutation_inputs = saved_tensors[12:]
        del saved_tensors
        workspace.claim()
        binding = ctx.weight_binding
        owner_weights = saved.weight1, saved.weight2
        acquired = False
        try:
            if binding is not None:
                operands = binding.acquire(owner_weights)
                acquired = True
                saved = replace(saved, weight1=operands[0], weight2=operands[1])
            source, grad_topk_weights = _stage_backward_source(ctx, grad_output, permutation_inputs)
            saved_probabilities = permutation_inputs[-1] if plan.spec.apply_probs_before_fc2 else None
            permutation_inputs = permutation_inputs[:1]
            execution = _prepare_backward_execution(
                workspace,
                plan,
                saved,
                grad_output,
                all_experts_active=ctx.all_experts_active,
            )
            _launch_backward_kernel(
                plan,
                saved,
                source,
                execution, stream=workspace.lease_stream)
            if plan.spec.apply_probs_before_fc2 and ctx.needs_input_grad[7]:
                grad_topk_weights = (
                    workspace.probabilities(plan.spec).slice(ctx.source_rows, gradient=True).index_select(
                    0, permutation_inputs[0]).reshape_as(saved_probabilities).to(ctx.topk_dtype)
                    if ctx.source_rows else saved_probabilities.new_empty(
                        saved_probabilities.shape, dtype=ctx.topk_dtype))
            # Release ordinary scratch before allocating the owned token gradient;
            # SHMEM remains leased until the current-stream work is recorded.
            grad_weight1 = execution.intermediates.grad_weight1
            grad_weight2 = execution.intermediates.grad_weight2
            if binding is not None:
                grad_weight1, grad_weight2 = binding.gradients(
                    (grad_weight1, grad_weight2), owner_weights)
            if os.environ.get("HP_MEGA_MOE_CAPTURE_DW") == "1":
                global _CAPTURED_WEIGHT_GRADS  # pylint: disable=global-statement
                _CAPTURED_WEIGHT_GRADS = (grad_weight1.detach().clone(),
                                          grad_weight2.detach().clone())
            grad_x = execution.grad_x
            del execution
            grad_input = _restore_input_gradient(ctx, grad_x, permutation_inputs)
            _release_completed_graph(ctx, workspace)
            if binding is not None:
                binding.release_graph(ctx)
            gradients = (
                grad_input,
                grad_weight1,
                grad_weight2,
                None,
                None,
                None,
                None,
                grad_topk_weights,
                None,
            )
            extra = max(0, len(ctx.needs_input_grad) - len(gradients))
            return gradients + (None,) * extra
        finally:
            if acquired:
                binding.release()
            workspace.release(stream=workspace.lease_stream)


class _CheckpointedPushFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Bind a retained forward to the same BF16 backward used for ordinary calls."""

    @staticmethod
    def forward(
        ctx: Any, flat: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, metadata: RouteMetadata,
        plan: MegaMoePlan, workspace: MegaMoeWorkspace, activation: tuple[Any, ...], probs: torch.Tensor,
        claimed: bool, weight_binding: Any,
    ) -> torch.Tensor:
        """Restore the saved output and capture the current owner weights."""
        del claimed
        output, dispatch, up, act, mapping, reservation = activation
        ctx.source_rows = mapping.numel()
        ctx.token_rows = flat.shape[0]
        ctx.has_permutation = ctx.has_unpermute = True
        ctx.topk_dtype = probs.dtype
        ctx.activation_reservation = reservation
        ctx.weight_binding = weight_binding
        ctx.plan = plan
        ctx.workspace = workspace
        ctx.all_experts_active = metadata.all_experts_active
        metadata = metadata.for_kernel(plan.spec.hidden_size)
        ctx.save_for_backward(
            dispatch, up, act, w1, w2, metadata.group_list, metadata.dispatch_src_off,
            metadata.dispatch_target_off, metadata.dispatch_size, metadata.combine_src_off,
            metadata.combine_target_off, metadata.combine_size, mapping, probs.float().contiguous(),
        )
        workspace.track_graph(ctx)
        if weight_binding is not None:
            weight_binding.track_graph(ctx)
        return output

    backward = staticmethod(_MegaMoeFunction.backward)


def execute_mega_moe(
    routed_tokens: Any,
    weight1: Any,
    weight2: Any,
    route: RouteMetadata,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
) -> Any:
    """Execute expert-major rows through the differentiable BF16 kernels.

    Args:
        routed_tokens: Expert-major token rows.
        weight1: Local gate and up-projection weights in the plan-selected layout.
        weight2: Local down-projection weights in the plan-selected layout.
        route: Route offsets, sizes and group metadata.
        plan: Shape-specific forward and backward descriptors.
        workspace: Reusable directional execution buffers.

    Returns:
        Expert-major output rows with independent storage.
    """
    # Input-output weight views are materialized outside Function.forward so
    # gradients reach the caller's original weights. Output-input storage is native.
    return _MegaMoeFunction.apply(
        routed_tokens,
        _native_weight_operand(weight1, plan),
        _native_weight_operand(weight2, plan),
        route,
        plan,
        workspace,
        None,
        None,
        False,
    )


def execute_mega_moe_with_permutation(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    route: PreparedTopKRoute,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    *,
    topk_weights: torch.Tensor | None = None,
    workspace_claimed: bool = False,
    weight_binding: Any = None,
) -> torch.Tensor:
    """Include input permutation backward within the workspace lease.

    Args:
        hidden_states: Original flattened token rows.
        topk_ids: Expert IDs used to prepare the routed rows.
        weight1: Local gate and up-projection weights in the plan-selected layout.
        weight2: Local down-projection weights in the plan-selected layout.
        route: Rows and metadata prepared without recording autograd operations.
        plan: Shape-specific native descriptors.
        workspace: Reusable communication buffers.
        topk_weights: Optional Router probabilities for integrated pull output unpermutation.
        workspace_claimed: Borrow a caller-held forward lease without releasing it.
            Backward always acquires its own lease on the original workspace.

    Returns:
        Owned expert-major rows, or token-major rows when topk_weights is provided,
        differentiable with respect to input tokens, expert weights and Router probabilities.
    """
    return _MegaMoeFunction.apply(
        hidden_states,
        _native_weight_operand(weight1, plan),
        _native_weight_operand(weight2, plan),
        route.metadata,
        plan,
        workspace,
        (route.routed_tokens, topk_ids, route.unpermute_mapping),
        topk_weights,
        workspace_claimed,
        weight_binding,
    )


def _execute_mega_moe_without_autograd(
    topk_weights: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    route: PreparedTopKRoute,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    *, workspace_claimed: bool = False, weight_binding: Any = None, save_activation=None,
) -> torch.Tensor:
    """Restore owned token outputs before releasing inference-only scratch.

    Initial reentrant-checkpoint forwards need neither a backward dispatch copy
    nor an owned expert-major intermediate. Consume both SHMEM views on their
    leased stream; only the unpermuted, independently owned output escapes.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("The no-autograd path requires a no_grad context")
    if workspace_claimed:
        if not workspace.in_use:
            raise RuntimeError("Inference requires the caller-held workspace lease")
    else:
        if not plan.spec.auto_tokens:
            workspace.ensure(plan.spec, route.routed_tokens.dtype, route.routed_tokens.device)
        workspace.claim()
    acquired = False
    try:
        if weight_binding is not None:
            weight1, weight2 = weight_binding.acquire((weight1, weight2))
            acquired = True
            if route.checkpoint_record is not None:
                weight_binding.save_snapshot((weight1, weight2))
        execution = _prepare_forward_execution(
            workspace, plan, route.routed_tokens, route.metadata.expert_capacity)
        if plan.spec.apply_probs_before_fc2:
            _stage_probabilities(workspace, route.unpermute_mapping, topk_weights.float().contiguous(), plan.spec)
        _launch_forward_kernel(
            plan, route.metadata.for_kernel(plan.spec.hidden_size), execution.source,
            _native_weight_operand(weight1, plan),
            _native_weight_operand(weight2, plan), execution, stream=workspace.lease_stream)
        rows = route.routed_tokens.shape[0]
        if not rows:
            return route.routed_tokens.new_empty((0, plan.spec.hidden_size))
        if plan.spec.apply_probs_before_fc2:
            output = _restore_unweighted_output(execution.combine[:rows], route.unpermute_mapping, plan.spec.top_k)
            if save_activation is not None:
                parts = execution.intermediates
                parts.down_proj.copy_(execution.dispatch[:route.metadata.expert_capacity])
                save_activation(output, parts.down_proj, parts.up_proj, parts.activation, route.unpermute_mapping)
            return output
        return restore_topk_output(
            execution.combine[:rows], route.unpermute_mapping, topk_weights)
    finally:
        if acquired:
            weight_binding.release()
        if not workspace_claimed:
            workspace.release(stream=workspace.lease_stream)

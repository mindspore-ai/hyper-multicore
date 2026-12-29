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

from contextvars import ContextVar
import logging
import struct

from dataclasses import dataclass, replace
from typing import Any

import torch

from hyper_multicore.scheduler.config import RuntimeConfigC
from hyper_multicore._loader import load_torch_npu
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from hyper_multicore.torch import ops as multicore_ops

from ...numerics import SwiGLUParameters, uses_packed_situ
from ...probability import PROBABILITY_PLANES, probability_stride
from .operands import _kernel_workspace, _native_source, _workspace_tensor
from .plan import MegaMoePlan, record_plan_stream
from .replay import replay_saved, save_replay_inputs
from ...route import PreparedTopKRoute, RouteMetadata, _upload_route_tensor, restore_topk_output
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
    all_experts_active: torch.Tensor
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


def _dispatch_and_source(spec: Any, workspace: Any, rows: Any, capacity: int,
                         dispatch: Any | None = None) -> tuple[Any, Any]:
    """Select transport storage while retaining a source-ready stream dependency."""
    if getattr(spec, "dispatch_mode", "push") == "push":
        return _workspace_tensor(workspace.expert_buffer, "expert_buffer"), rows
    source = _workspace_tensor(workspace.source_buffer, "source_buffer")[:rows.shape[0]]
    if source.data_ptr() != rows.data_ptr():
        source.copy_(rows)
    if dispatch is None:
        dispatch = torch.empty((capacity, spec.hidden_size), dtype=rows.dtype, device=rows.device)
    return dispatch, source


def _stage_probabilities(
    workspace: MegaMoeWorkspace, mapping: torch.Tensor, probs: torch.Tensor, spec: Any,
) -> None:
    """Publish source probabilities in the current expert-major permutation."""
    if probs.numel():
        # Preserve local input bounds: the upstream scatter tiling depends on this shape.
        load_torch_npu().npu_scatter_nd_update_(
            workspace.probabilities(spec).slice(probs.numel()),
            mapping.view(-1, 1), probs.reshape(-1))


def _restore_unweighted_output(rows: torch.Tensor, mapping: torch.Tensor, top_k: int, binding=None) -> torch.Tensor:
    """Use the same reduction order for the output and the input gradient."""
    if binding is not None and binding.ordered_reduction:
        return multicore_ops.ordered_route_sum(rows, mapping, top_k)
    return multicore_ops.moe_token_permute_grad(rows, mapping, rows.shape[0] // top_k, top_k)


def _stage_backward_source(ctx: Any, grad_output: Any, permutation_inputs: tuple[Any, ...]) -> tuple[Any, Any]:
    """Stage backward tokens and probabilities before expert scratch allocation."""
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
        if not getattr(ctx, "has_unpermute", False):
            return grad_output, None
        # The owned checkpoint output is read before Dispatch. Each returned dX
        # row depends on the corresponding dY Push having consumed its source.
        if getattr(ctx, "joint_replay_proof", None) is not None and getattr(ctx, "borrowed_replay", False) is not True:
            source = _workspace_tensor(ctx.workspace.routed_buffer, "routed_buffer")[:ctx.source_rows]
        else:
            source = grad_output.new_empty((ctx.source_rows, ctx.plan.spec.hidden_size))
    else:
        source = _workspace_tensor(ctx.workspace.source_buffer, "source_buffer")[:ctx.source_rows]
        if not getattr(ctx, "has_unpermute", False):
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
    down: Any | None = None,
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
    return _ForwardIntermediates(up_proj, activation, torch.empty_like(dispatch[:capacity]) if down is None else down)


def _supports_inplace_swiglu(spec: Any) -> bool:
    """Only the aligned, unclamped A3 BF16 implementation consumes complete tiles."""
    activation = spec.activation_parameters
    full_tiles = ((isinstance(activation, SwiGLUParameters) and activation.clamp_limit is None)
                  or uses_packed_situ(activation, spec.intermediate_size))
    return (spec.architecture == 2201 and spec.dispatch_mode == "push" and not spec.apply_probs_before_fc2
            and spec.route_mode == "bounded_device" and spec.intermediate_size % 32 == 0
            and full_tiles)


def _can_reuse_up_proj(ctx, up, grad_output):
    """Only the last BF16 joint backward can overwrite the private FC1 rows."""
    if getattr(ctx, "has_frozen_bank", False) is not True or torch.is_grad_enabled():
        return False
    spec = ctx.plan.spec
    if not _supports_inplace_swiglu(spec):
        return False
    if getattr(ctx, "replay_capacity", None) is not None or is_tensor_dump_active():
        return False
    # A3 reads both halves into UB before storing gradients to the same tile.
    return (_last_backward() and up.is_contiguous() and up.ndim == 2 and up.shape[1] == 2 * spec.intermediate_size
            and up.dtype == grad_output.dtype == torch.bfloat16 and up.device == grad_output.device)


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
    weight_gradients: bool = True,
    reusable_up: torch.Tensor | None = None,
) -> _BackwardIntermediates:
    """Allocate overwritten activations and zero-safe expert gradients."""
    if weight_gradients and grad_output.device.type == "npu":
        buffers = multicore_ops.bf16_backward_buffers(
            grad_output, weight1, weight2, capacity, spec.intermediate_size,
            reusable_dispatch is None, group_list is None, weight_grad_dtype,
            None if all_experts_active else group_list, include_swiglu_grad=reusable_up is None)
        grad_weight1, grad_weight2, act_grad = buffers[:3]
        swiglu_grad = reusable_up if reusable_up is not None else buffers[3]
        next_idx = 3 if reusable_up is not None else 4
        gate_dx = buffers[next_idx] if reusable_dispatch is None else reusable_dispatch
        return _BackwardIntermediates(grad_weight1, grad_weight2, act_grad, swiglu_grad, gate_dx)
    if not weight_gradients:
        grad_weight1 = grad_weight2 = None
    elif group_list is None:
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
    swiglu_grad = reusable_up if reusable_up is not None else torch.empty(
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
    """Cast inside the autograd boundary so FP32 roots retain FP32 gradients."""
    if weight.dtype == torch.float32:
        weight = weight.bfloat16()
    if plan.spec.expert_weight_layout == "EOI":
        return weight
    return weight.contiguous()


def _saved_backward_state(saved_tensors: tuple[Any, ...]) -> tuple[_SavedBackwardState, tuple[Any, ...]]:
    """Restore the common backward operands and the optional permutation operands."""
    ordinary_tensors = 13
    return _SavedBackwardState(*saved_tensors[:ordinary_tensors]), saved_tensors[ordinary_tensors:]


def _backward_route_tensors(metadata: RouteMetadata) -> tuple[torch.Tensor, ...]:
    """Save the activity proof with the group list that checkpoint replay supplies."""
    # A CPU scalar carries the already computed flag without a device readback.
    all_experts_active = torch.scalar_tensor(metadata.all_experts_active, dtype=torch.bool, device="cpu")
    return (metadata.group_list, all_experts_active, metadata.dispatch_src_off, metadata.dispatch_target_off,
            metadata.dispatch_size, metadata.combine_src_off, metadata.combine_target_off, metadata.combine_size)


def _prepare_forward_execution(
    workspace: MegaMoeWorkspace,
    plan: MegaMoePlan,
    routed_tokens: Any,
    capacity: int,
) -> _ForwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for forward."""
    intermediates = None
    dispatch = None
    borrowed = getattr(plan.spec, "separate_replay_receive", False) and JOINT_REPLAY_SCOPE.get() is not None
    if routed_tokens.device.type == "npu" and not borrowed:
        buffers = multicore_ops.bf16_forward_buffers(
            routed_tokens, capacity, plan.spec.intermediate_size, plan.spec.dispatch_mode == "pull")
        intermediates = _ForwardIntermediates(*buffers[-3:])
        if plan.spec.dispatch_mode == "pull":
            dispatch = buffers[0]
    dispatch, source = _dispatch_and_source(plan.spec, workspace, routed_tokens, capacity, dispatch)
    if borrowed:
        # Down projection finishes before dY arrives. Keep X untouched until dW1 finishes.
        down = dispatch[:capacity]
        dispatch = _workspace_tensor(workspace.input_replay_buffer, "input_replay_buffer")
        intermediates = _allocate_forward_intermediates(plan.spec, capacity, routed_tokens, dispatch, down)
    combine = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    return _ForwardExecution(
        dispatch=dispatch,
        source=source,
        combine=combine,
        event_counters=workspace.prepare_event_counters(forward=True, counter_bytes=plan.event_counter_bytes),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        intermediates=intermediates if intermediates is not None else _allocate_forward_intermediates(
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
    *, owner_weights: tuple[torch.Tensor, ...] | None = None,
    root_dtype: torch.dtype | None = None,
    reuse_up: bool = False,
) -> _BackwardExecution:
    """Resolve workspace, event counters, and intermediate tensors for backward."""
    dispatch = (torch.empty_like(saved.dispatch) if plan.spec.dispatch_mode == "pull"
                else _workspace_tensor(workspace.expert_buffer, "expert_buffer"))
    grad_x = _workspace_tensor(workspace.routed_buffer, "routed_buffer")
    weights = (saved.weight1, saved.weight2) if owner_weights is None else owner_weights
    groups = saved.group_list
    if groups.numel() > weights[0].shape[0]:
        groups = groups[:weights[0].shape[0]]
    weight_gradients = getattr(plan, "weight_gradients", True)
    return _BackwardExecution(
        dispatch=dispatch,
        grad_x=grad_x,
        event_counters=workspace.prepare_event_counters(forward=False, counter_bytes=plan.event_counter_bytes),
        gmm_workspace=_kernel_workspace(workspace, plan.spec),
        swiglu_workspace=_workspace_tensor(
            workspace.swiglu_grad_workspace,
            "swiglu_grad_workspace",
        ),
        intermediates=_allocate_backward_intermediates(
            plan.spec,
            saved.dispatch.shape[0],
            grad_output,
            *weights,
            dispatch[:saved.dispatch.shape[0]] if plan.reuse_backward_dispatch else None,
            weight_grad_dtype=(root_dtype if owner_weights is not None and plan.spec.architecture == 2201
                               else plan.weight_grad_dtype),
            group_list=groups,
            all_experts_active=weight_gradients and bool(saved.all_experts_active.item()),
            weight_gradients=weight_gradients,
            reusable_up=saved.up_proj if reuse_up and saved.up_proj.shape[0] == saved.dispatch.shape[0] else None,
        ),
    )


def _restore_input_gradient(ctx: Any, grad_x: Any, permutation_inputs: tuple[Any, ...]) -> Any:
    """Return an owned input gradient while the workspace lease is held."""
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
    return _restore_unweighted_output(grad_x, unpermute_mapping, spec.top_k, ctx.weight_binding)


JOINT_REPLAY_SCOPE = ContextVar("joint_replay_scope", default=None)


def _joint_ticket(ctx, spec):
    """Accept explicit, complete layer replay only for the tested A3 joint path."""
    ticket = JOINT_REPLAY_SCOPE.get()
    if ticket is not None and not (ctx.has_frozen_bank and ctx.has_unpermute and spec.dispatch_mode == "push"
            and spec.architecture == 2201 and spec.route_mode == "bounded_device"
            and not spec.apply_probs_before_fc2 and not spec.recompute.permute and not is_tensor_dump_active()):
        raise RuntimeError("Expected full BF16 joint checkpoint")
    return ticket


def _push_snapshots(ctx, execution, capacity, output, ticket, borrow_from=None):
    """Reuse down_proj after Combine or defer both copies to an explicit checkpoint replay."""
    saved_dispatch = execution.intermediates.down_proj
    if ticket is not None and not ticket.replay:
        if hasattr(ticket, "proof"):
            raise RuntimeError("Repeated first call in checkpoint")
        ticket.proof = []
        ctx.borrowed_replay = borrow_from is not None
        ctx.joint_replay_proof = ticket.proof
        stub = output.new_empty(1)
        return stub.expand_as(saved_dispatch), stub.expand_as(output)
    if borrow_from is None:
        saved_dispatch.copy_(execution.dispatch[:capacity])
    else:
        if (execution.dispatch is not borrow_from.input_replay_buffer
                or execution.combine is not borrow_from.routed_buffer):
            raise RuntimeError("Joint replay requires both workspace planes")
        saved_dispatch = execution.dispatch[:capacity]
        borrow_from.pending_replay = ticket.proof
    if ticket is not None:
        if ticket.proof:
            raise RuntimeError("Second joint replay in checkpoint")
        ticket.proof.extend((saved_dispatch.data_ptr(), output.data_ptr()))
    return saved_dispatch, output


def _verify_joint_replay(ctx, tensors):
    """Reject backward unless unpack returned this replay's actual Dispatch and Combine."""
    proof = getattr(ctx, "joint_replay_proof", None)
    if proof is not None:
        # Two frozen weights and routing probabilities follow the pre-unpermute output.
        dispatch, combine = tensors[0], tensors[-4]
        if (proof != [dispatch.data_ptr(), combine.data_ptr()] or not dispatch.is_contiguous()
                or not combine.is_contiguous()):
            raise RuntimeError("Missing owned tensors from joint checkpoint replay")
        proof.clear()


def _save_forward_state(
    ctx: Any,
    plan: MegaMoePlan,
    workspace: MegaMoeWorkspace,
    execution: _ForwardExecution,
    owner_weights: tuple[Any, Any],
    metadata: RouteMetadata,
    permutation_inputs: tuple[Any, ...],
    topk_weights: torch.Tensor | None,
    original_input: torch.Tensor,
    *, frozen_weights: tuple[torch.Tensor, ...] = (),
) -> Any:
    """Restore the owned output and save its backward state in the existing call."""
    spec = plan.spec
    output = execution.combine[:ctx.source_rows]
    ticket = _joint_ticket(ctx, spec)
    borrow = ticket is not None and getattr(spec, "separate_replay_receive", False)
    borrow_from = workspace if borrow else None
    skip = borrow_from is not None or (ticket is not None and not ticket.replay)
    if not spec.apply_probs_before_fc2 and not skip:
        output = output.clone()
    intermediates = execution.intermediates
    saved_output = output
    if spec.recompute.permute:
        saved_dispatch = original_input
    elif spec.dispatch_mode == "pull":
        saved_dispatch = execution.dispatch
    else:
        saved_dispatch, saved_output = _push_snapshots(
            ctx, execution, metadata.expert_capacity, output, ticket, borrow_from)
    if ctx.has_unpermute:
        if not spec.apply_probs_before_fc2:
            probs = topk_weights.float().contiguous()
            permutation_inputs += (saved_output, probs)
        ctx.topk_dtype = topk_weights.dtype
        if spec.apply_probs_before_fc2:
            output = _restore_unweighted_output(output, permutation_inputs[0], spec.top_k, ctx.weight_binding)
        elif ctx.source_rows:
            output = load_torch_npu().npu_moe_token_unpermute(output, permutation_inputs[0], probs=probs)
        else:
            output = output[:0]
    ctx.plan = plan
    ctx.workspace = workspace
    activation = save_replay_inputs(ctx, metadata.expert_capacity, intermediates.activation)
    ctx.save_for_backward(
        saved_dispatch,
        intermediates.up_proj,
        activation,
        *owner_weights,
        *_backward_route_tensors(metadata),
        *permutation_inputs,
        *frozen_weights,
    )
    workspace.track_graph(ctx)
    if ctx.weight_binding is not None:
        ctx.weight_binding.track_graph(ctx)
    return output




def _last_backward() -> bool:
    """Treat engines without a retention query as keeping the graph."""
    # The engine's retention flag avoids unpacking saved tensors or guessing from output references.
    autograd = getattr(torch._C, "_autograd", None)  # pylint: disable=protected-access
    keep_graph = getattr(autograd, "_get_current_graph_task_keep_graph", None)
    # The optional C++ callable is not visible to static inference.
    return callable(keep_graph) and not keep_graph()  # pylint: disable=not-callable


def _release_completed_graph(ctx: Any, workspace: MegaMoeWorkspace) -> None:
    """Keep retained graphs alive; older engines conservatively wait for context GC."""
    if _last_backward():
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


def _diagnostic_runtime(runtime, ordinary, extended):
    """Keep the current replica suffix after the profiler's scheduler header."""
    if extended is None:
        return runtime
    if runtime.numel() != ordinary.numel():
        raise RuntimeError("MegaMoE profiler changed the replica runtime extension offset")
    start = RuntimeConfigC.extension_offset.offset
    end = RuntimeConfigC.extension_version.offset + 4
    return torch.cat((runtime[:start], extended[start:end], runtime[end:], extended[ordinary.numel():]))


def _replica_trace_tags(plan, binding):
    if binding is None:
        return None
    ep_rank = plan.spec.rank_id
    return {
        "replica_mode": binding.mode.value,
        "replica_ep_rank": str(ep_rank),
        "replica_home_slots": str(binding.pool.local_experts),
        "replica_physical_slots": str(plan.spec.local_experts),
        "replica_guest_experts": "device",
    }


def _with_frozen_bank(ordinary, override, weights, stream):
    """Append the frozen projection addresses after the optional replica record."""
    runtime = ordinary if override is None else override
    if not weights:
        return override
    w13, w2 = weights
    for weight in weights:
        weight.record_stream(stream)
    padding = -runtime.numel() % 8
    host = bytearray(b"\0" * padding + struct.pack(
        "<4Q", 0x48594D4F4542414E, w13.shape[0], w13.data_ptr(), w2.data_ptr()))
    tail = _upload_route_tensor(torch.frombuffer(host, dtype=torch.uint8), w13.device)
    runtime = runtime.view(torch.uint8)
    if override is not None:
        return torch.cat((runtime, tail))
    offset = runtime.numel() + padding
    marker = bytearray(struct.pack("<II", offset, 2))
    encoded = _upload_route_tensor(torch.frombuffer(marker, dtype=torch.uint8), w13.device)
    header = RuntimeConfigC.extension_offset.offset
    return torch.cat((runtime[:header], encoded, runtime[header + 8:], tail))


def _launch_forward_kernel(
    plan: MegaMoePlan,
    metadata: RouteMetadata,
    routed_tokens: Any,
    weight1: Any,
    weight2: Any,
    execution: _ForwardExecution,
    *, stream: Any = None, weight_binding: Any = None, frozen_weights: tuple[torch.Tensor, ...] = (),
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
    runtime_override = weight_binding.runtime(plan.fwd_runtime_config_tensor) if weight_binding is not None else None
    if frozen_weights:
        runtime_override = _with_frozen_bank(plan.fwd_runtime_config_tensor, runtime_override, frozen_weights, stream)
    if not plan.fwd_diagnostics.requires_diagnostic_launch:
        runtime = plan.fwd_runtime_config_tensor if runtime_override is None else runtime_override
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            runtime,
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
        tags=_replica_trace_tags(plan, weight_binding),
    ) as diagnostic_call:
        runtime = _diagnostic_runtime(
            diagnostic_call.runtime_config_tensor, plan.fwd_runtime_config_tensor, runtime_override,
        )
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_with_diagnostic_buffer(
            *kernel_parameters,
            execution.gmm_workspace,
            plan.up_proj_tiling,
            plan.swiglu_tiling,
            plan.down_proj_tiling,
            runtime,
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
    *, stream: Any = None, weight_binding: Any = None, runtime_override: torch.Tensor | None = None,
) -> None:
    """Launch the internal backward ABI with prepared buffers and metadata."""
    spec = plan.spec
    gradients = execution.intermediates
    grad_weight2, grad_weight1 = gradients.grad_weight2, gradients.grad_weight1
    if not getattr(plan, "weight_gradients", True):
        # Required ports of the existing operator stay bound. No task in the
        # frozen-weight graph reads or writes either of these tensors.
        grad_weight2 = grad_output.new_empty((1, 1, 1))
        grad_weight1 = grad_output.new_empty((1, 1, 1))
    kernel_parameters = (
        execution.dispatch,
        saved.dispatch_target_off,
        _native_source(grad_output),
        saved.dispatch_src_off,
        saved.dispatch_size,
        saved.activation,
        grad_weight2,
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
        grad_weight1,
        saved.group_list,
    )
    skip_dump = weight_binding is not None and is_tensor_dump_active()
    if skip_dump:
        logging.getLogger(__name__).warning(
            "Skipping Tensor Dump for active HotReplica backward; disable expert placement to capture ordinary MegaMoE"
        )
    if skip_dump or not plan.bwd_diagnostics.requires_diagnostic_launch:
        runtime = plan.bwd_runtime_config_tensor if runtime_override is None else runtime_override
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_grad(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            runtime,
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
        tags=_replica_trace_tags(plan, weight_binding),
    ) as diagnostic_call:
        runtime = _diagnostic_runtime(
            diagnostic_call.runtime_config_tensor, plan.bwd_runtime_config_tensor, runtime_override,
        )
        record_plan_stream(plan, runtime, stream=stream)
        multicore_ops.mega_moe_grad_with_diagnostic_buffer(
            *kernel_parameters,
            plan.act_grad_tiling,
            plan.gate_grad_tiling,
            plan.w1_grad_tiling,
            plan.w2_grad_tiling,
            plan.swiglu_grad_tiling,
            execution.gmm_workspace,
            execution.swiglu_workspace,
            runtime,
            diagnostic_call.event_counters,
            diagnostic_call.diagnostic_buffer,
            spec.rank_id,
            spec.ep_size,
            spec.num_experts,
            spec.hidden_size,
            getattr(spec, "plan_tokens", spec.local_num_tokens),
        )


def _release_forward_binding(binding: Any, launched: bool) -> None:
    """Discard pending fused transfers if the forward kernel never launched."""
    if not launched:
        binding.pool.pipeline.invalidate()
    binding.release()


def _validate_forward_probabilities(spec, permutation, topk_weights, *, joint=False):
    """Check the selected probability placement before leasing a workspace."""
    if topk_weights is not None and (
        permutation is None or (not joint and spec.dispatch_mode != "pull" and not spec.apply_probs_before_fc2)
    ):
        raise ValueError("Integrated output unpermutation requires pull dispatch or pre-FC2 weighting, "
                         "and an input permutation.")
    if spec.apply_probs_before_fc2 and topk_weights is None:
        raise ValueError("Pre-FC2 weighting requires the original Top-K probabilities and permutation.")


def _unpack_backward(ctx):
    """Transfer checkpoint tensors without retaining the Combine copy in the caller."""
    tensors = ctx.saved_tensors
    _verify_joint_replay(ctx, tensors)
    ctx.maybe_clear_saved_tensors()
    return _saved_backward_state(tensors)


# Torch declares variadic autograd hooks; concrete functions use operator-specific signatures.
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
        prepared_execution: _ForwardExecution | None = None,
        frozen_weights: tuple[torch.Tensor, ...] = (),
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
        _validate_forward_probabilities(spec, permutation, topk_weights, joint=bool(frozen_weights))
        metadata = route.for_kernel(spec.hidden_size)
        original_input = routed_tokens
        permutation_inputs = ()
        if permutation is not None:
            routed_tokens, _, unpermute_mapping = permutation
            if ctx.needs_input_grad[0] or topk_weights is not None or spec.recompute.permute:
                permutation_inputs = (unpermute_mapping,)
        ctx.source_rows = routed_tokens.shape[0]
        ctx.token_rows = ctx.source_rows // spec.top_k
        ctx.has_permutation = permutation is not None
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
        ctx.root_dtype = weight1.dtype
        ctx.has_frozen_bank = bool(frozen_weights)
        acquired = False
        launched = False
        try:
            owner_weights = _native_weight_operand(weight1, plan), _native_weight_operand(weight2, plan)
            if weight_binding is None:
                weight1, weight2 = owner_weights
            else:
                fresh_cast = weight1.dtype == weight2.dtype == torch.float32
                weight1, weight2 = weight_binding.acquire(owner_weights, fresh_cast=fresh_cast)
                acquired = True
            # Dispatch and combine overwrite disjoint route ranges before consumers run.
            capacity = metadata.expert_capacity
            execution = (prepared_execution if prepared_execution is not None else
                         _prepare_forward_execution(workspace, plan, routed_tokens, capacity))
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
                execution, stream=workspace.lease_stream,
                weight_binding=weight_binding, frozen_weights=frozen_weights)
            launched = True
            return _save_forward_state(
                ctx, plan, workspace, execution, owner_weights, metadata,
                permutation_inputs, topk_weights, original_input,
                frozen_weights=frozen_weights,
            )
        finally:
            if acquired:
                _release_forward_binding(weight_binding, launched)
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
        workspace = ctx.workspace
        dx, dw1, dw2, dp = _backward_with_state(ctx, grad_output)
        _release_completed_graph(ctx, workspace)
        if ctx.weight_binding is not None:
            ctx.weight_binding.release_graph(ctx)
        gradients = (dx, dw1, dw2, None, None, None, None, dp, None)
        return gradients + (None,) * (len(ctx.needs_input_grad) - len(gradients))


def _owner_gradient_dtype(ctx: Any, binding: Any) -> torch.dtype | None:
    """Keep MoonEP's ordered FP32 owner accumulator separate from the guest inbox."""
    if binding is None:
        return None
    if binding.ordered_reduction and ctx.plan.weight_grad_dtype == torch.float32:
        return torch.float32
    return ctx.root_dtype


def _backward_runtime(plan, binding, frozen_weights, execution, stream):
    """Bind only the active weight banks to this backward invocation."""
    runtime = plan.bwd_runtime_config_tensor
    override = None
    if binding is not None:
        grads = execution.intermediates
        gradients = (grads.grad_weight1, grads.grad_weight2) if grads.grad_weight1 is not None else None
        override = binding.runtime(runtime, gradients)
    return _with_frozen_bank(runtime, override, frozen_weights, stream)


def _backward_with_state(ctx, grad_output, saved=None, permutation_inputs=None):
    """Run the native gradient launch for eager and explicit graph state."""
    if saved is None:
        # Unpack in this frame. A caller's argument tuple would keep the
        # checkpoint Combine copy alive throughout scratch allocation.
        saved, permutation_inputs = _unpack_backward(ctx)
    plan = ctx.plan
    workspace = ctx.workspace
    frozen_weights = ()
    if getattr(ctx, "has_frozen_bank", False) is True:
        frozen_weights, permutation_inputs = permutation_inputs[-2:], permutation_inputs[:-2]
    if getattr(ctx, "borrowed_replay", False) is True:
        workspace.claim(replay=ctx.joint_replay_proof)
    else:
        workspace.claim()
    binding = ctx.weight_binding
    owner_weights = saved.weight1, saved.weight2
    acquired = False
    try:
        if getattr(ctx, "replay_capacity", None) is not None:
            saved = replay_saved(ctx, saved, permutation_inputs)
        if binding is not None:
            operands = binding.acquire(owner_weights, backward=True)
            acquired = True
            saved = replace(saved, weight1=operands[0], weight2=operands[1])
        source, grad_topk_weights = _stage_backward_source(ctx, grad_output, permutation_inputs)
        saved_probabilities = permutation_inputs[-1] if plan.spec.apply_probs_before_fc2 else None
        permutation_inputs = permutation_inputs[:1]
        fused_owner_weights = owner_weights if acquired else None
        execution = _prepare_backward_execution(
            workspace,
            plan,
            saved,
            grad_output,
            owner_weights=fused_owner_weights,
            root_dtype=_owner_gradient_dtype(ctx, binding),
            reuse_up=_can_reuse_up_proj(ctx, saved.up_proj, grad_output),
        )
        grad_weight1 = execution.intermediates.grad_weight1
        grad_weight2 = execution.intermediates.grad_weight2
        override = _backward_runtime(plan, binding, frozen_weights, execution, workspace.lease_stream)
        _launch_backward_kernel(
            plan,
            saved,
            source,
            execution, stream=workspace.lease_stream,
            weight_binding=binding,
            runtime_override=override,
        )
        if plan.spec.apply_probs_before_fc2 and ctx.needs_input_grad[7]:
            grad_topk_weights = (
                workspace.probabilities(plan.spec).slice(ctx.source_rows, gradient=True).index_select(
                0, permutation_inputs[0]).reshape_as(saved_probabilities).to(ctx.topk_dtype)
                if ctx.source_rows else saved_probabilities.new_empty(
                    saved_probabilities.shape, dtype=ctx.topk_dtype))
        # Release ordinary scratch before allocating the owned token gradient;
        # SHMEM remains leased until the current-stream work is recorded.
        if binding is not None and grad_weight1 is not None:
            binding.record_gradient_return()
        grad_x = execution.grad_x
        del execution
        grad_input = _restore_input_gradient(ctx, grad_x, permutation_inputs)
        return grad_input, grad_weight1, grad_weight2, grad_topk_weights
    finally:
        if acquired:
            binding.release()
        workspace.release(stream=workspace.lease_stream)


class _CheckpointedMegaMoeFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Bind a retained forward to the same BF16 backward used for ordinary calls."""

    @staticmethod
    # pylint: disable-next=arguments-differ
    def forward(
        ctx: Any, flat: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, metadata: RouteMetadata,
        plan: MegaMoePlan, workspace: MegaMoeWorkspace, activation: tuple[Any, ...], probs: torch.Tensor,
        weight_binding: Any,
    ) -> torch.Tensor:
        """Restore the saved output and capture the current owner weights."""
        output, dispatch, up, act, mapping, reservation = activation
        ctx.source_rows = mapping.numel()
        ctx.token_rows = flat.shape[0]
        ctx.has_permutation = ctx.has_unpermute = True
        ctx.topk_dtype = probs.dtype
        ctx.activation_reservation = reservation
        ctx.weight_binding = weight_binding
        ctx.root_dtype = w1.dtype
        ctx.has_frozen_bank = False
        ctx.plan = plan
        ctx.workspace = workspace
        metadata = metadata.for_kernel(plan.spec.hidden_size)
        w1 = _native_weight_operand(w1, plan)
        w2 = _native_weight_operand(w2, plan)
        ctx.save_for_backward(
            dispatch, up, act, w1, w2, *_backward_route_tensors(metadata), mapping, probs.float().contiguous(),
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
    return _MegaMoeFunction.apply(
        routed_tokens,
        weight1,
        weight2,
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
    frozen_weights: tuple[torch.Tensor, ...] = (),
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
        topk_weights: Optional Router probabilities for integrated output unpermutation.
        workspace_claimed: Borrow a caller-held forward lease without releasing it.
            Backward always acquires its own lease on the original workspace.

    Returns:
        Owned expert-major rows, or token-major rows when topk_weights is provided,
        differentiable with respect to input tokens, expert weights and Router probabilities.
    """
    return _MegaMoeFunction.apply(
        hidden_states,
        weight1,
        weight2,
        route.metadata,
        plan,
        workspace,
        (route.routed_tokens, topk_ids, route.unpermute_mapping),
        topk_weights,
        workspace_claimed,
        weight_binding,
        None if route.forward_preparation is None else route.forward_preparation[1],
        frozen_weights,
    )


def _finish_no_grad_output(
    execution: _ForwardExecution, route: PreparedTopKRoute, plan: MegaMoePlan,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Unpermute no-grad output."""
    rows = route.routed_tokens.shape[0]
    if plan.spec.apply_probs_before_fc2:
        output = (_restore_unweighted_output(
            execution.combine[:rows], route.unpermute_mapping, plan.spec.top_k, route.weight_binding,
        ) if rows else route.routed_tokens.new_empty((0, plan.spec.hidden_size)))
        return output
    if not rows:
        return route.routed_tokens.new_empty((0, plan.spec.hidden_size))
    return restore_topk_output(execution.combine[:rows], route.unpermute_mapping, topk_weights)


def _claim_no_grad_workspace(plan: MegaMoePlan, route: PreparedTopKRoute, workspace: MegaMoeWorkspace,
                             workspace_claimed: bool) -> None:
    """Validate or acquire the forward workspace lease for no-autograd execution."""
    if workspace_claimed:
        if not workspace.in_use:
            raise RuntimeError("Inference requires the caller-held workspace lease")
        return
    if not plan.spec.auto_tokens:
        workspace.ensure(plan.spec, route.routed_tokens.dtype, route.routed_tokens.device)
    workspace.claim()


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
    _claim_no_grad_workspace(plan, route, workspace, workspace_claimed)
    acquired = False
    launched = False
    try:
        # The fused descriptor still reads owner storage after acquire returns
        # guest bank views. Retain any contiguous copies through the launch.
        owner_weights = _native_weight_operand(weight1, plan), _native_weight_operand(weight2, plan)
        if weight_binding is None:
            weight1, weight2 = owner_weights
        else:
            fresh_cast = weight1.dtype == weight2.dtype == torch.float32
            weight1, weight2 = weight_binding.acquire(owner_weights, fresh_cast=fresh_cast)
            acquired = True
        execution = (route.forward_preparation[1] if route.forward_preparation is not None else
                     _prepare_forward_execution(workspace, plan, route.routed_tokens, route.metadata.expert_capacity))
        if plan.spec.apply_probs_before_fc2:
            _stage_probabilities(workspace, route.unpermute_mapping, topk_weights.float().contiguous(), plan.spec)
        _launch_forward_kernel(
            plan, route.metadata.for_kernel(plan.spec.hidden_size), execution.source, weight1,
            weight2, execution, stream=workspace.lease_stream,
            weight_binding=weight_binding)
        launched = True
        output = _finish_no_grad_output(execution, route, plan, topk_weights)
        if save_activation is not None:
            # FX owns the saved tensors across subsequent workspace leases.
            parts = execution.intermediates
            dispatch = execution.dispatch
            if plan.spec.dispatch_mode == "push":
                # Reuse the consumed down projection to retain the symmetric receive rows.
                parts.down_proj.copy_(dispatch[:route.metadata.expert_capacity])
                dispatch = parts.down_proj
            save_activation(output, dispatch, parts.up_proj, parts.activation, route.unpermute_mapping)
        return output
    finally:
        if acquired:
            _release_forward_binding(weight_binding, launched)
        if not workspace_claimed:
            workspace.release(stream=workspace.lease_stream)

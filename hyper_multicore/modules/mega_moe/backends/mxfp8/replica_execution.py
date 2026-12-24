# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Orchestrate native MX expert graphs without retaining gathered weight views."""

from typing import Any

import torch
import torch_npu

from hyper_multicore.torch import ops as multicore_ops

from .autograd import MXFP8ForwardState
from .execution import (
    MXFP8Execution as RoutedExecution, _ExecutionMetadata, _column_buffers, _expert_forward_buffers,
    _gradient_destinations, _prepare_backward_buffers, _quantized_buffers, _replay_shared_up, _stage_backward_source,
)
from .launch import _require_mxfp8_capability
from .weights import MXFP8PhysicalWeight
from ...route import PreparedTopKRoute


def _can_use_top8(spec, rows: torch.Tensor, mapping: torch.Tensor) -> bool:
    """Select using invocation metadata alone, without inspecting a device value."""
    return (spec.architecture == 3510 and spec.top_k == 8 and 0 < spec.hidden_size <= 5120
            and spec.hidden_size % 64 == 0 and rows.dtype == torch.bfloat16 and rows.is_contiguous()
            and mapping.dtype == torch.int32 and mapping.ndim == 1 and mapping.is_contiguous()
            and mapping.numel() * spec.hidden_size < 1 << 32)


def _reduce_topk(spec, rows: torch.Tensor, mapping: torch.Tensor, *, strict_top8=False) -> torch.Tensor:
    """Sum Y and dX in TopK order independently of the replica placement policy."""
    # MoonEP must surface native layout and offset errors instead of changing the reduction order.
    if strict_top8 or _can_use_top8(spec, rows, mapping):
        return multicore_ops.mx_top8_ordered_sum(rows, mapping)
    return multicore_ops.moe_token_permute_grad(rows, mapping, rows.shape[0] // spec.top_k, spec.top_k)


def _native_dp_splits(placement, spec):
    """Copy just the two EP split vectors while the fused backward is running."""
    counts = placement.counts_by_source.reshape(spec.ep_size, spec.ep_size, -1)
    rank = spec.rank_id
    splits = torch.stack((counts[:, rank].sum(1), counts[rank].sum(1)))
    host = torch.empty_like(splits, device="cpu", pin_memory=True)
    host.copy_(splits, non_blocking=True)
    ready = torch.npu.Event()
    ready.record(torch.npu.current_stream(splits.device))
    return host, ready


def _native_route_sum(da, origin, rows):
    """Match the reference FP32 reduction shape, including the hot-expert tiling boundary."""
    # The reference tiles only above four 32768-row tiles. Padding or splitting
    # a smaller batch can change ReduceSum's order along the hidden dimension.
    tile = 32768
    if rows <= 4 * tile:
        return torch.sum(da[:rows].float() * origin[:rows], dim=-1)
    return torch.cat([torch.sum(da[i:min(i + tile, rows)].float() * origin[i:min(i + tile, rows)], dim=-1)
                      for i in range(0, rows, tile)])


def _pack_route_grads(dp, route):
    """Encode each scalar and its original source offset in peer-major wire order."""
    lengths = route.combine_size.to(torch.int64)
    offsets = torch.stack((route.combine_src_off, route.combine_target_off), dim=1)
    starts = lengths.cumsum(0) - lengths
    shifts = offsets - starts[:, None]
    rows = torch.arange(dp.numel(), dtype=torch.int64, device=dp.device)
    positions = torch.repeat_interleave(shifts, lengths, dim=0, output_size=dp.numel()) + rows[:, None]
    ordered = dp.index_select(0, positions[:, 0].contiguous())
    return torch.stack((ordered.view(torch.int32), positions[:, 1].to(torch.int32)), dim=1)


def _native_route_grads(da, origin, route, spec, pending, source_rows):
    """Recompute dP before inverse permutation using the actual received batch."""
    host, ready = pending
    ready.synchronize()
    send, receive = host.tolist()
    rows = sum(send)
    if rows > da.size(0) or rows > origin.size(0) or sum(receive) != source_rows:
        raise RuntimeError("MoonEP dP split sizes disagree with the saved route")
    dp = _native_route_sum(da, origin, rows)
    packet = _pack_route_grads(dp, route)
    if spec.ep_size > 1:
        returned = packet.new_empty((source_rows, 2))
        torch.distributed.all_to_all_single(returned, packet, receive, send, group=spec.ep_group)
    else:
        returned = packet
    result = dp.new_empty(source_rows)
    result.index_copy_(0, returned[:, 1].long(), returned[:, 0].contiguous().view(torch.float32))
    return result


class MXFP8Execution(RoutedExecution):
    """Launch physical routes with leased weights and ordered guest gradient returns."""

    replica = True

    def __init__(self, resources: Any, binding, nograd_no_clone: bool, shared_tilings=None) -> None:
        super().__init__(resources, nograd_no_clone=nograd_no_clone, shared_tilings=shared_tilings)
        self.binding = binding
        self.placement = binding.placement

    def _unpermute_replica(self, hidden, route, spec, routed_buffer, probabilities, origin, retain_backward):
        """Keep the dProbs source alive when the workspace lease ends."""
        source_buffer = route.routed_tokens
        pull = spec.dispatch_mode == "pull"
        expert_output = routed_buffer[:route.routed_tokens.shape[0]]
        if spec.apply_probs_before_fc2:
            output = _reduce_topk(spec, expert_output, route.unpermute_mapping,
                                  strict_top8=self.binding.strict_top8)
            probability_input = origin
        else:
            if (retain_backward and not pull and source_buffer.numel()
                    and source_buffer.untyped_storage().data_ptr() != hidden.untyped_storage().data_ptr()):
                # The private buffer keeps the dProbs input alive beyond the workspace lease.
                expert_output = source_buffer.copy_(expert_output)
            elif retain_backward or not self.nograd_no_clone:
                expert_output = expert_output.clone()
            output = torch_npu.npu_moe_token_unpermute(expert_output, route.unpermute_mapping, probs=probabilities)
            probability_input = expert_output
        if (self.nograd_no_clone and not retain_backward
                and output.untyped_storage().data_ptr() == routed_buffer.untyped_storage().data_ptr()):
            raise RuntimeError('No-grad MX unpermute output must not alias shared routed storage.')
        return output, probability_input

    def _forward_plan(self, route, retain_backward, device):
        """Select the replica layout and validate packed-input capabilities."""
        resources, metadata = self.resources, route.metadata
        packed_input = route.routed_tokens.dtype == torch.int8
        if packed_input and retain_backward:
            raise RuntimeError("Packed MXFP8 input requires an unsaved Push forward")
        row_only = not retain_backward or resources.spec.recompute.permute
        if row_only:
            _require_mxfp8_capability("row_quant_input")
        if packed_input:
            _require_mxfp8_capability("packet_row_offsets")
            _require_mxfp8_capability("packet_empty_credits")
        pull = resources.spec.dispatch_mode == "pull"
        plan = resources.plan_for_capacity(
            metadata.expert_capacity if pull else resources.workspace.expert_capacity, device,
            tokens=metadata.plan_tokens, retain_backward=retain_backward,
            route_experts=self.placement.counts_by_source.shape[1], row_only_input=row_only,
            packed_input=packed_input, guest_bands=route.weight_binding.banded, shared_tilings=self.shared_tilings,
        )
        return plan, row_only, packed_input

    def forward(self, hidden: torch.Tensor, route: PreparedTopKRoute, probs: torch.Tensor,
                weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                retain_backward: bool,
                shared_weights: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight] | None = None) -> MXFP8ForwardState:
        """Prepare MX operands and restore the forward output to token order."""
        resources, workspace = self.resources, self.resources.workspace
        device = hidden.device
        metadata = route.metadata
        capacity = metadata.expert_capacity
        plan, row_only, packed_input = self._forward_plan(route, retain_backward, device)
        pull = resources.spec.dispatch_mode == "pull"
        spec = plan.spec
        transport = metadata.for_kernel(spec.hidden_size)
        dispatch = metadata if packed_input else transport
        source_buffer = route.routed_tokens
        forward = plan.forward
        x = _quantized_buffers(capacity, spec.hidden_size, spec.local_experts, device, row_only=row_only)
        prepared = _expert_forward_buffers(None if pull else workspace.expert_buffer, x, spec, capacity, device)
        a_row, a_scale, a_col, a_col_scale = prepared.activation
        up, down = prepared.up, prepared.down
        # Pull already holds the source lease acquired before permutation.
        if not pull:
            workspace.claim()
        try:
            dispatch_buffer = hidden.new_empty((capacity, spec.hidden_size)) if pull else prepared.dispatch
            if packed_input:
                dispatch_buffer = dispatch_buffer.view(torch.uint8).view(-1)[:capacity * source_buffer.shape[1]]
            routed_buffer = workspace.routed_buffer
            buffers = [
                dispatch_buffer, dispatch.dispatch_target_off, workspace.source_buffer if pull else source_buffer,
                dispatch.dispatch_src_off, dispatch.dispatch_payload(),
                weight1.col_data, metadata.group_list, up, a_row, weight2.col_data, metadata.group_list, down,
                routed_buffer, transport.combine_target_off,
                transport.combine_src_off, transport.combine_size,
                *x, a_scale, a_col, a_col_scale,
                weight1.col_scale, weight2.col_scale, forward.gmm, forward.quant,
            ]
            probabilities = probs.float().contiguous()
            origin = None
            auxiliary = ()
            if spec.apply_probs_before_fc2:
                planes = workspace.probabilities(spec)
                if probabilities.numel():
                    torch_npu.npu_scatter_nd_update_(
                        planes.slice(probabilities.numel()), route.unpermute_mapping.view(-1, 1),
                        probabilities.reshape(-1))
                save_origin = retain_backward and not spec.recompute.activation
                origin = up.new_empty((capacity, spec.intermediate_size) if save_origin else (0,),
                                      dtype=torch.float32 if spec.activation_parameters.fp32 else up.dtype)
                auxiliary = (planes.raw, origin)
            shared = None
            if shared_weights is not None:
                shared = self._bind_shared_forward(hidden, route, plan, shared_weights, retain_backward)
                auxiliary += tuple(shared[name] for name in forward.host.shared_buffer_names)
            events = workspace.prepare_event_counters(forward=True, counter_bytes=forward.event_capacity * 4)
            with self.binding.prefetch.lease((weight1, weight2), self.placement, backward=False) as (guests, ready):
                self._launch([*buffers, *guests, ready, *auxiliary], forward, events, "forward")
            output, probability_input = self._unpermute_replica(
                hidden, route, spec, routed_buffer, probabilities, origin, retain_backward)
            saved = self._save_forward_activations(
                retain_backward, spec, hidden, prepared, probability_input, probabilities, route, metadata, transport)
            output, saved = self._add_shared_output(output, shared, saved, retain_backward, spec, hidden)
            return MXFP8ForwardState(
                output.reshape_as(hidden), saved,
                _ExecutionMetadata(plan, tuple(hidden.shape), source_rows=route.routed_tokens.shape[0],
                                   probs_dtype=probs.dtype), workspace,
                routed_up=up if retain_backward else None,
            )
        finally:
            if not pull:
                workspace.release()

    def _backward_inputs(self, plan, capacity, gradient, columns, activation, probs, mapping, groups, dispatch):
        """Bind column destinations before the backward launch or restore them on Pull."""
        spec = plan.spec
        if spec.recompute.permute:
            hidden, _ = columns
            columns = _column_buffers(capacity, spec.hidden_size, spec.local_experts, gradient.device)
            if plan.input_recompute is not None:
                self._restore_input(hidden, probs, mapping, groups, capacity, *columns, dispatch, plan)
        return _prepare_backward_buffers(self.resources.workspace, spec, capacity, gradient, columns, activation)

    def backward(self, gradient: torch.Tensor, saved: tuple[torch.Tensor, ...], metadata: _ExecutionMetadata,
                 weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                 shared_weights: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight] | None = None,
                 *, shared_forward_weight1: MXFP8PhysicalWeight | None = None,
                 weight_grad_destinations: tuple[torch.Tensor, ...] = (),
                 accumulate_mask: int = 0
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                            tuple[torch.Tensor, torch.Tensor] | None]:
        """Run the backward graph on the saved route and current weights."""
        workspace, plan = self.resources.workspace, metadata.plan
        spec, device = plan.spec, gradient.device
        (x_col, x_col_scale, a_col, a_col_scale, up, probability_input, probs, mapping, group_list,
         dispatch_target, dispatch_source, dispatch_size, combine_target, combine_source, combine_size,
         *shared_saved) = saved
        capacity = up.shape[0]
        # Pull writes permuted dY directly into its symmetric source, including Top-8.
        pull = spec.dispatch_mode == "pull"
        expand = (not pull and spec.apply_probs_before_fc2 and metadata.source_rows > 0
                  and _can_use_top8(spec, gradient, mapping))
        if accumulate_mask:
            raise ValueError("Direct FP32 weight-gradient outputs require a zero accumulation mask")
        dw1, dw2 = _gradient_destinations(
            weight1, weight2, device, torch.float32, weight_grad_destinations, accumulate_mask)
        # TN and the return helpers share these home destinations.
        multicore_ops.zero_empty_expert_gradients(dw1, dw2, group_list[:dw1.shape[0]])
        native_dp = None
        if (self.binding.strict_top8 and spec.activation_parameters.fp32
                and torch.are_deterministic_algorithms_enabled()):
            native_dp = _native_dp_splits(self.placement, spec)
        workspace.claim()
        try:
            if shared_weights is not None:
                workspace.shared_forward_scratch = None
            replay = ()
            if plan.backward.host.replica_replay:
                hidden = x_col.reshape(-1, spec.hidden_size).contiguous()
                # dX may arrive at the source rank before its last X send completes.
                if metadata.source_rows and _can_use_top8(spec, hidden, mapping):
                    expanded = multicore_ops.mx_top8_rows(hidden, mapping, expand=True)
                else:
                    expanded = hidden.new_empty((metadata.source_rows, spec.hidden_size))
                    if metadata.source_rows:
                        multicore_ops.moe_token_permute_from_mapping_out(
                            hidden, mapping, probs, expanded, probs.new_empty(probs.numel()))
                replay = (workspace.input_replay_buffer, expanded)
            prepared = self._backward_inputs(
                plan, capacity, gradient, (x_col, x_col_scale), (a_col, a_col_scale, probability_input),
                probs, mapping, group_list, (dispatch_target, dispatch_source, dispatch_size))
            x_col, x_col_scale = prepared.x_columns
            a_col, a_col_scale, origin = prepared.activation
            dy_row, dy_scale, dy_col, dy_col_scale = prepared.dy
            du_row, du_scale, du_col, du_col_scale = prepared.du
            dispatch = (gradient.new_empty((capacity, spec.hidden_size), dtype=torch.bfloat16)
                        if pull else workspace.expert_buffer)
            routed_buffer = workspace.routed_buffer
            flat_gradient = gradient.reshape(-1, spec.hidden_size).contiguous()
            planes = workspace.probabilities(spec) if spec.apply_probs_before_fc2 else None
            auxiliary = (planes.raw, origin) if planes is not None else ()
            if expand:
                grad_probs = None  # Preweighted backward writes the gradient plane during the launch.
                source = multicore_ops.mx_top8_rows(flat_gradient, mapping, expand=True)
                torch_npu.npu_scatter_nd_update_(
                    planes.slice(metadata.source_rows), mapping.view(-1, 1), probs.reshape(-1))
            else:
                source, _, grad_probs = _stage_backward_source(
                    workspace, metadata, flat_gradient, prepared.source_bytes, probability_input, mapping, probs)
            buffers = [
                dispatch, dispatch_target, source,
                dispatch_source, dispatch_size,
                a_col, dw2, weight2.row_data, prepared.da, up, du_row, weight1.row_data, prepared.dx,
                routed_buffer, combine_target, combine_source,
                combine_size, x_col, dw1, group_list, dy_row, dy_scale, dy_col, dy_col_scale,
                a_col_scale, weight2.row_scale, du_scale, du_col, du_col_scale, weight1.row_scale, x_col_scale,
                plan.backward.gmm, plan.backward.quant,
            ]
            shared = None
            if shared_weights is not None:
                if spec.recompute.shared == "full":
                    sx, scale, gate_up, _ = _replay_shared_up(
                        shared_saved[1], shared_forward_weight1, spec.shared_intermediate_size, False)
                    shared_saved[1], shared_saved[2], shared_saved[5] = sx, scale, gate_up
                shared = self._bind_shared_backward(
                    plan, flat_gradient, torch.float32, shared_saved, shared_weights,
                    weight_grad_destinations[2:], prepared.shared)
                auxiliary += tuple(shared[name] for name in plan.backward.host.shared_buffer_names)
            events = workspace.prepare_event_counters(forward=False, counter_bytes=plan.backward.event_capacity * 4)
            lease = self.binding.prefetch.lease((weight1, weight2), self.placement, backward=True)
            with lease as (guests, ready):
                with self.binding.gradients.native_return(
                        self.placement, plan.backward, (dw1, dw2), ready, device_groups=group_list) as returns:
                    self._launch([*buffers, *guests, *returns, *auxiliary, *replay],
                                 plan.backward, events, "backward")
            if spec.apply_probs_before_fc2:
                if native_dp is None:
                    grad_rows = planes.slice(metadata.source_rows, gradient=True)
                else:
                    grad_rows = _native_route_grads(
                        prepared.da, origin, self.placement.route_metadata, spec, native_dp, metadata.source_rows)
                grad_probs = grad_rows.index_select(0, mapping).reshape_as(probs)
            grad_hidden = _reduce_topk(spec, routed_buffer[:metadata.source_rows], mapping,
                                       strict_top8=self.binding.strict_top8)
            shared_grads = None
            if shared is not None:
                grad_hidden = grad_hidden + shared['dx']
                shared_grads = shared['dw1'], shared['dw2']
            return (grad_hidden.reshape(metadata.hidden_shape), grad_probs.to(metadata.probs_dtype),
                    dw1, dw2, shared_grads)
        finally:
            workspace.release()

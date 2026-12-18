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
"""Orchestrate native MX expert graphs without retaining gathered weight views."""

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch_npu

from hyper_multicore.torch import ops as multicore_ops

from .autograd import MXFP8ForwardState
from .diagnostics import current_mx_profile_scope, mx_profile_capture_enabled, profile_mx_launch
from .launch import launch_mxfp8_experts, prepare_mxfp8_launch
from .shared_expert import shared_forward_quantized_layout, shared_quantized_layout
from .weights import MXFP8PhysicalWeight
from ...route import PreparedTopKRoute
from ...spec import _COMMUNICATION_SPLIT


@dataclass(frozen=True)
class _ExecutionMetadata:
    plan: Any
    hidden_shape: tuple[int, ...]
    source_rows: int
    probs_dtype: torch.dtype
    indexed_dispatch: bool = False
    exact_physical: bool = False


def _row_buffers(rows, columns, device):
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, columns // 64, 2), dtype=torch.uint8, device=device))


def _column_buffers(rows, columns, experts, device):
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty(((rows + 63) // 64 + experts, columns, 2), dtype=torch.uint8, device=device))


def _quantized_buffers(rows: int, columns: int, experts: int, device: Any) -> tuple[torch.Tensor, ...]:
    """Allocate both data axes and preserve grouped packed-column padding."""
    return (*_row_buffers(rows, columns, device), *_column_buffers(rows, columns, experts, device))


@dataclass(frozen=True)
class _ForwardBuffers:
    """Invocation-owned buffers; never retained in the shared plan cache."""
    dispatch: torch.Tensor
    x: tuple[torch.Tensor, ...]
    activation: tuple[torch.Tensor, ...]
    up: torch.Tensor
    down: torch.Tensor


def _prepare_forward_buffers(resources: Any, capacity: int, rows: torch.Tensor, *, exact_physical=False) -> _ForwardBuffers:
    """Allocate from known capacity without consuming current route counts."""
    spec, workspace, device = resources.spec, resources.workspace, rows.device
    if spec.forward_dispatch_dtype == "mxfp8":
        dispatch = rows.new_empty(0)
        if spec.dispatch_mode == "push":
            # All ranks use the same physical boundary for remote scale writes.
            elements = (capacity if exact_physical else workspace.expert_capacity) * spec.hidden_size
            receive = workspace.expert_buffer.view(torch.uint8).view(-1)
            q = receive[:elements].view(torch.float8_e4m3fn).view(-1, spec.hidden_size)
            scale = receive[elements:elements + elements // 32].view(-1, spec.hidden_size // 64, 2)
        else:
            q, scale = _row_buffers(capacity, spec.hidden_size, device)
        x = (q, scale, dispatch, dispatch)
    else:
        dispatch = (torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
                    if spec.dispatch_mode == 'pull' else workspace.expert_buffer)
        x = _quantized_buffers(capacity, spec.hidden_size, spec.local_experts, device)
    return _ForwardBuffers(
        dispatch,
        x,
        _quantized_buffers(capacity, spec.intermediate_size, spec.local_experts, device),
        torch.empty((capacity, 2 * spec.intermediate_size), dtype=torch.bfloat16, device=device),
        torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device),
    )


def _indexed_push_scratch(spec, device, pack_scales):
    row_bytes = 4 + (spec.hidden_size // 32 if pack_scales else 0)
    return torch.empty((spec.num_cube_cores, _COMMUNICATION_SPLIT * row_bytes), dtype=torch.uint8, device=device)


def _shared_quant_buffers(name, rows, columns, device):
    return {key: torch.empty(shape, dtype=dtype, device=device)
            for key, shape, dtype in shared_quantized_layout(name, rows, columns)}


def prepare_shared_forward_buffers(hidden, spec, scratch_bytes, *, retain_backward, bounded=False):
    """Allocate this call's shared states before their physical weight binding."""
    h, device = hidden.shape[-1], hidden.device
    source = hidden.reshape(-1, h).contiguous()
    rows = source.shape[0]
    x_layout, activation_layout = shared_forward_quantized_layout(spec, rows, retain_backward)
    layout = (
        ('gate_up', (rows, 2 * spec.shared_intermediate_size), torch.bfloat16),
        ('output', (rows, h), source.dtype),
        *x_layout, *activation_layout,
    )
    if scratch_bytes:
        layout += (('bmm_scratch', (scratch_bytes,), torch.uint8),)
    names, shapes, dtypes = zip(*layout)
    buffers = (multicore_ops.mx_shared_forward_buffers(source, shapes, dtypes) if bounded else
               (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in zip(shapes, dtypes)))
    return {'x': source, **dict(zip(names, buffers))}


def _shared_backward_buffers(dy, width, dtype, saved, weight1, weight2, destinations=()):
    """Allocate the shared expert's activation and gradient workspaces."""
    rows, h = dy.shape
    device = dy.device
    group, x_col, x_scale, a_col, a_scale, gate_up = saved
    if destinations:
        dw1, dw2 = destinations[0].view(2 * width, h), destinations[1].view(h, width)
        if not rows:
            dw1.zero_()
            dw2.zero_()
    elif rows:
        dw1 = torch.empty((2 * width, h), dtype=dtype, device=device)
        dw2 = torch.empty((h, width), dtype=dtype, device=device)
    else:
        weight_elements = width * h
        zeros = torch.zeros(3 * weight_elements, dtype=dtype, device=device)
        dw1 = zeros[:2 * weight_elements].view(2 * width, h)
        dw2 = zeros[2 * weight_elements:].view(h, width)
    return {
        'group': group,
        'w1': weight1.col_data, 'w1_scale': weight1.col_scale,
        'w2': weight2.col_data, 'w2_scale': weight2.col_scale,
        'dy': dy, 'gate_up': gate_up,
        'x_col': x_col, 'x_col_scale': x_scale,
        'activation_col': a_col, 'activation_col_scale': a_scale,
        'da': torch.empty((rows, width), dtype=torch.bfloat16, device=device),
        'dx': torch.empty_like(dy),
        'dw1': dw1, 'dw2': dw2,
        **_shared_quant_buffers('dy', rows, h, device),
        **_shared_quant_buffers('du', rows, 2 * width, device),
    }


def _replay_shared_up(hidden, weight, width):
    """Recreate Dense FC1 inputs with the current FSDP forward axis."""
    source = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    if not source.shape[0]:
        column, scale = _column_buffers(0, source.shape[1], 1, source.device)
        return column, scale, source.new_empty((0, 2 * width))
    row, row_scale, column, column_scale = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        source, dst_type=torch.float8_e4m3fn, scale_alg=1)
    gate_up = torch_npu.npu_quant_matmul(
        row, weight.row_data.reshape(2 * width, source.shape[1]).transpose(-1, -2),
        weight.row_scale.reshape(2 * width, source.shape[1] // 64, 2).transpose(-2, -3),
        pertoken_scale=row_scale, output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )
    return column, column_scale.view(torch.uint8), gate_up


class MXFP8Execution:
    """Own one autograd invocation's orchestration while borrowing serial resources."""

    def __init__(self, resources: Any, *, nograd_no_clone: bool = True, shared_tilings=None) -> None:
        """Bind the execution to the backend resources for this invocation."""
        self.resources = resources
        self.nograd_no_clone = nograd_no_clone
        self.shared_tilings = shared_tilings
        self._profile_scope = None

    def _launch(self, buffers, runtime, events, direction="forward", *, capture_phase=None,
                wave_scratch=None, indexed_dispatch=False, unpermute_event=0):
        """Submit the graph with exact buffer bounds and optional profiling."""
        if events.numel() < runtime.event_capacity * 4:
            raise ValueError("MX event storage is smaller than the graph")
        launch_graph = partial(launch_mxfp8_experts, direction=direction)
        prepare_launch = partial(prepare_mxfp8_launch, cache=self.resources.launch_cache, direction=direction)
        if indexed_dispatch or unpermute_event:
            prepare_launch = partial(prepare_launch, indexed_dispatch=indexed_dispatch,
                                     unpermute_event=unpermute_event)
            if runtime.host.source_quant_event:
                prepare_launch = partial(prepare_launch, source_quant_event=runtime.host.source_quant_event)
        profile = mx_profile_capture_enabled()
        if runtime.wave is not None:
            if wave_scratch is None:
                wave_scratch = torch.zeros(runtime.wave_scratch_bytes, dtype=torch.uint8, device=runtime.runtime.device)
            buffers.extend((runtime.wave, wave_scratch))
        if profile:
            scope = current_mx_profile_scope() or self._profile_scope
            if capture_phase is not None and scope is not None:
                scope = {**scope, 'phase': capture_phase}
            elif direction == 'forward':
                self._profile_scope = scope
            elif scope is not None:
                scope = {**scope, 'phase': 'backward'}
            profile_mx_launch(buffers, runtime, events, direction,
                              prepare_launch, launch_graph, scope=scope)
            return
        launch = prepare_launch(buffers, runtime.runtime, events, runtime.spec)
        # Disabled diagnostics never read this binding, matching the BF16 adapter.
        launch_graph(buffers, runtime.runtime, events, events, launch)

    def _bind_indexed_dispatch(self, buffers, workspace, spec, route, capacity, device, indexed_push,
                               indexed_dispatch, pack_scales, retain_backward):
        """Append current indexed transfer descriptors and reserve the backward record outputs."""
        token_ids = received_probs = None
        if indexed_push:
            buffers.extend((route.dispatch_records, _indexed_push_scratch(spec, device, pack_scales)))
        elif indexed_dispatch:
            # MetaData aligns each remote peer's record range to four rows.
            index_staging = torch.empty((capacity + 3 * (spec.ep_size - 1), 2),
                                        dtype=torch.int32, device=device)
            if retain_backward:
                token_ids = torch.empty(capacity, dtype=torch.int32, device=device)
                received_probs = torch.empty(capacity, dtype=torch.float32, device=device)
            else:
                token_ids = received_probs = route.unpermute_mapping[:0]
            index_layout = route.indexed_layout_mapping
            if index_layout is None:
                index_layout = route.unpermute_mapping
            buffers.extend((index_layout, workspace.dispatch_indices, index_staging,
                            token_ids, received_probs))
        return token_ids, received_probs

    def _restore_routed_output(self, workspace, source_rows, spec, route, hidden, probs,
                               output, retain_backward, probabilities):
        """Recover token order and preserve the correct output ownership for autograd."""
        expert_output = workspace.routed_buffer[:source_rows]
        if spec.apply_probs_before_fc2:
            if output is None:
                output = multicore_ops.moe_token_permute_grad(
                    expert_output, route.unpermute_mapping, hidden.numel() // spec.hidden_size, spec.top_k)
            # Probability gradients come from pre-FC2 activations, not the down projection.
            expert_output = hidden.new_empty(0)
        else:
            if retain_backward or not self.nograd_no_clone:
                expert_output = expert_output.clone()
            probabilities = probs.float().contiguous()
            output = torch_npu.npu_moe_token_unpermute(
                expert_output, route.unpermute_mapping, probs=probabilities)
        if (self.nograd_no_clone and not retain_backward
                and output.untyped_storage().data_ptr() == workspace.routed_buffer.untyped_storage().data_ptr()):
            raise RuntimeError('No-grad MX unpermute output must not alias shared routed storage.')
        return output, expert_output, probabilities

    def _add_shared_output(self, output, shared, saved, retain_backward, spec, hidden):
        """Combine local shared output and retain exactly the requested activations."""
        if shared is not None:
            shared_output = shared['output']
            output = output + shared_output
            if retain_backward:
                if spec.recompute.shared != "none":
                    shared['activation_col'] = hidden.new_empty(0, dtype=torch.float8_e4m3fn)
                    shared['activation_col_scale'] = hidden.new_empty(0, dtype=torch.uint8)
                if spec.recompute.shared == "full":
                    shared['x_col'] = hidden
                    shared['x_col_scale'] = hidden.new_empty(0, dtype=torch.uint8)
                    shared['gate_up'] = hidden.new_empty(0)
                saved += tuple(shared[name] for name in (
                    'group', 'x_col', 'x_col_scale', 'activation_col', 'activation_col_scale', 'gate_up',
                ))
        return output, saved

    def _bind_shared_forward(self, buffers, route, shared_weights, hidden, spec, plan, retain_backward):
        """Bind current shared weight views and preserve any preallocated local preparation."""
        shared = None
        if shared_weights is not None:
            shared = route.local_preparation
            if shared is None:
                shared = prepare_shared_forward_buffers(
                    hidden, spec, plan.forward.host.shared_scratch_bytes, retain_backward=retain_backward)
            w1, w2 = shared_weights
            shared.update(group=plan.forward.shared_group, bmm=plan.forward.bmm,
                          w1=w1.row_data, w1_scale=w1.row_scale, w2=w2.row_data, w2_scale=w2.row_scale)
            buffers.extend(shared[name] for name in plan.forward.host.shared_buffer_names)
        return shared

    def _bind_forward_probabilities(self, buffers, spec, workspace, probs, route, capacity, device, indexed_dispatch):
        """Bind preweighted forward operands when selected."""
        origin, probabilities = None, probs
        if spec.apply_probs_before_fc2:
            origin = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
            if probs.numel() and not indexed_dispatch:
                probabilities = probs.float().contiguous()
                torch_npu.npu_scatter_nd_update_(workspace.probabilities(spec).slice(probs.numel()),
                                                route.unpermute_mapping.view(-1, 1), probabilities.reshape(-1))
            buffers.extend((workspace.probabilities(spec).planes, origin))
        return origin, probabilities

    def _launch_forward(self, buffers, plan, events, route, indexed_dispatch, unpermute_event):
        """Submit forward with the same indexed epilogue and Wave scratch options."""
        if indexed_dispatch or unpermute_event:
            self._launch(buffers, plan.forward, events, wave_scratch=route.launch_scratch,
                         indexed_dispatch=indexed_dispatch, unpermute_event=unpermute_event)
        elif route.launch_scratch is None:
            self._launch(buffers, plan.forward, events)
        else:
            self._launch(buffers, plan.forward, events, wave_scratch=route.launch_scratch)

    def _prepare_forward_plan(self, route, resources, spec, capacity, rows):
        """Reuse the route-prepared plan or allocate on demand and check the output event."""
        if route.forward_preparation is None:
            plan = resources.plan_for_capacity(capacity, rows.device, tokens=route.metadata.plan_tokens,
                                               shared_tilings=self.shared_tilings)
            if getattr(route, "weight_binding", None) is not None:
                prepared = _prepare_forward_buffers(resources, capacity, rows, exact_physical=True)
            else:
                prepared = _prepare_forward_buffers(resources, capacity, rows)
            events = None
        else:
            plan, (prepared, events) = route.forward_preparation
        unpermute_event = 0
        if spec.fuse_token_unpermute:
            unpermute_event = plan.forward.host.combine_event
            if not unpermute_event:
                raise RuntimeError("fuse_token_unpermute requires a forward Combine completion event")
        return plan, prepared, events, unpermute_event

    def _bind_forward_source(self, workspace, route, spec, hidden, indexed_push, pull):
        """Select the current source storage and derive packed row and scale views."""
        source_buffer = workspace.source_buffer if pull else route.routed_tokens
        quantize_source = spec.forward_dispatch_dtype == "mxfp8"
        pack_scales = quantize_source and spec.ep_size > 1
        source_scale = None
        if quantize_source:
            planned_elements = spec.local_num_tokens * spec.hidden_size
            source_bytes = (hidden.new_empty(planned_elements + planned_elements // 32, dtype=torch.uint8)
                            if indexed_push else source_buffer.view(torch.uint8).view(-1))
            source_buffer = source_bytes[:planned_elements]
            source_scale = source_bytes[planned_elements:planned_elements + planned_elements // 32]
        return source_buffer, source_scale, quantize_source, pack_scales

    def _save_forward_activations(self, retain_backward, spec, hidden, prepared, expert_output, probabilities,
                                   route, metadata, kernel_metadata):
        """Keep the invocation tensors required by the selected backward recomputation."""
        _, _, x_col, x_col_scale = prepared.x
        _, _, a_col, a_col_scale = prepared.activation
        up = prepared.up
        if retain_backward and spec.recompute.permute:
            x_col, x_col_scale = hidden, hidden.new_empty(0, dtype=torch.uint8)
        if retain_backward and spec.recompute.activation:
            a_col = hidden.new_empty(0, dtype=torch.float8_e4m3fn)
            a_col_scale = hidden.new_empty(0, dtype=torch.uint8)
        saved = ((x_col, x_col_scale, a_col, a_col_scale, up, expert_output, probabilities,
                  route.unpermute_mapping, metadata.group_list, kernel_metadata.dispatch_target_off,
                  kernel_metadata.dispatch_src_off, kernel_metadata.dispatch_size,
                  kernel_metadata.combine_target_off,
                  kernel_metadata.combine_src_off, kernel_metadata.combine_size) if retain_backward else ())
        return saved

    def _append_backward_route_operands(
        self, saved, retain_backward, origin, hidden, spec, route, indexed_dispatch, indexed_push,
        token_ids, received_probs,
    ):
        """Retain preweighting and indexed operands needed by backward."""
        if retain_backward and origin is not None:
            saved += (hidden.new_empty(0) if spec.recompute.activation else origin,)
        if indexed_dispatch and retain_backward:
            saved += (route.dispatch_records,) if indexed_push else (token_ids, received_probs)
        return saved

    def forward(self, hidden: torch.Tensor, route: PreparedTopKRoute, probs: torch.Tensor,
                weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                retain_backward: bool,
                shared_weights: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight] | None = None) -> MXFP8ForwardState:
        """Prepare MX operands and restore the forward output to token order."""
        resources, workspace = self.resources, self.resources.workspace
        spec, device = resources.spec, hidden.device
        indexed_dispatch = route.indexed_dispatch
        if spec.fuse_token_permute != indexed_dispatch:
            raise RuntimeError("fuse_token_permute requires a matching indexed Dispatch route")
        metadata = route.metadata
        kernel_metadata = metadata.for_kernel(spec.hidden_size)
        pull = spec.dispatch_mode == "pull"
        indexed_push = indexed_dispatch and not pull
        exact_physical = getattr(route, "weight_binding", None) is not None
        capacity = metadata.expert_capacity if pull or exact_physical else workspace.expert_capacity
        rows = hidden if indexed_push else route.routed_tokens
        source_rows = route.unpermute_mapping.numel() if indexed_push else rows.shape[0]
        plan, prepared, events, unpermute_event = self._prepare_forward_plan(
            route, resources, spec, capacity, rows,
        )
        # Scalar planes must use this invocation's plan stride, including older/dynamic plans.
        spec = plan.spec
        dispatch_buffer = prepared.dispatch
        source_buffer, source_scale, quantize_source, pack_scales = self._bind_forward_source(
            workspace, route, spec, hidden, indexed_push, pull,
        )
        x_row, x_scale, x_col, x_col_scale = prepared.x
        a_row, a_scale, a_col, a_col_scale = prepared.activation
        up, down = prepared.up, prepared.down
        if not pull:
            workspace.claim()
        try:
            buffers = [
                dispatch_buffer, kernel_metadata.dispatch_target_off, source_buffer,
                kernel_metadata.dispatch_src_off, kernel_metadata.dispatch_size,
                weight1.col_data, metadata.group_list, up, a_row, weight2.col_data, metadata.group_list, down,
                workspace.routed_buffer, kernel_metadata.combine_target_off,
                kernel_metadata.combine_src_off, kernel_metadata.combine_size,
                x_row, x_scale, x_col, x_col_scale, a_scale, a_col, a_col_scale,
                weight1.col_scale, weight2.col_scale, plan.forward.gmm, plan.forward.quant,
            ]
            origin, probabilities = self._bind_forward_probabilities(
                buffers, spec, workspace, probs, route, capacity, device, indexed_dispatch,
            )
            shared = self._bind_shared_forward(buffers, route, shared_weights, hidden, spec, plan, retain_backward)
            if events is None:
                if exact_physical:
                    events = workspace.prepare_event_counters(forward=True, counter_bytes=plan.forward.event_capacity * 4)
                else:
                    events = workspace.prepare_event_counters(forward=True)
            output = None
            if unpermute_event:
                output = hidden.new_empty((hidden.numel() // spec.hidden_size, spec.hidden_size))
                buffers.extend((route.unpermute_mapping, output))
            token_ids, received_probs = self._bind_indexed_dispatch(
                buffers, workspace, spec, route, capacity, device, indexed_push, indexed_dispatch,
                pack_scales, retain_backward,
            )
            if quantize_source:
                if pull and pack_scales:
                    buffers.extend((route.unpermute_mapping, workspace.packed_dispatch_scales(spec)))
                buffers.extend((hidden.reshape(-1, spec.hidden_size).contiguous(), source_scale))
            self._launch_forward(buffers, plan, events, route, indexed_dispatch, unpermute_event)
            output, expert_output, probabilities = self._restore_routed_output(
                workspace, source_rows, spec, route, hidden, probs, output, retain_backward, probabilities,
            )
            saved = self._save_forward_activations(
                retain_backward, spec, hidden, prepared, expert_output, probabilities, route, metadata,
                kernel_metadata,
            )
            output, saved = self._add_shared_output(output, shared, saved, retain_backward, spec, hidden)
            saved = self._append_backward_route_operands(
                saved, retain_backward, origin, hidden, spec, route, indexed_dispatch, indexed_push,
                token_ids, received_probs,
            )
            return MXFP8ForwardState(
                output.reshape_as(hidden), saved,
                _ExecutionMetadata(plan, tuple(hidden.shape), source_rows, probs.dtype,
                                   indexed_dispatch and retain_backward, exact_physical),
                workspace, routed_up=up if retain_backward else None,
            )
        finally:
            if not pull:
                workspace.release()

    def _restore_input(self, hidden, probs, mapping, group, capacity, x_col, x_scale, route, plan):
        """Replay the routed input and quantize it for the weight gradient."""
        workspace, spec = self.resources.workspace, plan.spec
        runtime = plan.input_recompute
        placeholder = hidden.new_empty(0)
        buffers = [placeholder] * runtime.host.buffer_count
        source = (workspace.source_buffer[:probs.numel()] if spec.dispatch_mode == 'pull' else
                  hidden.new_empty((probs.numel(), spec.hidden_size)))
        # The permutation utility also writes scalar output; keep it local since
        # input restoration has no probability consumer or scalar transport.
        staged_probs = probs.new_empty(probs.numel())
        if probs.numel():
            multicore_ops.moe_token_permute_from_mapping_out(
                hidden.reshape(-1, spec.hidden_size).contiguous(), mapping, probs, source, staged_probs)
        dispatch = (hidden.new_empty((capacity, spec.hidden_size)) if spec.dispatch_mode == 'pull'
                    else workspace.expert_buffer)
        buffers[0:5] = [dispatch, route[0], workspace.source_buffer if spec.dispatch_mode == 'pull' else source,
                        route[1], route[2]]
        buffers[6] = group
        buffers[18:20] = [x_col, x_scale]
        buffers[25:27] = [runtime.gmm, runtime.quant]
        events = workspace.prepare_event_counters(forward=True)
        self._launch(buffers, runtime, events, direction='forward', capture_phase='backward')

    def backward(self, gradient: torch.Tensor, saved: tuple[torch.Tensor, ...], metadata: _ExecutionMetadata,
                 weight1: MXFP8PhysicalWeight, weight2: MXFP8PhysicalWeight,
                 shared_weights: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight] | None = None,
                 *, shared_forward_weight1: MXFP8PhysicalWeight | None = None,
                 weight_grad_destinations: tuple[torch.Tensor, ...] = (), accumulate_mask: int = 0
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                            tuple[torch.Tensor, torch.Tensor] | None]:
        """Run the backward graph on the saved route and current weights."""
        workspace, plan = self.resources.workspace, metadata.plan
        spec, device = plan.spec, gradient.device
        (x_col, x_col_scale, a_col, a_col_scale, up, expert_output, probs, mapping, group_list,
         dispatch_target, dispatch_source, dispatch_size, combine_target, combine_source, combine_size,
         *shared_saved) = saved
        indexed_dispatch = metadata.indexed_dispatch
        pull = spec.dispatch_mode == 'pull'
        indexed_push = indexed_dispatch and not pull
        quantize_dy = spec.backward_dispatch_dtype == "mxfp8"
        pack_scales = quantize_dy and spec.ep_size > 1
        if indexed_push:
            dispatch_records = shared_saved.pop()
        elif indexed_dispatch:
            token_ids, received_probs = shared_saved[-2:]
            del shared_saved[-2:]
        origin = shared_saved.pop() if spec.apply_probs_before_fc2 else None
        capacity = up.shape[0]
        original_hidden = x_col if spec.recompute.permute else None
        workspace.claim()
        try:
            # Fused input replay feeds dW1 inside the main graph. Ordinary Push
            # releases the temporary receive storage in a separate launch.
            if original_hidden is not None:
                x_col, x_col_scale = _column_buffers(capacity, spec.hidden_size, spec.local_experts, device)
                if indexed_push:
                    input_replay_source = original_hidden.reshape(-1, spec.hidden_size).contiguous()
                elif indexed_dispatch:
                    hidden_rows = original_hidden.reshape(-1, spec.hidden_size)
                    tokens = hidden_rows.shape[0]
                    # Both dY and replay X use the same planned stride on every peer.
                    plan_tokens = spec.local_num_tokens
                    input_replay_source = workspace.source_buffer[plan_tokens:2 * plan_tokens]
                    input_replay_source[:tokens].copy_(hidden_rows)
                elif plan.input_recompute is not None:
                    self._restore_input(original_hidden, probs, mapping, group_list, capacity, x_col, x_col_scale,
                                        (dispatch_target, dispatch_source, dispatch_size), plan)
                elif probs.numel():
                    multicore_ops.moe_token_permute_from_mapping_out(
                        original_hidden.reshape(-1, spec.hidden_size).contiguous(), mapping, probs,
                        workspace.routed_buffer[:probs.numel()], probs.new_empty(probs.numel()))
            if shared_weights is not None and spec.recompute.shared == "full":
                sx, scale, gate_up = _replay_shared_up(shared_saved[1], shared_forward_weight1,
                                                      spec.shared_intermediate_size)
                shared_saved[1], shared_saved[2], shared_saved[5] = sx, scale, gate_up
            if spec.recompute.activation:
                a_col, a_col_scale = _column_buffers(
                    capacity, spec.intermediate_size, spec.local_experts, device)
                if spec.apply_probs_before_fc2:
                    origin = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
            dy_col, dy_col_scale = _column_buffers(capacity, spec.hidden_size, spec.local_experts, device)
            dy_row, dy_scale = ((None, None) if quantize_dy and indexed_push
                                else _row_buffers(capacity, spec.hidden_size, device))
            du_row, du_scale, du_col, du_col_scale = _quantized_buffers(
                capacity, 2 * spec.intermediate_size, spec.local_experts, device)
            dy = gradient.reshape(-1, spec.hidden_size).contiguous()
            source_rows = spec.local_num_tokens if indexed_dispatch else metadata.source_rows
            if pull:
                source = workspace.source_buffer[:source_rows]
            elif indexed_push:
                source = dy
            else:
                source = torch.empty((metadata.source_rows, spec.hidden_size), dtype=torch.bfloat16, device=device)
            dispatch = (torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
                        if pull else workspace.expert_buffer)
            grad_probs = torch.empty_like(probs)
            da = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
            dx = torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
            partial_dtype = torch.float32 if spec.partial_weight_grad_dtype == "float32" else torch.bfloat16
            direct = weight_grad_destinations if partial_dtype == torch.float32 else ()
            # Only owned managed FP32 outputs may use the prezeroed TN contract.
            # Keep the original descriptors for direct writes, shared experts and Wave.
            gmm = plan.backward.gmm
            if direct:
                if accumulate_mask:
                    raise ValueError("FP32 gradient destinations require overwrite mode")
                dw1 = direct[0].view(weight1.logical_shape)
                dw2 = direct[1].view(weight2.logical_shape)
            else:
                dw1 = torch.empty(weight1.logical_shape, dtype=partial_dtype, device=device)
                dw2 = torch.empty(weight2.logical_shape, dtype=partial_dtype, device=device)
            if (getattr(metadata, "exact_physical", False) and not direct and shared_weights is None
                    and partial_dtype == torch.float32 and plan.backward.wave is None):
                gmm = plan.backward.prezeroed_gmm
                dw1.zero_()
                dw2.zero_()
            if quantize_dy:
                elements = spec.local_num_tokens * spec.hidden_size
                if pull:
                    source_bytes = source.view(torch.uint8).view(-1)
                else:
                    source_bytes = torch.empty(elements + elements // 32, dtype=torch.uint8, device=device)
                    received = workspace.expert_buffer.view(torch.uint8).view(-1)
                    count = capacity * spec.hidden_size
                    dy_row = received[:count].view(torch.float8_e4m3fn).view(capacity, spec.hidden_size)
                    dy_scale = received[count:count + count // 32].view(capacity, spec.hidden_size // 64, 2)
                source = source_bytes[:elements]
                source_scale = source_bytes[elements:elements + elements // 32]
            elif indexed_dispatch:
                if pull:
                    source[:dy.shape[0]].copy_(dy)
            elif spec.apply_probs_before_fc2:
                if metadata.source_rows:
                    multicore_ops.moe_token_permute_from_mapping_out(
                        dy, mapping, probs, source, workspace.probabilities(spec).slice(metadata.source_rows))
            else:
                multicore_ops.mega_moe_unpermute_grad_out(expert_output, dy, mapping, probs, source, grad_probs)
            buffers = [
                dispatch, dispatch_target, workspace.source_buffer if pull and not indexed_dispatch else source,
                dispatch_source, dispatch_size,
                a_col, dw2, weight2.row_data, da, up, du_row, weight1.row_data, dx,
                workspace.routed_buffer, combine_target, combine_source,
                combine_size, x_col, dw1, group_list, dy_row, dy_scale, dy_col, dy_col_scale,
                a_col_scale, weight2.row_scale, du_scale, du_col, du_col_scale, weight1.row_scale, x_col_scale,
                gmm, plan.backward.quant,
            ]
            if spec.apply_probs_before_fc2:
                buffers.extend((workspace.probabilities(spec).planes, origin))
            if indexed_push and plan.backward.wave is not None:
                buffers.extend((workspace.input_replay_buffer, input_replay_source))
            shared = None
            if shared_weights is not None:
                shared = _shared_backward_buffers(
                    dy, spec.shared_intermediate_size, partial_dtype, shared_saved, *shared_weights,
                    destinations=direct[2:],
                )
                if spec.recompute.shared != "none":
                    shared['activation_col'], shared['activation_col_scale'] = _column_buffers(
                        dy.shape[0], spec.shared_intermediate_size, 1, device)
                shared['bmm'] = plan.backward.bmm
                if plan.backward.host.shared_scratch_bytes:
                    shared['bmm_scratch'] = torch.empty(plan.backward.host.shared_scratch_bytes,
                                                       dtype=torch.uint8, device=device)
                buffers.extend(shared[name] for name in plan.backward.host.shared_buffer_names)
            if spec.fuse_backward_epilogue:
                grad_hidden = torch.empty_like(dy)
                buffers.extend((mapping, grad_hidden))
                if partial_dtype == torch.bfloat16:
                    absent = dy.new_empty(0)
                    targets = weight_grad_destinations or ((absent,) * (4 if shared is not None else 2))
                    mask = (torch.tensor(accumulate_mask, dtype=torch.int32, device=device)
                            if weight_grad_destinations else absent)
                    buffers.extend((mask, *targets))
            if getattr(metadata, "exact_physical", False):
                events = workspace.prepare_event_counters(forward=False, counter_bytes=plan.backward.event_capacity * 4)
            else:
                events = workspace.prepare_event_counters(forward=False)
            if indexed_push:
                if plan.backward.wave is None:
                    buffers.extend((workspace.input_replay_buffer, input_replay_source))
                buffers.extend((dispatch_records, _indexed_push_scratch(spec, device, pack_scales)))
            elif indexed_dispatch:
                buffers.extend((input_replay_source if original_hidden is not None else source[:0],
                                token_ids, received_probs))
            if quantize_dy:
                if pull and pack_scales:
                    buffers.extend((mapping, workspace.packed_dispatch_scales(spec)))
                buffers.extend((dy, source_scale))
            self._launch(buffers, plan.backward, events, direction="backward",
                         indexed_dispatch=indexed_dispatch)
            if not spec.fuse_backward_epilogue:
                grad_hidden = multicore_ops.moe_token_permute_grad(
                    workspace.routed_buffer[:metadata.source_rows], mapping,
                    gradient.numel() // spec.hidden_size, spec.top_k,
                )
            if spec.apply_probs_before_fc2:
                returned = workspace.probabilities(spec).slice(metadata.source_rows, gradient=True)
                grad_probs = returned.index_select(0, mapping.long()).reshape_as(probs)
            shared_grads = None
            if shared is not None:
                if not spec.fuse_backward_epilogue:
                    grad_hidden = grad_hidden + shared['dx']
                shared_grads = shared['dw1'], shared['dw2']
            return (grad_hidden.reshape(metadata.hidden_shape), grad_probs.to(metadata.probs_dtype),
                    dw1, dw2, shared_grads)
        finally:
            workspace.release()

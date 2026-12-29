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
from .shared_expert import shared_forward_quantized_layout
from .weights import MXFP8PhysicalWeight
from ..route import PreparedTopKRoute
from ..spec import _COMMUNICATION_SPLIT, is_indexed_joint
from ..formats import operands, scaled
from ..formats.bf16 import axes as _bf16_axes
from ..formats.mxfp8 import (
    row_buffers as _row_buffers, column_buffers as _column_buffers, quantized_buffers as _quantized_buffers,
)


@dataclass(frozen=True)
class _ExecutionMetadata:
    plan: Any
    hidden_shape: tuple[int, ...]
    source_rows: int
    probs_dtype: torch.dtype
    indexed_dispatch: bool = False


def _reduction_span(spec, mapping):
    """Native Y and dX partition the actual routes by device AIV count, not scheduled workers."""
    cores = spec.reduction_cores
    return (mapping.numel() + cores - 1) // cores if cores else 0


@dataclass(frozen=True)
class _ForwardBuffers:
    """Invocation-owned buffers; never retained in the shared plan cache."""
    dispatch: torch.Tensor | None
    x: tuple[torch.Tensor, ...]
    activation: tuple[torch.Tensor, ...]
    up: torch.Tensor
    down: torch.Tensor
    source_bytes: torch.Tensor | None = None
    origin: torch.Tensor | None = None
    scratch: torch.Tensor | None = None
    output: torch.Tensor | None = None


def _mx_receive_views(workspace, hidden_size):
    """Alias the symmetric receive area at its physical data/scale boundary."""
    if workspace.mx_receive_views is None:
        elements = workspace.expert_capacity * hidden_size
        with torch.inference_mode(False):
            receive = workspace.expert_buffer.view(torch.uint8).view(-1)
            q = receive[:elements].view(torch.float8_e4m3fn).view(-1, hidden_size)
            scale = receive[elements:elements + elements // 32].view(-1, hidden_size // 64, 2)
            workspace.mx_receive_views = q, scale
    return workspace.mx_receive_views


def _indexed_push_scratch_shape(spec, pack_scales):
    row_bytes = 4 + (spec.hidden_size // 32 if pack_scales else 0)
    return spec.num_cube_cores, _COMMUNICATION_SPLIT * row_bytes


def _mx_source_views(workspace, spec, source_bytes):
    """Split X or dY at the invocation's planned stride, even for a shorter live input."""
    if spec.dispatch_mode == 'pull':
        source_bytes = workspace.source_buffer.view(torch.uint8).view(-1)
    elements = spec.local_num_tokens * spec.hidden_size
    return source_bytes[:elements], source_bytes[elements:elements + elements // 32]


def _forward_source(workspace, spec, prepared, rows):
    """Select the source plane and optional row scales using the invocation's plan stride."""
    if scaled(spec.forward_dispatch_dtype):
        return _mx_source_views(workspace, spec, prepared.source_bytes)
    # Indexed BF16 Push reads the original token rows directly. The native
    # byte descriptor cannot represent a strided view (e.g. a sliced batch).
    if spec.dispatch_mode == "push":
        return rows.contiguous(), None
    if spec.fuse_route_metadata:
        workspace.source_buffer[:rows.shape[0]].copy_(rows)
    return workspace.source_buffer, None


def _bind_source_scales(buffers, spec, route, workspace, hidden, source_scale):
    """Append the Pull scale directory before the common quantized source operands."""
    if source_scale is None:
        return
    if spec.dispatch_mode == "pull" and spec.ep_size > 1:
        buffers.extend((route.unpermute_mapping, workspace.packed_dispatch_scales(spec)))
    buffers.extend((hidden.reshape(-1, spec.hidden_size).contiguous(), source_scale))


def _mx_private_sizes(spec, capacity):
    """The batched allocator provides a byte vector and a byte matrix.

    Push owns a packed source and per-worker scratch. Pull publishes its
    source in SHMEM and needs local received rows and their E8M0 scales.
    """
    if spec.dispatch_mode == 'pull':
        return capacity * spec.hidden_size, capacity, spec.hidden_size // 32
    elements = spec.local_num_tokens * spec.hidden_size
    return elements + elements // 32, *_indexed_push_scratch_shape(spec, spec.ep_size > 1)


def _mx_private_views(workspace, spec, data, auxiliary):
    """Keep private receive views per invocation. Only symmetric views are cached."""
    h = spec.hidden_size
    if spec.dispatch_mode == 'push':
        return _mx_receive_views(workspace, h), data, auxiliary
    return (data.view(torch.float8_e4m3fn).view(-1, h), auxiliary.view(-1, h // 64, 2)), None, None


def _prepare_indexed_forward(workspace, spec, capacity, hidden, save_x_columns):
    """Batch both indexed transports with the existing native allocation ABI."""
    dispatch, row, row_scale, col, col_scale, up, down, source, origin, scratch, output, *columns = (
        multicore_ops.mx_push_forward_buffers(
            hidden, capacity, spec.intermediate_size, spec.local_experts,
            *_mx_private_sizes(spec, capacity), spec.fuse_token_unpermute, save_x_columns=save_x_columns))
    received, source, scratch = _mx_private_views(workspace, spec, source, scratch)
    if not save_x_columns:
        columns = (dispatch, dispatch)
    return _ForwardBuffers(
        dispatch=dispatch, x=(*received, *columns),
        activation=(row, row_scale, col, col_scale), up=up, down=down,
        source_bytes=source, origin=origin, scratch=scratch, output=output if spec.fuse_token_unpermute else None,
    )


def _prepare_forward_buffers(workspace, spec, capacity: int, rows: torch.Tensor, *,
                             save_x_columns: bool = False) -> _ForwardBuffers:
    """Allocate from known capacity without consuming current route counts."""
    device = rows.device
    if scaled(spec.forward_dispatch_dtype):
        if capacity:
            return _prepare_indexed_forward(workspace, spec, capacity, rows, save_x_columns)
        dispatch = rows.new_empty(0)
        columns = (_column_buffers(capacity, spec.hidden_size, spec.local_experts, device)
                   if save_x_columns else (dispatch, dispatch))
        x = (*_row_buffers(capacity, spec.hidden_size, device), *columns)
    else:
        dispatch = (torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device)
                    if spec.dispatch_mode == 'pull' else workspace.expert_buffer)
        if is_indexed_joint(spec) and spec.separate_replay_receive:
            dispatch = workspace.input_replay_buffer
        x = (_bf16_axes(dispatch) if not operands(spec).uses_scales else
             _quantized_buffers(capacity, spec.hidden_size, spec.local_experts, device))
    return _expert_forward_buffers(dispatch, x, spec, capacity, device)


def _expert_forward_buffers(dispatch, x, spec, capacity, device):
    """Allocate the two activation axes and projections in execution order."""
    scratch = None
    if spec.dispatch_mode == 'push' and spec.fuse_token_permute:
        # BF16 remote PUT batches four tiles of probabilities without scales.
        scratch = torch.empty((spec.num_cube_cores, 4 * _COMMUNICATION_SPLIT), dtype=torch.int32, device=device)
    return _ForwardBuffers(
        dispatch,
        x,
        (_bf16_axes(dispatch.new_empty((capacity, spec.intermediate_size))) if not operands(spec).uses_scales else
         _quantized_buffers(capacity, spec.intermediate_size, spec.local_experts, device)),
        torch.empty((capacity, 2 * spec.intermediate_size), dtype=torch.bfloat16, device=device),
        torch.empty((capacity, spec.hidden_size), dtype=torch.bfloat16, device=device),
        scratch=scratch,
    )


def prepare_shared_forward_buffers(hidden, spec, scratch_bytes, *, retain_backward, bounded=False, workspace=None):
    """Allocate this call's shared states before their physical weight binding."""
    h, device = hidden.shape[-1], hidden.device
    source = hidden.reshape(-1, h).contiguous()
    rows = source.shape[0]
    if not operands(spec).uses_scales:
        width = spec.shared_intermediate_size
        activation = source.new_empty((rows, width))
        unused = source.new_empty(0, dtype=torch.uint8)
        return {
            "x": source, "x_row": source, "x_col": source, "x_row_scale": unused, "x_col_scale": unused,
            "gate_up": source.new_empty((rows, 2 * width)), "output": torch.empty_like(source),
            "activation_row": activation, "activation_col": activation,
            "activation_row_scale": unused, "activation_col_scale": unused,
        }
    if workspace is not None:
        # Keep one shape on its allocation stream. Only temporary destinations may survive this call.
        key = (rows, scratch_bytes, workspace.lease_stream)
        if workspace.shared_forward_scratch is not None and workspace.shared_forward_scratch[0] == key:
            return {'x': source, **workspace.shared_forward_scratch[1]}
        workspace.shared_forward_scratch = None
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
    destinations = dict(zip(names, buffers))
    if workspace is not None:
        workspace.shared_forward_scratch = key, destinations
    return {'x': source, **destinations}


def _shared_forward_state(hidden, shared, recompute):
    """Keep only tensors needed by backward, without modifying the launch bindings."""
    if recompute.shared == "full":
        # All intermediate destinations may be overwritten by the next layer.
        empty_scale = hidden.new_empty(0, dtype=torch.uint8)
        return (shared['group'], hidden, empty_scale, hidden.new_empty(0, dtype=torch.float8_e4m3fn),
                empty_scale, hidden.new_empty(0))
    if recompute.shared != "none":
        activation = hidden.new_empty(0, dtype=torch.float8_e4m3fn)
        scale = hidden.new_empty(0, dtype=torch.uint8)
    else:
        activation, scale = shared['activation_col'], shared['activation_col_scale']
    return shared['group'], shared['x_col'], shared['x_col_scale'], activation, scale, shared['gate_up']


@dataclass(frozen=True)
class _BackwardBuffers:
    """Per-call gradient operands. Saved columns stay bound unless their stage is replayed."""
    x_columns: tuple[torch.Tensor, torch.Tensor]
    activation: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
    dy: tuple[torch.Tensor, ...]
    du: tuple[torch.Tensor, ...]
    da: torch.Tensor
    dx: torch.Tensor
    source_bytes: torch.Tensor | None = None
    scratch: torch.Tensor | None = None
    shared: list[torch.Tensor] | None = None


def _prepare_indexed_backward(workspace, spec, capacity, dy, x_columns, activation):
    """Allocate dY with the same private and symmetric layouts as forward X."""
    routed, shared = multicore_ops.mx_push_backward_buffers(
        dy, capacity, spec.intermediate_size, spec.local_experts, spec.shared_intermediate_size or 0,
        *_mx_private_sizes(spec, capacity),
        activation=spec.recompute.activation, shared_activation=spec.recompute.shared != "none",
        replay_x=x_columns is None)
    if x_columns is None:
        x_columns, routed = tuple(routed[:2]), routed[2:]
    (dy_col, dy_col_scale, du_row, du_row_scale, du_col, du_col_scale,
     da, dx, source, scratch, *replayed) = routed
    received, source, scratch = _mx_private_views(workspace, spec, source, scratch)
    if spec.recompute.activation:
        activation = tuple(replayed)
    return _BackwardBuffers(
        x_columns=x_columns, activation=activation,
        dy=(*received, dy_col, dy_col_scale),
        du=(du_row, du_row_scale, du_col, du_col_scale), da=da, dx=dx,
        source_bytes=source, scratch=scratch, shared=shared,
    )


def _bf16_backward(workspace, spec, capacity, dy, x_columns, activation):
    """Keep dY live through both dA and dW2. Pull replay targets dW1 storage directly."""
    h, width = spec.hidden_size, spec.intermediate_size
    push = spec.dispatch_mode == "push"
    received = workspace.expert_buffer if push else dy.new_empty((capacity, h))
    unused = dy.new_empty(0, dtype=torch.uint8)
    if x_columns is None:
        x_columns = (workspace.input_replay_buffer if push else dy.new_empty((capacity, h)), unused)
    if spec.recompute.activation:
        activation = (dy.new_empty((capacity, width)), unused, dy.new_empty((capacity, width)))
    shared = None
    if spec.shared_intermediate_size:
        rows, dense = dy.shape[0], spec.shared_intermediate_size
        shared = [dy.new_empty((rows, dense)), torch.empty_like(dy), *_bf16_axes(dy),
                  *_bf16_axes(dy.new_empty((rows, 2 * dense)))]
        if spec.recompute.shared != "none":
            shared.extend((dy.new_empty((rows, dense)), unused))
    return _BackwardBuffers(
        x_columns, activation, _bf16_axes(received), _bf16_axes(dy.new_empty((capacity, 2 * width))),
        dy.new_empty((capacity, width)), dy.new_empty((capacity, h)), shared=shared)


def _prepare_backward_buffers(workspace, spec, capacity, dy, x_columns, activation):
    """Allocate after standalone replay has released its scratch."""
    if not operands(spec).uses_scales:
        return _bf16_backward(workspace, spec, capacity, dy, x_columns, activation)
    if capacity and scaled(spec.backward_dispatch_dtype):
        return _prepare_indexed_backward(workspace, spec, capacity, dy, x_columns, activation)
    h, width, experts = spec.hidden_size, spec.intermediate_size, spec.local_experts
    if x_columns is None:
        x_columns = _column_buffers(capacity, h, experts, dy.device)
    if spec.recompute.activation:
        origin = (torch.empty((capacity, width), dtype=torch.bfloat16, device=dy.device)
                  if spec.apply_probs_before_fc2 else None)
        activation = (*_column_buffers(capacity, width, experts, dy.device), origin)
    return _BackwardBuffers(
        x_columns, activation, _quantized_buffers(capacity, h, experts, dy.device),
        _quantized_buffers(capacity, 2 * width, experts, dy.device),
        torch.empty((capacity, width), dtype=torch.bfloat16, device=dy.device),
        torch.empty((capacity, h), dtype=torch.bfloat16, device=dy.device),
    )


def _gradient_destinations(weight1, weight2, device, dtype, direct, accumulate_mask):
    """Both TN projections overwrite their destination, including empty expert slots."""
    if direct:
        if accumulate_mask:
            raise ValueError("FP32 gradient destinations require overwrite mode")
        return direct[0].view(weight1.logical_shape), direct[1].view(weight2.logical_shape)
    return (torch.empty(weight1.logical_shape, dtype=dtype, device=device),
            torch.empty(weight2.logical_shape, dtype=dtype, device=device))


def _stage_backward_source(workspace, metadata, dy, source_bytes, expert_output, mapping, probs):
    """Return the dY source, optional MX scales and any precomputed probability gradients."""
    spec = metadata.plan.spec
    pull = spec.dispatch_mode == 'pull'
    if scaled(spec.backward_dispatch_dtype):
        return (*_mx_source_views(workspace, spec, source_bytes), None)
    if metadata.indexed_dispatch and is_indexed_joint(spec):
        # The original dY is read by indexed MTE. dP requires the raw FC2
        # responses in physical order. The temporary dY rows are never sent.
        dp = torch.empty_like(probs)
        if probs.numel():
            scratch = workspace.expert_buffer if spec.separate_replay_receive else workspace.routed_buffer
            dest = (scratch[:metadata.source_rows] if scratch.shape[0] >= metadata.source_rows else
                    torch.empty_like(expert_output))
            multicore_ops.mega_moe_unpermute_grad_out(expert_output, dy, mapping, probs, dest, dp)
        if pull:
            source = workspace.source_buffer[:spec.local_num_tokens]
            source[:dy.shape[0]].copy_(dy)
            return source, None, dp
        return dy, None, dp
    if metadata.indexed_dispatch:
        if not pull:
            return dy, None, None
        source = workspace.source_buffer[:spec.local_num_tokens]
        source[:dy.shape[0]].copy_(dy)
        return source, None, None

    rows = metadata.source_rows
    source = (workspace.source_buffer[:rows] if pull else
              torch.empty((rows, spec.hidden_size), dtype=torch.bfloat16, device=dy.device))
    grad_probs = None
    if spec.apply_probs_before_fc2:
        if rows:
            multicore_ops.moe_token_permute_from_mapping_out(
                dy, mapping, probs, source, workspace.probabilities(spec).slice(rows))
    else:
        grad_probs = torch.empty_like(probs)
        multicore_ops.mega_moe_unpermute_grad_out(expert_output, dy, mapping, probs, source, grad_probs)
    return (workspace.source_buffer if pull else source), None, grad_probs


def _shared_backward_temporaries(dy, width, replay_activation, buffers):
    """Match the shared portion of mx_push_backward_buffers for both allocation paths."""
    names = ('da', 'dx', 'dy_row', 'dy_row_scale', 'dy_col', 'dy_col_scale',
             'du_row', 'du_row_scale', 'du_col', 'du_col_scale')
    if replay_activation:
        names += ('activation_col', 'activation_col_scale')
    if buffers is None:
        rows, h = dy.shape
        buffers = (
            torch.empty((rows, width), dtype=torch.bfloat16, device=dy.device), torch.empty_like(dy),
            *_quantized_buffers(rows, h, 1, dy.device),
            *_quantized_buffers(rows, 2 * width, 1, dy.device),
        )
        if replay_activation:
            buffers += _column_buffers(rows, width, 1, dy.device)
    return dict(zip(names, buffers, strict=True))


def _shared_backward_buffers(dy, width, dtype, saved, weight1, weight2, *, destinations, replay_activation,
                             temporaries):
    """Keep saved activations and caller-owned gradient targets out of the temporary allocation."""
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
    shared = _shared_backward_temporaries(dy, width, replay_activation, temporaries)
    if not replay_activation:
        shared.update(activation_col=a_col, activation_col_scale=a_scale)
    return {
        'group': group,
        'w1': weight1.col_data, 'w1_scale': weight1.col_scale,
        'w2': weight2.col_data, 'w2_scale': weight2.col_scale,
        'dy': dy, 'gate_up': gate_up,
        'x_col': x_col, 'x_col_scale': x_scale,
        'dw1': dw1, 'dw2': dw2,
        **shared,
    }


def _replay_shared_up(hidden, weight, width, keep_rows):
    """Recreate Dense FC1 inputs with the current FSDP forward axis."""
    source = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    if not source.shape[0]:
        column, scale = _column_buffers(0, source.shape[1], 1, source.device)
        return column, scale, source.new_empty((0, 2 * width)), (
            _row_buffers(0, source.shape[1], source.device) if keep_rows else None)
    row, row_scale, column, column_scale = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        source, dst_type=torch.float8_e4m3fn, scale_alg=1)
    gate_up = torch_npu.npu_quant_matmul(
        row, weight.row_data.reshape(2 * width, source.shape[1]).transpose(-1, -2),
        weight.row_scale.reshape(2 * width, source.shape[1] // 64, 2).transpose(-2, -3),
        pertoken_scale=row_scale, output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )
    rows = (row, row_scale.view(torch.uint8)) if keep_rows else None
    return column, column_scale.view(torch.uint8), gate_up, rows


def _prepare_shared_replay(saved, weight, spec, names):
    """Keep the current weight view and the local FC1 temporaries through this launch."""
    width = spec.shared_intermediate_size
    if 'w1_restore' not in names:
        saved[1], saved[2], saved[5], rows = _replay_shared_up(
            saved[1], weight, width, scaled(spec.input_replay_dtype))
        return {}, rows
    hidden = saved[1].reshape(-1, spec.hidden_size).contiguous()
    rows, h = hidden.shape
    row, scale, saved[1], saved[2] = (_bf16_axes(hidden) if not operands(spec).uses_scales else
                                      _quantized_buffers(rows, h, 1, hidden.device))
    saved[5] = hidden.new_empty((rows, 2 * width))
    return {"x": hidden, "x_row": row, "x_row_scale": scale,
            "w1_restore": weight.row_data, "w1_restore_scale": weight.row_scale}, None


def _mx_replay_buffers(workspace, spec, hidden, shared_rows, mapping, dispatch, capacity):
    """Bind ReplayOperand slots. Push sends from local storage. Pull exposes symmetric sources."""
    h = spec.hidden_size
    raw = hidden.reshape(-1, h).contiguous() if shared_rows is None else hidden.new_empty(0)
    if spec.dispatch_mode == 'push':
        source, scale = shared_rows or _row_buffers(raw.shape[0], h, hidden.device)
        receive = workspace.input_replay_buffer.view(torch.uint8).view(-1)
        elements = workspace.expert_capacity * h
        return (receive[:elements], source, receive[elements:elements + elements // 32], scale, raw), None

    tokens = spec.local_num_tokens
    plane = workspace.source_buffer[tokens:2 * tokens].view(torch.uint8).view(-1)
    # The view describes live rows. The symmetric addresses use the aligned plan stride.
    live = hidden.numel()
    source = plane[:live].view(torch.float8_e4m3fn).view(-1, h)
    if shared_rows is None:
        scale = plane[tokens * h:tokens * h + live // 32]
    else:
        rows, scale = shared_rows
        source.copy_(rows)
        # Only local indexing and packing read the natural scale. Peers GET packed scales.
    # dY row data is separate for MX transport. BF16 dY readers still own slot 0.
    if scaled(spec.backward_dispatch_dtype):
        receive = dispatch.view(torch.uint8).view(-1)
        elements = capacity * h
        row, row_scale = receive[:elements], receive[elements:elements + elements // 32]
    else:
        row, row_scale = _row_buffers(capacity, h, hidden.device)
    packed_x, packed_dy = workspace.replay_scales(spec)
    return (row, source, row_scale, scale, raw, mapping, packed_x), packed_dy


class MXFP8Execution:
    """Own one autograd invocation's orchestration while borrowing serial resources."""

    replica = False

    def __init__(self, resources: Any, *, nograd_no_clone: bool = True, shared_tilings: Any = None) -> None:
        """Bind the execution to the backend resources for this invocation."""
        self.resources = resources
        self.nograd_no_clone = nograd_no_clone
        self.shared_tilings = shared_tilings
        self.binding = None
        self._profile_scope = None
        self.checkpoint = None
        self.replay_proof = None

    @staticmethod
    def _bind_shared_backward(plan, dy, dtype, saved, weights, destinations, temporaries):
        """Bind Dense gradients independently of the routed gradient bank."""
        spec = plan.spec
        shared = _shared_backward_buffers(
            dy, spec.shared_intermediate_size, dtype, saved, *weights,
            destinations=destinations, replay_activation=spec.recompute.shared != "none",
            temporaries=temporaries,
        )
        shared['bmm'] = plan.backward.bmm
        if plan.backward.host.shared_scratch_bytes:
            shared['bmm_scratch'] = torch.empty(plan.backward.host.shared_scratch_bytes,
                                                 dtype=torch.uint8, device=dy.device)
        return shared

    def _launch_preparer(self, buffers, runtime, direction, indexed_dispatch, unpermute_event,
                         route_mask, route_receive_bound, reduction_span):
        """Bind the operand layout before either the diagnostic or normal launch."""
        prepare_launch = partial(prepare_mxfp8_launch, cache=self.resources.launch_cache,
                                 direction=direction, replica=self.replica)
        if self.replica:
            extra = len(runtime.host.shared_buffer_names) + 2 * runtime.host.replica_replay
            if extra:
                prepare_launch = partial(prepare_launch, replica_operands=len(buffers) - extra)
        if indexed_dispatch or unpermute_event:
            prepare_launch = partial(prepare_launch, indexed_dispatch=indexed_dispatch,
                                     unpermute_event=unpermute_event, row_plan=runtime.host.row_plan,
                                     route_mask=route_mask, route_receive_bound=route_receive_bound,
                                     reduction_span=reduction_span)
            if runtime.host.source_quant_event:
                prepare_launch = partial(prepare_launch, source_quant_event=runtime.host.source_quant_event)
        return prepare_launch

    def _launch(self, buffers, runtime, events, direction="forward", *, capture_phase=None,
                wave_scratch=None, indexed_dispatch=False, unpermute_event=0, route_mask=0,
                route_receive_bound=0, reduction_span=0):
        """Submit the graph with exact buffer bounds and optional profiling."""
        if events.numel() < runtime.event_capacity * 4:
            raise ValueError("MX event storage is smaller than the graph")
        launch_graph = partial(launch_mxfp8_experts, direction=direction)
        prepare_launch = self._launch_preparer(
            buffers, runtime, direction, indexed_dispatch, unpermute_event, route_mask,
            route_receive_bound, reduction_span)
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
        stream = None
        if not self.replica:
            stream = self.resources.workspace.lease_stream
        launch = prepare_launch(buffers, runtime.runtime, events, runtime.spec, stream=stream)
        # Disabled diagnostics never read this binding, matching the BF16 adapter.
        launch_graph(buffers, runtime.runtime, events, events, launch)

    @staticmethod
    def _bind_forward_output(buffers, spec, route, hidden, output):
        """Keep the unpermute pair immediately before the indexed Dispatch tail."""
        if spec.reduction_cores:
            buffers.append(route.reduction_mapping)
        if spec.fuse_route_metadata:
            buffers.extend(route.route_operands)
        if output is None:
            output = hidden.new_empty((hidden.numel() // spec.hidden_size, spec.hidden_size))
        buffers.extend((route.unpermute_mapping, output))
        return output

    def _bind_indexed_dispatch(self, buffers, workspace, spec, route, capacity, device, indexed_push,
                               indexed_dispatch, scratch, retain_backward):
        """Append current indexed transfer descriptors and reserve the backward record outputs."""
        token_ids = received_probs = None
        if indexed_push:
            buffers.extend((route.dispatch_records, scratch))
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
        if is_indexed_joint(spec):
            if output is None:
                raise RuntimeError("Indexed joint requires weighted output restoration")
            if self.checkpoint is not None:
                return output, expert_output, probabilities
            return output, expert_output.clone() if retain_backward else None, probabilities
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
                saved += _shared_forward_state(hidden, shared, spec.recompute)
        return output, saved

    def _bind_shared_forward(self, hidden, route, plan, weights, retain_backward):
        """Bind current weights after claiming any shared scratch for this call."""
        shared = route.local_preparation
        if shared is None:
            reuse = retain_backward and self.resources.reuse_shared_buffers
            shared = prepare_shared_forward_buffers(
                hidden, plan.spec, plan.forward.host.shared_scratch_bytes, retain_backward=retain_backward,
                bounded=reuse, workspace=self.resources.workspace if reuse else None)
        w1, w2 = weights
        shared.update(group=plan.forward.shared_group, bmm=plan.forward.bmm,
                      w1=w1.row_data, w1_scale=w1.row_scale, w2=w2.row_data, w2_scale=w2.row_scale)
        return shared

    def _bind_forward_probabilities(self, buffers, spec, workspace, probs, route, capacity, device, origin):
        """Bind preweighted forward operands when selected."""
        probabilities = probs
        if is_indexed_joint(spec):
            probabilities = probs.float().contiguous()
            buffers.extend((workspace.probabilities(spec).planes, probabilities))
            return None, probabilities
        if spec.apply_probs_before_fc2:
            if origin is None:
                origin = torch.empty((capacity, spec.intermediate_size), dtype=torch.bfloat16, device=device)
            if probs.numel() and not route.indexed_dispatch:
                probabilities = probs.float().contiguous()
                torch_npu.npu_scatter_nd_update_(workspace.probabilities(spec).slice(probs.numel()),
                                                route.unpermute_mapping.view(-1, 1), probabilities.reshape(-1))
            buffers.extend((workspace.probabilities(spec).planes, origin))
        return origin, probabilities

    def _launch_replica(self, buffers, runtime, events, weights, route, unpermute_event, mapping=None):
        """Bind guest operands only while the indexed worker owns the shared banks."""
        if self.binding is None:
            raise RuntimeError("Indexed replica execution requires a placement binding")
        placement = self.binding.placement
        backward = route is None
        if is_indexed_joint(runtime.spec):
            for position, fixed in zip((29, 25) if backward else (23, 24), self.frozen_weights):
                buffers[position] = fixed.detach()
        with self.binding.prefetch.lease(weights, placement, backward=backward, indexed=True,
                                         joint=is_indexed_joint(runtime.spec)) as (guests, ready):
            if backward:
                owners = buffers[18], buffers[6]
                groups = buffers[19]
                with self.binding.gradients.native_return(
                        placement, runtime, owners, ready, device_groups=groups) as returns:
                    buffers[35:35] = (*guests, *returns)
                    self._launch(buffers, runtime, events, "backward", indexed_dispatch=True,
                                 reduction_span=_reduction_span(runtime.spec, mapping))
            else:
                buffers[29:29] = (*guests, ready, *self.binding.planner_inputs)
                bound = route.maximum_received_slots if route.route_operands else 0
                self._launch(buffers, runtime, events, wave_scratch=route.launch_scratch, indexed_dispatch=True,
                             unpermute_event=unpermute_event, route_mask=route.route_mask, route_receive_bound=bound,
                             reduction_span=_reduction_span(runtime.spec, route.unpermute_mapping))

    def _launch_forward(self, buffers, plan, events, route, unpermute_event, weight1, weight2):
        """Submit forward with the same indexed epilogue and Wave scratch options."""
        if plan.spec.indexed_home_experts:
            self.binding = route.weight_binding
            self._launch_replica(buffers, plan.forward, events, (weight1, weight2), route, unpermute_event)
            return
        indexed_dispatch = route.indexed_dispatch
        if indexed_dispatch or unpermute_event:
            # The physical workspace can be larger after growth or a previous invocation.
            bound = route.maximum_received_slots if route.route_operands else 0
            self._launch(buffers, plan.forward, events, wave_scratch=route.launch_scratch,
                         indexed_dispatch=indexed_dispatch, unpermute_event=unpermute_event,
                         route_mask=route.route_mask, route_receive_bound=bound,
                         reduction_span=_reduction_span(plan.spec, route.unpermute_mapping))
        elif route.launch_scratch is None:
            self._launch(buffers, plan.forward, events)
        else:
            self._launch(buffers, plan.forward, events, wave_scratch=route.launch_scratch)

    def _prepare_forward_plan(self, route, resources, spec, capacity, rows, retain_backward):
        """Reuse the route-prepared plan or allocate on demand and check the output event."""
        if route.forward_preparation is None:
            options = {}
            if self.checkpoint is not None and getattr(self.checkpoint, "reuse_records", False):
                options["replay_route"] = self.checkpoint.replay
            plan = resources.plan_for_capacity(capacity, rows.device, tokens=route.metadata.plan_tokens,
                                               shared_tilings=self.shared_tilings, retain_backward=retain_backward,
                                               **options)
            # Exact or explicitly bounded Push can size local intermediates below the workspace.
            # Keep the physical plan stride. Backward follows the saved up shape.
            local_bound = getattr(route, "route_operands", ()) and route.metadata.expert_capacity < capacity
            if (route.indexed_dispatch and spec.dispatch_mode == "push"
                    and (spec.route_mode == "exact" or local_bound)
                    and spec.compute_split is None):
                capacity = route.metadata.expert_capacity
            prepared = _prepare_forward_buffers(resources.workspace, plan.spec, capacity, rows,
                                                save_x_columns=plan.forward.host.save_x_columns)
            events = None
        else:
            plan, (prepared, events) = route.forward_preparation
        unpermute_event = 0
        if spec.fuse_token_unpermute:
            unpermute_event = plan.forward.host.combine_event
            if not unpermute_event:
                raise RuntimeError("fuse_token_unpermute requires a forward Combine completion event")
        return plan, prepared, events, unpermute_event

    def _borrow_checkpoint(self, activation, output):
        """Hold the two replay planes only until the matching backward claims the workspace."""
        ticket = self.checkpoint
        if not ticket.replay:
            if hasattr(ticket, "proof"):
                raise RuntimeError("Repeated indexed forward")
            ticket.proof = self.replay_proof = []
            stub = output.new_empty(1)
            return stub.expand_as(activation), stub.expand_as(output)
        if ticket.proof:
            raise RuntimeError("Repeated indexed recompute")
        ticket.proof.extend((activation.data_ptr(), output.data_ptr()))
        self.resources.workspace.pending_replay = ticket.proof
        return activation, output

    def _save_forward_activations(self, retain_backward, spec, hidden, prepared, expert_output, probabilities,
                                   route, metadata, kernel_metadata):
        """Keep the invocation tensors required by the selected backward recomputation."""
        _, _, x_col, x_col_scale = prepared.x
        _, _, a_col, a_col_scale = prepared.activation
        up = prepared.up
        if self.checkpoint is not None:
            x_col, expert_output = self._borrow_checkpoint(x_col[:up.shape[0]], expert_output)
            self.checkpoint = None
        elif (retain_backward and not operands(spec).uses_scales and spec.dispatch_mode == "push"
                and not spec.recompute.permute):
            # The next call can immediately overwrite the symmetric receive buffer.
            x_col = x_col[:up.shape[0]].clone()
        if retain_backward and spec.recompute.permute:
            x_col = hidden
            if not self.replica:
                x_col_scale = hidden.new_empty(0, dtype=torch.uint8)
        if retain_backward and spec.recompute.activation:
            a_col = hidden.new_empty(0, dtype=torch.float8_e4m3fn)
            a_col_scale = hidden.new_empty(0, dtype=torch.uint8)
        saved = ((x_col, x_col_scale, a_col, a_col_scale, up, expert_output, probabilities,
                  route.unpermute_mapping, metadata.group_list, kernel_metadata.dispatch_target_off,
                  kernel_metadata.dispatch_src_off, kernel_metadata.dispatch_payload(),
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
            if spec.reduction_cores:
                saved += (route.reduction_mapping,)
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
        capacity = metadata.expert_capacity if pull else workspace.expert_capacity
        rows = hidden if indexed_push else route.routed_tokens
        source_rows = route.unpermute_mapping.numel() if indexed_dispatch else rows.shape[0]
        plan, prepared, events, unpermute_event = self._prepare_forward_plan(
            route, resources, spec, capacity, rows, retain_backward,
        )
        # Scalar planes must use this invocation's plan stride, including older/dynamic plans.
        spec = plan.spec
        dispatch_buffer = prepared.dispatch
        x_row, x_scale, x_col, x_col_scale = prepared.x
        a_row, a_scale, a_col, a_col_scale = prepared.activation
        up, down = prepared.up, prepared.down
        claim = not pull or spec.fuse_route_metadata
        if claim:
            workspace.claim(stream=route.caller_stream)
        try:
            source_buffer, source_scale = _forward_source(workspace, spec, prepared, rows)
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
                buffers, spec, workspace, probs, route, up.shape[0], device, prepared.origin,
            )
            shared = None
            if shared_weights is not None:
                shared = self._bind_shared_forward(hidden, route, plan, shared_weights, retain_backward)
                if plan.forward.host.row_plan.shared_x_event:
                    shared.update(x_row=source_buffer, x_row_scale=source_scale)
                buffers.extend(shared[name] for name in plan.forward.host.shared_buffer_names)
            if events is None:
                events = workspace.prepare_event_counters(forward=True)
            output = prepared.output
            if unpermute_event:
                output = self._bind_forward_output(buffers, spec, route, hidden, output)
            token_ids, received_probs = self._bind_indexed_dispatch(
                buffers, workspace, spec, route, capacity, device, indexed_push, indexed_dispatch,
                prepared.scratch, retain_backward,
            )
            _bind_source_scales(buffers, spec, route, workspace, hidden, source_scale)
            self._launch_forward(buffers, plan, events, route, unpermute_event, weight1, weight2)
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
                                   indexed_dispatch and retain_backward),
                workspace, routed_up=up if retain_backward else None,
                # Exact routing has already read the live local extent. The communication
                # workspace and the backward plan still use the EP-wide high-water mark.
                routed_up_rows=metadata.expert_capacity if indexed_push and spec.route_mode == "exact" else None,
            )
        finally:
            if claim:
                workspace.release(stream=workspace.lease_stream)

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
        quantize_dy = scaled(spec.backward_dispatch_dtype)
        quantize_x = spec.recompute.permute and scaled(spec.input_replay_dtype)
        pack_scales = (quantize_dy or quantize_x) and spec.ep_size > 1
        if indexed_push:
            dispatch_records = shared_saved.pop()
        elif indexed_dispatch:
            token_ids, received_probs = shared_saved[-2:]
            del shared_saved[-2:]
        # Only RestoreDx uses expert order. Replay, transport and dP still address original slots.
        restore_mapping = shared_saved.pop() if spec.reduction_cores else mapping
        origin = shared_saved.pop() if spec.apply_probs_before_fc2 else None
        capacity = up.shape[0]
        original_hidden = x_col if spec.recompute.permute else None
        if self.replay_proof is None:
            workspace.claim()
        else:
            if self.replay_proof != [x_col.data_ptr(), expert_output.data_ptr()]:
                raise RuntimeError("Missing indexed replay activations")
            workspace.claim(replay=self.replay_proof)
            self.replay_proof.clear()
        try:
            # Return forward-only scratch to the allocator before allocating backward temporaries.
            workspace.shared_forward_scratch = None
            # Fused input replay feeds dW1 inside the main graph. Ordinary Push
            # releases the temporary receive storage in a separate launch.
            x_columns = None if original_hidden is not None else (x_col, x_col_scale)
            if original_hidden is not None and not quantize_x:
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
                    x_columns = _column_buffers(capacity, spec.hidden_size, spec.local_experts, device)
                    self._restore_input(original_hidden, probs, mapping, group_list, capacity, *x_columns,
                                        (dispatch_target, dispatch_source, dispatch_size), plan)
                elif probs.numel():
                    multicore_ops.moe_token_permute_from_mapping_out(
                        original_hidden.reshape(-1, spec.hidden_size).contiguous(), mapping, probs,
                        workspace.routed_buffer[:probs.numel()], probs.new_empty(probs.numel()))
            replay_shared, shared_rows = {}, None
            if shared_weights is not None and spec.recompute.shared == "full":
                replay_shared, shared_rows = _prepare_shared_replay(
                    shared_saved, shared_forward_weight1, spec, plan.backward.host.shared_buffer_names)
            dy = gradient.reshape(-1, spec.hidden_size).contiguous()
            prepared = _prepare_backward_buffers(
                workspace, spec, capacity, dy, x_columns, (a_col, a_col_scale, origin))
            x_col, x_col_scale = prepared.x_columns
            a_col, a_col_scale, origin = prepared.activation
            dy_row, dy_scale, dy_col, dy_col_scale = prepared.dy
            du_row, du_scale, du_col, du_col_scale = prepared.du
            dispatch = dy_row if not operands(spec).uses_scales else (
                dy.new_empty((capacity, spec.hidden_size)) if pull else workspace.expert_buffer)
            partial_dtype = torch.float32 if spec.partial_weight_grad_dtype == "float32" else torch.bfloat16
            direct = weight_grad_destinations if partial_dtype == torch.float32 else ()
            dw1, dw2 = _gradient_destinations(
                weight1, weight2, device, partial_dtype, direct, accumulate_mask)
            source, source_scale, grad_probs = _stage_backward_source(
                workspace, metadata, dy, prepared.source_bytes, expert_output, mapping, probs)
            buffers = [
                dispatch, dispatch_target, source,
                dispatch_source, dispatch_size,
                a_col, dw2, weight2.row_data, prepared.da, up, du_row, weight1.row_data, prepared.dx,
                workspace.routed_buffer, combine_target, combine_source,
                combine_size, x_col, dw1, group_list, dy_row, dy_scale, dy_col, dy_col_scale,
                a_col_scale, weight2.row_scale, du_scale, du_col, du_col_scale, weight1.row_scale, x_col_scale,
                plan.backward.gmm, plan.backward.quant,
            ]
            if is_indexed_joint(spec):
                buffers.extend((workspace.probabilities(spec).planes, probs))
            if spec.apply_probs_before_fc2:
                buffers.extend((workspace.probabilities(spec).planes, origin))
            replay_buffers = ()
            packed_dy = None
            if quantize_x:
                replay_buffers, packed_dy = _mx_replay_buffers(
                    workspace, spec, original_hidden, shared_rows, mapping, dispatch, capacity)
            elif indexed_push:
                # Both replay slots are part of the indexed Push ABI even when dW1 reads saved columns.
                if original_hidden is None:
                    replay_buffers = (dy[:0],) * 2
                else:
                    replay_buffers = (workspace.input_replay_buffer, input_replay_source)
            # Wave declares the replay tasks before shared math. With retained columns
            # the two Push placeholders belong to the tail, after shared math and dX.
            wave_replay = original_hidden is not None and spec.compute_split is not None
            if wave_replay:
                buffers.extend(replay_buffers)
            shared = None
            if shared_weights is not None:
                shared = self._bind_shared_backward(
                    plan, dy, partial_dtype, shared_saved, shared_weights, direct[2:], prepared.shared)
                shared.update(replay_shared)
                buffers.extend(shared[name] for name in plan.backward.host.shared_buffer_names)
            if spec.fuse_backward_epilogue:
                grad_hidden = torch.empty_like(dy)
                buffers.extend((restore_mapping, grad_hidden))
                if partial_dtype == torch.bfloat16:
                    absent = dy.new_empty(0)
                    targets = weight_grad_destinations or ((absent,) * (4 if shared is not None else 2))
                    mask = (torch.tensor(accumulate_mask, dtype=torch.int32, device=device)
                            if weight_grad_destinations else absent)
                    buffers.extend((mask, *targets))
            events = workspace.prepare_event_counters(forward=False)
            if replay_buffers and not wave_replay:
                buffers.extend(replay_buffers)
            if indexed_push:
                push_scratch = prepared.scratch
                if push_scratch is None:
                    shape = _indexed_push_scratch_shape(spec, pack_scales)
                    push_scratch = torch.empty(shape, dtype=torch.uint8, device=device)
                buffers.extend((dispatch_records, push_scratch))
            elif indexed_dispatch:
                # An MX replay already binds the source and mapping. Only BF16
                # replay needs a separate Pull source before the two route tensors.
                if not quantize_x:
                    buffers.append(input_replay_source if original_hidden is not None else source[:0])
                buffers.extend((token_ids, received_probs))
            if quantize_dy:
                if pull and pack_scales:
                    if quantize_x:
                        buffers.append(packed_dy)
                    else:
                        buffers.extend((mapping, workspace.packed_dispatch_scales(spec)))
                buffers.extend((dy, source_scale))
            if spec.indexed_home_experts:
                self._launch_replica(buffers, plan.backward, events, (weight1, weight2), None, 0, mapping)
            else:
                self._launch(buffers, plan.backward, events, direction="backward",
                             indexed_dispatch=indexed_dispatch, reduction_span=_reduction_span(spec, mapping))
            if not spec.fuse_backward_epilogue:
                grad_hidden = multicore_ops.moe_token_permute_grad(
                    workspace.routed_buffer[:metadata.source_rows], mapping,
                    gradient.numel() // spec.hidden_size, spec.top_k,
                )
            if is_indexed_joint(spec):
                buffers.extend((workspace.probabilities(spec).planes, probs))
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
            workspace.release(stream=None if self.replica and pull else workspace.lease_stream)

# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Lower a local dense expert onto the routed math workers."""

from __future__ import annotations

from typing import Any, Sequence, TYPE_CHECKING
import functools
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from hyper_multicore.modules.mega_moe.spec import (
    MegaMoeSpec,
    SharedBackwardStage as Backward,
    SharedForwardStage as Forward,
    expert_event_layout,
)
from hyper_multicore.scheduler import (
    EVENT_INVALID_ID, OpType, OperatorNode, SplitSpec, TaskAiCoreType, TaskDescC, TaskType, TensorSpec,
    event_pair,
)
from hyper_multicore.tasks.bmm_mxfp8 import (
    Mxfp8BmmFillConfig, Mxfp8BmmReduceFillConfig, MxBmmTiling, make_mx_bmm_tiling, mx_bmm_tiling_scope,
)
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_QUANT_TASK, MX_SWIGLU_GRAD_TASK, MX_SWIGLU_TASK, Mxfp8QuantFillConfig, MxQuantAxes,
)
from hyper_multicore.tasks.swiglu_mxfp8 import Mxfp8SwiGLUFillConfig

if TYPE_CHECKING:
    from hyper_multicore.scheduler import RuntimeConfigC, ComputeGraph


@dataclass(frozen=True)
class SharedMatmulTilings:
    """Record the Dense tilings and rows for the shared expert."""
    rows: int
    forward: Mapping[str, MxBmmTiling]
    backward: Mapping[str, MxBmmTiling] | None
    forward_tiles: Mapping[int, Mapping[Forward, MxBmmTiling]] | None = None
    backward_tiles: Mapping[int, Mapping[Backward, MxBmmTiling]] | None = None

    def matmuls_for(self, spec: MegaMoeSpec, forward: bool) -> Mapping[str, MxBmmTiling]:
        """Bind shared FC1 to backward only when the indexed replay graph owns its inputs."""
        if forward:
            return self.forward
        if self.backward is None:
            raise ValueError("Shared backward requires training tilings")
        # MX replay already needs X rows before task queues start. Split stages
        # and Stream-K retain their own joins and scratch lifetime.
        if (spec.dispatch_mode == 'push' and spec.forward_dispatch_dtype == 'mxfp8'
                and spec.input_replay_dtype == 'bf16' and spec.recompute.shared == 'full'
                and spec.shared_stage_endpoints[1] == Backward.DX and spec.compute_split is None
                and not self.backward_tiles and not self.forward[Forward.UP].native_cubes
                and not any(tiling.native_cubes for tiling in self.backward.values())):
            return {**self.backward, Forward.UP: self.forward[Forward.UP]}
        return self.backward

    def plan_key(self) -> tuple:
        """Identify the exact immutable descriptors bound into a shared plan."""
        def _stages(values):
            """Freeze the stage names and descriptors in lowering order."""
            return None if values is None else tuple(values.items())

        def _tiles(values):
            """Include every resolved tile size and its stage map."""
            return None if values is None else tuple((rows, _stages(group)) for rows, group in values.items())

        return (self.rows, _stages(self.forward), _stages(self.backward),
                _tiles(self.forward_tiles), _tiles(self.backward_tiles))


@dataclass(frozen=True)
class SharedRows:
    index: int
    start: int
    count: int


def prepare_shared_tilings(
    spec: MegaMoeSpec, rows: int, device: torch.device, *, with_backward: bool,
) -> SharedMatmulTilings:
    """Resolve the local matmuls before EP route agreement."""
    with mx_bmm_tiling_scope(device, spec.num_cube_cores):
        return _prepare_shared_tilings(spec, rows, device, with_backward=with_backward)


def _prepare_shared_tilings(spec, rows, device, *, with_backward) -> SharedMatmulTilings:
    """Obtain the CANN Dense tilings for the live shared-expert rows."""
    h, width = spec.hidden_size, spec.shared_intermediate_size
    grad_bytes = 4 if spec.partial_weight_grad_dtype == 'float32' else 2

    def stage(name: str, layout: str, m: int, n: int, k: int, output_bytes: int) -> MxBmmTiling:
        """Build one named matmul tiling for this device."""
        try:
            return make_mx_bmm_tiling(layout, m, n, k, output_bytes, spec.num_cube_cores, device=device)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(f"Shared expert {name.value} ({layout}, {(m, n, k)}) on {device}: {error}") from error

    forward = MappingProxyType({
        Forward.UP: stage(Forward.UP, 'NT', rows, 2 * width, h, 2),
        Forward.DOWN: stage(Forward.DOWN, 'NT', rows, h, width, 2),
    })
    backward = MappingProxyType({
        Backward.DW2: stage(Backward.DW2, 'TN', h, width, rows, grad_bytes),
        Backward.DA: stage(Backward.DA, 'NN', rows, width, h, 2),
        Backward.DW1: stage(Backward.DW1, 'TN', 2 * width, h, rows, grad_bytes),
        Backward.DX: stage(Backward.DX, 'NN', rows, h, 2 * width, 2),
    }) if with_backward else None
    split = spec.shared_compute_split
    if split is None or rows <= split or (rows - 1) * max(h, 2 * width) > 0xFFFFFFFF:
        return SharedMatmulTilings(rows, forward, backward)

    tiles = (rows + split - 1) // split
    forward_priority, backward_priority = spec.shared_stage_endpoints
    geometry = spec.num_experts, spec.ep_size, spec.precision, spec.shared_intermediate_size
    capacity, _ = expert_event_layout(*geometry)

    def dense_tiles(dims: dict, events: Any) -> Mapping | None:
        """Cache the tilings for each distinct tile height."""
        tiled_capacity, _ = expert_event_layout(*geometry, shared_events=events + 1)
        if tiled_capacity != capacity:
            return None
        by_count = {}
        for count in {split, rows % split} - {0}:
            try:
                tilings = {name: stage(name, layout, count, n, k, 2) for name, layout, n, k in dims}
            except ValueError:
                return None  # The already resolved whole-matrix tiling still applies.
            if any(tiling.native_cubes for tiling in tilings.values()):
                return None
            by_count[count] = MappingProxyType(tilings)
        return MappingProxyType(by_count)

    forward_tiles = None
    if forward_priority == Forward.DOWN:
        forward_tiles = dense_tiles(((Forward.UP, 'NT', 2 * width, h), (Forward.DOWN, 'NT', h, width)),
                                    4 * tiles + (spec.shared_single_axis and with_backward
                                                 and spec.recompute.shared != "full"))
    backward_tiles = None
    if (backward is not None and backward_priority == Backward.DX
            and not any(tiling.native_cubes for tiling in backward.values())):
        backward_tiles = dense_tiles(((Backward.DA, 'NN', width, h), (Backward.DX, 'NN', h, 2 * width)),
                                     3 * tiles + 5 + (spec.recompute.shared != "none"))
    return SharedMatmulTilings(rows, forward, backward, forward_tiles, backward_tiles)


def shared_quantized_layout(name: str, rows: int, columns: int) -> tuple:
    """Describe the packed row and column buffers for one local group."""
    return (
        (f'{name}_row', (rows, columns), torch.float8_e4m3fn),
        (f'{name}_row_scale', (rows, columns // 64, 2), torch.uint8),
        (f'{name}_col', (rows, columns), torch.float8_e4m3fn),
        (f'{name}_col_scale', ((rows + 63) // 64 + 1, columns, 2), torch.uint8),
    )


def reuse_source_rows(spec: MegaMoeSpec, retain_backward: bool) -> bool:
    """The dual-axis path still owns X when it must save columns for dW1."""
    return spec.forward_dispatch_dtype == "mxfp8" and (
        spec.shared_single_axis or not retain_backward or spec.recompute.shared == "full")


def shared_forward_quantized_layout(spec: MegaMoeSpec, rows: int, retain_backward: bool) -> tuple:
    """Select the shared X and activation axes not provided by Dispatch or recomputation."""
    x = shared_quantized_layout('x', rows, spec.hidden_size)
    activation = shared_quantized_layout('activation', rows, spec.shared_intermediate_size)
    if spec.shared_single_axis:
        if not retain_backward or spec.recompute.shared == "full":
            x = x[:2]
        if not retain_backward or spec.recompute.shared != "none":
            activation = activation[:2]
    if reuse_source_rows(spec, retain_backward):
        x = x[2:] if retain_backward and spec.recompute.shared != "full" else ()
    return x, activation


def _quantized(buffer, name, rows, columns):
    layout = shared_quantized_layout(name, rows, columns)
    return tuple(buffer(key, shape, dtype.itemsize) for key, shape, dtype in layout)


def _column_data(buffer, name, rows, columns):
    layout = shared_quantized_layout(name, rows, columns)[2:]
    return tuple(buffer(key, shape, dtype.itemsize) for key, shape, dtype in layout)


def _weight(buffer, name, out_channels, in_channels, *, forward):
    scale = ((out_channels, in_channels // 64, 2) if forward
             else (out_channels // 64, in_channels, 2))
    return buffer(name, (out_channels, in_channels), 1), buffer(f'{name}_scale', scale, 1)


def _add_forward_stages(spec, rows, retain_backward, buffer, quant, matmul, tiles, *, prioritize_x_col):
    """Add shared expert forward dependencies to the graph."""
    h, width = spec.hidden_size, spec.shared_intermediate_size
    w1 = _weight(buffer, 'w1', 2 * width, h, forward=True)
    w2 = _weight(buffer, 'w2', h, width, forward=True)
    gate_up = buffer('gate_up', (rows, 2 * width))
    x_layout, activation_layout = shared_forward_quantized_layout(spec, rows, retain_backward)
    reuse = reuse_source_rows(spec, retain_backward)
    # BMM reads the local token-major source, never the expert-major receive buffer.
    x = tuple(buffer(name, shape, dtype.itemsize) for name, shape, dtype in
              (shared_quantized_layout('x', rows, h)[:2] if reuse else ()) + x_layout)
    activation = tuple(buffer(name, shape, dtype.itemsize) for name, shape, dtype in activation_layout)
    source = buffer('x', (rows, h)) if not reuse or len(x) == 4 else None
    output = buffer('output', (rows, h))
    x_axes = MxQuantAxes.ROW if spec.shared_single_axis else MxQuantAxes.DUAL
    activation_axes = MxQuantAxes.ROW if len(activation) == 2 else MxQuantAxes.DUAL
    for tile in tiles or (None,):
        quant_x = None
        if not reuse:
            quant_x = quant(Forward.QUANT_X, MX_QUANT_TASK, h, (source,),
                            x[:2] if x_axes == MxQuantAxes.ROW else x, axes=x_axes, tile=tile)
        up = matmul(Forward.UP, x[:2], w1, gate_up, quant_x, tile=tile)
        swiglu = quant(Forward.SWIGLU_QUANT, MX_SWIGLU_TASK, width, (gate_up,), activation, up,
                       axes=activation_axes, tile=tile)
        down = matmul(Forward.DOWN, activation[:2], w2, output, swiglu, tile=tile)
    if spec.shared_single_axis and len(x) == 4:
        # Keep Stream-K's Vector reduction before the saved-X column task.
        after = down if down.op_type == OpType.REDUCE else swiglu
        quant(Forward.QUANT_X, MX_QUANT_TASK, h, (source,), x[2:], after,
              axes=MxQuantAxes.COLUMN, suffix='_col', tail=not prioritize_x_col)


def _add_backward_stages(spec, rows, buffer, quant, matmul, gradients, join_tiles, tiles, *, replay_up):
    """Add shared expert backward dependencies to the graph."""
    h, width = spec.hidden_size, spec.shared_intermediate_size
    grad_bytes = 4 if spec.partial_weight_grad_dtype == 'float32' else 2
    w1 = _weight(buffer, 'w1', 2 * width, h, forward=False)
    w2 = _weight(buffer, 'w2', h, width, forward=False)
    gate_up = buffer('gate_up', (rows, 2 * width))
    dy = _quantized(buffer, 'dy', rows, h)
    du = _quantized(buffer, 'du', rows, 2 * width)
    x_col = _column_data(buffer, 'x', rows, h)
    a_col = _column_data(buffer, 'activation', rows, width)
    source = buffer('dy', (rows, h))
    da = buffer('da', (rows, width))
    dx = buffer('dx', (rows, h))
    dw1 = buffer('dw1', (2 * width, h), grad_bytes)
    dw2 = buffer('dw2', (h, width), grad_bytes)
    up = None
    if replay_up:
        # Rebuild the shared FC1 while routed inputs are arriving. The input
        # column for dW1 and the row for FC1 are produced by the same task.
        x = _quantized(buffer, 'x', rows, h)
        restore_weight = _weight(buffer, 'w1_restore', 2 * width, h, forward=True)
        quant_x = quant(Forward.QUANT_X, MX_QUANT_TASK, h, (buffer('x', (rows, h)),), x)
        up = matmul(Forward.UP, x[:2], restore_weight, gate_up, quant_x)
    quant_dy = quant(Backward.QUANT_DY, MX_QUANT_TASK, h, (source,), dy)
    if spec.recompute.shared != "none":
        axes = MxQuantAxes.COLUMN if spec.shared_single_axis else MxQuantAxes.DUAL
        ready = quant(Backward.RESTORE_ACTIVATION, MX_SWIGLU_TASK, width, (gate_up,), a_col,
                      up if replay_up else quant_dy, axes=axes)
    else:
        ready = quant_dy
    if not tiles:
        if replay_up:
            # dA is independent of the activation. Only dW2 needs both
            # quantized dY and the restored column, and dU needs dA and FC1.
            da_done = matmul(Backward.DA, dy[:2], w2, da, quant_dy)
            matmul(Backward.DW2, dy[2:], a_col, dw2, (ready, quant_dy))
            da_done = (da_done, up)
        else:
            da_done = gradients((Backward.DW2, dy[2:], a_col, dw2), (Backward.DA, dy[:2], w2, da), ready)
        swiglu = quant(Backward.SWIGLU_GRAD_QUANT, MX_SWIGLU_GRAD_TASK, 2 * width, (gate_up, da), du, da_done)
        gradients((Backward.DW1, du[2:], x_col, dw1), (Backward.DX, du[:2], w1, dx), swiglu)
        return

    matmul(Backward.DW2, dy[2:], a_col, dw2, ready)
    grad_tiles, dx_tiles = [], []
    for tile in tiles:
        da_done = matmul(Backward.DA, dy[:2], w2, da, ready, tile=tile)
        grad = quant(Backward.SWIGLU_GRAD_QUANT, MX_SWIGLU_GRAD_TASK, 2 * width, (gate_up, da), du, da_done, tile=tile)
        grad_tiles.append(grad)
        dx_tiles.append(matmul(Backward.DX, du[:2], w1, dx, grad, tile=tile))
    join_tiles('dx', dx_tiles)
    matmul(Backward.DW1, du[2:], x_col, dw1, join_tiles('swiglu_grad_done', grad_tiles))


@dataclass
class _SharedRowFill:
    """Bind one shared-expert row range to a runtime task."""
    provider: Mxfp8QuantFillConfig | Mxfp8BmmFillConfig
    tile: SharedRows

    @property
    def workers(self) -> int:
        """Expose the provider worker count."""
        return self.provider.workers

    def fill(self, cfg: RuntimeConfigC, op: Any, values: Any) -> None:
        """Bind the provider tasks to this row range."""
        begin = values.pre_task_num
        self.provider.fill(cfg, op, values)
        source = op.inputs[0]
        offset = self.tile.start * source.shape[1]
        for task in cfg.all_tasks[begin:values.pre_task_num]:
            task.inputs[0].base_ptr_offset = offset
            # One encodes a whole-matrix task, including a one-row tail separately.
            task.task_split_value = self.tile.count + 1


@dataclass
class _SharedTileJoin:
    """Join shared-expert tile completions into one dependency event."""
    count: int

    def fill(self, cfg: RuntimeConfigC, op: Any, values: Any, stage_events: Any) -> None:
        """Encode the shared-expert tile join in the runtime configuration."""
        event = values.pre_event_num + 1
        for lane, predecessor in enumerate(op.predecessors):
            task = TaskDescC()
            task.task_type = TaskType.TASK_BEGIN_TASK_GRAPH
            task.task_aicore_type = TaskAiCoreType.TASK_AICORE_VECTOR
            task.task_index, task.task_split_num, task.task_split_value = lane, self.count, 1
            task.dependent_event, task.trigger_event = stage_events[predecessor.name], event
            task_id = values.pre_task_num + lane
            cfg.all_tasks[task_id] = task
            cfg.vector_task_indices[values.pre_vector_task_num + lane] = task_id
        cfg.all_event_num_triggers[event] = self.count
        cfg.task_index_num[1] += self.count
        values.pre_task_num += self.count
        values.pre_vector_task_num += self.count
        values.pre_event_num += 1


def _add_shared_ready_gate(graph, spec, forward, head_only, cubes, ops, cube_ops, candidate_ops):
    """Gate the shared tail on routed progress for whole-expert schedules."""
    # Each Wave Cube holds the shared tail until its own routed work has finished.
    join = None
    if spec.compute_split is None:
        join = next((op for op in (cube_ops if head_only else ops) if op.name not in candidate_ops), None)
    if join is not None:
        routed_join = not forward and spec.prioritize_routed
        ready_split = SplitSpec(None, lambda values: cubes if head_only else
                                1 if routed_join else values.single_rank_expert_num)
        ready = OperatorNode('shared_ready', OpType.BARRIER, [], [], [], 1, ready_split, -1, None)
        graph.add_op(ready)
        routed_stage = 'routed_cube_done' if routed_join else ('down' if forward else 'dx')
        graph.add_edge(routed_stage, ready)
        graph.add_edge(ready, join)


def _shared_gradient_stages(matmuls, candidates, compute_split, cube_matmul, reduce_matmul, matmul,
                            weight_grad, input_grad, after):
    """Order shared input and weight gradients around their matrix reduction."""
    dw, dw_lhs, dw_rhs, dw_out = weight_grad
    grad, grad_lhs, grad_rhs, grad_out = input_grad
    overlap = (matmuls[grad].native_cubes and not matmuls[dw].native_cubes
               and (dw in candidates) == (grad in candidates))
    if overlap:
        # dW and reduction both wait for the partials, then run on separate workers.
        partial = cube_matmul(grad, grad_lhs, grad_rhs, grad_out, after)
        cube_matmul(dw, dw_lhs, dw_rhs, dw_out, partial)
        return reduce_matmul(grad, grad_out, partial)
    if (compute_split is not None and grad in candidates and dw in candidates
            and not matmuls[grad].native_cubes and not matmuls[dw].native_cubes):
        # Dense input gradients can run before their independent weight gradients.
        grad_done = matmul(grad, grad_lhs, grad_rhs, grad_out, after)
        matmul(dw, dw_lhs, dw_rhs, dw_out, after)
        return grad_done
    dw_done = matmul(dw, dw_lhs, dw_rhs, dw_out, after)
    return matmul(grad, grad_lhs, grad_rhs, grad_out, dw_done)


def _join_shared_tiles(graph, ops, candidate_ops, name, stages):
    """Publish a ready event only after all tiles complete."""
    fill = _SharedTileJoin(len(stages))
    op = OperatorNode(f'shared_{name}', OpType.BARRIER, [], [], [], 1,
                      SplitSpec(None, lambda _: fill.count), -1, fill)
    for producer in stages:
        graph.add_edge(producer, op)
    ops.append(op)
    candidate_ops.add(op.name)
    return op


def _shared_rows(rows, split):
    """Give the last tile its actual length when the split does not divide the input."""
    return tuple(SharedRows(index, start, min(split, rows - start))
                 for index, start in enumerate(range(0, rows, split)))


def _link_stage(graph, op, after):
    """FC1 replay and the shared gradient may independently feed a stage."""
    if after is None:
        return
    for source in after if isinstance(after, tuple) else (after,):
        graph.add_edge(source, op)


def _protect_routed_weights(forward, spec, endpoint, matmuls):
    protect_routed_weights = (not forward and spec.compute_split is not None and endpoint == Backward.DX
                              and not any(tiling.native_cubes for tiling in matmuls.values()))
    return protect_routed_weights


def add_shared_expert(
    graph: ComputeGraph, spec: MegaMoeSpec, forward: bool, tensors: Any, quant_table: Any, bmms: list,
    quants: list, clamp_bits: int, tilings: SharedMatmulTilings, *, head_only: bool,
) -> tuple:
    """Build local Dense BMM and quantization stages with the selected tail dependency."""
    cubes = spec.num_cube_cores
    matmuls = tilings.matmuls_for(spec, forward)
    endpoint = spec.shared_stage_endpoints[0 if forward else 1]
    stages = tuple(Forward if forward else Backward)
    candidates = set(stages[:stages.index(endpoint) + 1]) if endpoint is not None else set()
    replay_up = not forward and Forward.UP in matmuls
    if replay_up:
        candidates.update((Forward.QUANT_X, Forward.UP))
    protect_routed_weights = _protect_routed_weights(forward, spec, endpoint, matmuls)
    buffers = {}

    def buffer(name: str, shape: tuple, dtype_size: int = 2) -> Any:
        """Create or reuse a named graph buffer."""
        if name in buffers:
            return buffers[name]
        operand = TensorSpec(f'shared_{name}', list(shape), len(tensors) + len(buffers), dtype_size=dtype_size)
        buffers[name] = operand
        return operand

    ops = []
    cube_ops = []
    candidate_ops = set()
    row_tilings = tilings.forward_tiles if forward else tilings.backward_tiles
    tiles = _shared_rows(tilings.rows, spec.shared_compute_split) if row_tilings else ()
    group = buffer('group', (1,), 8)
    bmm = buffer('bmm', (1,), 1)
    scratch_bytes = max(tiling.scratch_bytes for tiling in matmuls.values())
    scratch = buffer('bmm_scratch', (scratch_bytes,), 1) if scratch_bytes else None

    def stage(
        name: str, kind: Any, inputs: Sequence, outputs: Sequence, fill: Any, after: Sequence, *, suffix: str = '',
        tail: bool = False, tile: Any = None,
    ) -> Any:
        """Declare a shared stage and its dependencies."""
        diagnostic_name = None
        if tile is not None:
            fill = _SharedRowFill(fill, tile)
            suffix = f'{suffix}_tile_{tile.index}'
            label = ''.join(word.capitalize() for word in name.value.split('_'))
            diagnostic_name = f'Shared{label}{suffix}'
        op = OperatorNode(f'shared_{name.value}{suffix}', kind, list(inputs), list(outputs),
                          [operand.param_position for operand in (*inputs, *outputs)],
                          1, SplitSpec(None, lambda _: fill.workers), -1, fill, diagnostic_stage_name=diagnostic_name)
        ops.append(op)
        # Let shared dX unblock the output restore while keeping weight gradients in the tail.
        if name in candidates and not tail and (
                not protect_routed_weights or kind != OpType.BMM or name in {Backward.DA, Backward.DX}):
            candidate_ops.add(op.name)
        _link_stage(graph, op, after)
        return op

    def quant(
        name: str, kind: Any, columns: int, inputs: Sequence, outputs: Sequence, after: Sequence = None, *,
        axes: Any = MxQuantAxes.DUAL, suffix: str = '', tail: bool = False, tile: Any = None,
    ) -> Any:
        """Add a quantization stage with the selected axes."""
        fill = (Mxfp8QuantFillConfig(kind, columns, cubes, False, quants, axes=axes) if kind == MX_QUANT_TASK
                else Mxfp8SwiGLUFillConfig(kind, columns, cubes, False, quants, clamp_bits, axes=axes))
        op_type = {MX_QUANT_TASK: OpType.QUANTIZE, MX_SWIGLU_TASK: OpType.SWIGLU_QUANT,
                   MX_SWIGLU_GRAD_TASK: OpType.SWIGLU_GRAD_QUANT}[kind]
        return stage(name, op_type, (*inputs, group, quant_table), outputs, fill, after,
                     suffix=suffix, tail=tail, tile=tile)

    def cube_matmul(name: str, lhs: Any, rhs: Any, out: Any, after: Sequence, *, tile: Any = None) -> Any:
        """Schedule one Cube matmul tile."""
        x, x_scale = lhs
        w, w_scale = rhs
        tiling = matmuls[name] if tile is None else row_tilings[tile.count][name]
        fill = Mxfp8BmmFillConfig(tiling, cubes, x_scale.param_position, w_scale.param_position, bmms)
        if tiling.native_cubes:
            op = stage(name, OpType.BMM, (x, w, bmm, scratch), (out, scratch), fill, after, suffix='_partial')
        else:
            op = stage(name, OpType.BMM, (x, w, bmm), (out,), fill, after, tile=tile)
        cube_ops.append(op)
        return op

    def reduce_matmul(name: str, out: Any, partial: Any) -> Any:
        """Reduce partial matmul results when required."""
        if not matmuls[name].native_cubes:
            return partial
        fill = Mxfp8BmmReduceFillConfig(partial.fill_config)
        return stage(name, OpType.REDUCE, (scratch, bmm), (out,), fill, partial, suffix='_reduce')

    def matmul(name: str, lhs: Any, rhs: Any, out: Any, after: Sequence, *, tile: Any = None) -> Any:
        """Bind a tiled or complete shared matmul."""
        partial = cube_matmul(name, lhs, rhs, out, after, tile=tile)
        return partial if tile is not None else reduce_matmul(name, out, partial)

    # Whole-expert workers read live rows from the group tensor or the BMM tiling.
    # Only tiled tasks encode row geometry in the queues.
    rows = tilings.rows if spec.compute_split is not None else 0
    if forward:
        _add_forward_stages(spec, rows, tilings.backward is not None, buffer, quant, matmul, tiles,
                            prioritize_x_col=endpoint == Forward.DOWN)
    else:
        gradients = functools.partial(_shared_gradient_stages, matmuls, candidates, spec.compute_split,
                            cube_matmul, reduce_matmul, matmul)
        join_tiles = functools.partial(_join_shared_tiles, graph, ops, candidate_ops)
        _add_backward_stages(spec, rows, buffer, quant, matmul, gradients, join_tiles, tiles, replay_up=replay_up)
    _add_shared_ready_gate(graph, spec, forward, head_only, cubes, ops, cube_ops, candidate_ops)
    for op in ops:
        graph.add_op(op)
    return tuple(buffers), candidate_ops, scratch_bytes


def _fill_shared_ready_gate(cfg, values, start, ready_count, routed_events, join_event, head_only):
    """Fill the ready producer tasks and publish their expected credit."""
    # In a head-only queue, each Cube reaches this task after finishing routed work.
    if head_only:
        core = TaskAiCoreType.TASK_AICORE_CUBE
        indices, offset = cfg.cube_task_indices, values.pre_cube_task_num
        dependencies = (EVENT_INVALID_ID,) * ready_count
    else:
        core = TaskAiCoreType.TASK_AICORE_VECTOR
        indices, offset = cfg.vector_task_indices, values.pre_vector_task_num
        dependencies = routed_events
    for lane, dependency in enumerate(dependencies):
        task = TaskDescC()
        task.task_type = TaskType.TASK_BEGIN_TASK_GRAPH
        task.task_aicore_type = core
        task.task_index, task.task_split_num, task.task_split_value = lane, ready_count, 1
        task.dependent_event, task.trigger_event = dependency, join_event
        cfg.all_tasks[start + lane] = task
        indices[offset + lane] = start + lane
    cfg.task_index_num[0 if head_only else 1] += ready_count
    cfg.all_event_num_triggers[join_event] += ready_count


def _shared_task_cursor(values, ready_count, head_only, event_start):
    """Start the local expert after the ready gate on its Cube or Vector queue."""
    return replace(
        values, ep=1, all_expert_num=1, top_k=1, rank_id=0,
        pre_task_num=values.pre_task_num + ready_count,
        pre_cube_task_num=values.pre_cube_task_num + (ready_count if head_only else 0),
        pre_vector_task_num=values.pre_vector_task_num + (0 if head_only else ready_count),
        pre_event_num=event_start,
    )


def _stage_dependency(cfg, op, ready, stage_events):
    """Tile joins encode each producer separately. Other stages accept at most two."""
    events = [stage_events[node.name] for node in op.predecessors if node is not ready]
    if not events:
        return EVENT_INVALID_ID
    if isinstance(op.fill_config, _SharedTileJoin) or len(events) == 1:
        return events[0]
    if len(events) != 2:
        raise ValueError(f"Unsupported shared dependency count for {op.name}")
    return event_pair(cfg, events[0], *events)


def _bind_shared_input_event(shared_x_event, op, dependency, cfg):
    if shared_x_event and op.op_type == OpType.BMM and op.inputs[0].name == 'shared_x_row':
        # Local data readiness must not release a FIFO BMM ahead of the routed join.
        dependency = (shared_x_event if dependency == EVENT_INVALID_ID else
                      event_pair(cfg, shared_x_event, dependency, shared_x_event))
        shared_x_event += 1
    return dependency, shared_x_event


def fill_shared_expert(
    cfg: RuntimeConfigC, values: Any, ops: Sequence, routed_events: Any, event_start: int, *, head_only: bool,
    candidate_ops: Sequence, shared_x_event: int = 0,
) -> tuple:
    """Lower shared compute dependencies and the routed completion join."""
    start = values.pre_task_num
    ready = next((op for op in ops if op.name == 'shared_ready'), None)
    ready_count, join = 0, None
    if ready is not None:
        ready_count = ready.task_num
        join = next(iter(ready.successors), None)
    stages = (op for op in ops if op is not ready)
    local = _shared_task_cursor(values, ready_count, head_only, event_start)
    join_event = event_start
    stage_events = {}
    candidates: set[int] = set()
    for op in stages:
        dependency = _stage_dependency(cfg, op, ready, stage_events)
        if op is join:
            # Share the dependency counter between the local producer and the route join.
            join_event = event_start if dependency == EVENT_INVALID_ID else dependency
            dependency = join_event
        dependency, shared_x_event = _bind_shared_input_event(shared_x_event, op, dependency, cfg)
        # One local expert: the task filler uses the event cursor plus one.
        local.pre_pre_event_num = dependency - 1
        stage_events[op.name] = local.pre_event_num + 1
        task_start = local.pre_task_num
        if isinstance(op.fill_config, _SharedTileJoin):
            op.fill_config.fill(cfg, op, local, stage_events)
        else:
            op.fill_config.fill(cfg, op, local)
        if op.name in candidate_ops:
            candidates.update(range(task_start, local.pre_task_num))

    if ready is not None:
        _fill_shared_ready_gate(cfg, values, start, ready_count, routed_events, join_event, head_only)
    return range(start, local.pre_task_num), local.pre_vector_task_num, candidates, stage_events

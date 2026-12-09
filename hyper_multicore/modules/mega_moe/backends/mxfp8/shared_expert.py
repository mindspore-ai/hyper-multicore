# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Lower a local dense expert onto the routed math workers."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from hyper_multicore.modules.mega_moe.spec import (
    SharedBackwardStage as Backward,
    SharedForwardStage as Forward,
)
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskAiCoreType, TaskDescC, TaskType
from hyper_multicore.scheduler.graph import OperatorNode, OpType, SplitSpec, TensorSpec
from hyper_multicore.tasks.bmm_mxfp8 import (
    Mxfp8BmmFillConfig, Mxfp8BmmReduceFillConfig, MxBmmTiling, make_mx_bmm_tiling,
)
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_QUANT_TASK, MX_SWIGLU_GRAD_TASK, MX_SWIGLU_TASK, Mxfp8QuantFillConfig, MxQuantAxes,
)
from hyper_multicore.tasks.swiglu_mxfp8 import Mxfp8SwiGLUFillConfig


@dataclass(frozen=True)
class SharedMatmulTilings:
    rows: int
    forward: Mapping[str, MxBmmTiling]
    backward: Mapping[str, MxBmmTiling] | None


def prepare_shared_tilings(spec, rows, device, *, with_backward) -> SharedMatmulTilings:
    """Resolve the local matmuls before EP route agreement."""
    h, width = spec.hidden_size, spec.shared_intermediate_size
    grad_bytes = 4 if spec.partial_weight_grad_dtype == 'float32' else 2

    def stage(name, layout, m, n, k, output_bytes):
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
    return SharedMatmulTilings(rows, forward, backward)


def shared_quantized_layout(name, rows, columns):
    """Describe the packed row and column buffers for one local group."""
    return (
        (f'{name}_row', (rows, columns), torch.float8_e4m3fn),
        (f'{name}_row_scale', (rows, columns // 64, 2), torch.uint8),
        (f'{name}_col', (rows, columns), torch.float8_e4m3fn),
        (f'{name}_col_scale', ((rows + 63) // 64 + 1, columns, 2), torch.uint8),
    )


def shared_forward_quantized_layout(spec, rows, retain_backward):
    x = shared_quantized_layout('x', rows, spec.hidden_size)
    activation = shared_quantized_layout('activation', rows, spec.shared_intermediate_size)
    if spec.shared_single_axis:
        if not retain_backward or spec.recompute.shared_full:
            x = x[:2]
        if not retain_backward or spec.recompute.shared_activation:
            activation = activation[:2]
    return x, activation


def _quantized(buffer, name, rows, columns):
    return tuple(buffer(key, shape, dtype.itemsize) for key, shape, dtype in shared_quantized_layout(name, rows, columns))


def _column_data(buffer, name, rows, columns):
    layout = shared_quantized_layout(name, rows, columns)[2:]
    return tuple(buffer(key, shape, dtype.itemsize) for key, shape, dtype in layout)


def _weight(buffer, name, out_channels, in_channels, *, forward):
    scale = ((out_channels, in_channels // 64, 2) if forward
             else (out_channels // 64, in_channels, 2))
    return buffer(name, (out_channels, in_channels), 1), buffer(f'{name}_scale', scale, 1)


def _add_forward_stages(spec, rows, retain_backward, buffer, quant, matmul, *, prioritize_x_col):
    h, width = spec.hidden_size, spec.shared_intermediate_size
    w1 = _weight(buffer, 'w1', 2 * width, h, forward=True)
    w2 = _weight(buffer, 'w2', h, width, forward=True)
    gate_up = buffer('gate_up', (rows, 2 * width))
    x_layout, activation_layout = shared_forward_quantized_layout(spec, rows, retain_backward)
    x = tuple(buffer(name, shape, dtype.itemsize) for name, shape, dtype in x_layout)
    activation = tuple(buffer(name, shape, dtype.itemsize) for name, shape, dtype in activation_layout)
    source = buffer('x', (rows, h))
    output = buffer('output', (rows, h))
    x_axes = MxQuantAxes.ROW if spec.shared_single_axis else MxQuantAxes.DUAL
    quant_x = quant(Forward.QUANT_X, MX_QUANT_TASK, h, (source,),
                    x[:2] if x_axes == MxQuantAxes.ROW else x, axes=x_axes)
    up = matmul(Forward.UP, x[:2], w1, gate_up, quant_x)
    activation_axes = MxQuantAxes.ROW if len(activation) == 2 else MxQuantAxes.DUAL
    swiglu = quant(Forward.SWIGLU_QUANT, MX_SWIGLU_TASK, width, (gate_up,), activation, up, axes=activation_axes)
    down = matmul(Forward.DOWN, activation[:2], w2, output, swiglu)
    if spec.shared_single_axis and len(x) == 4:
        # Keep Stream-K's Vector reduction before the saved-X column task.
        after = down if down.op_type == OpType.REDUCE else swiglu
        quant(Forward.QUANT_X, MX_QUANT_TASK, h, (source,), x[2:], after,
              axes=MxQuantAxes.COLUMN, suffix='_col', tail=not prioritize_x_col)


def _add_backward_stages(spec, rows, buffer, quant, gradients):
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
    quant_dy = quant(Backward.QUANT_DY, MX_QUANT_TASK, h, (source,), dy)
    if spec.recompute.shared_activation:
        axes = MxQuantAxes.COLUMN if spec.shared_single_axis else MxQuantAxes.DUAL
        quant_dy = quant(Backward.RESTORE_ACTIVATION, MX_SWIGLU_TASK, width, (gate_up,), a_col, quant_dy, axes=axes)
    da_done = gradients((Backward.DW2, dy[2:], a_col, dw2), (Backward.DA, dy[:2], w2, da), quant_dy)
    swiglu = quant(Backward.SWIGLU_GRAD_QUANT, MX_SWIGLU_GRAD_TASK, 2 * width, (gate_up, da), du, da_done)
    gradients((Backward.DW1, du[2:], x_col, dw1), (Backward.DX, du[:2], w1, dx), swiglu)


def add_shared_expert(graph, spec, forward, tensors, quant_table, bmms, quants, clamp_bits, tilings, *, head_only):
    """Build local Dense BMM and quantization stages with the selected tail dependency."""
    cubes = spec.num_cube_cores
    matmuls = tilings.forward if forward else tilings.backward
    endpoint = spec.shared_stage_endpoints[0 if forward else 1]
    stages = tuple(Forward if forward else Backward)
    candidates = set(stages[:stages.index(endpoint) + 1]) if endpoint is not None else set()
    buffers = {}

    def buffer(name, shape, dtype_size=2):
        if name in buffers:
            return buffers[name]
        operand = TensorSpec(f'shared_{name}', list(shape), len(tensors) + len(buffers), dtype_size=dtype_size)
        buffers[name] = operand
        return operand

    ops = []
    cube_ops = []
    candidate_ops = set()
    group = buffer('group', (1,), 8)
    bmm = buffer('bmm', (1,), 1)
    scratch_bytes = max(tiling.scratch_bytes for tiling in matmuls.values())
    scratch = buffer('bmm_scratch', (scratch_bytes,), 1) if scratch_bytes else None

    def stage(name, kind, inputs, outputs, fill, after, *, suffix='', tail=False):
        op = OperatorNode(f'shared_{name.value}{suffix}', kind, list(inputs), list(outputs),
                          [operand.param_position for operand in (*inputs, *outputs)],
                          1, SplitSpec(None, lambda _: fill.workers), -1, fill)
        ops.append(op)
        if name in candidates and not tail:
            candidate_ops.add(op.name)
        if after is not None:
            graph.add_edge(after, op)
        return op

    def quant(name, kind, columns, inputs, outputs, after=None, *, axes=MxQuantAxes.DUAL, suffix='', tail=False):
        fill = (Mxfp8QuantFillConfig(kind, columns, cubes, False, quants, axes=axes) if kind == MX_QUANT_TASK
                else Mxfp8SwiGLUFillConfig(kind, columns, cubes, False, quants, clamp_bits, axes=axes))
        op_type = {MX_QUANT_TASK: OpType.QUANTIZE, MX_SWIGLU_TASK: OpType.SWIGLU_QUANT,
                   MX_SWIGLU_GRAD_TASK: OpType.SWIGLU_GRAD_QUANT}[kind]
        return stage(name, op_type, (*inputs, group, quant_table), outputs, fill, after, suffix=suffix, tail=tail)

    def cube_matmul(name, lhs, rhs, out, after):
        x, x_scale = lhs
        w, w_scale = rhs
        tiling = matmuls[name]
        fill = Mxfp8BmmFillConfig(tiling, cubes, x_scale.param_position, w_scale.param_position, bmms)
        if tiling.native_cubes:
            op = stage(name, OpType.BMM, (x, w, bmm, scratch), (out, scratch), fill, after, suffix='_partial')
        else:
            op = stage(name, OpType.BMM, (x, w, bmm), (out,), fill, after)
        cube_ops.append(op)
        return op

    def reduce_matmul(name, out, partial):
        if not matmuls[name].native_cubes:
            return partial
        fill = Mxfp8BmmReduceFillConfig(partial.fill_config)
        return stage(name, OpType.REDUCE, (scratch, bmm), (out,), fill, partial, suffix='_reduce')

    def matmul(name, lhs, rhs, out, after):
        return reduce_matmul(name, out, cube_matmul(name, lhs, rhs, out, after))

    def gradients(weight_grad, input_grad, after):
        dw, dw_lhs, dw_rhs, dw_out = weight_grad
        grad, grad_lhs, grad_rhs, grad_out = input_grad
        overlap = (matmuls[grad].native_cubes and not matmuls[dw].native_cubes
                   and (dw in candidates) == (grad in candidates))
        if overlap:
            # dW and reduction both wait for the partials, then run on separate workers.
            partial = cube_matmul(grad, grad_lhs, grad_rhs, grad_out, after)
            cube_matmul(dw, dw_lhs, dw_rhs, dw_out, partial)
            return reduce_matmul(grad, grad_out, partial)
        dw_done = matmul(dw, dw_lhs, dw_rhs, dw_out, after)
        return matmul(grad, grad_lhs, grad_rhs, grad_out, dw_done)

    if forward:
        _add_forward_stages(spec, tilings.rows, tilings.backward is not None, buffer, quant, matmul,
                            prioritize_x_col=endpoint == Forward.DOWN)
    else:
        _add_backward_stages(spec, tilings.rows, buffer, quant, gradients)
    # Head-only queues already put tail Vector stages behind their routed work.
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
    for op in ops:
        graph.add_op(op)
    return tuple(buffers), candidate_ops, scratch_bytes


def fill_shared_expert(cfg, values, ops, routed_events, event_start, *, head_only, candidate_ops):
    """Lower shared compute dependencies and the routed completion join."""
    start = values.pre_task_num
    ready = next((op for op in ops if op.op_type == OpType.BARRIER), None)
    ready_count = ready.task_num if ready is not None else 0
    stages = (op for op in ops if op is not ready)
    first_quant = start + ready_count
    local = replace(
        values, ep=1, all_expert_num=1, top_k=1, rank_id=0,
        pre_task_num=first_quant,
        pre_cube_task_num=values.pre_cube_task_num + (ready_count if head_only else 0),
        pre_vector_task_num=values.pre_vector_task_num + (0 if head_only else ready_count),
        pre_event_num=event_start,
    )
    join = next(iter(ready.successors), None) if ready is not None else None
    join_event = event_start
    stage_events = {}
    candidates: set[int] = set()
    for op in stages:
        predecessor = next((node for node in op.predecessors if node is not ready), None)
        dependency = stage_events[predecessor.name] if predecessor is not None else EVENT_INVALID_ID
        if op is join:
            # Share the dependency counter between the local producer and the route join.
            join_event = event_start if dependency == EVENT_INVALID_ID else dependency
            dependency = join_event
        # One local expert: the task filler uses the event cursor plus one.
        local.pre_pre_event_num = dependency - 1
        stage_events[op.name] = local.pre_event_num + 1
        task_start = local.pre_task_num
        op.fill_config.fill(cfg, op, local)
        if op.name in candidate_ops:
            candidates.update(range(task_start, local.pre_task_num))

    if ready is None:
        return range(start, local.pre_task_num), local.pre_vector_task_num, candidates, stage_events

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
    return range(start, local.pre_task_num), local.pre_vector_task_num, candidates, stage_events

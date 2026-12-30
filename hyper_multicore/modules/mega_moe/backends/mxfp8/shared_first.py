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
"""Consume the indexed Push dY rows directly in shared dA, retaining dW2 column replay."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from struct import unpack_from
from typing import TYPE_CHECKING

from hyper_multicore.modules.mega_moe.spec import SharedBackwardStage as Stage
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType, event_pair
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantAxes, MxQuantDescriptor
from .vector_schedule import _worker_layout, task_ranges

if TYPE_CHECKING:
    from hyper_multicore.scheduler.config import RuntimeConfigC
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime
    from .shared_expert import SharedMatmulTilings


# This projection needs independent dA and dX. The partial and tiled Dense
# schedules have their own scratch joins and keep their original dependencies.
_PARENTS = {
    Stage.QUANT_DY: None, Stage.DA: Stage.QUANT_DY, Stage.SWIGLU_GRAD_QUANT: Stage.DA,
    Stage.RESTORE_ACTIVATION: Stage.QUANT_DY, Stage.DW2: Stage.RESTORE_ACTIVATION,
    Stage.DX: Stage.SWIGLU_GRAD_QUANT, Stage.DW1: Stage.SWIGLU_GRAD_QUANT,
}
_VECTOR = {
    Stage.QUANT_DY: (TaskType.TASK_MX_QUANT, MxQuantAxes.DUAL),
    Stage.SWIGLU_GRAD_QUANT: (TaskType.TASK_MX_SWIGLU_GRAD_QUANT, MxQuantAxes.DUAL),
    Stage.RESTORE_ACTIVATION: (TaskType.TASK_MX_SWIGLU_QUANT, MxQuantAxes.COLUMN),
}
_SOURCE_ROWS = {'dy_row': 'dispatch_dy_row', 'dy_row_scale': 'dispatch_dy_row_scale'}


def _dense_shapes(spec, tilings):
    rows, h, width = tilings.rows, spec.hidden_size, spec.shared_intermediate_size
    shapes = {Stage.DA: (rows, width, h), Stage.DX: (rows, h, 2 * width),
              Stage.DW1: (2 * width, h, rows), Stage.DW2: (h, width, rows)}
    return shapes.keys() == tilings.backward.keys() and all(
        not value.native_cubes and len(value.data) >= 12 and unpack_from('<3I', value.data) == shapes[stage]
        for stage, value in tilings.backward.items())


def shared_first_enabled(spec: MegaMoeSpec, tilings: SharedMatmulTilings | None) -> bool:
    """Keep static slices out of templates reused for short or tiled inputs."""
    if not (tilings and tilings.backward and not tilings.backward_tiles and tilings.rows == spec.local_num_tokens):
        return False
    if not (spec.shared_single_axis and spec.recompute.shared == 'activation' and spec.shared_intermediate_size
            and spec.compute_split is None and spec.shared_stage_endpoints[1] == Stage.DX):
        return False
    if not (spec.indexed_home_experts and spec.dispatch_mode == 'push' and spec.backward_dispatch_dtype == 'mxfp8'):
        return False
    block = MxQuantDescriptor(spec.hidden_size, 0).block_rows
    # TaskDesc stores the input offset in elements, including both halves of gate/up.
    return (tilings.rows > (spec.num_cube_cores - 1) * block
            and tilings.rows * max(spec.hidden_size, 2 * spec.shared_intermediate_size) < 2**32
            and _dense_shapes(spec, tilings))


def _events(cfg, groups, cores):
    """Require the existing unsplit producer chain and a free pair slot."""
    events = {}
    for stage, parent in _PARENTS.items():
        group = groups[stage]
        if len(group) != cores:
            return None
        done = cfg.all_tasks[group.start].trigger_event
        wait = events[parent] if parent else EVENT_INVALID_ID
        if not 0 < done < cfg.event_capacity or done in events.values():
            return None
        tasks = cfg.all_tasks[group.start:group.stop]
        if any((task.dependent_event, task.trigger_event) != (wait, done) for task in tasks):
            return None
        events[stage] = done
    pair = cfg.all_events[events[Stage.RESTORE_ACTIVATION]]
    return None if pair.first_event or pair.second_event else events


def _starts_with(queue, stages):
    """The shared dY and gradient producers must precede the new activation wait."""
    order = [stages[tid] for tid in queue if tid in stages]
    return order == sorted(order) and all(tid in stages for tid in queue[:len(order)])


def _shared_lanes(view, groups, events, source, cores):
    """Prove progress even with lookahead disabled, in every published queue view."""
    if view.all_event_num_triggers[source] != cores - 1:
        return None
    if any(view.all_event_num_triggers[event] != cores for event in events.values()):
        return None
    cubes, vectors, candidates, fifo = _worker_layout(view, cores)
    for queues, stages in ((cubes, (Stage.DA, Stage.DX)), (vectors, _VECTOR)):
        order = {tid: pos for pos, stage in enumerate(stages) for tid in groups[stage]}
        if not (candidates | fifo).isdisjoint(order) or not all(_starts_with(q, order) for q in queues):
            return None
        if sorted(t for q in queues for t in q if t in order) != sorted(order):
            return None
    return vectors


def _slices(vectors, group, rows, block):
    """Distribute whole scale blocks by lane, then by task. Only the final block may be short."""
    lanes = [tasks for q in vectors if (tasks := [tid for tid in q if tid in group])]
    blocks = (rows + block - 1) // block
    remaining, lo = len(group), 0
    for lane, tasks in enumerate(lanes, 1):
        remaining -= len(tasks)
        # Reserve one block per task even when a lane owns multiple descriptors.
        hi = min(blocks - remaining, max(lo + len(tasks), lane * blocks // len(lanes)))
        for part, tid in enumerate(tasks):
            first = lo + (hi - lo) * part // len(tasks)
            end = lo + (hi - lo) * (part + 1) // len(tasks)
            yield tid, first * block, min(rows, end * block) - first * block
        lo = hi


def _descriptors(host, groups, vectors, spec):
    """Check the typed inputs before replacing only their per-worker partition."""
    table = bytearray(host.quant_descriptors)
    cuts = {}
    for stage, (kind, axes) in _VECTOR.items():
        op = host.graph.get_op(f'shared_{stage.value}')
        fill = op.fill_config
        group = groups[stage]
        width = op.inputs[0].shape[1]
        record = MxQuantDescriptor(fill.columns, 0, 0, len(group), kind, clamp_limit_bits=fill.clamp_limit_bits)
        fp32 = spec.activation_parameters.fp32 and kind != TaskType.TASK_MX_QUANT
        single = replace(record, worker_count=1).serialize(fp32_swiglu=fp32)
        for tid, start, rows in _slices(vectors, group, spec.local_num_tokens, record.block_rows):
            task = host.config.all_tasks[tid]
            offset = task.extra_value_0 * len(single)
            pos = slice(offset, offset + len(single))
            if (task.task_type != kind or task.extra_value_1 != axes or task.inputs[0].base_ptr_offset
                    or task.task_split_value != 1 or table[pos] != replace(
                        record, worker_index=tid - group.start).serialize(fp32_swiglu=fp32)):
                return None
            table[pos] = single
            cuts[tid] = start * width, rows
    return bytes(table), cuts


def _column_graph(original):
    """Drop only dY row production. The two Dense input ports now alias Dispatch."""
    # The graph copy owns its edges, but shares the large read-only tiling and routed record tables.
    graph = deepcopy(original, {id(op.fill_config): op.fill_config for op in original.topological_sort()})
    dy = graph.get_op(f'shared_{Stage.QUANT_DY.value}')
    da = graph.get_op(f'shared_{Stage.DA.value}')
    if not (len(dy.outputs) == 4 and da.inputs[0].param_position == dy.outputs[0].param_position
            and da.fill_config.x_scale == dy.outputs[1].param_position and da.predecessors == [dy]):
        return None
    dy.outputs = dy.outputs[2:]
    dy.param_positions = [p.param_position for p in dy.inputs + dy.outputs]
    dy.fill_config = replace(dy.fill_config, axes=MxQuantAxes.COLUMN)
    dy.successors.remove(da)
    da.predecessors.clear()
    return graph


def _install(cfg, groups, events, source, cuts):
    """Reserve the original activation trigger's pair for dY columns and completed dU."""
    for tid, (offset, rows) in cuts.items():
        task = cfg.all_tasks[tid]
        task.inputs[0].base_ptr_offset = offset
        task.task_split_value = rows + 1
    for tid in groups[Stage.QUANT_DY]:
        task = cfg.all_tasks[tid]
        task.num_outputs = 2
        task.outputs[0], task.outputs[1] = task.outputs[2], task.outputs[3]
        task.extra_value_1 = MxQuantAxes.COLUMN
    both = event_pair(cfg, events[Stage.RESTORE_ACTIVATION], events[Stage.QUANT_DY], events[Stage.SWIGLU_GRAD_QUANT])
    for tid in groups[Stage.RESTORE_ACTIVATION]:
        cfg.all_tasks[tid].dependent_event = both
    for tid in groups[Stage.DA]:
        cfg.all_tasks[tid].dependent_event = source
    cfg.schedule_info = dict(cfg.schedule_info, mx_shared_first=True)


def apply_shared_first(host: MXFP8Runtime, spec: MegaMoeSpec, views: tuple[RuntimeConfigC, ...]) -> MXFP8Runtime:
    """Lower the shared stages on the fresh full config before publishing any templates."""
    cfg, source, cores = host.config, host.source_quant_event, spec.num_cube_cores
    if not (0 < source < cfg.event_capacity and spec.ep_size > 1 and cores > 1 and not host.row_plan.shared_x_event):
        return host
    ranges = task_ranges(host.graph)
    groups = {s: ranges.get(f'shared_{s.value}', ()) for s in _PARENTS}
    events = _events(cfg, groups, cores)
    if not events or source in events.values():
        return host
    for view in (*views, cfg):
        vectors = _shared_lanes(view, groups, events, source, cores)
        if vectors is None:
            return host
    update = _descriptors(host, groups, vectors, spec)
    graph = _column_graph(host.graph)
    if update is None or graph is None:
        return host
    table, cuts = update
    _install(cfg, groups, events, source, cuts)
    names = tuple(_SOURCE_ROWS.get(key, key) for key in host.shared_buffer_names)
    return replace(host, graph=graph, quant_descriptors=table, shared_buffer_names=names)

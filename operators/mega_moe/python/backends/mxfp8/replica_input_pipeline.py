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
"""Replay the original routed X on the replica backward Push queues."""
from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import replace

from hyper_multicore.scheduler import TaskDescC
from hyper_multicore.scheduler import OpType
from hyper_multicore.tasks.alltoall import AllToAllType
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_QUANT_TASK, MxQuantAxes, MxQuantDescriptor, Mxfp8QuantFillConfig, serialize_mx_quant_descriptors,
)
from ...task_options import MegaMoeTransportPayload
from .graph import _add_compute, _add_transfer, _buffer_specs
from .input_pipeline import (
    copy_backward_graph, extend_backward_config, install_replay_queues, join_input_columns, replay_event_base,
)
from .vector_schedule import _worker_layout, task_ranges

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
    from .graph import MXFP8Runtime


def _extend_graph(backward, spec, workers):
    """Add dispatch and column quantization of replayed inputs before dW1."""
    graph = copy_backward_graph(backward.graph)
    specs = _buffer_specs(spec, False, replica=True)
    receive = backward.buffer_count
    specs[receive] = replace(specs[0], param_position=receive, name='replay_receive')
    specs[receive + 1] = replace(specs[2], param_position=receive + 1, name='replay_source')
    _add_transfer(graph, specs, 'restore_input_dispatch', [1, receive + 1, 3, 4], receive,
                  spec.dispatch_split, AllToAllType.DISPATCH)
    fill = Mxfp8QuantFillConfig(MX_QUANT_TASK, spec.hidden_size, workers, True, [], axes=MxQuantAxes.COLUMN)
    _add_compute(graph, 'restore_input_quant', specs, [receive, 19, 32], [17, 30], fill, workers, OpType.QUANTIZE)
    graph.get_op('restore_input_dispatch').task_num = graph.get_op('dispatch').task_num
    graph.get_op('restore_input_quant').task_num = workers * spec.local_experts
    graph.add_edge('restore_input_dispatch', 'restore_input_quant')
    graph.add_edge('restore_input_quant', 'dw1')
    return graph


def _replay_tasks(backward, spec, cfg, ranges, workers):
    """Build replay tasks for each original dispatch stripe and local expert."""
    local = spec.local_experts
    bands = backward.config.schedule_info.get('mx_guest_bands', False)
    # The first four banks and a guest tail credit belong to the dY/dU/dX waves.
    base = replay_event_base(spec) + (4 * local + 1 if bands else 0)
    if any(cfg.all_event_num_triggers[base:base + 2 * local]):
        raise ValueError("Replica replay events overlap existing dependencies")
    quant_events = join_input_columns(cfg, spec, ranges, base + local, workers)
    for src, dst in zip(ranges['dispatch'], ranges['restore_input_dispatch']):
        task = TaskDescC.from_buffer_copy(cfg.all_tasks[src])
        # Preserve both guest offsets. Home has one contiguous span, irrespective of
        # the dY prefix. X carries neither a scalar payload nor a second home credit.
        task.inputs[1].input_position = backward.buffer_count + 1
        task.outputs[0].input_position = backward.buffer_count
        task.num_outputs = 1
        task.extra_value_0 = 0
        task.extra_value_1 &= ~MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES
        fragments = task.task_split_num // spec.num_experts
        task.trigger_event = base + task.task_index // fragments % local
        cfg.all_event_num_triggers[task.trigger_event] += 1
        cfg.all_tasks[dst] = task

    records = []
    for src, dst in zip(ranges['quant_dy'], ranges['restore_input_quant']):
        task = TaskDescC.from_buffer_copy(cfg.all_tasks[src])
        expert, lane = divmod(task.task_index, workers)
        task.inputs[0].input_position = backward.buffer_count
        task.num_outputs = 2
        task.outputs[0], task.outputs[1] = task.outputs[2], task.outputs[3]
        task.outputs[0].input_position, task.outputs[1].input_position = 17, 30
        task.dependent_event, task.trigger_event = base + expert, quant_events[expert]
        # Auxiliary operands use the ordinary MX worker. Quantize a single full
        # expert after all fragments, preserving the grouped scale pack at the seam.
        task.extra_value_0 = len(backward.quant_descriptors) // 64 + len(records)
        task.extra_value_1 = MxQuantAxes.COLUMN
        records.append(MxQuantDescriptor(spec.hidden_size, expert, lane, workers))
        cfg.all_tasks[dst] = task
    return serialize_mx_quant_descriptors(records)


def _advance_home_dx(cubes, before, cores, home):
    """Run both home dX waves while X columns arrive. Guests release their TN first."""
    dw1 = before['dw1'][:home * cores]
    for lane, queue in enumerate(cubes):
        for i in reversed(range(len(queue))):
            tid = queue[i]
            if tid in dw1:
                slot = (tid - dw1.start) // cores
                first = before['dx'].start + 2 * slot * cores + lane
                if queue[i + 1:i + 3] != [first, first + cores]:
                    raise ValueError("Replica replay requires both dX waves after the matching dW1")
                queue[i:i + 3] = [first, first + cores, tid]


def _place_replay_vectors(vectors, ranges, before, old, workers, ids):
    """Place replay work on vector queues relative to the existing tasks."""
    for queue in vectors:
        # Index the physical transfer, since both guest halves have the same
        # logical task_index. Preserve the peer owner and the dY prefix.
        puts = [ranges['restore_input_dispatch'].start + tid - before['dispatch'].start
                for tid in queue if tid in before['dispatch']]
        # The same math lane may produce multiple dU pieces for one slot.
        # Release all of them before waiting for the full X column.
        last, columns = {}, {}
        for tid in queue:
            if tid in before['swiglu_grad_quant']:
                index = old.all_tasks[tid].task_index
                expert = index // workers
                last[expert] = tid
                columns.setdefault(expert, []).append(ranges['restore_input_quant'].start + index)
        after = {tid: columns[expert] for expert, tid in last.items()}
        queue[:] = [task for tid in queue for task in (ids[tid], *after.get(tid, ()))]
        queue[len(puts):len(puts)] = puts


def _place_replay(cfg, backward, spec, before, ranges, ids, workers):
    """Insert replay work into queues while preserving input dependencies."""
    old = backward.config
    cores = spec.num_cube_cores
    cubes, vectors, candidates, fifo = _worker_layout(old, cores)
    if old.schedule_info.get('mx_guest_bands') and old.schedule_info['mx_dx_from_activation']:
        home, _ = backward.graph.get_op('dw1').fill_config.guest_output
        _advance_home_dx(cubes, before, cores, home)
    cubes = [[ids[i] for i in queue] for queue in cubes]
    _place_replay_vectors(vectors, ranges, before, old, workers, ids)
    cfg = install_replay_queues(
        cfg, old, spec, cubes, vectors, [q.ready_depth for q in old.worker_queues[cores:]],
        {ids[i] for i in candidates}, old.worker_candidate_depths, {ids[i] for i in fifo})
    for new, previous in zip(cfg.worker_queues, old.worker_queues):
        new.wait_mode, new.poll_interval_us = previous.wait_mode, previous.poll_interval_us
    return cfg


def fuse_replica_input_replay(backward: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Replay X during dY and activation work without moving the FP32 TN return fences."""
    old = backward.config
    before = task_ranges(backward.graph)
    workers = len(before['quant_dy']) // spec.local_experts
    graph = _extend_graph(backward, spec, workers)
    ranges = task_ranges(graph)
    cfg, ids = extend_backward_config(old, spec, before, ranges)
    records = _replay_tasks(backward, spec, cfg, ranges, workers)
    cfg = _place_replay(cfg, backward, spec, before, ranges, ids, workers)
    stages = {name: (ids[start], count) for name, (start, count) in old.schedule_info['stages'].items()}
    cfg.schedule_info = {**old.schedule_info, 'stages': stages, 'input_replay': 'restore_x_during_backward'}
    return replace(backward, graph=graph, config=cfg, buffer_count=backward.buffer_count + 2, replica_replay=True,
                   quant_descriptors=backward.quant_descriptors + records)

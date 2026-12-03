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
"""Join input replay with backward at dW1 without serializing earlier Cube work."""
from collections import Counter
from copy import copy
from dataclasses import replace

from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN, TaskDescC, TaskType
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues, SPLIT_QUEUE_LAYOUT
from ...transport import validate_transport_owners
from ...spec import MegaMoeSpec
from .graph import MXFP8Runtime
from .recompute import build_input_recompute_runtime


def _ranges(graph):
    offset, result = 0, {}
    for op in graph.topological_sort():
        result[op.name] = range(offset, offset + op.task_num)
        offset += op.task_num
    return result


def fuse_input_replay(backward: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Reuse existing tasks, one launch handshake, and explicit dy-read/dX joins.

    Input replay uses the Combine destination as a source. Each source/expert
    region has exactly one reader: its owning expert rank. That expert must
    finish replay quantization before returning dX into the same region.
    The BF16 dy receive buffer is reused only after its dual-axis quantization.
    dA and dX remain independent of replay. Preserve the routed-dX join that
    defers weight gradients until the Combine producers have completed.
    """
    replay = build_input_recompute_runtime(spec)
    old, restore = backward.config, replay.config
    source_port, dispatch_port = 13, 0  # Existing routed/Combine destination and dY receive ports.
    ports = {0: dispatch_port, 1: 1, 2: source_port, 3: 3, 4: 4,
             6: 19, 18: 17, 19: 30, 26: 32}
    names = {'dispatch': 'restore_input_dispatch', 'quant_x': 'restore_input_quant'}
    graph = ComputeGraph(prefer_insertion_order=True)
    for op in backward.graph.topological_sort():
        node = copy(op)
        node.predecessors, node.successors = [], []
        graph.add_op(node)
    for op in backward.graph.topological_sort():
        for successor in op.successors:
            graph.add_edge(op.name, successor.name)
    for op in replay.graph.topological_sort():
        node = copy(op)
        node.name = names[op.name]
        node.predecessors, node.successors = [], []
        def _remap(operand):
            mapped = copy(operand)
            mapped.param_position = ports[operand.param_position]
            mapped.name = 'input_replay_' + operand.name
            return mapped
        node.inputs, node.outputs = list(map(_remap, op.inputs)), list(map(_remap, op.outputs))
        node.param_positions = [operand.param_position for operand in (*node.inputs, *node.outputs)]
        graph.add_op(node)
    graph.add_edge('quant_dy', 'restore_input_dispatch')
    graph.add_edge('restore_input_dispatch', 'restore_input_quant')
    graph.add_edge('restore_input_quant', 'dw1')
    graph.add_edge('restore_input_quant', 'combine')
    graph.add_edge('restore_input_quant', 'routed_dx_done')
    ranges = _ranges(graph)
    back_ranges, input_ranges = _ranges(backward.graph), _ranges(replay.graph)
    main_ids = {before: after for name, ids in back_ranges.items() for before, after in zip(ids, ranges[name])}
    input_ids = {before: after for name, ids in input_ranges.items() for before, after in zip(ids, ranges[names[name]])}
    end = old.task_num + restore.task_num
    main_ids[old.task_num] = end
    cfg = allocate_runtime_config(end + 1, old.event_capacity, spec.local_experts, old.num_workers)
    for name in ('ready_event', 'completion_event', 'protocol_version'):
        setattr(cfg, name, getattr(old, name))
    cfg.task_num = end
    cfg.dynamic_data = old.dynamic_data
    cfg.all_event_num_triggers[:] = old.all_event_num_triggers[:]
    cfg.atomic_add_values[:] = old.atomic_add_values[:]
    for before, after in main_ids.items():
        cfg.all_tasks[after] = old.all_tasks[before]

    # Counters after the main launch's ready/completion records were reserved by
    # expert_event_layout; their physical offsets are shared by all invocations.
    dispatch_base = (1 + spec.num_experts +
                     (7 if spec.recompute.activation else 6) * spec.local_experts + 3 +
                     2 * ATOMIC_ADD_VALUE_LEN)
    for expert in range(spec.num_experts):
        cfg.all_event_num_triggers[dispatch_base + expert] = restore.all_event_num_triggers[expert + 1]
    dx = back_ranges['dx']
    joins = [old.all_tasks[dx.start + expert * spec.num_cube_cores].trigger_event
             for expert in range(spec.local_experts)]
    for event in joins:
        # Combine may overwrite the replay source after both dX and the input
        # quantization readers finish. The existing all-dX join also gates dW1.
        cfg.all_event_num_triggers[event] += 2 * spec.num_cube_cores
    quant_offset = len(backward.quant_descriptors) // 64
    dy_ready = [old.all_tasks[back_ranges['quant_dy'].start + expert * 2 * spec.num_cube_cores].trigger_event
                for expert in range(spec.local_experts)]
    pieces = len(input_ranges['dispatch']) // spec.num_experts
    for before, after in input_ids.items():
        task = TaskDescC.from_buffer_copy(bytes(restore.all_tasks[before]))
        for descriptor in (*task.inputs[:task.num_inputs], *task.outputs[:task.num_outputs]):
            descriptor.input_position = ports[descriptor.input_position]
        if task.task_type == 143:
            task.dependent_event = dispatch_base + task.dependent_event - 1
            task.trigger_event = joins[task.task_index // (2 * spec.num_cube_cores)]
            task.extra_value_0 += quant_offset
        else:
            # All BF16 dy readers of this local expert must finish before reuse.
            task.dependent_event = dy_ready[(task.task_index // pieces) % spec.local_experts]
            task.trigger_event = dispatch_base + task.trigger_event - 1
        cfg.all_tasks[after] = task

    cubes, vectors, candidates = [], [], set()
    input_by_index = {cfg.all_tasks[tid].task_index: tid for tid in ranges['restore_input_dispatch']}
    for worker, queue in enumerate(old.worker_queues):
        indices = old.cube_task_indices if worker < spec.num_cube_cores else old.vector_task_indices
        before = list(indices[queue.begin:queue.end:queue.stride])
        tasks = []
        grad_left = Counter(old.all_tasks[tid].task_index // (2 * spec.num_cube_cores)
                            for tid in before if tid in back_ranges['swiglu_grad_quant'])
        # Submit every dy GET before any replay GET on the same FIFO owner.
        # Otherwise replay could wait for QuantDy while blocking its missing dy.
        input_transfers = [input_by_index[old.all_tasks[tid].task_index] for tid in before
                           if old.all_tasks[tid].task_type == TaskType.TASK_SHMEM_GET_MEM]
        replay_enqueued = False
        for tid in before:
            current = old.all_tasks[tid]
            if not replay_enqueued and current.task_type != TaskType.TASK_SHMEM_GET_MEM:
                tasks.extend(input_transfers)
                replay_enqueued = True
            tasks.append(main_ids[tid])
            if tid in back_ranges['swiglu_grad_quant']:
                expert = current.task_index // (2 * spec.num_cube_cores)
                grad_left[expert] -= 1
                if not grad_left[expert]:
                    # Publish all local dU credits before replay quantization so
                    # dX can occupy Cube while X columns are restored on Vector.
                    lane = (worker - spec.num_cube_cores) // 2
                    start = ranges['restore_input_quant'].start + expert * 2 * spec.num_cube_cores + lane
                    tasks.extend((start, start + spec.num_cube_cores))
        if not replay_enqueued:
            tasks.extend(input_transfers)
        (cubes if worker < spec.num_cube_cores else vectors).append(tasks)
        if old.queue_layout == SPLIT_QUEUE_LAYOUT:
            candidates.update(main_ids[tid] for tid in indices[old.worker_queue_splits[worker]:queue.end])
    for kind, queues in enumerate((cubes, vectors)):
        flat = [tid for queue in queues for tid in queue]
        target = cfg.cube_task_indices if kind == 0 else cfg.vector_task_indices
        target[:len(flat)] = flat
        cfg.task_index_num[kind] = len(flat)
    validate_transport_owners(cfg, spec, vectors)
    cfg = install_worker_queues(cfg, cubes, vectors,
        cube_ready_depth=old.worker_queues[0].ready_depth,
        vector_ready_depths=[queue.ready_depth for queue in old.worker_queues[spec.num_cube_cores:]],
        candidate_tasks=candidates)
    cfg.schedule_info = {**old.schedule_info, 'input_replay': 'restore_x_during_dx'}
    return replace(backward, graph=graph, config=cfg, buffer_count=backward.buffer_count,
                   quant_descriptors=backward.quant_descriptors + replay.quant_descriptors)

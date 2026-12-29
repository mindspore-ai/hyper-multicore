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

from hyper_multicore.scheduler.config import TaskDescC, TaskType, event_pair
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.worker_queues import (
    MAX_READY_LOOKAHEAD, install_worker_queues, place_vector_candidates, worker_queue_bounds,
)
from ...transport import validate_transport_owners
from ...spec import MegaMoeSpec
from .graph import MXFP8Runtime, backward_replay_events, bind_source_rows, declare_received_scale, replay_row_plan
from .launch_contract import INDEXED_INPUT_REPLAY, MxRowPlan, replay_operands
from .recompute import build_input_recompute_runtime
from .vector_schedule import task_ranges, transport_prefix_ready


def _fill_combine_gaps(cfg, vectors, ranges, candidates, candidate_depths, *, replay_ready=0):
    """Move deferred X quantization behind the communication worker's primary FIFO."""
    dispatch, replay_dispatch = ranges['dispatch'], ranges['restore_input_dispatch']
    replay_quant = ranges['restore_input_quant']
    for worker in range(1, len(vectors), 2):
        aiv0, aiv1 = vectors[worker - 1], vectors[worker]
        # AIV1 only checks candidates when its FIFO head cannot run. Both
        # Dispatch stages must therefore have entry-ready dependencies.
        if not transport_prefix_ready(cfg, aiv1, dispatch, replay_dispatch, replay_ready=replay_ready):
            continue
        deferred = [tid for tid in aiv0 if tid in replay_quant and tid in candidates]
        if deferred:
            place_vector_candidates(vectors, worker - 1, worker, deferred, candidates)
            candidate_depths[cfg.num_workers // 2 + worker] = min(MAX_READY_LOOKAHEAD, len(deferred))


def copy_backward_graph(backward):
    """Preserve the lowered order of all existing graph nodes before adding replay."""
    graph = ComputeGraph(prefer_insertion_order=True)
    nodes = backward.topological_sort()
    for op in nodes:
        node = copy(op)
        node.predecessors, node.successors = [], []
        graph.add_op(node)
    for op in nodes:
        for successor in op.successors:
            graph.add_edge(op.name, successor.name)
    return graph


def extend_backward_config(old, spec, back_ranges, ranges):
    """Remap the lowered tasks and retain the original termination and handshake events."""
    main_ids = {before: after for name, ids in back_ranges.items() for before, after in zip(ids, ranges[name])}
    end = sum(map(len, ranges.values()))
    main_ids[old.task_num] = end
    cfg = allocate_runtime_config(end + 1, old.event_capacity, spec.local_experts, old.num_workers)
    for name in ('ready_event', 'completion_event', 'protocol_version'):
        setattr(cfg, name, getattr(old, name))
    cfg.task_num = end
    cfg.dynamic_data = old.dynamic_data
    cfg.all_event_num_triggers[:] = old.all_event_num_triggers[:]
    cfg.all_events[:] = old.all_events[:]
    cfg.atomic_add_values[:] = old.atomic_add_values[:]
    for before, after in main_ids.items():
        cfg.all_tasks[after] = old.all_tasks[before]

    return cfg, main_ids


def join_input_columns(cfg, spec, ranges, quant_base, workers):
    """Only dW1 consumes both dU and the newly produced X columns."""
    quant_events = range(quant_base, quant_base + spec.local_experts)
    for expert, quant_event in enumerate(quant_events):
        cfg.all_event_num_triggers[quant_event] = workers
        start = ranges['dw1'].start + expert * spec.num_cube_cores
        grad_ready = cfg.all_tasks[start].dependent_event
        ready = event_pair(cfg, quant_event, grad_ready, quant_event)
        for tid in range(start, start + spec.num_cube_cores):
            cfg.all_tasks[tid].dependent_event = ready
    return quant_events


def _join_replay_graph(backward, replay, spec, ports, names, aliases_receive):
    """Rebind the replay stages to the backward operands and expose the dW1 dependency."""
    def _remap(operand):
        mapped = copy(operand)
        mapped.param_position = ports[operand.param_position]
        mapped.name = 'input_replay_' + operand.name
        return mapped

    graph = copy_backward_graph(backward)
    for op in replay.topological_sort():
        node = copy(op)
        node.name = names[op.name]
        node.predecessors, node.successors = [], []
        node.inputs, node.outputs = list(map(_remap, op.inputs)), list(map(_remap, op.outputs))
        node.param_positions = [operand.param_position for operand in (*node.inputs, *node.outputs)]
        graph.add_op(node)
    if spec.input_replay_dtype == 'mxfp8':
        scale = graph.get_op('restore_input_quant').inputs[1]
        declare_received_scale(graph.get_op('restore_input_dispatch'), scale, spec.dispatch_mode)
    if aliases_receive:
        graph.add_edge('quant_dy', 'restore_input_dispatch')
    graph.add_edge('restore_input_dispatch', 'restore_input_quant')
    graph.add_edge('restore_input_quant', 'dw1')
    if spec.dispatch_mode == 'pull':
        graph.add_edge('restore_input_dispatch' if spec.prioritize_routed else 'restore_input_quant', 'combine')
    if not spec.prioritize_routed:
        graph.add_edge('restore_input_quant', 'routed_dx_done')
    return graph


def replay_event_base(spec):
    """First slot past both handshake lines, including unused Push completion."""
    return backward_replay_events(spec)[0]


def _bind_replay_dependencies(cfg, old, restore, spec, back_ranges, ranges, overlap, push, replay_slot):
    """Reserve replay credits and connect dW1 and Combine dependencies."""
    # Counters after the main launch's ready/completion records were reserved by
    # expert_event_layout; their physical offsets are shared by all invocations.
    dispatch_base, source_event = backward_replay_events(spec)
    row_plan = replay_row_plan(spec, cfg, replay_slot, source_event + 1) if replay_slot else MxRowPlan()
    source_quant_event = 0
    if spec.backward_dispatch_dtype == 'mxfp8':
        source_quant_event = source_event
        bind_source_rows(spec, cfg, source_quant_event, row_plan)
    for expert in range(spec.num_experts):
        cfg.all_event_num_triggers[dispatch_base + expert] = restore.all_event_num_triggers[expert + 1]
    dx = back_ranges['dx']
    dx_events = [old.all_tasks[dx.start + expert * spec.num_cube_cores].trigger_event
                 for expert in range(spec.local_experts)]
    quant_events = dx_events
    if overlap:
        quant_events = join_input_columns(cfg, spec, ranges, dispatch_base + spec.num_experts,
                                          2 * spec.num_cube_cores)
        if not push:
            get_base = dispatch_base + spec.rank_id * spec.local_experts
            combine_events = {event: event_pair(cfg, event, event, get_base + expert)
                              for expert, event in enumerate(dx_events)}
            for tid in ranges['combine']:
                task = cfg.all_tasks[tid]
                task.dependent_event = combine_events[task.dependent_event]
    else:
        for event in dx_events:
            cfg.all_event_num_triggers[event] += 2 * spec.num_cube_cores
    return dispatch_base, quant_events, source_quant_event, row_plan


def _install_replay_tasks(cfg, old, restore, spec, backward, back_ranges, input_ranges, input_ids, ports,
                          dispatch_base, quant_events, aliases_receive, replay_ready):
    """Remap replay operands, task IDs and completion credits."""
    quant_offset = len(backward.quant_descriptors) // 64
    dy_ready = [old.all_tasks[back_ranges['quant_dy'].start + expert * 2 * spec.num_cube_cores].trigger_event
                for expert in range(spec.local_experts)]
    pieces = len(input_ranges['dispatch']) // spec.num_experts
    for before, after in input_ids.items():
        task = TaskDescC.from_buffer_copy(bytes(restore.all_tasks[before]))
        for descriptor in (*task.inputs[:task.num_inputs], *task.outputs[:task.num_outputs]):
            descriptor.input_position = ports[descriptor.input_position]
        if task.task_type == TaskType.TASK_MX_QUANT:
            task.dependent_event = dispatch_base + task.dependent_event - 1
            task.trigger_event = quant_events[task.task_index // (2 * spec.num_cube_cores)]
            task.extra_value_0 += quant_offset
        else:
            if replay_ready and spec.dispatch_mode == "push":
                task.dependent_event = replay_ready
            elif aliases_receive:
                # All BF16 dY readers of this local expert must finish before reuse.
                task.dependent_event = dy_ready[(task.task_index // pieces) % spec.local_experts]
            task.trigger_event = dispatch_base + task.trigger_event - 1
            if spec.fuse_token_permute:
                task.extra_value_0 = INDEXED_INPUT_REPLAY
        cfg.all_tasks[after] = task


def _interleave_worker_replay(spec, worker, before, old, back_ranges, main_ids, ranges, input_by_index):
    """Insert replay transfers and column quantization at their first eligible queue positions."""
    tasks = []
    replay_quant = []
    join = back_ranges.get("routed_cube_done", range(0))
    weight_credits = join[spec.local_experts:]
    grad_left = Counter(old.all_tasks[tid].task_index // (2 * spec.num_cube_cores)
                        for tid in before if tid in back_ranges['swiglu_grad_quant'])
    input_transfers = [input_by_index[old.all_tasks[tid].task_index] for tid in before
                       if tid in back_ranges['dispatch']]
    # Send or fetch dY first to unblock QuantDy, then restore X for dW1
    # before returning dX on the same communication owner.
    replay_enqueued = False
    for tid in before:
        current = old.all_tasks[tid]
        if not replay_enqueued and tid not in back_ranges['dispatch']:
            tasks.extend(input_transfers)
            replay_enqueued = True
        if tid in weight_credits:
            # A dW1 credit must never sit ahead of the X-column quantization
            # that produces it. Defer these joins in the same candidate queue.
            replay_quant.append(main_ids[tid])
            continue
        tasks.append(main_ids[tid])
        if tid in back_ranges['swiglu_grad_quant']:
            expert = current.task_index // (2 * spec.num_cube_cores)
            grad_left[expert] -= 1
            if not grad_left[expert]:
                # Publish all local dU credits before replay quantization so
                # dX can occupy Cube while X columns are restored on Vector.
                lane = (worker - spec.num_cube_cores) // 2
                start = ranges['restore_input_quant'].start + expert * 2 * spec.num_cube_cores + lane
                quant_tasks = (start, start + spec.num_cube_cores)
                if spec.prioritize_routed and expert >= spec.early_replay_quant_experts:
                    # Input columns feed dW1. Keep the AIV0 main window
                    # available for dY and SwiGLU gradient quantization.
                    replay_quant.extend(quant_tasks)
                else:
                    tasks.extend(quant_tasks)
    if not replay_enqueued:
        tasks.extend(input_transfers)
    return tasks, replay_quant


def _replay_vector_depths(old, spec, vectors, candidates, shared_candidates):
    """Size the main window so deferred replay cannot hide dY and dU producers."""
    vector_depths = [queue.ready_depth for queue in old.worker_queues[spec.num_cube_cores:]]
    if spec.early_replay_quant_experts:
        # Scan past pending X columns to reach dY and dU producers, up to the runtime limit.
        for worker in range(0, len(vectors), 2):
            primary = sum(tid not in candidates and tid not in shared_candidates for tid in vectors[worker])
            vector_depths[worker] = min(primary, MAX_READY_LOOKAHEAD)
    return vector_depths


def _size_replay_window(cfg, spec, ranges, vectors, candidates, candidate_depths):
    """Keep shared gradients visible alongside deferred replay candidates."""
    shared_ids = {tid for name, r in ranges.items() if name.startswith('shared_') for tid in r}
    replay_quant = ranges['restore_input_quant']
    # A single expert's partitions wait for the same replay event.
    per_slot = len(replay_quant) // (spec.num_cube_cores * spec.local_experts)
    for worker in range(0, len(vectors), 2):
        owner = cfg.num_workers // 2 + worker
        promoted = sum(tid in shared_ids and tid in candidates for tid in vectors[worker])
        remaining_replay = (sum(tid in replay_quant and tid in candidates for tid in vectors[worker])
                            if spec.early_replay_quant_experts else 0)
        if promoted or remaining_replay > per_slot:
            candidate_depths[owner] = max(candidate_depths[owner],
                                          min(remaining_replay + promoted, MAX_READY_LOOKAHEAD))


def _schedule_replay_workers(cfg, old, spec, back_ranges, main_ids, ranges, *, replay_ready=0):
    """Rebuild the worker queues with replay tasks and their original priorities."""
    cubes, vectors = [], []
    candidates, shared_candidates = set(), set()
    shared_grad = back_ranges.get('shared_swiglu_grad_quant', range(0)) if spec.early_replay_quant_experts else range(0)
    candidate_depths = list(old.worker_candidate_depths) or [1] * len(old.worker_queues)
    input_by_index = {cfg.all_tasks[tid].task_index: tid for tid in ranges['restore_input_dispatch']}
    for worker, queue in enumerate(old.worker_queues):
        indices = old.cube_task_indices if worker < spec.num_cube_cores else old.vector_task_indices
        before = list(indices[queue.begin:queue.end:queue.stride])
        tasks, replay_quant = _interleave_worker_replay(
            spec, worker, before, old, back_ranges, main_ids, ranges, input_by_index,
        )
        split, fifo_begin = worker_queue_bounds(old, worker)
        candidates.update(main_ids[tid] for tid in indices[split:fifo_begin])
        for tid in indices[fifo_begin:queue.end]:
            if tid in shared_grad:
                # Release shared dX before draining deferred X replay on AIV0.
                candidates.add(main_ids[tid])
                candidate_depths[worker] = max(candidate_depths[worker], 2)
            else:
                shared_candidates.add(main_ids[tid])
        tasks.extend(replay_quant)
        candidates.update(replay_quant)
        (cubes if worker < spec.num_cube_cores else vectors).append(tasks)
    if spec.early_replay_quant_experts and spec.dispatch_mode == 'push':
        _fill_combine_gaps(cfg, vectors, ranges, candidates, candidate_depths,
                           replay_ready=replay_ready)
    _size_replay_window(cfg, spec, ranges, vectors, candidates, candidate_depths)
    vector_depths = _replay_vector_depths(old, spec, vectors, candidates, shared_candidates)
    return install_replay_queues(cfg, old, spec, cubes, vectors, vector_depths,
                                 candidates, candidate_depths, shared_candidates)


def install_replay_queues(cfg, old, spec, cubes, vectors, vector_depths, candidates, candidate_depths, fifo):
    """Validate peer ownership and partition replay and main tasks exactly once."""
    for kind, queues in enumerate((cubes, vectors)):
        flat = [tid for queue in queues for tid in queue]
        target = cfg.cube_task_indices if kind == 0 else cfg.vector_task_indices
        target[:len(flat)] = flat
        cfg.task_index_num[kind] = len(flat)
    validate_transport_owners(cfg, spec, vectors)
    return install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=old.worker_queues[0].ready_depth,
        vector_ready_depths=vector_depths, candidate_tasks=candidates,
        candidate_depths=candidate_depths, fifo_candidates=fifo)


def fuse_input_replay(backward: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Fuse input replay with independent weight and Combine readiness.

    Ordinary replay reads the aliased Combine destination. Indexed launches
    bind the token-major X slice of the Pull source to the marked GETs.
    Pull reuses the BF16 dY receive buffer after QuantDy. Indexed Push
    has a dedicated receive buffer and reads X directly on the source rank.
    """
    replay = build_input_recompute_runtime(spec)
    old, restore = backward.config, replay.config
    overlap = spec.prioritize_routed
    push = spec.dispatch_mode == "push"
    quantized = spec.input_replay_dtype == 'mxfp8'
    aliases_receive = not push and not quantized and spec.backward_dispatch_dtype == "bf16"
    dispatch_port = backward.buffer_count if push or quantized else 0
    source_port = backward.buffer_count + 1 if push or quantized else 13
    ports = {0: dispatch_port, 1: 1, 2: source_port, 3: 3, 4: 4,
             6: 19, 18: 17, 19: 30, 26: 32}
    if quantized:
        ports[17] = dispatch_port + 2
    names = {'dispatch': 'restore_input_dispatch', 'quant_x': 'restore_input_quant'}
    graph = _join_replay_graph(backward.graph, replay.graph, spec, ports, names, aliases_receive)
    ranges = task_ranges(graph)
    back_ranges, input_ranges = task_ranges(backward.graph), task_ranges(replay.graph)
    input_ids = {before: after for name, ids in input_ranges.items() for before, after in zip(ids, ranges[names[name]])}
    cfg, main_ids = extend_backward_config(old, spec, back_ranges, ranges)

    dispatch_base, quant_events, source_quant_event, row_plan = _bind_replay_dependencies(
        cfg, old, restore, spec, back_ranges, ranges, overlap, push, dispatch_port if quantized else 0,
    )
    _install_replay_tasks(cfg, old, restore, spec, backward, back_ranges, input_ranges, input_ids, ports,
                          dispatch_base, quant_events, aliases_receive, row_plan.replay_ready)
    cfg = _schedule_replay_workers(cfg, old, spec, back_ranges, main_ids, ranges,
                                   replay_ready=row_plan.replay_ready if push else 0)
    cfg.schedule_info = {**old.schedule_info, 'input_replay': 'restore_x_during_dx'}
    if spec.early_replay_quant_experts:
        cfg.schedule_info['early_replay_quant_experts'] = spec.early_replay_quant_experts
    extra = replay_operands(spec) if quantized else 2 * int(push)
    return replace(backward, graph=graph, config=cfg, buffer_count=backward.buffer_count + extra, row_plan=row_plan,
                   quant_descriptors=backward.quant_descriptors + replay.quant_descriptors,
                   source_quant_event=source_quant_event)

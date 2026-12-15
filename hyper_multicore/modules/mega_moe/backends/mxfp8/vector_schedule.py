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
"""Place late MXFP8 gradient partitions on communication workers."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.worker_queues import (
    MAX_READY_LOOKAHEAD, install_worker_queues, place_vector_candidates, worker_queue_bounds,
)
from ...spec import MegaMoeSpec
from ...transport import TRANSPORT_TASKS, validate_transport_owners

if TYPE_CHECKING:
    from hyper_multicore.scheduler.config import RuntimeConfigC
    from hyper_multicore.scheduler.graph import ComputeGraph
    from .graph import MXFP8Runtime


def task_ranges(graph: ComputeGraph) -> dict[str, range]:
    """Index logical stages in the order in which the task builder emitted them."""
    offset, ranges = 0, {}
    for op in graph.topological_sort():
        ranges[op.name] = range(offset, offset + op.task_num)
        offset += op.task_num
    return ranges


def transport_prefix_ready(cfg: RuntimeConfigC, queue: Sequence[int],
                           dispatch: Collection[int], replay: Collection[int]) -> bool:
    """Keep transport primary until both entry-ready Dispatch stages have run."""
    return cfg.all_event_num_triggers[0] == 0 and all(
        cfg.all_tasks[tid].dependent_event == 0 for tid in queue if tid in dispatch or tid in replay
    )


def _worker_layout(cfg, cores):
    """Recover independent queue regions before changing local math placement."""
    cubes, vectors = [], []
    candidates, fifo = set(), set()
    for worker, queue in enumerate(cfg.worker_queues):
        indices = cfg.cube_task_indices if worker < cores else cfg.vector_task_indices
        split, end = worker_queue_bounds(cfg, worker)
        candidates.update(indices[split:end])
        fifo.update(indices[end:queue.end])
        (cubes if worker < cores else vectors).append(list(indices[queue.begin:queue.end:queue.stride]))
    return cubes, vectors, candidates, fifo


def _gradient_partition_groups(cfg, vectors, late_gradients, excluded, partitions):
    """Select at most half of each late expert's logical partitions from each source."""
    for source, queue in enumerate(vectors):
        by_expert = {}
        for task in queue:
            if task in late_gradients and task not in excluded:
                expert = cfg.all_tasks[task].task_index // partitions
                by_expert.setdefault(expert, []).append(task)
        for group in by_expert.values():
            # Leave at least half on this worker, including odd and single-partition groups.
            moved = len(group) // 2
            if moved:
                yield source, group[-moved:]


def _place_gradient_partitions(cfg, vectors, ranges, excluded, late_gradients, partitions):
    """Balance eligible partitions across transport queues with safe Dispatch prefixes."""
    transport = {
        worker: len(queue) for worker, queue in enumerate(vectors)
        if any(cfg.all_tasks[tid].task_type in TRANSPORT_TASKS for tid in queue)
    }
    eligible = {
        worker: load for worker, load in transport.items()
        if transport_prefix_ready(cfg, vectors[worker], ranges['dispatch'],
                                  ranges.get('restore_input_dispatch', ()))
    }
    placed = {}
    if eligible:
        groups = _gradient_partition_groups(cfg, vectors, late_gradients, excluded, partitions)
        # Snapshot source order before relocating anything into a different queue.
        for source, tasks in list(groups):
            if source in transport:
                continue
            for task in tasks:
                target = min(eligible, key=lambda worker: (eligible[worker], worker))
                placed.setdefault(target, []).append((source, task))
                eligible[target] += 1
    return placed


def _supports_paired_replay(spec, ranges, partitions):
    """Identify the whole-expert replay layouts with established paired scheduling."""
    cores = spec.num_cube_cores
    return (spec.architecture == 3510 and cores == 32 and spec.ep_size in (32, 64)
            and spec.ready_depth == 8 and spec.prioritize_routed and spec.recompute.permute
            and spec.compute_split is None
            and partitions == 2 * cores and 'restore_input_dispatch' in ranges)


def _paired_gradient_placements(cfg, vectors, gradients, late_gradients, excluded, cores):
    """Match each compute worker to a communication worker and move its upper partitions."""
    if not excluded.isdisjoint(gradients):
        return {}
    math = [worker for worker, queue in enumerate(vectors) if any(task in gradients for task in queue)]
    comm = [worker for worker, queue in enumerate(vectors)
            if any(cfg.all_tasks[task].task_type in TRANSPORT_TASKS for task in queue)]
    if not len(math) == len(comm) == cores or not set(math).isdisjoint(comm):
        return {}
    experts_to_share = len(late_gradients) // (2 * cores)
    placements = {}
    for source, target in zip(math, comm):
        chosen = [(source, task) for task in vectors[source] if task in late_gradients
                  and cfg.all_tasks[task].task_index % (2 * cores) >= cores]
        if len(chosen) != experts_to_share:
            return {}
        placements[target] = chosen
    return placements


def _install_paired_gradients(vectors, placements, candidates, fifo, depths, candidate_depths, cores):
    """Try ready borrowed gradients first and retain the original communication FIFO."""
    for target, moves in placements.items():
        original = set(vectors[target])
        candidates.difference_update(original)
        fifo.update(original)
        vectors[target].extend(task for _, task in moves)
        source = moves[0][0]
        selected = {task for _, task in moves}
        vectors[source][:] = [task for task in vectors[source] if task not in selected]
        primary_count = sum(task not in candidates and task not in fifo for task in vectors[source])
        depths[source] = max(1, min(depths[source], primary_count))
        depths[target] = min(len(moves), MAX_READY_LOOKAHEAD)
        candidate_depths[cores + target] = 1


def finalize_backward_vector_schedule(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Apply the selected Vector placement to the fully lowered backward plan."""
    phase = spec.backward_schedule
    if phase is None or phase.vector.comm_aiv_work_sharing == 'default':
        return host
    cfg = host.config
    cores = spec.num_cube_cores
    ranges = task_ranges(host.graph)
    gradients = ranges['swiglu_grad_quant']
    partitions, remainder = divmod(len(gradients), spec.local_experts)
    experts_to_share = spec.local_experts // 2
    if not experts_to_share or not partitions or remainder:
        return host
    late_gradients = gradients[-experts_to_share * partitions:]
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    depths = [queue.ready_depth for queue in cfg.worker_queues[cores:]]
    candidate_depths = list(cfg.worker_candidate_depths) or [1] * (len(cubes) + len(vectors))
    placements = (_paired_gradient_placements(cfg, vectors, gradients, late_gradients, candidates | fifo, cores)
                  if _supports_paired_replay(spec, ranges, partitions) else {})
    if placements:
        _install_paired_gradients(vectors, placements, candidates, fifo, depths, candidate_depths, cores)
    else:
        placements = _place_gradient_partitions(cfg, vectors, ranges, candidates | fifo, late_gradients, partitions)
        if not placements:
            return host
        for target, moves in placements.items():
            for source, task in reversed(moves):
                place_vector_candidates(vectors, source, target, (task,), candidates, first=True)
            candidate_depths[cores + target] = max(candidate_depths[cores + target], min(4, len(moves)))
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=depths,
        candidate_tasks=candidates, candidate_depths=candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(result, spec, vectors)
    result.schedule_info = {**cfg.schedule_info, 'vector_tasks_moved': sum(map(len, placements.values()))}
    return replace(host, config=result)

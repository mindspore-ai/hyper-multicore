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
"""Place late MXFP8 activation and gradient partitions on communication workers."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.worker_queues import (
    MAX_READY_LOOKAHEAD, install_worker_queues, worker_queue_bounds,
)
from ...spec import MegaMoeSpec
from ...transport import TRANSPORT_TASKS, validate_peer_pairs, validate_transport_owners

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
                           dispatch: Collection[int], replay: Collection[int], replay_ready: int = 0) -> bool:
    """Accept only entry dependencies produced independently of both queues.

    Indexed Push publishes replay_ready from PrepareReplayRows before math
    queue execution. Keep that wait on X transfers, never on dY or Combine.
    """
    return cfg.all_event_num_triggers[0] == 0 and all(
        cfg.all_tasks[tid].dependent_event == (replay_ready if tid in replay else 0)
        for tid in queue if tid in dispatch or tid in replay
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


def _communication_windows(cfg, queue, ranges, candidates, fifo, borrowed, replay_ready):
    """Keep entry-ready Dispatch in front of gradients and deferred X columns."""
    dispatch = ranges['dispatch']
    replay = ranges.get('restore_input_dispatch', ())
    prefix = [t for t in queue if t in dispatch or t in replay]
    if queue[:len(prefix)] != prefix or not fifo.isdisjoint(prefix):
        return None
    if not transport_prefix_ready(cfg, prefix, dispatch, replay, replay_ready):
        return None
    replay_quant = ranges.get('restore_input_quant', ())
    deferred = [t for t in queue if t in candidates]
    depth = borrowed + len(deferred)
    if depth > MAX_READY_LOOKAHEAD or any(t not in replay_quant for t in deferred):
        return None
    return len(prefix), depth


def _late_partitions(cfg, math, comm, partitions, cores, count):
    """Select one upper partition per late expert from this core's math AIV."""
    if any(cfg.all_tasks[t].task_type in TRANSPORT_TASKS for t in math) or any(t in partitions for t in comm):
        return []
    late = partitions[-count * 2 * cores:]
    borrowed = [t for t in math if t in late and cfg.all_tasks[t].task_index % (2 * cores) >= cores]
    if len({cfg.all_tasks[t].task_index // (2 * cores) for t in borrowed}) != count:
        return []
    return sorted(borrowed, key=lambda t: cfg.all_tasks[t].task_index)


def _replay_tail_count(host, spec):
    """Reserve the replay lead while communication AIVs are still sending dY and X."""
    n = spec.num_cube_cores
    ranges = task_ranges(host.graph)
    _, vectors, _, _ = _worker_layout(host.config, n)
    act, grad = ranges['restore_activation'], ranges['swiglu_grad_quant']
    lead = set()
    for queue in vectors[::2]:
        early = set()
        for t in queue:
            if t in grad:
                break
            if t in act:
                early.add((t-act.start)//(2*n))
        lead.add(len(early))
    if len(lead) != 1:
        return spec.local_experts // 2
    first = min(lead.pop(), spec.indexed_home_experts - 1)
    return spec.local_experts - first


def finalize_backward_vector_schedule(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Share gradients within a core only when all pairs preserve Dispatch progress."""
    phase = spec.backward_schedule
    if phase is None or phase.vector.comm_aiv_work_sharing != 'swiglu_grad_quant':
        return host
    count = spec.local_experts // 2
    balance = False
    if spec.balanced_indexed_push and spec.activation_parameters.fp32:
        count = _replay_tail_count(host, spec)
        home = spec.indexed_home_experts
        balance = (spec.shared_intermediate_size is not None and spec.recompute.shared == 'none'
                   and home == spec.early_replay_quant_experts and spec.input_replay_dtype == 'mxfp8'
                   and spec.num_cube_cores % 2 == 0)
        if balance:
            # With shared activations retained, let math AIVs cover at least half the home slots.
            count = min(count, spec.local_experts - home // 2)
    replay_ready = (host.row_plan.replay_ready
                    if spec.dispatch_mode == 'push' and spec.input_replay_dtype == 'mxfp8' else 0)
    return _share_partitions(host, spec, 'swiglu_grad_quant', count, replay_ready, balance=balance)


def share_forward_tail(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Limit borrowing after Dispatch to one local slot of work per core."""
    stage = task_ranges(host.graph)['swiglu_quant']
    budget = len(stage) // (spec.local_experts * spec.num_cube_cores)
    return _share_partitions(host, spec, 'swiglu_quant', min(budget, spec.indexed_home_experts))


def _can_borrow_forward(cfg, comm, ranges, candidates, fifo):
    """Borrow only a transport queue without a pre-existing deferred region."""
    return (candidates | fifo).isdisjoint(comm) and all(
        t in ranges['dispatch'] or t in ranges['combine'] or cfg.all_tasks[t].task_type == TaskType.TASK_TERMINATE
        for t in comm
    )


def _borrow_partitions(math, comm, prefix, borrowed, candidates, fifo):
    """Keep deferred X quantization ahead of borrowed work and preserve the Combine and RestoreDx FIFO."""
    selected = set(borrowed)
    remaining = [t for t in math if t not in selected]
    primary = sum(t not in candidates and t not in fifo for t in remaining)
    deferred = [t for t in comm[prefix:] if t in candidates]
    rest = [t for t in comm[prefix:] if t not in candidates]
    candidates.update(selected)
    fifo.update(rest)
    return remaining, comm[:prefix] + deferred + borrowed + rest, primary


def _balance_cube_partitions(cubes, ranges):
    """Mirror dX and rotate even-slot dW2 partitions without moving tasks across slots."""
    cores = len(cubes)
    dx, dw2 = ranges['dx'], ranges['dw2']
    for queue in cubes:
        for pos, tid in enumerate(queue):
            if tid in dx:
                lane = (tid - dx.start) % cores
                queue[pos] = tid + cores - 1 - 2 * lane
            elif tid in dw2:
                slot, lane = divmod(tid - dw2.start, cores)
                if slot % 2 == 0:
                    queue[pos] = tid + (cores // 2 if lane < cores // 2 else -cores // 2)


def _share_partitions(host, spec, stage, count, replay_ready=0, *, balance=False):
    """Share late SwiGLU partitions only if every communication lane can make progress."""
    cfg, cores = host.config, spec.num_cube_cores
    ranges = task_ranges(host.graph)
    partitions = ranges[stage]
    forward = stage == 'swiglu_quant'
    if not count or len(partitions) != 2 * cores * spec.local_experts:
        return host
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    if len(vectors) != 2 * cores or not (candidates | fifo).isdisjoint(partitions):
        return host

    if forward:
        partitions = partitions[:spec.indexed_home_experts * 2 * cores]
    depths = [queue.ready_depth for queue in cfg.worker_queues[cores:]]
    candidate_depths = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    for source in range(0, len(vectors), 2):
        target = source + 1
        math, comm = vectors[source], vectors[target]
        if forward and not _can_borrow_forward(cfg, comm, ranges, candidates, fifo):
            return host
        borrowed = _late_partitions(cfg, math, comm, partitions, cores, count)
        windows = _communication_windows(cfg, comm, ranges, candidates, fifo, count, replay_ready)
        if len(borrowed) != count or windows is None:
            return host
        prefix, depth = windows

        vectors[source], vectors[target], primary = _borrow_partitions(
            math, comm, prefix, borrowed, candidates, fifo)
        depths[source] = max(1, min(depths[source], primary))
        depths[target] = 1
        candidate_depths[cores + target] = depth

    if balance:
        _balance_cube_partitions(cubes, ranges)
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=depths,
        candidate_tasks=candidates, candidate_depths=candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(result, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(result, spec, vectors)
    result.schedule_info = {**cfg.schedule_info, 'vector_tasks_moved': count * cores}
    return replace(host, config=result)

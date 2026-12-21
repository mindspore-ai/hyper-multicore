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

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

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


def independent_dy_events(
    cfg: RuntimeConfigC, spec: MegaMoeSpec, ranges: Mapping[str, range],
    vectors: Sequence[Sequence[int]], depths: Sequence[int], deferred: set[int],
) -> set[int]:
    """Allow replay to wait on dY only when every dY reader can progress without replay."""
    if not (spec.indexed_home_experts and spec.dispatch_mode == 'pull' and spec.early_replay_quant_experts
            and spec.backward_dispatch_dtype == spec.input_replay_dtype == 'bf16'):
        return set()
    dispatch, readers = ranges['dispatch'], ranges['quant_dy']
    if any(cfg.all_tasks[t].dependent_event for t in dispatch):
        return set()
    arrivals = {cfg.all_tasks[t].trigger_event for t in dispatch}
    if any(cfg.all_tasks[t].dependent_event not in arrivals for t in readers):
        return set()
    # Only the math workers may produce the reuse credits. Their initial
    # window must reach every reader even if all delayed candidates stall.
    visible = set()
    for i in range(0, len(vectors), 2):
        primary = [t for t in vectors[i] if t not in deferred]
        visible.update(primary[:depths[i]])
    if not visible.issuperset(readers):
        return set()
    return {cfg.all_tasks[t].trigger_event for t in readers}


def transport_prefix_ready(cfg: RuntimeConfigC, queue: Sequence[int], dispatch: Collection[int],
                           replay: Collection[int], readers: Collection[int] = ()) -> bool:
    """Keep the first transfers entry-ready. A Pull replay may wait on independent dY readers."""
    if cfg.all_event_num_triggers[0] != 0:
        return False
    for tid in queue:
        event = cfg.all_tasks[tid].dependent_event
        if event and (tid in dispatch or (tid in replay and event not in readers)):
            return False
    return True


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


def _communication_windows(cfg, queue, ranges, candidates, fifo, borrowed, readers):
    """Keep Dispatch and replay ahead of gradients and deferred X columns."""
    dispatch = ranges['dispatch']
    replay = ranges.get('restore_input_dispatch', ())
    prefix = [t for t in queue if t in dispatch or t in replay]
    if queue[:len(prefix)] != prefix or not fifo.isdisjoint(prefix):
        return None
    if not transport_prefix_ready(cfg, prefix, dispatch, replay, readers):
        return None
    replay_quant = ranges.get('restore_input_quant', ())
    deferred = [t for t in queue if t in candidates]
    depth = borrowed + len(deferred)
    if depth > MAX_READY_LOOKAHEAD or any(t not in replay_quant for t in deferred):
        return None
    return len(prefix), depth


def _late_gradients(cfg, math, comm, gradients, cores, count):
    """Select one upper partition per late expert from this core's math AIV."""
    if any(cfg.all_tasks[t].task_type in TRANSPORT_TASKS for t in math) or any(t in gradients for t in comm):
        return []
    partitions = 2 * cores
    late = gradients[-count * partitions:]
    borrowed = [t for t in math if t in late and cfg.all_tasks[t].task_index % partitions >= cores]
    if len({cfg.all_tasks[t].task_index // partitions for t in borrowed}) != count:
        return []
    return sorted(borrowed, key=lambda t: cfg.all_tasks[t].task_index)


def finalize_backward_vector_schedule(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Share gradients within a core only when all pairs preserve Dispatch progress."""
    phase = spec.backward_schedule
    if phase is None or phase.vector.comm_aiv_work_sharing != 'swiglu_grad_quant':
        return host
    cfg = host.config
    cores = spec.num_cube_cores
    ranges = task_ranges(host.graph)
    gradients = ranges['swiglu_grad_quant']
    count = spec.local_experts // 2
    if not count or len(gradients) != 2 * cores * spec.local_experts:
        return host
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    if len(vectors) != 2 * cores or not (candidates | fifo).isdisjoint(gradients):
        return host

    depths = [queue.ready_depth for queue in cfg.worker_queues[cores:]]
    candidate_depths = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    readers = independent_dy_events(cfg, spec, ranges, vectors, depths, candidates | fifo)
    for source in range(0, len(vectors), 2):
        target = source + 1
        math, comm = vectors[source], vectors[target]
        borrowed = _late_gradients(cfg, math, comm, gradients, cores, count)
        windows = _communication_windows(cfg, comm, ranges, candidates, fifo, count, readers)
        if len(borrowed) != count or windows is None:
            return host
        prefix, depth = windows

        # Drain both Dispatch stages first. Ready gradients precede deferred X
        # quantization, while Combine and RestoreDx retain their original FIFO.
        selected = set(borrowed)
        vectors[source] = [t for t in math if t not in selected]
        primary = sum(t not in candidates and t not in fifo for t in vectors[source])
        depths[source] = max(1, min(depths[source], primary))
        vectors[target] = comm[:prefix] + borrowed + comm[prefix:]
        depths[target] = 1
        candidates.update(selected)
        fifo.update(t for t in comm[prefix:] if t not in candidates)
        candidate_depths[cores + target] = depth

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

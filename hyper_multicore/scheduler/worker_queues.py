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
"""Component-independent contiguous/strided worker queues and ready contracts."""
from collections import Counter
from collections.abc import Collection, Sequence
import ctypes
import struct

from .config import RuntimeConfigC, TaskAiCoreType

WAIT_HEAD = 0
RESCAN_WINDOW = 1
MAX_READY_LOOKAHEAD = 256
EXPLICIT_QUEUE_LAYOUT = 2
SPLIT_QUEUE_LAYOUT = 3
PRIORITY_QUEUE_LAYOUT = 4
FIFO_CANDIDATE_QUEUE_LAYOUT = 5
EXPLICIT_QUEUE_LAYOUTS = (EXPLICIT_QUEUE_LAYOUT, SPLIT_QUEUE_LAYOUT, PRIORITY_QUEUE_LAYOUT, FIFO_CANDIDATE_QUEUE_LAYOUT)


class WorkerQueueC(ctypes.Structure):
    """A task-index view plus selection and waiting, independent of placement."""
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "begin", "end", "ready_depth", "stride", "wait_mode", "poll_interval_us")]


def _attach(cfg, records, splits=(), candidate_depths=(), fifo_begins=()):
    """Attach the serialized worker-queue section to the runtime image."""
    cfg.worker_queues = (WorkerQueueC * len(records))(*records)
    cfg.worker_queue_splits = tuple(splits)
    cfg.worker_candidate_depths = tuple(candidate_depths)
    cfg.worker_fifo_begins = tuple(fifo_begins)
    cfg.queue_layout = PRIORITY_QUEUE_LAYOUT if candidate_depths else (
        SPLIT_QUEUE_LAYOUT if splits else EXPLICIT_QUEUE_LAYOUT)
    if candidate_depths and fifo_begins:
        cfg.queue_layout = FIFO_CANDIDATE_QUEUE_LAYOUT
    if cfg.completion_event:
        cfg.all_event_num_triggers[cfg.completion_event] = len(records)
    serialize_worker_queues(cfg)
    return cfg


def install_strided_worker_queues(cfg: RuntimeConfigC, *, vector_ready_depth: int = 256) -> RuntimeConfigC:
    """Preserve all-worker round-robin placement without rewriting task indices.

    The compatibility wait observes the head with the upstream 5us parameter.
    Cube queues remain FIFO. Selection does not implicitly enable any workers:
    this placement operation explicitly supplies the complete participant set.
    """
    records = []
    for count, workers, depth in ((cfg.task_index_num[0], cfg.num_workers // 2, 0),
                                  (cfg.task_index_num[1], cfg.num_workers, vector_ready_depth)):
        records.extend(WorkerQueueC(min(worker, count), count, depth, workers, WAIT_HEAD, 5)
                       for worker in range(workers))
    return _attach(cfg, records)


def install_worker_queues(cfg: RuntimeConfigC, cubes: list[list[int]], vectors: list[list[int]], *,
                          cube_ready_depth: int = 0, vector_ready_depths: list[int] | None = None,
                          candidate_tasks: Collection[int] = (), candidate_depths: Sequence[int] = (),
                          fifo_candidates: Collection[int] = (),
                          template_tasks: Collection[int] = ()) -> RuntimeConfigC:
    """Place each executable task in its worker's queues while retaining templates by ID."""
    if cfg.num_workers % 2 or len(cubes) != cfg.num_workers // 2 or len(vectors) != cfg.num_workers:
        raise ValueError("Worker queues must match the runtime's AIC/AIV resources")
    depths = [0] * len(vectors) if vector_ready_depths is None else vector_ready_depths
    if len(depths) != len(vectors):
        raise ValueError("One ready lookahead is required for each vector worker")
    if candidate_depths and len(candidate_depths) != len(cubes) + len(vectors):
        raise ValueError("One candidate depth is required for each worker")
    validate_mix_pairing(
        cfg, cubes, vectors,
        cube_ready_depth=cube_ready_depth,
        vector_ready_depths=depths,
        candidate_tasks=candidate_tasks,
        fifo_candidates=fifo_candidates,
    )
    result = type(cfg)()
    ctypes.memmove(ctypes.addressof(result), ctypes.addressof(cfg), ctypes.sizeof(cfg))
    result.__dict__.update(cfg.__dict__)
    records, splits, fifo_begins = [], [], []
    remaining_templates = set(template_tasks)
    for kind, queues, indices, per_depths in (
        (0, cubes, result.cube_task_indices, [cube_ready_depth] * len(cubes)),
        (1, vectors, result.vector_task_indices, depths),
    ):
        old = indices[:cfg.task_index_num[kind]]
        excluded = remaining_templates.intersection(old)
        remaining_templates.difference_update(excluded)
        flat = [task for queue in queues for task in queue]
        if Counter(flat) != Counter(task for task in old if task not in excluded) or len(flat) != len(set(flat)):
            raise ValueError("Worker queues must cover each non-template task exactly once")
        result.task_index_num[kind] = len(flat)
        begin = 0
        for queue, depth in zip(queues, per_depths):
            if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= MAX_READY_LOOKAHEAD:
                raise ValueError("Worker ready lookahead must be an integer in [0, 256]")
            if candidate_tasks or fifo_candidates:
                primary, candidates, fifo = [], [], []
                for task in queue:
                    if task in candidate_tasks:
                        candidates.append(task)
                    elif task in fifo_candidates:
                        fifo.append(task)
                    else:
                        primary.append(task)
                split = begin + len(primary)
                splits.append(split)
                fifo_begins.append(split + len(candidates))
                queue = primary + candidates + fifo
            end = begin + len(queue)
            for position, task in enumerate(queue, begin):
                indices[position] = task
            records.append(WorkerQueueC(begin, end, depth, 1, RESCAN_WINDOW, 10))
            begin = end
    if remaining_templates:
        raise ValueError("Template tasks must belong to the original work")
    if template_tasks:
        result.template_task_ids = frozenset(template_tasks)
    if (sum(fifo - split for split, fifo in zip(splits, fifo_begins)) != len(candidate_tasks)
            or sum(record.end - fifo for record, fifo in zip(records, fifo_begins)) != len(fifo_candidates)):
        raise ValueError("Worker queues must cover every candidate task exactly once")
    priority_depths = ()
    if candidate_tasks and (fifo_candidates or any(depth != 1 for depth in candidate_depths)):
        priority_depths = candidate_depths or (1,) * len(records)
    return _attach(result, records, splits, priority_depths, fifo_begins if fifo_candidates else ())


def worker_queue_bounds(cfg: RuntimeConfigC, worker: int) -> tuple[int, int]:
    """Return the starts of windowed and FIFO candidates in a host plan."""
    end = cfg.worker_queues[worker].end
    split = cfg.worker_queue_splits[worker] if cfg.worker_queue_splits else end
    fifo_begin = cfg.worker_fifo_begins[worker] if cfg.worker_fifo_begins else end
    return split, fifo_begin


def place_vector_candidates(
    vectors: list[list[int]], source: int, target: int, tasks: Sequence[int],
    candidates: set[int], *, first: bool = False,
) -> None:
    """Transfer candidate IDs between Vector owners without moving their transport work."""
    selected = set(tasks)
    if source == target or len(selected) != len(tasks) or not selected.issubset(vectors[source]):
        raise ValueError("Vector candidates must move exactly once from their current owner")
    vectors[source][:] = [task for task in vectors[source] if task not in selected]
    if first:
        vectors[target][:0] = tasks
    else:
        vectors[target].extend(tasks)
    candidates.update(selected)


def _validate_queue_views(cfg: RuntimeConfigC, records, cubes: int) -> None:
    """Require disjoint queue views covering all runtime task indices."""
    for kind, group in ((0, records[:cubes]), (1, records[cubes:])):
        count = cfg.task_index_num[kind]
        positions = []
        for record in group:
            if (record.end > count or record.begin > record.end or not record.stride
                    or record.ready_depth > MAX_READY_LOOKAHEAD or record.wait_mode not in (WAIT_HEAD, RESCAN_WINDOW)
                    or (record.wait_mode == RESCAN_WINDOW and not record.poll_interval_us)):
                raise ValueError("Invalid worker queue view or ready/wait policy")
            positions.extend(range(record.begin, record.end, record.stride))
        if len(positions) != count or set(positions) != set(range(count)):
            raise ValueError("Worker queues must cover every original index exactly once")


def serialize_worker_queues(cfg: RuntimeConfigC) -> bytes:
    """Validate complete unique index coverage before serializing the queue table."""
    records = cfg.worker_queues
    cubes = cfg.num_workers // 2
    if cfg.num_workers % 2 or len(records) != cubes + cfg.num_workers:
        raise ValueError("Worker queue count does not match runtime resources")
    _validate_queue_views(cfg, records, cubes)
    data = bytes(records)
    if cfg.queue_layout >= SPLIT_QUEUE_LAYOUT:
        splits = cfg.worker_queue_splits
        if len(splits) != len(records):
            raise ValueError("One queue split is required for each worker")
        for record, split in zip(records, splits):
            if not record.begin <= split <= record.end:
                raise ValueError("Queue split must be within the worker queue")
            if split < record.end and (record.stride != 1 or record.wait_mode != RESCAN_WINDOW):
                raise ValueError("Candidate tasks require contiguous indices and periodic rescan")
        data += struct.pack(f"<{len(splits)}I", *splits)
    if cfg.queue_layout >= PRIORITY_QUEUE_LAYOUT:
        depths = cfg.worker_candidate_depths
        if len(depths) != len(records) or any(not 1 <= depth <= MAX_READY_LOOKAHEAD for depth in depths):
            raise ValueError("One valid candidate depth is required for each worker")
        data += struct.pack(f"<{len(depths)}I", *depths)
    if cfg.queue_layout == FIFO_CANDIDATE_QUEUE_LAYOUT:
        fifo_begins = cfg.worker_fifo_begins
        if len(fifo_begins) != len(records) or any(
            not split <= fifo <= record.end for record, split, fifo in zip(records, splits, fifo_begins)
        ):
            raise ValueError("Candidate FIFO must be within the candidate queue")
        data += struct.pack(f"<{len(fifo_begins)}I", *fifo_begins)
    return data


def validate_mix_pairing(
    cfg: RuntimeConfigC,
    cubes: Sequence[Sequence[int]],
    vectors: Sequence[Sequence[int]],
    *,
    cube_ready_depth: int = 0,
    vector_ready_depths: Sequence[int] | None = None,
    candidate_tasks: Collection[int] = (),
    fifo_candidates: Collection[int] = (),
) -> None:
    """Enforce 1 AIC + 2 AIV co-scheduling invariants for TASK_AICORE_MIX tasks."""
    num_cubes = len(cubes)
    if len(vectors) != 2 * num_cubes:
        raise ValueError("MIX pairing requires 2 vector queues per physical AI Core")
    v_depths = [0] * len(vectors) if vector_ready_depths is None else list(vector_ready_depths)
    oob_pools = set(candidate_tasks) | set(fifo_candidates)

    def _mix_signature(task_id: int):
        desc = cfg.all_tasks[task_id]
        return (
            int(desc.task_type),
            int(desc.tiling_data_position),
            int(desc.tiling_data_offset),
            int(desc.extra_value_0),
            int(desc.extra_value_1),
            int(desc.dependent_event),
            int(desc.trigger_event),
        )

    def _is_mix(task_id: int) -> bool:
        return int(cfg.all_tasks[task_id].task_aicore_type) == int(TaskAiCoreType.TASK_AICORE_MIX)

    for core in range(num_cubes):
        c_mix = [tid for tid in cubes[core] if _is_mix(tid)]
        v0_mix = [tid for tid in vectors[2 * core] if _is_mix(tid)]
        v1_mix = [tid for tid in vectors[2 * core + 1] if _is_mix(tid)]
        if not (c_mix or v0_mix or v1_mix):
            continue
        if cube_ready_depth != 0 or v_depths[2 * core] != 0 or v_depths[2 * core + 1] != 0:
            raise ValueError(
                f"TASK_AICORE_MIX on core {core} requires strict FIFO (ready_depth=0) on AIC and both AIV lanes"
            )
        if any(tid in oob_pools for tid in (*c_mix, *v0_mix, *v1_mix)):
            raise ValueError(
                f"TASK_AICORE_MIX on core {core} cannot be placed in out-of-order candidate/fifo pools"
            )
        c_sig = [_mix_signature(tid) for tid in c_mix]
        v0_sig = [_mix_signature(tid) for tid in v0_mix]
        v1_sig = [_mix_signature(tid) for tid in v1_mix]
        if c_sig != v0_sig or c_sig != v1_sig:
            raise ValueError(
                f"TASK_AICORE_MIX pairing mismatch on physical core {core}: "
                f"AIC={c_sig}, AIV0={v0_sig}, AIV1={v1_sig}"
            )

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
"""Bridge device queue layouts and the serialized runtime image."""
from collections.abc import Collection, Sequence
import ctypes

from .queues import (
    EXPLICIT_QUEUE_LAYOUT, EXPLICIT_QUEUE_LAYOUTS, FIFO_CANDIDATE_QUEUE_LAYOUT, MAX_READY_LOOKAHEAD,
    PRIORITY_QUEUE_LAYOUT, RESCAN_WINDOW, SPLIT_QUEUE_LAYOUT, WAIT_HEAD, QueueView, WorkerTasks,
    encode_queues, place_queues, place_vector_candidates, read_queue, strided_views,
)
from .resources import CoreSpec
from .abi import RuntimeConfigC

__all__ = [
    "EXPLICIT_QUEUE_LAYOUT", "EXPLICIT_QUEUE_LAYOUTS", "FIFO_CANDIDATE_QUEUE_LAYOUT", "MAX_READY_LOOKAHEAD",
    "PRIORITY_QUEUE_LAYOUT", "RESCAN_WINDOW", "SPLIT_QUEUE_LAYOUT", "WAIT_HEAD", "WorkerQueueC",
    "install_strided_worker_queues", "install_worker_queues", "place_vector_candidates",
    "serialize_worker_queues", "worker_queue_bounds", "worker_tasks",
]


class WorkerQueueC(ctypes.Structure):
    """A task-index view plus selection and waiting, independent of placement."""
    _fields_ = [(name, ctypes.c_uint32) for name in QueueView._fields]


def _attach(cfg, records, splits=(), candidate_depths=(), fifo_begins=()):
    """Attach the serialized worker-queue section to the runtime image."""
    cfg.worker_queues = (WorkerQueueC * len(records))(*(WorkerQueueC(*view) for view in records))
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
    records = strided_views(cfg.task_index_num[0], cfg.num_workers // 2, 0, 5)
    records += strided_views(cfg.task_index_num[1], cfg.num_workers, vector_ready_depth, 5)
    return _attach(cfg, records)


def install_worker_queues(cfg: RuntimeConfigC, cubes: list[list[int]], vectors: list[list[int]], *,
                          cube_ready_depth: int = 0, vector_ready_depths: list[int] | None = None,
                          candidate_tasks: Collection[int] = (), candidate_depths: Sequence[int] = (),
                          fifo_candidates: Collection[int] = (),
                          template_tasks: Collection[int] = ()) -> RuntimeConfigC:
    """Place each executable task in its worker's queues while retaining templates by ID."""
    if cfg.num_workers % 2 or len(cubes) != cfg.num_workers // 2 or len(vectors) != cfg.num_workers:
        raise ValueError("Worker queues must match the runtime's AIC/AIV resources")
    original = (cfg.cube_task_indices[:cfg.task_index_num[0]], cfg.vector_task_indices[:cfg.task_index_num[1]])
    placement = place_queues(
        CoreSpec(len(cubes), len(vectors)), original, cubes, vectors, poll_interval_us=10,
        cube_ready_depth=cube_ready_depth, vector_ready_depths=vector_ready_depths,
        candidate_tasks=candidate_tasks, candidate_depths=candidate_depths,
        fifo_candidates=fifo_candidates, template_tasks=template_tasks,
    )
    result = type(cfg)()
    ctypes.memmove(ctypes.addressof(result), ctypes.addressof(cfg), ctypes.sizeof(cfg))
    result.__dict__.update(cfg.__dict__)
    for kind, (indices, tasks) in enumerate(((result.cube_task_indices, placement.cube_indices),
                                             (result.vector_task_indices, placement.vector_indices))):
        result.task_index_num[kind] = len(tasks)
        indices[:len(tasks)] = tasks
    if template_tasks:
        result.template_task_ids = frozenset(template_tasks)
    return _attach(result, placement.records, placement.splits, placement.candidate_depths, placement.fifo_begins)


def worker_queue_bounds(cfg: RuntimeConfigC, worker: int) -> tuple[int, int]:
    """Return the starts of windowed and FIFO candidates in a host plan."""
    end = cfg.worker_queues[worker].end
    split = cfg.worker_queue_splits[worker] if cfg.worker_queue_splits else end
    fifo_begin = cfg.worker_fifo_begins[worker] if cfg.worker_fifo_begins else end
    return split, fifo_begin


def worker_tasks(cfg: RuntimeConfigC, worker: int) -> WorkerTasks:
    """Decode the same task regions for queue transforms and schedule diagnostics."""
    cubes = len(cfg.worker_queues) - cfg.num_workers
    indices = cfg.cube_task_indices if worker < cubes else cfg.vector_task_indices
    return read_queue(indices, cfg.worker_queues[worker], *worker_queue_bounds(cfg, worker))


def serialize_worker_queues(cfg: RuntimeConfigC) -> bytes:
    """Revalidate the current mutable runtime image before serialization."""
    cubes = cfg.num_workers // 2
    if cfg.num_workers % 2 or len(cfg.worker_queues) != cubes + cfg.num_workers:
        raise ValueError("Worker queue count does not match runtime resources")
    views = tuple(QueueView(record.begin, record.end, record.ready_depth, record.stride,
                            record.wait_mode, record.poll_interval_us) for record in cfg.worker_queues)
    return encode_queues(
        CoreSpec(cubes, cfg.num_workers), (cfg.task_index_num[0], cfg.task_index_num[1]), views,
        layout=cfg.queue_layout, splits=cfg.worker_queue_splits, depths=cfg.worker_candidate_depths,
        fifo_begins=cfg.worker_fifo_begins,
    )

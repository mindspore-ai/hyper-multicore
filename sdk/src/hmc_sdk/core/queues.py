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
"""Local worker placement and queue encoding without component or framework dependencies."""
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
import struct
from typing import NamedTuple

from .resources import CoreSpec

WAIT_HEAD = 0
RESCAN_WINDOW = 1
MAX_READY_LOOKAHEAD = 256
EXPLICIT_QUEUE_LAYOUT = 2
SPLIT_QUEUE_LAYOUT = 3
PRIORITY_QUEUE_LAYOUT = 4
FIFO_CANDIDATE_QUEUE_LAYOUT = 5
EXPLICIT_QUEUE_LAYOUTS = (EXPLICIT_QUEUE_LAYOUT, SPLIT_QUEUE_LAYOUT, PRIORITY_QUEUE_LAYOUT, FIFO_CANDIDATE_QUEUE_LAYOUT)


class QueueView(NamedTuple):
    """One worker's half-open range, selection window and wait policy."""

    begin: int
    end: int
    ready_depth: int
    stride: int
    wait_mode: int
    poll_interval_us: int


@dataclass(frozen=True)
class Placement:
    """A complete placement with queue boundaries relative to each core type."""

    cube_indices: tuple[int, ...]
    vector_indices: tuple[int, ...]
    records: tuple[QueueView, ...]
    splits: tuple[int, ...]
    candidate_depths: tuple[int, ...]
    fifo_begins: tuple[int, ...]


class WorkerTasks(NamedTuple):
    """Worker-local IDs with the original order and both priority regions."""

    tasks: list[int]
    candidates: list[int]
    fifo: list[int]


def read_queue(indices: Sequence[int], view: QueueView, split: int, fifo_begin: int) -> WorkerTasks:
    """Read one queue from its shared array. Candidate bounds are absolute offsets."""
    if not 0 <= view.begin <= split <= fifo_begin <= view.end <= len(indices) or view.stride <= 0:
        raise ValueError("Invalid worker queue bounds")
    if split != view.end and view.stride != 1:
        raise ValueError("Candidate tasks require contiguous indices")
    tasks = list(indices[view.begin:view.end:view.stride])
    return WorkerTasks(tasks, tasks[split - view.begin:fifo_begin - view.begin], tasks[fifo_begin - view.begin:])


def _uint32(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < (1 << 32)


def strided_views(count: int, workers: int, depth: int, poll_interval_us: int) -> tuple[QueueView, ...]:
    """Assign every index round-robin, including empty lanes."""
    if not all(map(_uint32, (workers, count, poll_interval_us))) or not workers:
        raise ValueError("Expected uint32 task count, poll interval and positive worker count")
    _check_depth(depth)
    return tuple(QueueView(min(worker, count), count, depth, workers, WAIT_HEAD, poll_interval_us)
                 for worker in range(workers))


def place_queues(cores: CoreSpec, original: tuple[Sequence[int], Sequence[int]],
                 cubes: Sequence[Sequence[int]], vectors: Sequence[Sequence[int]], *,
                 poll_interval_us: int, cube_ready_depth: int = 0, vector_ready_depths: Sequence[int] | None = None,
                 candidate_tasks: Collection[int] = (), candidate_depths: Sequence[int] = (),
                 fifo_candidates: Collection[int] = (), template_tasks: Collection[int] = ()) -> Placement:
    """Validate ownership and group each worker's primary, candidate and FIFO tasks."""
    if not _uint32(poll_interval_us) or not poll_interval_us:
        raise ValueError("Windowed worker queues require a positive poll interval")
    if len(cubes) != cores.num_cube_cores or len(vectors) != cores.num_vector_cores:
        raise ValueError("Worker queues must match the runtime's AIC/AIV resources")
    depths = [0] * len(vectors) if vector_ready_depths is None else vector_ready_depths
    if len(depths) != len(vectors):
        raise ValueError("One ready lookahead is required for each vector worker")
    if candidate_depths and len(candidate_depths) != len(cubes) + len(vectors):
        raise ValueError("One candidate depth is required for each worker")
    remaining = set(template_tasks)
    records, splits, fifo_begins = [], [], []
    ordered = []
    for old, queues, per_depths in (
        (original[0], cubes, [cube_ready_depth] * len(cubes)),
        (original[1], vectors, depths),
    ):
        _check_ownership(old, queues, remaining)
        indices = []
        for queue, depth in zip(queues, per_depths):
            begin = len(indices)
            _check_depth(depth)
            if candidate_tasks or fifo_candidates:
                queue, split, fifo = _partition(queue, candidate_tasks, fifo_candidates)
                splits.append(begin + split)
                fifo_begins.append(begin + fifo)
            indices.extend(queue)
            records.append(QueueView(begin, len(indices), depth, 1, RESCAN_WINDOW, poll_interval_us))
        ordered.append(tuple(indices))
    if remaining:
        raise ValueError("Template tasks must belong to the original work")
    return _placement(ordered, records, splits, fifo_begins, candidate_tasks, candidate_depths, fifo_candidates)


def _check_ownership(old, queues, remaining):
    """Templates stay addressable but must be absent from every runnable queue."""
    excluded = remaining.intersection(old)
    remaining.difference_update(excluded)
    flat = [task for queue in queues for task in queue]
    if Counter(flat) != Counter(task for task in old if task not in excluded) or len(flat) != len(set(flat)):
        raise ValueError("Worker queues must cover each non-template task exactly once")


def _check_depth(depth):
    if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= MAX_READY_LOOKAHEAD:
        raise ValueError("Worker ready lookahead must be an integer in [0, 256]")


def _partition(queue, candidate_tasks, fifo_candidates):
    """Partition one worker stably, retaining the order within each class."""
    primary, candidates, fifo = [], [], []
    for task in queue:
        if task in candidate_tasks:
            candidates.append(task)
        elif task in fifo_candidates:
            fifo.append(task)
        else:
            primary.append(task)
    return primary + candidates + fifo, len(primary), len(primary) + len(candidates)


def _placement(ordered, records, splits, fifo_begins, candidate_tasks, candidate_depths, fifo_candidates):
    """Validate candidate ownership and omit redundant optional fields."""
    if (sum(fifo - split for split, fifo in zip(splits, fifo_begins)) != len(candidate_tasks)
            or sum(record.end - fifo for record, fifo in zip(records, fifo_begins)) != len(fifo_candidates)):
        raise ValueError("Worker queues must cover every candidate task exactly once")
    priority_depths = ()
    if candidate_tasks and (fifo_candidates or any(depth != 1 for depth in candidate_depths)):
        priority_depths = candidate_depths or (1,) * len(records)
    return Placement(ordered[0], ordered[1], tuple(records), tuple(splits), tuple(priority_depths),
                     tuple(fifo_begins) if fifo_candidates else ())


def place_vector_candidates(
    vectors: list[list[int]], source: int, target: int, tasks: Sequence[int],
    candidates: set[int], *, first: bool = False,
) -> None:
    """Transfer candidate IDs between Vector owners without moving their transport work."""
    selected = set(tasks)
    if not (0 <= source < len(vectors) and 0 <= target < len(vectors)):
        raise ValueError("Vector worker index outside the supplied resources")
    if source == target or len(selected) != len(tasks) or not selected.issubset(vectors[source]):
        raise ValueError("Vector candidates must move exactly once from their current owner")
    vectors[source][:] = [task for task in vectors[source] if task not in selected]
    if first:
        vectors[target][:0] = tasks
    else:
        vectors[target].extend(tasks)
    candidates.update(selected)


def _validate_queue_views(counts: tuple[int, int], records: tuple[QueueView, ...], cubes: int) -> None:
    """Require disjoint queue views covering all runtime task indices."""
    for kind, group in ((0, records[:cubes]), (1, records[cubes:])):
        count = counts[kind]
        positions = []
        for record in group:
            if (not all(map(_uint32, record)) or record.end > count or record.begin > record.end or not record.stride
                    or record.ready_depth > MAX_READY_LOOKAHEAD or record.wait_mode not in (WAIT_HEAD, RESCAN_WINDOW)
                    or (record.wait_mode == RESCAN_WINDOW and not record.poll_interval_us)):
                raise ValueError("Invalid worker queue view or ready/wait policy")
            positions.extend(range(record.begin, record.end, record.stride))
        if len(positions) != count or set(positions) != set(range(count)):
            raise ValueError("Worker queues must cover every original index exactly once")


def encode_queues(cores: CoreSpec, counts: tuple[int, int], records: tuple[QueueView, ...], *,
                  layout: int, splits: tuple[int, ...] = (), depths: tuple[int, ...] = (),
                  fifo_begins: tuple[int, ...] = ()) -> bytes:
    """Validate all views and emit the current little-endian queue ABI."""
    if len(counts) != 2 or not all(map(_uint32, counts)):
        raise ValueError("Expected two uint32 task counts")
    if layout not in EXPLICIT_QUEUE_LAYOUTS:
        raise ValueError("Unknown worker queue layout")
    if len(records) != cores.num_cube_cores + cores.num_vector_cores:
        raise ValueError("Worker queue count does not match runtime resources")
    _validate_queue_views(counts, records, cores.num_cube_cores)
    data = b"".join(struct.pack("<6I", *record) for record in records)
    if layout >= SPLIT_QUEUE_LAYOUT:
        data += _encode_splits(records, splits)
    if layout >= PRIORITY_QUEUE_LAYOUT:
        if len(depths) != len(records) or any(
            not _uint32(depth) or not 1 <= depth <= MAX_READY_LOOKAHEAD for depth in depths
        ):
            raise ValueError("One valid candidate depth is required for each worker")
        data += struct.pack(f"<{len(depths)}I", *depths)
    if layout == FIFO_CANDIDATE_QUEUE_LAYOUT:
        data += _encode_fifo(records, splits, fifo_begins)
    return data


def _encode_fifo(records, splits, fifo_begins):
    """Require the FIFO suffix to stay within its own candidate queue."""
    if len(fifo_begins) != len(records) or any(
        not _uint32(fifo) or not split <= fifo <= record.end
        for record, split, fifo in zip(records, splits, fifo_begins)
    ):
        raise ValueError("Candidate FIFO must be within the candidate queue")
    return struct.pack(f"<{len(fifo_begins)}I", *fifo_begins)


def _encode_splits(records, splits):
    """Split views require contiguous queues for rescan."""
    if len(splits) != len(records):
        raise ValueError("One queue split is required for each worker")
    for record, split in zip(records, splits):
        if not _uint32(split) or not record.begin <= split <= record.end:
            raise ValueError("Queue split must be within the worker queue")
        if split < record.end and (record.stride != 1 or record.wait_mode != RESCAN_WINDOW):
            raise ValueError("Candidate tasks require contiguous indices and periodic rescan")
    return struct.pack(f"<{len(splits)}I", *splits)

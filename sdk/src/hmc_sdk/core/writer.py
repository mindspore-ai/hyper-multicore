# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Compile component-selected batches into an immutable static queue plan."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import islice

from .graph import ComputeGraph, OperatorNode

Events = int | None | Iterable[int | None]


def _uint(value: int, limit: int = 1 << 32) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
        raise ValueError(f"Expected an integer in [0, {limit}), got {value!r}")
    return int(value)


def _events(values: Events, count: int, capacity: int) -> tuple[int | None, ...]:
    if values is None or isinstance(values, int):
        return (None if values is None else _uint(values, capacity),) * count
    result = tuple(None if item is None else _uint(item, capacity) for item in islice(values, count + 1))
    if len(result) != count:
        raise ValueError("Event list length must match task count")
    return result


@dataclass(frozen=True)
class TaskSpan:
    """One contiguous batch with implicit zero-based logical task indices."""

    ids: range
    core: int
    opcode: int
    split_value: int
    waits: tuple[int | None, ...]
    signals: tuple[int | None, ...]
    poll_interval_us: int


@dataclass(frozen=True)
class Plan:
    """Static instructions, per-core-type queues and counted event thresholds."""

    spans: tuple[TaskSpan, ...]
    workers: tuple[tuple[int, int], ...]
    queues: tuple[tuple[int, tuple[int, ...]], ...]
    thresholds: tuple[tuple[int, int], ...]


def _check_progress(plan: Plan) -> None:
    """Simulate strided FIFO workers, waking readers only after the last producer."""
    workers = dict(plan.workers)
    remaining = dict(plan.thresholds)
    events = [pair for span in plan.spans for pair in zip(span.waits, span.signals)]
    ready = deque()
    blocked = defaultdict(list)
    for core, queue in plan.queues:
        width = workers[core]
        for lane in range(min(width, len(queue))):
            ready.append(deque(queue[lane::width]))
    completed = 0
    while ready:
        lane = ready.popleft()
        while lane:
            task = lane[0]
            wait, signal = events[task]
            if wait is not None:
                if wait not in remaining:
                    raise ValueError(f"Missing producer for event {wait}")
                if remaining[wait]:
                    blocked[wait].append(lane)
                    break
            lane.popleft()
            completed += 1
            if signal is not None:
                remaining[signal] -= 1
                if not remaining[signal]:
                    ready.extend(blocked.pop(signal, ()))
    if completed != len(events):
        raise ValueError("Unreachable tasks in static queues or cyclic event dependencies")


class PlanWriter:
    """Record batches within a fixed task and event budget for one compilation."""

    def __init__(self, workers: Mapping[int, int], task_capacity: int, event_capacity: int) -> None:
        """Set fixed limits for a single plan."""
        self._workers = {_uint(core): _uint(width) for core, width in workers.items()}
        if not self._workers or not all(self._workers.values()):
            raise ValueError("Worker counts must be positive")
        self._capacity = _uint(task_capacity)
        self._event_capacity = _uint(event_capacity)
        self._queues = {core: [] for core in self._workers}
        self._spans: list[TaskSpan] = []
        self._closed = False

    def _require_open(self) -> None:
        """Do not allow a retained builder to alter a finalized schedule."""
        if self._closed:
            raise RuntimeError("Plan writer already finalized")

    @property
    def spans(self) -> tuple[TaskSpan, ...]:
        """Return a snapshot for component-specific queue placement."""
        return tuple(self._spans)

    @property
    def count(self) -> int:
        """Return the number of emitted tasks."""
        return self._spans[-1].ids.stop if self._spans else 0

    def emit(self, core: int, opcode: int, count: int, split_value: int, *,
             waits: Events = None, signals: Events = None, poll_interval_us: int = 0) -> TaskSpan:
        """Append a batch with scalar or per-task event IDs and return its span."""
        self._require_open()
        if _uint(core) not in self._workers:
            raise ValueError(f"Unavailable worker type {core}")
        if not _uint(count) or self.count + count > self._capacity:
            raise ValueError("Invalid batch size or exceeded task capacity")
        span = TaskSpan(range(self.count, self.count + count), core, _uint(opcode), _uint(split_value),
                        _events(waits, count, self._event_capacity), _events(signals, count, self._event_capacity),
                        _uint(poll_interval_us))
        self._queues[core].extend(span.ids)
        self._spans.append(span)
        return span

    def reorder(self, core: int, ids: Iterable[int]) -> None:
        """Accept only exact permutations of this worker type's task IDs."""
        self._require_open()
        queue = [_uint(task) for task in islice(ids, self.count + 1)]
        if core not in self._queues or sorted(queue) != sorted(self._queues[core]):
            raise ValueError("Reordering must preserve queue membership and multiplicity")
        self._queues[core] = queue

    def finalize(self) -> Plan:
        """Freeze the queues and verify the completion of every local task."""
        self._require_open()
        self._closed = True
        if self.count != self._capacity:
            raise ValueError("Incomplete task coverage")
        triggers = Counter(event for span in self._spans for event in span.signals if event is not None)
        queues = tuple((core, tuple(queue)) for core, queue in self._queues.items())
        plan = Plan(self.spans, tuple(self._workers.items()), queues, tuple(triggers.items()))
        _check_progress(plan)
        return plan


def compile_plan(graph: ComputeGraph, builder: Callable[[OperatorNode, PlanWriter], None], *,
                 workers: Mapping[int, int], event_capacity: int) -> Plan:
    """Invoke a caller-selected builder once per node after split propagation."""
    nodes = graph.topological_sort()
    writer = PlanWriter(workers, sum(_uint(node.task_num) for node in nodes), event_capacity)
    for node in nodes:
        start = writer.count
        builder(node, writer)
        if writer.count - start != node.task_num:
            raise ValueError(f"Incorrect task count for node {node.name}")
    return writer.finalize()

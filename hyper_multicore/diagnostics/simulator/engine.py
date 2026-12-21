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
"""Simulate explicit worker queues and counted events, independent of operator semantics."""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import ceil, isfinite

from .worker import windows, worker


@dataclass
class TaskPlan:
    """Rank-local graph and service times in microseconds, reused across queue proposals.

    Each signal targets the local rank unless remote specifies another receiver.
    A producer contributes one credit unless overridden, including zero for skipped sends.
    External events use fixed release times relative to this rank's entry.
    """

    durations: dict[int, float]
    deps: dict[int, tuple[int, ...]]
    thresholds: list[int]
    signals: dict[int, int]
    ready: dict[tuple, float]
    gaps: dict[tuple, float] = field(default_factory=dict)
    remote: dict[int, int] = field(default_factory=dict)
    credits: dict[int, int] = field(default_factory=dict)
    fixed: dict[int, float] = field(default_factory=dict)
    delays: dict[int, float] = field(default_factory=dict)
    consumers: dict[int, list[int]] = field(init=False)

    def __post_init__(self) -> None:
        self.consumers = {}
        for tid, events in self.deps.items():
            for event in events:
                self.consumers.setdefault(event, []).append(tid)


@dataclass
class Timeline:
    """Task spans and causal predecessors in rank-local time, with group entry offset."""

    spans: dict
    owners: dict
    parent: dict
    waits: list
    remote_parent: dict
    entry_us: float
    releases: dict


class _RankState:
    """Mutable event calendar scoped to a single candidate."""

    def __init__(self, plan: TaskPlan, queues: list, poll: float, *,
                 rank: int, entry: float, adjustments: dict) -> None:
        """Initialize credits and physical owners from the candidate queues."""
        if not isfinite(poll) or poll < 0:
            raise ValueError("Invalid polling interval")
        self.plan = plan
        self.rank = rank
        self.entry = entry
        self.adjustments = adjustments
        self.remote_parent = {}
        self.lanes = {worker(q): windows(q) for q in queues if q["tasks"]}
        self.owners = {i: worker(q) for q in queues for i in q["tasks"]}
        if self.owners.keys() != plan.deps.keys() or sum(len(q["tasks"]) for q in queues) != len(self.owners):
            raise ValueError("Every task must have exactly one owner")
        if len(self.lanes) != sum(bool(q["tasks"]) for q in queues) or self.lanes.keys() - plan.ready.keys():
            raise ValueError("Expected distinct workers with known entry times")
        self.poll = poll
        self.remaining = list(plan.thresholds)
        self.pending = {i: len(events) for i, events in plan.deps.items()}
        self.calendar = None
        self.blocked = {}
        self.previous = {}
        self.released = {}
        self.releases = {}
        self.parent = {}
        self.spans = {}
        self.waits = []

    def release(self, now: float, event: int, producer: int | tuple | None) -> None:
        """Only the last satisfied dependency wakes the consumer."""
        self.releases[event] = (now - self.entry, producer)
        for tid in self.plan.consumers[event]:
            self.pending[tid] -= 1
            if self.pending[tid]:
                continue
            self.released[tid] = (now, producer)
            lane = self.owners[tid]
            if lane in self.blocked:
                since = self.blocked.pop(lane)
                wake = since + ceil((now - since) / self.poll) * self.poll if self.poll else now
                heappush(self.calendar, (wake, 2, self.rank, lane, since))

    def start(self, now: float, lane: tuple, since: float) -> None:
        """Consume one ready slot or sleep until a dependency changes."""
        for window in self.lanes[lane]:
            tid = window.select(self.pending)
            if tid is not None:
                break
        else:
            if any(w.head < len(w.tasks) for w in self.lanes[lane]):
                self.blocked[lane] = since
            return
        if now > since:
            self.waits.append((lane, since - self.entry, now - since, tid))
        available, predecessor = self.released.get(tid, (-1, None))
        if available > since and isinstance(predecessor, tuple):
            self.remote_parent[tid] = predecessor
            predecessor = None
        self.parent[tid] = predecessor if available > since else self.previous.get(lane)
        self.previous[lane] = tid
        duration = self.plan.durations[tid]
        if self.adjustments:
            duration *= self.adjustments.get((self.rank, tid), 1.0)
        self.spans[tid] = now - self.entry, duration
        heappush(self.calendar, (now + duration, 0, self.rank, tid, 0))

    def finish(self, now: float, tid: int, states: list) -> None:
        """Publish the final credit to its consumer rank and advance this lane."""
        event = self.plan.signals.get(tid)
        count = self.plan.credits.get(tid, 1)
        if count and event is not None:
            rank = self.plan.remote.get(tid, self.rank)
            dest = states[rank]
            dest.remaining[event] -= count
            if dest.remaining[event] == 0:
                origin = tid if rank == self.rank else (self.rank, tid)
                when = now + dest.plan.delays.get(event, 0)
                heappush(self.calendar, (when, 1, rank, event, origin))
        lane = self.owners[tid]
        when = now + self.plan.gaps.get(lane, 0)
        heappush(self.calendar, (when, 2, self.rank, lane, when))

    def seed(self, calendar: list) -> None:
        """Publish initial queue availability and prologue events on the EP clock."""
        self.calendar = calendar
        for lane in self.lanes:
            when = self.entry + self.plan.ready[lane]
            heappush(calendar, (when, 2, self.rank, lane, when))
        for event, when in self.plan.fixed.items():
            heappush(calendar, (self.entry + when, 1, self.rank, event, None))

    def result(self) -> Timeline:
        """Return times relative to this rank's entry, retaining the group clock offset."""
        if len(self.spans) != len(self.pending):
            raise ValueError(f"schedule stalled with {len(self.pending) - len(self.spans)} tasks remaining")
        return Timeline(self.spans, self.owners, self.parent, self.waits, self.remote_parent, self.entry, self.releases)


def execute(plans: list[TaskPlan], queues: list, entries: list[float], *,
            poll_us: float = 10, adjustments: dict | None = None) -> list[Timeline]:
    """Finish sends, publish completed credits, then poll workers on a shared clock."""
    states = [_RankState(plan, layout, poll_us, rank=rank, entry=entry, adjustments=adjustments or {})
              for rank, (plan, layout, entry) in enumerate(zip(plans, queues, entries, strict=True))]
    calendar = []
    for state in states:
        state.seed(calendar)
    while calendar:
        now, kind, rank, key, arg = heappop(calendar)
        state = states[rank]
        if kind == 0:
            state.finish(now, key, states)
        elif kind == 1:
            state.release(now, key, arg)
        else:
            state.start(now, key, arg)
    return [state.result() for state in states]

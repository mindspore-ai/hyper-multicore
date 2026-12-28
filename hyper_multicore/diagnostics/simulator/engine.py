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
    idle: dict[tuple, dict] = field(default_factory=dict)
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
    last_event: dict
    queues: list


def _poll_intervals(lanes, poll):
    """Expand a scalar period or check the complete per-kind map."""
    intervals = poll.values() if isinstance(poll, dict) else (poll,)
    if any(not isfinite(value) or value < 0 for value in intervals):
        raise ValueError("Invalid polling interval")
    if isinstance(poll, dict) and any(kind not in poll for kind, _ in lanes):
        raise ValueError("Missing polling interval for an active worker kind")
    return {lane: poll[lane[0]] if isinstance(poll, dict) else poll for lane in lanes}


class _RankState:
    """Mutable event calendar scoped to a single candidate."""

    def __init__(self, plan: TaskPlan, queues: list, poll: float | dict[str, float], *,
                 rank: int, entry: float, adjustments: dict, transit_us: dict) -> None:
        """Initialize credits and physical owners from the candidate queues."""
        self.plan = plan
        self.rank = rank
        self.entry = entry
        self.adjustments = adjustments
        self.transit_us = transit_us
        self.remote_parent = {}
        self.queues = queues
        self.lanes = {worker(q): windows(q) for q in queues if q["tasks"]}
        self.owners = {i: worker(q) for q in queues for i in q["tasks"]}
        if self.owners.keys() != plan.deps.keys() or sum(len(q["tasks"]) for q in queues) != len(self.owners):
            raise ValueError("Every task must have exactly one owner")
        if len(self.lanes) != sum(bool(q["tasks"]) for q in queues) or self.lanes.keys() - plan.ready.keys():
            raise ValueError("Expected distinct workers with known entry times")
        self.poll = _poll_intervals(self.lanes, poll)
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
            self.released[tid] = (now, event)
            lane = self.owners[tid]
            if lane in self.blocked:
                since = self.blocked.pop(lane)
                interval = self.poll[lane]
                wake = since + ceil((now - since) / interval) * interval if interval else now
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
        available, event = self.released.get(tid, (-1, None))
        predecessor = self.releases[event][1] if event is not None else None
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

    def deliver(self, now: float, tid: int, states: list) -> None:
        """Decrement at arrival so a slower earlier sender can supply the final credit."""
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

    def finish(self, now: float, tid: int, states: list) -> None:
        """A residual flight time delays the remote signal without occupying the issuer."""
        delay = self.transit_us.get((self.rank, tid), 0)
        if delay:
            heappush(self.calendar, (now + delay, -1, self.rank, tid, 0))
        else:
            self.deliver(now, tid, states)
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
        last_event = {tid: event for tid, (_, event) in self.released.items()}
        return Timeline(self.spans, self.owners, self.parent, self.waits, self.remote_parent,
                        self.entry, self.releases, last_event, self.queues)


def _validate_transit(plans, transit_us):
    """Only a remote credit can have a flight time."""
    for (src, tid), delay in transit_us.items():
        if (not 0 <= src < len(plans) or tid not in plans[src].signals or plans[src].remote.get(tid, src) == src
                or not isfinite(delay) or delay < 0):
            raise ValueError("Expected a nonnegative delay for a remote signal")


def execute(plans: list[TaskPlan], queues: list, entries: list[float], *,
            poll_us: float | dict[str, float] = 10, adjustments: dict | None = None,
            transit_us: dict[tuple[int, int], float] | None = None) -> list[Timeline]:
    """Apply optional residual arrival delays keyed by (source rank, issuing task)."""
    _validate_transit(plans, transit_us or {})
    states = [_RankState(plan, layout, poll_us, rank=rank, entry=entry, adjustments=adjustments or {},
                         transit_us=transit_us or {})
              for rank, (plan, layout, entry) in enumerate(zip(plans, queues, entries, strict=True))]
    calendar = []
    for state in states:
        state.seed(calendar)
    while calendar:
        now, kind, rank, key, arg = heappop(calendar)
        state = states[rank]
        if kind == -1:
            state.deliver(now, key, states)
        elif kind == 0:
            state.finish(now, key, states)
        elif kind == 1:
            state.release(now, key, arg)
        else:
            state.start(now, key, arg)
    return [state.result() for state in states]

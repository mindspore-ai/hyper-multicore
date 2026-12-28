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
"""Opt-in queue timing probes. Never change the default simulator or the device plan."""
from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import accumulate
from math import isfinite

from .analysis import critical_path
from .communication.group import ReplayGroup
from .engine import execute
from .metrics import union


def _coverage(intervals):
    """Integrate a local activity mask once for many task intervals."""
    spans = union(intervals)
    starts = [a for a, _ in spans]
    prefix = list(accumulate((b - a for a, b in spans), initial=0.0))

    def _at(time):
        index = bisect_right(starts, time)
        return prefix[index] - max(0.0, spans[index - 1][1] - time) if index else 0.0

    return _at


def exposure(runs: list, transfers: list) -> dict:
    """Fraction of each local compute task overlapping a remote transfer issued here."""
    result = {}
    for rank, run in enumerate(runs):
        remote = {i for i, peers in transfers[rank].payloads.items()
                  if any(peer != rank and size for peer, size in peers)}
        active = _coverage((run.spans[i][0], sum(run.spans[i])) for i in remote)
        for i, (start, cost) in run.spans.items():
            if cost > 0 and i not in transfers[rank].payloads:
                result[rank, i] = min(1.0, max(0.0, (active(start + cost) - active(start)) / cost))
    return result


def _finish(runs):
    return max(run.entry_us + max(map(sum, run.spans.values())) for run in runs)


@dataclass(frozen=True)
class LinkScenario:
    """Residual signal latency and an optional ceiling on issuer throughput (decimal GB/s)."""

    latency_us: float = 0
    gb_per_s: float | None = None

    def __post_init__(self):
        if not isfinite(self.latency_us) or self.latency_us < 0:
            raise ValueError("Signal delay must be finite and nonnegative")
        if self.gb_per_s is not None and (not isfinite(self.gb_per_s) or self.gb_per_s <= 0):
            raise ValueError("Bandwidth must be positive and finite")

    def bind(self, group: ReplayGroup) -> tuple[list, dict]:
        """Charge physical payloads to the issuer once and propagate credits separately."""
        plans, delays = [], {}
        if self.gb_per_s and any(not sample.payloads for sample in group.traffic.samples):
            raise ValueError("Bandwidth sensitivity requires measured remote payloads")
        for rank, plan in enumerate(group.plans):
            costs = plan.durations.copy()
            for tid, peer in plan.remote.items():
                if peer != rank and tid in plan.signals and plan.credits.get(tid, 1):
                    delays[rank, tid] = self.latency_us
            if self.gb_per_s:
                for tasks in group.traffic.issued[rank].values():
                    for tid, size in tasks:
                        costs[tid] = max(costs[tid], size / (1000 * self.gb_per_s))
            plans.append(replace(plan, durations=costs))
        return plans, delays


class Probes:
    """Hold measured service fixed except for the explicitly varied factor."""

    def __init__(self, group: ReplayGroup, queues: list, *, stress: float = 0.1, polls: tuple = (0, 20),
                 link: LinkScenario | None = None) -> None:
        """Calibrate transfer response and compute exposure solely on the control."""
        if not isfinite(stress) or not 0 < stress < 1:
            raise ValueError("Overlap sensitivity must be between zero and one")
        self.group = group
        self.stress = stress
        self.polls = polls
        control, _, _ = group.run(queues, baseline=True)
        self.reference = exposure(control, group.traffic.samples)
        self.path = critical_path(dict(enumerate(control)))
        self.link = link.bind(group) if link else ([], {})

    def run(self, queues: list) -> dict:
        """Return queue completion scenarios, in microseconds, on a shared clock."""
        group = self.group
        initial, corrected, changes = group.run(queues, baseline=False)
        current = exposure(initial, group.traffic.samples)
        delta = {k: self.stress * (v - self.reference[k]) for k, v in current.items()
                 if abs(v - self.reference[k]) > 1e-9}
        result = {"fixed": _finish(initial), "traffic": _finish(corrected)}
        for poll in self.polls:
            result[f"poll_{poll}"] = _finish(execute(group.plans, queues, group.entries, poll_us=poll))
        if group.aligned:
            result["equal_entry"] = _finish(execute(group.plans, queues, [0.0] * len(group.entries)))
        for name, sign in (("overlap_plus", 1), ("overlap_minus", -1)):
            ratios = {k: 1 + sign * value for k, value in delta.items()}
            result[name] = _finish(execute(group.plans, queues, group.entries, adjustments=ratios))
        plans, delays = self.link
        if plans:
            result["link"] = _finish(execute(plans, queues, group.entries, transit_us=delays))
        path = critical_path(dict(enumerate(initial)))
        return {"finish_us": result, "transfer_curves": len(group.traffic.curves),
                "critical_path_changed": self.path != path, "last_task": path[-1],
                "adjusted_transfers": len(changes), "changed_overlap_tasks": len(delta),
                "stress": self.stress}

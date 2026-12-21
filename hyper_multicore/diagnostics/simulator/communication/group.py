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
"""Propagate counted events and account for changes to transfer concurrency."""
from collections import Counter

from ..engine import TaskPlan, Timeline, execute
from .traffic import Traffic, Transfers


def _check_credits(group):
    """Validate fan-in against the receiver rather than the local sender."""
    arrivals = Counter()
    for src, plan in enumerate(group):
        for tid, event in plan.signals.items():
            dst = plan.remote.get(tid, src)
            arrivals[dst, event] += plan.credits.get(tid, 1)
    for rank, plan in enumerate(group):
        for event in plan.consumers:
            count = arrivals.pop((rank, event), 0)
            expected = 0 if event in plan.fixed else plan.thresholds[event]
            if count != expected:
                raise ValueError(f"EP rank {rank} event {event} receives {count} of {expected} credits")
    if arrivals:
        raise ValueError("Remote event has no destination consumer")


class ReplayGroup:
    """One rank-ordered group with fixed clock offsets and service measurements."""

    def __init__(self, plans: list[TaskPlan], transfers: list[Transfers], entries: list[float], *,
                 aligned: bool) -> None:
        """Check incoming credits once for all candidate schedules."""
        _check_credits(plans)
        self.plans = plans
        self.aligned = aligned
        self.entries = entries
        self.traffic = Traffic(transfers, entries)

    def run(self, queues: list, *, baseline: bool) -> tuple[list[Timeline], list[Timeline], dict]:
        """Apply at most one relative correction to measured service on aligned clocks."""
        initial = execute(self.plans, queues, self.entries)
        if baseline and self.aligned and self.traffic.classes:
            self.traffic.calibrate(initial)
        changes = {} if baseline or not self.aligned else self.traffic.adjustments(initial)
        if not changes:
            return initial, initial, {}
        corrected = execute(self.plans, queues, self.entries, adjustments=changes)
        return initial, corrected, changes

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
"""Rank-local MegaMoE event tables and communication coverage. All times are in microseconds."""
from collections import defaultdict

from hyper_multicore.diagnostics.simulator.metrics import difference, internal_gaps, intersection, resources, union
from hyper_multicore.diagnostics.simulator.worker import worker, worker_lane
from .replay import Replay
from .transport import DISPATCH
from .profile import INVALID, Sample, dependencies


def overlap(sample: Sample, spans: dict, owners: dict) -> dict:
    """Wall time of communication tasks, including local work, relative to active Cubes."""
    communication, cube = [], []
    for tid, (start, duration) in spans.items():
        if sample.tasks[tid]["stage"] in (*DISPATCH, "combine"):
            communication.append((start, start + duration))
        elif owners[tid][0] == "aic":
            cube.append((start, start + duration))
    active = union(communication)
    return {"active_us": sum(b - a for a, b in active),
            "overlap_cube_us": sum(b - a for a, b in intersection(active, cube)),
            "outside_cube_us": sum(b - a for a, b in difference(active, cube))}


def _tasks(sample, spans, owners):
    """Build ordered spans and gaps between consecutive tasks on each worker."""
    lanes = defaultdict(list)
    for tid, (start, duration) in spans.items():
        lanes[owners[tid]].append((start, start + duration, tid))
    tasks, idle = [], []
    for owner, slots in lanes.items():
        group, core = worker_lane(owner)
        last = previous = None
        for start, end, tid in sorted(slots):
            info = sample.tasks[tid]
            tasks.append({"task": tid, "stage": info["stage"], "expert": info["expert"], "group": group,
                          "core": core, "start": start, "end": end, "requires": dependencies(info),
                          "trigger": info["trigger_event"]})
            if last is not None and start > last:
                idle.append({"group": group, "core": core, "start": last, "end": start,
                             "previous": previous, "following": tid})
            last, previous = end, tid
    return tasks, idle


def event_table(sample: Sample, run: Replay | None = None) -> dict:
    """Expose physical task intervals and counters. Release timestamps exist only in simulation."""
    if run is None:
        owners = {t: worker(q) for q in sample.plan["queues"] for t in q["tasks"]}
        spans, fixed = sample.spans, sample.fixed
    else:
        owners, spans, fixed = run.owners, run.spans, run.fixed
    tasks, idle = _tasks(sample, spans, owners)
    if run and run.inferred_signals:
        for task in tasks:
            if task["task"] in run.inferred_signals:
                task["inferred_trigger"] = run.inferred_signals[task["task"]]
    counters = sample.plan["event_triggers"]
    events = {i: {"threshold": count} for i, count in enumerate(counters) if count and i not in (0, INVALID)}
    if run is not None:
        for event, (time, producer) in run.releases.items():
            events.setdefault(event, {}).update(release_us=time, last_credit=producer)
            if producer in run.inferred_signals:
                events[event]["inferred"] = True
    return {"labels": sample.labels, "events": events, "tasks": tasks, "idle": idle, "fixed": fixed or []}


def observed(sample: Sample) -> dict:
    """Summarize measured service separately from the replay."""
    owners = {t: worker(q) for q in sample.plan["queues"] for t in q["tasks"]}
    stages = defaultdict(list)
    for tid, (start, duration) in sample.spans.items():
        stages[sample.tasks[tid]["stage"]].append((start, start + duration))
    replica = (sample.workload or {}).get("replica_metrics")
    return {**sample.labels, "measured_us": sample.measured_us,
            **({"replica": replica, "plan_sha256": sample.plan["plan_sha256"],
                "measured_queue_end_us": sample.measured_end_us} if replica else {}),
            "resources": resources(sample.spans, owners, sample.measured_us),
            "communication": overlap(sample, sample.spans, owners),
            "internal_gap_us": internal_gaps(sample.tasks, sample.spans, owners),
            "stages": {k: {"tasks": len(spans), "first_us": min(spans)[0], "last_us": max(b for _, b in spans),
                           "coverage_us": sum(b - a for a, b in union(spans))} for k, spans in stages.items()}}

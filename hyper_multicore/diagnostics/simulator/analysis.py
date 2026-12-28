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
"""Explain explicit queue replays using the scheduler's actual selection and credit order."""
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator

from .engine import TaskPlan, Timeline
from .metrics import difference, union
from .worker import windows, worker


def critical_path(runs: dict[int, Timeline]) -> list[tuple[int, int]]:
    """Follow one binding chain from the last queue finish on the shared clock."""
    def _completion(node):
        rank, tid = node
        run = runs[rank]
        return run.entry_us + sum(run.spans[tid])

    nodes = ((rank, tid) for rank in sorted(runs) for tid in runs[rank].spans)
    node = max(nodes, key=_completion)
    path = []
    while node is not None:
        path.append(node)
        rank, tid = node
        run = runs[rank]
        previous = run.parent[tid]
        node = run.remote_parent.get(tid) if previous is None else (rank, previous)
    return path[::-1]


def path_summary(runs: dict[int, Timeline]) -> dict:
    """Keep per-window metrics small even when the complete chain is long."""
    path = critical_path(runs)
    rank, tid = path[-1]
    last = runs[rank]
    return {"rank": rank, "task": tid, "end_us": last.entry_us + sum(last.spans[tid]),
            "tasks": len(path), "remote_edges": sum(t in runs[r].remote_parent for r, t in path),
            "service_us": sum(runs[r].spans[t][1] for r, t in path)}


def queue_waits(rank: int, run: Timeline) -> Iterator[dict]:
    """Split worker idle time at the selected task's last release, excluding issue gaps."""
    for lane, since, duration, tid in run.waits:
        event = run.last_event[tid]
        release, source = run.releases[event]
        dependency = min(duration, max(0.0, release - since))
        if isinstance(source, tuple):
            kind, producer = "remote", source
        elif source is not None:
            kind, producer = "local", (rank, source)
        else:
            kind, producer = "fixed", None
        yield {"rank": rank, "worker": lane, "task": tid, "event": event, "kind": kind,
               "producer": producer, "start_us": since + run.entry_us, "release_us": release + run.entry_us,
               "end_us": run.spans[tid][0] + run.entry_us, "dependency_us": dependency,
               "rescan_us": duration - dependency}


def wait_totals(rank: int, run: Timeline) -> dict:
    """Sum worker time, which can overlap across workers."""
    totals = dict.fromkeys(("local", "remote", "fixed", "rescan"), 0.0)
    for wait in queue_waits(rank, run):
        totals[wait["kind"]] += wait["dependency_us"]
        totals["rescan"] += wait["rescan_us"]
    return totals


def analyze_group(runs: dict[int, Timeline]) -> dict:
    """Associate waits with final credit producers, preserving overlapping intervals."""
    path = critical_path(runs)
    members = set(path)
    waits = []
    by_producer = defaultdict(list)
    for rank, run in runs.items():
        for wait in queue_waits(rank, run):
            waits.append(wait)
            if wait["producer"] is not None and wait["dependency_us"] > 0:
                by_producer[wait["producer"]].append(wait)
    impacts = []
    for node, rows in by_producer.items():
        intervals = union([(w["start_us"], w["release_us"]) for w in rows])
        impacts.append({"producer": node, "on_path": node in members, "tasks": len(rows),
                        "workers": len({(w["rank"], w["worker"]) for w in rows}),
                        "worker_us": sum(w["dependency_us"] for w in rows),
                        "union_us": sum(end - start for start, end in intervals)})
    return {"critical_path": _steps(runs, path, waits), "waits": waits, "producer_impacts": impacts}


def _steps(runs, path, waits):
    """Classify the incoming edge of each path node using the selected task's actual wait."""
    blocked = {(w["rank"], w["task"]): w for w in waits}
    steps = []
    for rank, tid in path:
        run = runs[rank]
        start, duration = run.spans[tid]
        wait = blocked.get((rank, tid))
        edge = wait["kind"] if wait else ("worker" if run.parent[tid] is not None else "entry")
        steps.append({"rank": rank, "task": tid, "worker": run.owners[tid],
                      "start_us": start + run.entry_us, "duration_us": duration,
                      "edge": edge, "event": wait["event"] if wait else None})
    return steps


def worker_intervals(plan: TaskPlan, run: Timeline) -> list[dict]:
    """Exclude issue spacing. Remaining holes can contain dependency waits."""
    rows = []
    finish = max(map(sum, run.spans.values()))
    for queue in run.queues:
        lane = worker(queue)
        start = plan.ready.get(lane)
        busy = [run.spans[i] for i in queue["tasks"]]
        occupied = [(t, t + duration + plan.gaps.get(lane, 0)) for t, duration in busy]
        idle = difference([(start, finish)], occupied) if start is not None and start < finish else []
        rows.append({"worker": lane, "tasks": len(busy), "service_us": sum(d for _, d in busy),
                     "baseline_idle": plan.idle.get(lane),
                     "idle_us": [[a + run.entry_us, b + run.entry_us] for a, b in idle]})
    return rows


def _window_times(queue, spans, ready, gap):
    """A slot can first be scanned after every task before its lookahead range has retired."""
    for window in windows(queue):
        earliest = ready
        for index, tid in enumerate(window.tasks):
            if index >= window.depth:
                prior = window.tasks[index - window.depth]
                earliest = max(earliest, sum(spans[prior]) + gap)
            yield tid, earliest


def task_delays(run: Timeline, ready: dict, gaps: dict) -> dict:
    """Partition ready-to-start time after worker entry into window, busy and residual time."""
    result = {}
    for queue in run.queues:
        if not queue["tasks"]:
            continue
        lane = worker(queue)
        admission = _window_times(queue, run.spans, ready[lane], gaps.get(lane, 0))
        ordered = sorted(admission, key=lambda item: run.spans[item[0]][0])
        starts, busy = [], [0.0]
        for tid, visible in ordered:
            start, duration = run.spans[tid]
            event = run.last_event.get(tid)
            release = run.releases[event][0] if event is not None else None
            runnable = ready[lane] if release is None else max(ready[lane], release)
            # Adding and subtracting the group offset can round the same instant differently.
            runnable = min(start, runnable)
            eligible = min(start, max(runnable, visible))
            # Prefix sums count only actual work, even if other tasks were blocked in between.
            index = bisect_right(starts, eligible)
            occupied = busy[-1] - busy[index]
            if index:
                previous = ordered[index - 1][0]
                occupied += max(0.0, sum(run.spans[previous]) - eligible)
            occupied = min(start - eligible, max(0.0, occupied))
            result[tid] = {"last_event": event, "release_us": None if release is None else release + run.entry_us,
                           "worker_ready_us": ready[lane] + run.entry_us, "window_open_us": visible + run.entry_us,
                           "outside_window_us": eligible - runnable,
                           "ready_busy_us": occupied, "other_ready_us": start - eligible - occupied}
            starts.append(start)
            busy.append(busy[-1] + duration)
    return result

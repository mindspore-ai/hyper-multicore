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
"""Correlate task_unfenced records with a single explicit host plan."""
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
import math
import re
from pathlib import Path
from statistics import median

from hyper_multicore.diagnostics.simulator.worker import worker


INVALID = 0xFFFFFFFF


def read_json(path: str | Path) -> dict:
    """Read raw or gzipped trace and plan files."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def dependencies(task: dict) -> tuple[int, ...]:
    """Normalize event pairs and the no-dependency sentinel."""
    events = task.get("dependent_events", [task.get("dependent_event")])
    return tuple(e for e in events if e not in (0, INVALID))


def _groups(path, phase, invocation):
    """Check for record loss and select one launch before interpreting task IDs."""
    manifest = Path(path).with_name("manifest.json")
    trace = read_json(path)
    metadata = [trace.get("megaKernelCycleTrace", {})]
    if manifest.exists():
        metadata.append(read_json(manifest)["metadata"])
    for meta in metadata:
        if meta.get("droppedRecordCount"):
            raise ValueError("Incomplete profile: dropped records")
    invocations = trace.get("megaKernelCycleTrace", {}).get("invocations", [])
    details = {item["invocationId"]: item for item in invocations}
    groups = _group_events(trace["traceEvents"], phase, invocation)
    for (_, index, direction), events in groups.items():
        info = details.get(index, {})
        if info.get("droppedRecordCount"):
            raise ValueError("Incomplete profile: dropped records")
        plan_id = info.get("executionPlanId")
        plan = trace.get("executionPlans", {}).get(plan_id)
        if plan_id is not None and (not plan or plan["schedule"]["phase"] != direction):
            raise ValueError(f"Missing or inconsistent execution plan for invocation {index}")
        yield sorted(events, key=lambda e: e["ts"]), plan, info.get("workload")


def _group_events(events, phase, invocation):
    """Group duration records before resolving their execution plan."""
    groups = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event["args"]
        direction = args.get("phase", args.get("direction"))
        index = args["invocation_id"]
        if (phase is None or direction == phase) and (invocation is None or index == invocation):
            groups[args["rank"], index, direction].append(event)
    return groups


def _labels(record):
    args = record["args"]
    labels = {k: args.get(k) for k in ("rank", "invocation_id", "printed_step", "layer", "microbatch_index")}
    labels["phase"] = args.get("phase", args.get("direction"))
    if labels["printed_step"] is None:
        labels["printed_step"] = args.get("step")
    return labels


def _lane(record):
    args = record["args"]
    return args["core_type"].lower(), args["block_id"]


def _intervals(records):
    """Rejoin the index-prefetch prefix split off by the device trace exporter."""
    prefixes = {}
    origin = records[0]["ts"]
    for record in records:
        tid = record["args"]["task_id"]
        start = record["ts"] - origin
        duration = record["dur"]
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid task timing")
        lane = _lane(record)
        name = re.sub(r"_task[0-9]+$", "", record["name"])
        if name.endswith("Dispatch_IndexPrefetch"):
            if tid in prefixes:
                raise ValueError(f"Duplicate prefetch for task {tid}")
            prefixes[tid] = lane, start, duration
            continue
        if tid in prefixes:
            owner, begin, prefix = prefixes.pop(tid)
            if owner != lane or not math.isclose(begin + prefix, start, abs_tol=1e-6):
                raise ValueError(f"Unmatched prefetch for task {tid}")
            start, duration = begin, prefix + duration
        yield tid, lane, name, start, duration
    if prefixes:
        raise ValueError("Missing Dispatch after index prefetch")


def _measure(records, owners):
    """Exclude queue waits and event bookkeeping from measured service time."""
    spans, fixed = {}, []
    ready = {}
    previous, gaps = {}, defaultdict(list)
    for tid, lane, name, start, duration in _intervals(records):
        if tid == INVALID:
            fixed.append((lane, name, start, duration))
            continue
        if owners.get(tid) != lane:
            raise ValueError(f"Task {tid} on {lane} does not match the captured queue")
        ready.setdefault(lane, start)
        if name.endswith("ReadyQueueWait") or name.endswith(("_WaitDependency", "_TriggerEvent")):
            continue
        if tid in spans:
            raise ValueError(f"Duplicate task {tid} in profile")
        spans[tid] = (start, duration)
        if lane in previous:
            # Long gaps include waits. Estimate the dispatch overhead from adjacent busy slots.
            gap = start - previous[lane]
            if 0 <= gap < 10:
                gaps[lane].append(gap)
        previous[lane] = start + duration
    if spans.keys() != owners.keys():
        raise ValueError(f"Profile missing {len(owners.keys() - spans.keys())} scheduled tasks")
    return spans, ready, fixed, {lane: median(values) for lane, values in gaps.items()}


def _legacy_workload(records, plan):
    # Older traces placed the plan reference on one duration event.
    workload = next((e["args"]["rsi"] for e in records if "rsi" in e["args"]), None)
    if workload is None and plan.get("capture") == "route_rows":
        raise ValueError("Missing schedule invocation metadata")
    if workload is not None and workload["plan_id"] != plan["plan_sha256"]:
        raise ValueError("Trace captured with a different worker plan")
    return workload


@dataclass
class Sample:
    """Service measurements and fixed rank boundary conditions in microseconds."""

    plan: dict
    tasks: dict
    spans: dict
    ready: dict
    fixed: list
    gaps: dict
    measured_us: float
    labels: dict
    workload: dict | None = None

    @classmethod
    def load(cls, plan_path: str | Path, trace_path: str | Path, invocation: int | None = None) -> "Sample":
        """Reject unmatched task ownership, dropped records and ambiguous windows."""
        plan = read_json(plan_path)
        groups = list(_groups(trace_path, plan["schedule"]["phase"], invocation))
        if len(groups) != 1:
            raise ValueError("Select exactly one rank and invocation for this phase")
        records, embedded, workload = groups[0]
        if embedded is not None:
            if embedded["plan_sha256"] != plan["plan_sha256"] or embedded["target"] != plan["target"]:
                raise ValueError("Trace captured with a different worker plan")
            return cls.from_records(embedded, records, workload)
        return cls.from_records(plan, records)

    @classmethod
    def from_records(cls, plan: dict, records: list, workload: dict | None = None) -> "Sample":
        """Bind one sorted invocation to its queue and routing metadata."""
        if plan.get("version") != 1 or plan.get("layout") != "explicit":
            raise ValueError("Expected a schedule v1 explicit plan")
        tasks = {int(i): task for i, task in plan["tasks"].items()}
        owners = {i: worker(q) for q in plan["queues"] for i in q["tasks"]}
        if owners.keys() != tasks.keys() or sum(len(q["tasks"]) for q in plan["queues"]) != len(tasks):
            raise ValueError("Every task must have exactly one owner")
        spans, ready, fixed, gaps = _measure(records, owners)
        elapsed = max(e["ts"] + e["dur"] for e in records) - records[0]["ts"]
        labels = _labels(records[0])
        if workload is None:
            workload = _legacy_workload(records, plan)
        return cls(plan, tasks, spans, ready, fixed, gaps, elapsed, labels, workload)


def load_profile(path: Path, phase: str | None = None, invocation: int | None = None) -> tuple[list, list]:
    """Read a trace or capture tree. Keep observations without a plan out of simulation."""
    paths = [path]
    if path.is_dir():
        paths = sorted(p for p in path.rglob("trace.json*") if p.name in ("trace.json", "trace.json.gz"))
    samples, observations = [], []
    for source in paths:
        for events, plan, workload in _groups(source, phase, invocation):
            if plan is None:
                counts = defaultdict(int)
                for event in events:
                    counts[re.sub(r"_task[0-9]+$", "", event["name"])] += 1
                elapsed = max(e["ts"] + e["dur"] for e in events) - events[0]["ts"]
                observations.append({**_labels(events[0]), "measured_us": elapsed, "counts": dict(counts)})
            else:
                samples.append(Sample.from_records(plan, events, workload))
    if not samples and not observations:
        raise ValueError("No matching task invocations")
    return samples, observations

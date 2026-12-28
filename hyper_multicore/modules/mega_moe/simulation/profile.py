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
from collections.abc import Iterator
from dataclasses import dataclass
import gzip
import json
import math
import re
from pathlib import Path
from statistics import median

from hyper_multicore.diagnostics.simulator.worker import worker
from .replica import bind_replica, replica_metrics
from .samples import window_key


INVALID = 0xFFFFFFFF


def read_json(path: str | Path) -> dict:
    """Read raw or gzipped trace and plan files."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def dependencies(task: dict) -> tuple[int, ...]:
    """Normalize event pairs and the no-dependency sentinel."""
    events = task.get("dependent_events", [task.get("dependent_event")])
    return tuple(e for e in events if e not in (0, INVALID))


def _metadata(path, trace):
    """Validate invocation identities and context shared by a trace and its optional manifest."""
    manifest = Path(path).with_name("manifest.json")
    metadata = [trace.get("megaKernelCycleTrace", {})]
    if manifest.exists():
        metadata.append(read_json(manifest)["metadata"])
    context = {}
    for meta in metadata:
        if meta.get("droppedRecordCount"):
            raise ValueError("Incomplete profile: dropped records")
        for key in ("job_id", "recovery_attempt", "ep_members"):
            if key in meta and context.setdefault(key, meta[key]) != meta[key]:
                raise ValueError(f"Conflicting {key} in trace and manifest")
    invocations = metadata[0].get("invocations", [])
    details = {item["invocationId"]: item for item in invocations}
    if len(details) != len(invocations):
        raise ValueError("Duplicate invocation ID in trace metadata")
    return details, context


def _groups(path, phase, invocation):
    """Check for record loss and select one launch before interpreting task IDs."""
    trace = read_json(path)
    details, context = _metadata(path, trace)
    groups = _group_events(trace["traceEvents"], phase)
    counts = defaultdict(int)
    for rank, index, direction in sorted(groups):
        events = sorted(groups[rank, index, direction], key=lambda e: e["ts"])
        key = rank, window_key(_labels(events[0]))
        ordinal = counts[key]
        counts[key] += 1
        if invocation is not None and index != invocation:
            continue
        events[0]["args"].update(context, occurrence=ordinal)
        info = details.get(index, {})
        if "idleWorkerEntryUs" in info:
            events[0]["args"]["idleWorkerEntryUs"] = info["idleWorkerEntryUs"]
        if info.get("droppedRecordCount"):
            raise ValueError("Incomplete profile: dropped records")
        plan_id = info.get("executionPlanId")
        plan = trace.get("executionPlans", {}).get(plan_id)
        if plan_id is not None and (not plan or plan["schedule"]["phase"] != direction):
            raise ValueError(f"Missing or inconsistent execution plan for invocation {index}")
        yield events, plan, info.get("workload")


def _group_events(events, phase):
    """Group duration records before resolving their execution plan."""
    groups = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event["args"]
        direction = args.get("phase", args.get("direction"))
        index = args["invocation_id"]
        if phase is None or direction == phase:
            groups[args["rank"], index, direction].append(event)
    return groups


def _labels(record):
    args = record["args"]
    labels = {k: args.get(k) for k in ("rank", "invocation_id", "printed_step", "layer", "microbatch_index")}
    labels.update({k: args[k] for k in ("job_id", "recovery_attempt", "ep_members", "occurrence") if k in args})
    labels["chunk"] = args.get("chunk", args.get("chunk_id"))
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


def _idle_entries(record, ready):
    """Read optional hardware entries for slots with no task records."""
    idle = {}
    for kind, index, entry in record["args"].get("idleWorkerEntryUs", ()):
        if (kind, index) in ready or (kind, index) in idle or not math.isfinite(entry):
            raise ValueError("Invalid idle worker entry")
        idle[kind, index] = entry
    return idle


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


def _bind_workload(plan, records, workload):
    """Require matching invocation metadata for dynamic placement."""
    if workload is None:
        workload = _legacy_workload(records, plan)
    if "queue_view" in plan:
        if not workload or "replica" not in workload:
            raise ValueError("Missing dynamic replica placement")
        workload = bind_replica(plan, workload)
    elif workload and "replica" in workload:
        raise ValueError("Dynamic replica placement requires a matching queue view")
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
    idle_entries: dict | None = None

    @property
    def measured_end_us(self) -> float:
        """Compare replica schedules only through the last measured queue task."""
        if "queue_view" in self.plan:
            return max(sum(span) for span in self.spans.values())
        return self.measured_us

    @classmethod
    def load(cls, plan_path: str | Path, trace_path: str | Path, invocation: int | None = None) -> "Sample":
        """Reject unmatched task ownership, dropped records and ambiguous windows."""
        plan = read_json(plan_path)
        groups = list(_groups(trace_path, plan["schedule"]["phase"], invocation))
        if len(groups) != 1:
            raise ValueError("Select exactly one rank and invocation for this phase")
        records, embedded, workload = groups[0]
        if workload and "replica" in workload:
            raise ValueError("Dynamic replica profiles cannot be bound to a fixed plan. Use analyze --profile")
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
        workload = _bind_workload(plan, records, workload)
        idle = _idle_entries(records[0], ready)
        return cls(plan, tasks, spans, ready, fixed, gaps, elapsed, labels, workload, idle)


def replica_inputs(path: Path, phase: str | None, invocation: int | None) -> Iterator[tuple[dict, dict]]:
    """Read one rank's complete group count table per selected invocation."""
    if not path.is_file():
        raise ValueError("Provide one rank's trace file for placement analysis")
    for events, _, workload in _groups(path, phase, invocation):
        if not workload or "replica" not in workload:
            raise ValueError("Missing indexed replica route metadata")
        yield {**_labels(events[0]), "source": path.name}, workload["replica"]


def load_profile(path: Path, phase: str | None = None, invocation: int | None = None) -> tuple[list, list]:
    """Read a trace or capture tree. Keep observations without a plan out of simulation."""
    paths = [path]
    if path.is_dir():
        paths = sorted(p for p in path.rglob("trace.json*") if p.name in ("trace.json", "trace.json.gz"))
    samples, observations = [], []
    for source in paths:
        source_name = str(source.relative_to(path)) if path.is_dir() else path.name
        for events, plan, workload in _groups(source, phase, invocation):
            if plan is None:
                counts = defaultdict(int)
                for event in events:
                    counts[re.sub(r"_task[0-9]+$", "", event["name"])] += 1
                elapsed = max(e["ts"] + e["dur"] for e in events) - events[0]["ts"]
                observation = {**_labels(events[0]), "source": source_name,
                               "measured_us": elapsed, "counts": dict(counts)}
                if workload and "replica" in workload:
                    observation["replica"] = replica_metrics(workload["replica"])
                observations.append(observation)
            else:
                sample = Sample.from_records(plan, events, workload)
                sample.labels["source"] = source_name
                samples.append(sample)
    if not samples and not observations:
        raise ValueError("No matching task invocations")
    return samples, observations

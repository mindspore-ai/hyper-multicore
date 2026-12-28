# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Offline front end for native MegaMHC forward graphs and task traces."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median

from hyper_multicore.diagnostics.simulator.analysis import analyze_group
from hyper_multicore.diagnostics.simulator.engine import TaskPlan, execute
from hyper_multicore.diagnostics.simulator.partition import tile_lineage
from hyper_multicore.scheduler.builder import build_runtime_config
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType

from .graph import build_mega_mhc_graph, resolve_token_tile

# WorkerKernel::WaitForEvent refreshes when integer elapsed microseconds
# strictly exceed the A5 defaults (50 for Cube, 150 for Vector).
_NATIVE_POLL = {"aic": 51, "aiv": 151}

_STAGES = {
    TaskType.TASK_MHC_POST: "MhcPost",
    TaskType.TASK_MHC_NORM_CAST: "MhcNormCast",
    TaskType.TASK_MHC_PROJECTION: "MhcProjection",
    TaskType.TASK_MHC_INPUT_MIX: "MhcInputMix",
    TaskType.TASK_MHC_MAPPING: "MhcMapping/Sinkhorn",
    TaskType.TASK_RMS_NORM: "ShiftedRmsNorm",
}


@dataclass(frozen=True)
class Partition:
    """One native graph, including round-robin FIFO assignment and event fan-in."""

    tile: int
    cores: int
    queues: list
    owners: dict
    stages: dict
    deps: dict
    signals: dict
    thresholds: list

    def replay(self, durations: dict, ready: dict, poll_us: float | None) -> dict:
        """Run the common engine with no remote credits or inferred producers."""
        plan = TaskPlan(durations, self.deps, self.thresholds, self.signals, ready)
        intervals = _NATIVE_POLL if poll_us is None else poll_us
        run, = execute([plan], [self.queues], [0.0], poll_us=intervals)
        return {"finish_us": max(map(sum, run.spans.values())), "spans": run.spans,
                **analyze_group({0: run})}


def partition(tokens: int, hidden: int, tile: int, cores: int) -> Partition:
    """Rebuild ProcessTasks' strided static lists using the production graph."""
    tile = resolve_token_tile(tokens, tile, cores)
    graph, topology = build_mega_mhc_graph(tokens, hidden, cores, tile)
    cfg = build_runtime_config(graph, topology, rank_id=0, num_cube_cores=cores)
    queues, owners, stages, deps, signals = [], {}, {}, {}, {}
    for kind, indices, count, stride in (
        ("aic", cfg.cube_task_indices, cfg.task_index_num[0], cores),
        ("aiv", cfg.vector_task_indices, cfg.task_index_num[1], 2 * cores),
    ):
        for lane in range(min(count, stride)):
            tids = list(indices[lane:count:stride])
            queues.append({"kind": kind, "worker": lane, "tasks": tids, "queue_ready_lookahead": 1})
            for tid in tids:
                task = cfg.all_tasks[tid]
                owners[tid] = (kind, lane)
                stages[tid] = (_STAGES[task.task_type], task.task_index)
                deps[tid] = () if task.dependent_event == EVENT_INVALID_ID else (task.dependent_event,)
                signals[tid] = task.trigger_event
    thresholds = list(cfg.all_event_num_triggers[:max(signals.values()) + 1])
    arrivals = Counter(signals.values())
    if any(event not in arrivals for events in deps.values() for event in events):
        raise ValueError("Unbound forward event")
    if any(count != thresholds[event] for event, count in arrivals.items()):
        raise ValueError("Forward event fan-in mismatch")
    # The final multi-producer barrier has no task consumer inside this graph.
    consumed = {event for events in deps.values() for event in events}
    signals = {i: event for i, event in signals.items() if event in consumed}
    return Partition(tile, cores, queues, owners, stages, deps, signals, thresholds)


def _forward_records(trace):
    """Select exactly one complete static A5 forward invocation."""
    meta = trace["megaKernelCycleTrace"]
    calls = [c for c in meta["invocations"] if c["kernelName"] == "HyperMegaMhc"
             and c["direction"] == "forward"]
    if len(calls) != 1 or meta["droppedRecordCount"] or calls[0]["droppedRecordCount"]:
        raise ValueError("Expected one complete MegaMHC forward invocation")
    call = calls[0]
    workers = call["workerCapacities"]
    cores = workers["cubeSlots"]
    if (workers["activeCubeWorkers"], workers["vectorSlots"], workers["activeVectorWorkers"],
            workers["vectorWorkerStride"]) != (cores, 2 * cores, 2 * cores, 1):
        raise ValueError("Unsupported forward worker layout")
    records = [e for e in trace["traceEvents"] if e.get("ph") == "X"
               and e["args"]["invocation_id"] == call["invocationId"] and e["args"]["rank"] == call["rank"]
               and e["args"]["direction"] == "forward"]
    if not records or len(records) != call["recordCount"]:
        raise ValueError("Incomplete forward records")
    return cores, sorted(records, key=lambda e: e["ts"])


def _measure(graph, records):
    """Include event publication in occupied service, exclude dependency waits."""
    spans, ready, triggers = {}, {}, {}
    origin = records[0]["ts"]
    for event in records:
        args = event["args"]
        tid, lane = args["task_id"], (args["core_type"].lower(), args["block_id"])
        stage = args["task_stage"]
        if graph.owners.get(tid) != lane or graph.stages[tid] != (stage, args["stage_task_index"]):
            raise ValueError(f"Task {tid} does not match the production graph")
        start, duration = event["ts"] - origin, event["dur"]
        if not isfinite(start) or not isfinite(duration) or duration < 0:
            raise ValueError(f"Invalid timing for task {tid}")
        ready.setdefault(lane, start)
        if event["name"] == stage + "_WaitDependency":
            continue
        if event["name"] == stage and tid not in spans:
            spans[tid] = (start, duration)
        elif event["name"] == stage + "_TriggerEvent" and tid in spans and tid not in triggers:
            triggers[tid] = start + duration
        else:
            raise ValueError(f"Unexpected or duplicate record for task {tid}")
    if triggers.keys() != graph.owners.keys():
        raise ValueError("Missing forward task or trigger")
    _check_order(graph, spans, triggers)
    return {i: end - spans[i][0] for i, end in triggers.items()}, ready, max(triggers.values())


def _check_order(graph, spans, triggers):
    """Reject overlapping work on a physical lane or publication before service ends."""
    for queue in graph.queues:
        previous = 0.0
        for tid in queue["tasks"]:
            start, duration = spans[tid]
            if start < previous - 1e-6 or start + duration > triggers[tid] + 1e-6:
                raise ValueError(f"Invalid forward timing order for task {tid}")
            previous = triggers[tid]


def evaluate(trace: dict, tokens: int, hidden: int, tile: int, *, poll_us: float | None = None) -> dict:
    """Replay a complete capture. Shape and tile must come from the caller."""
    cores, records = _forward_records(trace)
    graph = partition(tokens, hidden, tile, cores)
    durations, ready, measured = _measure(graph, records)
    result = graph.replay(durations, ready, poll_us)
    return {"tokens": tokens, "hidden": hidden, "tile": graph.tile, "cores": cores,
            "measured_us": measured, "error_us": result["finish_us"] - measured,
            "workers": graph.owners, "stages": graph.stages,
            "ready": [(k, i, t) for (k, i), t in ready.items()],
            "poll_us": _NATIVE_POLL if poll_us is None else poll_us, **result}


def _calibrate(samples, target):
    """Keep service and entry observations keyed by stage tile and physical worker."""
    costs, ready = defaultdict(list), defaultdict(list)
    for sample in samples:
        if sample["tile"] != target.tile:
            continue
        for tid, (_, duration) in sample["spans"].items():
            costs[tuple(sample["stages"][tid])].append(duration)
        for kind, index, start in sample["ready"]:
            ready[kind, index].append(start)
    return costs, ready


def repartition(samples: list[dict], tile: int, cores: int, *, poll_us: float | None = None) -> dict:
    """Rebuild one partition from independent calibration captures, never scale unknown costs.

    Input samples are evaluate() results from one deployment and input shape.
    The first sample identifies the source partition. Only measured task shapes
    contribute costs. Fewer cores are a fixed-service sensitivity experiment.
    """
    if not samples:
        raise ValueError("A reference capture is required")
    ref = samples[0]
    tokens, hidden, physical = ref["tokens"], ref["hidden"], ref["cores"]
    if cores > physical or any((s["tokens"], s["hidden"], s["cores"]) != (tokens, hidden, physical)
                               for s in samples):
        raise ValueError("Incompatible shape or core count")
    base = partition(tokens, hidden, ref["tile"], physical)
    target = partition(tokens, hidden, tile, cores)
    report = {"tile": target.tile, "cores": cores, "queues": target.queues, "deps": target.deps,
              "signals": target.signals, "thresholds": target.thresholds, "stages": target.stages,
              "source_tasks": len(base.stages), "target_tasks": len(target.stages),
              "lineage": tile_lineage(tokens, base.stages, base.tile, target.stages, target.tile),
              "poll_us": _NATIVE_POLL if poll_us is None else poll_us}
    costs, ready = _calibrate(samples, target)
    missing = [i for i, key in target.stages.items() if not costs[key]]
    unknown = sorted(set(target.owners.values()) - ready.keys())
    if missing or unknown:
        return {**report, "scope": "structure_only", "missing_tasks": missing, "missing_workers": unknown}
    durations = {i: median(costs[key]) for i, key in target.stages.items()}
    starts = {lane: median(values) for lane, values in ready.items()}
    run = target.replay(durations, starts, poll_us)
    return {**report, "scope": "measured_service" if cores == physical else "resource_sensitivity",
            "samples_per_task": min(map(len, costs.values())), **run}


def main() -> None:
    """Run trace checks and optional alternative partitions as one offline command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--sample", nargs=2, action="append", required=True, metavar=("TILE", "TRACE"))
    parser.add_argument("--target", nargs=2, type=int, action="append", metavar=("TILE", "CORES"))
    parser.add_argument("--poll-us", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = []
    for tile, path in args.sample:
        trace = json.loads(Path(path).read_text(encoding="utf-8"))
        samples.append(evaluate(trace, args.tokens, args.hidden, int(tile), poll_us=args.poll_us))
    targets = [repartition(samples, tile, cores, poll_us=args.poll_us) for tile, cores in args.target or []]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"samples": samples, "targets": targets}, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

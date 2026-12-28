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
"""Freeze dynamic replica queue predictions and audit independent device captures."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from hyper_multicore.diagnostics.simulator.probes import LinkScenario, Probes
from hyper_multicore.diagnostics.simulator.screening import assess

from .batch import _candidate_plans, _validate_captures
from .ep import ep_windows
from .profile import load_profile
from .replay import Simulator
from .samples import window_key


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _signature(samples):
    """Omit queue policy and timing. Include actual per-source rows and placement."""
    fields = ("cores", "source_bound", "receive_capacity", "geometry", "transfer_split",
              "tasks", "event_triggers", "transfers", "prologue_events", "queue_view")
    replica = ("copies", "counts_by_source", "rank_nodes", "receive_percent", "mte_edges", "queue_view")
    # Early replay is a queue policy also recorded in target. Its effect
    # is verified separately by comparing the entire generated queue.
    return _digest([{"rank": s.labels["rank"], "plan": {k: s.plan.get(k) for k in fields},
                     "target": {k: v for k, v in s.plan["target"].items() if k != "early_replay_quant_experts"},
                     "shared_rows": s.workload.get("shared_rows"),
                     "placement": {k: s.workload["replica"][k] for k in replica}} for s in samples])


def _groups(path, phase):
    samples, skipped = load_profile(path, phase)
    if skipped or any("queue_view" not in s.plan for s in samples):
        raise ValueError("Expected only bound dynamic replica plans")
    _validate_captures(samples)
    return ep_windows([Simulator(s, joint_ep=True) for s in samples])


def _observation(group):
    samples = [m.sample for m in group.group]
    finish = max(offset + s.measured_end_us for s, offset in zip(samples, group.replay.entries, strict=True))
    return {"window": list(window_key(samples[0].labels)), "clock": group.clock, "members": len(samples),
            "graph": _signature(samples), "measured_us": finish,
            "queues": _digest([s.plan["queues"] for s in samples])}


def freeze(path: Path, phase: str, candidates: dict, *, link: LinkScenario | None = None) -> dict:
    """Use a single reference capture, never a candidate's measured durations."""
    if not isinstance(candidates, dict) or not candidates or {"baseline", "observed"}.intersection(candidates):
        raise ValueError("Provide named candidates and reserve baseline for the control")
    for name, settings in candidates.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(settings, dict):
            raise ValueError("Expected a policy mapping for each nonempty name")
    windows, caches = [], {name: {} for name in candidates}
    for group in _groups(path, phase):
        row = _observation(group)
        queues = [m.sample.plan["queues"] for m in group.group]
        probes = Probes(group.replay, queues, link=link)
        seen = {}
        for name, fields in {"baseline": {}, **candidates}.items():
            layout = _candidate_plans(group.group, fields, None, caches[name]) if fields else queues
            key = _digest(layout)
            if key not in seen:
                seen[key] = {"queues": key, **probes.run(layout)}
            row.setdefault("predictions", {})[name] = seen[key]
        windows.append(row)
    return {"phase": phase, "policies": candidates, "windows": windows,
            "link": vars(link) if link else None}


def _align(reference, captures, name):
    """Require the frozen graph and physical layout for every held-out window."""
    index = {tuple(row["window"]): row for row in captures}
    if (len(index) != len(captures) or len(index) != len(reference)
            or set(index) != {tuple(row["window"]) for row in reference}):
        raise ValueError(f"{name}: different sample windows")
    for row in reference:
        actual = index[tuple(row["window"])]
        if (actual["clock"], actual["graph"]) != (row["clock"], row["graph"]):
            raise ValueError(f'{name}: graph, routing or clock mismatch in {row["window"]}')
        if actual["queues"] != row["predictions"][name]["queues"]:
            raise ValueError(f'{name}: unexpected effective worker queues in {row["window"]}')
    return index


def compare(frozen: dict, repeat: Path, candidate: Path, name: str) -> list:
    """Compare paired deltas. An A/A' gap is descriptive, not a confidence interval."""
    if name not in frozen["policies"]:
        raise ValueError(f"Unknown frozen candidate: {name}")
    rows = frozen["windows"]

    def _observations(path, policy):
        return _align(rows, [_observation(g) for g in _groups(path, frozen["phase"])], policy)

    repeats = _observations(repeat, "baseline")
    actuals = _observations(candidate, name)
    result = []
    for row in rows:
        key = tuple(row["window"])
        observed = actuals[key]["measured_us"] - row["measured_us"]
        spread = abs(repeats[key]["measured_us"] - row["measured_us"])
        baseline = row["predictions"]["baseline"]["finish_us"]
        prediction = row["predictions"][name]
        delta = {k: v - baseline[k] for k, v in prediction["finish_us"].items()}
        result.append({"window": key, "candidate": name, "delta_us": delta, "observed_delta_us": observed,
                       "repeat_gap_us": spread, "outside_repeat_gap": abs(observed) > spread,
                       "queues_changed": prediction["queues"] != row["queues"]})
    return result


def main() -> None:
    """Write predictions and independent comparisons to separate new files."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("freeze")
    fit.add_argument("--profile", type=Path, required=True)
    fit.add_argument("--phase", choices=("forward", "backward"), required=True)
    fit.add_argument("--candidates", type=Path, required=True)
    fit.add_argument("--latency-us", type=float, default=0)
    fit.add_argument("--bandwidth-gb-s", type=float)
    screen = sub.add_parser("assess")
    screen.add_argument("--frozen", required=True, type=Path)
    screen.add_argument("--resolution-us", type=float, required=True)
    audit = sub.add_parser("compare")
    audit.add_argument("--frozen", required=True, type=Path)
    audit.add_argument("--repeat", required=True, type=Path)
    audit.add_argument("--candidate", required=True, type=Path)
    audit.add_argument("--name", required=True)
    for command in (fit, audit, screen):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        link = None
        if args.latency_us or args.bandwidth_gb_s is not None:
            link = LinkScenario(args.latency_us, args.bandwidth_gb_s)
        data = freeze(args.profile, args.phase, yaml.safe_load(args.candidates.read_text(encoding="utf-8")), link=link)
    elif args.mode == "assess":
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        data = assess(frozen["windows"], resolution_us=args.resolution_us)
    else:
        data = compare(json.loads(args.frozen.read_text(encoding="utf-8")), args.repeat, args.candidate, args.name)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

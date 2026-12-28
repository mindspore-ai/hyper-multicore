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
"""Inspect task profiles and simulate explicitly supplied schedules."""
import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import yaml

from hyper_multicore.modules.mega_moe.preset import DEFAULT_PRESET
from hyper_multicore.modules.mega_moe.simulation.batch import set_reference, simulate
from hyper_multicore.modules.mega_moe.simulation.events import event_table, observed
from hyper_multicore.modules.mega_moe.simulation.presets import export_preset
from hyper_multicore.modules.mega_moe.simulation.profile import Sample, load_profile, read_json, replica_inputs
from hyper_multicore.modules.mega_moe.simulation.replica import compare_placements
from hyper_multicore.modules.mega_moe.simulation.report import write_analysis, write_comparison, write_trace


def _save(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def _inputs(args):
    if args.profile:
        return load_profile(args.profile, args.phase, args.invocation)
    return [Sample.load(*paths, args.invocation) for paths in args.sample], []


def _simulate(args, samples, candidates, directory):
    """Replay one phase and persist both aggregated and per-sample results."""
    first = samples[0]
    ranks = {s.plan["schedule"].get("ep_rank") for s in samples}
    complete = ranks == set(range(first.plan["target"]["ep_size"]))
    joint = args.joint_ep if args.joint_ep is not None else complete and not (args.symmetric_ep or args.balanced)
    directory.mkdir(parents=True, exist_ok=True)
    timelines, details = {}, {}

    def _save_trace(name, row, models, runs, indices):
        row["trace"] = f"run-{len(timelines)}.json.gz"
        timelines[name] = replace(runs[0], ep_trace=None)
        if runs[0].ep_trace:
            models, runs = runs[0].ep_trace
            indices = list(range(len(runs)))
        row["analysis"] = f"queue-{len(details)}.json.gz"
        details[name] = write_analysis(directory / row["analysis"], models, runs, indices, timelines[name].clock)
        write_trace(directory / row["trace"], models, runs, indices)

    results = simulate(samples, candidates, joint_ep=joint, balanced=args.balanced, symmetric_ep=args.symmetric_ep,
                       on_replay=None if args.metrics_only else _save_trace)
    set_reference(results, args.reference)
    results["ep_ranks"] = sorted(r for r in ranks if r is not None)
    if timelines:
        _write_traces(directory, first, results, timelines, details)
    _save(directory / "metrics.json", results)
    return results


def _write_traces(directory, first, results, timelines, details):
    write_comparison(directory, first, results, timelines=timelines, details=details)
    with gzip.open(directory / "events.json.gz", "wt", encoding="utf-8", compresslevel=1) as stream:
        tables = {name: event_table(first, run) for name, run in timelines.items()}
        tables["observed"] = event_table(first)
        json.dump(tables, stream, separators=(",", ":"), allow_nan=False)


def _summary(results):
    """Keep aggregate timings separate from detailed window and queue evidence."""
    rows = {}
    for name, row in results["candidates"].items():
        if "error" in row:
            rows[name] = {k: row[k] for k in ("policy", "error", "rejected_windows") if k in row}
            rows[name]["valid_windows"] = row.get("valid_windows", 0)
            continue
        rows[name] = {"policy": row["policy"], "valid_windows": len(row["windows"]),
                      "median_delta_us": row["median_delta_us"],
                      "queues_changed": row["queues_changed"],
                      "median_finish_us": median(w["end_us"] for w in row["windows"])}
    return {"reference": results["reference"], "target": results["target"],
            "observations": "observed.json", "metrics": "metrics.json",
            "phase": results["phase"], "mode": results["mode"], "timing_scope": results["timing_scope"],
            "assumptions": results["assumptions"],
            "joint_ep": results["joint_ep"], "windows": results["window_count"], "candidates": rows}


def _export(directory, candidate, output, base):
    """Merge only policies validated on every phase in this result directory."""
    paths = [directory / "metrics.json"] if (directory / "metrics.json").exists() else sorted(
        directory.glob("*/metrics.json"))
    if not paths:
        raise ValueError("No simulation metrics in input directory")
    if output.suffix not in (".yaml", ".yml"):
        raise ValueError("Preset output requires a .yaml or .yml path")
    preset = export_preset([read_json(path) for path in paths], candidate, base)
    with output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(preset, stream, sort_keys=False)


def _candidates(path):
    candidates = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(candidates, dict) or not all(isinstance(f, dict) for f in candidates.values()):
        raise ValueError("Expected named policy objects")
    if any(not isinstance(k, str) or not k.strip() or k in ("baseline", "observed") for k in candidates):
        raise ValueError("Use non-empty candidate names other than baseline or observed")
    return candidates


def _placements(args):
    """Keep physical rows in a separate artifact. A placement does not imply a task time."""
    if not args.profile or not args.replica_planner or not args.candidates:
        raise ValueError("Placement analysis requires --profile, --candidates and --replica-planner")
    if args.joint_ep or args.symmetric_ep or args.balanced:
        raise ValueError("Placement analysis uses the captured group table, without timing replay")
    policies = _candidates(args.candidates)
    records, details = [], []
    for labels, replica in replica_inputs(args.profile, args.phase, args.invocation):
        record = compare_placements(replica, policies, args.replica_planner.resolve())
        placements = {name: row.pop("placement") for name, row in record["candidates"].items() if "placement" in row}
        if not args.metrics_only:
            details.append({**labels, "candidates": placements})
        records.append({**labels, **record})
    if not records:
        raise ValueError("No matching replica invocations")
    args.output.mkdir(parents=True)
    if not args.metrics_only:
        with gzip.open(args.output / "placements.json.gz", "wt", encoding="utf-8") as output:
            json.dump(details, output, allow_nan=False, separators=(",", ":"))
    _save(args.output / "summary.json", {"mode": "placement", "samples": records})
    print(args.output / "summary.json")


def _policies(args, unbound):
    """Require a bound execution plan when evaluating named candidates."""
    candidates = {}
    if args.command == "simulate":
        if any("replica" in record for record in unbound):
            raise ValueError("Dynamic replica profile lacks effective queues. Use analyze --profile")
        if unbound:
            raise ValueError("Missing execution plan. Supply --sample PLAN TRACE for legacy profiles")
        candidates = _candidates(args.candidates)
    return candidates


def _phase_policies(candidates, phase, phases):
    """Ignore backward-only settings on the forward half of a paired capture."""
    fields = candidates
    if len(phases) > 1 and phase == "forward":
        fields = {name: {k: v for k, v in options.items() if k not in ("backward", "early_replay_quant_experts")}
                  for name, options in candidates.items()}
    return fields


def _phase_summary(args, subset, fields, directory):
    """Report one phase, retaining load-only observations for incomplete dynamic captures."""
    dynamic = ["queue_view" in sample.plan for sample in subset]
    if any(dynamic) and not all(dynamic):
        raise ValueError("Separate dynamic replica profiles from fixed schedules")
    if all(dynamic) and (args.balanced or args.symmetric_ep):
        raise ValueError("Dynamic replica placement does not support symmetric or balanced replay")
    if args.command == "analyze" and all(dynamic) and not args.joint_ep:
        directory.mkdir(parents=True, exist_ok=True)
        _save(directory / "observed.json", [observed(s) for s in subset])
        return {
            "mode": "observed", "observations": "observed.json", "samples": len(subset),
            "ranks": sorted({s.labels["rank"] for s in subset}),
            "timing_requires": "Complete EP group with --joint-ep",
        }
    results = _simulate(args, subset, fields, directory)
    _save(directory / "observed.json", [observed(s) for s in subset])
    summary = _summary(results)
    summary["scheduler"] = results["scheduler"]
    if args.symmetric_ep:
        local = argparse.Namespace(**vars(args))
        local.balanced, local.symmetric_ep, local.joint_ep = True, None, False
        control = _simulate(local, subset, fields, directory / "balanced")
        summary["balanced"] = _summary(control)["candidates"]
    return summary


def _run(args):
    """Keep observations without an execution plan separate from modeled windows."""
    if args.command == "export":
        _export(args.input, args.candidate, args.output, args.base_preset)
        return
    if not args.profile and args.phase:
        raise ValueError("--phase requires --profile")
    if args.command == "analyze" and (args.candidates or args.replica_planner):
        _placements(args)
        return
    samples, unbound = _inputs(args)
    candidates = _policies(args, unbound)
    phases = sorted({s.labels["phase"] for s in samples})
    args.output.mkdir(parents=True)
    summary = {"unbound": unbound, "phases": {}}
    for phase in phases:
        subset = [s for s in samples if s.labels["phase"] == phase]
        directory = args.output / phase if len(phases) > 1 else args.output
        fields = _phase_policies(candidates, phase, phases)
        summary["phases"][phase] = _phase_summary(args, subset, fields, directory)
    _save(args.output / "summary.json", summary)
    if args.command == "simulate" and args.export:
        _export(args.output, args.export, args.output / "preset.yaml", args.base_preset)
    print(args.output / "summary.json")


def main() -> None:
    """Run the Schedule Simulator without choosing or scoring a policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "simulate"):
        command = commands.add_parser(name)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--profile", type=Path, help="Task trace or profile directory")
        source.add_argument("--sample", nargs=2, action="append", metavar=("PLAN", "TRACE"))
        command.add_argument("--invocation", type=int)
        command.add_argument("--phase", choices=["forward", "backward"], help="Filter --profile")
        command.add_argument("--output", type=Path, required=True, help="New directory")
        command.add_argument("--joint-ep", action=argparse.BooleanOptionalAction, default=None)
        command.add_argument("--symmetric-ep", nargs="?", const="auto", choices=("auto", "full"),
                             help="Rebuild a cyclic EP group from one rank and also replay the measured tail")
        command.add_argument("--balanced", action="store_true",
                             help="Replay one indexed rank under balanced traffic")
        command.add_argument("--metrics-only", action="store_true", help="Skip HTML, Perfetto and event tables")
        command.set_defaults(reference="baseline")
        command.add_argument("--candidates", type=Path, required=name == "simulate")
        if name == "analyze":
            command.add_argument("--replica-planner", type=Path, help="Path to the offline placement executable")
        else:
            command.add_argument("--reference", default="baseline", help="Named control for paired differences")
            command.add_argument("--export", help="Explicit candidate for preset.yaml")
            command.add_argument("--base-preset", default=DEFAULT_PRESET)
    export = commands.add_parser("export")
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--candidate", required=True)
    export.add_argument("--base-preset", default=DEFAULT_PRESET)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        _run(args)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

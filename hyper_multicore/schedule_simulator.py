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
from hyper_multicore.modules.mega_moe.simulation.profile import Sample, load_profile, read_json
from hyper_multicore.modules.mega_moe.simulation.report import write_comparison, write_trace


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
    timelines = {}

    def _save_trace(name, row, models, runs, indices):
        row["trace"] = f"run-{len(timelines)}.json.gz"
        timelines[name] = replace(runs[0], ep_trace=None)
        if runs[0].ep_trace:
            models, runs = runs[0].ep_trace
            indices = list(range(len(runs)))
        write_trace(directory / row["trace"], models, runs, indices)

    results = simulate(samples, candidates, joint_ep=joint, balanced=args.balanced, symmetric_ep=args.symmetric_ep,
                       on_replay=None if args.metrics_only else _save_trace)
    set_reference(results, args.reference)
    results["ep_ranks"] = sorted(r for r in ranks if r is not None)
    if timelines:
        _write_traces(directory, first, results, timelines)
    _save(directory / "metrics.json", results)
    return results


def _write_traces(directory, first, results, timelines):
    write_comparison(directory, first, results, timelines=timelines)
    with gzip.open(directory / "events.json.gz", "wt", encoding="utf-8", compresslevel=1) as stream:
        tables = {name: event_table(first, run) for name, run in timelines.items()}
        tables["observed"] = event_table(first)
        json.dump(tables, stream, separators=(",", ":"), allow_nan=False)


def _summary(results):
    rows = {}
    for name, row in results["candidates"].items():
        if "error" in row:
            rows[name] = row
            continue
        rows[name] = {"policy": row["policy"], "median_delta_us": row["median_delta_us"],
                      "median_finish_us": median(w["end_us"] for w in row["windows"])}
    return {"reference": results["reference"], "target": results["target"],
            "phase": results["phase"], "mode": results["mode"],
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


def _policies(args, unbound):
    """Require a bound execution plan when evaluating named candidates."""
    candidates = {}
    if args.command == "simulate":
        if unbound:
            raise ValueError("Missing execution plan. Supply --sample PLAN TRACE for legacy profiles")
        candidates = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))
        if not isinstance(candidates, dict) or not all(isinstance(f, dict) for f in candidates.values()):
            raise ValueError("Expected named policy objects")
    return candidates


def _phase_policies(candidates, phase, phases):
    """Ignore backward-only settings on the forward half of a paired capture."""
    fields = candidates
    if len(phases) > 1 and phase == "forward":
        fields = {name: {k: v for k, v in options.items() if k not in ("backward", "early_replay_quant_experts")}
                  for name, options in candidates.items()}
    return fields


def _run(args):
    """Keep observations without an execution plan separate from modeled windows."""
    if args.command == "export":
        _export(args.input, args.candidate, args.output, args.base_preset)
        return
    if not args.profile and args.phase:
        raise ValueError("--phase requires --profile")
    samples, unbound = _inputs(args)
    candidates = _policies(args, unbound)
    phases = sorted({s.labels["phase"] for s in samples})
    args.output.mkdir(parents=True)
    summary = {"unbound": unbound, "phases": {}}
    for phase in phases:
        subset = [s for s in samples if s.labels["phase"] == phase]
        directory = args.output / phase if len(phases) > 1 else args.output
        fields = _phase_policies(candidates, phase, phases)
        results = _simulate(args, subset, fields, directory)
        _save(directory / "observed.json", [observed(s) for s in subset])
        summary["phases"][phase] = _summary(results)
        summary["phases"][phase]["scheduler"] = results["scheduler"]
        if args.symmetric_ep:
            local = argparse.Namespace(**vars(args))
            local.balanced, local.symmetric_ep, local.joint_ep = True, None, False
            control = _simulate(local, subset, fields, directory / "balanced")
            summary["phases"][phase]["balanced"] = _summary(control)["candidates"]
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
        if name == "simulate":
            command.add_argument("--reference", default="baseline", help="Named control for paired differences")
            command.add_argument("--candidates", type=Path, required=True)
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

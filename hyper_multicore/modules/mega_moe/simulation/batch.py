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
"""Compare named policies on identical inputs, without scoring or selecting them."""
from collections import Counter, defaultdict
from collections.abc import Callable
from statistics import median

from hyper_multicore.diagnostics.simulator.analysis import path_summary, wait_totals
from hyper_multicore.diagnostics.simulator.metrics import internal_gaps, resources, stage_ends
from hyper_multicore.diagnostics.simulator.worker import worker, worker_lane
from .events import overlap
from .ep import ep_windows
from .presets import QueueBuilder, captured_scheduler, compile_queues, replay_tuning
from .replay import Simulator
from .symmetric import SymmetricBatch
from .samples import INVOCATION, paired, scope, window_key


def _candidate_plans(models, changes, queue_builder, cache):
    """Repeated windows with the same native layout need only one host build."""
    queues = []
    for model in models:
        sample = model.sample
        plan = sample.plan
        workload = sample.workload or {}
        rows = workload.get("shared_rows")
        copies = tuple(map(tuple, workload["replica"]["copies"])) if "queue_view" in plan else None
        key = (id(plan), rows, copies)
        if key not in cache:
            cache[key] = compile_queues(plan, changes, rows, queue_builder=queue_builder, copies=copies)
        queues.append(cache[key])
    return queues


def _queue_changes(plan, queues, tasks):
    """Distinguish a lane migration from reordering within a lane or a window change."""
    before = {worker(q): q for q in plan["queues"]}
    positions = {t: (lane, i) for lane, q in before.items() for i, t in enumerate(q["tasks"])}
    moved = Counter()
    reordered = windows = 0
    for q in queues:
        lane = worker(q)
        old = before[lane]
        windows += any(old.get(k) != q.get(k) for k in ("queue_ready_lookahead", "candidate_ready_depth"))
        for i, tid in enumerate(q["tasks"]):
            owner, pos = positions[tid]
            if owner != lane:
                moved[tasks[tid]["stage"]] += 1
            elif pos != i:
                reordered += 1
    return {"moved_by_stage": dict(moved), "reordered": reordered, "changed_windows": windows}


def _measurement(model, run, base):
    """Compare a rank timeline with the same rank under the captured policy."""
    sample = model.sample
    waits = Counter()
    longest = {}
    for owner, _, duration, tid in run.waits:
        group, _ = worker_lane(owner)
        waits[group + "/" + sample.tasks[tid]["stage"]] += duration
        if group not in longest or duration > longest[group]["us"]:
            longest[group] = {"us": duration, "before": tid, "stage": sample.tasks[tid]["stage"],
                              "producer": run.remote_parent.get(tid, run.parent[tid])}
    ends = stage_ends(sample.tasks, run.spans)
    gaps = internal_gaps(sample.tasks, run.spans, run.owners)
    diagnostics = {}
    if run is base:
        errors = sorted(abs(start - sample.spans[i][0]) for i, (start, _) in base.spans.items())
        observed = internal_gaps(sample.tasks, sample.spans, base.owners)
        diagnostics = {"start_p90_us": errors[int(0.9 * (len(errors) - 1))],
                       "gap_error_us": {k: gaps[k] - observed[k] for k in gaps},
                       "end_error_us": run.end_us - sample.measured_end_us}
    fixed = run.end_us if run.fixed_service_us is None else run.fixed_service_us
    if run.ep_ends_us:
        diagnostics.update(ep_ends_us=run.ep_ends_us, ep_reference_us=max(base.ep_ends_us))
    return {
        **sample.labels, "measured_us": sample.measured_end_us,
        **({"plan_sha256": sample.plan["plan_sha256"], "queue_view": sample.plan["queue_view"]}
           if "queue_view" in sample.plan else {}),
        **diagnostics, "entry_us": run.entry_us, "ep_rank": sample.plan["schedule"].get("ep_rank"),
        "clock": run.clock, "transport": run.transport,
        "communication": overlap(sample, run.spans, run.owners),
        "inferred_dispatch_us": {e: run.releases[e][0] for e in set(run.inferred_signals.values())
                                 if e in run.releases},
        "stage_end_us": ends, "internal_gap_us": gaps, "combine_ready_us": run.combine_ready_us,
        "remote_predecessors": run.remote_parent,
        "finish_us": run.entry_us + run.end_us,
        "fixed_service_finish_us": run.entry_us + fixed,
        "measured_finish_us": run.entry_us + sample.measured_end_us,
        "reference_us": base.end_us, "end_us": run.end_us,
        "delta_us": run.end_us - base.end_us, "cube_end_us": run.cube_us,
        "combine_end_us": run.combine_us, "tail_us": run.end_us - run.cube_us,
        "longest_wait": longest,
        "wait_breakdown_us": wait_totals(model.rank, run),
        "idle_workers": [{"worker": worker(q), **model.plan.idle[worker(q)], "activated": bool(q["tasks"])}
                         for q in run.queues if worker(q) in model.plan.idle],
        "dispatch_end_us": ends.get("dispatch", 0.0),
        "worker_wait_us": dict(waits), "resources": resources(run.spans, run.owners, run.end_us),
    }


def _windows(rows, timelines):
    """Compare latest finishes even when the critical rank changes."""
    result = []
    for group in paired(rows):
        ref = max(group, key=lambda r: r["entry_us"] + r["reference_us"])
        current = max(group, key=lambda r: r["entry_us"] + r["end_us"])
        reference = ref["entry_us"] + ref["reference_us"]
        finish = current["entry_us"] + current["end_us"]
        if "ep_ends_us" in current:
            finish = max(current["ep_ends_us"])
            reference = current["ep_reference_us"]
        runs = timelines[window_key(current)]
        virtual = next(iter(runs.values())).ep_queue_path
        result.append({
            "queue_path": virtual or path_summary(runs),
            **{k: ref[k] for k in INVOCATION if k in ref},
            "clock": current["clock"], "measured_finish_us": max(r["measured_finish_us"] for r in group),
            "fixed_service_finish_us": max(r["fixed_service_finish_us"] for r in group),
            "reference_rank": ref["rank"], "reference_us": reference,
            "rank": current["rank"], "end_us": finish,
            "delta_us": finish - reference,
        })
        if "ep_ends_us" in current:
            # The sampled global rank may finish before a virtual peer. Only group IDs are known.
            result[-1].update(rank=None, reference_rank=None, fixed_service_finish_us=finish,
                              last_ep_ranks=[i for i, end in enumerate(current["ep_ends_us"]) if end == finish])
    return result


def _run(models, queues, groups, *, baseline=False):
    if not groups:
        return [model.run_queues(q) for model, q in zip(models, queues)]
    runs = [None] * len(models)
    for group in groups:
        layouts = [queues[i] for i in group.indices]
        for index, result in zip(group.indices, group.run(layouts, baseline), strict=True):
            runs[index] = result
    return runs


def _joint_candidate(groups, baseline, policy, queue_builder):
    """Build each observed layout once. Reject only windows requiring an incompatible layout."""
    plans, runs = [None] * len(baseline), [None] * len(baseline)
    cache, rejected = {}, []
    for group in groups:
        try:
            layouts = _candidate_plans(group.group, policy, queue_builder, cache)
            if all(q == m.sample.plan["queues"] for q, m in zip(layouts, group.group)):
                results = [baseline[i] for i in group.indices]
            else:
                results = group.run(layouts, baseline=False)
        except (ValueError, TypeError) as exc:
            labels = group.group[0].sample.labels
            rejected.append({**{k: labels.get(k) for k in INVOCATION}, "error": str(exc)})
            continue
        for index, layout, run in zip(group.indices, layouts, results, strict=True):
            plans[index], runs[index] = layout, run
    return plans, runs, rejected


def _measure_windows(models, baseline, plans, runs):
    """Keep task identities local to one invocation, including partially accepted policies."""
    rows = []
    timelines = defaultdict(dict)
    for model, base, queues, run in zip(models, baseline, plans, runs):
        if run is None:
            continue
        row = _measurement(model, run, base)
        row.update(_queue_changes(model.sample.plan, queues, model.sample.tasks))
        timelines[window_key(row)][model.rank] = run
        rows.append(row)
    windows = _windows(rows, timelines) if rows else []
    return rows, windows


def _simulate(models, baseline, policy, groups, on_replay, name, symmetric, queue_builder=None):
    """Compile and measure a single named policy on the reference workloads."""
    rejected = []
    if not policy:
        plans = [m.sample.plan["queues"] for m in models]
        runs = baseline
    elif symmetric:
        plans, runs = symmetric.run(policy, trace=bool(on_replay), queue_builder=queue_builder)
    elif groups:
        plans, runs, rejected = _joint_candidate(groups, baseline, policy, queue_builder)
    else:
        plans = _candidate_plans(models, policy, queue_builder, {})
        same = all(plan == model.sample.plan["queues"] for plan, model in zip(plans, models))
        runs = baseline if same else _run(models, plans, groups)
    rows, windows = _measure_windows(models, baseline, plans, runs)
    if rejected:
        return {"policy": policy, "error": rejected[0]["error"], "rejected_windows": rejected,
                "valid_windows": len(windows), "windows": windows, "samples": rows}
    result = {"policy": policy, "median_delta_us": median(w["delta_us"] for w in windows),
              "windows": windows, "samples": rows}
    result["queues_changed"] = any(q != m.sample.plan["queues"] for q, m in zip(plans, models))
    if queue_builder is not None and policy:
        result["custom_queues"] = True
    if on_replay:
        on_replay(name, result, models, runs, groups[0].indices if groups else [0])
    return result


def _validate_captures(samples):
    """Only compare windows of the same phase and schedule."""
    first = samples[0]
    for sample in samples:
        if any(sample.labels.get(k) != first.labels.get(k) for k in ("job_id", "recovery_attempt", "ep_members")):
            raise ValueError("Mixed jobs, recovery attempts or EP groups")
        if scope(sample.plan) != scope(first.plan) or sample.labels["phase"] != first.labels["phase"]:
            raise ValueError("Compare one model and phase at a time")
        if replay_tuning(sample) != replay_tuning(first):
            raise ValueError("Mixed replica tuning settings")
        if captured_scheduler(sample.plan) != captured_scheduler(first.plan):
            raise ValueError("All captures must use the same scheduler settings")


def _validate_mode(samples, joint_ep, balanced, symmetric_ep):
    """A virtual group has exactly one source rank."""
    if (balanced or symmetric_ep) and "queue_view" in samples[0].plan:
        raise ValueError("Dynamic replica placement does not support symmetric or balanced replay")
    if symmetric_ep not in (None, "auto", "full") or (symmetric_ep and (balanced or joint_ep)):
        raise ValueError("Select symmetric EP (auto or full) separately from balanced or joint EP")
    if (balanced or symmetric_ep) and len({(s.labels["rank"], s.plan["schedule"]["ep_rank"]) for s in samples}) != 1:
        raise ValueError("Balanced replay requires one sampled rank")


def _validate_inputs(samples, candidates, joint_ep, balanced, symmetric_ep):
    """Check all common inputs before constructing per-rank state."""
    if not samples or not isinstance(candidates, dict) or {"baseline", "observed"}.intersection(candidates):
        raise ValueError("Provide samples and a mapping of named candidates; baseline and observed are reserved")
    _validate_captures(samples)
    _validate_mode(samples, joint_ep, balanced, symmetric_ep)
    if "queue_view" in samples[0].plan and not joint_ep:
        raise ValueError("Dynamic replica replay requires a complete EP group")


def simulate(samples: list, candidates: dict, *, joint_ep: bool = False, balanced: bool = False,
             symmetric_ep: str | None = None, on_replay: Callable | None = None,
             queue_builder: QueueBuilder | None = None) -> dict:
    """Replay each proposal on the same measurements, without ranking candidates.

    A Python queue_builder receives a private native snapshot and each nonempty
    candidate's settings. It returns explicit queues for that rank only.
    """
    _validate_inputs(samples, candidates, joint_ep, balanced, symmetric_ep)
    first = samples[0]
    models = [Simulator(s, joint_ep=joint_ep, balanced=balanced, symmetric=bool(symmetric_ep)) for s in samples]
    symmetric = SymmetricBatch(models, symmetric_ep == "full") if symmetric_ep else None
    groups = ep_windows(models) if joint_ep else []
    if symmetric:
        _, baseline = symmetric.run({}, trace=bool(on_replay))
    else:
        baseline = _run(models, [s.plan["queues"] for s in samples], groups, baseline=True)
    rows = {"baseline": _simulate(models, baseline, {}, groups, on_replay, "baseline", symmetric)}
    for name, fields in candidates.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Candidate names must be non-empty strings")
        try:
            if not isinstance(fields, dict):
                raise ValueError("Expected scheduler settings")
            rows[name] = _simulate(models, baseline, fields, groups, on_replay, name, symmetric, queue_builder)
        except (ValueError, TypeError) as exc:
            rows[name] = {"policy": fields, "error": str(exc)}
    mode, boundary = _assumptions(first, joint_ep, balanced, symmetric_ep)
    return {"version": 1, "joint_ep": joint_ep,
            "timing_scope": "worker_queues" if "queue_view" in first.plan else "kernel",
            **({"replica_tuning": replay_tuning(first),
                "automatic_indexed_schedule": first.plan["geometry"]["balanced_indexed_push"]}
               if "queue_view" in first.plan else {}),
            "sample_count": len(samples), "window_count": len(rows["baseline"]["windows"]),
            "missing_route_samples": sum(s.workload is None for s in samples),
            "mode": mode, "assumptions": boundary + "其余任务沿用实测耗时。",
            "scheduler": captured_scheduler(first.plan),
            "target": first.plan["target"], "phase": first.labels["phase"],
            "candidates": rows}


def _assumptions(first, joint_ep, balanced, symmetric):
    """Describe the communication boundary actually used for this replay."""
    mode = "replay"
    boundary = "按首个消费者估计远端就绪，可能包含排队等待。"
    if balanced:
        mode = "balanced"
        boundary = "按负载均衡、各 rank 同编排假设，用本地同一专家槽位的发送推演 Dispatch 到达，Combine 保留采样尾差。"
    if symmetric:
        mode = "symmetric_ep"
        boundary = "按单个 rank 的服务时间和循环对称路由推演整个 EP 组，重新计算通信就绪时间。各卡同时进入，不含真实卡间抖动。"
    if joint_ep:
        boundary = "EP 组按分片完成时间传播事件，未另计网络在途时间。"
        boundary += "按握手结束对齐时钟，无握手时假设同时进入。按实测并发差异调整有校准数据的通信任务。"
    if first.plan["target"].get("dispatch_mode") == "pull":
        if not joint_ep and not symmetric:
            boundary = "Combine 保留采样尾差。"
        boundary = "Pull 按本地 GET 完成时间释放 Dispatch 和重算 Dispatch 依赖。" + boundary
    if "queue_view" in first.plan:
        boundary += "按本次副本分配固定准备边界，计至最后一个队列任务完成，未建模权重预取和梯度回传变化。"
    return mode, boundary


def set_reference(results: dict, name: str) -> None:
    """Recompute deltas for the same windows without rerunning or ranking any schedule."""
    rows = results["candidates"]
    reference = rows.get(name)
    if not reference or "error" in reference:
        raise ValueError(f"Unknown or rejected reference {name!r}")
    results["reference"] = name
    by_sample = {(window_key(row), row["rank"]): row for row in reference["samples"]}
    by_window = {window_key(row): row for row in reference["windows"]}
    for row in rows.values():
        for sample in row.get("samples", []):
            ref = by_sample[window_key(sample), sample["rank"]]
            if "ep_ends_us" in sample:
                sample["ep_reference_us"] = max(ref["ep_ends_us"])
            sample["reference_us"] = ref["end_us"]
            sample["delta_us"] = sample["end_us"] - ref["end_us"]
        for window in row.get("windows", []):
            ref = by_window[window_key(window)]
            window.update(reference_rank=ref["rank"], reference_us=ref["end_us"],
                          delta_us=window["end_us"] - ref["end_us"])
        if "error" not in row:
            row["median_delta_us"] = median(w["delta_us"] for w in row["windows"])

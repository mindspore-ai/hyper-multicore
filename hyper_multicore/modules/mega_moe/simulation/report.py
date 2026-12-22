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
"""Self-contained HTML and Perfetto timelines. No training-time dependencies."""
from collections import Counter
import gzip
from html import escape
import json

from pathlib import Path

from hyper_multicore.diagnostics.simulator.worker import worker, worker_lane
from .replay import Replay
from .profile import Sample


_TRACK_BASE = {"Cube": 0, "AIV0": 1000, "AIV1": 2000}


def _track(lane):
    group, core = worker_lane(lane)
    return _TRACK_BASE[group] + core, f"{group} {core}"


def trace(sample: Sample, predicted: Replay | None = None) -> list[dict]:
    """Retain fixed prologue, queue work, and non-queue reduction as separate spans."""
    events = []
    lanes = {}
    for queue in sample.plan["queues"]:
        lane = worker(queue)
        tid, label = _track(lane)
        lanes.update(dict.fromkeys(queue["tasks"], lane))
        for name, args in (("thread_name", {"name": label}), ("thread_sort_index", {"sort_index": tid})):
            events.append({"ph": "M", "pid": 1, "tid": tid, "name": name, "args": args})

    def _add(name, lane, start, duration, **args):
        events.append({"ph": "X", "pid": 1, "tid": _track(lane)[0], "name": name, "ts": round(start, 3),
                           "dur": round(duration, 3), "args": args})

    spans = sample.spans if predicted is None else predicted.spans
    for tid, (start, duration) in spans.items():
        task = sample.tasks[tid]
        lane = lanes[tid] if predicted is None else predicted.owners[tid]
        _add(task["stage"], lane, start, duration, task_id=tid, expert=task["expert"],
             original_worker=_track(lanes[tid])[1], moved=lane != lanes[tid])
    fixed = predicted.fixed if predicted is not None and predicted.fixed is not None else sample.fixed
    for lane, name, start, duration in fixed:
        _add(name, lane, start, duration, fixed=True)
    if predicted is not None:
        for lane, start, duration, tid in predicted.waits:
            _add("ReadyQueueWait", lane, start, duration, next_task=tid)
    return events


def _axes(labels, slots, end):
    """Render worker labels and the common millisecond time scale."""
    rows = []
    for tid in sorted(labels):
        y = 25 + 9 * slots[tid]
        if slots[tid] % 4 == 0:
            rows.append(f'<text x="0" y="{y+8}">{labels[tid]}</text>')
        rows.append(f'<path stroke="#edf1f6" d="M70 {y+8}h1400"/>')
    for index in range(11):
        x = 70 + index * 140
        rows.append(f'<text x="{x-10}" y="15">{index*end/10000:.2f}</text>')
    return rows


def _timeline(events, end):
    """Render every worker on the same time scale."""
    labels = {e["tid"]: e["args"]["name"] for e in events if e["name"] == "thread_name"}
    slots = {tid: i for i, tid in enumerate(sorted(labels))}
    stages = Counter(e["name"] for e in events if e["ph"] == "X" and e["name"] != "ReadyQueueWait")
    palette = ["#12669b", "#ae522b", "#168477", "#714bb5", "#4389bd", "#d19621", "#d05d83", "#7c9340",
               "#9b3d51", "#3b5780", "#329dbe", "#976a49", "#667084", "#0e5455", "#73496e", "#917413"]
    colors = {stage: palette[i % len(palette)] for i, stage in enumerate(sorted(stages))}
    rows = _axes(labels, slots, end)
    legend = "".join(f'<span style="border-color:{c}">{escape(k)}</span>' for k, c in colors.items())
    for e in events:
        if e["ph"] != "X" or e["name"] not in colors:
            continue
        x, y = 70 + 1400 * e["ts"] / end, 25 + 9 * slots[e["tid"]]
        w = max(.15, 1400 * e["dur"] / end)
        task = e["args"].get("task_id", "fixed")
        origin = f' ← {e["args"]["original_worker"]}' if e["args"].get("moved") else ""
        title = escape(f'{labels[e["tid"]]}{origin} · #{task} · {e["name"]} · {e["ts"]:.1f} + {e["dur"]:.1f} μs')
        rows.append(f'<rect fill="{colors[e["name"]]}" x="{x:.2f}" y="{y}" width="{w:.2f}" height="8">'
                    f'<title>{title}</title></rect>')
    return f'<div>{legend}</div><svg viewBox="0 0 1510 {len(slots)*9+30}">{"".join(rows)}</svg>'


def _annotate_task(args, model, run):
    """A GET reads peer data and releases its credit locally."""
    tid = args.get("task_id")
    if tid in run.inferred_signals:
        args.update(inferred_trigger=run.inferred_signals[tid], credits=model.plan.credits.get(tid, 1))
    if tid in model.transfers.reads and tid in model.transfers.payloads:
        payloads = model.transfers.payloads[tid]
        args.update(transfer="GET", peer=payloads[0][0], payloads=payloads, credits=1)
    if tid in model.plan.remote:
        args.update(peer=model.plan.remote[tid], credits=model.plan.credits.get(tid, 1))
        if tid in model.transfers.payloads:
            args["payloads"] = model.transfers.payloads[tid]
    if tid in run.remote_parent:
        args["last_remote_credit"] = run.remote_parent[tid]


def write_trace(path: Path, models: list, runs: list, indices: list) -> None:
    """Stream one EP window a rank at a time in Perfetto's shared time domain."""
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as out:
        out.write('{"traceEvents":[')
        for index in indices:
            model, run = models[index], runs[index]
            rank = model.sample.plan["schedule"].get("ep_rank", 0)
            pid = rank + 1
            if index != indices[0]:
                out.write(",")
            json.dump({"ph": "M", "pid": pid, "tid": 0, "name": "process_name",
                       "args": {"name": f"EP rank {rank}"}}, out)
            for event in trace(model.sample, run):
                event["pid"] = pid
                if event["ph"] == "X":
                    event["ts"] += run.entry_us
                    _annotate_task(event["args"], model, run)
                out.write("," + json.dumps(event, separators=(",", ":"), allow_nan=False))
        out.write("]}")


def write_comparison(directory: Path, sample: Sample, results: dict, *, timelines: dict) -> None:
    """Plot the first invocation on one clock. Names are labels, never filesystem paths."""
    runs, rows = [], []
    runs.append(("observed", "采样实测", sample.measured_us, trace(sample), ""))
    for i, (name, row) in enumerate(results["candidates"].items()):
        label = escape(name)
        if "error" in row:
            rows.append(f'<tr><td>{label}</td><td colspan="6">{escape(row["error"])}</td></tr>')
            continue
        run = timelines[name]
        info = row["samples"][0]
        changes = sum(info["moved_by_stage"].values())
        rows.append(f'<tr><td><a href="#run{i}">{label}</a></td><td>{row["median_delta_us"]:+.1f}</td>'
                    f'<td>{run.end_us:.1f}</td><td>{run.cube_us:.1f}</td><td>{run.combine_us:.1f}</td>'
                    f'<td>{info["tail_us"]:.1f}</td><td>{changes}</td></tr>')
        policy = escape(json.dumps(row["policy"]))
        waits = "　".join(f'{group} · {w["stage"]} #{w["before"]} ({w["us"]:.1f} μs)'
                          for group, w in info["longest_wait"].items())
        detail = (f'<code>{policy}</code>'
                  f'<p>各组最长单次等待及其后继任务　{escape(waits)}</p>')
        events = trace(sample, run)
        runs.append((f"run{i}", label, run.end_us, events, detail))
    end = max(item[2] for item in runs)
    charts = [f'<section id="{key}"><h2>{label} · {elapsed/1000:.3f} ms</h2>'
              f'{detail}{_timeline(events, end)}</section>' for key, label, elapsed, events, detail in runs]
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>MegaMoE · 编排对比</title>
<style>body{{font:16px system-ui;margin:2% auto;width:94%;max-width:1700px;color:#18324b}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:right;padding:9px;border-bottom:1px solid #dae4ee}}
td:first-child,th:first-child{{text-align:left}}a,code{{color:#156471}}
span{{display:inline-block;font:12px monospace;border-left:9px solid;margin:4px;padding-left:4px}}
svg{{width:100%;font:11px monospace;fill:#203550}}section{{padding-top:10px}}</style>
<h1>MegaMoE · {escape(results["phase"])} · {escape(results["mode"])}</h1>
<p>{results["sample_count"]} 份样本，{results["window_count"]} 个窗口。Δ 为各窗口最晚 rank 完成时间之差的中位数，候选减 <code>{escape(results.get("reference", "baseline"))}</code>，单位 μs。
其余列和下方全核时间线取第一份样本。基准行使用原编排模拟。</p>
<p>{escape(str(sample.labels))}　横轴为 ms，悬停查看任务。{escape(results["assumptions"])}</p>
<table><tr><th>方案</th><th>Δ μs</th><th>跨度 μs</th><th>Cube 结束</th><th>Combine 结束</th>
<th>Cube 后尾部</th><th>跨核迁移数</th></tr>{"".join(rows)}</table>{"".join(charts)}</html>"""
    (directory / "comparison.html").write_text(html, encoding="utf-8")

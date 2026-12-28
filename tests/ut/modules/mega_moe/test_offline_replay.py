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
"""Regression coverage for ready selection, event credits and sample pairing."""
import gzip
import json
from types import SimpleNamespace
import sys

import pytest

from hyper_multicore.schedule_simulator import main
from hyper_multicore.modules.mega_moe.simulation.batch import set_reference, simulate
from hyper_multicore.modules.mega_moe.simulation.events import event_table
from hyper_multicore.modules.mega_moe.simulation.presets import export_preset
from hyper_multicore.modules.mega_moe.simulation.replay import Simulator
from hyper_multicore.modules.mega_moe.simulation.transport import fragments
from hyper_multicore.modules.mega_moe.simulation.profile import INVALID, Sample, load_profile
from hyper_multicore.modules.mega_moe.simulation.report import write_trace


def _sample(tmp_path):
    """Two workers jointly release a downstream task via an event pair."""
    plan = {"version": 1, "layout": "explicit", "schedule": {"phase": "forward"},
            "target": {"ep_size": 1, "num_experts": 2, "ready_depth": 2, "early_replay_quant_experts": 0},
            "event_triggers": [0, 2, 1], "policy": {},
            "queues": [{"kind": "aic", "worker": 0, "tasks": [0, 1, 3], "queue_ready_lookahead": 2},
                       {"kind": "aiv", "worker": 0, "tasks": [2], "queue_ready_lookahead": 1}],
            "tasks": {i: {"stage": "math", "expert": 0, "trigger_event": trigger,
                          "dependent_events": [1, 2] if i == 3 else []}
                      for i, trigger in enumerate([1, 2, 1, INVALID])}}
    events = [{"ph": "X", "name": "Math", "ts": start, "dur": duration,
               "args": {"core_type": "AIV" if i == 2 else "AIC", "task_id": i, "block_id": 0,
                        "phase": "forward", "rank": 0, "invocation_id": 7}}
              for i, (start, duration) in enumerate([(0, 2), (2, 4), (0, 26), (26, 3)])]
    path = tmp_path / "plan.json"
    trace = tmp_path / "trace.json"
    path.write_text(json.dumps(plan))
    trace.write_text(json.dumps({"traceEvents": events}))
    return Sample.load(path, trace)


def test_event_threshold(tmp_path):
    """Wait for both event credits before releasing the consumer."""
    sample = _sample(tmp_path)
    sim = Simulator(sample)
    result = sim.run()
    assert result.spans[3] == (26, 3)
    assert result.parent[3] == 2
    assert (26, 2) in result.releases.values()
    assert result.waits == [(("aic", 0), 6, 20, 3)]


def test_profile_integrity(tmp_path):
    """Missing, duplicate and dropped events invalidate a sample."""
    _sample(tmp_path)
    path = tmp_path / "trace.json"
    doc = json.loads(path.read_text())
    records = doc["traceEvents"]
    for error, rows in [("Duplicate", records + [records[0]]), ("missing", records[:-1])]:
        path.write_text(json.dumps({"traceEvents": rows}))
        with pytest.raises(ValueError, match=error):
            Sample.load(tmp_path / "plan.json", path)
    (tmp_path / "manifest.json").write_text(json.dumps({"metadata": {"droppedRecordCount": 1}}))
    with pytest.raises(ValueError, match="dropped"):
        Sample.load(tmp_path / "plan.json", path)


def test_route_annotation_and_plan_identity(tmp_path):
    """Pair by plan fingerprint and reject missing per-invocation metadata on new snapshots."""
    _sample(tmp_path)
    path = tmp_path / "plan.json"
    trace = tmp_path / "trace.json"
    plan = json.loads(path.read_text())
    plan.update(capture="route_rows", plan_sha256="example")
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Missing schedule"):
        Sample.load(path, trace)
    data = json.loads(trace.read_text())
    args = data["traceEvents"][0]["args"]
    args["rsi"] = {"plan_id": "other"}
    trace.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different worker"):
        Sample.load(path, trace)
    args["rsi"] = {"plan_id": "example", "shared_rows": 128}
    trace.write_text(json.dumps(data))
    assert Sample.load(path, trace).workload["shared_rows"] == 128


def test_named_candidates(tmp_path):
    """An invalid or slower candidate cannot alter the reference or another run."""
    sample = _sample(tmp_path)
    options = {"keep": {}, "bad": {"backward_lead": 1}}
    result = simulate([sample], options)
    rows = result["candidates"]
    assert list(rows) == ["baseline", *options]
    assert rows["keep"] == rows["baseline"]
    assert rows == simulate([sample], dict(reversed(options.items())))["candidates"]
    with pytest.raises(ValueError, match="rejected"):
        export_preset([result], "bad")
    with pytest.raises(ValueError, match="Duplicate rank"):
        simulate([sample, sample], options)


def test_candidates_cli_requires_explicit_export(tmp_path, monkeypatch):
    """No automatic selection, including when there is only one valid policy."""
    _sample(tmp_path)
    candidates = tmp_path / "options.yaml"
    candidates.write_text("a<b: {}\nbad: {unknown: 1}")
    for name in ("compare", "export"):
        out = tmp_path / name
        args = ["hmc-sim", "simulate", "--sample", str(tmp_path / "plan.json"), str(tmp_path / "trace.json"),
                "--candidates", str(candidates), "--output", str(out)]
        monkeypatch.setattr(sys, "argv", args + (["--export", "a<b"] if name == "export" else []))
        main()
        assert (out / "preset.yaml").exists() == (name == "export")
        assert "a&lt;b" in (out / "comparison.html").read_text()
        metrics = json.loads((out / "metrics.json").read_text())
        assert "selected" not in metrics and "error" in metrics["candidates"]["bad"]


def _peer(rank):
    """Two ranks rotate peer order. Dispatch gates Up and returned Combine gates the tail."""
    stages = ("dispatch", "dispatch", "up", "combine", "combine", "terminate")
    indices = (rank, 1 - rank, 0, rank, 1 - rank, 0)
    signals = (rank + 1, 2 - rank, 3, 4, 4, INVALID)
    deps = (0, 0, rank + 1, 3, 3, 4)
    tasks = {i: {"stage": stage, "expert": None, "index": indices[i],
                 "trigger_event": signals[i], "dependent_event": deps[i]}
             for i, stage in enumerate(stages)}
    plan = {"target": {"ep_size": 2, "num_experts": 2, "dispatch_mode": "push"},
            "schedule": {"phase": "forward", "ep_rank": rank}, "event_triggers": [0, 2, 2, 1, 2],
            "queues": [{"kind": "aic", "worker": 0, "tasks": [2], "queue_ready_lookahead": 1},
                       {"kind": "aiv", "worker": 1, "tasks": [0, 1, 3, 4, 5], "queue_ready_lookahead": 1}],
            "tasks": tasks}
    labels = {"rank": rank + 4, "phase": "forward", "printed_step": 12, "layer": 20, "microbatch_index": 0}
    spans = {i: (0, d) for i, d in enumerate((10, 30 if rank else 10, 20, 10, 10, 1))}
    return Sample(plan, tasks, spans, {("aic", 0): 0, ("aiv", 1): 0}, [], {}, 100, labels)


def _capture(traces):
    def _save(name, row, models, runs, indices):
        del row, models, indices
        traces[name] = runs[0]
    return _save


def test_joint_rejection_is_scoped_to_a_window(monkeypatch):
    """Keep validated windows for inspection without ranking or exporting partial coverage."""
    samples = [_peer(rank) for rank in (1, 0) for _ in range(2)]
    for i, sample in enumerate(samples):
        sample.labels["chunk"] = i % 2
        sample.workload = {"shared_rows": i % 2 + 1, "dispatch_rows": [1, 1], "combine_rows": [1, 1]}

    def _build(plan, changes, rows, **_kwargs):
        if rows == 1 and changes["limit"]:
            raise ValueError("incompatible window")
        return plan["queues"]

    monkeypatch.setattr("hyper_multicore.modules.mega_moe.simulation.batch.compile_queues", _build)
    result = simulate(samples, {"partial": {"limit": True}, "control": {}}, joint_ep=True)
    set_reference(result, "control")
    row = result["candidates"]["partial"]
    assert row["error"] == "incompatible window" and row["valid_windows"] == 1
    assert row["rejected_windows"][0]["chunk"] == 0 and row["windows"][0]["chunk"] == 1
    assert row["windows"][0]["delta_us"] == 0 and "median_delta_us" not in row
    with pytest.raises(ValueError, match="rejected"):
        export_preset([result], "partial")


def test_joint_credits_follow_peer_and_return():
    """A rank's remote dispatch and the matching return both affect another rank's timing."""
    samples = [_peer(1), _peer(0)]
    traces = {}
    report = simulate(samples, {"same": {}}, joint_ep=True, on_replay=_capture(traces))
    run = traces["baseline"]
    assert run.spans[2] == (20, 20)
    assert run.remote_parent[2] == (0, 1)
    assert run.spans[5] == (80, 1)
    assert run.remote_parent[5] == (0, 4)
    assert report["candidates"]["same"]["median_delta_us"] == 0


def test_joint_input_integrity():
    """Reject missing peers and inconsistent event counters before simulation."""
    samples = [_peer(0), _peer(1)]
    with pytest.raises(ValueError, match="complete EP"):
        simulate(samples[:1], {}, joint_ep=True)
    with pytest.raises(ValueError, match="Duplicate EP"):
        simulate(samples[:1] * 2, {}, joint_ep=True)
    samples[1].plan["transfer_split"] = {"dispatch": 4096, "combine": 2048}
    with pytest.raises(ValueError, match="one model"):
        simulate(samples, {}, joint_ep=True)
    del samples[1].plan["transfer_split"]
    samples[1].plan["event_triggers"][4] = 3
    with pytest.raises(ValueError, match="credits"):
        simulate(samples, {}, joint_ep=True)


def test_detailed_trace_and_prologue(tmp_path):
    """Only distinct worker publications count. A consumer can run before its recorded start."""
    _sample(tmp_path)
    trace = tmp_path / "trace.json"
    doc = json.loads(trace.read_text())
    doc["megaKernelCycleTrace"] = {"detailedTaskNames": True}
    event = doc["traceEvents"][0]
    doc["traceEvents"].append({**event, "name": "Expert0_Math_TriggerEvent_task1"})
    trace.write_text(json.dumps(doc))
    sample = Sample.load(tmp_path / "plan.json", trace)
    sample.plan["prologue_events"] = {"PrepareReplayX": 3}
    sample.plan["event_triggers"].append(2)
    sample.tasks[3].update(stage="restore_input_dispatch", dependent_events=[3])
    sample.fixed = [(("aiv", lane), "PrepareReplayX", 0, dur) for lane, dur in [(0, 12), (2, 16)]]
    assert Simulator(sample).run(poll_us=0).spans[3] == (16, 3)
    sample.fixed[1] = sample.fixed[0]
    with pytest.raises(ValueError, match="distinct PrepareReplayX"):
        Simulator(sample)


def test_joint_route_rows():
    """Self and empty transfers preserve event credits and route counts."""
    samples = [_peer(0), _peer(1)]
    for s in samples:
        s.plan["transfer_split"] = {"dispatch": 4, "combine": 4}
        s.plan["target"].update(hidden_size=1024, forward_dispatch_dtype="mxfp8", fuse_token_permute=True)
        s.plan["transfers"] = {"dispatch": {"split_rows": 4, "scalar_bytes": 4, "pairs": []},
                               "combine": {"split_rows": 4, "scalar_bytes": 0, "pairs": []}}
    samples[0].workload = {"dispatch_rows": [4, 2], "combine_rows": [4, 0]}
    samples[1].workload = {"dispatch_rows": [0, 4], "combine_rows": [2, 4]}
    traces = {}
    simulate(samples, {}, joint_ep=True, on_replay=_capture(traces))
    assert traces["baseline"].transport["dispatch"]["bytes"] == 2 * (1024 + 32 + 4)
    assert "combine" not in traces["baseline"].transport
    assert traces["baseline"].spans[0] == (0, 10)
    assert traces["baseline"].spans[1] == (10, 10)
    assert traces["baseline"].spans[4][1] == 10
    samples[0].workload["combine_rows"] = [4, 1]
    with pytest.raises(ValueError, match="Inconsistent route"):
        simulate(samples, {}, joint_ep=True)


def test_joint_rendezvous_and_tail():
    """A shorter rendezvous gives the later rank a delayed entry on the EP clock."""
    samples = [_peer(0), _peer(1)]
    for sample, gate in zip(samples, (5, 35)):
        sample.fixed = [(("aiv", 1), "ReadyHandshake", 0, gate), (("aiv", 0), "TokenUnpermute", 100, 12)]
        sample.ready[("aiv", 1)] = gate
    traces = {}
    simulate(samples, {}, joint_ep=True, on_replay=_capture(traces))
    run = traces["baseline"]
    assert run.entry_us == 30
    assert run.spans[0][0] == 5
    assert run.fixed[1][2] == run.combine_ready_us
    assert run.end_us == run.combine_ready_us + 12
    assert samples[0].fixed[0][-1] == 5


def test_single_profile_and_event_tables(tmp_path):
    """Validate an unbound capture, a self-contained capture and a broken reference."""
    sample = _sample(tmp_path)
    samples, raw = load_profile(tmp_path)
    assert not samples and raw[0]["measured_us"] == 29
    path = tmp_path / "trace.json"
    data = json.loads(path.read_text())
    item = {"invocationId": 7, "executionPlanId": "plan", "workload": {"shared_rows": 64}}
    data.update(megaKernelCycleTrace={"invocations": [item]}, executionPlans={"plan": sample.plan})
    path.write_text(json.dumps(data))
    samples, raw = load_profile(path, "forward")
    assert len(samples) == 1 and not raw and samples[0].workload == item["workload"]
    measured = event_table(samples[0])
    assert measured["events"][1] == {"threshold": 2}
    assert measured["idle"][0]["previous"] == 1 and measured["idle"][0]["following"] == 3
    replay = event_table(samples[0], Simulator(samples[0]).run())
    assert replay["events"][1] == {"threshold": 2, "release_us": 26, "last_credit": 2}
    item["executionPlanId"] = "absent"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="execution plan"):
        load_profile(path)


def test_metrics_only_named_control(tmp_path, monkeypatch):
    """Keep the same explicit reference across samples and windows."""
    _sample(tmp_path)
    candidates = tmp_path / "policies.yaml"
    candidates.write_text('ctrl: {}')
    out = tmp_path / "result"
    command = ["hmc-sim", "simulate", "--sample", str(tmp_path / "plan.json"), str(tmp_path / "trace.json"),
               "--candidates", str(candidates), "--output", str(out),
               "--reference", "ctrl", "--metrics-only"]
    monkeypatch.setattr(sys, "argv", command)
    main()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["reference"] == "ctrl"
    row = metrics["candidates"]["ctrl"]
    assert row["median_delta_us"] == 0
    assert row["samples"][0]["measured_finish_us"] == 29
    assert row["windows"][0]["queue_path"]["end_us"] == 29
    assert row["samples"][0]["wait_breakdown_us"]["local"] == 20
    assert not (out / "comparison.html").exists() and not (out / "events.json.gz").exists()
    assert not list(out.glob("queue-*.json.gz"))


def test_cli_queue_analysis(tmp_path, monkeypatch):
    """Queue evidence and the compact path must refer to the same task, event and clock."""
    _sample(tmp_path)
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["hmc-sim", "analyze", "--sample", str(tmp_path / "plan.json"),
                                      str(tmp_path / "trace.json"), "--output", str(out)])
    main()
    baseline = json.loads((out / "metrics.json").read_text())["candidates"]["baseline"]
    with gzip.open(out / baseline["analysis"]) as stream:
        evidence = json.load(stream)
    steps = evidence["critical_path"]
    assert [s["task"] for s in steps] == [2, 3]
    assert steps[-1]["edge"] == "local" and steps[-1]["event"] == 1
    assert steps[-1]["task"] == baseline["windows"][0]["queue_path"]["task"]
    assert evidence["producer_impacts"][0]["producer"] == [0, 2]
    assert "队列关键路径" in (out / "comparison.html").read_text()


def test_physical_puts_and_logical_credits():
    """Two remote writes use one PUT task. Empty indexed tails signal on tile zero."""
    target = {"num_experts": 2, "dispatch_mode": "push", "fuse_token_permute": True,
              "hidden_size": 128, "input_replay_dtype": "bf16"}
    transfer = {"split_rows": 4, "scalar_bytes": 0, "pairs": []}
    plan = {"target": target, "transfers": {"combine": {**transfer, "pairs": [[6, 1]]},
                                           "restore_input_dispatch": transfer}}
    tasks = {i: {"stage": "restore_input_dispatch", "index": i} for i in range(6)}
    tasks.update({i + 6: {"stage": "combine", "index": i} for i in range(2)})
    workload = {"dispatch_rows": [0, 5], "combine_rows": [1, 2]}
    sample = SimpleNamespace(plan=plan, tasks=tasks, workload=workload)
    peers = dict(enumerate([0, 0, 0, 1, 1, 1, 0, 1]))
    payloads, counts = fragments(sample, peers)
    assert counts == dict(enumerate([3, 0, 0, 2, 1, 0]))
    assert payloads[3] == [(1, 4 * 256)] and payloads[4] == [(1, 256)]
    assert payloads[6] == [(0, 256), (1, 512)] and not payloads[7]
    sample.workload["dispatch_rows"][0] = 13
    with pytest.raises(ValueError, match="row count"):
        fragments(sample, peers)


def test_ep_trace_clock_and_credit_source(tmp_path):
    """The exported traces include every EP rank with the same alignment as the window metrics."""
    samples = [_peer(1), _peer(0)]
    for sample, gate in zip(samples, (10, 20)):
        sample.fixed = [(("aiv", 1), "ReadyHandshake", 0, gate)]
        sample.ready[("aiv", 1)] = gate
    path = tmp_path / "ep.json.gz"

    def _save(name, row, models, runs, indices):
        del name, row
        write_trace(path, models, runs, indices)

    result = simulate(samples, {}, joint_ep=True, on_replay=_save)
    assert result["candidates"]["baseline"]["windows"][0]["clock"] == "ready_handshake"
    with gzip.open(path) as stream:
        events = json.load(stream)["traceEvents"]
    assert {e["pid"] for e in events} == {1, 2}
    assert [e["ts"] for e in events if e["name"] == "dispatch" and e["args"]["task_id"] == 0] == [20, 20]
    assert any(e["args"].get("last_remote_credit") == [0, 1] for e in events)
    up = next(e for e in events if e["pid"] == 2 and e["name"] == "up")
    assert up["args"]["release_us"] == 40
    assert up["args"]["window_open_us"] == 10
    samples[0].fixed = []
    with pytest.raises(ValueError, match="Missing ReadyHandshake"):
        simulate(samples, {}, joint_ep=True)


@pytest.mark.parametrize("rank", [0, 1])
def test_balanced_dispatch_uses_local_expert_slot(rank):
    """One sample predicts the same fan-in as two identically timed, rotated queues."""
    samples = [_peer(0), _peer(1)]
    for s in samples:
        s.plan["target"]["fuse_token_permute"] = True
        s.spans[1] = (0, 30)
    sample = samples[rank]
    runs = {}
    simulate(samples, {}, joint_ep=True, on_replay=_capture(runs))
    paired = runs["baseline"]
    metrics = simulate([sample], {}, balanced=True, on_replay=_capture(runs))
    result = runs["baseline"]
    assert result.spans == paired.spans
    assert result.spans[2] == (40, 20)
    assert result.combine_ready_us == paired.combine_ready_us
    assert metrics["mode"] == "balanced"
    assert event_table(sample, result)["events"][rank + 1]["inferred"]
    assert result.inferred_signals == {0: rank + 1, 1: rank + 1}
    assert Simulator(sample).run().spans[2][0] == 0
    with pytest.raises(ValueError, match="one sampled rank"):
        simulate(samples, {}, balanced=True)
    sample.plan["target"]["fuse_token_permute"] = False
    with pytest.raises(ValueError, match="indexed rank"):
        simulate([sample], {}, balanced=True)


def test_balanced_candidate_changes_arrival_and_overlap():
    """Issuing a send later delays the consumer; overlapping workers count only once."""
    s = _peer(0)
    s.plan["target"].update(fuse_token_permute=True, hidden_size=32, forward_dispatch_dtype="bf16")
    s.plan["transfers"] = {k: {"split_rows": 8, "scalar_bytes": 0, "pairs": []}
                           for k in ("dispatch", "combine")}
    s.workload = {"dispatch_rows": [4, 3], "combine_rows": [4, 3]}
    s.tasks[6] = dict(s.tasks[2], stage="quant", dependent_event=0, trigger_event=INVALID)
    s.spans[6] = (0, 20)
    queue = s.plan["queues"][1]
    queue["tasks"].insert(2, 6)
    model = Simulator(s, balanced=True)
    first = model.run()
    second = model.run_queues([s.plan["queues"][0], dict(queue, tasks=[6, 0, 1, 3, 4, 5])])
    assert first.transport["dispatch"]["bytes"] == 3 * 64
    assert second.spans[2][0] - first.spans[2][0] == 20
    assert second.end_us - first.end_us == 20
    row = simulate([s], {}, balanced=True)["candidates"]["baseline"]["samples"][0]
    assert row["communication"]["active_us"] == 40
    assert row["communication"]["outside_cube_us"] == 40


def test_pull_prefetch_is_part_of_dispatch(tmp_path):
    """Rejoin the two task intervals produced by the cycle trace exporter."""
    _sample(tmp_path)
    path = tmp_path / "trace.json"
    trace = json.loads(path.read_text())
    event = trace["traceEvents"][2]
    prefix = {**event, "name": "Expert0_Dispatch_IndexPrefetch_task1", "dur": 8}
    event.update(name="Expert0_Dispatch_task1", ts=8, dur=18)
    trace["traceEvents"].append(prefix)
    path.write_text(json.dumps(trace))
    assert Sample.load(tmp_path / "plan.json", path).spans[2] == (0, 26)
    event["ts"] += 1
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Unmatched prefetch"):
        Sample.load(tmp_path / "plan.json", path)


def test_pull_credits_and_mixed_precision():
    """GETs release local credits even for empty tiles, Combine still returns to the peer."""
    samples = [_peer(0), _peer(1)]
    for rank, sample in enumerate(samples):
        sample.plan["target"].update(dispatch_mode="pull", hidden_size=128, forward_dispatch_dtype="mxfp8",
                                     backward_dispatch_dtype="bf16", fuse_token_permute=True)
        sample.plan["transfers"] = {k: {"split_rows": 4, "scalar_bytes": 4, "pairs": []}
                                    for k in ("dispatch", "combine")}
        sample.plan["transfers"]["dispatch"]["scalar_bytes"] = 8
        sample.tasks[1]["trigger_event"] = rank + 1
        sample.workload = {"dispatch_rows": [0, 3], "combine_rows": [0, 3]}
    model = Simulator(samples[0], joint_ep=True)
    assert model.plan.remote == {3: 0, 4: 1}
    assert model.transfers.reads == {0, 1} and not model.plan.credits
    assert model.transfers.payloads[1] == [(1, 3 * (128 + 4 + 8))]
    runs = {}
    simulate(samples, {}, joint_ep=True, on_replay=_capture(runs))
    assert runs["baseline"].spans[2][0] == 20
    assert runs["baseline"].remote_parent == {5: (1, 4)}

    samples[0].workload["combine_rows"] = [1, 2]
    with pytest.raises(ValueError, match="same received rows"):
        simulate(samples, {}, joint_ep=True)


def test_repeated_invocation_pairing(tmp_path):
    """Local invocation IDs select records, while the ordinal and chunk identify a shared window."""
    _sample(tmp_path)
    path = tmp_path / "trace.json"
    data = json.loads(path.read_text())
    data["traceEvents"] = [
        {**item, "args": {**item["args"], "chunk_id": chunk, "invocation_id": index}}
        for index, chunk in ((20, 0), (12, 1), (3, 0)) for item in data["traceEvents"]
    ]
    path.write_text(json.dumps(data))
    meta = {"job_id": "experiment", "recovery_attempt": 2, "ep_members": [4, 5]}
    (tmp_path / "manifest.json").write_text(json.dumps({"metadata": meta}))
    _, records = load_profile(path)
    assert [(r["invocation_id"], r["chunk"], r["occurrence"]) for r in records] == [
        (3, 0, 0), (12, 1, 0), (20, 0, 1)]
    assert all(records[0][k] == v for k, v in meta.items())
    assert load_profile(path, invocation=20)[1] == records[-1:]
    data["megaKernelCycleTrace"] = {"job_id": "different"}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Conflicting job_id"):
        load_profile(path)


def test_joint_capture_identity():
    """A recovery or change of EP members must not silently splice two groups together."""
    samples = [_peer(0), _peer(1)]
    for sample in samples:
        sample.labels.update(job_id="A", recovery_attempt=1, ep_members=[4, 5])
    samples[1].labels["recovery_attempt"] = 2
    with pytest.raises(ValueError, match="recovery"):
        simulate(samples, {}, joint_ep=True)
    samples[1].labels.update(recovery_attempt=1, rank=6)
    with pytest.raises(ValueError, match="members"):
        simulate(samples, {}, joint_ep=True)


def test_indexed_joint_replay_preserves_physical_stride():
    """An empty guest after each home slot leaves remote indices 0 and 2 on both peers."""
    samples = [_peer(0), _peer(1)]
    for rank, sample in enumerate(samples):
        sample.plan.update(queue_view="empty", plan_sha256=f"view-{rank}",
                           geometry={"balanced_indexed_push": False}, transfer_split={"dispatch": 4, "combine": 4})
        sample.plan["target"].update(num_experts=4, hidden_size=128, forward_dispatch_dtype="mxfp8",
                                     backward_dispatch_dtype="mxfp8", input_replay_dtype="mxfp8",
                                     fuse_token_permute=True, fuse_route_metadata=True)
        sample.plan["transfers"] = {s: {"partitions": 4, "split_rows": 4, "scalar_bytes": 0, "pairs": []}
                                    for s in ("dispatch", "combine")}
        for task in sample.tasks.values():
            task["index"] *= 2
        sample.workload = {
            "replica": {"copies": [[-1], [-1]], "counts_by_source": [[2, 0, 2, 0]] * 2,
                        "rank_nodes": [0, 1], "mte_edges": [[1, 0], [0, 1]], "receive_percent": 125,
                        "queue_view": "empty"},
            "dispatch_rows": [2, 0, 2, 0], "combine_rows": [2, 0, 2, 0],
        }
    with pytest.raises(ValueError, match="symmetric"):
        simulate(samples[:1], {}, symmetric_ep="auto")
    with pytest.raises(ValueError, match="complete EP"):
        simulate(samples[:1], {})
    traces = {}
    report = simulate(samples, {"same": {}}, joint_ep=True, on_replay=_capture(traces))
    assert report["timing_scope"] == "worker_queues"
    assert traces["same"].transport["dispatch"]["bytes"] == 2 * (128 + 4)
    assert report["candidates"]["same"]["median_delta_us"] == 0
    with pytest.raises(ValueError, match="matching --base-preset"):
        export_preset([report], "same")
    samples[1].workload["replica"]["rank_nodes"][1] = 0
    with pytest.raises(ValueError, match="Inconsistent replica placement"):
        simulate(samples, {}, joint_ep=True)
    samples[1].workload["dispatch_rows"][1] = 1
    with pytest.raises(ValueError, match="Missing active transfer"):
        simulate(samples, {}, joint_ep=True)


def test_empty_worker_reuse_stays_within_the_captured_resource_class(tmp_path):
    """Old traces use peer medians. A later measured entry constrains migrated tasks."""
    sample = _sample(tmp_path)
    extra = {"kind": "aic", "worker": 1, "tasks": [], "queue_ready_lookahead": 1}
    sample.plan["queues"].append(extra)
    first, vector, _ = sample.plan["queues"]
    queues = [dict(first, tasks=[0, 3]), vector, dict(extra, tasks=[1])]
    model = Simulator(sample)
    assert model.run_queues(queues).spans[1] == (0, 4)
    assert ("aic", 1) not in sample.ready
    path = tmp_path / "trace.json"
    data = json.loads(path.read_text())
    data["megaKernelCycleTrace"] = {"invocations": [{"invocationId": 7, "idleWorkerEntryUs": [["aic", 1, 8]]}]}
    path.write_text(json.dumps(data))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(sample.plan))
    measured = Simulator(Sample.load(plan, path))
    assert measured.run_queues(queues).spans[1] == (8, 4)
    assert measured.run().spans == model.run().spans
    with pytest.raises(ValueError, match="known entry"):
        measured.run_queues([*queues[:-1], dict(extra, worker=2, tasks=[1])])

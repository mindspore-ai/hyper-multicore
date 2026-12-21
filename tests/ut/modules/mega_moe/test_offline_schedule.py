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
"""Check offline schedule binding against actual MXFP8 task builders."""
from contextlib import closing
from dataclasses import replace
import json

import pytest
import torch
import yaml

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions
from hyper_multicore.experimental import (
    MegaMoeSchedulerOptions, MegaMoeTuningOptions, PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import finalize_backward_vector_schedule
from hyper_multicore.modules.mega_moe.backends.mxfp8.profile_plan import schedule_capture, snapshot
from hyper_multicore.modules.mega_moe.preset import read_preset
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.simulation.batch import simulate
from hyper_multicore.modules.mega_moe.simulation.geometry import native_plan
from hyper_multicore.modules.mega_moe.simulation.presets import compile_queues, export_preset
from hyper_multicore.modules.mega_moe.simulation.symmetric import SymmetricLayout
from hyper_multicore.modules.mega_moe.simulation.profile import Sample
from hyper_multicore.diagnostics.simulator.worker import worker
from hyper_multicore.scheduler.runtime import serialize_runtime_config


def _spec(ep=8, cores=32):
    return MegaMoeSpec(
        8192, 3584, 1792, ep * 8, 8, 1.25, 65536, ep, None, 0, cores,
        precision="mxfp8", architecture=3510, dispatch_mode="push", ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine="udma", udma_dual_qp=True, pair_peer_puts=True, early_replay_quant_experts=2,
        forward_dispatch_dtype="mxfp8", partial_weight_grad_dtype="float32", fuse_backward_epilogue=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True),
        backward_schedule=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
    )


@pytest.mark.parametrize("ep,mode", [(8, "pull"), (8, "push"), (32, "push")])
@pytest.mark.parametrize("forward", [True, False])
def test_final_queue_roundtrip(ep, mode, forward):
    """The profiler is read-only and native rebuilding reproduces each candidate queue."""
    spec = replace(_spec(ep), dispatch_mode=mode)
    host = build_mxfp8_runtime(spec, forward=forward)
    if not forward:
        host = finalize_backward_vector_schedule(fuse_input_replay(host, spec), spec)
    original = serialize_runtime_config(host.config)
    before = snapshot(host, spec)
    buffers = [None] * host.buffer_count
    for name in ("dispatch", "combine"):
        slot = host.graph.get_op(name).param_positions[3]
        buffers[slot] = torch.tensor([spec.hidden_size, 2 * spec.hidden_size])
    trace = {"megaKernelCycleTrace": {}, "traceEvents": [{"ph": "X", "args": {}}, {"ph": "X", "args": {}}]}
    schedule_capture(buffers, host, spec, "forward" if forward else "backward")("task")(trace)
    meta = trace["megaKernelCycleTrace"]
    annotation = meta["workload"]
    assert trace["executionPlans"][meta["executionPlanId"]]["plan_sha256"] == before["plan_sha256"]
    assert annotation["dispatch_rows"] == annotation["combine_rows"] == [1, 2]
    assert annotation["node"]
    transfers = before["transfers"]
    scalar_bytes = 4 if mode == "push" else (8 if forward else 0)
    assert transfers["dispatch"]["scalar_bytes"] == scalar_bytes
    assert transfers["combine"]["scalar_bytes"] == (0 if forward else 4)
    if not forward:
        assert transfers["restore_input_dispatch"]["scalar_bytes"] == 0
    assert not trace["traceEvents"][1]["args"]
    assert serialize_runtime_config(host.config) == original
    plan = json.loads(json.dumps(before))
    changes = {"queue_ready_lookahead": 8} if forward else {"early_replay_quant_experts": 4}
    selected = spec if forward else replace(spec, early_replay_quant_experts=4)
    expected = build_mxfp8_runtime(selected, forward=forward)
    if not forward:
        expected = finalize_backward_vector_schedule(fuse_input_replay(expected, selected), selected)
    assert compile_queues(plan, changes) == snapshot(expected, selected)["queues"]


def test_skip_unmodeled_launches():
    """A replica can select a different device queue. A tagged replay is not a second forward."""
    spec = _spec()
    host = build_mxfp8_runtime(spec, forward=True)
    replica = replace(spec, indexed_home_experts=spec.local_experts)
    assert schedule_capture([], host, replica, "forward") is None
    assert schedule_capture([], host, spec, "recompute") is None
    assert schedule_capture([], host, spec, "backward") is None


def test_snapshot_declares_replay_producer():
    """A real all-MXFP8 graph publishes replay credits from every math AIV."""
    spec = replace(_spec(), backward_dispatch_dtype="mxfp8", input_replay_dtype="mxfp8",
                   early_replay_quant_experts=0)
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    plan = snapshot(host, spec)
    event = plan["prologue_events"]["PrepareReplayX"]
    assert plan["event_triggers"][event] == spec.num_cube_cores
    assert {t["dependent_event"] for t in plan["tasks"].values()
            if t["stage"] == "restore_input_dispatch"} == {event}
    assert plan["transfer_split"] == {"dispatch": spec.dispatch_split, "combine": spec.combine_split}


def test_training_preset_roundtrip(tmp_path, monkeypatch):
    """Both phases use one preset. Explicit training settings retain precedence."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    results = []
    for phase in ("forward", "backward"):
        plan = native_plan(_spec(), phase, 8192)
        labels = {"phase": phase, "rank": 0, "printed_step": 1, "layer": 0, "microbatch_index": 0}
        sample = Sample(plan, plan["tasks"], {tid: (0, 1) for tid in plan["tasks"]},
                        {worker(q): 0 for q in plan["queues"]}, [], {}, 1, labels)
        changes = {} if phase == "forward" else {
            "early_replay_quant_experts": 4, "backward": {"vector": {"comm_aiv_work_sharing": "default"}}}
        results.append(simulate([sample], {"trial": changes}))
    path = tmp_path / "trial.yaml"
    original = read_preset("aiv_bound")
    original["tuning_options"]["device_route_receive_factor"] = 1.0
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(original))
    preset = export_preset(results, "trial", str(base))
    path.write_text(yaml.safe_dump(preset))
    for config in (preset, original):
        config["tuning_options"].pop("scheduler")
    assert preset == original
    kwargs = {"hidden_size": 3584, "intermediate_size": 1792, "num_experts": 64, "top_k": 8,
              "precision": "mxfp8", "preset": str(path),
              "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
              "recompute_options": MegaMoeRecomputeOptions(permute=True, activation=True)}
    # Inspect the resolved training configuration before allocating device resources.
    # pylint: disable=protected-access
    with closing(MegaMoeExperts(**kwargs)) as layer:
        spec = layer._resource_group.specification
        assert spec["early_replay_quant_experts"] == 4
        assert spec["backward_schedule"] is None
    path.unlink()
    tuning = MegaMoeTuningOptions(scheduler=MegaMoeSchedulerOptions(early_replay_quant_experts=1))
    with closing(MegaMoeExperts(**kwargs, tuning_options=tuning)) as layer:
        assert layer._resource_group.specification["early_replay_quant_experts"] == 1


def test_reject_unreproducible_plan():
    """Never reuse measured costs when the task graph or original queues differ."""
    spec = _spec()
    plan = snapshot(build_mxfp8_runtime(spec, forward=True), spec)
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        compile_queues(plan, {"cube_lead": 1})
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        compile_queues(plan, {"priority": {"unknown": 1}})
    plan["queues"][0]["tasks"].reverse()
    with pytest.raises(ValueError, match="queues differ"):
        compile_queues(plan, {"queue_ready_lookahead": 16})


def test_reject_changed_graph():
    """A preset that changes task producers needs a fresh trace."""
    spec = _spec()
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    plan = snapshot(finalize_backward_vector_schedule(host, spec), spec)
    with pytest.raises(ValueError, match="graph changed"):
        compile_queues(plan, {"queue_ready_lookahead": 16})


def _cyclic_sample(phase, mode="push", dtype="bf16"):
    """Unequal peer loads, an empty tile and a nonzero source EP rank."""
    spec = replace(_spec(4, 2), rank_id=3, num_experts=8, top_k=4, early_replay_quant_experts=1)
    spec = replace(spec, dispatch_mode=mode, backward_dispatch_dtype=dtype, input_replay_dtype=dtype,
                   dispatch_split=4096, combine_split=4096)
    plan = native_plan(spec, phase, 8192)
    labels = {"phase": phase, "rank": 7, "printed_step": 1, "layer": 0, "microbatch_index": 0}
    traffic = {"dispatch_rows": [0, 8192, 4096, 4096, 6144, 2048, 2048, 6144],
               "combine_rows": [6144, 2048, 4096, 4096, 0, 8192, 2048, 6144]}
    if mode == "pull":
        traffic["dispatch_rows"] = traffic["combine_rows"]
    fixed = [(("aiv", i), name, 0, 5) for name, event in plan["prologue_events"].items()
             for i in range(plan["event_triggers"][event])]
    spans = {tid: (0, 1 + tid % 5) for tid in plan["tasks"]}
    return Sample(plan, plan["tasks"], spans, {worker(q): 0 for q in plan["queues"]}, fixed, {}, 1, labels, traffic)


@pytest.mark.parametrize("phase,mode,dtype", [
    ("forward", "push", "bf16"), ("forward", "pull", "bf16"),
    ("backward", "push", "bf16"), ("backward", "push", "mxfp8"),
    ("backward", "pull", "bf16"), ("backward", "pull", "mxfp8"),
])
def test_symmetric_ep_matches_native_group(phase, mode, dtype):
    """Compare every projected queue and start against a full independent rank build."""
    sample = _cyclic_sample(phase, mode, dtype)
    if phase == "forward":
        assert sample.plan["transfers"]["combine"]["pairs"]
        changes = {"queue_ready_lookahead": 4}
    else:
        changes = {"early_replay_quant_experts": 2, "backward": {"vector": {"comm_aiv_work_sharing": "default"}}}
    # The first observed consumer is late. Only local replay should retain this residual.
    for tid, task in sample.tasks.items():
        if task["stage"] in ("backward_restore_dx", "terminate"):
            sample.spans[tid] = (10000, 1)
    layout = SymmetricLayout(sample)
    assert layout.queues(changes, project=True) == layout.queues(changes)
    def _run(mode):
        captures = {}

        def _record(name, row, models, runs, indices):
            assert len(row["samples"]) == len(models) == len(indices) == 1
            captures[name] = runs[0]

        result = simulate([sample], {"trial": changes}, symmetric_ep=mode, on_replay=_record)
        assert "error" not in result["candidates"]["trial"]
        return captures

    folded, captures = _run("auto"), _run("full")
    if phase == "backward":
        local = simulate([sample], {}, balanced=True)["candidates"]["baseline"]["samples"][0]
        assert local["combine_ready_us"] - folded["baseline"].combine_ready_us > 9000
    for name in ("baseline", "trial"):
        fast, full = folded[name], captures[name]
        assert fast.clock == "symmetric_folded" and full.clock == "symmetric_full"
        assert fast.ep_trace is None and len(full.ep_trace[1]) == 4
        assert fast.spans == full.spans
        assert fast.ep_ends_us == full.ep_ends_us == [full.end_us] * 4
        assert fast.combine_ready_us == full.combine_ready_us
        assert {e: t for e, (t, _) in fast.releases.items()} == {e: t for e, (t, _) in full.releases.items()}


def test_symmetric_ep_checks_inputs():
    """A partial observation cannot establish arbitrary remote routing or transfer costs."""
    sample = _cyclic_sample("forward")
    for options in ({"joint_ep": True}, {"balanced": True}):
        with pytest.raises(ValueError, match="separately"):
            simulate([sample], {}, symmetric_ep="auto", **options)
    legacy = {k: v for k, v in sample.plan.items() if k != "transfers"}
    with pytest.raises(ValueError, match="transfer geometry"):
        simulate([replace(sample, plan=legacy)], {}, symmetric_ep="auto")
    with pytest.raises(ValueError, match="route rows"):
        simulate([replace(sample, workload=None)], {}, symmetric_ep="auto")
    sample.workload["combine_rows"][1] += 1
    with pytest.raises(ValueError, match="cyclic EP"):
        simulate([sample], {}, symmetric_ep="auto")


def test_rank_specific_placement_is_not_projected():
    """A change on an unobserved rank must defeat the symmetric shortcut."""
    sample = _cyclic_sample("forward")
    visited = []

    def _build(plan, settings):
        rank = plan["schedule"]["ep_rank"]
        visited.append(rank)
        if rank == settings["rank"]:
            plan["queues"][0]["queue_ready_lookahead"] = 2
        return plan["queues"]

    result = simulate([sample], {"one": {"rank": 1}}, symmetric_ep="auto", queue_builder=_build)
    assert sorted(visited) == list(range(4))
    assert result["candidates"]["baseline"]["windows"][0]["clock"] == "symmetric_folded"
    trial = result["candidates"]["one"]
    window = trial["windows"][0]
    assert window["clock"] == "symmetric_full" and window["rank"] is None
    ends = trial["samples"][0]["ep_ends_us"]
    assert window["last_ep_ranks"] == [i for i, end in enumerate(ends) if end == max(ends)]
    with pytest.raises(ValueError, match="cannot be exported"):
        export_preset([result], "one")


def test_custom_queue_isolation():
    """Reject incompatible placements without contaminating the next proposal or capture."""
    sample = _cyclic_sample("backward")
    original = sample.plan["queues"][0]["tasks"].copy()

    def _build(plan, settings):
        queues = plan["queues"]
        if settings["case"] == "duplicate":
            queues[0]["tasks"].append(queues[0]["tasks"][0])
        if settings["case"] == "swap":
            comm = next(q["tasks"] for q in queues
                        if sum(plan["tasks"][t]["stage"] == "dispatch" for t in q["tasks"]) >= 2)
            indices = [i for i, t in enumerate(comm) if plan["tasks"][t]["stage"] == "dispatch"]
            i, j = indices[:2]
            comm[i], comm[j] = comm[j], comm[i]
        return queues

    candidates = {case: {"case": case} for case in ("duplicate", "swap", "repeat")}
    result = simulate([sample], candidates, queue_builder=_build)
    assert "Duplicate" in result["candidates"]["duplicate"]["error"]
    assert "communication owners" in result["candidates"]["swap"]["error"]
    assert result["candidates"]["repeat"]["median_delta_us"] == 0
    assert sample.plan["queues"][0]["tasks"] == original

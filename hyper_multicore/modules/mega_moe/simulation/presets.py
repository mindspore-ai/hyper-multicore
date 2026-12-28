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
"""Evaluate changes to existing MegaMoE preset fields with the native host builder."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace

from hyper_multicore.experimental import CubeScheduleOptions, PhaseScheduleOptions, VectorScheduleOptions
from hyper_multicore.modules.mega_moe.numerics import SwiGLUParameters
from hyper_multicore.modules.mega_moe.preset import DEFAULT_PRESET, read_preset, scheduler_defaults
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions
from hyper_multicore.modules.mega_moe.schedule import resolve_shared_stage_endpoints, validate_schedule_options
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.worker_queues import MAX_READY_LOOKAHEAD
from hyper_multicore.diagnostics.simulator.worker import windows, worker
from .geometry import native_plan
from .transport import DISPATCH, transport_order

QueueBuilder = Callable[[dict, dict], list[dict]]


def captured_scheduler(plan: dict) -> dict:
    """Recover preset fields, excluding Python-only phase order overrides."""
    target = plan["target"]
    schedule = plan["schedule"]
    settings = {"queue_ready_lookahead": target.get("ready_depth"),
                "early_replay_quant_experts": target.get("early_replay_quant_experts", 0),
                "priority": {"routed": target.get("prioritize_routed", False)}}
    if target.get("shared_intermediate_size"):
        ends = plan.get("geometry", {}).get("shared_stage_endpoints", ("down", "dx"))
        settings["priority"]["shared"] = {k: v for k, v in zip(("forward", "backward"), ends) if v}
    if schedule["phase"] == "backward":
        sharing = schedule.get("comm_aiv_work_sharing", "default")
        settings["backward"] = {"vector": {"comm_aiv_work_sharing": sharing}}
    return settings


def _merge(base, changes):
    """Only known scheduler keys can change. A shared priority map replaces both endpoints."""
    result = dict(base)
    if not isinstance(changes, dict) or changes.keys() - base.keys():
        raise ValueError(f"Unsupported scheduler fields: {changes}")
    for name, value in changes.items():
        if name != "shared" and isinstance(base[name], dict):
            result[name] = _merge(base[name], value)
        elif value is None:
            raise ValueError(f"Specify an explicit value for {name}")
        else:
            result[name] = value
    return result


def _native_spec(plan, options):
    """Bind rank-local geometry. Older traces are usable only if their queues reproduce exactly."""
    model, layout = plan["target"], plan["schedule"]
    bound, phase = plan["source_bound"], layout["phase"]
    replay = MegaMoeRecomputeOptions(model["permute"], model["activation"], model["shared"])
    shared = bool(model["shared_intermediate_size"])
    scheduler = validate_schedule_options(None, defaults=scheduler_defaults(options),
                                          shared=shared, replay=replay.permute)
    endpoints = resolve_shared_stage_endpoints(scheduler, has_shared_expert=shared)
    order = layout["policy"]
    sharing = scheduler.backward.vector.comm_aiv_work_sharing if scheduler.backward else "default"
    override = PhaseScheduleOptions(
        CubeScheduleOptions(layout.get("cube_order")), VectorScheduleOptions(layout.get("vector_order"), sharing))
    split = plan.get("transfer_split", {})
    geometry = dict(plan.get("geometry", _LEGACY_GEOMETRY))
    geometry.pop("shared_stage_endpoints", None)
    if "activation_fp32" in geometry:
        geometry["activation_parameters"] = SwiGLUParameters(fp32=geometry.pop("activation_fp32"))
    return MegaMoeSpec(
        bound, model["hidden_size"], model["intermediate_size"], model["num_experts"], model["top_k"],
        None, plan["receive_capacity"], model["ep_size"], None, layout["ep_rank"], plan["cores"],
        precision="mxfp8", architecture=3510, dispatch_mode=model["dispatch_mode"], schedule_policy=order,
        ready_depth=scheduler.queue_ready_lookahead, prioritize_routed=scheduler.priority.routed,
        early_replay_quant_experts=scheduler.early_replay_quant_experts, recompute=replay,
        forward_schedule=override if phase == "forward" else None,
        backward_schedule=override if phase == "backward" else None,
        shared_intermediate_size=model["shared_intermediate_size"], shared_stage_endpoints=endpoints,
        dispatch_split=split.get("dispatch", 4096), combine_split=split.get("combine", 4096),
        forward_dispatch_dtype=model["forward_dispatch_dtype"],
        backward_dispatch_dtype=model["backward_dispatch_dtype"],
        input_replay_dtype=model["input_replay_dtype"], fuse_token_permute=True,
        fuse_route_metadata=model["fuse_route_metadata"], **geometry,
    )


# Earlier self-contained profiles predate the geometry record. Never use this
# reconstruction unless its native queues, task descriptors and events all match.
_LEGACY_GEOMETRY = {
    "shared_single_axis": True, "transport_engine": "udma", "udma_dual_qp": True, "pair_peer_puts": True,
    "partial_weight_grad_dtype": "float32", "fuse_backward_epilogue": True, "apply_probs_before_fc2": True,
    "fuse_token_unpermute": True, "route_mode": "bounded_device",
}


def replay_spec(plan: dict, changes: dict) -> MegaMoeSpec:
    """Resolve a policy once, before binding virtual EP ranks."""
    target = plan["target"]
    if (target.get("precision") != "mxfp8" or target.get("dispatch_mode") not in ("push", "pull")
            or not target.get("fuse_token_permute")):
        raise ValueError("Native replay requires a whole-expert indexed MXFP8 Push or Pull plan")
    if plan.get("geometry", {}).get("balanced_indexed_push") and changes:
        raise ValueError("Automatic indexed placement requires a new capture after changing scheduler options")
    fields = _merge(captured_scheduler(plan), changes)
    if "early_replay_quant_experts" in changes:
        if not target["permute"] or plan["schedule"]["phase"] != "backward":
            raise ValueError("Early replay requires input recomputation")
    spec = _native_spec(plan, fields)
    if ("early_replay_quant_experts" in changes
            and spec.early_replay_quant_experts != changes["early_replay_quant_experts"]):
        raise ValueError("The native preset does not enable the requested early columns")
    return spec


def check_graph(plan: dict, built: dict) -> None:
    """A queue change must preserve task, credit and physical transfer identities."""
    if plan.get("queue_view") != built.get("queue_view"):
        raise ValueError(f"Replica queue view changed from {plan.get('queue_view')} to {built.get('queue_view')}")
    if "transfers" in plan and built["transfers"] != plan["transfers"]:
        raise ValueError("Transport grouping changed. Capture a matching profile")
    tasks = {int(t): value for t, value in plan["tasks"].items()}
    if (built["tasks"] != tasks or built["event_triggers"] != plan["event_triggers"]
            or built["prologue_events"] != plan.get("prologue_events", {})):
        raise ValueError("Task or event graph changed. Capture a matching profile")


def check_capture(plan: dict, baseline: dict) -> None:
    """Bind measured task costs only when the native builder reproduces the capture."""
    check_graph(plan, baseline)
    if baseline["queues"] != plan["queues"]:
        raise ValueError("Native queues differ from the capture. Check HMC version and captured layout")


def _check_windows(queue):
    """Check the priority partitions and the device bitmap width."""
    for key in ("queue_ready_lookahead", "candidate_ready_depth"):
        depth = queue.get(key, 1)
        if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= MAX_READY_LOOKAHEAD:
            raise ValueError(f"Invalid {key}")
    windows(queue)


def _check_placement(reference, queues):
    """Keep every task on its original executor type and every physical worker present."""
    original = reference["queues"]
    if [worker(q) for q in queues] != [worker(q) for q in original]:
        raise ValueError("Expected the same physical workers in capture order")
    transfers = {i for i, t in reference["tasks"].items() if t["stage"] in (*DISPATCH, "combine")}
    if transport_order(queues, transfers) != transport_order(original, transfers):
        raise ValueError("Custom placement must preserve communication owners and order")
    owners = {tid: q["kind"] for q in original for tid in q["tasks"]}
    for queue in queues:
        for tid in queue["tasks"]:
            if owners.pop(tid, None) != queue["kind"]:
                raise ValueError(f"Duplicate, unknown or incompatible task {tid}")
        _check_windows(queue)
    if owners:
        raise ValueError("Missing scheduled tasks")


def candidate_builder(plan: dict, changes: dict, rows: int,
                      queue_builder: QueueBuilder | None, *, copies=None) -> Callable[[dict], list]:
    """Resolve a single proposal, then bind it to each verified rank snapshot."""
    if queue_builder is not None:
        def _place(reference):
            queues = queue_builder(deepcopy(reference), deepcopy(changes))
            _check_placement(reference, queues)
            return queues

        return _place

    spec = replay_spec(plan, changes)

    def _build(reference):
        layout = reference["schedule"]
        candidate = native_plan(replace(spec, rank_id=layout["ep_rank"]), layout["phase"], rows,
                                view=reference.get("queue_view", "base"), copies=copies)
        check_graph(reference, candidate)
        return candidate["queues"]

    return _build


def compile_queues(plan: dict, changes: dict, rows: int | None = None, *,
                   queue_builder: QueueBuilder | None = None, copies=None) -> list[dict]:
    """Require an identical baseline and stable task and event semantics before reusing service times."""
    if not changes:
        return plan["queues"]
    spec = replay_spec(plan, {})
    rows = rows or plan.get("shared_rows") or plan["source_bound"]
    build = candidate_builder(plan, changes, rows, queue_builder, copies=copies)
    baseline = native_plan(spec, plan["schedule"]["phase"], rows, view=plan.get("queue_view", "base"), copies=copies)
    check_capture(plan, baseline)
    return build(baseline)


def replay_tuning(sample) -> dict:
    """Record the non-scheduler settings a dynamic preset must preserve."""
    if "queue_view" not in sample.plan:
        return {}
    target = sample.plan["target"]
    tuning = {k: target[k] for k in ("dispatch_mode", "forward_dispatch_dtype", "backward_dispatch_dtype",
                                     "input_replay_dtype", "fuse_route_metadata")}
    tuning.update({f"{stage}_split": size for stage, size in sample.plan["transfer_split"].items()})
    tuning["device_route_receive_factor"] = sample.workload["replica"]["receive_percent"] / 100
    return tuning


def export_preset(results: list[dict], name: str, base: str = DEFAULT_PRESET) -> dict:
    """Copy the training preset and apply the explicitly simulated scheduler settings only."""
    preset = read_preset(base)
    scheduler = preset["tuning_options"].setdefault("scheduler", {})
    settings, changes = {}, {}
    for result in results:
        if result.get("timing_scope") == "worker_queues":
            if not result.get("replica_tuning") or result.get("automatic_indexed_schedule"):
                raise ValueError("Cannot export an automatic or unverified replica schedule")
            mismatch = [key for key, value in result["replica_tuning"].items()
                        if preset["tuning_options"].get(key) != value]
            if mismatch:
                raise ValueError(f"Use a matching --base-preset. Captured fields differ: {', '.join(mismatch)}")
        row = result["candidates"].get(name)
        if not row or "error" in row or result["target"] != results[0]["target"]:
            raise ValueError(f"Unknown, rejected or inconsistent candidate {name!r}")
        if row.get("custom_queues"):
            raise ValueError("Custom queues cannot be exported as a training preset")
        for fields, source in ((settings, result["scheduler"]), (changes, row["policy"])):
            for key, value in source.items():
                if fields.setdefault(key, value) != value:
                    raise ValueError(f"Inconsistent preset field {key}")
    scheduler.update(_merge(settings, changes))
    scheduler_defaults(scheduler)
    return preset

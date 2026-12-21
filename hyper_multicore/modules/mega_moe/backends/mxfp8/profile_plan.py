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
"""Record the native worker plan at profiler drain, without retaining tensors."""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import hashlib
import json
import socket
from typing import TYPE_CHECKING

from hyper_multicore.diagnostics.common.call import TraceAnnotationCapture
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.worker_queues import EXPLICIT_QUEUE_LAYOUTS
from hyper_multicore.tasks.alltoall import ShmemTransferOptions
from ...schedule import explain_schedule
from ...task_options import transport_payload
from .vector_schedule import task_ranges

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime


def _target(spec):
    keys = ("hidden_size", "intermediate_size", "shared_intermediate_size", "num_experts", "top_k",
            "ep_size", "precision", "dispatch_mode", "forward_dispatch_dtype", "backward_dispatch_dtype",
            "input_replay_dtype", "fuse_token_permute", "fuse_route_metadata", "prioritize_routed",
            "early_replay_quant_experts", "ready_depth")
    return {**{key: getattr(spec, key) for key in keys}, "permute": spec.recompute.permute,
            "activation": spec.recompute.activation, "shared": spec.recompute.shared}


_ROUTED = {"up", "down", "swiglu_quant", "da", "dx", "dw1", "dw2", "quant_dy", "restore_activation",
           "swiglu_grad_quant", "restore_input_quant"}


def _roles(ranges, experts, end):
    roles = {end: ("terminate", None)}
    for stage, indices in ranges.items():
        if stage in _ROUTED and len(indices) % experts:
            raise ValueError(f"Cannot map {stage} tasks to local experts")
        for offset, tid in enumerate(indices):
            expert = offset * experts // len(indices) if stage in _ROUTED else None
            roles[tid] = stage, expert
    return roles


def _transfers(cfg, ranges, phase):
    """Capture effective remote bytes per row and PUT grouping independently of credits."""
    stages = {}
    for stage in ("dispatch", "restore_input_dispatch", "combine"):
        ids = ranges.get(stage)
        if not ids:
            continue
        first = cfg.all_tasks[ids.start]
        pairs = [[tid, cfg.all_tasks[tid].extra_value_0] for tid in ids
                 if cfg.all_tasks[tid].extra_value_1 & ShmemTransferOptions.PAIR_LEADER]
        if first.task_type == TaskType.TASK_SHMEM_GET_MEM:
            # Indexed Pull prefetches (token ID, probability) once on forward.
            # Both dY and X replay reuse the two local planes saved by forward.
            scalar_bytes = 8 if phase == "forward" else 0
        else:
            scalar_bytes = 4 if transport_payload(first) else 0
        stages[stage] = {"scalar_bytes": scalar_bytes,
                         "pairs": pairs, "split_rows": first.task_split_value}
    return stages


def snapshot(host: MXFP8Runtime, spec: MegaMoeSpec) -> dict:
    """Use graph ranges after replay fusion, not the pre-fusion stage offsets."""
    cfg = host.config
    plan = explain_schedule(cfg)
    if plan["layout"] != "explicit" or spec.compute_split is not None:
        raise ValueError("schedule needs explicit whole-expert queues")
    plan["schedule"] = {k: v for k, v in plan["schedule"].items() if k != "stages"}
    ranges = task_ranges(host.graph)
    roles = _roles(ranges, spec.local_experts, cfg.task_num)
    plan["transfers"] = _transfers(cfg, ranges, plan["schedule"]["phase"])
    for tid, task in plan["tasks"].items():
        task["stage"], task["expert"] = roles[tid]
        task["index"] = cfg.all_tasks[tid].task_index
    # These credits are published by the kernel prologue, outside the worker queues.
    prologue = {"PrepareReplayX": host.row_plan.replay_ready, "QuantXRow": host.row_plan.shared_x_event}
    plan["prologue_events"] = {name: int(event) for name, event in prologue.items() if event}
    plan["transfer_split"] = {"dispatch": spec.dispatch_split, "combine": spec.combine_split}
    plan.update(version=1, target=_target(spec), cores=spec.num_cube_cores,
                source_bound=spec.local_num_tokens, receive_capacity=spec.receive_capacity,
                shared_rows=host.shared_rows)
    # Only scalar graph inputs. Group handles, weights and tiling blobs stay on the host.
    keys = ("shared_single_axis", "shared_stage_endpoints", "schedule_tokens", "transport_engine", "udma_dual_qp",
            "pair_peer_puts", "partial_weight_grad_dtype", "fuse_backward_epilogue", "reduction_cores",
            "route_mode", "swiglu_split", "apply_probs_before_fc2", "fuse_token_unpermute")
    plan["geometry"] = {key: getattr(spec, key) for key in keys}
    return plan


def _annotate_schedule(trace, *, plan, plan_id, workload):
    """Keep schedule metadata out of individual Perfetto task records."""
    trace["executionPlans"] = {plan_id: plan}
    trace["megaKernelCycleTrace"].update(executionPlanId=plan_id, workload=workload)


def _drain_schedule(granularity, *, host, spec, dispatch, combine):
    """Read only at profiler drain after the existing device fence."""
    if granularity != "task":
        return None

    def _rows(sizes):
        return [size // spec.hidden_size for size in sizes.cpu().tolist()]

    plan = snapshot(host, spec)
    # Use a process-host label for grouping only. Avoid exporting machine names.
    node = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]
    workload = {"node": node, "shared_rows": plan.pop("shared_rows"), "dispatch_rows": _rows(dispatch),
                "combine_rows": _rows(combine)}
    plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return partial(_annotate_schedule, plan=plan, plan_id=plan_id, workload=workload)


def schedule_capture(buffers: Sequence, host: MXFP8Runtime, spec: MegaMoeSpec,
                     phase: str) -> TraceAnnotationCapture | None:
    """Bind descriptors only for a fixed placement and its matching whole-expert phase."""
    if (not spec.fuse_token_permute or spec.indexed_home_experts
            or spec.compute_split is not None or spec.shared_compute_split is not None
            or host.config.queue_layout not in EXPLICIT_QUEUE_LAYOUTS
            or phase != host.config.schedule_info["phase"]):
        return None
    # Keep the host graph and the two immutable descriptor planes, never the activations.
    dispatch = host.graph.get_op("dispatch")
    combine = host.graph.get_op("combine")
    return partial(_drain_schedule, host=host, spec=spec, dispatch=buffers[dispatch.param_positions[3]],
                   combine=buffers[combine.param_positions[3]])

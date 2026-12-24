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
"""Project BF16 replay tasks from the lowered physical plan without rerunning the planner."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any, TYPE_CHECKING

import torch

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskDescC, TaskType, validate_runtime_config
from hyper_multicore.scheduler.runtime import allocate_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from hyper_multicore.torch import ops as multicore_ops
from ...probability_abi import ProbabilityPlane
from .operands import _kernel_workspace, _native_source

if TYPE_CHECKING:
    from hyper_multicore.scheduler.config import RuntimeConfigC, TaskSplitValue
    from hyper_multicore.scheduler.graph import ComputeGraph
    from ...spec import MegaMoeSpec
    from .autograd import _SavedBackwardState


def _worker_tasks(cfg, cubes):
    """Read the physical FIFO of every worker, including the legacy odd AIV layout."""
    lanes = cfg.num_workers // 2
    for kind, (indices, workers) in enumerate(((cfg.cube_task_indices, lanes),
                                               (cfg.vector_task_indices, 2 * lanes))):
        for lane in range(workers):
            if cfg.queue_layout:
                queue = cfg.worker_queues[lane if kind == 0 else cubes + lane]
                positions = range(queue.begin, queue.end, queue.stride)
            elif kind == 0:
                positions = range(lane, cfg.task_index_num[kind], lanes)
            else:
                positions = range(lane // 2, cfg.task_index_num[kind], lanes) if lane % 2 else ()
            yield [indices[index] for index in positions]


def _task_range(graph, stage):
    name = graph.get_op(stage).name
    first = 0
    for op in graph.topological_sort():
        if op.name == name and op.task_num:
            return range(first, first + op.task_num)
        first += op.task_num
    raise ValueError(f"No lowered BF16 tasks for {stage}")


def _append_receipt_fences(cfg, full, tasks, queues, spec):
    """Wait for every local expert, even on ranks with no outgoing rows.

    The original up projection joins arrival events. A replay without any
    matrix multiplication needs explicit waits outside the transfer queues.
    """
    tiles = len(tasks) // spec.num_experts
    for expert in range(spec.local_experts):
        position = (spec.rank_id * spec.local_experts + expert) * tiles
        fence = TaskDescC()
        fence.task_type = TaskType.TASK_TERMINATE
        fence.dependent_event = full.all_tasks[tasks[position]].trigger_event
        fence.trigger_event = full.all_tasks[full.task_num].trigger_event
        cfg.all_tasks[cfg.task_num] = fence
        queues[expert % spec.num_cube_cores].append(cfg.task_num)
        cfg.task_num += 1


def _build_stage(spec, graph, full, stage):
    """Keep each original AIV assignment, including the rank-relative transport owners."""
    dispatch = stage == "dispatch"
    tasks = _task_range(graph, stage)
    cubes = spec.num_cube_cores
    count = len(tasks) + (spec.local_experts if dispatch else 0)
    cfg = allocate_runtime_config(count, full.event_capacity, spec.local_experts, full.num_workers)
    cfg.dynamic_data = full.dynamic_data
    cfg.protocol_version = full.protocol_version
    cfg.atomic_add_values[:] = full.atomic_add_values[:]
    cfg.all_event_num_triggers[:] = full.all_event_num_triggers[:]
    if dispatch:
        cfg.ready_event, cfg.completion_event = full.ready_event, full.completion_event
    if hasattr(full, "task_validator"):
        cfg.task_validator = full.task_validator
    for index, original in enumerate(tasks):
        cfg.all_tasks[index] = full.all_tasks[original]
        if not dispatch:
            # FC1 output is a saved read-only tensor. Bind it at the source
            # port instead of mutating a saved tensor through output port 7.
            cfg.all_tasks[index].dependent_event = EVENT_INVALID_ID
            cfg.all_tasks[index].inputs[0].input_position = 2
    cfg.task_num = len(tasks)
    queues = [[i - tasks.start for i in q if i in tasks] for q in _worker_tasks(full, cubes)]
    if dispatch:
        _append_receipt_fences(cfg, full, tasks, queues, spec)
    for kind, group in enumerate((queues[:cubes], queues[cubes:])):
        indices = cfg.cube_task_indices if kind == 0 else cfg.vector_task_indices
        flat = [i for queue in group for i in queue]
        cfg.task_index_num[kind] = len(flat)
        indices[:len(flat)] = flat
    return install_worker_queues(cfg, queues[:cubes], queues[cubes:])


def replay_images(
    spec: MegaMoeSpec, graph: ComputeGraph, full: RuntimeConfigC, task_values: TaskSplitValue,
) -> Iterator[tuple[str, bytes]]:
    """Generate only requested stages. Neither stage contains an expert GMM."""
    for stage, enabled in (("dispatch", spec.recompute.permute), ("activation", spec.recompute.activation)):
        if enabled:
            cfg = _build_stage(spec, graph, full, stage)
            validate_runtime_config(cfg, task_values, spec.num_cube_cores)
            yield stage, serialize_runtime_config(cfg)


def save_replay_inputs(ctx: Any, rows: int, activation: torch.Tensor) -> torch.Tensor | None:
    """Store at most one scalar per received row in place of the BF16 activation."""
    spec = ctx.plan.spec
    if spec.recompute.permute or spec.recompute.activation:
        ctx.replay_capacity = rows
    if not spec.recompute.activation:
        return activation
    if spec.apply_probs_before_fc2 and not spec.recompute.permute:
        return ctx.workspace.probabilities(spec).planes[ProbabilityPlane.RECEIVED][:rows].clone()
    return None


def _launch(ctx, saved, stage, source, output):
    """Bind write-only scratch to unused ports. No guest weights are consumed."""
    plan, workspace = ctx.plan, ctx.workspace
    spec = plan.spec
    runtime = plan.replay[stage]
    dispatch = stage == "dispatch"
    if dispatch:
        events = workspace.prepare_event_counters(forward=True, counter_bytes=plan.event_counter_bytes)
    else:
        # Local activation has no external signals and must not advance a peer generation.
        events = torch.zeros(plan.event_counter_bytes, device=source.device, dtype=torch.uint8)
    unused = source.new_empty((1, 1))
    plan.record_stream(runtime, stream=workspace.lease_stream)
    multicore_ops.mega_moe(
        output if dispatch else unused, saved.dispatch_target_off, _native_source(source),
        saved.dispatch_src_off, saved.dispatch_size, saved.weight1, saved.group_list,
        unused, unused if dispatch else output, saved.weight2, saved.group_list, unused, unused,
        saved.combine_target_off, saved.combine_src_off, saved.combine_size,
        _kernel_workspace(workspace, spec), plan.up_proj_tiling, plan.swiglu_tiling,
        plan.down_proj_tiling, runtime, events, spec.rank_id, spec.ep_size, spec.num_experts,
        spec.hidden_size, spec.plan_tokens,
    )


def _dispatch_source(ctx, hidden, permutation):
    """Expand X by the saved permutation, without sorting or exchanging counts."""
    spec = ctx.plan.spec
    pull = spec.dispatch_mode == "pull"
    if not pull and not ctx.has_permutation:
        return hidden
    source = (ctx.workspace.source_buffer[:ctx.source_rows] if pull else
              hidden.new_empty((ctx.source_rows, spec.hidden_size)))
    if not ctx.has_permutation:
        source.copy_(hidden)
    elif ctx.source_rows:
        if spec.apply_probs_before_fc2:
            probs = permutation[1]
            dest = ctx.workspace.probabilities(spec).slice(ctx.source_rows)
        else:
            # Post-FC2 Dispatch transports X only. The paired gather does not
            # publish its probability output in this mode.
            probs = (permutation[-1] if ctx.has_unpermute else
                     hidden.new_zeros((ctx.token_rows, spec.top_k), dtype=torch.float32))
            dest = probs.new_empty(ctx.source_rows)
        multicore_ops.moe_token_permute_from_mapping_out(hidden.contiguous(), permutation[0], probs, source, dest)
    return source


def replay_saved(ctx: Any, saved: _SavedBackwardState, permutation: tuple[Any, ...]) -> _SavedBackwardState:
    """Materialize only the missing tensors in a leased backward workspace."""
    spec, workspace = ctx.plan.spec, ctx.workspace
    capacity = ctx.replay_capacity
    dispatch, activation = saved.dispatch, saved.activation
    if spec.recompute.permute:
        source = _dispatch_source(ctx, dispatch, permutation)
        push = spec.dispatch_mode == "push"
        dispatch = (workspace.expert_buffer[:capacity] if push else
                    source.new_empty((capacity, spec.hidden_size)))
        _launch(ctx, saved, "dispatch", source, dispatch)
        if push:
            # dY immediately reuses the same symmetric receive storage.
            dispatch = dispatch.clone()
    if spec.recompute.activation:
        if spec.apply_probs_before_fc2 and not spec.recompute.permute:
            received = workspace.probabilities(spec).planes[ProbabilityPlane.RECEIVED]
            received[:capacity].copy_(activation)
        activation = saved.up_proj.new_empty((capacity, spec.intermediate_size))
        _launch(ctx, saved, "activation", saved.up_proj, activation)
    return replace(saved, dispatch=dispatch, activation=activation)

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
"""MegaMoe-owned expert semantics shared by its diagnostic tools."""

__all__ = []

import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode
from hyper_multicore.tasks.activation import ACTIVATION_TASK_TYPES, ActivationTaskIteration
from hyper_multicore.scheduler.config import (
    RuntimeConfigC,
    TaskDescC,
    TaskType,
    TaskSplitValue,
)
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode, OpType



MEGA_MOE_OWNER_LABEL = "Expert"
_BACKWARD_EP_SYNC = os.environ.get("HYPER_MULTICORE_MEGAMOE_BACKWARD_EP_SYNC") == "1"


def _synchronize_backward_ep(spec, device: torch.device) -> None:
    """Make the current stream wait for every EP rank before backward launch."""
    if not _BACKWARD_EP_SYNC or spec.ep_size == 1:
        return
    signal = torch.ones(1, dtype=torch.int32, device=device)
    work = dist.all_reduce(signal, op=dist.ReduceOp.SUM, group=spec.ep_group, async_op=True)
    work.wait()

# Native stage IDs mirror ops/common/mega_moe/replica_weight_ready.h.
REPLICA_TRACE_STAGES = {
    0x10100: "ReplicaW13WeightWait",
    0x10101: "ReplicaW2WeightWait",
    0x10102: "ReplicaDW13OwnerReduce",
    0x10103: "ReplicaDW2OwnerReduce",
    0x10104: "ReplicaDW13LongestBandReadyWait",
    0x10105: "ReplicaDW2LongestBandReadyWait",
    0x10106: "ReplicaDW13OwnerDrain",
    0x10107: "ReplicaDW2OwnerDrain",
    0x10108: "ReplicaDW13AckPublish",
    0x10109: "ReplicaDW2AckPublish",
    0x1010A: "ReplicaDW13GuestAckWait",
    0x1010B: "ReplicaDW2GuestAckWait",
}

@dataclass(frozen=True)
class _MegaMoeDiagnosticContext:
    """Host values needed to resolve expert ownership after task construction."""

    topology: TaskSplitValue
    num_cube_cores: int


def _require_diagnostic_context(context: Any) -> _MegaMoeDiagnosticContext:
    if not isinstance(context, _MegaMoeDiagnosticContext):
        raise TypeError(
            f"MegaMoe diagnostic context must be _MegaMoeDiagnosticContext, got {type(context).__name__}"
        )
    return context


def _resolve_expert_owner(
    operator: OperatorNode,
    task_desc: TaskDescC,
    raw_context: Any,
) -> int | None:
    """Resolve the global expert ID from a graph operator and its concrete task."""
    context = _require_diagnostic_context(raw_context)
    topology = context.topology
    rank_owner_base = topology.rank_id * topology.single_rank_expert_num

    if operator.op_type == OpType.GMM:
        if task_desc.extra_value_1 in (GroupedMatmulTaskMode.BATCHED, GroupedMatmulTaskMode.BATCHED_READY):
            return None
        return rank_owner_base + task_desc.task_index // context.num_cube_cores

    if operator.op_type in ACTIVATION_TASK_TYPES:
        if task_desc.task_split_value == 0:
            raise ValueError("Activation diagnostic owner requires a non-zero task_split_value")
        num_triggers = (task_desc.task_split_num // topology.single_rank_expert_num
                        if task_desc.extra_value_1 & ActivationTaskIteration.PERSISTENT_LANES else
                        topology.per_expert_seq // task_desc.task_split_value)
        if num_triggers == 0:
            raise ValueError("Activation diagnostic owner resolved a zero task count per expert")
        return rank_owner_base + task_desc.task_index // num_triggers

    if operator.op_type == OpType.ALLTOALL:
        task_count_per_expert = task_desc.task_split_num // topology.all_expert_num
        if task_count_per_expert == 0:
            raise ValueError("AllToAll diagnostic owner resolved a zero task count per expert")
        expert_index = task_desc.task_index // task_count_per_expert
        if operator.name == "dispatch":
            if topology.dispatch_mode == "pull":
                return rank_owner_base + expert_index % topology.single_rank_expert_num
            return expert_index
        if operator.name == "combine":
            return rank_owner_base + expert_index % topology.single_rank_expert_num
        raise ValueError(f"MegaMoe AllToAll operator has no expert owner rule: {operator.name!r}")

    raise ValueError(f"MegaMoe operator type has no expert owner rule: {operator.op_type}")


def _mega_moe_owner_options(
    topology: TaskSplitValue,
    *,
    num_cube_cores: int,
) -> dict[str, Any]:
    """Supply only MegaMoe's owner semantics to the shared diagnostics adapter."""
    if not isinstance(topology, TaskSplitValue):
        raise TypeError(f"topology must be TaskSplitValue, got {type(topology).__name__}")
    if not isinstance(num_cube_cores, int) or isinstance(num_cube_cores, bool) or num_cube_cores <= 0:
        raise ValueError(f"num_cube_cores must be a positive integer, got {num_cube_cores!r}")
    context = _MegaMoeDiagnosticContext(topology=topology, num_cube_cores=num_cube_cores)
    return {
        "owner_label": MEGA_MOE_OWNER_LABEL,
        "owner_resolver": _resolve_expert_owner,
        "owner_context": context,
    }


def _adapt_mega_moe_diagnostic_graph(graph: ComputeGraph, config: RuntimeConfigC) -> ComputeGraph:
    """Describe scheduled tasks on a diagnostic-only copy of the native graph."""
    graph = deepcopy(graph)
    queues = (config.cube_task_indices, config.vector_task_indices, config.mix_task_indices)
    scheduled = {int(task_id) for queue, count in zip(queues, config.task_index_num[:3])
                 for task_id in queue[:count]}
    mapping, tasks = {}, []
    start = 0
    for operator in graph.topological_sort():
        end = start + operator.task_num
        kept = [task_id for task_id in range(start, end) if task_id in scheduled]
        operator.task_num = len(kept)
        for task_id in kept:
            mapping[task_id] = len(tasks)
            tasks.append(bytes(config.all_tasks[task_id]))
        start = end
    graph_tasks = len(tasks)
    for task_id in sorted(scheduled - mapping.keys()):
        if config.all_tasks[task_id].task_type != TaskType.TASK_TERMINATE:
            raise ValueError("scheduled task has no MegaMoe graph stage")
        mapping[task_id] = len(tasks)
        tasks.append(bytes(config.all_tasks[task_id]))
    for index, raw in enumerate(tasks):
        config.all_tasks[index] = TaskDescC.from_buffer_copy(raw)
    for queue, count in zip(queues, config.task_index_num[:3]):
        for index in range(count):
            queue[index] = mapping[int(queue[index])]
    config.task_num = graph_tasks
    return graph

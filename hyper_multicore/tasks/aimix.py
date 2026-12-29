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
"""Compile ordered, full-width phases for fixed 1 AIC + 2 AIV worker groups."""
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from hyper_multicore.scheduler.builder import build_runtime_config
from hyper_multicore.scheduler.config import (
    EVENT_INVALID_ID, RuntimeConfigC, TaskAiCoreType, TaskDescC, TaskSplitValue, TaskType, validate_runtime_config,
)
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode, OpType, SplitSpec
from hyper_multicore.tasks.task_base import FillConfig, fill_task_block


_CUBE = TaskAiCoreType.TASK_AICORE_CUBE
_VECTOR = TaskAiCoreType.TASK_AICORE_VECTOR
_MIX = TaskAiCoreType.TASK_AICORE_MIX


@dataclass(frozen=True)
class AIMixTaskSpec(FillConfig):
    """A phase for all groups. MIX expands to the two existing physical FIFOs.

    Group g owns Cube g and Vectors 2*g and 2*g+1. All vector workers must
    participate. Each handler owns its cross-core barriers and flag protocol.
    """

    task_type: TaskType
    num_groups: int
    core_type: TaskAiCoreType = _MIX

    def __post_init__(self):
        if not isinstance(self.num_groups, int) or isinstance(self.num_groups, bool) or self.num_groups <= 0:
            raise ValueError("AIMIX requires a positive integer group count")
        if not isinstance(self.core_type, TaskAiCoreType) or self.core_type not in (_CUBE, _VECTOR, _MIX):
            raise ValueError("AIMIX requires CUBE, VECTOR or MIX participation")
        if not isinstance(self.task_type, TaskType) or self.task_type in (
            TaskType.TASK_TERMINATE, TaskType.TASK_BEGIN_TASK_GRAPH,
        ):
            raise ValueError("AIMIX requires a compute task type")

    @property
    def widths(self) -> tuple[int, int]:
        """Number of Cube and Vector descriptors in this phase."""
        return (0 if self.core_type == _VECTOR else self.num_groups,
                0 if self.core_type == _CUBE else 2 * self.num_groups)

    @property
    def count(self) -> int:
        """Count all participating Cube and Vector tasks."""
        return sum(self.widths)

    def stripes(self, cfg: RuntimeConfigC) -> Iterator[tuple[int, int, object, TaskAiCoreType]]:
        """Yield each participating queue with its offset, width and worker kind."""
        cube, vector = self.widths
        if cube:
            yield 0, cube, cfg.cube_task_indices, _CUBE
        if vector:
            yield 1, vector, cfg.vector_task_indices, _VECTOR

    def fill(self, cfg: RuntimeConfigC, op: OperatorNode, tsv: TaskSplitValue) -> None:
        """Write the phase descriptors to their assigned queues."""
        if op.task_num != self.count or cfg.num_workers != 2 * self.num_groups:
            raise ValueError("AIMIX schedule and launch topology disagree")
        if op.inputs or op.outputs or op.param_positions or op.split_value != 1:
            raise ValueError("AIMIX phases require a unit split and no descriptor ports")
        if tsv.pre_task_num + self.count > len(cfg.all_tasks):
            raise ValueError("AIMIX phase exceeds task capacity")
        for idx, width, queue, kind in self.stripes(cfg):
            if not width:
                continue
            start = tsv.pre_task_num
            offset = cfg.task_index_num[idx]
            if offset < 0 or offset % width or offset + width > len(queue):
                raise ValueError("AIMIX requires complete worker stripes in each FIFO")
            task = TaskDescC()
            task.task_type = self.task_type
            task.task_aicore_type = kind
            task.trigger_event = task.dependent_event = EVENT_INVALID_ID
            task.task_split_num = width
            task.task_split_value = 1
            block = fill_task_block(cfg, start, width, task)
            block["task_index"] = range(width)
            queue[offset:offset + width] = range(start, start + width)
            cfg.task_index_num[idx] += width
            tsv.pre_task_num += width
        tsv.pre_cube_task_num += self.widths[0]
        tsv.pre_vector_task_num += self.widths[1]


def _validate_phase_task(task: TaskDescC, phase: AIMixTaskSpec, kind: TaskAiCoreType, lane: int, width: int) -> None:
    """Check a single descriptor against the expected lane and phase."""
    if (task.task_type != phase.task_type or task.task_aicore_type != kind or
            task.task_index != lane or task.task_split_num != width or task.task_split_value != 1):
        raise ValueError("AIMIX worker assignment mismatch")
    if (task.num_inputs or task.num_outputs or task.trigger_event != EVENT_INVALID_ID or
            task.dependent_event != EVENT_INVALID_ID):
        raise ValueError("AIMIX phase descriptors cannot carry ports or events")


def _validate_phase_layout(cfg: RuntimeConfigC, phases: Sequence[AIMixTaskSpec]) -> None:
    """Check descriptor capacity and FIFO configuration."""
    if not phases or cfg.task_num != sum(p.count for p in phases) or cfg.task_num > len(cfg.all_tasks):
        raise ValueError("AIMIX task count mismatch")
    if cfg.diagnostic_mode:
        raise ValueError("AIMIX phase-only schedules require disabled diagnostics")
    if cfg.queue_layout or cfg.task_index_num[2] or cfg.ready_event or cfg.completion_event:
        raise ValueError("AIMIX requires static Cube and Vector FIFOs without runtime events")


def validate_aimix_schedule(cfg: RuntimeConfigC, phases: Sequence[AIMixTaskSpec]) -> None:
    """Check physical ownership and phase order before publishing the schedule."""
    _validate_phase_layout(cfg, phases)

    offsets = [0, 0]
    descriptor = 0
    for phase in phases:
        if cfg.num_workers != 2 * phase.num_groups:
            raise ValueError("AIMIX group count must match the launch topology")
        for idx, width, queue, kind in phase.stripes(cfg):
            for lane in range(width):
                if queue[offsets[idx] + lane] != descriptor:
                    raise ValueError("AIMIX worker FIFO order mismatch")
                task = cfg.all_tasks[descriptor]
                _validate_phase_task(task, phase, kind, lane, width)

                descriptor += 1
            offsets[idx] += width
    if cfg.task_index_num[:2] != offsets:
        raise ValueError("AIMIX queue length mismatch")


def build_aimix_schedule(phases: Sequence[AIMixTaskSpec], *, op_type: OpType) -> RuntimeConfigC:
    """Build a static PHASE_ONLY schedule. FIFO order alone is not a cross-core barrier."""
    if not phases or any(p.num_groups != phases[0].num_groups for p in phases):
        raise ValueError("AIMIX requires a nonempty sequence with a common group count")
    groups = phases[0].num_groups
    graph = ComputeGraph(prefer_insertion_order=True)
    topology = TaskSplitValue(tp=1, ep=1, seq_size=1, all_expert_num=1, top_k=1)
    previous = None
    for index, phase in enumerate(phases):
        node = OperatorNode(
            name=f"{phase.task_type.name}_{index}", op_type=op_type, inputs=[], outputs=[], param_positions=[],
            split_value=1, split_spec=SplitSpec(None, lambda _, p=phase: p.count, []),
            tiling_position=0, fill_config=phase, diagnostic_stage_name=phase.task_type.name,
            diagnostic_host_ports=True,
        )
        graph.add_op(node)
        if previous is not None:
            graph.add_edge(previous, node)
        previous = node
    graph.propagate_splits(topology)
    cfg = build_runtime_config(graph, topology, num_cube_cores=groups)
    validate_aimix_schedule(cfg, phases)
    validate_runtime_config(cfg, topology, groups)
    return cfg

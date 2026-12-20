# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compile ordered, full-width phases and heterogeneous MIX + secondary schedules for 1 AIC + 2 AIV groups."""
from collections.abc import Sequence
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
        return sum(self.widths)

    def _stripes(self, cfg: RuntimeConfigC):
        cube, vector = self.widths
        if cube:
            yield 0, cube, cfg.cube_task_indices, _CUBE
        if vector:
            yield 1, vector, cfg.vector_task_indices, _VECTOR

    def fill(self, cfg: RuntimeConfigC, op: OperatorNode, tsv: TaskSplitValue) -> None:
        if op.task_num != self.count or cfg.num_workers != 2 * self.num_groups:
            raise ValueError("AIMIX schedule and launch topology disagree")
        if op.inputs or op.outputs or op.param_positions or op.split_value != 1:
            raise ValueError("AIMIX phases require a unit split and no descriptor ports")
        if tsv.pre_task_num + self.count > len(cfg.all_tasks):
            raise ValueError("AIMIX phase exceeds task capacity")
        for idx, width, queue, kind in self._stripes(cfg):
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


def validate_aimix_schedule(cfg: RuntimeConfigC, phases: Sequence[AIMixTaskSpec]) -> None:
    """Check physical ownership and phase order before publishing the schedule."""
    if not phases or cfg.task_num != sum(p.count for p in phases) or cfg.task_num > len(cfg.all_tasks):
        raise ValueError("AIMIX task count mismatch")
    if cfg.diagnostic_mode:
        raise ValueError("AIMIX phase-only schedules require disabled diagnostics")
    if cfg.queue_layout or cfg.task_index_num[2] or cfg.ready_event or cfg.completion_event:
        raise ValueError("AIMIX requires static Cube and Vector FIFOs without runtime events")
    offsets = [0, 0]
    descriptor = 0
    for phase in phases:
        if cfg.num_workers != 2 * phase.num_groups:
            raise ValueError("AIMIX group count must match the launch topology")
        for idx, width, queue, kind in phase._stripes(cfg):
            for lane in range(width):
                if queue[offsets[idx] + lane] != descriptor:
                    raise ValueError("AIMIX worker FIFO order mismatch")
                task = cfg.all_tasks[descriptor]
                if (task.task_type != phase.task_type or task.task_aicore_type != kind or
                        task.task_index != lane or task.task_split_num != width or task.task_split_value != 1):
                    raise ValueError("AIMIX worker assignment mismatch")
                if (task.num_inputs or task.num_outputs or task.trigger_event != EVENT_INVALID_ID or
                        task.dependent_event != EVENT_INVALID_ID):
                    raise ValueError("AIMIX phase descriptors cannot carry ports or events")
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
            tiling_position=0, fill_config=phase, diagnostic_stage_name=phase.task_type.name, diagnostic_host_ports=True,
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


class MixGroupScheduleBuilder:
    """Build explicit-queue heterogeneous schedules mixing 1:2 MIX groups with pure AIC/AIV and secondary Cube tasks."""

    def __init__(self, num_cube_cores: int, *, task_capacity: int = 2048, event_capacity: int = 1024) -> None:
        if not isinstance(num_cube_cores, int) or isinstance(num_cube_cores, bool) or num_cube_cores <= 0:
            raise ValueError("num_cube_cores must be a positive integer")
        self.num_cube_cores = num_cube_cores
        from hyper_multicore.scheduler.runtime import allocate_runtime_config
        self.cfg = allocate_runtime_config(
            task_capacity,
            event_capacity=event_capacity,
            num_workers=2 * num_cube_cores,
        )
        self.cfg.num_workers = 2 * num_cube_cores
        self.cfg.atomic_add_values[0] = 1
        self.cubes: list[list[int]] = [[] for _ in range(num_cube_cores)]
        self.vectors: list[list[int]] = [[] for _ in range(2 * num_cube_cores)]
        self.candidate_tasks: set[int] = set()
        self._next_event = 16  # Event 0 reserved; 64B cache-line aligned slots (16 int32)

    def alloc_event(self) -> int:
        ev = self._next_event
        if ev + 16 > self.cfg.event_capacity:
            raise ValueError("Event capacity exhausted")
        self._next_event += 16
        self.cfg.all_event_num_triggers[ev] = 0
        return ev

    def _alloc_task(
        self,
        *,
        task_type: TaskType,
        aicore_type: TaskAiCoreType,
        task_index: int,
        dependent_event: int,
        trigger_event: int,
        tiling_data_position: int,
        tiling_data_offset: int,
        extra_value_0: int,
        extra_value_1: int,
    ) -> int:
        tid = self.cfg.task_num
        if tid >= self.cfg.task_capacity:
            raise ValueError("Task capacity exhausted")
        desc = self.cfg.all_tasks[tid]
        desc.task_type = int(task_type)
        desc.task_aicore_type = int(aicore_type)
        desc.num_inputs = 0
        desc.num_outputs = 0
        desc.dependent_event = int(dependent_event)
        desc.trigger_event = int(trigger_event)
        desc.tiling_data_position = int(tiling_data_position)
        desc.tiling_data_offset = int(tiling_data_offset)
        desc.task_index = int(task_index)
        desc.task_split_num = int(extra_value_1)
        desc.task_split_value = int(extra_value_0)
        desc.extra_value_0 = int(extra_value_0)
        desc.extra_value_1 = int(extra_value_1)
        self.cfg.task_num = tid + 1
        if trigger_event != EVENT_INVALID_ID:
            self.cfg.all_event_num_triggers[trigger_event] += 1
        return tid

    def _validate_cores(self, core_ids: Sequence[int]) -> list[int]:
        cores = list(core_ids)
        if not cores or len(set(cores)) != len(cores):
            raise ValueError("core_ids must be non-empty and unique")
        for c in cores:
            if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c < self.num_cube_cores:
                raise ValueError(f"Physical core {c} out of range [0, {self.num_cube_cores})")
        return cores

    def add_mix_task_group(
        self,
        core_ids: Sequence[int],
        task_type: TaskType,
        *,
        dependent_event: int = EVENT_INVALID_ID,
        trigger_event: int = EVENT_INVALID_ID,
        tiling_data_position: int = 0,
        tiling_data_offset: int = 0,
    ) -> tuple[list[int], list[int]]:
        """Schedule a 1:2 MIX task across physical core_ids with 3-way event convergence."""
        cores = self._validate_cores(core_ids)
        logical_count = len(cores)
        cube_tids: list[int] = []
        vec_tids: list[int] = []
        for logical_core, core in enumerate(cores):
            c_tid = self._alloc_task(
                task_type=task_type, aicore_type=_MIX, task_index=core,
                dependent_event=dependent_event, trigger_event=trigger_event,
                tiling_data_position=tiling_data_position, tiling_data_offset=tiling_data_offset,
                extra_value_0=logical_core, extra_value_1=logical_count,
            )
            self.cubes[core].append(c_tid)
            self.cfg.cube_task_indices[self.cfg.task_index_num[0]] = c_tid
            self.cfg.task_index_num[0] += 1
            cube_tids.append(c_tid)
            for sub in (0, 1):
                lane = 2 * core + sub
                v_tid = self._alloc_task(
                    task_type=task_type, aicore_type=_MIX, task_index=lane,
                    dependent_event=dependent_event, trigger_event=trigger_event,
                    tiling_data_position=tiling_data_position, tiling_data_offset=tiling_data_offset,
                    extra_value_0=logical_core, extra_value_1=logical_count,
                )
                self.vectors[lane].append(v_tid)
                self.cfg.vector_task_indices[self.cfg.task_index_num[1]] = v_tid
                self.cfg.task_index_num[1] += 1
                vec_tids.append(v_tid)
        return cube_tids, vec_tids

    def add_cube_task_group(
        self,
        core_ids: Sequence[int],
        task_type: TaskType,
        *,
        dependent_event: int = EVENT_INVALID_ID,
        trigger_event: int = EVENT_INVALID_ID,
        tiling_data_position: int = 0,
        tiling_data_offset: int = 0,
    ) -> list[int]:
        """Schedule a pure-AIC task across physical core_ids (zero AIV occupancy)."""
        cores = self._validate_cores(core_ids)
        logical_count = len(cores)
        cube_tids: list[int] = []
        for logical_core, core in enumerate(cores):
            c_tid = self._alloc_task(
                task_type=task_type, aicore_type=_CUBE, task_index=core,
                dependent_event=dependent_event, trigger_event=trigger_event,
                tiling_data_position=tiling_data_position, tiling_data_offset=tiling_data_offset,
                extra_value_0=logical_core, extra_value_1=logical_count,
            )
            self.cubes[core].append(c_tid)
            self.cfg.cube_task_indices[self.cfg.task_index_num[0]] = c_tid
            self.cfg.task_index_num[0] += 1
            cube_tids.append(c_tid)
        return cube_tids

    def add_candidate_cube_task_group(
        self,
        core_ids: Sequence[int],
        task_type: TaskType,
        *,
        dependent_event: int = EVENT_INVALID_ID,
        trigger_event: int = EVENT_INVALID_ID,
        tiling_data_position: int = 0,
        tiling_data_offset: int = 0,
    ) -> list[int]:
        """Schedule a pure-AIC task into the secondary ReadyWindow candidate pool (e.g., backward dW).

        Only pure-AIC (non-MIX) tasks may enter the secondary pool; MIX tasks remain strictly
        ordered in the primary FIFO (ready_depth=0) and are verified by validate_mix_pairing().
        """
        cube_tids = self.add_cube_task_group(
            core_ids,
            task_type,
            dependent_event=dependent_event,
            trigger_event=trigger_event,
            tiling_data_position=tiling_data_position,
            tiling_data_offset=tiling_data_offset,
        )
        self.candidate_tasks.update(cube_tids)
        return cube_tids

    def add_vector_task_group(
        self,
        vector_ids: Sequence[int],
        task_type: TaskType,
        *,
        dependent_event: int = EVENT_INVALID_ID,
        trigger_event: int = EVENT_INVALID_ID,
        tiling_data_position: int = 0,
        tiling_data_offset: int = 0,
    ) -> list[int]:
        """Schedule a pure-AIV task across physical vector_ids (zero AIC occupancy)."""
        lanes = list(vector_ids)
        if not lanes or len(set(lanes)) != len(lanes):
            raise ValueError("vector_ids must be non-empty and unique")
        logical_count = len(lanes)
        vec_tids: list[int] = []
        for logical_core, lane in enumerate(lanes):
            if not isinstance(lane, int) or isinstance(lane, bool) or not 0 <= lane < 2 * self.num_cube_cores:
                raise ValueError(f"Physical vector lane {lane} out of range")
            v_tid = self._alloc_task(
                task_type=task_type, aicore_type=_VECTOR, task_index=lane,
                dependent_event=dependent_event, trigger_event=trigger_event,
                tiling_data_position=tiling_data_position, tiling_data_offset=tiling_data_offset,
                extra_value_0=logical_core, extra_value_1=logical_count,
            )
            self.vectors[lane].append(v_tid)
            self.cfg.vector_task_indices[self.cfg.task_index_num[1]] = v_tid
            self.cfg.task_index_num[1] += 1
            vec_tids.append(v_tid)
        return vec_tids

    def finalize(self, *, cube_candidate_depth: int = 1) -> RuntimeConfigC:
        """Install validated explicit worker queues (strict FIFO on MIX cores + optional secondary AIC pool)."""
        from hyper_multicore.scheduler.worker_queues import MAX_READY_LOOKAHEAD, install_worker_queues
        if self.candidate_tasks:
            if (not isinstance(cube_candidate_depth, int) or isinstance(cube_candidate_depth, bool)
                    or not 1 <= cube_candidate_depth <= MAX_READY_LOOKAHEAD):
                raise ValueError(
                    f"cube_candidate_depth must be a positive integer in [1, {MAX_READY_LOOKAHEAD}] "
                    "when candidate tasks are present"
                )
            candidate_depths = [cube_candidate_depth] * self.num_cube_cores + [1] * (2 * self.num_cube_cores)
            return install_worker_queues(
                self.cfg, self.cubes, self.vectors,
                cube_ready_depth=0,
                vector_ready_depths=[0] * (2 * self.num_cube_cores),
                candidate_tasks=self.candidate_tasks,
                candidate_depths=candidate_depths,
            )
        return install_worker_queues(
            self.cfg, self.cubes, self.vectors,
            cube_ready_depth=0,
            vector_ready_depths=[0] * (2 * self.num_cube_cores),
        )

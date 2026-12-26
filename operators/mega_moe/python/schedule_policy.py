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
"""MegaMoE descriptor compaction, batching and dependency-preserving queue order."""
import math
from collections import Counter, defaultdict

from typing import Any
from dataclasses import dataclass

from hyper_multicore.tasks.utils import CompactPartition, compact_lanes
from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode
from hyper_multicore.modules.mega_moe.topology import TaskSplitValue
from hyper_multicore.scheduler import (
    ComputeGraph, OpType, RuntimeConfigC, TaskType, install_strided_worker_queues,
)
from hyper_multicore.tasks.activation import ACTIVATION_TASK_TYPES


def compact_graph(graph: ComputeGraph, topology: TaskSplitValue, workers: int, nominal: bool = False) -> bool:
    """Partition actual device-side rows across bounded persistent lanes."""
    operators = graph.topological_sort()
    original = 0
    compact = 0
    for op in operators:
        if op.op_type == OpType.ALLTOALL:
            original += topology.all_expert_num * (topology.per_expert_seq_to_other // op.split_value)
            compact += topology.all_expert_num * min(max(1, math.ceil(workers / topology.ep)),
                                                    topology.per_expert_seq_to_other // op.split_value)
        elif op.op_type in ACTIVATION_TASK_TYPES:
            original += topology.single_rank_expert_num * (topology.per_expert_seq // op.split_value)
            compact += topology.single_rank_expert_num * min(workers, topology.per_expert_seq // op.split_value)
    # Persistent partitions add loop and pipeline overhead; small graphs retain the dense path.
    if not nominal and original < 4 * compact:
        return False
    for op in operators:
        if op.op_type == OpType.ALLTOALL:
            lanes = min(math.ceil(workers / topology.ep), topology.per_expert_seq_to_other // op.split_value)
            groups = topology.all_expert_num
        elif op.op_type in ACTIVATION_TASK_TYPES:
            lanes = min(workers, topology.per_expert_seq // op.split_value)
            groups = topology.single_rank_expert_num
        else:
            continue
        lanes = max(1, lanes)
        if nominal:
            nominal_tiles = math.ceil(topology.per_rank_seq / (groups * op.split_value))
            lanes = min(lanes, max(1, nominal_tiles))
        op.split_spec.task_num_fn = CompactPartition(groups, lanes)
    return True


def pipeline_vector_queue(config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue) -> None:
    """Pipeline dispatch, activation and return with two experts in flight."""
    dispatch = graph.get_op("dispatch")
    activation = graph.get_op("activation")
    combine = graph.get_op("combine")
    ids = list(config.vector_task_indices[:config.task_index_num[1]])
    experts = topology.single_rank_expert_num
    dispatch_lanes = compact_lanes(dispatch)
    activation_lanes = compact_lanes(activation)
    combine_lanes = compact_lanes(combine)
    if None in (dispatch_lanes, activation_lanes, combine_lanes):
        raise ValueError("Pipelined vector scheduling requires compact partitions")
    dispatch_ids = ids[:dispatch.task_num]
    begin = dispatch.task_num
    act_ids = ids[begin:begin + activation.task_num]
    com_ids = ids[begin + activation.task_num:begin + activation.task_num + combine.task_num]
    dis_groups = [[] for _ in range(experts)]
    act_groups = [[] for _ in range(experts)]
    com_groups = [[] for _ in range(experts)]
    for task_id in dispatch_ids:
        task = config.all_tasks[task_id]
        owner = (task.task_index // dispatch_lanes) % experts
        dis_groups[owner].append(task_id)
    for task_id in act_ids:
        task = config.all_tasks[task_id]
        act_groups[task.task_index // activation_lanes].append(task_id)
    for task_id in com_ids:
        task = config.all_tasks[task_id]
        owner = (task.task_index // combine_lanes) % experts
        com_groups[owner].append(task_id)
    reordered = []
    for expert in range(experts):
        reordered.extend(dis_groups[expert])
        if expert >= 1:
            reordered.extend(act_groups[expert - 1])
        if expert >= 2:
            reordered.extend(com_groups[expert - 2])
    reordered.extend(act_groups[-1])
    if experts >= 2:
        reordered.extend(com_groups[-2])
    reordered.extend(com_groups[-1])
    reordered.extend(ids[begin + activation.task_num + combine.task_num:])
    if sorted(reordered) != sorted(ids):
        raise RuntimeError("DAG pipeline lost or duplicated task descriptors")
    for index, task_id in enumerate(reordered):
        config.vector_task_indices[index] = task_id


def pipeline_cube_queue(
    config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue, workers: int,
    *, forward: bool,
) -> None:
    """Keep producer/consumer projections near each other for bounded expert lookahead."""
    ids = list(config.cube_task_indices[:config.task_index_num[0]])
    stages = defaultdict(lambda: defaultdict(list))
    roles = {}
    start = 0
    for operator in graph.topological_sort():
        for task_id in range(start, start + operator.task_num):
            roles[task_id] = operator.name
        start += operator.task_num
    for task_id in ids:
        task = config.all_tasks[task_id]
        stages[roles[task_id]][task.task_index // workers].append(task_id)
    first_stages = ("up_proj",) if forward else ("w2_grad", "act_grad")
    second_stages = ("down_proj",) if forward else ("gate_grad", "w1_grad")
    reordered = []
    for expert in range(topology.single_rank_expert_num):
        for stage in first_stages:
            reordered.extend(stages[stage][expert])
        if expert:
            for stage in second_stages:
                reordered.extend(stages[stage][expert-1])
    for stage in second_stages:
        reordered.extend(stages[stage][topology.single_rank_expert_num-1])
    if sorted(reordered) != sorted(ids):
        raise RuntimeError("Expert Cube pipeline lost or duplicated tasks")
    for index, task_id in enumerate(reordered):
        config.cube_task_indices[index] = task_id


def collapse_batched_tasks(config: Any, num_cube_cores: int) -> None:
    """Keep one GMM per stage and account for every remaining producer."""
    ids = list(config.cube_task_indices[:config.task_index_num[0]])
    vectors = list(config.vector_task_indices[:config.task_index_num[1]])
    stages, mapping, retained = {}, {}, []
    removed = Counter()
    for task_id in ids:
        task = config.all_tasks[task_id]
        assert task.task_type == TaskType.TASK_GROUPED_MATMUL
        stage = task.tiling_data_position
        if task.task_index < num_cube_cores:
            # Current native ABI: 2 waits for the original per-expert producer;
            # BATCHED_READY consumes the already-collapsed stage event.
            task.extra_value_1 = GroupedMatmulTaskMode.BATCHED
            retained.append(task_id)
            stages.setdefault(stage, task.trigger_event)
        else:
            removed[task.trigger_event] += 1
    for task_id in ids:
        task = config.all_tasks[task_id]
        mapping[task.trigger_event] = stages[task.tiling_data_position]
    # Weight-gradient stages share the final event with Vector completion.
    # Subtract only removed producers, preserving all remaining producers.
    for event, count in removed.items():
        assert config.all_event_num_triggers[event] >= count
        config.all_event_num_triggers[event] -= count
    for task_id in retained + vectors:
        task = config.all_tasks[task_id]
        if task.dependent_event in mapping:
            task.dependent_event = mapping[task.dependent_event]
            if task.task_type == TaskType.TASK_GROUPED_MATMUL:
                task.extra_value_1 = GroupedMatmulTaskMode.BATCHED_READY
    config.task_index_num[0] = len(retained)
    for index, task_id in enumerate(retained):
        config.cube_task_indices[index] = task_id
    for task_id in retained + vectors:
        task = config.all_tasks[task_id]
        if task.dependent_event:
            assert config.all_event_num_triggers[task.dependent_event] > 0


@dataclass(frozen=True)
class MegaMoeSchedulePolicy:
    """Independent task ordering and ready selection after granularity lowering."""

    vector_ready_queue: bool = False
    vector_ready_depth: int = 256
    pipeline_vector: bool = False
    pipeline_cube: bool = False
    batch_experts: bool = False
    dependency_poll_interval: int = 5

    def apply(self, config: RuntimeConfigC, graph: ComputeGraph, topology: TaskSplitValue, workers: int,
              *, forward: bool) -> None:
        """Schedule existing typed stages while preserving their task/credit contract."""
        if not self.vector_ready_queue:
            config.queue_layout = 0
            config.worker_queue_offset = 0
            if hasattr(config, "worker_queues"):
                del config.worker_queues
            if config.completion_event:
                config.all_event_num_triggers[config.completion_event] = config.num_workers
        if self.batch_experts and (self.pipeline_vector or self.pipeline_cube):
            raise ValueError("expert batching and per-expert pipeline ordering are separate policies")
        queue = list(config.cube_task_indices[:config.task_index_num[0]])
        queue += list(config.vector_task_indices[:config.task_index_num[1]])
        for task_id in queue:
            config.all_tasks[task_id].dependency_poll_interval_us = self.dependency_poll_interval
        if self.batch_experts:
            collapse_batched_tasks(config, workers)
        elif self.pipeline_vector:
            pipeline_vector_queue(config, graph, topology)
        if self.pipeline_cube:
            pipeline_cube_queue(config, graph, topology, workers, forward=forward)
            for task_id in config.cube_task_indices[:config.task_index_num[0]]:
                config.all_tasks[task_id].extra_value_1 = GroupedMatmulTaskMode.SINGLE_GROUP
        if self.vector_ready_queue:
            install_strided_worker_queues(config, vector_ready_depth=self.vector_ready_depth)

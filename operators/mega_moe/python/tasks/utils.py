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
"""
Shared utilities for all FillConfig implementations.

Counter helpers (advance_tsv_*) mirror the C++ tsv state advancement.
"""
from dataclasses import dataclass
from typing import Any, Protocol

from hyper_multicore.scheduler import MAX_TENSOR_DIMS, OperatorNode, TaskAiCoreType, TaskDescC, TensorDescC


@dataclass(frozen=True)
class CompactPartition:
    """A component-owned split rule shared by task counting and event lowering."""

    groups: int
    lanes: int

    def __call__(self, unused_topology: object) -> int:
        """Count tasks after selecting the fixed number of lanes per group."""
        return self.groups * self.lanes


def compact_lanes(op: OperatorNode) -> int | None:
    """A fill wrapper must not change the partition chosen for its node."""
    partition = op.split_spec.task_num_fn
    return partition.lanes if isinstance(partition, CompactPartition) else None


class ExpertTaskState(Protocol):
    """Topology inputs and mutable offsets consumed by expert task lowering."""

    ep: int
    rank_id: int
    all_expert_num: int
    dispatch_mode: str
    pre_task_num: int
    pre_cube_task_num: int
    pre_vector_task_num: int
    pre_event_num: int
    pre_pre_event_num: int

    @property
    def single_rank_expert_num(self) -> int:
        """Number of experts on this rank."""

    @property
    def per_expert_seq(self) -> int:
        """Sequence length assigned per expert."""

    @property
    def all_event_num(self) -> int:
        """Final graph event before per-invocation synchronization."""


# ── TensorDescC quick constructor ─────────────────────────────────────────────

def make_tensor_desc(
    tensor_type:     int = 0,
    data_type:       int = 2,
    input_position:  int = 0,
    base_ptr_offset: int = 0,
    transpose_flag:  int = 0,
    dynamic_shape:   int = 0,
    dynamic_dim:     int = 0,
    shape:           list = None,
) -> TensorDescC:
    """Build a TensorDescC with the given fields."""
    t = TensorDescC()
    t.tensor_type     = tensor_type
    t.data_type       = data_type
    t.input_position  = input_position
    t.base_ptr_offset = base_ptr_offset
    t.transpose_flag  = transpose_flag
    t.dynamic_shape   = dynamic_shape
    t.dynamic_dim     = dynamic_dim
    if shape:
        for k, v in enumerate(shape[:MAX_TENSOR_DIMS]):
            t.dim[k] = v
    return t


# ── tsv counter helpers ───────────────────────────────────────────────────────

def advance_tsv_vector(tsv: ExpertTaskState, task_num: int, event_group_size: int) -> None:
    """Advance counters after a vector op with event grouping."""
    tsv.pre_task_num        += task_num
    tsv.pre_vector_task_num += task_num
    tsv.pre_pre_event_num    = tsv.pre_event_num
    tsv.pre_event_num       += event_group_size


def advance_tsv_cube(tsv: ExpertTaskState, task_num: int, event_group_size: int) -> None:
    """Advance counters after a cube op with event grouping."""
    tsv.pre_task_num      += task_num
    tsv.pre_cube_task_num += task_num
    tsv.pre_pre_event_num  = tsv.pre_event_num
    tsv.pre_event_num     += event_group_size


def advance_tsv_cube_only(tsv: ExpertTaskState, task_num: int) -> None:
    """Advance only task/cube counters (no event update). Used by bwd GMM1."""
    tsv.pre_task_num      += task_num
    tsv.pre_cube_task_num += task_num


def advance_tsv_vector_only(tsv: ExpertTaskState, task_num: int) -> None:
    """Advance only task/vector counters (no event update). Used by bwd combine."""
    tsv.pre_task_num        += task_num
    tsv.pre_vector_task_num += task_num


# ── Post-fill utilities ───────────────────────────────────────────────────────

def fill_expert_compute_tasks(cfg: Any, op: OperatorNode, tsv: ExpertTaskState,
                        kind: int, workers: int, first: bool, indices: list[int], *, cube: bool) -> None:
    """Populate the task table for the expert compute stage."""
    for index, record_index in enumerate(indices):
        expert = index // workers
        task = TaskDescC()
        task.task_type = kind
        task.task_aicore_type = (TaskAiCoreType.TASK_AICORE_CUBE if cube else TaskAiCoreType.TASK_AICORE_VECTOR)
        task.num_inputs, task.num_outputs = len(op.inputs), len(op.outputs)
        for slot, spec in enumerate(op.inputs):
            task.inputs[slot] = make_tensor_desc(input_position=spec.param_position,
                                                data_type=spec.dtype_size, shape=spec.shape)
        for slot, spec in enumerate(op.outputs):
            task.outputs[slot] = make_tensor_desc(input_position=spec.param_position,
                                                 data_type=spec.dtype_size, shape=spec.shape)
        rank_offset = tsv.rank_id * tsv.single_rank_expert_num if first else 0
        task.dependent_event = tsv.pre_pre_event_num + rank_offset + expert + 1
        task.trigger_event = tsv.pre_event_num + expert + 1
        cfg.all_event_num_triggers[task.trigger_event] = workers
        task.task_index, task.task_split_num = index, len(indices)
        task.task_split_value, task.extra_value_0 = 1, record_index
        task.tiling_data_position = 0xFFFFFFFF
        task_index = tsv.pre_task_num + index
        cfg.all_tasks[task_index] = task
        queue = cfg.cube_task_indices if cube else cfg.vector_task_indices
        offset = tsv.pre_cube_task_num if cube else tsv.pre_vector_task_num
        queue[offset + index] = task_index
    cfg.task_index_num[0 if cube else 1] += len(indices)
    advance = advance_tsv_cube if cube else advance_tsv_vector
    advance(tsv, len(indices), tsv.single_rank_expert_num)

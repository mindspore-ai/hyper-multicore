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
"""Complete and validate a rank's expert graph before physical queue placement."""
import ctypes

from hyper_multicore.scheduler import (
    ACTIVATION_TASKS, DynamicType, READY_CACHE_LINE_BYTES, RuntimeConfigC, SITU_RUNTIME_PROTOCOL_VERSION,
    SITU_TASKS, TaskDescC, TaskType, validate_runtime_queues, validate_task_bounds,
)

from .topology import TaskSplitValue, handshake_slots


def add_terminate(cfg: RuntimeConfigC, tsv: TaskSplitValue, trigger_count: int) -> None:
    """
    Append a terminate task to cfg.

    trigger_count:
      forward:  combine_op.task_num // tsv.ep * tsv.ep
      backward: w2_grad_op.task_num + w1_grad_op.task_num + combine_op.task_num // tsv.ep * tsv.ep
    """
    cfg.all_event_num_triggers[tsv.all_event_num] = trigger_count
    task = TaskDescC()
    task.task_type       = TaskType.TASK_TERMINATE
    task.dependent_event = tsv.pre_pre_event_num + 1
    task.trigger_event   = tsv.pre_event_num + 1
    cfg.all_event_num_triggers[task.trigger_event] = 1

    cfg.all_tasks[tsv.pre_task_num]                 = task
    cfg.vector_task_indices[tsv.pre_vector_task_num] = tsv.pre_task_num
    cfg.task_index_num[1] += 1


def add_dynamic_data(cfg: RuntimeConfigC, tsv: TaskSplitValue, dynamic_input_position: int) -> None:
    """
    Write the dynamic data record into cfg.

    dynamic_input_position: forward = 6, backward = 19.
    """
    cfg.dynamic_data.dynamic_type           = DynamicType.DYNAMIC_DSV3_MOE
    cfg.dynamic_data.dynamic_input_position = dynamic_input_position
    cfg.dynamic_data.dynamic_group_size     = tsv.single_rank_expert_num
    cfg.dynamic_data.dynamic_max_seq_len    = -1


def configure_ready_handshake(cfg: RuntimeConfigC, tsv: TaskSplitValue) -> None:
    """Reserve entry readiness and completion of all participating workers.

    Args:
        cfg: Allocated graph configuration whose counters include ready padding.
        tsv: Topology that determines whether peer readiness is needed.
    """
    slots = handshake_slots(tsv.all_event_num)
    if slots.end > cfg.event_capacity:
        raise ValueError("ready handshake event exceeds event_capacity.")
    cfg.ready_event = slots.ready if tsv.ep > 1 else 0
    # Bit 0 selects pull completion; bit 1 opts into SiTUGLU task dispatch.
    cfg.protocol_version = (cfg.protocol_version & SITU_RUNTIME_PROTOCOL_VERSION) | int(tsv.dispatch_mode == "pull")
    cfg.completion_event = slots.completion if tsv.dispatch_mode == "pull" else 0
    cfg.all_event_num_triggers[slots.ready] = 1
    cfg.all_event_num_triggers[slots.completion] = cfg.num_workers


def event_workspace_bytes(ep_size: int, event_capacity: int) -> int:
    """Return graph counters plus separate ready and completion generations.

    Args:
        ep_size: Number of expert-parallel ranks sharing the symmetric arena.
        event_capacity: Resolved capacity of the runtime event counters.

    Returns:
        Required byte count for one direction's event workspace.
    """
    counter_bytes = event_capacity * ctypes.sizeof(ctypes.c_int32)
    if ep_size <= 1:
        return counter_bytes
    return counter_bytes + 2 * (ep_size + 1) * READY_CACHE_LINE_BYTES


def _validate_num_cube_cores(num_cube_cores: int) -> None:
    """Validate the hardware core count used by GMM task descriptors."""
    if not isinstance(num_cube_cores, int) or isinstance(num_cube_cores, bool) or num_cube_cores <= 0:
        raise ValueError(f"num_cube_cores must be a positive integer, got {num_cube_cores!r}.")


def _validate_swiglu_task(task: TaskDescC, descriptor_index: int, group_size: int) -> None:
    """Validate SwiGLU expert partition arithmetic."""
    if task.task_split_num < group_size or task.task_split_num % group_size:
        raise ValueError(
            f"SwiGLU task {descriptor_index} cannot be partitioned over {group_size} experts."
        )


def _validate_gmm_task(task: TaskDescC, descriptor_index: int, expected_tasks: int) -> None:
    """Validate that every local expert owns one task per Cube core."""
    if task.task_split_num != expected_tasks:
        raise ValueError(
            f"GMM task {descriptor_index} has task_split_num {task.task_split_num}; "
            f"expected {expected_tasks}."
        )


def _validate_shmem_task(task: TaskDescC, descriptor_index: int, tsv: TaskSplitValue) -> None:
    """Validate SHMEM task partitioning and remote-rank selection."""
    if task.task_split_num < tsv.all_expert_num or task.task_split_num % tsv.all_expert_num:
        raise ValueError(
            f"SHMEM task {descriptor_index} cannot be partitioned over "
            f"{tsv.all_expert_num} experts."
        )
    tasks_per_expert = task.task_split_num // tsv.all_expert_num
    target_rank_offset = task.task_index // (tsv.single_rank_expert_num * tasks_per_expert)
    if target_rank_offset >= tsv.ep:
        raise ValueError(
            f"SHMEM task {descriptor_index} targets rank offset {target_rank_offset}; "
            f"ep is {tsv.ep}."
        )


def validate_runtime_config(
    cfg: RuntimeConfigC,
    tsv: TaskSplitValue,
    num_cube_cores: int,
) -> None:
    """Validate task arithmetic before serializing a runtime configuration.

    The device worker intentionally assumes that generated task descriptors are
    internally consistent. Rejecting an invalid schedule here avoids both
    out-of-bounds descriptor access and device-side early exits that could omit
    event-counter or SHMEM-signal updates.

    Args:
        cfg: Populated runtime configuration awaiting serialization.
        tsv: Validated topology and task split values.
        num_cube_cores: Number of Cube cores used to generate GMM tasks.

    Raises:
        ValueError: If the runtime configuration violates a device-side invariant.
    """
    _validate_num_cube_cores(num_cube_cores)
    if cfg.num_workers != 2 * num_cube_cores:
        raise ValueError(
            f"num_workers ({cfg.num_workers}) must equal twice num_cube_cores ({num_cube_cores})."
        )
    validate_runtime_queues(cfg)

    local_experts = tsv.single_rank_expert_num
    group_size = cfg.dynamic_data.dynamic_group_size
    if group_size != local_experts:
        raise ValueError(
            f"dynamic_group_size ({group_size}) must equal local expert count ({local_experts})."
        )

    validator = getattr(cfg, "task_validator", None)
    for descriptor_index in range(cfg.task_num):
        task = cfg.all_tasks[descriptor_index]
        task_type = task.task_type
        if validator is not None:
            validator(task)
        if task_type not in (
            *ACTIVATION_TASKS,
            TaskType.TASK_GROUPED_MATMUL,
            TaskType.TASK_SHMEM_PUT_MEM_SIGNAL,
            TaskType.TASK_SHMEM_GET_MEM,
        ):
            continue
        validate_task_bounds(task, descriptor_index)

        if task_type in SITU_TASKS and cfg.protocol_version < SITU_RUNTIME_PROTOCOL_VERSION:
            raise ValueError("SiTUGLU task requires runtime protocol 2 or 3")
        if task_type in ACTIVATION_TASKS:
            _validate_swiglu_task(task, descriptor_index, group_size)
        elif task_type == TaskType.TASK_GROUPED_MATMUL:
            _validate_gmm_task(task, descriptor_index, num_cube_cores * local_experts)
        else:
            _validate_shmem_task(task, descriptor_index, tsv)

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
"""Size and serialize dense runtime images without unused task/queue tails."""

import ctypes
import struct
from collections.abc import Iterator
from functools import lru_cache

from .layout import DenseLayout
from .abi import (
    ATOMIC_ADD_VALUE_LEN,
    EVENT_INVALID_ID,
    EVENT_PAIR_FLAG,
    GROUP_LIST_CACHE_LINE_BYTES,
    MIN_EVENT_CAPACITY,
    MIN_GROUP_LIST_CAPACITY,
    MIN_CUBE_WORKER_CAPACITY,
    DynamicDataC,
    EventDescC,
    RuntimeConfigC,
    TaskDescC,
)

from .worker_queues import EXPLICIT_QUEUE_LAYOUTS, serialize_worker_queues

RUNTIME_HEADER_BYTES = ctypes.sizeof(RuntimeConfigC)
TASK_DESC_SIZE = ctypes.sizeof(TaskDescC)
RUNTIME_FIXED_BYTES = (
    RUNTIME_HEADER_BYTES + 16 + ctypes.sizeof(DynamicDataC) + ATOMIC_ADD_VALUE_LEN * 4
)


_DENSE_LAYOUT = DenseLayout(
    fixed_bytes=RUNTIME_FIXED_BYTES,
    task_bytes=TASK_DESC_SIZE + 12,  # Three uint32 queue indices per task.
    event_bytes=ctypes.sizeof(EventDescC) + 4,
    minimum_events=MIN_EVENT_CAPACITY,
)


def runtime_cube_worker_capacity(num_workers: int) -> int:
    """Reserve enough Cube slots for the runtime's AIC/AIV pairs."""
    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or not 0 <= num_workers < 1 << 32:
        raise ValueError(f"num_workers must fit uint32, got {num_workers!r}.")
    return max(MIN_CUBE_WORKER_CAPACITY, (num_workers + 1) // 2)


def worker_group_capacity(group_count: int, num_workers: int = 0) -> int:
    """Return scratch int64 slots for isolated, cache-line-aligned worker lists.

    Args:
        group_count: Entries per worker, or zero for a graph without groups.
        num_workers: Runtime AIV capacity, with one Cube slot per pair.

    Returns:
        Total slots, including padding to align the first worker's list.
    """
    if not isinstance(group_count, int) or isinstance(group_count, bool) or not 0 <= group_count < 1 << 32:
        raise ValueError(f"group_count must fit uint32, got {group_count!r}.")
    alignment = GROUP_LIST_CACHE_LINE_BYTES // 8
    stride = (max(1, group_count) + alignment - 1) // alignment * alignment
    return max(MIN_GROUP_LIST_CAPACITY, runtime_cube_worker_capacity(num_workers) * stride + alignment)


def runtime_config_serialized_size(
    task_capacity: int, event_capacity: int = MIN_EVENT_CAPACITY, group_count: int = 0, num_workers: int = 0
) -> int:
    """Return dense wire bytes for the single graph-sized runtime layout.

    Args:
        task_capacity: Number of task and per-kind queue slots, aligned to 16.
        event_capacity: Number of event slots, aligned to 16 and at least 1024.
        group_count: Number of group-list entries required per worker.
        num_workers: Runtime AIV capacity used to size per-Cube scratch.

    Returns:
        Image size representable by the device's uint32 byte offsets.
    """
    _DENSE_LAYOUT.check_capacities(task_capacity, event_capacity)
    scratch_bytes = worker_group_capacity(group_count, num_workers) * 8
    return _DENSE_LAYOUT.size(task_capacity, event_capacity, extension_bytes=scratch_bytes)


@lru_cache(maxsize=16)
def _runtime_config_type(task_capacity: int, event_capacity: int, group_list_capacity: int) -> type:
    """Create one contiguous Host image sized for the graph's arrays."""
    return type("SizedRuntimeConfigC", (RuntimeConfigC,), {
        "_fields_": [
            ("all_event_num_triggers", ctypes.c_int32 * event_capacity),
            ("all_tasks", TaskDescC * task_capacity),
            ("all_events", EventDescC * event_capacity),
            ("task_index_num", ctypes.c_int32 * 4),
            ("cube_task_indices", ctypes.c_int32 * task_capacity),
            ("vector_task_indices", ctypes.c_int32 * task_capacity),
            ("mix_task_indices", ctypes.c_int32 * task_capacity),
            ("dynamic_data", DynamicDataC),
            ("grouped_matmul_group_list", ctypes.c_int64 * group_list_capacity),
            ("atomic_add_values", ctypes.c_int32 * ATOMIC_ADD_VALUE_LEN),
        ],
    })


def allocate_runtime_config(
    task_capacity: int, event_capacity: int = MIN_EVENT_CAPACITY, group_count: int = 0, num_workers: int = 0
) -> RuntimeConfigC:
    """Allocate enough host task, queue and event slots before filling a graph.

    Args:
        task_capacity: Required task/queue slots, including termination.
        event_capacity: Event slots, including atomic-write padding.
        group_count: Group-list entries per worker, used to size scratch.
        num_workers: Runtime AIV capacity; zero preserves the minimum layout.

    Returns:
        A zero-initialized ctypes image with sufficient array bounds.
    """
    if not isinstance(task_capacity, int) or isinstance(task_capacity, bool) or task_capacity < 0:
        raise ValueError(f"task_capacity must be a nonnegative integer, got {task_capacity!r}.")
    capacity = (task_capacity + 15) // 16 * 16
    expected_size = runtime_config_serialized_size(capacity, event_capacity, group_count, num_workers)
    group_capacity = worker_group_capacity(group_count, num_workers)
    cfg = _runtime_config_type(capacity, event_capacity, group_capacity)()
    if ctypes.sizeof(cfg) != expected_size:
        raise RuntimeError(f"runtime allocation produced {ctypes.sizeof(cfg)} bytes, expected {expected_size}")
    cfg.task_capacity = capacity
    cfg.event_capacity = event_capacity
    cfg.num_workers = num_workers
    cfg.dynamic_data.dynamic_group_size = group_count
    return cfg


def _queue_entries(cfg: RuntimeConfigC) -> Iterator[list[int]]:
    """Yield valid active prefixes, including a possible terminal beyond task_num."""
    queues = (cfg.cube_task_indices, cfg.vector_task_indices, cfg.mix_task_indices)
    for indices, count in zip(queues, cfg.task_index_num[:3]):
        if count < 0 or count > len(indices):
            raise ValueError(f"invalid runtime task-index count {count}")
        active = indices[:count]
        for task_id in active:
            if task_id < 0 or task_id >= len(cfg.all_tasks):
                raise ValueError(f"invalid runtime task id {task_id}")
        yield active


def validate_task_bounds(task: TaskDescC, descriptor_index: int) -> None:
    """Validate the common task index range."""
    if task.task_split_num == 0 or task.task_index >= task.task_split_num:
        raise ValueError(
            f"task {descriptor_index} has invalid task_index/task_split_num "
            f"({task.task_index}/{task.task_split_num})."
        )


def validate_runtime_queues(cfg: RuntimeConfigC) -> None:
    """Validate scheduled task IDs and their event ranges."""
    if cfg.task_num > len(cfg.all_tasks):
        raise ValueError(f"task_num ({cfg.task_num}) exceeds allocated task capacity ({len(cfg.all_tasks)}).")
    event_capacity = len(cfg.all_event_num_triggers)
    for entries in _queue_entries(cfg):
        for task_id in entries:
            task = cfg.all_tasks[task_id]
            dependent = task.dependent_event
            dependency_out_of_range = (dependent != EVENT_INVALID_ID and
                                       (dependent & ~EVENT_PAIR_FLAG) >= event_capacity)
            if dependent != EVENT_INVALID_ID and dependent & EVENT_PAIR_FLAG and not dependency_out_of_range:
                pair = cfg.all_events[dependent & ~EVENT_PAIR_FLAG]
                dependency_out_of_range = max(pair.first_event, pair.second_event) >= event_capacity
            trigger_out_of_range = (task.trigger_event != EVENT_INVALID_ID
                                    and task.trigger_event + ATOMIC_ADD_VALUE_LEN > event_capacity)
            if dependency_out_of_range or trigger_out_of_range:
                raise ValueError(
                    f"task {task_id} references an event outside allocated capacity {event_capacity}"
                )


def runtime_config_task_capacity(cfg: RuntimeConfigC) -> int:
    """Cover task count, queue lengths and every queued descriptor reference.

    Args:
        cfg: Populated host runtime, which may contain a terminal beyond task_num.

    Returns:
        Required wire capacity aligned to 16 task slots.
    """
    required = int(cfg.task_num)
    queues = (cfg.cube_task_indices, cfg.vector_task_indices, cfg.mix_task_indices)
    for entries in _queue_entries(cfg):
        required = max(required, len(entries), max(entries, default=-1) + 1)
    capacity = (required + 15) // 16 * 16
    if capacity > min(len(cfg.all_tasks), *(len(indices) for indices in queues)):
        raise ValueError(f"runtime requires {capacity} aligned task/queue slots")
    return capacity


def copy_runtime_config(cfg: RuntimeConfigC) -> RuntimeConfigC:
    """Copy wire storage and retain the graph-owned host validation contract."""
    result = type(cfg).from_buffer_copy(bytes(cfg))
    result.__dict__.update(cfg.__dict__)
    if hasattr(cfg, "worker_queues"):
        result.worker_queues = type(cfg.worker_queues).from_buffer_copy(bytes(cfg.worker_queues))
    return result


def serialize_runtime_config(cfg: RuntimeConfigC) -> bytes:
    """Serialize dense tasks and queues up to their actual required capacity.

    All graphs use a 64-byte header with task count, worker count, task capacity
    and event capacity, followed by ready, local completion and protocol version.
    Ready is zero for EP1. Descriptors and queues remain dense.

    Args:
        cfg: Completed and validated host configuration.

    Returns:
        Bytes for a matching native runtime reader.
    """
    capacity = runtime_config_task_capacity(cfg)
    validator = getattr(cfg, "task_validator", None)
    if validator is not None:
        tasks = cfg.all_tasks
        for index in range(capacity):
            validator(tasks[index])
    event_capacity = len(cfg.all_event_num_triggers)
    if len(cfg.all_events) != event_capacity:
        raise ValueError("runtime event and trigger arrays must have equal capacity")
    group_count = cfg.dynamic_data.dynamic_group_size
    group_list_capacity = worker_group_capacity(group_count, cfg.num_workers)
    if len(cfg.grouped_matmul_group_list) < group_list_capacity:
        raise ValueError("runtime group-list scratch is too small for dynamic_group_size and num_workers")
    expected = runtime_config_serialized_size(capacity, event_capacity, group_count, cfg.num_workers)
    layout = type(cfg)
    address = ctypes.addressof(cfg)
    explicit = cfg.queue_layout in EXPLICIT_QUEUE_LAYOUTS
    prefix = struct.pack(
        "<12I16x",
        cfg.task_num,
        cfg.num_workers,
        capacity,
        event_capacity,
        cfg.ready_event,
        cfg.diagnostic_mode,
        cfg.aic_profile_record_capacity,
        cfg.aiv_profile_record_capacity,
        cfg.completion_event,
        cfg.protocol_version,
        cfg.queue_layout,
        expected if explicit else 0,
    )
    sections = [
        (layout.all_event_num_triggers.offset, event_capacity * 4),
        (layout.all_tasks.offset, capacity * TASK_DESC_SIZE),
        (layout.all_events.offset, event_capacity * ctypes.sizeof(EventDescC)),
        (layout.task_index_num.offset, 16),
        (layout.cube_task_indices.offset, capacity * 4),
        (layout.vector_task_indices.offset, capacity * 4),
        (layout.mix_task_indices.offset, capacity * 4),
        (layout.dynamic_data.offset, ctypes.sizeof(DynamicDataC)),
        (layout.grouped_matmul_group_list.offset, group_list_capacity * 8),
        (layout.atomic_add_values.offset, ATOMIC_ADD_VALUE_LEN * 4),
    ]
    data = prefix + b"".join(ctypes.string_at(address + offset, size) for offset, size in sections)
    if len(data) != expected:
        raise RuntimeError(f"runtime serialization produced {len(data)} bytes, expected {expected}")
    if explicit:
        data += serialize_worker_queues(cfg)
    elif cfg.queue_layout != 0:
        raise ValueError(f"Unknown worker queue layout: {cfg.queue_layout}")
    extension = getattr(cfg, "runtime_extension", None)
    if extension is None:
        return data
    # Device and diagnostic copies share immutable graph storage. Keep the
    # extension opaque here, just like the descriptor payloads.
    version, payload = extension
    offset = (len(data) + 63) // 64 * 64
    if not (0 < version < 1 << 32 and payload and offset + len(payload) < 1 << 32):
        raise ValueError("Invalid runtime extension version or size")
    result = bytearray(data.ljust(offset, b'\0'))
    struct.pack_into("<II", result, RuntimeConfigC.extension_offset.offset, offset, version)
    result.extend(payload)
    return bytes(result)

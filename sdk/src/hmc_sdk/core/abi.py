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
"""Wire constants and ctypes structures shared by runtime producers and readers."""
import ctypes
from enum import IntEnum
from typing import Any

# ── Constants (match runtime_head.hpp exactly) ────────────────────────────────
MAX_TENSOR_DIMS      = 4
MAX_INPUTS_PER_TASK  = 4
MAX_OUTPUTS_PER_TASK = 4

MIN_EVENT_CAPACITY  = 1024
# Minimum Cube worker slots in the serialized runtime.
MIN_CUBE_WORKER_CAPACITY = 24
MIN_GROUP_LIST_CAPACITY = 512
GROUP_LIST_CACHE_LINE_BYTES = 128
ATOMIC_ADD_VALUE_LEN = 8
READY_CACHE_LINE_BYTES = 64
INVALID_PROFILE_DESC_ID  = 0xFFFFFFFF
INVALID_PROFILE_OWNER_ID = 0xFFFFFFFF
DEFAULT_DEPENDENCY_POLL_INTERVAL_US = 0
EVENT_INVALID_ID         = 0xFFFFFFFF
RUNTIME_PROTOCOL_VERSION = 3


def align_event_capacity(required_slots: int) -> int:
    """Align the requested event slots to the runtime's counter layout."""
    slots_per_line = READY_CACHE_LINE_BYTES // ctypes.sizeof(ctypes.c_int32)
    return max(MIN_EVENT_CAPACITY, (required_slots + slots_per_line - 1) // slots_per_line * slots_per_line)


# ── Enums ─────────────────────────────────────────────────────────────────────
class TaskAiCoreType(IntEnum):
    """Worker core categories encoded in RuntimeConfig."""

    TASK_AICORE_INVALID = 0
    TASK_AICORE_CUBE    = 1
    TASK_AICORE_VECTOR  = 2
    TASK_AICORE_MIX     = 3


class EventType(IntEnum):
    """Dependency and trigger event operations used by scheduled tasks."""

    EVENT_EMPTY                  = 900
    EVENT_LAUNCH_TASKS           = 901
    EVENT_LAUNCH_MASSIVE_TASKS   = 902
    EVENT_LAUNCH_DEPENDENT_TASKS = 903
    EVENT_END_OF_TASK_GRAPH      = 910
    EVENT_TERMINATION            = 911
    EVENT_INVALID                = 999


# ── ctypes Structures (mirror runtime_head.hpp) ───────────────────────────────

class TensorDescC(ctypes.Structure):
    """Serialized tensor address and shape descriptor."""

    _fields_ = [
        ("tensor_type",     ctypes.c_uint32),
        ("num_dims",        ctypes.c_uint32),
        ("dim",             ctypes.c_uint32 * MAX_TENSOR_DIMS),
        ("stride",          ctypes.c_uint32 * MAX_TENSOR_DIMS),
        ("data_type",       ctypes.c_uint32),
        ("input_position",  ctypes.c_uint32),
        ("base_ptr_offset", ctypes.c_uint32),
        ("transpose_flag",  ctypes.c_uint32),
        ("dynamic_shape",   ctypes.c_uint32),
        ("dynamic_dim",     ctypes.c_uint32),
    ]


class TaskDescC(ctypes.Structure):
    """Serialized task descriptor shared by Host and Device schedulers."""
    _fields_ = [
        ("task_type",            ctypes.c_uint32),
        ("task_aicore_type",     ctypes.c_uint32),
        ("num_inputs",           ctypes.c_uint32),
        ("num_outputs",          ctypes.c_uint32),
        ("trigger_event",        ctypes.c_uint32),
        ("dependent_event",      ctypes.c_uint32),
        ("inputs",               TensorDescC * MAX_INPUTS_PER_TASK),
        ("outputs",              TensorDescC * MAX_OUTPUTS_PER_TASK),
        ("tiling_data_position", ctypes.c_uint32),
        ("tiling_data_offset",   ctypes.c_uint32),
        ("task_index",           ctypes.c_uint32),
        ("task_split_num",       ctypes.c_uint32),
        ("task_split_value",     ctypes.c_uint32),
        ("extra_value_0",        ctypes.c_uint32),
        ("extra_value_1",        ctypes.c_uint32),
        ("dependency_poll_interval_us",        ctypes.c_uint32),
        ("profile_desc_id",      ctypes.c_uint32),
        ("profile_owner_id",     ctypes.c_uint32),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize optional profiling metadata to explicit invalid sentinels."""
        has_profile_desc = len(args) >= len(self._fields_) - 1 or "profile_desc_id" in kwargs
        has_profile_owner = len(args) >= len(self._fields_) or "profile_owner_id" in kwargs
        super().__init__(*args, **kwargs)
        if not has_profile_desc:
            self.profile_desc_id = INVALID_PROFILE_DESC_ID
        if not has_profile_owner:
            self.profile_owner_id = INVALID_PROFILE_OWNER_ID


class EventDescC(ctypes.Structure):
    """Both counters required by a tagged task dependency."""

    _fields_ = [
        ("first_event", ctypes.c_uint32),
        ("second_event", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


EVENT_PAIR_FLAG = 1 << 31


def event_pair(cfg: "RuntimeConfigC", slot: int, first: int, second: int) -> int:
    """Bind two independent counter prerequisites without adding a relay task."""
    pair = cfg.all_events[slot]
    pair.first_event, pair.second_event = first, second
    return EVENT_PAIR_FLAG | slot


class DynamicDataC(ctypes.Structure):
    """Serialized dynamic-data update descriptor."""

    _fields_ = [
        ("dynamic_type",           ctypes.c_uint32),
        ("dynamic_input_position", ctypes.c_uint32),
        ("dynamic_group_size",     ctypes.c_uint32),
        ("dynamic_max_seq_len",    ctypes.c_int32),
    ]


class RuntimeConfigC(ctypes.Structure):
    """Common 64-byte header; allocated subclasses append graph-sized arrays.

    A builder may attach its own host-only schedule_info. It is not a wire
    field and the SDK never interprets its contents.
    """

    schedule_info: dict

    _fields_ = [
        ("task_num", ctypes.c_uint32),
        ("num_workers", ctypes.c_uint32),
        ("task_capacity", ctypes.c_uint32),
        ("event_capacity", ctypes.c_uint32),
        ("ready_event", ctypes.c_uint32),
        ("diagnostic_mode", ctypes.c_uint32),
        ("aic_profile_record_capacity", ctypes.c_uint32),
        ("aiv_profile_record_capacity", ctypes.c_uint32),
        ("completion_event", ctypes.c_uint32),
        ("protocol_version", ctypes.c_uint32),
        ("queue_layout", ctypes.c_uint32),
        ("worker_queue_offset", ctypes.c_uint32),
        ("extension_offset", ctypes.c_uint32),
        ("extension_version", ctypes.c_uint32),
        ("_padding", ctypes.c_uint32 * 2),
    ]

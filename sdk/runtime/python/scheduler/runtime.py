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
"""Compatibility exports for the SDK runtime module."""
from ._core.runtime import (  # pylint: disable=unused-import
    RUNTIME_HEADER_BYTES, TASK_DESC_SIZE, RUNTIME_FIXED_BYTES, runtime_cube_worker_capacity,
    validate_task_bounds, validate_runtime_queues, runtime_config_task_capacity, copy_runtime_config,
    serialize_runtime_config,
)
from ._core import runtime as _runtime
from .config import MIN_EVENT_CAPACITY, RuntimeConfigC


def grouped_matmul_group_list_capacity(local_experts: int, num_workers: int = 0) -> int:
    """Return the legacy grouped-matmul scratch capacity."""
    return _runtime.worker_group_capacity(local_experts, num_workers)


def runtime_config_serialized_size(
    task_capacity: int, event_capacity: int = MIN_EVENT_CAPACITY, local_experts: int = 0, num_workers: int = 0
) -> int:
    """Return wire bytes with the product's per-worker group count."""
    return _runtime.runtime_config_serialized_size(task_capacity, event_capacity, local_experts, num_workers)


def allocate_runtime_config(
    task_capacity: int, event_capacity: int = MIN_EVENT_CAPACITY, local_experts: int = 0, num_workers: int = 0
) -> RuntimeConfigC:
    """Allocate the wire image, preserving the public keyword for local experts."""
    return _runtime.allocate_runtime_config(task_capacity, event_capacity, local_experts, num_workers)

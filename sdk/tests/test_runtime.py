# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Core wire contracts, independent of any training package or task dictionary."""

import ctypes
import struct

import pytest

from hmc_sdk.core.abi import EVENT_INVALID_ID, RUNTIME_PROTOCOL_VERSION, RuntimeConfigC, TaskDescC
from hmc_sdk.core.runtime import (
    allocate_runtime_config, copy_runtime_config, runtime_config_serialized_size, serialize_runtime_config,
    validate_runtime_queues,
)
from hmc_sdk.core.worker_queues import install_strided_worker_queues


def test_round_trip_custom_task_and_dense_padding():
    """Preserve a component-defined opcode and reject invalid event ranges."""
    image = allocate_runtime_config(1, group_count=3, num_workers=2)
    image.protocol_version = RUNTIME_PROTOCOL_VERSION
    image.task_num = 1
    image.task_index_num[1] = 1
    image.vector_task_indices[0] = 0
    task = image.all_tasks[0]
    task.task_type = 9001
    task.task_aicore_type = 2
    task.dependent_event = task.trigger_event = EVENT_INVALID_ID
    validate_runtime_queues(image)
    payload = serialize_runtime_config(image)
    assert len(payload) == runtime_config_serialized_size(16, group_count=3, num_workers=2)
    assert ctypes.sizeof(RuntimeConfigC) == 64
    assert struct.unpack_from("<4I", payload) == (1, 2, 16, 1024)
    assert struct.unpack_from("<I", payload, 64 + 4 * 1024) == (9001,)
    assert serialize_runtime_config(copy_runtime_config(image)) == payload
    install_strided_worker_queues(image, vector_ready_depth=1)
    explicit = serialize_runtime_config(image)
    assert len(explicit) > len(payload)
    assert struct.unpack_from("<I", explicit, 44)[0] == len(payload)
    task.dependent_event = 1024
    with pytest.raises(ValueError):
        validate_runtime_queues(image)


def test_wire_capacity_errors():
    """Keep task sizing and protocol fields bounded before serialization."""
    assert ctypes.sizeof(TaskDescC) == 576
    with pytest.raises(ValueError):
        allocate_runtime_config(-1)
    image = allocate_runtime_config(1)
    image.queue_layout = 99
    with pytest.raises(ValueError, match="queue layout"):
        serialize_runtime_config(image)

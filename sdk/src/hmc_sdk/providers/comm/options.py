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
"""Stable wire bits shared by task planners and one-sided transfers."""
from enum import IntEnum, IntFlag
from typing import Protocol


class TransferDescriptor(Protocol):
    """The transport field is independent of the product descriptor layout."""

    extra_value_1: int


class ShmemTaskPartition(IntEnum):
    """Partition each peer/expert transfer into contiguous row ranges.

    FIXED_ROWS uses task_split_value rows per task. RUNTIME_ROWS divides the
    actual runtime row count evenly among that transfer's task descriptors.
    Both modes publish one completion credit per task, including empty ranges.
    """

    FIXED_ROWS = 0
    RUNTIME_ROWS = 2


class ShmemTransferOptions(IntFlag):
    """Independent payload-striping and paired-PUT roles in extra_value_1.

    A paired task stores its partner's route index in extra_value_0. The planner
    proves equal readiness and a common FIFO owner before emitting these roles.
    """
    SINGLE = 0
    DUAL_QP = 32
    PAIR_LEADER = 64
    PAIR_FOLLOWER = 128


class ShmemTransferEngine(IntEnum):
    """Transport-owned engine bit; independent of dependency polling and payload."""
    MTE = 0
    UDMA = 16


def set_transfer_engine(task: TransferDescriptor, engine: str) -> None:
    """Encode an engine without touching partition, scalar payload or runtime fields."""
    if engine not in ("mte", "udma"):
        raise ValueError("SHMEM transfer engine must be mte or udma")
    task.extra_value_1 = (task.extra_value_1 & ~16) | int(
        ShmemTransferEngine.UDMA if engine == "udma" else ShmemTransferEngine.MTE)

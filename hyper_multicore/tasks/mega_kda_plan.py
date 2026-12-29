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
"""Immutable KDA schedules. Tensor addresses, state and communications belong to each call."""
import os
from collections.abc import Iterator
from functools import lru_cache

import torch

from hyper_multicore._device import device_core_limit
from hyper_multicore.scheduler.config import MIN_EVENT_CAPACITY, RuntimeConfigC, TaskAiCoreType, TaskType
from hyper_multicore.scheduler.graph import OpType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import AIMixTaskSpec, build_aimix_schedule


def _phases(direction: str, cubes: int, cp: int, rank: int, replay: bool) -> Iterator[AIMixTaskSpec]:
    """Yield the ordered worker phases for this rank and execution direction."""
    vector = TaskAiCoreType.TASK_AICORE_VECTOR
    if direction == "forward":
        if cp > 1:
            yield AIMixTaskSpec(TaskType.TASK_KDA_HALO, cubes, vector)
        yield AIMixTaskSpec(TaskType.TASK_KDA_CONV, cubes, vector)
        yield AIMixTaskSpec(TaskType.TASK_KDA_PREPARE, cubes)
        if cp == 1:
            yield AIMixTaskSpec(TaskType.TASK_KDA_RECURRENCE, cubes)
        else:
            yield AIMixTaskSpec(TaskType.TASK_KDA_SCAN, cubes)
            if replay and rank > 0:
                # Rank 1 only forwards the exact state. Later ranks recompute and emit output.
                participants = vector if rank == 1 else TaskAiCoreType.TASK_AICORE_MIX
                yield AIMixTaskSpec(TaskType.TASK_KDA_CONFIRM, cubes, participants)
                if rank >= 2:
                    yield AIMixTaskSpec(TaskType.TASK_KDA_OUTPUT, cubes)
            yield AIMixTaskSpec(TaskType.TASK_KDA_COMPLETE, cubes, vector)
    elif direction == "backward":
        yield AIMixTaskSpec(TaskType.TASK_KDA_NORM_GRAD, cubes)
        yield AIMixTaskSpec(TaskType.TASK_KDA_RECOMPUTE, cubes)
        yield AIMixTaskSpec(TaskType.TASK_KDA_STATE_GRAD, cubes)
        yield AIMixTaskSpec(TaskType.TASK_KDA_WY_GRAD, cubes)
        yield AIMixTaskSpec(TaskType.TASK_KDA_CONV_GRAD, cubes)
    elif direction == "decode":
        yield AIMixTaskSpec(TaskType.TASK_KDA_DECODE, cubes)
    else:
        raise ValueError(f"Unsupported KDA direction {direction}")


def build_schedule(direction: str, cubes: int, cp: int = 1, rank: int = 0, replay: bool = False) -> RuntimeConfigC:
    """Select KDA phases. Chunk loops and flag handshakes stay in the paired workers."""
    if not 0 <= rank < cp or cubes <= 0:
        raise ValueError("Invalid KDA topology")
    phases = tuple(_phases(direction, cubes, cp, rank, replay))
    return build_aimix_schedule(phases, op_type=OpType.KDA_PHASE)


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _device_schedule(device: torch.device, direction: str, cubes: int, cp: int,
                     rank: int, replay: bool) -> torch.Tensor:
    """Upload an immutable schedule and publish it once it is visible to all streams."""
    # The queue depends only on the phase layout. Keep one immutable allocation
    # per layout for the life of this worker process, including across streams.
    cfg = build_schedule(direction, cubes, cp, rank, replay)
    data = bytearray(serialize_runtime_config(cfg))
    schedule = torch.frombuffer(data, dtype=torch.uint8).to(device)
    if schedule.device.type == "npu":
        # Publish only once the copy is visible to any stream. The immutable
        # schedule remains resident, so cache hits need no waits or stream queries.
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(device))
        ready.synchronize()
    return schedule


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def reserved_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Reserve ABI operands for phase-only graphs, which never signal local events or trace."""
    return (torch.empty(MIN_EVENT_CAPACITY, device=device, dtype=torch.int32),
            torch.empty(16, device=device, dtype=torch.int32))


def launch_buffers(device: torch.device, direction: str, cp: int = 1, rank: int = 0,
                   replay: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Use indexed tensor devices so that a cache entry never follows a device switch."""
    if not 0 <= rank < cp:
        raise ValueError("Invalid KDA topology")
    if device.type == "meta":
        return torch.empty(0, device=device, dtype=torch.uint8), reserved_buffers(device)[0]
    cubes = device_core_limit(device, "cube_core_num")
    schedule = schedule_for_layout(device, direction, cubes, cp, rank, replay)
    return schedule, reserved_buffers(device)[0]


def schedule_for_layout(device: torch.device, direction: str, cubes: int, cp: int,
                        rank: int, replay: bool) -> torch.Tensor:
    """Reuse a cached queue when the sequence shape changes but the phase layout does not."""
    if device.index is None:
        raise ValueError("An indexed NPU device is required for the KDA schedule cache")
    # All shape and peer information remains in the operator tiling. Only
    # CP1, scan, forward-confirm and recompute differ in their queue layout.
    if direction != "forward" or cp == 1:
        return _device_schedule(device, direction, cubes, 1, 0, False)
    if not replay or rank == 0:
        return _device_schedule(device, direction, cubes, 2, 0, False)
    return _device_schedule(device, direction, cubes, 3, min(rank, 2), True)


@lru_cache(maxsize=1)
def replay_enabled() -> bool:
    """Read once per process before the first PrefixSum plan or tiling lookup."""
    flag = os.environ.get("HYPER_MEGA_KDA_PREFIX_REPLAY", "")
    if flag not in ("", "0", "1"):
        raise ValueError("HYPER_MEGA_KDA_PREFIX_REPLAY must be 0 or 1")
    return flag == "1"

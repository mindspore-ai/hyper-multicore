# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Immutable KDA schedules. Tensor addresses, state and communications belong to each call."""
import os
from functools import lru_cache

import torch

from hyper_multicore._device import device_core_limit
from hyper_multicore.scheduler.config import (
    MIN_EVENT_CAPACITY, TaskAiCoreType, TaskType, TaskSplitValue, event_pair, validate_runtime_config,
)
from hyper_multicore.scheduler.worker_queues import install_strided_worker_queues
from hyper_multicore.scheduler.graph import OpType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import AIMixTaskSpec, build_aimix_schedule


def _phases(direction, cubes, cp, rank, replay):
    vector = TaskAiCoreType.TASK_AICORE_VECTOR
    if direction in ("forward", "gates"):
        if cp > 1:
            yield AIMixTaskSpec(TaskType.TASK_KDA_HALO, cubes, vector)
        yield AIMixTaskSpec(TaskType.TASK_KDA_CONV, cubes, vector)
        if direction == "gates":
            # Cube starts immediately. Vector joins after Halo and ShortConv.
            yield AIMixTaskSpec(TaskType.TASK_KDA_GATES, cubes)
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


def _prepare_pair(heads, core, stage):
    """Return the adjacent pair owned by this Prepare task, or None for an idle lane."""
    if heads == 96:
        return core + 24 * (stage - 1)
    if stage == 1:
        # Workers i, i+8 and i+16 stripe chunks of the same pair. Adjacent
        # workers prepare the two inputs consumed by a two-head summary.
        return (core % 8) // 2 + 12 * (core % 2)
    return None if core < 8 else core // 2


def _head_queues(cfg, cubes, heads):
    """Publish one HP event per adjacent head pair after its final write."""
    def ready(head):
        return 16 * (1 + head // 2)

    for kind, indices in enumerate((cfg.cube_task_indices, cfg.vector_task_indices)):
        stages = [0] * (cubes << kind)
        offsets = [0] * (cubes << kind)
        for idx in indices[:cfg.task_index_num[kind]]:
            task = cfg.all_tasks[idx]
            lane = task.task_index
            core = lane >> kind
            if task.task_type == TaskType.TASK_KDA_PREPARE:
                stages[lane] += 1
                task.extra_value_1 = stages[lane]
                pair = _prepare_pair(heads, core, stages[lane])
                task.extra_value_0 = pair or 0
                if pair is not None:
                    event = ready(2 * pair)
                    task.trigger_event = event
                    cfg.all_event_num_triggers[event] += 1
            if task.task_type != TaskType.TASK_KDA_SCAN:
                continue
            first = core + offsets[lane]
            task.extra_value_0 = first
            task.extra_value_1 = 1 + int(first + cubes < heads)
            dep = ready(first)
            if task.extra_value_1 == 2:
                # Separate slots for the two 96-head waves. The first wave
                # must never wait on a Prepare task queued behind its Scan.
                dep = event_pair(cfg, first + 1, dep, ready(first + cubes))
            task.dependent_event = dep
            task.dependency_poll_interval_us = 1
            offsets[lane] += 2 * cubes
    cfg = install_strided_worker_queues(cfg, vector_ready_depth=0)
    validate_runtime_config(cfg, TaskSplitValue(tp=1, ep=1, seq_size=1, all_expert_num=1, top_k=1), cubes)
    return cfg


def build_schedule(direction, cubes, cp=1, rank=0, replay=False, *, heads=0):
    """Select KDA phases. Chunk loops and flag handshakes stay in the paired workers."""
    if not 0 <= rank < cp or cubes <= 0:
        raise ValueError("Invalid KDA topology")
    phases = tuple(_phases(direction, cubes, cp, rank, replay))
    if not heads:
        return build_aimix_schedule(phases, op_type=OpType.KDA_PHASE)
    if direction not in ("forward", "gates") or cubes != 24 or heads not in (32, 96) or cp != 16:
        raise ValueError("Unsupported packed head schedule")
    # H32: early pair workers skip stage 2 and start Scan while the rest
    # produce singletons. H96: publish the first R0 before preparing wave 2.
    start = next(i for i, p in enumerate(phases) if p.task_type == TaskType.TASK_KDA_PREPARE)
    prepare, scan = phases[start:start + 2]
    body = (prepare, prepare, scan) if heads == 32 else (prepare, scan, prepare, scan)
    phases = phases[:start] + body + phases[start + 2:]
    return _head_queues(build_aimix_schedule(phases, op_type=OpType.KDA_PHASE), cubes, heads)


@lru_cache(maxsize=None)
@torch.inference_mode(False)
def _device_schedule(device, direction, cubes, cp, rank, replay, heads=0):
    # The queue depends only on the phase layout. Keep one immutable allocation
    # per layout for the life of this worker process, including across streams.
    cfg = build_schedule(direction, cubes, cp, rank, replay, heads=heads)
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
def reserved_buffers(device):
    """Reserve ABI operands for phase-only graphs, which never signal local events or trace."""
    return (torch.empty(MIN_EVENT_CAPACITY, device=device, dtype=torch.int32),
            torch.empty(16, device=device, dtype=torch.int32))


def launch_buffers(device, direction, cp=1, rank=0, replay=False):
    """Use indexed tensor devices so that a cache entry never follows a device switch."""
    if not 0 <= rank < cp:
        raise ValueError("Invalid KDA topology")
    if device.type == "meta":
        return torch.empty(0, device=device, dtype=torch.uint8), reserved_buffers(device)[0]
    cubes = device_core_limit(device, "cube_core_num")
    schedule = schedule_for_layout(device, direction, cubes, cp, rank, replay)
    return schedule, reserved_buffers(device)[0]


def schedule_for_layout(device, direction, cubes, cp, rank, replay, *, heads=0):
    if device.index is None:
        raise ValueError("An indexed NPU device is required for the KDA schedule cache")
    if heads in (32, 96) and cp == 16 and cubes == 24 and direction in ("forward", "gates"):
        return _device_schedule(device, direction, cubes, cp, min(rank, 2) if replay else 0, replay, heads)
    # All shape and peer information remains in the operator tiling. Only
    # CP1, scan, forward-confirm and recompute differ in their queue layout.
    if direction not in ("forward", "gates") or cp == 1:
        return _device_schedule(device, direction, cubes, 1, 0, False)
    if not replay or rank == 0:
        return _device_schedule(device, direction, cubes, 2, 0, False)
    return _device_schedule(device, direction, cubes, 3, min(rank, 2), True)


@lru_cache(maxsize=1)
def replay_enabled():
    """Read once per process before the first PrefixSum plan or tiling lookup."""
    flag = os.environ.get("HYPER_MEGA_KDA_PREFIX_REPLAY", "")
    if flag not in ("", "0", "1"):
        raise ValueError("HYPER_MEGA_KDA_PREFIX_REPLAY must be 0 or 1")
    return flag == "1"

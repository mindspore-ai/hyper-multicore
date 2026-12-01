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
"""Precision-independent transfer ownership and backend selection for expert DAGs."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.worker_queues import EXPLICIT_QUEUE_LAYOUT
from hyper_multicore.tasks.alltoall import set_transfer_engine

TRANSPORT_TASKS = (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)


@lru_cache(maxsize=2)
def require_queue_backend(minimum_layout: int = EXPLICIT_QUEUE_LAYOUT) -> None:
    """Require the native runtime ABI needed to interpret explicit worker queues."""
    # Resolve the selected framework adapter only when the queue ABI is needed.
    # pylint: disable-next=import-outside-toplevel
    import torch
    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.torch.ops import _load_native
    _load_native()
    version = torch.ops.hyper_multicore.worker_queue_layout_version()
    if version < minimum_layout:
        raise RuntimeError(
            f"Worker queue layout {minimum_layout} requires a matching rebuilt native payload (found {version})"
        )


def requested_transport() -> str | None:
    """Read an explicit override or defer to the active SHMEM engine."""
    engine = os.environ.get("HYPER_MULTICORE_SHMEM_DATA_ENGINE")
    if engine is None:
        return None
    if engine not in ("mte", "mte_udma"):
        raise ValueError("SHMEM data engine must be mte or mte_udma")
    return "udma" if engine == "mte_udma" else "mte"


def _transport_worker(
    task: Any, spec: Any, peer_owners: dict[int, int], self_workers: list[int], read_lanes: int,
) -> int:
    """Assign one transport task to its owning odd AIV worker."""
    width = task.task_split_num // spec.ep_size
    tiles = task.task_split_num // spec.num_experts
    if width == 0 or tiles == 0:
        raise ValueError("Invalid MoE transport partition")
    peer, local_slot = divmod(task.task_index, width)
    expert, tile = divmod(local_slot, tiles)
    if peer == spec.rank_id:
        return self_workers[(expert + tile) % len(self_workers)]
    if read_lanes > 1 and spec.transport_engine == "mte" and task.task_type == TaskType.TASK_SHMEM_GET_MEM:
        stripe = (expert + tile) % read_lanes
        position = (peer - spec.rank_id) % spec.ep_size + stripe * spec.ep_size
        return 2 * position + 1
    return peer_owners[peer]


def transport_queues(cfg: Any, spec: Any, task_ids: Any) -> list[list[int]]:
    """Preserve RATR order on each QP0 owner and distribute independent copies.

    This is a MoE planning policy, not a SHMEM hardware requirement. Different
    peers remain independent; all posts and quiet calls for one UDMA peer share
    one odd AIV owner. MTE Pull can parallelize disjoint reads of a remote source.
    """
    lanes = spec.num_cube_cores
    vectors = [[] for _ in range(2 * lanes)]
    peer_owners = {peer: 2 * (((peer - spec.rank_id) % spec.ep_size) % lanes) + 1
                   for peer in range(spec.ep_size) if peer != spec.rank_id}
    idle = [worker for worker in range(1, 2 * lanes, 2) if worker not in peer_owners.values()]
    self_workers = idle or list(range(1, 2 * lanes, 2))
    read_lanes = max(1, lanes // spec.ep_size)
    for tid in task_ids:
        task = cfg.all_tasks[tid]
        if task.task_type == TaskType.TASK_TERMINATE:
            vectors[1].append(tid)
            continue
        if task.task_type not in TRANSPORT_TASKS:
            raise ValueError("Transport queue contains a math task")
        worker = _transport_worker(task, spec, peer_owners, self_workers, read_lanes)
        set_transfer_engine(task, spec.transport_engine)
        # Preserve the previously effective runtime wait, without borrowing the engine bit.
        task.dependency_poll_interval_us = 1 if spec.transport_engine == 'udma' else 0
        vectors[worker].append(tid)
    validate_transport_owners(cfg, spec, vectors)
    return vectors


def validate_transport_owners(cfg: Any, spec: Any, vectors: list[list[int]]) -> None:
    """Qualify all tasks, including empty fragments, against physical QP ownership."""
    owners = {}
    for worker, queue in enumerate(vectors):
        for tid in queue:
            task = cfg.all_tasks[tid]
            if task.task_type not in TRANSPORT_TASKS:
                continue
            if task.task_type == TaskType.TASK_SHMEM_GET_MEM and spec.transport_engine == "mte":
                continue
            peer = task.task_index // (task.task_split_num // spec.ep_size)
            if peer == spec.rank_id:
                continue
            if owners.setdefault(peer, worker) != worker:
                raise ValueError(f"Multiple AIV owners of peer {peer}/QP0")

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
from hyper_multicore.tasks.alltoall import set_transfer_engine

TRANSPORT_TASKS = (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)
DATA_ENGINES = {"mte": "mte", "mte_udma": "udma", "mte_roce": "roce"}


@lru_cache(maxsize=1)
def require_queue_backend() -> None:
    """Require the native runtime ABI needed to interpret explicit worker queues."""
    # Resolve the selected framework adapter only when the UDMA queue is used.
    # pylint: disable-next=import-outside-toplevel
    import torch
    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.torch.ops import _load_native
    _load_native()
    if torch.ops.hyper_multicore.worker_queue_layout_version() != 2:
        raise RuntimeError("Explicit worker queues require a matching rebuilt native payload")


@lru_cache(maxsize=1)
def require_roce_backend() -> None:
    """Check that the native worker understands the RoCE completion protocol."""
    require_queue_backend()
    import torch  # pylint: disable=import-outside-toplevel
    version = getattr(torch.ops.hyper_multicore, "mega_moe_roce_version", None)
    if version is None or version() != 1:
        raise RuntimeError("MegaMoE mte_roce requires a matching rebuilt native payload")


def requested_transport() -> str | None:
    """Read an explicit override or defer to the active SHMEM engine."""
    engine = os.environ.get("HYPER_MULTICORE_SHMEM_DATA_ENGINE")
    if engine is None:
        return None
    if engine not in DATA_ENGINES:
        raise ValueError("SHMEM data engine must be mte, mte_udma or mte_roce")
    return DATA_ENGINES[engine]


def _transport_worker(
    task: Any, spec: Any, peer_owners: dict[int, int], direct_workers: dict[int, list[int]], read_lanes: int,
) -> int:
    """Assign one transport task to its owning odd AIV worker."""
    width = task.task_split_num // spec.ep_size
    tiles = task.task_split_num // spec.num_experts
    if width == 0 or tiles == 0:
        raise ValueError("Invalid MoE transport partition")
    peer, local_slot = divmod(task.task_index, width)
    expert, tile = divmod(local_slot, tiles)
    if peer in direct_workers:
        workers = direct_workers[peer]
        return workers[(expert + tile) % len(workers)]
    if read_lanes > 1 and spec.transport_engine == "mte" and task.task_type == TaskType.TASK_SHMEM_GET_MEM:
        stripe = (expert + tile) % read_lanes
        position = (peer - spec.rank_id) % spec.ep_size + stripe * spec.ep_size
        return 2 * position + 1
    return peer_owners[peer]


def transport_queues(cfg: Any, spec: Any, task_ids: Any) -> list[list[int]]:
    """Preserve RATR order on each QP0 owner and distribute independent copies.

    Each UDMA or RoCE peer keeps one odd AIV owner for posts and quiet.
    In mixed groups, directly mapped peers can stripe disjoint copies across
    the remaining AIVs. MTE Pull can also parallelize independent reads.
    """
    lanes = spec.num_cube_cores
    vectors = [[] for _ in range(2 * lanes)]
    direct = (spec.rank_id,)
    if spec.transport_engine == "roce" and lanes >= spec.ep_size:
        direct += spec.mte_peers
    peer_owners = {peer: 2 * (((peer - spec.rank_id) % spec.ep_size) % lanes) + 1
                   for peer in range(spec.ep_size) if peer not in direct}
    idle = [worker for worker in range(1, 2 * lanes, 2) if worker not in peer_owners.values()]
    available = idle or list(range(1, 2 * lanes, 2))
    direct_workers = {peer: available[i::len(direct)] for i, peer in enumerate(direct)}
    read_lanes = max(1, lanes // spec.ep_size)
    for tid in task_ids:
        task = cfg.all_tasks[tid]
        if task.task_type == TaskType.TASK_TERMINATE:
            vectors[1].append(tid)
            continue
        if task.task_type not in TRANSPORT_TASKS:
            raise ValueError("Transport queue contains a math task")
        worker = _transport_worker(task, spec, peer_owners, direct_workers, read_lanes)
        # The RoCE worker selects MTE or RoCE for the peer at execution time.
        set_transfer_engine(task, "mte" if spec.transport_engine == "roce" else spec.transport_engine)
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
            if peer == spec.rank_id or (spec.transport_engine == "roce" and peer in spec.mte_peers):
                continue
            if owners.setdefault(peer, worker) != worker:
                raise ValueError(f"Multiple AIV owners of peer {peer}/QP0")

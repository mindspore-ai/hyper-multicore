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

from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache

from hyper_multicore.scheduler import EXPLICIT_QUEUE_LAYOUT, RuntimeConfigC, TaskDescC, TaskType
from hyper_multicore.shmem.runtime import PeerWorkers, validate_channel_owners
from hyper_multicore.shmem.runtime import requested_transport, runtime_transport
from hyper_multicore.tasks.alltoall import ShmemTransferEngine, ShmemTransferOptions, set_transfer_engine
from .spec import MegaMoeSpec

_PAIR_MASK = ShmemTransferOptions.PAIR_LEADER | ShmemTransferOptions.PAIR_FOLLOWER
_DUAL_UDMA = ShmemTransferEngine.UDMA | ShmemTransferOptions.DUAL_QP
# The separate replica wire reuses ordinary transfer bits for packed row metadata.
REPLICA_STRIPED_PUT = 1 << 7
RESERVE_REPLICA_QPS = 1 << 9

TRANSPORT_TASKS = (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)


@lru_cache(maxsize=2)
def require_queue_backend(minimum_layout: int = EXPLICIT_QUEUE_LAYOUT) -> None:
    """Require the native runtime ABI needed to interpret explicit worker queues."""
    # Resolve the selected framework adapter only when the queue ABI is needed.
    # pylint: disable-next=import-outside-toplevel
    import torch
    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.runtime import load_native as _load_native
    _load_native()
    version = torch.ops.hyper_multicore.worker_queue_layout_version()
    if version < minimum_layout:
        raise RuntimeError(
            f"Worker queue layout {minimum_layout} requires a matching rebuilt native payload (found {version})"
        )


def can_reserve_indexed_dispatch() -> bool:
    """Before binding, unknown runtime capabilities require the larger reservation."""
    return (runtime_transport().engine or requested_transport()) != "mte"


def _validate_indexed_transport(use_indices, spec):
    if not use_indices and spec.fuse_token_permute and spec.route_mode == "bounded_device":
        raise ValueError("Bounded indexed Dispatch requires the UDMA runtime")
    if spec.reduction_cores and not use_indices:
        raise ValueError("expert_order_fp32 requires the UDMA runtime")
    if not use_indices and "mxfp8" in (spec.forward_dispatch_dtype, spec.backward_dispatch_dtype):
        raise ValueError("MXFP8 Dispatch requires the UDMA runtime")


def bind_runtime_transport(spec: MegaMoeSpec, *, dual_qp: bool | None, paired_put: bool | None) -> MegaMoeSpec:
    """Resolve the transport and its dependent features from the acquired Runtime."""
    engine, qps = runtime_transport(spec.transport_engine)
    use_indices = engine == "udma"
    _validate_indexed_transport(use_indices, spec)
    # Keep four exclusive helper queues after the ordinary token queues.
    minimum = 6 if spec.device_replica_planner and spec.fuse_token_permute else 2
    dual = (spec.architecture == 3510 and qps >= minimum) if dual_qp is None else dual_qp
    if dual and qps < minimum:
        raise ValueError("Dual-QP transport requires a SHMEM runtime with both UDMA queues")
    if engine == "udma":
        require_queue_backend()
    return replace(spec,
        transport_engine=engine,
        fuse_token_permute=use_indices and spec.fuse_token_permute,
        fuse_token_unpermute=use_indices and spec.fuse_token_unpermute,
        udma_dual_qp=dual,
        pair_peer_puts=dual if paired_put is None else paired_put,
    )


def _transport_worker(
    task: TaskDescC, spec: MegaMoeSpec, workers: PeerWorkers,
) -> int:
    """Assign one transport task to its owning odd AIV worker."""
    width = task.task_split_num // spec.ep_size
    tiles = task.task_split_num // spec.num_experts
    if width == 0 or tiles == 0:
        raise ValueError("Invalid MoE transport partition")
    peer, local_slot = divmod(task.task_index, width)
    expert, tile = divmod(local_slot, tiles)
    independent = spec.transport_engine == "mte" and task.task_type == TaskType.TASK_SHMEM_GET_MEM
    return workers.worker(peer, expert + tile, independent_read=independent)



def _validate_transport_spec(spec: MegaMoeSpec) -> None:
    if spec.pair_peer_puts and not spec.udma_dual_qp:
        raise ValueError('pair_peer_puts requires udma_dual_qp')
    if spec.udma_dual_qp and (spec.architecture != 3510 or spec.transport_engine != 'udma'):
        raise ValueError('Dual-QP expert transport requires UDMA on NPU_ARCH=3510')


def _configure_transport_task(task: TaskDescC, spec: MegaMoeSpec) -> None:
    set_transfer_engine(task, spec.transport_engine)
    if spec.udma_dual_qp:
        task.extra_value_1 |= ShmemTransferOptions.DUAL_QP
    # Preserve the effective runtime wait, without borrowing the engine bit.
    task.dependency_poll_interval_us = 1 if spec.transport_engine == 'udma' else 0


def _transport_pool(spec, reserved):
    """Reserve odd lanes for the return protocol before assigning transport owners."""
    # Indexed Dispatch iterates this rank-relative ownership during its one-time prefetch.
    pool = [w for w in range(1, 2 * spec.num_cube_cores, 2) if w not in reserved]
    if reserved and (not pool or pool[0] != 1 or spec.transport_engine != 'udma' or spec.dispatch_mode != 'push'):
        raise ValueError("Return workers require UDMA Push and a separate termination queue")
    return tuple(pool)


def _local_stripe_worker(task, spec, pool, idle):
    """Assign one piece of a refined self copy, including an appended guest band."""
    stripes = task.task_split_num // spec.num_experts
    slot, part = divmod(task.task_index, stripes)
    if slot // spec.local_experts != spec.rank_id:
        raise ValueError("Only local Push copies may use a striped transfer grid")
    home = task.inputs[3].base_ptr_offset < spec.num_experts
    local = slot % spec.local_experts if home else spec.local_experts
    # When the idle set is too small (e.g. one lane at EP32),
    # interleave self transfers on the odd lanes in the same phase.
    available = idle if len(idle) >= stripes else pool
    return available[(local * stripes + part) % len(available)]


def transport_queues(cfg: RuntimeConfigC, spec: MegaMoeSpec, task_ids: list[int], *,
                     reserved: tuple[int, ...] = (), local_stripes: bool = False,
                     replica_wire: bool = False) -> list[list[int]]:
    """Preserve RATR order on each peer/QP owner and distribute independent self copies.

    This is a MoE planning policy, not a SHMEM hardware requirement. Different
    peers remain independent; all posts and quiet calls for one UDMA peer share
    one odd AIV owner. MTE Pull can parallelize disjoint reads of a remote source.
    """
    _validate_transport_spec(spec)
    lanes = spec.num_cube_cores
    vectors = [[] for _ in range(2 * lanes)]
    pool = _transport_pool(spec, reserved)
    workers = PeerWorkers(spec.rank_id, spec.ep_size, pool)
    for tid in task_ids:
        task = cfg.all_tasks[tid]
        if task.task_type == TaskType.TASK_TERMINATE:
            vectors[1].append(tid)
            continue
        if task.task_type not in TRANSPORT_TASKS:
            raise ValueError("Transport queue contains a math task")
        worker = _transport_worker(task, spec, workers)
        if local_stripes and task.task_split_num > spec.num_experts:
            worker = _local_stripe_worker(task, spec, pool, workers.local_workers)
        _configure_transport_task(task, spec)
        vectors[worker].append(tid)
    if spec.pair_peer_puts:
        pair_peer_puts(cfg, spec, vectors)
        validate_peer_pairs(cfg, spec, vectors)
    validate_transport_owners(cfg, spec, vectors, replica_wire=replica_wire)
    return vectors


def validate_transport_owners(cfg: RuntimeConfigC, spec: MegaMoeSpec, vectors: list[list[int]], *,
                              replica_wire: bool = False) -> None:
    """Qualify all tasks, including empty fragments, against physical QP ownership."""
    validate_channel_owners(_channel_assignments(cfg, spec, vectors, replica_wire=replica_wire))


def _channel_assignments(
    cfg: RuntimeConfigC, spec: MegaMoeSpec, vectors: list[list[int]], *, replica_wire: bool = False,
) -> Iterator[tuple[int, int, int]]:
    """MTE writes retain one ordered lane. Dual transfers own both physical queues."""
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
            yield peer, 0, worker
            if replica_wire:
                if task.task_type != TaskType.TASK_SHMEM_GET_MEM and task.extra_value_1 & REPLICA_STRIPED_PUT:
                    yield peer, 5 if task.extra_value_1 & RESERVE_REPLICA_QPS else 1, worker
            elif task.extra_value_1 & ShmemTransferOptions.DUAL_QP:
                yield peer, 1, worker


def _pair_key(task, ep):
    """Readiness and current operand roots shared by two peer-specific routes."""
    width = task.task_split_num // ep
    roots = tuple((p.input_position, p.data_type, p.tensor_type, p.dynamic_shape,
                   tuple(p.dim), p.base_ptr_offset if index == 1 else 0)
                  for index, p in enumerate(task.inputs[:4]))
    return (task.task_split_num, task.task_split_value, task.task_index % width,
            task.dependent_event, task.trigger_event, roots, bytes(task.outputs[0]))


def pair_peer_puts(cfg: RuntimeConfigC, spec: MegaMoeSpec, vectors: list[list[int]]) -> None:
    """Pair token PUTs already ordered on the same physical peer/QP owner.

    Both payloads complete in the leader. The follower keeps its original
    position and publishes its own original credit, including empty fragments.
    Scalar payloads and runtime-row partitions retain ordinary dual-QP transfer.
    """
    for queue in vectors:
        pending = {}
        for tid in queue:
            task = cfg.all_tasks[tid]
            if (task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL or task.extra_value_1 != _DUAL_UDMA
                    or task.num_inputs != 4 or task.num_outputs != 1):
                continue
            peer = task.task_index // (task.task_split_num // spec.ep_size)
            if peer == spec.rank_id:
                continue
            fragments = task.task_split_num // spec.num_experts
            if any(task.inputs[index].base_ptr_offset != task.task_index // fragments for index in (0, 2, 3)):
                raise ValueError('Paired PUT requires ordinary peer/expert route descriptors')
            key = _pair_key(task, spec.ep_size)
            if key not in pending:
                pending[key] = tid
                continue
            leader = cfg.all_tasks[pending.pop(key)]
            if leader.task_index // (leader.task_split_num // spec.ep_size) == peer:
                raise ValueError('Paired PUT targets must be distinct peers')
            leader.extra_value_1 |= ShmemTransferOptions.PAIR_LEADER
            task.extra_value_1 |= ShmemTransferOptions.PAIR_FOLLOWER
            leader.extra_value_0, task.extra_value_0 = task.task_index, leader.task_index


def validate_peer_pairs(cfg: RuntimeConfigC, spec: MegaMoeSpec, vectors: list[list[int]]) -> None:
    """Prove reciprocal roles, equal readiness, and leader-before-follower FIFO."""
    for queue in vectors:
        tasks = {(_pair_key(cfg.all_tasks[tid], spec.ep_size), cfg.all_tasks[tid].task_index):
                 (index, cfg.all_tasks[tid])
                 for index, tid in enumerate(queue)
                 if cfg.all_tasks[tid].task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL}
        for position, task in tasks.values():
            role = task.extra_value_1 & _PAIR_MASK
            if not role:
                continue
            key = (_pair_key(task, spec.ep_size), task.extra_value_0)
            if key not in tasks:
                raise ValueError('Paired PUT partner has another owner')
            other_position, partner = tasks[key]
            if (partner.extra_value_0 != task.task_index or (partner.extra_value_1 & _PAIR_MASK) != (_PAIR_MASK ^ role)
                    or _pair_key(task, spec.ep_size) != _pair_key(partner, spec.ep_size)
                    or (role == ShmemTransferOptions.PAIR_LEADER) != (position < other_position)):
                raise ValueError('Invalid paired PUT dependency or FIFO ordering')

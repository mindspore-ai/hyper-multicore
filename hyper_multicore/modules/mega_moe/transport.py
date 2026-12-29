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
from dataclasses import replace
from functools import lru_cache
from typing import Any

from hyper_multicore import shmem
from hyper_multicore.scheduler.config import RuntimeConfigC, TaskDescC, TaskType
from hyper_multicore.scheduler.worker_queues import EXPLICIT_QUEUE_LAYOUT
from hyper_multicore.tasks.alltoall import ShmemTransferEngine, ShmemTransferOptions, set_transfer_engine
from .capabilities import indexed_features
from .spec import MegaMoeSpec, is_indexed_bf16

_PAIR_MASK = ShmemTransferOptions.PAIR_LEADER | ShmemTransferOptions.PAIR_FOLLOWER
_DUAL_UDMA = ShmemTransferEngine.UDMA | ShmemTransferOptions.DUAL_QP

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


def can_reserve_indexed_dispatch() -> bool:
    """Size a prospective workspace before acquiring its SHMEM Runtime."""
    config = shmem.debug_state()["config"]
    if config is None:
        return requested_transport() != "mte"
    return config["data_engine"] == "mte_udma"


def _runtime_transport(engine: str | None) -> tuple[str | None, int]:
    """Return the bound data engine and queue count after acquiring SHMEM."""
    config = None if engine == "mte" else shmem.debug_state()["config"]
    if config is not None:
        active_engine = "udma" if config["data_engine"] == "mte_udma" else "mte"
        if engine == "udma" and active_engine != "udma":
            raise ValueError("UDMA tasks require SHMEM initialized with mte_udma")
        engine = active_engine
    qps = config["udma_qp_count"] if engine == "udma" and config is not None else 0
    return engine, qps


def uses_mte_indexing(spec: MegaMoeSpec) -> bool:
    """The MTE row provider accepts dense 910C inputs with direct peer access."""
    if spec.transport_engine != "mte" or not is_indexed_bf16(spec):
        return False
    features = indexed_features(spec.architecture, spec.transport_engine, spec.precision)
    return bool(features and features.mapped)


def _use_indexed_transport(spec: MegaMoeSpec) -> bool:
    """Validate routing and payload requirements against the acquired transport."""
    engine = spec.transport_engine
    use_indices = engine == "udma" or uses_mte_indexing(spec)
    if is_indexed_bf16(spec) and not use_indices:
        raise ValueError("indexed_bf16 requires MTE on 910C or UDMA on Ascend950")
    if not use_indices and spec.fuse_token_permute and spec.route_mode == "bounded_device":
        raise ValueError("Bounded indexed Dispatch requires the UDMA runtime")
    if spec.reduction_cores and not use_indices:
        raise ValueError("expert_order_fp32 requires the UDMA runtime")
    if engine != "udma" and "mxfp8" in (spec.forward_dispatch_dtype, spec.backward_dispatch_dtype):
        raise ValueError("MXFP8 Dispatch requires the UDMA runtime")
    return use_indices


def without_indexed_rows(spec: MegaMoeSpec) -> MegaMoeSpec:
    """Only exact, unplaced MXFP8 with dense transfers can switch row providers."""
    if not spec.fuse_token_permute:
        return spec
    if (spec.precision != "mxfp8" or spec.route_mode != "exact" or spec.device_replica_planner
            or spec.fuse_route_metadata or spec.reduction_cores or spec.shared_single_axis
            or "mxfp8" in (spec.forward_dispatch_dtype, spec.backward_dispatch_dtype, spec.input_replay_dtype)
            or (spec.compute_split is not None and spec.dispatch_mode == "push")):
        raise ValueError("Selected MegaMoE worker requires indexed Dispatch")
    return replace(spec, fuse_token_permute=False, fuse_token_unpermute=False)


def bind_runtime_transport(spec: MegaMoeSpec, *, dual_qp: bool | None, paired_put: bool | None) -> MegaMoeSpec:
    """Resolve the transport and its dependent features from the acquired Runtime."""
    engine, qps = _runtime_transport(spec.transport_engine)
    bound = replace(spec, transport_engine=engine)
    if not _use_indexed_transport(bound):
        bound = without_indexed_rows(bound)
    # Keep four exclusive helper queues after the ordinary token queues.
    minimum = 6 if spec.device_replica_planner and spec.fuse_token_permute else 2
    dual = (spec.architecture == 3510 and qps >= minimum) if dual_qp is None else dual_qp
    if dual and qps < minimum:
        raise ValueError("Dual-QP transport requires a SHMEM runtime with both UDMA queues")
    if engine == "udma":
        require_queue_backend()
    return replace(bound,
        udma_dual_qp=dual,
        pair_peer_puts=dual if paired_put is None else paired_put,
    )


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


def _transport_owners(spec, reserved):
    """Return the eligible lanes, remote owners and lanes free for self copies."""
    # Indexed Dispatch iterates this rank-relative ownership during its one-time prefetch.
    pool = [w for w in range(1, 2 * spec.num_cube_cores, 2) if w not in reserved]
    if reserved and (not pool or pool[0] != 1 or spec.transport_engine != 'udma' or spec.dispatch_mode != 'push'):
        raise ValueError("Return workers require UDMA Push and a separate termination queue")
    peer_owners = {peer: pool[((peer - spec.rank_id) % spec.ep_size) % len(pool)]
                   for peer in range(spec.ep_size) if peer != spec.rank_id}
    idle = [worker for worker in pool if worker not in peer_owners.values()]
    return pool, peer_owners, idle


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
                     reserved: tuple[int, ...] = (), local_stripes: bool = False) -> list[list[int]]:
    """Preserve RATR order on each peer/QP owner and distribute independent self copies.

    This is a MoE planning policy, not a SHMEM hardware requirement. Different
    peers remain independent; all posts and quiet calls for one UDMA peer share
    one odd AIV owner. MTE Pull can parallelize disjoint reads of a remote source.
    """
    _validate_transport_spec(spec)
    lanes = spec.num_cube_cores
    vectors = [[] for _ in range(2 * lanes)]
    pool, peer_owners, idle = _transport_owners(spec, reserved)
    self_workers = idle or pool
    read_lanes = max(1, lanes // spec.ep_size)
    for tid in task_ids:
        task = cfg.all_tasks[tid]
        if task.task_type == TaskType.TASK_TERMINATE:
            vectors[1].append(tid)
            continue
        if task.task_type not in TRANSPORT_TASKS:
            raise ValueError("Transport queue contains a math task")
        worker = _transport_worker(task, spec, peer_owners, self_workers, read_lanes)
        if local_stripes and task.task_split_num > spec.num_experts:
            worker = _local_stripe_worker(task, spec, pool, idle)
        _configure_transport_task(task, spec)
        vectors[worker].append(tid)
    if spec.pair_peer_puts:
        pair_peer_puts(cfg, spec, vectors)
        validate_peer_pairs(cfg, spec, vectors)
    validate_transport_owners(cfg, spec, vectors)
    return vectors


def validate_transport_owners(cfg: RuntimeConfigC, spec: MegaMoeSpec, vectors: list[list[int]]) -> None:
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
                raise ValueError(f"Multiple AIV owners of peer {peer}/QP")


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


# QP0 carries tokens, QP1..4 belong to gradient and weight helpers.
REPLICA_STRIPE = (1 << 7) | (1 << 9)
_SECOND_TOKEN_QUEUE = 5


def require_scaled_arch(spec: MegaMoeSpec) -> None:
    """Validate packed operands even when indexing is off."""
    if spec.architecture != 3510:
        raise ValueError("MXFP8 experts require NPU_ARCH=3510")


def require_wave_transport(spec: MegaMoeSpec) -> None:
    """Wave rows require a native indexed provider."""
    if spec.transport_engine != 'udma' and not uses_mte_indexing(spec):
        raise ValueError('token_wave requires UDMA or mapped indexed BF16')


def require_packed_replica(spec: MegaMoeSpec) -> None:
    """The separate packed layout has a dedicated transfer protocol."""
    if (spec.architecture != 3510 or spec.transport_engine != 'udma'
            or not spec.device_replica_planner or (spec.route_mode != "exact" and spec.max_receive_rows is None)
            or spec.partial_weight_grad_dtype != 'float32'):
        raise ValueError("MX replicas require Ascend950 UDMA with FP32 TN outputs")


def replay_transfer_flags(dispatch_flags: int) -> int:
    """Replay inherits only its Dispatch task's data-plane selection."""
    return dispatch_flags & _DUAL_UDMA


def replica_striping(spec: MegaMoeSpec) -> bool:
    """Inspect queue availability only after acquiring the UDMA runtime."""
    return (spec.transport_engine == 'udma'
            and shmem.debug_state()['config']['udma_qp_count'] > _SECOND_TOKEN_QUEUE)


def record_striping(cfg: RuntimeConfigC) -> None:
    """Expose the actual second queue of a striped replica transfer."""
    cfg.schedule_info.update(mx_put='stripe', mx_second_qp=_SECOND_TOKEN_QUEUE)


def transport_schedule(spec: MegaMoeSpec, *, single: bool = False) -> str:
    """Describe the transport actually bound to this graph."""
    if spec.transport_engine == 'mte':
        return f'{spec.schedule_policy}/MTE'
    return f'{spec.schedule_policy}/QP{2 if spec.udma_dual_qp and not single else 1}'

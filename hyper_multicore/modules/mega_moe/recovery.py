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
"""Recover a frozen MXFP8 Root without changing its execution or allocation owners."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from hyper_multicore import _automatic
from hyper_multicore.modules.module import _RESOURCE_MANAGER
from hyper_multicore.shmem import _lifecycle

from .backends.mxfp8.backend import Resources
from .heap_manager import _RestartAgreement, _RestartBinding, active_heap
from .hot_replica.mx_gradient import MXGradientPool


def _validate_owners(heap, groups):
    """Check that the frozen bindings account for every idle symmetric owner."""
    owners = set()
    for group in groups:
        resource = group.resources
        if (not isinstance(resource, Resources) or resource.heap_manager is not heap
                or not resource.spec.device_replica_planner):
            raise RuntimeError("Recovery requires MXFP8 MegaMoE with device replica placement on a single Root")
        owners.add(id(resource.workspace))
        if resource.placement.pool is not None:
            owners.add(id(resource.placement.pool))
    if owners != {id(owner) for owner in heap.workspaces}:
        raise RuntimeError("Recovery cannot account for all symmetric owners")
    for owner in heap.workspaces:
        if owner.in_use:
            raise RuntimeError("Recovery requires stopped submissions")
        if isinstance(owner, MXGradientPool):
            if owner.closed or owner.graphs or owner.prefetch.leased:
                raise RuntimeError("Cannot recover a closed or busy replica bank")
        elif owner.closing:
            raise RuntimeError("Cannot recover a closing workspace")


@dataclass(frozen=True)
class _PendingRecovery:
    """Keep the original physical workspace order and cross-rank agreement until rebind."""

    recovery_id: int
    snapshot: _lifecycle._RetiredHeap
    bindings: tuple[_RestartBinding, ...]
    signature: tuple
    agreement: _RestartAgreement


def _groups(heap):
    groups = _RESOURCE_MANAGER.recovery_groups()
    _validate_owners(heap, groups)
    return groups


def _signature(groups):
    return tuple((group.binding_id, group.resources.lifecycle_signature()) for group in groups)


def _reset_protocol(heap, config):
    with torch.no_grad():
        for owner in heap.workspaces:
            if isinstance(owner, MXGradientPool):
                owner.reset_protocol(config)
            else:
                owner.reset_protocol()


@contextmanager
def _recovering(recovery_id: int):
    """Fence off all normal submissions and cleanup after a failed transition."""
    _automatic.suspend_for_recovery()
    heap = None
    try:
        heap = active_heap()
        with heap.access(recovery=True):
            if isinstance(recovery_id, bool) or not isinstance(recovery_id, int) or recovery_id < 0:
                raise ValueError("recovery_id must be a nonnegative integer")
            yield heap
    except BaseException:
        if heap is not None:
            heap.state = "failed"
        _automatic.mark_process_terminating()
        raise


def retire_root(recovery_id: int) -> None:
    """Retire a whole local Root without waiting for a peer or the old device streams."""
    with _recovering(recovery_id) as heap:
        if heap.pending_recovery is not None:
            if heap.pending_recovery.recovery_id == recovery_id:
                return
            raise RuntimeError("A different recovery is still pending")
        if heap.last_recovery_id is not None and recovery_id <= heap.last_recovery_id:
            raise ValueError("Local abort requires a new recovery_id")
        groups = _groups(heap)
        signature = _signature(groups)
        snapshot, bindings, agreement = heap.retire(recovery_id)
        for group in groups:
            group.resources.reset_execution()
        heap.pending_recovery = _PendingRecovery(recovery_id, snapshot, bindings, signature, agreement)


def rebuild_root(recovery_id: int) -> None:
    """Rebind existing layers to a freshly bootstrapped heap in the frozen order."""
    with _recovering(recovery_id) as heap:
        pending = heap.pending_recovery
        if pending is None or pending.recovery_id != recovery_id:
            raise RuntimeError("Reinitialize requires a matching local abort")

        def restore(result: _lifecycle._RestartResult, config: dict) -> None:
            """Publish replacements only to the execution groups frozen at local abort."""
            if _signature(_groups(heap)) != pending.signature:
                raise RuntimeError("MegaMoE bindings changed during recovery")
            heap.rebind(result, pending.bindings)
            _reset_protocol(heap, config)

        _lifecycle._reinitialize(  # pylint: disable=protected-access
            pending.snapshot, recovery_id, (pending.signature, pending.agreement), restore,
        )
        heap.pending_recovery = None
        heap.last_recovery_id = recovery_id
        _automatic.resume_after_recovery()

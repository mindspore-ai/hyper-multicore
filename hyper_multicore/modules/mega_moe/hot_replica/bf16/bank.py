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
"""Managed HotReplica expert banks over HyperMulticore's private SHMEM heap.

The bank completion event includes native compute and gradient return. It is
independent of the native token workspace event, whose lease can end earlier.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import InitVar, dataclass, field
from enum import Enum
import weakref
from typing import Any

import torch

from ..pool import ReplicaPool
from ..placement import _LoweredPlacement
from .pipeline import ReplicaPipeline
from .weight_prefetch import prefetch_banks


@contextmanager
def _ordered_transfers(pool: Any, binding: ExpertWeightBinding | None = None):
    """Publish collective and copy-lane completion before another bank can submit."""
    with pool.access():
        previous, events = _ROOT_TRANSFER_EVENTS.get(pool.root, (None, ()))
        stream = torch.npu.current_stream(pool.device)
        if previous is not None and previous() is not pool:
            for event in events:
                stream.wait_event(event)
        try:
            yield
        finally:
            event = torch.npu.Event()
            event.record(stream)
            copies = () if binding is None else binding.transfers
            _ROOT_TRANSFER_EVENTS[pool.root] = (weakref.ref(pool), (event, *copies))


_ROOT_TRANSFER_EVENTS = weakref.WeakKeyDictionary()


class SharedExpertPool(ReplicaPool):
    """Bind optional projection signals and mapped BF16 weight transfers to the shared lease."""

    pool_kind = "hot_replica_expert_bank"

    def __init__(
        self, hidden: torch.Tensor, group: torch.distributed.ProcessGroup, local_experts: int,
        intermediate_size: int, blocks: int, layout: str, *, root: Any,
        access: Callable[[], AbstractContextManager], pipeline: bool = False,
    ) -> None:
        """Attach a BF16 pipeline when this bank serves overlapped transfers."""
        super().__init__(hidden, group, local_experts, intermediate_size, blocks, layout, root=root, access=access)
        if pipeline:
            self.pipeline = ReplicaPipeline(self)

    def _generic_banks(self):
        """Expose the original 2L geometry to the two-stage transfer kernels."""
        extent = 2 * self.local_experts
        if self.bank_experts == extent:
            return self.leased_banks
        return tuple(bank[:extent] for bank in self.leased_banks)

    def restore_snapshot(self, snapshot: tuple[tuple[torch.Tensor, ...], Any]) -> None:
        """Restore the saved guest prefix for a fused replay."""
        tails, ready = snapshot
        stream = torch.npu.current_stream(self.device)
        stream.wait_event(ready)
        for bank, tail in zip(self.leased_banks, tails):
            bank[:tail.shape[0]].copy_(tail)
            tail.record_stream(stream)

    def prefetch(
        self, weights: tuple[torch.Tensor, ...], copies: torch.Tensor, extra: int,
    ) -> tuple[torch.Tensor, ...]:
        """Publish current owner weights and fill borrowed slots on the lease stream."""
        if not self.in_use:
            raise RuntimeError("HotReplica prefetch requires an active bank lease")
        if self.pipeline is not None:
            self.pipeline.invalidate()
        with _ordered_transfers(self):
            prefetch_banks(weights, self._generic_banks(), copies, self.rank, self.blocks)
            self.statistics["remote_prefetches"] += int(bool(extra))
        self.generation += 1
        self.statistics["prefetches"] += 1
        return tuple(bank[:self.local_experts + extra] for bank in self.leased_banks)


class ReplicaExecutionMode(Enum):
    """The weight and dW protocol selected before an invocation launches."""

    STAGED = "staged"
    FP32_BAND = "fp32_band"
    BF16_BAND = "bf16_band"


@dataclass
class ExpertWeightBinding:
    """Per-call ownership; the autograd function saves current owner parameters."""

    pool: SharedExpertPool
    placement: _LoweredPlacement
    layout: str
    snapshot: Any = None
    mandatory: bool = False
    token: object = field(default_factory=object)
    transfers: tuple = ()
    gradient_storage: tuple = ()
    execution_mode: InitVar[ReplicaExecutionMode] = ReplicaExecutionMode.STAGED
    fused_slots: InitVar[int | None] = None
    device_role: torch.Tensor | None = None
    full_projection: bool = False
    ordered_reduction: bool = False

    def __post_init__(self, execution_mode, fused_slots):
        self._mode = execution_mode
        if self.device_role is not None:
            self.edges = (fused_slots, (), ())
        else:
            self.edges = self.pool.pipeline.plan(self.placement, fused_slots) if self.fused else None

    @property
    def mode(self) -> ReplicaExecutionMode:
        """Return the protocol fixed when this binding was created."""
        return self._mode

    @property
    def fused(self) -> bool:
        """Report whether this binding uses an in-kernel band protocol."""
        return self.mode is not ReplicaExecutionMode.STAGED

    @property
    def owns_returns(self) -> bool:
        """Reserve return workers when only the device knows the current role."""
        return self.fused and (self.device_role is not None or bool(self.edges[2]))

    def acquire(
        self, weights: tuple[torch.Tensor, ...], *, backward: bool = False, fresh_cast: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Lease reusable banks and publish this graph's saved owner weights."""
        if backward and not self.fused:
            raise RuntimeError("HotReplica training requires a fused dW band protocol")
        self.pool.claim(self.layout)
        try:
            if self.fused:
                with _ordered_transfers(self.pool, self):
                    result = self.pool.pipeline.begin(weights, self, backward, fresh_cast=fresh_cast)
                stats = self.pool.statistics
                stats["fused_prefetches"] = stats.get("fused_prefetches", 0) + 1
                return result
            return self.pool.prefetch(weights, self.placement.copies, self.placement.borrowed_capacity)
        except BaseException:
            try:
                if self.fused:
                    self.pool.pipeline.resident = None
                    self.pool.pipeline.complete(self)
            finally:
                self.pool.release()
            raise

    def runtime(self, ordinary: torch.Tensor, gradients: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor | None:
        """Select split weights and optional in-kernel dW for this launch."""
        if not self.fused:
            return None
        return self.pool.pipeline.runtime(
            ordinary, self, gradients,
            bf16_partials=self.mode is ReplicaExecutionMode.BF16_BAND,
        )

    def save_snapshot(self, weights: tuple[torch.Tensor, ...]) -> None:
        """Retain borrowed weights for the reentrant checkpoint path."""
        used = self.placement.published_slots
        stop = self.placement.borrowed_capacity if used is None else used
        tails = tuple(weight[:stop].detach().clone() for weight in weights)
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(tails[0].device))
        self.snapshot = tails, ready

    def record_gradient_return(self) -> None:
        """Count the fused return already submitted by the backward kernel."""
        stats = self.pool.statistics
        stats["fused_gradient_returns"] = stats.get("fused_gradient_returns", 0) + 1

    def release(self) -> None:
        """Record completion after both expert compute and peer gradient reads."""
        if self.fused:
            self.pool.pipeline.complete(self)
        self.pool.release()

    def track_graph(self, ctx: Any) -> None:
        """Prevent resource cleanup while a backward graph can still execute."""
        self.pool.track_graph(ctx)

    def release_graph(self, ctx: Any) -> None:
        """Release only completed, non-retained graphs."""
        self.pool.release_graph(ctx)

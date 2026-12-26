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
import threading
import weakref
from typing import Any

import torch

from hyper_multicore import shmem
from hyper_multicore.shmem.runtime import collective as _collective
from hyper_multicore.shmem import runtime as comm

from hyper_multicore.modules.mega_moe.workspace import agree_symmetric_teardown

from ..placement import _LoweredPlacement
from .pipeline import ReplicaPipeline, projection_shapes
from .weight_prefetch import prefetch_banks


@dataclass
class _InterruptedTransfer:
    """A failed publication has no reliable event set. Keep the actual streams until drained."""

    stream: Any
    copies: Any
    events: tuple

    def drain(self) -> None:
        """An exception keeps all remaining ownership and blocks every bank on this root."""
        if self.copies is not None:
            self.copies.synchronize()
        for event in self.events:
            event.synchronize()
        self.stream.synchronize()


def _drain_interrupted(root):
    pending = _INTERRUPTED.get(root)
    if pending is not None:
        pending.drain()
        del _INTERRUPTED[root]


@contextmanager
def _ordered_transfers(pool: Any, binding: ExpertWeightBinding | None = None):
    """Publish collective and copy-lane completion before another bank can submit."""
    with pool.access():
        _drain_interrupted(pool.root)
        previous, events = _ROOT_TRANSFER_EVENTS.get(pool.root, (None, ()))
        stream = torch.npu.current_stream(pool.device)
        if previous is not None and previous() is not pool:
            for event in events:
                stream.wait_event(event)
        try:
            yield
            event = torch.npu.Event()
            event.record(stream)
        except BaseException:
            _INTERRUPTED[pool.root] = _InterruptedTransfer(
                stream, getattr(binding, "copy_batch", None), () if binding is None else binding.transfers)
            raise
        copies = () if binding is None else binding.transfers
        _ROOT_TRANSFER_EVENTS[pool.root] = (weakref.ref(pool), (event, *copies))


_ROOT_TRANSFER_EVENTS = weakref.WeakKeyDictionary()
_INTERRUPTED = weakref.WeakKeyDictionary()


class SharedExpertPool:
    """Lease expert storage under an active SHMEM lifecycle."""

    pool_kind = "hot_replica_expert_bank"

    def __init__(
        self, hidden: torch.Tensor, group: torch.distributed.ProcessGroup,
        local_experts: int, intermediate_size: int, blocks: int, layout: str, *,
        root: Any, access: Callable[[], AbstractContextManager], pipeline: bool = False,
    ) -> None:
        """Describe a bank that either EP backend can allocate and lease."""
        self.group = group
        self.rank, self.ranks = torch.distributed.get_rank(group), torch.distributed.get_world_size(group)
        self.local_experts = local_experts
        self.bank_experts = 2 * local_experts
        self.hidden, self.intermediate = hidden.shape[-1], intermediate_size
        self.blocks = blocks
        self.device, self.dtype = hidden.device, hidden.dtype
        self.root, self.access = root, access
        self.weights: tuple[torch.Tensor, ...] = ()
        self._alternate_banks = ()
        self.leased_banks = ()
        self.completion_event = None
        self.completion_stream = None
        self.used = False
        self.generation = 0
        self.in_use = False
        self.closed = False
        self._aborted = False
        self.lock = threading.RLock()
        self.graphs = weakref.WeakSet()
        self.statistics = {"prefetches": 0, "remote_prefetches": 0}
        self.capacity_floor = local_experts
        self.expert_weight_layout = layout
        self.pipeline = ReplicaPipeline(self) if pipeline else None

    @property
    def allocation_bytes(self) -> int:
        """Report the aligned combined bank and optional peer-event requirement."""
        weights = 3 * self.bank_experts * self.hidden * self.intermediate * self.dtype.itemsize + 1024
        signal_bytes = 0 if self.pipeline is None else 4 * self.pipeline.signal_words + 512
        return weights + signal_bytes

    def allocate(self) -> None:
        """Allocate after the caller has acquired the runtime and reserved capacity."""
        _collective.collective_call(self._allocate, stage="HotReplica bank construction", group=self.group)

    def _allocate(self) -> None:
        """Allocate persistent symmetric weight banks outside inference mode."""
        allocated = []
        # Persistent buffers must remain writable after an inference-only first call.
        with torch.inference_mode(False), torch.no_grad():
            try:
                for shape in self._bank_shapes():
                    allocated.append(shmem.empty(shape, dtype=self.dtype, alignment=512))
            finally:
                self.weights = tuple(allocated)
            if self.completion_event is None:
                self.completion_event = torch.npu.Event()
            if self.pipeline is not None:
                self.pipeline.allocate()
                self._record_ready_stream()

    def _record_ready_stream(self) -> None:
        """Order first cross-stream claim after non-blocking pipeline bind."""
        stream = torch.npu.current_stream(self.device)
        if self.completion_event is None:
            self.completion_event = torch.npu.Event()
        self.completion_event.record(stream)
        self.completion_stream = stream
        self.used = True

    def _free(self) -> None:
        self._alternate_banks = ()
        if self.pipeline is not None:
            self.pipeline.free()
        # A later collective free can fail. Retire each successful allocation
        # immediately so a retry does not free the same SHMEM storage twice.
        while self.weights:
            shmem.free(self.weights[0])
            self.weights = self.weights[1:]
        self.completion_stream = None

    def _bank_shapes(self, layout=None):
        return tuple(
            (self.bank_experts, *shape)
            for shape in projection_shapes(self.hidden, self.intermediate, layout or self.expert_weight_layout)
        )

    def _allocations(self, dtype):
        specs = tuple((shape, dtype) for shape in self._bank_shapes())
        if self.pipeline is None:
            return self.weights, specs
        return (*self.weights, self.pipeline.storage), (*specs, ((self.pipeline.signal_words,), torch.int32))

    def describe_restart_allocations(
        self,
        spec: Any,
        dtype: torch.dtype,
        receive_capacity: int,
    ) -> tuple[Any, ...]:
        """Participate in HyperMulticore's atomic allocation replacement, without rebuilding runtime."""
        del spec, receive_capacity
        tensors, specs = self._allocations(dtype)
        return tuple(
            comm.AllocationReplacement(
                tensor, comm.AllocationSpec(shape, tensor_dtype, 512)
            )
            for tensor, (shape, tensor_dtype) in zip(tensors, specs)
        )

    def validate_restart_allocations(
        self,
        spec: Any,
        dtype: torch.dtype,
        current_capacity: int,
        replacements: tuple[Any, ...],
    ) -> bool:
        """Keep bank leases independent of the token workspace's native completion."""
        del spec, current_capacity
        if self.in_use:
            raise RuntimeError("Active HotReplica bank prevents heap growth")
        tensors, specs = self._allocations(dtype)
        if len(replacements) != len(tensors):
            raise RuntimeError("HotReplica bank restart allocation mapping changed")
        for tensor, replacement, (shape, tensor_dtype) in zip(tensors, replacements, specs):
            if replacement.current is not tensor or tuple(tensor.shape) != shape or tensor.dtype != tensor_dtype:
                raise RuntimeError("HotReplica bank restart mapping does not match committed storage")
        return bool(self.weights)

    def validate_restarted_allocations(
        self,
        spec: Any,
        dtype: torch.dtype,
        receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Validate every replacement before the HeapManager commits any owner."""
        del spec, receive_capacity
        _, specs = self._allocations(dtype)
        if len(tensors) != len(specs):
            raise RuntimeError("HotReplica bank restart returned incomplete storage")
        if any(
            tuple(tensor.shape) != shape or tensor.dtype != tensor_dtype
            for tensor, (shape, tensor_dtype) in zip(tensors, specs)
        ):
            raise RuntimeError("HotReplica bank restart returned an incompatible allocation")

    def bind_restarted_allocations(
        self,
        spec: Any,
        dtype: torch.dtype,
        device: Any,
        receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """Bind new bank tensors after HMC replaces the symmetric heap."""
        del spec, dtype, device, receive_capacity
        self._alternate_banks = ()
        count = len(self._bank_shapes())
        self.weights = tensors[:count]
        self.generation += 1
        if self.pipeline is not None:
            self.pipeline.bind(tensors[count])
            self._record_ready_stream()
        else:
            # The heap transaction retired the previous bank. Retain its completion
            # event as a conservative first-use dependency, but forget its stream.
            self.completion_stream = None

    def claim(self, layout: str) -> None:
        """Order bank reuse after compute and all peer gradient reads."""
        with self.access(), self.lock:
            self._recover_publication()
            if self.closed or self.in_use:
                raise RuntimeError("HotReplica expert banks require serial, open execution")
            stream = torch.npu.current_stream(self.device)
            # FIFO already orders prior readers on this exact device stream.
            # Cross-stream reuse still waits on the last recorded completion.
            if self.used and (
                self.completion_stream is None
                or stream.device != self.completion_stream.device
                or stream != self.completion_stream
            ):
                stream.wait_event(self.completion_event)
            if layout == self.expert_weight_layout:
                self.leased_banks = self.weights
            else:
                # Both layouts transfer equal-length contiguous expert records.
                # The lease orders their reuse across streams and autograd graphs.
                if not self._alternate_banks:
                    with torch.inference_mode(False), torch.no_grad():
                        self._alternate_banks = tuple(
                            bank.view(shape) for bank, shape in zip(self.weights, self._bank_shapes(layout))
                        )
                self.leased_banks = self._alternate_banks
            self.in_use = True

    def abort_publication(self) -> None:
        """Quarantine a failed lease until the issuing streams have actually completed."""
        with self.access(), self.lock:
            self._aborted = True
            self._recover_publication()

    def _recover_publication(self) -> None:
        if self._aborted:
            self.release()

    def release(self) -> None:
        """Record the complete weight/gradient lease on the current stream."""
        with self.access(), self.lock:
            if not self.in_use:
                raise RuntimeError("HotReplica expert banks released without a lease")
            if self._aborted:
                _drain_interrupted(self.root)
            stream = torch.npu.current_stream(self.device)
            self.completion_event.record(stream)
            self.completion_stream = stream
            self.used = True
            self._aborted = False
            self.in_use = False
            self.leased_banks = ()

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

    def can_close(self) -> bool:
        """Reject cleanup while a call or retained backward needs the bank."""
        with self.access(), self.lock:
            self._recover_publication()
            return not self.in_use and not self.graphs

    def track_graph(self, ctx: Any) -> None:
        """Keep the bank's owner alive while its autograd graph can replay."""
        self.graphs.add(ctx)

    def release_graph(self, ctx: Any) -> None:
        """Retain explicit retained graphs and release completed graph ownership."""
        autograd = getattr(torch._C, "_autograd", None)  # pylint: disable=protected-access
        keep = getattr(autograd, "_get_current_graph_task_keep_graph", None)
        # The optional C++ callable is not visible to static inference.
        if callable(keep) and not keep():  # pylint: disable=not-callable
            self.graphs.discard(ctx)

    def _wait_for_close(self):
        self._recover_publication()
        if self.in_use or self.graphs:
            raise RuntimeError("Cannot close HotReplica banks while a call or graph owns them")
        if self.used:
            self.completion_event.synchronize()

    def close(self) -> None:
        """Converge local stream errors before peers enter the SHMEM barrier."""
        if self.closed:
            return
        with self.access():
            _collective.collective_call(self._wait_for_close, stage="HotReplica bank drain", group=self.group)
            allocated = (self.pipeline is not None and self.pipeline.storage is not None,
                         *(index < len(self.weights) for index in range(len(self._bank_shapes()))))
            agree_symmetric_teardown(self.group, allocated, owner="HotReplica bank")
            shmem.host_barrier()
            self._free()
            self.closed = True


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
    copy_batch: Any = field(default=None, init=False)
    gradient_storage: tuple = ()
    execution_mode: InitVar[ReplicaExecutionMode] = ReplicaExecutionMode.STAGED
    fused_slots: InitVar[int | None] = None

    def __post_init__(self, execution_mode, fused_slots):
        self._mode = execution_mode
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
        """Report whether this rank merges remote partial gradients."""
        return self.fused and bool(self.edges[2])

    def acquire(
        self, weights: tuple[torch.Tensor, ...], *, backward: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Lease reusable banks and publish this graph's saved owner weights."""
        if backward and not self.fused:
            raise RuntimeError("HotReplica training requires a fused dW band protocol")
        self.pool.claim(self.layout)
        try:
            if self.fused:
                with _ordered_transfers(self.pool, self):
                    result = self.pool.pipeline.begin(weights, self, backward)
                stats = self.pool.statistics
                stats["fused_prefetches"] = stats.get("fused_prefetches", 0) + 1
                return result
            return self.pool.prefetch(weights, self.placement.copies, self.placement.borrowed_capacity)
        except BaseException as error:
            if self.fused:
                self.pool.pipeline.resident = None
            try:
                self.pool.abort_publication()
            except BaseException as cleanup:
                raise error from cleanup
            finally:
                self.copy_batch = None
                self.transfers = ()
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

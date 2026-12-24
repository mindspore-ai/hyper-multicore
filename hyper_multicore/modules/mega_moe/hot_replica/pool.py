# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Symmetric storage for expert weights, gradient return and completion signals."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
import threading
from typing import Any
import weakref

import torch

from hyper_multicore import _collective, shmem
from hyper_multicore.shmem import _lifecycle
from ..heap_manager import _WorkspaceLayout
from ..workspace import agree_symmetric_teardown


_SHARED_BANKS = weakref.WeakKeyDictionary()


def _allocate_bank(parent, pool, hidden, tokens, received, preferred_receive, signature_tail):
    """Grow the workspace and bank as one collective transaction, including rollback."""
    spec, manager = parent.spec, parent.heap_manager
    reservation = {
        "kind": pool.pool_kind, "layout": spec.expert_weight_layout, "local_experts": spec.local_experts,
    }
    signature = (
        pool.pool_kind, spec.local_experts, spec.hidden_size, spec.intermediate_size,
        str(hidden.dtype), spec.expert_weight_layout, spec.num_cube_cores,
    )
    signature += signature_tail
    layout = _WorkspaceLayout(pool.allocation_bytes, signature, spec.local_experts)
    added = manager.reserve(
        ((reservation, layout),), allow_resize=True,
        workspace_growth=(parent.workspace, tokens, received), preferred_receive=preferred_receive,
    )
    try:
        manager.bind(pool, spec, reservation)
    except Exception:
        manager.rollback_reservations(added, None)
        raise
    try:
        pool.allocate()
    except Exception:
        manager.close_workspace(pool)
        manager.rollback_reservations(added, None)
        raise


def acquire_bank(
    hidden: torch.Tensor, owner: Any, *, tokens: int, received: int, create: Callable[[], ReplicaPool],
    key_tail: tuple[Any, ...], signature_tail: tuple[Any, ...], preferred_receive: int | None = None,
) -> ReplicaPool:
    """Share compatible allocations only within a common symmetric heap epoch."""
    parent = owner.parent
    spec, manager = parent.spec, parent.heap_manager
    owner_id = id(owner) if owner.dedicated_bank else None
    key = (spec.ep_group, spec.local_experts, spec.hidden_size, spec.intermediate_size, hidden.dtype, owner_id,
           spec.num_cube_cores, *key_tail)
    with manager.access():
        banks = _SHARED_BANKS.setdefault(manager, weakref.WeakValueDictionary())
        pool = banks.get(key)
        if pool is None or pool.closed:
            pool = create()
            _allocate_bank(parent, pool, hidden, tokens, received, preferred_receive, signature_tail)
            banks[key] = pool
            pool.owners = set()
        pool.owners.add(owner)
        return pool


def release_bank(owner: Any) -> None:
    """Close a bank when its last placement owner has been released."""
    pool = owner.pool
    if pool is not None:
        manager = owner.parent.heap_manager
        with manager.access():
            if len(pool.owners) == 1 and owner in pool.owners and not pool.closed:
                manager.close_workspace(pool)
            pool.owners.discard(owner)
            owner.pool = None


def projection_shapes(hidden: int, intermediate: int, layout: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the physical matrix shapes of W13 and W2."""
    if layout == "EOI":
        return (2 * intermediate, hidden), (hidden, intermediate)
    return (hidden, 2 * intermediate), (intermediate, hidden)


class ReplicaPool:
    """Lease expert storage under an active SHMEM lifecycle."""

    pool_kind: str

    def __init__(
        self, hidden: torch.Tensor, group: torch.distributed.ProcessGroup,
        local_experts: int, intermediate_size: int, blocks: int, layout: str, *,
        root: Any, access: Callable[[], AbstractContextManager],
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
        self.lock = threading.RLock()
        self.graphs = weakref.WeakSet()
        self.statistics = {"prefetches": 0, "remote_prefetches": 0}
        self.capacity_floor = local_experts
        self.expert_weight_layout = layout
        self.pipeline = None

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
            _lifecycle._AllocationReplacement(  # pylint: disable=protected-access
                tensor, _lifecycle._AllocationSpec(shape, tensor_dtype, 512)  # pylint: disable=protected-access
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

    def release(self) -> None:
        """Record the complete weight/gradient lease on the current stream."""
        with self.access(), self.lock:
            if not self.in_use:
                raise RuntimeError("HotReplica expert banks released without a lease")
            stream = torch.npu.current_stream(self.device)
            self.completion_event.record(stream)
            self.completion_stream = stream
            self.used = True
            self.in_use = False
            self.leased_banks = ()

    def can_close(self) -> bool:
        """Reject cleanup while a call or retained backward needs the bank."""
        with self.lock:
            return not self.in_use and not self.graphs

    def track_graph(self, ctx: Any) -> None:
        """Keep the bank's owner alive while its autograd graph can replay."""
        with self.lock:
            if self.closed:
                raise RuntimeError("Cannot retain a closed HotReplica bank")
            self.graphs.add(ctx)

    def release_graph(self, ctx: Any) -> None:
        """Retain explicit retained graphs and release completed graph ownership."""
        autograd = getattr(torch._C, "_autograd", None)  # pylint: disable=protected-access
        keep = getattr(autograd, "_get_current_graph_task_keep_graph", None)
        # The optional C++ callable is not visible to static inference.
        if callable(keep) and not keep():  # pylint: disable=not-callable
            with self.lock:
                self.graphs.discard(ctx)

    def _wait_for_close(self):
        if self.in_use or self.graphs:
            raise RuntimeError("Cannot close HotReplica banks while a call or graph owns them")
        if self.used:
            self.completion_event.synchronize()

    def close(self) -> None:
        """Converge local stream errors before peers enter the SHMEM barrier."""
        with self.access(), self.lock:
            if self.closed:
                return
            _collective.collective_call(self._wait_for_close, stage="HotReplica bank drain", group=self.group)
            allocated = (self.pipeline is not None and self.pipeline.storage is not None,
                         *(index < len(self.weights) for index in range(len(self._bank_shapes()))))
            agree_symmetric_teardown(self.group, allocated, owner="HotReplica bank")
            shmem.host_barrier()
            self._free()
            self.closed = True

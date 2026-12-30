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
"""Describe ordered FP32 replica return from complete MX TN producers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from contextlib import contextmanager
import struct
from typing import TYPE_CHECKING, Iterator

import torch

from hyper_multicore import shmem
from hyper_multicore.torch import ops as multicore_ops

from .pool import ReplicaPool
from .mx_prefetch import MXDeviceWeightPrefetch, MX_WEIGHT_HELPERS, upload_mx_command

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from typing import Any

    from ..indexed.backend import _DeviceRuntime
    from .placement import _LoweredPlacement


GRADIENT_HELPERS = MX_WEIGHT_HELPERS
GRADIENT_TEAMS = 4
MAPPED_GRADIENT_TEAMS = 6
_GROUPED_RETURN = 17
_REPLICA_QP_COUNTS = (2, 4, 5, 8, 16, 32)


def replica_qp_count(config: dict) -> int:
    """Reserve QP0 for tokens and at least one dedicated replica queue per peer."""
    if config["data_engine"] != "mte_udma" or config["udma_qp_count"] not in _REPLICA_QP_COUNTS:
        raise ValueError("MXFP8 HotReplica requires mte_udma and 2, 4, 5, 8, 16 or 32 UDMA QPs")
    return config["udma_qp_count"]


@dataclass(frozen=True)
class MXGradientStorage:
    """Addresses for one projection, including symmetric inbox and signal regions."""

    owner: int
    guest: int
    ready: int
    ack: int
    done: int
    staging: int
    chunk_elements: int

    def addresses_for(self, elements: int, *, mapped: bool = False) -> tuple[int, ...]:
        """Validate the FP32 transfer geometry before packing its addresses."""
        addresses = (self.owner, self.guest, self.ready, self.ack, self.done)
        if mapped:
            if self.staging or self.chunk_elements:
                raise ValueError("Mapped gradient return requires no staging")
        else:
            if not 0 < self.chunk_elements <= (1 << 19) or self.chunk_elements % (8 * GRADIENT_TEAMS):
                raise ValueError("MX gradient return requires aligned FP32 chunks")
            addresses += (self.staging,)
        if elements <= 0 or elements % 8:
            raise ValueError("MX gradient return requires aligned FP32 chunks")
        if any(address <= 0 or address % 32 for address in addresses):
            raise ValueError("MX gradient return requires aligned, non-null buffer addresses")
        if any(address % 64 for address in addresses[2:]):
            raise ValueError("MX gradient flags and staging require cache-line alignment")
        return addresses


def _gradient_queues(qp_count, indexed, ranks):
    """Map four logical stripes per peer to the lanes owning the physical queues."""
    if qp_count not in _REPLICA_QP_COUNTS:
        raise ValueError(f"Unsupported MX gradient return QP count: {qp_count}")
    start = 2 if indexed and qp_count > 5 else 1
    lanes = min(qp_count - start, GRADIENT_HELPERS)
    return tuple(start + part % lanes for part in range(GRADIENT_HELPERS)) * ranks


def pack_mx_gradient_return(
    placement: _LoweredPlacement, rank: int, home: int, events: Sequence[int], elements: int,
    storage: MXGradientStorage, epoch: int, qp_count: int | None, *, indexed: bool = False,
) -> bytes:
    """Build the ordered return record using the actual runtime's complete TN fences."""
    slots = placement.borrowed_capacity
    ranks = placement.copies.shape[0]
    if not 0 <= rank < ranks or home <= 0 or slots <= 0 or len(events) != home + slots:
        raise ValueError("MX gradient return geometry does not match its TN producers")
    if not 0 < epoch < (1 << 31) or any(event <= 0 for event in events):
        raise ValueError("MX gradient return requires a fresh epoch and positive producer events")
    mapped = indexed and qp_count is None
    qps = () if mapped else _gradient_queues(qp_count, indexed, ranks)
    addresses = storage.addresses_for(elements, mapped=mapped)
    copies = placement.copies
    if copies.dtype != torch.int32 or copies.shape != (ranks, slots) or not copies.is_contiguous():
        raise ValueError("MX device gradient return requires the dense INT32 copy table")
    values = [_GROUPED_RETURN, rank, slots, epoch, elements,
              *addresses[:5], copies.data_ptr(), MAPPED_GRADIENT_TEAMS if mapped else GRADIENT_TEAMS,
              storage.staging, storage.chunk_elements, GRADIENT_HELPERS, 16 + len(events), *events, *qps]
    return struct.pack(f"<{len(values)}Q", *values)


def pack_mx_backward_returns(down: bytes, up: bytes) -> bytes:
    """Describe independent W2/W13 ready banks with one ACK for both projections."""
    return struct.pack("<3Q", 3, 3, 3 + len(down) // 8) + down + up


class MXGradientPool(ReplicaPool):
    """Own the MX weight prefetch and the symmetric FP32 return storage."""

    pool_kind = "hot_replica_mx_gradients"
    bf16 = False
    mapped = False
    chunk_elements = 1 << 19
    cache_generation = None

    def __init__(
        self, hidden: torch.Tensor, group: torch.distributed.ProcessGroup, local_experts: int,
        intermediate_size: int, blocks: int, layout: str, *, root: Any,
        access: Callable[[], AbstractContextManager], guest_slots: int, bf16: bool = False, mapped: bool = False,
    ) -> None:
        """Describe the gradient inbox and weight banks for the selected replica transport."""
        super().__init__(hidden, group, local_experts, intermediate_size, blocks, layout, root=root, access=access)
        self.guest_slots = guest_slots
        self.bf16 = bf16
        self.mapped = mapped
        self.prefetch = None
        self.statistics['gradient_returns'] = 0
        self._guests = None
        self._packet = None

    def _allocate(self):
        super()._allocate()
        self.prefetch = MXDeviceWeightPrefetch(self)

    def _wait_for_close(self):
        super()._wait_for_close()
        if self.prefetch is not None:
            self.prefetch.wait_for_release()

    def _reset_views(self):
        self._guests = None
        self._packet = None
        if self.prefetch is not None:
            self.prefetch.reset_views()

    def _free(self):
        self._reset_views()
        super()._free()
        self.prefetch = None

    @property
    def allocation_bytes(self) -> int:
        """Reserve the guest FP32 inbox, flags and UDMA scratch together."""
        elements = sum(math.prod(shape) for shape in self._bank_shapes())
        return elements * self.dtype.itemsize + 1024

    def bind_restarted_allocations(
        self, spec: Any, dtype: torch.dtype, device: Any, receive_capacity: int,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        """A restored heap must initialize its completion flags before use."""
        self._reset_views()
        super().bind_restarted_allocations(spec, dtype, device, receive_capacity, tensors)
        self.cache_generation = None

    @property
    def flag_words(self) -> int:
        """Return one cache line of 32-bit flags per peer and physical guest slot."""
        return self.ranks * self.guest_slots * 16

    @property
    def _completion_words(self):
        """One cache line per reader, shared between projections."""
        teams = MAPPED_GRADIENT_TEAMS if self.mapped else GRADIENT_TEAMS
        return GRADIENT_HELPERS * teams * 16

    def _bank_shapes(self, layout=None):
        # BF16 allocations are viewed as FP32 only after the symmetric commit.
        flags = (3 * self.flag_words + self._completion_words) * 2
        scratch = 0 if self.mapped else GRADIENT_HELPERS * 2 * self.chunk_elements * 2
        guests = tuple((2 * self.guest_slots, *shape[1:]) for shape in super()._bank_shapes(layout))
        weight_bytes = (2 * MX_WEIGHT_HELPERS + self.ranks) * self.guest_slots * 64
        for rows, cols in ((self.hidden, 2 * self.intermediate), (self.intermediate, self.hidden)):
            scales = 2 * max((rows + 63) // 64 * cols, (cols + 63) // 64 * rows)
            fields = (2 * rows * cols,) if self.bf16 else (rows * cols, scales)
            weight_bytes += sum((size * self.guest_slots + 63) // 64 * 64
                                for size in fields)
        return *guests, (flags + scratch,), (weight_bytes // self.dtype.itemsize,)

    def _gradient_views(self, owners, slots):
        signature = slots, tuple(x.shape for x in owners)
        if self._guests is None or self._guests[0] != signature:
            with torch.inference_mode(False), torch.no_grad():
                views = tuple(bank.view(torch.float32).view(self.guest_slots, *owner.shape[1:])[:slots]
                              for bank, owner in zip(self.leased_banks, owners))
            self._guests = signature, views
            self._packet = None
        return self._guests[1]

    @contextmanager
    def native_return(
        self, placement: _LoweredPlacement, runtime: _DeviceRuntime, owners: tuple[torch.Tensor, torch.Tensor],
        weight_command: bytes | None, *, device_groups: torch.Tensor,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Lease FP32 destinations through the final per-projection peer ACKs."""
        host = runtime.host
        slots = placement.borrowed_capacity
        home = self.local_experts
        if slots > self.guest_slots or len(host.gradient_ready_events) != 2:
            raise ValueError("MX gradient graph does not fit the reserved symmetric inbox")
        self.claim(self.expert_weight_layout)
        try:
            auxiliary = self.leased_banks[2]
            if self.cache_generation is None:
                state = shmem.debug_state()['config']
                if self.mapped:
                    if state['data_engine'] != 'mte' or not runtime.spec.indexed_home_experts:
                        raise ValueError("Mapped gradient return requires the indexed MTE runtime")
                    self._qp_count = None
                else:
                    self._qp_count = replica_qp_count(state)
                flags_words = 3 * self.flag_words + self._completion_words
                auxiliary.view(torch.int32)[:flags_words].zero_()
                shmem.host_barrier()
                self.cache_generation = 0
            epoch = self.cache_generation + 1
            if epoch + 1 >= 1 << 31:
                raise RuntimeError("MX gradient return epochs exhausted")
            self.cache_generation = epoch + 1
            guests = self._gradient_views(owners, slots)
            if runtime.spec.indexed_home_experts:
                events = host.gradient_ready_events
                if self._packet is None or self._packet[0] != events:
                    self._packet = events, self._new_packet(placement, runtime, owners, guests, epoch, weight_command)
                target, weights, returns = self._packet[1]
                target.record_stream(torch.npu.current_stream(self.device))
                multicore_ops.stage_mx_replica(target, placement.copies, self.prefetch.epoch, self.rank,
                                               epoch, (*owners, *guests), device_groups)
            else:
                multicore_ops.zero_empty_replica_gradients(
                    *guests, device_groups[home - 1:], placement.copies[self.rank])
                _, weights, returns = self._new_packet(placement, runtime, owners, guests, epoch, weight_command)
            yield weights, guests[1], guests[0], returns
            self.statistics['gradient_returns'] += 1
        finally:
            self.release()

    def _new_packet(self, placement, runtime, owners, guests, epoch, weight_command):
        """A bank generation fixes the guest buffers and signal locations."""
        home = self.local_experts
        host = runtime.host
        auxiliary = self.leased_banks[2]
        auxiliary = auxiliary.view(torch.int32)
        ready = auxiliary.data_ptr()
        flag_bytes = self.flag_words * auxiliary.element_size()
        ack = ready + 2 * flag_bytes
        done = ack + flag_bytes
        scratch = 0 if self.mapped else done + self._completion_words * auxiliary.element_size()
        records = []
        for index, projection in enumerate((1, 0)):
            owner, guest = owners[projection], guests[projection]
            storage = MXGradientStorage(owner.data_ptr(), guest.data_ptr(), ready + index * flag_bytes, ack, done,
                                        scratch, 0 if self.mapped else self.chunk_elements)
            records.append(pack_mx_gradient_return(
                placement, self.rank, home, host.gradient_ready_events[index], owner.numel() // owner.shape[0], storage,
                epoch + index, self._qp_count, indexed=bool(runtime.spec.indexed_home_experts)))
        if weight_command is None:
            weight_command = self.prefetch.weight_template(placement.copies, placement.borrowed_capacity, backward=True)
        packet = weight_command + pack_mx_backward_returns(records[0], records[1])
        with torch.inference_mode(False):
            target = upload_mx_command(packet, self.device)
            split = len(weight_command)
            return target, target[:split], target[split:]

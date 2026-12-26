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
"""Lease phase-current MX guest weight buffers during projection prefetch."""
from __future__ import annotations

from typing import Any, Iterator, TYPE_CHECKING
from contextlib import contextmanager
import struct

import torch
from hyper_multicore import shmem
from hyper_multicore.torch import ops as multicore_ops

if TYPE_CHECKING:
    from ..backends.mxfp8.weights import MXFP8PhysicalWeight
    from .placement import _LoweredPlacement


MX_WEIGHT_HELPERS = 4


def upload_mx_command(packet: bytes, device: torch.device) -> torch.Tensor:
    """Fill a pinned allocation directly and let the copy stream own its lifetime."""
    pinned = torch.device(device).type == "npu"
    host = torch.empty(len(packet), device="cpu", dtype=torch.uint8, pin_memory=pinned)
    memoryview(host.numpy())[:] = packet
    return host.to(device, non_blocking=pinned)


def _device_weight_descriptor(epoch, ready, projection_bytes, home, slots, copies, *, backward):
    """Use batched UDMA on mapped peers for both projections."""
    return struct.pack("<8Q", epoch, ready, ready + projection_bytes, home, slots,
                       copies, ready + 2 * projection_bytes, 3 if backward else 2)


def _validate_prefetch_inputs(weights, fields, pool, placement):
    """Check the selected expert weights against the prefetch pool."""
    originals = tuple(getattr(weight, field) for weight in weights for field in fields)
    if any(tensor is None or not tensor.is_contiguous() or tensor.shape[0] != pool.local_experts
           for tensor in originals):
        raise ValueError("MX device prefetch requires current contiguous weight axes")
    slots = placement.borrowed_capacity
    copies = placement.copies
    if (not 0 < slots <= pool.guest_slots or copies.shape != (pool.ranks, slots)
            or copies.dtype != torch.int32 or not copies.is_contiguous()):
        raise ValueError("MX device prefetch requires a dense INT32 copy table within the guest extent")
    return originals, slots, copies


class MXDeviceWeightPrefetch:
    """Describe phase-current weights for the fused MTE helpers."""

    def __init__(self, pool: Any) -> None:
        """Bind the weight pool and initialize stream ownership."""
        self.pool = pool
        self.epoch = 0
        self.generation = -1
        self.consumed = torch.npu.Event()
        self.used = False
        self._pending_stream = None
        self._last_stream = None
        self._views = {}
        self._packet = None
        self.leased = False

    @property
    def flags_bytes(self) -> int:
        """Return the storage required by prefetch completion flags."""
        pool = self.pool
        return (2 * MX_WEIGHT_HELPERS + pool.ranks) * pool.guest_slots * 64

    def _drain_pending_stream(self):
        """A failed record leaves no usable event. Retain the stream until it drains."""
        if self._pending_stream is not None:
            self._pending_stream.synchronize()
            self._pending_stream = None

    def _finish_lease(self, stream):
        """Retain the stream if recording the completion event fails."""
        try:
            self.consumed.record(stream)
        except BaseException:
            self._pending_stream = stream
            self.used = False
            raise
        else:
            self._last_stream = stream
            self.used = True
        finally:
            self.leased = False

    def wait_for_release(self) -> None:
        """Drain the last readers before freeing or replacing the symmetric bank."""
        if self.leased:
            raise RuntimeError("Cannot close MX device guest buffers during a weight lease")
        self._drain_pending_stream()
        if self.used:
            self.consumed.synchronize()

    def reset_views(self) -> None:
        """Retire view references when the symmetric bank is replaced or freed."""
        self._views.clear()
        self._packet = None
        self._last_stream = None

    def _weight_views(self, originals, slots, backward):
        """Cache only the current bank's physical axes for each phase."""
        pool = self.pool
        signature = slots, tuple((x.shape, x.dtype) for x in originals)
        cached = self._views.get(backward)
        if cached is not None and cached[0] == signature:
            return cached[1]
        with torch.inference_mode(False), torch.no_grad():
            storage = pool.weights[-1].view(torch.uint8)
            guests = []
            offset = self.flags_bytes
            for original in originals:
                size = original.numel() * original.element_size() // pool.local_experts * slots
                view = storage.narrow(0, offset, size).view(original.dtype)
                guests.append(view.view(slots, *original.shape[1:]))
                offset += (size + 63) // 64 * 64
        # Retain only bank aliases. Never retain FSDP parameter storage.
        self._views[backward] = signature, tuple(guests)
        return self._views[backward][1]

    def _command(self, copies, slots, stream, *, backward, indexed):
        """Retain forward storage only for indexed launches that patch both varying fields."""
        pool = self.pool
        if indexed and not backward and self._packet is not None and self._packet[0] == slots:
            return self._stage_forward(self._packet[1], stream, copies)
        if indexed and backward:
            # The return bank requests the template only when the packet changes.
            return None
        descriptor = self.weight_template(copies, slots, backward=backward)
        # Backward packs weight and gradient commands in one allocation.
        if backward:
            return descriptor
        if not indexed:
            return upload_mx_command(descriptor, pool.device)
        with torch.inference_mode(False):
            self._packet = slots, upload_mx_command(descriptor, pool.device)
        return self._stage_forward(self._packet[1], stream, copies)

    def weight_template(self, copies: torch.Tensor, slots: int, *, backward: bool) -> bytes:
        """Build both projection addresses for the current bank generation."""
        pool = self.pool
        ready = pool.weights[-1].data_ptr()
        projection_bytes = pool.guest_slots * MX_WEIGHT_HELPERS * 64
        return _device_weight_descriptor(self.epoch, ready, projection_bytes, pool.local_experts,
                                         slots, copies.data_ptr(), backward=backward)

    def _stage_forward(self, metadata, stream, copies):
        if self._last_stream != stream:
            metadata.record_stream(stream)
        multicore_ops.stage_mx_replica(metadata, copies, self.epoch, self.pool.rank)
        return metadata

    @contextmanager
    def lease(
        self, weights: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight], placement: _LoweredPlacement, *,
        backward: bool, indexed: bool = False,
    ) -> Iterator[tuple[tuple[torch.Tensor, ...], torch.Tensor | bytes | None]]:
        """Reserve guest buffers for the weight axes used by this launch."""
        pool = self.pool
        if self.leased:
            raise RuntimeError("MX device guest buffers already have an active lease")
        fields = ("row_data", "row_scale") if backward else ("col_data", "col_scale")
        originals, slots, copies = _validate_prefetch_inputs(weights, fields, pool, placement)
        if self.epoch == (1 << 31) - 1:
            raise RuntimeError("MX device projection readiness exhausted its epoch range")
        self._drain_pending_stream()
        stream = torch.npu.current_stream(pool.device)
        if self.used and self._last_stream != stream:
            stream.wait_event(self.consumed)
        if self.generation != pool.generation:
            self.reset_views()
            storage = pool.weights[-1].view(torch.uint8)
            storage[:self.flags_bytes].zero_()
            shmem.host_barrier()
            self.generation = pool.generation

        guests = self._weight_views(originals, slots, backward)
        self.epoch += 1
        self.leased = True
        try:
            metadata = self._command(copies, slots, stream, backward=backward, indexed=indexed)
            copies.record_stream(stream)
            yield guests, metadata
        except BaseException as primary:
            try:
                self._finish_lease(stream)
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        self._finish_lease(stream)

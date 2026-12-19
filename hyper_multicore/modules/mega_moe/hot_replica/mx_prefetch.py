# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lease phase-current MX guest weight buffers during projection prefetch."""
from contextlib import contextmanager
import struct

import torch
from hyper_multicore import shmem
from hyper_multicore.modules.mega_moe.route import _upload_route_tensor


MX_WEIGHT_HELPERS = 4


def _device_weight_descriptor(epoch, ready, projection_bytes, home, slots, copies, *, backward):
    """Use batched UDMA on mapped peers for both projections."""
    return struct.pack("<8Q", epoch, ready, ready + projection_bytes, home, slots,
                       copies, ready + 2 * projection_bytes, 3 if backward else 2)


class MXDeviceWeightPrefetch:
    """Describe phase-current weights for the fused MTE helpers."""

    def __init__(self, pool):
        self.pool = pool
        self.epoch = 0
        self.generation = -1
        self.consumed = torch.npu.Event()
        self.used = False
        self.leased = False

    @property
    def flags_bytes(self):
        pool = self.pool
        return (2 * MX_WEIGHT_HELPERS + pool.ranks) * pool.guest_slots * 64

    def wait_for_release(self):
        """Drain the last readers before freeing or replacing the symmetric bank."""
        if self.leased:
            raise RuntimeError("Cannot close MX device guest buffers during a weight lease")
        if self.used:
            self.consumed.synchronize()

    @contextmanager
    def lease(self, weights, placement, *, backward):
        """Reserve guest buffers for the weight axes used by this launch."""
        pool = self.pool
        if self.leased:
            raise RuntimeError("MX device guest buffers already have an active lease")
        fields = ("row_data", "row_scale") if backward else ("col_data", "col_scale")
        originals = tuple(getattr(weight, field) for weight in weights for field in fields)
        if any(tensor is None or not tensor.is_contiguous() or tensor.shape[0] != pool.local_experts
               for tensor in originals):
            raise ValueError("MX device prefetch requires current contiguous weight axes")
        slots = placement.borrowed_capacity
        copies = placement.copies
        if (not 0 < slots <= pool.guest_slots or copies.shape != (pool.ranks, slots)
                or copies.dtype != torch.int32 or not copies.is_contiguous()):
            raise ValueError("MX device prefetch requires a dense INT32 copy table within the guest extent")
        if self.epoch == (1 << 31) - 1:
            raise RuntimeError("MX device projection readiness exhausted its epoch range")
        stream = torch.npu.current_stream(pool.device)
        if self.used:
            stream.wait_event(self.consumed)
        storage = pool.weights[-1].view(torch.uint8)
        if self.generation != pool.generation:
            storage[:self.flags_bytes].zero_()
            shmem.host_barrier()
            self.generation = pool.generation

        guests = []
        offset = self.flags_bytes
        for original in originals:
            size = original.numel() * original.element_size() // pool.local_experts * slots
            view = storage.narrow(0, offset, size).view(original.dtype)
            guests.append(view.view(slots, *original.shape[1:]))
            offset += (size + 63) // 64 * 64
        self.epoch += 1
        ready = storage.data_ptr()
        projection_bytes = pool.guest_slots * MX_WEIGHT_HELPERS * 64
        descriptor = _device_weight_descriptor(self.epoch, ready, projection_bytes, pool.local_experts,
                                               slots, copies.data_ptr(), backward=backward)
        metadata = _upload_route_tensor(torch.frombuffer(bytearray(descriptor), dtype=torch.uint8), pool.device)
        copies.record_stream(stream)
        self.leased = True
        try:
            yield guests, metadata
        finally:
            self.consumed.record(stream)
            self.used, self.leased = True, False

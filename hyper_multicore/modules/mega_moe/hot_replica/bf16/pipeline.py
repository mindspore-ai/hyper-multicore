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
"""Projection readiness and full-K gradient return on the HotReplica bank lease."""

from __future__ import annotations

from math import gcd
import struct

from typing import Any

import torch

from hyper_multicore import shmem
from hyper_multicore.modules.mega_moe.route import _upload_route_tensor
from hyper_multicore.scheduler.config import RuntimeConfigC

from ..pool import projection_shapes
from .native import load_bridge

_LINE_WORDS = 16
_LAUNCH_MAGIC = 0x4D4F4F4E45505752
_LAUNCH_EXTENSION_VERSION = 2
_BAND_BYTES = 4 * 1024**2
_MAX_BANDS = 64
_MAX_EPOCH = (1 << 31) - 1


def _gradient_protocol(gradients, bf16_partials):
    """Encode the TN and owner storage types even for ranks with no outgoing edges."""
    dtype = gradients[0].dtype
    if dtype != gradients[1].dtype or dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Replica gradient projections must use the same BF16 or FP32 output type")
    if bf16_partials:
        if dtype != torch.bfloat16:
            raise ValueError("BF16 partial gradients require a BF16 owner output")
        return 3
    return 4 if dtype == torch.float32 else 2


def _target_band_rows(columns):
    return max(1, _BAND_BYTES // (columns * 4))


def _band_layout(shape):
    rows, columns = shape
    rows_per_band = max((rows + _MAX_BANDS - 1) // _MAX_BANDS, _target_band_rows(columns))
    if columns % 16:
        # The BF16 producer and peers share packed matrices. Keep band
        # boundaries on 32-byte blocks even with a non-aligned row stride.
        rows_per_block = 16 // gcd(columns, 16)
        rows_per_band = (rows_per_band + rows_per_block - 1) // rows_per_block * rows_per_block
    rows_per_band = min(rows, rows_per_band)
    return rows_per_band, (rows + rows_per_band - 1) // rows_per_band


def _words_tensor(words, device, padding=0):
    buffer = bytearray(b"\0" * padding + struct.pack(f"<{len(words)}Q", *words))
    return _upload_route_tensor(torch.frombuffer(buffer, dtype=torch.uint8), device)


class ReplicaPipeline:
    """Own persistent peer epochs and stream-ordered projections for one pool."""

    def __init__(self, pool: Any, *, shared_layouts: bool = False) -> None:
        """Initialize protocol state for one bank lease owner."""
        self.pool = pool
        self.shared_layouts = shared_layouts
        self.storage = None
        self.epoch = 0
        self.resident = None
        self.peer_bases = None

    @property
    def signal_words(self) -> int:
        """Return the same reserved extent on every member of a bank."""
        pool = self.pool
        layouts = ("EIO", "EOI") if self.shared_layouts else (pool.expert_weight_layout,)
        band_count = max(
            sum(_band_layout(shape)[1] for shape in projection_shapes(pool.hidden, pool.intermediate, layout))
            for layout in layouts)
        words = 3 * pool.ranks + 2 + band_count * pool.blocks
        return (words * pool.local_experts + 2 * pool.blocks) * _LINE_WORDS

    def invalidate(self) -> None:
        """Forget prepared weights after a generic bank write."""
        self.resident = None

    def allocate(self) -> None:
        """Clear peer words once after the symmetric allocation or a heap restart."""
        self.bind(shmem.empty((self.signal_words,), dtype=torch.int32, alignment=512))

    def bind(self, storage: torch.Tensor) -> None:
        """Start a fresh epoch sequence on the current symmetric allocation."""
        self.storage = storage
        self.peer_bases = None
        self.epoch = 0
        self.resident = None
        self.storage.zero_()
        shmem.barrier(blocking=False)

    def free(self) -> None:
        """Retire epochs before another heap can reuse their addresses."""
        if self.storage is not None:
            shmem.free(self.storage)
        self.storage = None
        self.epoch = 0
        self.resident = None
        self.peer_bases = None

    def begin(
        self, weights: tuple[torch.Tensor, ...], binding: Any, backward: bool, *, fresh_cast: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Publish projection epochs directly to their current guest consumers."""
        pool = self.pool
        self.epoch += 1
        if self.epoch > _MAX_EPOCH:
            raise RuntimeError("HotReplica replica epochs exhausted")
        # Projection weights and dW alias the generic bank.
        pool.generation += 1
        rank_lines = pool.ranks * pool.local_experts * _LINE_WORDS
        ready = self.storage[3 * rank_lines:3 * rank_lines + 2 * pool.local_experts * _LINE_WORDS]
        ready = ready.view(2, pool.local_experts, _LINE_WORDS)
        bank = pool.leased_banks
        publish = not backward or self.resident is not binding.token
        if publish:
            self.resident = None
            self._prepare_publication(weights, binding, record_weights=not fresh_cast)
            binding.weight_epoch = self.epoch
            self.resident = binding.token
        else:
            stats = pool.statistics
            stats["fused_backward_resident_hits"] = stats.get("fused_backward_resident_hits", 0) + 1
        binding.launch = (_LAUNCH_MAGIC, pool.local_experts, binding.weight_epoch,
                          *(entry.data_ptr() for entry in ready), *(w.data_ptr() for w in weights),
                          *(w.data_ptr() for w in bank))
        binding.publication = (
            binding.device_role.data_ptr() if publish else 0, self.peer_bases.data_ptr(),
            pool.hidden * pool.intermediate, self.storage[-2 * pool.blocks * _LINE_WORDS:].data_ptr(),
        )
        binding.gradient_epoch = self.epoch
        # GMM descriptors still use the padded expert count. Zero-row guests
        # have no weight reads or gradient producers.
        return tuple(w[:pool.local_experts + binding.placement.borrowed_capacity] for w in bank)

    def _prepare_publication(self, weights, binding, *, record_weights):
        """Use direct peer mappings for this heap and the current materialized weights."""
        pool = self.pool
        bridge = load_bridge()
        if self.peer_bases is None:
            bases = bridge.replica_bases(self.storage, *pool.leased_banks, pool.rank)
            self.peer_bases = _words_tensor(bases, pool.device).view(torch.int64)
        stream = torch.npu.current_stream(pool.device)
        self.peer_bases.record_stream(stream)
        binding.device_role.record_stream(stream)
        # External and unpacked weights can come from a different stream.
        # A new FP32-to-BF16 cast is already ordered on this launch stream.
        if record_weights:
            for weight in weights:
                weight.record_stream(stream)
        stats = pool.statistics
        stats["device_publications"] = stats.get("device_publications", 0) + 1

    def runtime(
        self, base: torch.Tensor, binding: Any, gradients: tuple[torch.Tensor, ...] | None = None,
        *, bf16_partials: bool = False,
    ) -> torch.Tensor:
        """Encode the current projection addresses after the ordinary queue table."""
        gradients_address = 0
        if gradients is not None:
            gradients_address = self._gradient_table(binding, gradients, bf16_partials=bf16_partials).data_ptr()
        words = (*binding.launch, gradients_address, *binding.publication)
        base = base.view(torch.uint8)
        padding = -base.numel() % 8
        offset = base.numel() + padding
        marker = offset | (_LAUNCH_EXTENSION_VERSION << 32)
        encoded = _words_tensor((marker, *words), self.pool.device, padding)
        header = RuntimeConfigC.extension_offset.offset
        return torch.cat((base[:header], encoded[padding:padding + 8], base[header + 8:],
                          encoded[:padding], encoded[padding + 8:]))

    def _projection_gradient_record(
        self, matrix: int, grad: torch.Tensor, binding: Any, layout: tuple[int, int],
        offsets: tuple[int, int], flags: tuple[int, int], rank_lines: int,
        local_flags: torch.Tensor, *, bf16_partials: bool,
    ) -> tuple[int, ...]:
        """Build one projection's gradient-band descriptor record."""
        pool = self.pool
        slots = binding.placement.borrowed_capacity
        rows, columns = grad.shape[1:]
        per_band, bands = layout
        element_size = torch.bfloat16.itemsize if bf16_partials else torch.float32.itemsize
        bank = pool.leased_banks
        guest_bytes = slots * rows * columns * element_size
        guest_address = bank[matrix].data_ptr() + bank[matrix].nbytes - guest_bytes
        done_words = pool.blocks * _LINE_WORDS
        local_address = local_flags[matrix * flags[0]:].data_ptr()
        done_address = local_flags[sum(flags) + matrix * done_words:].data_ptr()
        scratch_address = 0
        # Only disjoint roles can reuse the guest inbox as owner scratch.
        if not bf16_partials and grad.dtype == torch.bfloat16:
            if binding.ordered_reduction:
                raise RuntimeError("MoonEP requires a separate FP32 owner accumulator")
            scratch_address = bank[matrix][pool.local_experts:].data_ptr()
        ack = self.storage[(1 + matrix) * rank_lines:]
        return (pool.local_experts, slots, binding.gradient_epoch, rows, columns, per_band, bands,
                grad.data_ptr(), guest_address, local_address,
                self.storage[offsets[matrix]:].data_ptr(), 0, scratch_address,
                pool.rank, ack.data_ptr(), done_address)

    def _gradient_table(self, binding, gradients, *, bf16_partials=False):
        """Bind both projections to the current lease's gradient bands and flags."""
        pool = self.pool
        home, cubes = pool.local_experts, pool.blocks
        rank_lines = pool.ranks * home * _LINE_WORDS
        bands_start = 3 * rank_lines + 2 * home * _LINE_WORDS
        band_layouts = tuple((grad.shape[1], 1) if binding.full_projection else _band_layout(grad.shape[1:])
                             for grad in gradients)
        flags = tuple(home * bands * cubes * _LINE_WORDS for _, bands in band_layouts)
        offsets = (bands_start, bands_start + flags[0])
        done_words = cubes * _LINE_WORDS
        local_flags = torch.zeros(sum(flags) + 2 * done_words, dtype=torch.int32, device=pool.device)
        records = [
            self._projection_gradient_record(
                matrix, gradients[matrix], binding, band_layouts[matrix], offsets, flags, rank_lines,
                local_flags, bf16_partials=bf16_partials,
            )
            for matrix in (1, 0)
        ]
        protocol = _gradient_protocol(gradients, bf16_partials)
        headers = _words_tensor((*records[0], *records[1]), pool.device)
        binding.device_role.record_stream(torch.npu.current_stream(pool.device))
        metadata = load_bridge().replica_gradient_bands(binding.device_role, headers, home, protocol)
        binding.gradient_storage = (local_flags, metadata)
        return metadata

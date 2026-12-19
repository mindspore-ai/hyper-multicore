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
from hyper_multicore.shmem._api import _put_sdma

from ..pool import projection_shapes
from .native import load_bridge

_LINE_WORDS = 16
_LAUNCH_MAGIC = 0x4D4F4F4E45505752
_LAUNCH_EXTENSION_VERSION = 1
_BAND_BYTES = 4 * 1024**2
_MAX_BANDS = 64
_MAX_EPOCH = (1 << 31) - 1
_NO_OWNER = (1 << 64) - 1


def supports_bounded_placement(spec: Any) -> bool:
    """A3 MTE Push and Pull use the same agreed quota plan."""
    return spec.architecture == 2201 and spec.transport_engine == "mte"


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


def _gradient_owner_scratch(grad, touched, owner_rows):
    """Start empty owners at zero when no TN task will write their partial."""
    scratch = grad.new_empty((len(touched), *grad.shape[1:]), dtype=torch.float32)
    if owner_rows is None:
        scratch.zero_()
    else:
        for expert, slot in touched.items():
            if not owner_rows[expert]:
                scratch[slot - 1].zero_()
    return scratch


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


def _pipeline_capacity(spec, bank_experts=None, *, bf16_partials=False):
    """Limit guest weights and dW to disjoint bank spans."""
    h, i = spec.hidden_size, spec.intermediate_size
    if supports_bounded_placement(spec):
        # A3 EIO copies exact GM byte spans, including matrix tails.
        needs_tail = h * i % 16 or bf16_partials and (h % 16 or i % 16)
        if needs_tail and spec.expert_weight_layout != "EIO":
            return 0
        extent = 2 * spec.local_experts if bank_experts is None else bank_experts
        return min(spec.local_experts, extent // (2 if bf16_partials else 3))
    return 0


def supports_pipeline(
    spec: Any, borrowed: int, *, bank_experts: int | None = None, bf16_partials: bool = False,
) -> bool:
    """Check whether the selected gradient protocol fits the requested width."""
    return 0 < borrowed <= _pipeline_capacity(spec, bank_experts, bf16_partials=bf16_partials)


def fused_replica_slots(
    spec: Any, placement: Any, *, bank_experts: int | None = None, bf16_partials: bool = False,
) -> int:
    """Keep the physical stride and exclude padding from the fused bank extent."""
    width = placement.borrowed_capacity
    slots = min(width, _pipeline_capacity(spec, bank_experts, bf16_partials=bf16_partials))
    if slots and slots < width and any(owner >= 0 for row in placement.copies_by_rank for owner in row[slots:]):
        return 0
    return slots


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
        self.streams = []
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
        return words * pool.local_experts * _LINE_WORDS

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
        self.streams.clear()
        self.peer_bases = None

    def plan(
        self, placement: Any, slots: int | None = None,
    ) -> tuple[int, tuple[int, ...], tuple[tuple[int, int, int], ...]]:
        """Use the allocator's agreed copy rows without a backward device readback."""
        pool = self.pool
        if slots is None:
            slots = placement.borrowed_capacity
        table = placement.copies_by_rank
        home = pool.local_experts
        received = tuple(_NO_OWNER if source < 0 else source // home for source in table[pool.rank][:slots])
        owned = tuple((peer, slot, source % home) for peer, row in enumerate(table)
                      for slot, source in enumerate(row[:slots]) if source >= 0 and source // home == pool.rank)
        return slots, received, owned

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
        if not backward or self.resident is not binding.token:
            self.resident = None
            snapshot = binding.snapshot
            if snapshot is None and binding.device_role is not None:
                self._publish_device_weights(weights, binding, record_weights=not fresh_cast)
            elif snapshot is None:
                self._publish_weights(weights, binding, ready, rank_lines, backward)
            else:
                pool.restore_snapshot(snapshot)
                ready.fill_(self.epoch)
                stats = pool.statistics
                stats["fused_snapshot_restores"] = stats.get("fused_snapshot_restores", 0) + 1
            binding.weight_epoch = self.epoch
            self.resident = binding.token
        else:
            stats = pool.statistics
            stats["fused_backward_resident_hits"] = stats.get("fused_backward_resident_hits", 0) + 1
        binding.launch = (_LAUNCH_MAGIC, pool.local_experts, binding.weight_epoch,
                          *(entry.data_ptr() for entry in ready), *(w.data_ptr() for w in weights),
                          *(w.data_ptr() for w in bank))
        binding.gradient_epoch = self.epoch
        # GMM descriptors still use the padded expert count. Zero-row guests
        # have no weight reads or gradient producers.
        return tuple(w[:pool.local_experts + binding.placement.borrowed_capacity] for w in bank)

    def _peer_transfer_stream(self, copies: dict[int, Any], peer: int, credit_ready: Any) -> Any:
        """Reuse bounded per-bank transfer streams and wait once per lane for credits."""
        if peer not in copies:
            lane = len(copies) % self.pool.local_experts
            if lane == len(self.streams):
                self.streams.append(torch.npu.Stream(device=self.pool.device))
            copies[peer] = self.streams[lane]
            if len(copies) <= self.pool.local_experts:
                copies[peer].wait_event(credit_ready)
        return copies[peer]

    def _publish_device_weights(self, weights, binding, *, record_weights):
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
        bridge.publish_weights(binding.device_role, self.peer_bases, *weights, pool.rank, self.epoch,
                               2 * pool.blocks)
        stats = pool.statistics
        stats["device_publications"] = stats.get("device_publications", 0) + 1

    def _publish_weights(self, weights, binding, ready, rank_lines, backward):
        """Transfer live owner projections after the guest credits arrive."""
        pool = self.pool
        _, received, owned = binding.edges
        credit = self.storage[:rank_lines].view(pool.ranks, pool.local_experts, _LINE_WORDS)
        for slot, owner in enumerate(received):
            if owner not in (_NO_OWNER, pool.rank):
                shmem.signal(credit[pool.rank, slot, :1], self.epoch, owner)
        if not owned:
            return
        for peer, slot, _ in owned:
            if peer != pool.rank:
                shmem.wait_signal(credit[peer, slot, :1], self.epoch, comparison="ge")
        stream = torch.npu.current_stream(pool.device)
        value = _words_tensor((self.epoch,), pool.device)[:4].view(torch.int32)
        credit_ready = torch.npu.Event()
        credit_ready.record(stream)
        copies: dict[int, Any] = {}
        order = (1, 0) if backward else (0, 1)
        bank = pool.leased_banks
        try:
            for peer, slot, owner in owned:
                if peer == pool.rank:
                    for matrix in order:
                        bank[matrix][slot].copy_(weights[matrix][owner])
                        ready[matrix, slot, :1].fill_(self.epoch)
                    continue
                copy_stream = self._peer_transfer_stream(copies, peer, credit_ready)
                with torch.npu.stream(copy_stream):
                    value.record_stream(copy_stream)
                    for matrix in order:
                        source = weights[matrix][owner]
                        source.record_stream(copy_stream)
                        _put_sdma(bank[matrix][slot], source, peer)
                        _put_sdma(ready[matrix, slot, :1], value, peer)
        finally:
            binding.transfers = self._record_copy_completion(len(copies))
        if backward:
            remote = sum(peer != pool.rank for peer, _, _ in owned)
            weight_bytes = sum(weight.numel() // weight.shape[0] * weight.element_size() for weight in weights)
            stats = pool.statistics
            stats["fused_backward_weight_bytes"] = stats.get("fused_backward_weight_bytes", 0) + remote * weight_bytes

    def _record_copy_completion(self, peers: int) -> tuple:
        """Record each active lane once after its last queued copy."""
        events = []
        for stream in self.streams[:min(peers, self.pool.local_experts)]:
            done = torch.npu.Event()
            done.record(stream)
            events.append(done)
        return tuple(events)

    def complete(self, binding: Any) -> None:
        """Keep local parameter lifetimes and bank reuse ordered with the peer copies."""
        stream = torch.npu.current_stream(self.pool.device)
        for done in binding.transfers:
            stream.wait_event(done)
        binding.transfers = ()
        binding.gradient_storage = ()

    def runtime(
        self, base: torch.Tensor, binding: Any, gradients: tuple[torch.Tensor, ...] | None = None,
        *, bf16_partials: bool = False,
    ) -> torch.Tensor:
        """Encode the current projection addresses after the ordinary queue table."""
        gradients_address = 0
        if gradients is not None:
            gradients_address = self._gradient_table(binding, gradients, bf16_partials=bf16_partials).data_ptr()
        words = (*binding.launch, gradients_address)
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
        local_flags: torch.Tensor | None, touched: dict[int, int],
        *, bf16_partials: bool, retained: list[torch.Tensor],
    ) -> tuple[int, ...]:
        """Build one projection's gradient-band descriptor record."""
        pool = self.pool
        slots, _, owned = binding.edges
        rows, columns = grad.shape[1:]
        per_band, bands = layout
        element_size = torch.bfloat16.itemsize if bf16_partials else torch.float32.itemsize
        bank = pool.leased_banks
        guest_bytes = slots * rows * columns * element_size
        guest_address = bank[matrix].data_ptr() + bank[matrix].nbytes - guest_bytes
        local_address = done_address = scratch_address = 0
        if local_flags is not None:
            done_words = pool.blocks * _LINE_WORDS
            local_address = local_flags[matrix * flags[0]:].data_ptr()
            done_address = local_flags[sum(flags) + matrix * done_words:].data_ptr()
            if binding.device_role is not None:
                # Only disjoint roles can reuse the guest inbox as owner scratch.
                if not bf16_partials and grad.dtype == torch.bfloat16:
                    if binding.ordered_reduction:
                        raise RuntimeError("MoonEP requires a separate FP32 owner accumulator")
                    scratch_address = bank[matrix][pool.local_experts:].data_ptr()
            elif not bf16_partials and grad.dtype == torch.bfloat16:
                scratch = _gradient_owner_scratch(grad, touched, binding.placement.owner_rows)
                scratch_address = scratch.data_ptr()
                retained.append(scratch)
        ack = self.storage[(1 + matrix) * rank_lines:]
        return (pool.local_experts, slots, binding.gradient_epoch, rows, columns, per_band, bands,
                grad.data_ptr(), guest_address, local_address,
                self.storage[offsets[matrix]:].data_ptr(), len(owned), scratch_address,
                pool.rank, ack.data_ptr(), done_address)

    @staticmethod
    def _host_gradient_suffix(plan, home, bf16_partials):
        """Only legacy host plans append the edge records in Python."""
        _, received, owned = plan
        if bf16_partials:
            # Group owners while keeping their contributions in peer/slot order.
            owned = sorted(owned, key=lambda edge: edge[2])
        owners = sorted({edge[2] for edge in owned})
        touched = {expert: slot + 1 for slot, expert in enumerate(owners)}
        last = {edge[2]: index for index, edge in enumerate(owned)}
        edges = [value for i, edge in enumerate(owned) for value in (*edge, int(i == last[edge[2]]))]
        mapping = tuple(touched.get(expert, 0) for expert in range(home))
        return touched, (*edges, *mapping, *received)

    def _gradient_table(self, binding, gradients, *, bf16_partials=False):
        """Bind both projections to the current lease's gradient bands and flags."""
        pool = self.pool
        home, cubes = pool.local_experts, pool.blocks
        if binding.device_role is None:
            touched, suffix = self._host_gradient_suffix(binding.edges, home, bf16_partials)
        else:
            touched, suffix = {}, ()
        rank_lines = pool.ranks * home * _LINE_WORDS
        bands_start = 3 * rank_lines + 2 * home * _LINE_WORDS
        band_layouts = tuple((grad.shape[1], 1) if binding.full_projection else _band_layout(grad.shape[1:])
                             for grad in gradients)
        flags = tuple(home * bands * cubes * _LINE_WORDS for _, bands in band_layouts)
        offsets = (bands_start, bands_start + flags[0])
        done_words = cubes * _LINE_WORDS
        retained: list[torch.Tensor] = []
        local_flags = (torch.zeros(sum(flags) + 2 * done_words, dtype=torch.int32, device=pool.device)
                       if touched or binding.device_role is not None else None)
        if local_flags is not None:
            retained.append(local_flags)
        records = [
            self._projection_gradient_record(
                matrix, gradients[matrix], binding, band_layouts[matrix], offsets, flags, rank_lines,
                local_flags, touched, bf16_partials=bf16_partials, retained=retained,
            )
            for matrix in (1, 0)
        ]
        protocol = _gradient_protocol(gradients, bf16_partials)
        if binding.device_role is None:
            second = 3 + len(records[0]) + len(suffix)
            metadata = _words_tensor((protocol, 3, second, *records[0], *suffix, *records[1], *suffix), pool.device)
        else:
            headers = _words_tensor((*records[0], *records[1]), pool.device)
            binding.device_role.record_stream(torch.npu.current_stream(pool.device))
            metadata = load_bridge().replica_gradient_bands(binding.device_role, headers, home, protocol)
            stats = pool.statistics
            stats["device_gradient_tables"] = stats.get("device_gradient_tables", 0) + 1
        stream = torch.npu.current_stream(pool.device)
        for tensor in (*retained, metadata):
            tensor.record_stream(stream)
        binding.gradient_storage = (*retained, metadata)
        return metadata

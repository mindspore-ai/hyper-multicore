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
"""Process-shared symmetric SHMEM and workspace buffer pool for HyperMegaKda."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import threading
from typing import Any

import torch

from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    MegaKdaScheduleSpec,
)

ALIGN_BYTES = 512
_MAX_CACHED_SHAPES = 4
_DEFAULT_DIAG_ELEMS = 256
_MIN_SHMEM_HEAP_BYTES = 512 * 1024 * 1024


def _align_up(value: int, alignment: int = ALIGN_BYTES) -> int:
    """Round value up to the next multiple of alignment."""
    return ((value + alignment - 1) // alignment) * alignment


def compute_bwd_cache_bytes(
    seq_local: int,
    num_heads: int,
    head_dim: int,
    chunk_size: int = 64,
) -> int:
    """Compute the 512B-aligned backward cache byte size matching bwd_cache_layout.h.

    Args:
        seq_local: Local sequence length per rank.
        num_heads: Number of heads handled by the kernel.
        head_dim: Head dimension.
        chunk_size: Recurrence chunk size.

    Returns:
        Total byte size required for the backward activation cache buffer.
    """
    num_chunks = seq_local // chunk_size
    head_chunks = num_heads * num_chunks
    offset = 0
    section_sizes = (
        num_heads * seq_local * head_dim * 2,       # qNorm
        num_heads * seq_local * head_dim * 2,       # kNorm
        num_heads * seq_local * head_dim * 2,       # vConv
        num_heads * seq_local * 4,                  # qRstd
        num_heads * seq_local * 4,                  # kRstd
        head_chunks * chunk_size * head_dim * 4,    # gCum
        head_chunks * chunk_size * chunk_size * 4,  # mInv
        head_chunks * chunk_size * chunk_size * 4,  # aqk
        head_chunks * chunk_size * head_dim * 4,    # w
        head_chunks * chunk_size * head_dim * 4,    # u
        head_chunks * chunk_size * head_dim * 4,    # qg
        head_chunks * chunk_size * head_dim * 4,    # kg
        head_chunks * head_dim * 4,                 # expGLast
        head_chunks * head_dim * head_dim * 4,      # hChunks
        head_chunks * chunk_size * head_dim * 4,    # vNew
        head_chunks * chunk_size * head_dim * 2,    # oAttn
        num_heads * seq_local * 4,                  # oRstd
        3 * 3 * num_heads * head_dim * 2,           # haloQkv
        num_heads * head_dim * head_dim * 4,        # aRank
    )
    for nbytes in section_sizes:
        offset = _align_up(offset + nbytes)
    return max(ALIGN_BYTES, offset)


def compute_comm_buffer_bytes(spec: MegaKdaScheduleSpec) -> tuple[int, int]:
    """Compute exact (send_bytes, recv_bytes) required for SHMEM communication buffers.

    Args:
        spec: Resolved MegaKda schedule specification.

    Returns:
        Tuple of (send_bytes, recv_bytes) aligned to 512 bytes.
    """
    group_dim = spec.heads_per_group * spec.head_dim
    head_groups = spec.head_groups
    cp_size = spec.cp_size
    head_dim = spec.head_dim

    if spec.cp_mode == CP_MODE_ULYSSES:
        send_qkv = _align_up(spec.seq_local * group_dim * 2)
        send_beta = _align_up(spec.seq_local * spec.heads_per_group * 2)
        send_slot = _align_up(4 * send_qkv + send_beta)
        recv_o_slot = _align_up(spec.seq_local * group_dim * 2)
        send_bytes = _align_up(cp_size * head_groups * send_slot + cp_size * head_groups * recv_o_slot)

        recv_qkv = _align_up(cp_size * spec.seq_local * group_dim * 2)
        recv_beta = _align_up(cp_size * spec.seq_local * spec.heads_per_group * 2)
        recv_group = _align_up(4 * recv_qkv + recv_beta)
        recv_o_off = _align_up(head_groups * recv_group)
        recv_bytes = _align_up(recv_o_off + cp_size * head_groups * recv_o_slot)
        return max(4096, send_bytes), max(4096, recv_bytes)

    halo_grp = _align_up(3 * 3 * group_dim * 2)
    scan_off = _align_up(head_groups * halo_grp)
    scan_grp_half = _align_up(spec.heads_per_group * head_dim * head_dim * 4)
    scan_slot = _align_up(head_groups * 2 * scan_grp_half)
    send_bytes = _align_up(scan_off + 2 * scan_slot)
    recv_slots = cp_size if spec.cp_mode == CP_MODE_ALLGATHER else max(1, spec.scan_rounds)
    recv_bytes = _align_up(scan_off + recv_slots * scan_slot)

    bwd_halo = _align_up(3 * 3 * spec.num_heads * head_dim * 2)
    bwd_half = _align_up(spec.num_heads * head_dim * head_dim * 4)
    bwd_slot = 2 * bwd_half
    send_bytes = max(send_bytes, _align_up(bwd_halo + bwd_slot))
    recv_bytes = max(recv_bytes, _align_up(bwd_halo + recv_slots * bwd_slot))
    return max(4096, send_bytes), max(4096, recv_bytes)


def compute_event_elements(spec: MegaKdaScheduleSpec, event_capacity: int = 256) -> int:
    """Compute the int32 element count required for SHMEM signal and barrier counters.

    Allocates enough 64B cache lines (16 int32s per line) to cover both forward and
    backward state-passing wavefront signals plus the trailing invocation barrier lines
    for any CP size and AIC core count.

    Args:
        spec: Resolved MegaKda schedule specification.
        event_capacity: Minimum baseline event element count.

    Returns:
        Number of int32 elements to allocate for all_event_counters.
    """
    ev_elems = max(256, ((event_capacity + 32 * (spec.cp_size + 2) + 15) // 16) * 16)
    if spec.cp_size <= 1:
        return ev_elems

    if spec.cp_mode == CP_MODE_PREFIX_SUM:
        rounds = max(1, (spec.cp_size - 1).bit_length())
        stripes = min(32, 2 * spec.num_cube_cores)
        base_lines = rounds * stripes + 2 * spec.num_cube_cores + 2 * (spec.cp_size + 1) + 1
        forward_end = 256 + 2 * spec.num_heads * (rounds + 2)
        reverse_base = max(1536, forward_end)
        wave_lines = reverse_base + 2 * spec.num_heads * rounds + 2 * (spec.cp_size + 1)
        return max(ev_elems, 16 * max(base_lines, wave_lines))

    if spec.cp_mode == CP_MODE_ALLGATHER:
        workers = 2 * spec.num_cube_cores
        lines = max(384, 1 + 5 * spec.cp_size + workers + 1 + 2 * (spec.cp_size + 1))
        return max(ev_elems, 16 * lines)

    return ev_elems


@dataclass
class MegaKdaBuffers:
    """Reusable device/SHMEM communication and synchronization buffers for one shape key."""

    comm_send_buf: torch.Tensor
    comm_recv_buf: torch.Tensor
    event_counters: torch.Tensor
    diagnostic_buffer: torch.Tensor
    shmem_handle: Any = None


class _SharedKdaPool:
    """Reference-counted backing buffer pool shared by all MegaKda layers on one (device, group)."""

    def __init__(self, device: torch.device, cp_group: Any, cp_size: int) -> None:
        """Initialize the shared backing pool."""
        self.device = device
        self.cp_group = cp_group
        self.cp_size = cp_size
        self.refcount = 1
        self._shmem_acquired = False
        self._shmem_heap_bytes = 0
        self._cache: OrderedDict[tuple[int, int, int, int], MegaKdaBuffers] = OrderedDict()

    def _free_entry(self, bufs: MegaKdaBuffers) -> None:
        """Free symmetric SHMEM tensors associated with a cached buffer entry."""
        if not self._shmem_acquired:
            return
        from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

        torch.npu.synchronize()
        shmem.host_barrier()
        shmem.free(bufs.comm_send_buf)
        shmem.free(bufs.comm_recv_buf)
        shmem.free(bufs.event_counters)

    def get(self, spec: MegaKdaScheduleSpec, event_capacity: int) -> MegaKdaBuffers:
        """Fetch or allocate reusable buffers matching the schedule requirements."""
        send_bytes, recv_bytes = compute_comm_buffer_bytes(spec)
        ev_elems = compute_event_elements(spec, event_capacity)
        diag_elems = _DEFAULT_DIAG_ELEMS
        key = (send_bytes, recv_bytes, ev_elems, diag_elems)

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        while len(self._cache) >= _MAX_CACHED_SHAPES:
            _, evicted = self._cache.popitem(last=False)
            self._free_entry(evicted)

        if self.cp_size > 1:
            from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

            needed = _align_up(send_bytes + recv_bytes + ev_elems * 4 + 32 * 1024 * 1024, 64 * 1024 * 1024)
            if not self._shmem_acquired:
                heap_bytes = max(needed, _MIN_SHMEM_HEAP_BYTES)
                shmem.acquire(self.cp_group, heap_size_bytes=heap_bytes)
                self._shmem_acquired = True
                self._shmem_heap_bytes = heap_bytes
            send_buf = shmem.empty((send_bytes,), dtype=torch.uint8)
            recv_buf = shmem.empty((recv_bytes,), dtype=torch.uint8)
            ev_buf = shmem.empty((ev_elems,), dtype=torch.int32)
            ev_buf.zero_()
            torch.npu.synchronize()
            shmem.host_barrier()
        else:
            send_buf = torch.empty((send_bytes,), dtype=torch.uint8, device=self.device)
            recv_buf = torch.empty((recv_bytes,), dtype=torch.uint8, device=self.device)
            ev_buf = torch.zeros((ev_elems,), dtype=torch.int32, device=self.device)

        diag_buf = torch.zeros((diag_elems,), dtype=torch.int32, device=self.device)
        bufs = MegaKdaBuffers(
            comm_send_buf=send_buf,
            comm_recv_buf=recv_buf,
            event_counters=ev_buf,
            diagnostic_buffer=diag_buf,
        )
        self._cache[key] = bufs
        return bufs

    def close(self) -> None:
        """Release all cached buffers and the underlying SHMEM lifecycle reference."""
        cached = list(self._cache.values())
        self._cache.clear()
        if self._shmem_acquired:
            from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

            torch.npu.synchronize()
            for bufs in cached:
                shmem.free(bufs.comm_send_buf)
                shmem.free(bufs.comm_recv_buf)
                shmem.free(bufs.event_counters)
            cached.clear()
            gc.collect()
            shmem.release()
            self._shmem_acquired = False


_SHARED_POOLS_LOCK = threading.RLock()
_SHARED_POOLS: dict[tuple[str, int, int], _SharedKdaPool] = {}


def _pool_registry_key(device: torch.device, cp_group: Any, cp_size: int) -> tuple[str, int, int]:
    """Build the registry key identifying one shared pool."""
    group_key = id(cp_group) if cp_size > 1 else 0
    return (str(device), group_key, int(cp_size))


class MegaKdaResourcePool:
    """Handle to the NPU / SHMEM buffer pool for MegaKda layers.

    By default (``share_pool=True``), multiple MegaKda layers on the same device and
    context-parallel group share a single reference-counted SHMEM allocation set to
    prevent symmetric-heap exhaustion in deep multi-layer models. Shared mode assumes
    layers on the same ``(device, cp_group)`` execute sequentially on a single NPU stream;
    pass ``share_pool=False`` when running different layers concurrently on separate streams.
    """

    def __init__(
        self,
        device: torch.device,
        cp_group: Any = None,
        cp_size: int = 1,
        *,
        share_pool: bool = True,
    ) -> None:
        """Attach to the shared pool or create a private pool for one device and CP group.

        Args:
            device: Target torch device.
            cp_group: Optional torch.distributed process group for CP>1.
            cp_size: Context-parallel world size.
            share_pool: Share one process-wide SHMEM buffer pool per ``(device, cp_group)``
                assuming single-stream sequential layer execution. Set ``False`` to isolate
                buffers for concurrent multi-stream execution across layers.
        """
        self.device = torch.device(device)
        self.cp_group = cp_group
        self.cp_size = int(cp_size)
        self.share_pool = bool(share_pool)
        self._key = _pool_registry_key(self.device, cp_group, self.cp_size)
        self._released = False
        if not self.share_pool:
            self._shared = _SharedKdaPool(self.device, cp_group, self.cp_size)
            return
        with _SHARED_POOLS_LOCK:
            shared = _SHARED_POOLS.get(self._key)
            if shared is None:
                shared = _SharedKdaPool(self.device, cp_group, self.cp_size)
                _SHARED_POOLS[self._key] = shared
            else:
                shared.refcount += 1
            self._shared = shared

    def get(self, spec: MegaKdaScheduleSpec, event_capacity: int = 256) -> MegaKdaBuffers:
        """Return reusable communication and synchronization buffers for one schedule.

        Args:
            spec: Resolved MegaKda schedule specification.
            event_capacity: Minimum baseline event element count.

        Returns:
            MegaKdaBuffers bundle ready for kernel launch.
        """
        with _SHARED_POOLS_LOCK:
            if self._released:
                raise RuntimeError("MegaKdaResourcePool has already been released")
            return self._shared.get(spec, event_capacity)

    def release(self) -> None:
        """Detach this handle and free SHMEM resources when the last handle releases."""
        with _SHARED_POOLS_LOCK:
            if self._released:
                return
            self._released = True
            self._shared.refcount -= 1
            if self._shared.refcount <= 0:
                if self.share_pool:
                    _SHARED_POOLS.pop(self._key, None)
                self._shared.close()

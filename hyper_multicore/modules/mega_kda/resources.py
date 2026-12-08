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

import atexit
from collections import OrderedDict
from dataclasses import dataclass
import gc
import logging
import threading
from typing import Any
import warnings

import torch
import torch.distributed as dist

from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    MegaKdaScheduleSpec,
)

ALIGN_BYTES = 512
_MAX_CACHED_SHAPES = 4
_DEFAULT_DIAG_ELEMS = 256
_DEFAULT_SHMEM_HEAP_BYTES = 512 * 1024 * 1024
_LOGGER = logging.getLogger(__name__)


def _align_up(value: int, alignment: int = ALIGN_BYTES) -> int:
    """Round value up to the next multiple of alignment."""
    return ((value + alignment - 1) // alignment) * alignment


def normalize_device(device: torch.device | str) -> torch.device:
    """Return a canonical torch.device with an explicit index on NPU."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "npu" and dev.index is None:
        return torch.device("npu", int(torch.npu.current_device()))
    return dev


def _sync_device(device: torch.device) -> None:
    """Synchronize the target NPU device without touching other devices."""
    if device.type == "npu":
        torch.npu.synchronize(device)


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
    if spec.cp_size <= 1 or spec.cp_mode == CP_MODE_ULYSSES:
        return 4096, 4096

    group_dim = spec.heads_per_group * spec.head_dim
    head_groups = spec.head_groups
    cp_size = spec.cp_size
    head_dim = spec.head_dim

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
    active_graphs: int = 0
    last_stream_key: tuple[Any, int] | None = None
    completion_event: Any = None

    def prepare_stream(self, device: torch.device) -> None:
        """Order cross-stream reuse and record stream ownership on NPU buffers."""
        if device.type != "npu":
            return
        stream = torch.npu.current_stream(device)
        stream_key = (stream.device, stream.stream_id)
        if self.completion_event is not None and self.last_stream_key != stream_key:
            stream.wait_event(self.completion_event)
        for tensor in (
            self.comm_send_buf,
            self.comm_recv_buf,
            self.event_counters,
            self.diagnostic_buffer,
        ):
            tensor.record_stream(stream)

    def record_completion(self, device: torch.device) -> None:
        """Record a reusable completion event for the current NPU stream."""
        if device.type != "npu":
            return
        stream = torch.npu.current_stream(device)
        if self.completion_event is None:
            self.completion_event = torch.npu.Event()
        self.completion_event.record(stream)
        self.last_stream_key = (stream.device, stream.stream_id)


class _KdaCleanupRegistry:
    """Best-effort process-exit cleanup registry for SHMEM-backed MegaKda pools.

    Does not monkey-patch ``torch.distributed`` ProcessGroup shutdown hooks so framework
    communicator teardown is never blocked by MegaKda cleanup failures. Callers should
    explicitly invoke ``MegaKda.release_resources()`` before ``dist.destroy_process_group()``.
    """

    def __init__(self) -> None:
        """Initialize the atexit cleanup registry."""
        self._installed = False
        self._pools: set[_SharedKdaPool] = set()

    def register(self, pool: _SharedKdaPool) -> None:
        """Track an active SHMEM-backed pool for best-effort process-exit cleanup."""
        self._install()
        self._pools.add(pool)

    def unregister(self, pool: _SharedKdaPool) -> None:
        """Stop tracking a pool after it has cleanly released SHMEM."""
        self._pools.discard(pool)

    def active_count(self) -> int:
        """Return the number of active SHMEM references owned by MegaKda pools."""
        return len(self._pools)

    def is_registered(self, pool: _SharedKdaPool) -> bool:
        """Return True when the given backing pool is currently registered."""
        return pool in self._pools

    def close_all(self) -> None:
        """Best-effort release of all active SHMEM-backed pools, isolating per-pool errors."""
        with _SHARED_POOLS_LOCK:
            pools = list(self._pools)
            for pool in pools:
                try:
                    pool.close()
                except Exception:  # pylint: disable=broad-exception-caught
                    _LOGGER.exception("Failed to release MegaKda SHMEM pool during cleanup")
                else:
                    for key, value in list(_SHARED_POOLS.items()):
                        if value is pool:
                            _SHARED_POOLS.pop(key, None)
                    self._pools.discard(pool)

    def _at_exit(self) -> None:
        """Best-effort cleanup before torch_npu closes its device runtime."""
        try:
            self.close_all()
        except Exception:  # pylint: disable=broad-exception-caught
            _LOGGER.exception("Automatic MegaKda SHMEM cleanup failed during process exit")

    def _install(self) -> None:
        """Register the process-exit fallback hook once."""
        if self._installed:
            return
        atexit.register(self._at_exit)
        self._installed = True


_KDA_CLEANUP = _KdaCleanupRegistry()


def _query_active_shmem_heap(shmem_mod: Any) -> tuple[int, int, int]:
    """Return (reference_count, active_heap_bytes, remaining_bytes) from shmem.debug_state()."""
    try:
        state = shmem_mod.debug_state()
    except Exception:  # pylint: disable=broad-exception-caught
        return 0, 0, 0
    ref_count = int(state.get("reference_count") or 0)
    config = state.get("config") or {}
    heap_bytes = int(config.get("heap_size_bytes") or 0)
    remaining = int(state.get("remaining_bytes") or 0)
    return ref_count, heap_bytes, remaining


def _query_active_shmem_root_ranks(shmem_mod: Any) -> tuple[int, ...] | None:
    """Return the ordered global ranks of the active SHMEM Runtime root group, if known."""
    lifecycle = getattr(shmem_mod, "_lifecycle", None)
    ranks = getattr(lifecycle, "_root_ranks", None) if lifecycle is not None else None
    if ranks is None:
        ranks = getattr(shmem_mod, "_root_ranks", None)
    if ranks is None:
        return None
    return tuple(int(r) for r in ranks)


def _resolve_requested_shmem_ranks(shmem_mod: Any, cp_group: Any) -> tuple[int, ...] | None:
    """Resolve ordered global ranks for cp_group via shmem.root_members when distributed."""
    if not dist.is_initialized() or not hasattr(shmem_mod, "root_members"):
        return None
    try:
        return tuple(int(r) for r in shmem_mod.root_members(cp_group))
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def probe_external_shmem_owner(
    pool: MegaKdaResourcePool | None,
    cp_group: Any,
    shmem_mod: Any = None,
) -> tuple[bool, bool, int]:
    """Check whether another subsystem (e.g. MegaMoeExperts) already owns the SHMEM Runtime.

    Args:
        pool: Optional MegaKdaResourcePool handle owned by the caller.
        cp_group: Context-parallel process group that MegaKda would use.
        shmem_mod: Optional SHMEM module override for unit testing.

    Returns:
        Tuple ``(has_external_owner, same_root_group, active_heap_bytes)``.
    """
    if shmem_mod is None:
        try:
            from hyper_multicore import shmem as shmem_mod  # pylint: disable=import-outside-toplevel
        except Exception:  # pylint: disable=broad-exception-caught
            return False, True, 0

    ref_count, active_heap, _ = _query_active_shmem_heap(shmem_mod)
    with _SHARED_POOLS_LOCK:
        kda_refs = _KDA_CLEANUP.active_count()
        if (
            pool is not None
            and pool.shmem_acquired
            and not _KDA_CLEANUP.is_registered(pool._shared)  # pylint: disable=protected-access
        ):
            kda_refs += 1
    if ref_count <= kda_refs:
        return False, True, active_heap

    active_ranks = _query_active_shmem_root_ranks(shmem_mod)
    requested_ranks = _resolve_requested_shmem_ranks(shmem_mod, cp_group)
    same_root = True
    if active_ranks is not None and requested_ranks is not None:
        same_root = requested_ranks == active_ranks
    return True, same_root, active_heap


class _SharedKdaPool:
    """Reference-counted backing buffer pool shared by all MegaKda layers on one (device, group)."""

    def __init__(self, device: torch.device, cp_group: Any, cp_size: int) -> None:
        """Initialize the shared backing pool."""
        self.device = normalize_device(device)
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

        _sync_device(self.device)
        shmem.host_barrier()
        shmem.free(bufs.comm_send_buf)
        shmem.free(bufs.comm_recv_buf)
        shmem.free(bufs.event_counters)

    def _evict_idle_if_needed(self) -> None:
        """Evict the oldest idle shape entry when the cache reaches capacity."""
        while len(self._cache) >= _MAX_CACHED_SHAPES:
            evict_key = next((k for k, v in self._cache.items() if v.active_graphs == 0), None)
            if evict_key is None:
                return
            evicted = self._cache.pop(evict_key)
            self._free_entry(evicted)

    def _evict_idle_for_bytes(self, shmem_mod: Any, req_bytes: int) -> None:
        """Reclaim idle SHMEM cache entries when remaining symmetric heap is below req_bytes."""
        while self._cache:
            _, active_heap, remaining = _query_active_shmem_heap(shmem_mod)
            if active_heap <= 0 or remaining >= req_bytes:
                return
            evict_key = next((k for k, v in self._cache.items() if v.active_graphs == 0), None)
            if evict_key is None:
                return
            evicted = self._cache.pop(evict_key)
            self._free_entry(evicted)

    def _ensure_shmem_acquired(self, shmem_mod: Any, req_bytes: int, init_heap_bytes: int) -> bool:
        """Acquire or validate the active SHMEM heap; return True when acquired on this call."""
        if not self._shmem_acquired:
            ref_count, active_heap, _ = _query_active_shmem_heap(shmem_mod)
            if ref_count > 0:
                active_ranks = _query_active_shmem_root_ranks(shmem_mod)
                requested_ranks = _resolve_requested_shmem_ranks(shmem_mod, self.cp_group)
                if active_ranks is not None and requested_ranks is not None and requested_ranks != active_ranks:
                    raise RuntimeError(
                        f"Cannot acquire MegaKda SHMEM on cp_group ranks {requested_ranks} while an active "
                        f"SHMEM Runtime is already bound to ranks {active_ranks}; use cp_mode='ulysses' "
                        "to coexist without SHMEM or align the process groups."
                    )
                if 0 < active_heap < req_bytes:
                    raise RuntimeError(
                        f"Active SHMEM heap ({active_heap} bytes) is smaller than "
                        f"MegaKda requirement ({req_bytes} bytes); use cp_mode='ulysses' or increase SHMEM heap size."
                    )
                if ref_count > _KDA_CLEANUP.active_count():
                    warnings.warn(
                        "MegaKda is attaching to an active SHMEM Runtime owned by another component "
                        "(e.g. MegaMoeExperts). While MegaKda holds a SHMEM reference (reference_count > 1), "
                        "dynamic SHMEM growth via shmem.restart() is disabled; use cp_mode='ulysses' or "
                        "release MegaKda resources before resizing SHMEM.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                shmem_mod.acquire(self.cp_group, heap_size_bytes=req_bytes)
                self._shmem_heap_bytes = active_heap if active_heap > 0 else req_bytes
            else:
                heap_bytes = max(init_heap_bytes, _DEFAULT_SHMEM_HEAP_BYTES)
                shmem_mod.acquire(self.cp_group, heap_size_bytes=heap_bytes)
                self._shmem_heap_bytes = heap_bytes
            self._shmem_acquired = True
            return True
        if 0 < self._shmem_heap_bytes < req_bytes:
            raise RuntimeError(
                f"MegaKda shape requires {req_bytes} bytes exceeding active SHMEM heap ({self._shmem_heap_bytes} bytes)"
            )
        return False

    def _allocate_shmem_buffers(
        self,
        send_bytes: int,
        recv_bytes: int,
        ev_elems: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Acquire SHMEM if needed and allocate symmetric send/recv/event tensors atomically."""
        from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

        req_bytes = send_bytes + recv_bytes + ev_elems * 4
        init_heap_bytes = _align_up(req_bytes + 32 * 1024 * 1024, 64 * 1024 * 1024)
        acquired_here = self._ensure_shmem_acquired(shmem, req_bytes, init_heap_bytes)
        if not acquired_here:
            self._evict_idle_for_bytes(shmem, req_bytes + 1024 * 1024)

        allocated: list[torch.Tensor] = []
        try:
            send_buf = shmem.empty((send_bytes,), dtype=torch.uint8)
            allocated.append(send_buf)
            recv_buf = shmem.empty((recv_bytes,), dtype=torch.uint8)
            allocated.append(recv_buf)
            ev_buf = shmem.empty((ev_elems,), dtype=torch.int32)
            allocated.append(ev_buf)
            ev_buf.zero_()
            _sync_device(self.device)
            shmem.host_barrier()
        except Exception:
            for tensor in reversed(allocated):
                try:
                    shmem.free(tensor)
                except Exception:  # pylint: disable=broad-exception-caught
                    _LOGGER.exception("Failed to roll back partial MegaKda SHMEM allocation")
            if acquired_here:
                try:
                    shmem.release()
                finally:
                    self._shmem_acquired = False
                    self._shmem_heap_bytes = 0
            raise

        if acquired_here:
            _KDA_CLEANUP.register(self)
        return send_buf, recv_buf, ev_buf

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

        self._evict_idle_if_needed()

        with torch.inference_mode(False):
            if self.cp_size > 1:
                send_buf, recv_buf, ev_buf = self._allocate_shmem_buffers(send_bytes, recv_bytes, ev_elems)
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
        if any(bufs.active_graphs > 0 for bufs in self._cache.values()):
            raise RuntimeError("Cannot release MegaKda resources while backward graphs are pending")
        cached = list(self._cache.values())
        if self._shmem_acquired:
            from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

            _sync_device(self.device)
            shmem.host_barrier()
            for bufs in cached:
                shmem.free(bufs.comm_send_buf)
                shmem.free(bufs.comm_recv_buf)
                shmem.free(bufs.event_counters)
            self._cache.clear()
            cached.clear()
            gc.collect()
            shmem.release()
            self._shmem_acquired = False
            self._shmem_heap_bytes = 0
            _KDA_CLEANUP.unregister(self)
        else:
            self._cache.clear()


_SHARED_POOLS_LOCK = threading.RLock()
_SHARED_POOLS: dict[tuple[str, Any, int], _SharedKdaPool] = {}


def _pool_registry_key(device: torch.device, cp_group: Any, cp_size: int) -> tuple[str, Any, int]:
    """Build the canonical registry key identifying one shared pool."""
    norm_device = normalize_device(device)
    if cp_size > 1:
        if dist.is_initialized() and cp_group is not None:
            try:
                from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

                group_key: Any = shmem.root_members(cp_group)
            except Exception:  # pylint: disable=broad-exception-caught
                group_key = id(cp_group)
        else:
            group_key = id(cp_group)
    else:
        group_key = 0
    return (str(norm_device), group_key, int(cp_size))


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
        self.device = normalize_device(device)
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

    @property
    def shmem_acquired(self) -> bool:
        """Return True when the backing pool currently holds an active SHMEM reference."""
        return self._shared._shmem_acquired  # pylint: disable=protected-access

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

    def track_graph(self, bufs: MegaKdaBuffers) -> None:
        """Increment the active backward-graph pin count for a buffer entry."""
        with _SHARED_POOLS_LOCK:
            bufs.active_graphs += 1

    def release_graph(self, bufs: MegaKdaBuffers) -> None:
        """Decrement the active backward-graph pin count for a buffer entry."""
        with _SHARED_POOLS_LOCK:
            if bufs.active_graphs > 0:
                bufs.active_graphs -= 1

    def release(self) -> None:
        """Detach this handle and free SHMEM resources when the last handle releases."""
        with _SHARED_POOLS_LOCK:
            if self._released:
                return
            if self._shared.refcount <= 1:
                self._shared.close()
                self._shared.refcount = 0
                if self.share_pool:
                    _SHARED_POOLS.pop(self._key, None)
                self._released = True
                return
            self._shared.refcount -= 1
            self._released = True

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
import weakref

import torch
import torch.distributed as dist

from hyper_multicore import _collective
from hyper_multicore.modules.mega_kda.graph import MegaKdaScheduleSpec
from hyper_multicore.modules.mega_kda.workspace import (
    _align_up,
    compute_comm_buffer_bytes,
    compute_event_elements,
)

_MAX_CACHED_SHAPES = 4
_DEFAULT_DIAG_ELEMS = 256
_DEFAULT_SHMEM_HEAP_BYTES = 512 * 1024 * 1024
_LOGGER = logging.getLogger(__name__)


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


@dataclass
class MegaKdaBuffers:
    """Reusable device/SHMEM communication and synchronization buffers for one shape key."""

    comm_send_buf: torch.Tensor
    comm_recv_buf: torch.Tensor
    event_counters: torch.Tensor
    diagnostic_buffer: torch.Tensor
    active_launches: int = 0
    last_stream: Any = None
    completion_event: Any = None

    def prepare_training_stream(self, device: torch.device) -> Any:
        """Avoid rebuilding the NPU stream wrapper for consecutive single-sample launches."""
        previous = self.last_stream
        if previous is not None and device.type == "npu" and device.index is not None:
            current_stream = getattr(getattr(torch, "accelerator", None), "current_stream", None)
            if current_stream is not None:
                # Query the calling thread's stream every time. A backward may execute
                # on another stream, or after another layer has used this pool.
                active = current_stream(device.index)
                if active.device == previous.device and active.stream_id == previous.stream_id:
                    return previous
        return self.prepare_stream(device)

    def prepare_stream(self, device: torch.device) -> Any:
        """Order cross-stream use and return the stream that will launch the operator."""
        if device.type != "npu":
            return None
        stream = torch.npu.current_stream(device)
        previous = self.last_stream
        if previous is None or previous.device != stream.device or previous.stream_id != stream.stream_id:
            if self.completion_event is not None:
                stream.wait_event(self.completion_event)
            # Allocation lifetime tracking is per stream, not per invocation.
            for tensor in (self.comm_send_buf, self.comm_recv_buf, self.event_counters, self.diagnostic_buffer):
                tensor.record_stream(stream)
        return stream

    def record_completion(self, stream: Any) -> None:
        """Record every completion, including successive calls on the same stream."""
        if stream is None:
            return
        if self.completion_event is None:
            self.completion_event = torch.npu.Event()
        self.completion_event.record(stream)
        self.last_stream = stream


class _KdaCleanupRegistry:
    """Process-local registry tracking active SHMEM-backed MegaKda pools for exit diagnostics.

    Does not monkey-patch ``torch.distributed`` ProcessGroup shutdown hooks and never invokes
    collective SHMEM barriers or release calls during ``atexit`` (avoiding cross-rank hangs when
    ranks terminate asymmetrically). Callers must invoke ``MegaKda.release_resources()`` explicitly
    in a rank-coordinated lifecycle stage before ``dist.destroy_process_group()``.
    """

    def __init__(self) -> None:
        """Initialize the local diagnostic registry."""
        self._installed = False
        self._pools: list[_SharedKdaPool] = []

    def register(self, pool: _SharedKdaPool) -> None:
        """Track an active SHMEM-backed pool in deterministic registration order."""
        self._install()
        if pool not in self._pools:
            self._pools.append(pool)

    def unregister(self, pool: _SharedKdaPool) -> None:
        """Stop tracking a pool after it has cleanly released SHMEM."""
        if pool in self._pools:
            self._pools.remove(pool)

    def active_count(self) -> int:
        """Return the number of active SHMEM references owned by MegaKda pools."""
        return len(self._pools)

    def is_registered(self, pool: _SharedKdaPool) -> bool:
        """Return True when the given backing pool is currently registered."""
        return pool in self._pools

    def _at_exit(self) -> None:
        """Emit a local-only diagnostic warning if SHMEM pools remain open at process exit."""
        with _SHARED_POOLS_LOCK:
            count = len(self._pools)
        if count > 0:
            _LOGGER.warning(
                "Process exiting with %d unreleased MegaKda SHMEM pool(s); call "
                "MegaKda.release_resources() explicitly before dist.destroy_process_group() "
                "for coordinated collective SHMEM cleanup.",
                count,
            )

    def _install(self) -> None:
        """Register the local process-exit diagnostic hook once."""
        if self._installed:
            return
        atexit.register(self._at_exit)
        self._installed = True


_KDA_CLEANUP = _KdaCleanupRegistry()


def _probe_shmem_state(shmem_mod: Any) -> tuple[bool, int, int, int]:
    """Return (ok, reference_count, active_heap_bytes, remaining_bytes) from shmem.debug_state()."""
    try:
        state = shmem_mod.debug_state()
    except Exception:  # pylint: disable=broad-exception-caught
        return False, 0, 0, 0
    if not isinstance(state, dict):
        return False, 0, 0, 0
    ref_count = int(state.get("reference_count") or 0)
    config = state.get("config") or {}
    heap_bytes = int(config.get("heap_size_bytes") or 0)
    remaining = int(state.get("remaining_bytes") or 0)
    return True, ref_count, heap_bytes, remaining


def _query_active_shmem_heap(shmem_mod: Any) -> tuple[int, int, int]:
    """Return (reference_count, active_heap_bytes, remaining_bytes) from shmem.debug_state()."""
    ok, ref_count, heap_bytes, remaining = _probe_shmem_state(shmem_mod)
    if not ok:
        return 0, 0, 0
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


def sync_cp_shmem_preflight(
    cp_group: Any,
    device: torch.device,
    *,
    probe_ok: bool,
    has_external: bool,
    same_root: bool,
    heap_insufficient: bool,
) -> tuple[bool, bool, bool, bool]:
    """Collectively reduce local SHMEM preflight flags across all ranks in cp_group.

    Ensures every rank in ``cp_group`` observes identical preflight outcomes even when only a
    subset of ranks holds an external SHMEM reference, has a root/heap mismatch, or fails probing.

    Args:
        cp_group: Context-parallel process group.
        device: Device for the collective flag tensor.
        probe_ok: Whether local SHMEM state probing succeeded.
        has_external: Whether an external SHMEM owner is active locally.
        same_root: Whether the active SHMEM root group matches ``cp_group`` locally.
        heap_insufficient: Whether the active SHMEM heap is smaller than requested locally.

    Returns:
        Tuple ``(any_probe_err, any_external, any_root_mismatch, any_heap_shortfall)``.
    """
    local_flags = [int(not probe_ok), int(has_external), int(not same_root), int(heap_insufficient)]
    if dist.is_initialized():
        flag_dev = device if device.type == "npu" else torch.device("cpu")
        tensor = torch.tensor(local_flags, dtype=torch.int32, device=flag_dev)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=cp_group)
        reduced = [int(v) for v in tensor.cpu().tolist()]
        return bool(reduced[0]), bool(reduced[1]), bool(reduced[2]), bool(reduced[3])
    return bool(local_flags[0]), bool(local_flags[1]), bool(local_flags[2]), bool(local_flags[3])


def probe_external_shmem_owner(
    pool: MegaKdaResourcePool | None,
    cp_group: Any,
    shmem_mod: Any = None,
) -> tuple[bool, bool, bool, int]:
    """Check whether another subsystem (e.g. MegaMoeExperts) already owns the SHMEM Runtime.

    Args:
        pool: Optional MegaKdaResourcePool handle owned by the caller.
        cp_group: Context-parallel process group that MegaKda would use.
        shmem_mod: Optional SHMEM module override for unit testing.

    Returns:
        Tuple ``(probe_ok, has_external_owner, same_root_group, active_heap_bytes)``.
    """
    if shmem_mod is None:
        try:
            from hyper_multicore import shmem as shmem_mod  # pylint: disable=import-outside-toplevel
        except Exception:  # pylint: disable=broad-exception-caught
            return False, False, True, 0

    ok, ref_count, active_heap, _ = _probe_shmem_state(shmem_mod)
    if not ok:
        return False, False, True, 0
    with _SHARED_POOLS_LOCK:
        kda_refs = _KDA_CLEANUP.active_count()
        if (
            pool is not None
            and pool.shmem_acquired
            and not _KDA_CLEANUP.is_registered(pool._shared)  # pylint: disable=protected-access
        ):
            kda_refs += 1
    if ref_count <= kda_refs:
        return True, False, True, active_heap

    active_ranks = _query_active_shmem_root_ranks(shmem_mod)
    requested_ranks = _resolve_requested_shmem_ranks(shmem_mod, cp_group)
    same_root = True
    if active_ranks is not None and requested_ranks is not None:
        same_root = requested_ranks == active_ranks
    return True, True, same_root, active_heap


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
        self._broken = False
        self._cache: OrderedDict[tuple[int, int, int, int], MegaKdaBuffers] = OrderedDict()

    @property
    def cached_buffers(self) -> tuple[MegaKdaBuffers, ...]:
        """Snapshot the entries in eviction order without exposing the mutable cache."""
        with _SHARED_POOLS_LOCK:
            return tuple(self._cache.values())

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
            evict_key = next((k for k, v in self._cache.items() if v.active_launches == 0), None)
            if evict_key is None:
                return
            evicted = self._cache.pop(evict_key)
            self._free_entry(evicted)

    @staticmethod
    def _validate_heap_states(states: list[tuple], key: tuple[int, ...], keys: set, req_bytes: int) -> None:
        """Require all ranks to agree on the requested key and have sufficient heap capacity."""
        if any(request != key or set(order) != keys for request, order, *_ in states):
            raise RuntimeError("MegaKda SHMEM cache or requested shape differs across CP ranks")
        if any(refs <= 0 or size < req_bytes for _, _, _, refs, size, _ in states):
            raise RuntimeError("MegaKda SHMEM heap unavailable or too small on a CP rank")

    def _check_shmem_attachment(self, ref_count: int) -> None:
        """Reject partially attached CP groups before acquiring another reference."""
        attached = _collective.exchange(
            ref_count > 0, group=self.cp_group, failure_prefix="MegaKda SHMEM root preflight",
        )
        if any(attached) and not all(attached):
            raise RuntimeError("Inconsistent existing SHMEM runtimes across CP ranks")

    def _reserve_symmetric_space(self, shmem_mod: Any, key: tuple[int, ...], req_bytes: int) -> None:
        """Choose a common idle entry on cache misses, including when local LRU orders differ."""
        while True:
            refs, heap, remaining = _query_active_shmem_heap(shmem_mod)
            idle = tuple(k for k, v in self._cache.items() if not v.active_launches)
            states = _collective.exchange(
                (key, tuple(self._cache), idle, refs, heap, remaining),
                group=self.cp_group, failure_prefix="MegaKda SHMEM eviction preflight",
            )
            keys = set(self._cache)
            self._validate_heap_states(states, key, keys, req_bytes)

            available = min(state[-1] for state in states)
            # Allow for allocator padding when there is reclaimable space.
            if len(keys) < _MAX_CACHED_SHAPES and available >= req_bytes + 1024 * 1024:
                return
            victim = next((k for k in states[0][1] if all(k in state[2] for state in states)), None)
            if victim is None:
                if len(keys) < _MAX_CACHED_SHAPES and available >= req_bytes:
                    return
                raise RuntimeError(f"No common idle MegaKda entry, remaining={available}, required={req_bytes}")
            self._broken = True
            self._free_entry(self._cache[victim])
            self._broken = False
            del self._cache[victim]

    def _allocate_symmetric(self, shmem_mod: Any, count: int, dtype: torch.dtype, name: str) -> torch.Tensor:
        """Advance to the next collective only after all ranks returned a tensor."""
        result = None

        def allocate() -> None:
            """Allocate the symmetric buffer on this rank."""
            nonlocal result
            result = shmem_mod.empty((count,), dtype=dtype)

        try:
            _collective.collective_call(allocate, stage=f"MegaKda {name} allocation", group=self.cp_group)
        except _collective.CollectiveConvergenceError:
            self._broken = True
            raise
        except RuntimeError:
            # A native allocation may exist on just a subset of ranks. Neither a
            # one-sided free nor a final release is safe for that communicator.
            self._broken = True
            completed = _collective.exchange(
                result is not None, group=self.cp_group, failure_prefix="MegaKda allocation rollback",
            )
            if any(completed):
                raise RuntimeError(f"Inconsistent MegaKda {name} allocation, restart the worker group") from None
            self._broken = False
            raise
        return result

    def _check_usable(self) -> None:
        if self._broken:
            raise RuntimeError("MegaKda SHMEM state is indeterminate, restart the worker group")

    def validate_shmem_preflight(
        self,
        shmem_mod: Any,
        req_bytes: int,
        *,
        allow_external_share: bool,
    ) -> tuple[int, int]:
        """Collectively validate SHMEM state across cp_group before calling shmem.acquire()."""
        ok, ref_count, active_heap, remaining = _probe_shmem_state(shmem_mod)
        has_external = ok and ref_count > _KDA_CLEANUP.active_count()
        same_root = True
        active_ranks = _query_active_shmem_root_ranks(shmem_mod) if ref_count > 0 else None
        requested_ranks = _resolve_requested_shmem_ranks(shmem_mod, self.cp_group) if ref_count > 0 else None
        if active_ranks is not None and requested_ranks is not None:
            same_root = requested_ranks == active_ranks
        heap_insufficient = ok and ref_count > 0 and min(active_heap, remaining) < req_bytes

        any_probe_err, any_external, any_root_mismatch, any_heap_shortfall = sync_cp_shmem_preflight(
            self.cp_group,
            self.device,
            probe_ok=ok,
            has_external=has_external,
            same_root=same_root,
            heap_insufficient=heap_insufficient,
        )
        if any_probe_err:
            raise RuntimeError(
                "Failed to query active SHMEM runtime state on one or more CP ranks; "
                "aborting MegaKda SHMEM acquisition uniformly across cp_group."
            )
        if any_root_mismatch:
            raise RuntimeError(
                f"Cannot acquire MegaKda SHMEM on cp_group ranks {requested_ranks} while an active "
                f"SHMEM Runtime is bound to ranks {active_ranks}; use cp_mode='ulysses' "
                "to coexist without SHMEM or align the process groups."
            )
        self._check_shmem_attachment(ref_count)

        if any_external and not allow_external_share:
            raise RuntimeError(
                "An external SHMEM Runtime owner (e.g. MegaMoeExperts) is active on at least one CP rank; "
                "cp_mode='auto' refuses to attach a second SHMEM reference that would block shmem._restart(). "
                "Use a Ulysses-compatible (num_heads, cp_size) or explicitly set cp_mode='allgather'/'prefix_sum' "
                "only when sharing a fixed-size SHMEM heap without dynamic growth."
            )
        if any_heap_shortfall:
            raise RuntimeError(
                f"Insufficient SHMEM on a CP rank (local heap={active_heap}, remaining={remaining} bytes) for "
                f"MegaKda requirement ({req_bytes} bytes); use cp_mode='ulysses' or increase SHMEM heap size."
            )
        if any_external:
            warnings.warn(
                "MegaKda is attaching to an active SHMEM Runtime owned by another component "
                "(e.g. MegaMoeExperts). While MegaKda holds a SHMEM reference (reference_count > 1), "
                "dynamic SHMEM growth via shmem._restart() is disabled; use cp_mode='ulysses' or "
                "release MegaKda resources before resizing SHMEM.",
                RuntimeWarning,
                stacklevel=4,
            )
        return ref_count, active_heap

    def _ensure_shmem_acquired(
        self,
        shmem_mod: Any,
        req_bytes: int,
        init_heap_bytes: int,
        *,
        allow_external_share: bool = True,
    ) -> bool:
        """Acquire or validate the active SHMEM heap; return True when acquired on this call."""
        if not self._shmem_acquired:
            ref_count, active_heap = self.validate_shmem_preflight(
                shmem_mod, req_bytes, allow_external_share=allow_external_share,
            )
            if ref_count > 0:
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
        key: tuple[int, int, int, int],
        *,
        allow_external_share: bool,
    ) -> MegaKdaBuffers:
        """Prepare local storage and publish one symmetric cache entry across the CP group."""
        from hyper_multicore import shmem  # pylint: disable=import-outside-toplevel

        send_bytes, recv_bytes, ev_elems, diag_elems = key
        diag_buf: torch.Tensor

        def prepare_diagnostic() -> None:
            """Reserve local diagnostics before any shared allocation."""
            nonlocal diag_buf
            diag_buf = torch.zeros((diag_elems,), dtype=torch.int32, device=self.device)

        # A local allocation failure must stop every peer before eviction or SHMEM acquisition.
        _collective.collective_call(prepare_diagnostic, stage="MegaKda diagnostic allocation", group=self.cp_group)
        request = (key, self._shmem_acquired, self._shmem_heap_bytes, allow_external_share)
        requests = _collective.exchange(
            request, group=self.cp_group, failure_prefix="MegaKda SHMEM request preflight",
        )
        if any(other != request for other in requests):
            raise RuntimeError("Inconsistent MegaKda SHMEM requests across CP ranks")
        req_bytes = send_bytes + recv_bytes + ev_elems * 4
        init_heap_bytes = _align_up(req_bytes + 32 * 1024 * 1024, 64 * 1024 * 1024)
        acquired_here = self._ensure_shmem_acquired(
            shmem, req_bytes, init_heap_bytes, allow_external_share=allow_external_share,
        )
        if not acquired_here:
            self._reserve_symmetric_space(shmem, key, req_bytes)

        allocated: list[torch.Tensor] = []
        try:
            send_buf = self._allocate_symmetric(shmem, send_bytes, torch.uint8, "send")
            allocated.append(send_buf)
            recv_buf = self._allocate_symmetric(shmem, recv_bytes, torch.uint8, "recv")
            allocated.append(recv_buf)
            ev_buf = self._allocate_symmetric(shmem, ev_elems, torch.int32, "event")
            allocated.append(ev_buf)

            def publish() -> None:
                """Initialize event counters and commit the new cache entry."""
                ev_buf.zero_()
                _sync_device(self.device)
                self._cache[key] = MegaKdaBuffers(send_buf, recv_buf, ev_buf, diag_buf)
                if acquired_here:
                    _KDA_CLEANUP.register(self)

            # The pool lock keeps the entry private until every peer has committed it.
            _collective.collective_call(publish, stage="MegaKda buffer initialization", group=self.cp_group)
            shmem.host_barrier()
        except _collective.CollectiveConvergenceError:
            self._broken = True
            raise
        except Exception:
            if self._broken:
                raise
            self._cache.pop(key, None)
            self._broken = True
            for tensor in reversed(allocated):
                _collective.collective_call(
                    lambda buf=tensor: shmem.free(buf), stage="MegaKda SHMEM rollback", group=self.cp_group,
                )
            if acquired_here:
                shmem.release()
                self._shmem_acquired = False
                self._shmem_heap_bytes = 0
                _KDA_CLEANUP.unregister(self)
            self._broken = False
            raise

        return self._cache[key]

    def get(
        self,
        spec: MegaKdaScheduleSpec,
        event_capacity: int,
        *,
        allow_external_share: bool = True,
    ) -> MegaKdaBuffers:
        """Fetch or allocate reusable buffers matching the schedule requirements."""
        self._check_usable()
        send_bytes, recv_bytes = compute_comm_buffer_bytes(spec)
        ev_elems = compute_event_elements(spec, event_capacity)
        diag_elems = _DEFAULT_DIAG_ELEMS
        key = (send_bytes, recv_bytes, ev_elems, diag_elems)

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        with torch.inference_mode(False):
            if self.cp_size > 1:
                return self._allocate_shmem_buffers(key, allow_external_share=allow_external_share)

            self._evict_idle_if_needed()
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
        self._check_usable()
        if any(bufs.active_launches > 0 for bufs in self._cache.values()):
            raise RuntimeError("Cannot release MegaKda resources during a kernel launch")
        cached = [self._cache[k] for k in sorted(self._cache)]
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
        self._pending_graphs: weakref.WeakSet = weakref.WeakSet()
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
    def cached_buffers(self) -> tuple[MegaKdaBuffers, ...]:
        """Inspect the buffer identities shared by handles on this device and group."""
        return self._shared.cached_buffers

    @property
    def shmem_acquired(self) -> bool:
        """Return True when the backing pool currently holds an active SHMEM reference."""
        return self._shared._shmem_acquired  # pylint: disable=protected-access

    def get(
        self,
        spec: MegaKdaScheduleSpec,
        event_capacity: int = 256,
        *,
        allow_external_share: bool = True,
    ) -> MegaKdaBuffers:
        """Return reusable communication and synchronization buffers for one schedule.

        Args:
            spec: Resolved MegaKda schedule specification.
            event_capacity: Minimum baseline event element count.
            allow_external_share: Whether attaching to an active external SHMEM Runtime is allowed.

        Returns:
            MegaKdaBuffers bundle ready for kernel launch.
        """
        with _SHARED_POOLS_LOCK:
            if self._released:
                raise RuntimeError("MegaKdaResourcePool has already been released")
            return self._shared.get(spec, event_capacity, allow_external_share=allow_external_share)

    def track_graph(self, ctx: Any) -> None:
        """Keep this handle valid until autograd frees or discards the graph."""
        with _SHARED_POOLS_LOCK:
            if self._released:
                raise RuntimeError("MegaKdaResourcePool has already been released")
            self._pending_graphs.add(ctx)

    def release_graph(self, ctx: Any) -> None:
        """Drop only the local reference. Collective cleanup belongs to release()."""
        with _SHARED_POOLS_LOCK:
            self._pending_graphs.discard(ctx)

    def begin_launch(self, bufs: MegaKdaBuffers) -> None:
        """Increment the active launch count for a buffer entry."""
        with _SHARED_POOLS_LOCK:
            bufs.active_launches += 1

    def end_launch(self, bufs: MegaKdaBuffers) -> None:
        """Decrement the active launch count for a buffer entry."""
        with _SHARED_POOLS_LOCK:
            if bufs.active_launches > 0:
                bufs.active_launches -= 1

    def release(self) -> None:
        """Detach this handle and free SHMEM resources when the last handle releases."""
        with _SHARED_POOLS_LOCK:
            if self._released:
                return
            pending = bool(self._pending_graphs)
            if self.cp_size > 1 and self.shmem_acquired:
                states = _collective.exchange(
                    (pending, self._shared.refcount), group=self.cp_group,
                    failure_prefix="MegaKda resource release preflight",
                )
                if any(count != self._shared.refcount for _, count in states):
                    raise RuntimeError("MegaKda shared pool reference counts differ across CP ranks")
                pending = any(active for active, _ in states)
            if pending:
                raise RuntimeError("Cannot release MegaKda resources while backward graphs are pending")
            if self._shared.refcount <= 1:
                self._shared.close()
                self._shared.refcount = 0
                if self.share_pool:
                    _SHARED_POOLS.pop(self._key, None)
                self._released = True
                return
            self._shared.refcount -= 1
            self._released = True

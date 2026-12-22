# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Built-in SHMEM symmetric buffer pool and global->local varlen slicing for CP PrefixSum."""
from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Sequence

import torch
import torch.distributed as dist

from hyper_multicore import _collective
from .plan_950 import CpPolicy

from .workspace import compute_cp_comm_bytes


_MAX_GENERATION = (1 << 31) - 1


@dataclass
class _CpBuffers:
    send: torch.Tensor
    recv: torch.Tensor
    stream: int
    policy: CpPolicy
    halo_generations: dict[str, int] = field(default_factory=dict)


class FsCpShmemPool:
    """One ordered stream per symmetric layout. All peers enter in the same order."""

    _pools: dict[tuple[Any, int], _CpBuffers] = {}
    _acquired_groups: set[Any] = set()
    _gen_counters: dict[tuple[Any, int, str], int] = {}
    _lock = RLock()

    @staticmethod
    def _key(num_heads: int, group: Any) -> tuple[Any, int]:
        # Hold the actual group for the full lifetime of the symmetric allocation.
        return (dist.group.WORLD if group is None else group, num_heads)

    @classmethod
    def _reset(cls, key: tuple[Any, int], pool: _CpBuffers) -> None:
        from hyper_multicore import shmem

        # No remote writer can reuse a bank until all participants have drained.
        torch.npu.synchronize(pool.recv.device)
        shmem.host_barrier()
        pool.recv.zero_()  # both directions, both banks, data signals and ACKs
        torch.npu.synchronize(pool.recv.device)
        shmem.host_barrier()
        pool.halo_generations.clear()
        for direction in ("fwd", "bwd"):
            cls._gen_counters.pop((*key, direction), None)

    @classmethod
    @contextmanager
    def generation(cls, num_heads: int, group: Any, pool: _CpBuffers, direction: str):
        """Commit a generation only after the operator has been enqueued."""
        with cls._lock:
            key = cls._key(num_heads, group)
            if cls._pools.get(key) is not pool or direction not in ("fwd", "bwd"):
                raise RuntimeError("Invalid or released MegaKda communication pool")
            counter = (*key, direction)
            if cls._gen_counters.get(counter, 0) >= _MAX_GENERATION:
                cls._reset(key, pool)
            gen = cls._gen_counters.get(counter, 0) + 1
            yield gen
            cls._gen_counters[counter] = gen

    @classmethod
    @contextmanager
    def submission(
        cls, num_heads: int, group: Any, pool: _CpBuffers, direction: str,
        subtasks: torch.Tensor, indices: torch.Tensor | None, halo_index: int | None,
    ):
        """Patch state and convolution epochs on the launch stream, committing both on success."""
        with cls.generation(num_heads, group, pool, direction) as gen:
            if indices is not None:
                subtasks.index_fill_(0, indices, gen)
            # Attention-only calls advance the state protocol but never send a halo
            # or its ACK. Reusing their epoch here could wait forever for gen - 2.
            if halo_index is not None:
                halo_gen = pool.halo_generations.get(direction, 0) + 1
                if halo_gen != gen:
                    subtasks.index_fill_(0, indices.narrow(0, halo_index, 1), halo_gen)
            yield
            if halo_index is not None:
                pool.halo_generations[direction] = halo_gen

    @classmethod
    def get_buffers(cls, num_heads: int, cp_group: Any, device: torch.device, policy: CpPolicy) -> _CpBuffers:
        from hyper_multicore import shmem

        group, heads = key = cls._key(num_heads, cp_group)
        stream = torch.accelerator.current_stream(device.index).stream_id
        with cls._lock:
            pool = cls._pools.get(key)
            if pool is not None:
                if pool.recv.device != device or pool.stream != stream:
                    raise RuntimeError("Shared MegaKda CP buffers require one device and stream")
                if pool.policy != policy:
                    raise RuntimeError(
                        "Change cp_mode or reduce_param_grads only after collectively calling FsCpShmemPool.release_all()"
                    )
                return pool

            # Exchange configuration only on allocation, never on the per-layer hot path.
            signature = (heads, policy.state, policy.parameters)
            peers = _collective.exchange(signature, group=group, failure_prefix="MegaKda CP policy")
            if any(peer != signature for peer in peers):
                raise RuntimeError(f"MegaKda CP peers disagree on layout or protocol: {peers}")
            send_bytes, recv_bytes = compute_cp_comm_bytes(heads)
            first = group not in cls._acquired_groups
            if first:
                align = 64 * 1024 * 1024
                req = (send_bytes + recv_bytes) * 2 + 32 * 1024 * 1024
                heap_bytes = max(512 * 1024 * 1024, ((req + align - 1) // align) * align)
                shmem.acquire(root_group=group, heap_size_bytes=heap_bytes)
                cls._acquired_groups.add(group)

            def validate_layout() -> None:
                if first:
                    # Peer signals and multi-AIV puts require MTE on every link.
                    shmem.require_mte_peers(device)
                # Reject impossible layouts before allocating either half. Alignment and
                # fragmentation can still make a later allocation fail, so keep rollback.
                available = shmem.debug_state()["remaining_bytes"]
                required = send_bytes + recv_bytes
                if available is None or required > available:
                    raise RuntimeError(
                        f"Insufficient SHMEM for MegaKda H={heads}: required={required}, remaining={available}. "
                        "Finish outstanding steps and collectively release unused layouts before retrying."
                    )

            allocated = []
            try:
                _collective.collective_call(validate_layout, group=group, stage="MegaKda CP layout validation")
                for size in (send_bytes, recv_bytes):
                    allocated.append(shmem.empty((size,), dtype=torch.uint8))
                send, recv = allocated
                send.zero_()
                recv.zero_()
                torch.npu.synchronize(device)
                shmem.host_barrier()
            except Exception:
                torch.npu.synchronize(device)
                for tensor in reversed(allocated):
                    shmem.free(tensor)
                if first:
                    shmem.release()
                    cls._acquired_groups.remove(group)
                raise
            pool = _CpBuffers(send, recv, stream, policy)
            cls._pools[key] = pool
            return pool

    @classmethod
    def release_all(cls) -> None:
        """Collectively drain and free all layouts before destroying the process group."""
        from hyper_multicore import shmem

        with cls._lock:
            if cls._pools:
                for device in {pool.recv.device for pool in cls._pools.values()}:
                    torch.npu.synchronize(device)
                shmem.host_barrier()
            for key, pool in list(cls._pools.items()):
                shmem.free(pool.send)
                shmem.free(pool.recv)
                del cls._pools[key]
            cls._gen_counters.clear()
            for group in list(cls._acquired_groups):
                shmem.release()
                cls._acquired_groups.remove(group)


def state_document_spans(cu: Sequence[int] | None, length: int, rank: int) -> tuple[tuple[int, int], ...] | None:
    """Half-open rank spans for documents crossing either edge of a validated local slice."""
    if cu is None:
        return None
    spans = []
    for edge in (rank * length, (rank + 1) * length):
        i = bisect_left(cu, edge)
        if cu[i] != edge:
            span = (cu[i - 1] // length, (cu[i] - 1) // length + 1)
            if not spans or spans[-1] != span:
                spans.append(span)
    return tuple(spans)


def slice_global_cu_seqlens(
    cu_seqlens: Sequence[int] | None,
    *,
    seq_local: int,
    cp_size: int,
    cp_rank: int,
    with_convolution: bool = True,
) -> tuple[tuple[int, ...] | None, bool, bool, bool]:
    """Slice global cu_seqlens for rank `cp_rank` and return (local_cu, has_in_prefix, has_out_suffix, zero_trans).

    Supports:
      - Dense (`cu_seqlens is None`): single global sequence of length `cp_size * seq_local`.
      - Global varlen (`cu_seqlens[-1] == cp_size * seq_local`): arbitrary non-64-aligned packed documents.
    """
    if seq_local <= 0 or cp_size <= 0 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP parameters: seq_local={seq_local}, cp_size={cp_size}, cp_rank={cp_rank}")

    # A width-4 causal convolution exchanges three historical tokens with one peer.
    if with_convolution and cp_size > 1 and seq_local < 3:
        raise ValueError(f"CP one-hop convolution requires seq_local >= 3, got {seq_local}")

    if cp_size == 1:
        cu_t = tuple(int(x) for x in cu_seqlens) if cu_seqlens is not None else None
        if cu_t is not None:
            if len(cu_t) < 2 or cu_t[0] != 0 or cu_t[-1] != seq_local or any(
                cu_t[i] >= cu_t[i + 1] for i in range(len(cu_t) - 1)
            ):
                raise ValueError(f"Invalid CP=1 cu_seqlens for seq_local={seq_local}: {cu_t}")
        return cu_t, False, False, True

    if cu_seqlens is None:
        has_in = cp_rank > 0
        has_out = (cp_rank + 1) < cp_size
        zero_trans = (not has_in) or (not has_out)
        return None, has_in, has_out, zero_trans

    cu_list = [int(x) for x in cu_seqlens]
    global_len = cp_size * seq_local
    if (
        len(cu_list) < 2
        or cu_list[0] != 0
        or cu_list[-1] != global_len
        or any(cu_list[i] >= cu_list[i + 1] for i in range(len(cu_list) - 1))
    ):
        raise ValueError(
            f"CP={cp_size} expects strictly increasing global cu_seqlens [0, ..., {global_len}], got {cu_list}"
        )

    g0 = cp_rank * seq_local
    g1 = g0 + seq_local
    cu_set = set(cu_list)
    inner = [b - g0 for b in cu_list if g0 < b < g1]
    local_cu = tuple([0, *inner, seq_local])
    has_in = (cp_rank > 0) and (g0 not in cu_set)
    has_out = ((cp_rank + 1) < cp_size) and (g1 not in cu_set)
    # Transition M_r is 0 if any document resets inside this rank, or if rank doesn't bridge in->out.
    zero_trans = (len(inner) > 0) or (not has_in) or (not has_out)
    return local_cu, has_in, has_out, zero_trans

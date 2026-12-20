# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Built-in SHMEM symmetric buffer pool and global->local varlen slicing for CP PrefixSum."""
from __future__ import annotations

from typing import Any, Sequence
import torch

from .workspace import compute_cp_comm_bytes


class FsCpShmemPool:
    """Process-cached symmetric SHMEM buffers backed directly by built-in hyper_multicore.shmem."""

    _pools: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    _acquired_groups: set[int] = set()
    _gen_counters: dict[tuple[int, int, str], int] = {}

    @classmethod
    def next_gen(cls, num_heads: int, cp_group: Any, direction: str) -> int:
        """Return strictly monotonic per-(cp_group, num_heads, direction) generation (>= 1)."""
        gid = id(cp_group) if cp_group is not None else 0
        key = (gid, int(num_heads), str(direction))
        val = cls._gen_counters.get(key, 0) + 1
        cls._gen_counters[key] = val
        return val

    @classmethod
    def get_buffers(
        cls,
        num_heads: int,
        cp_group: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import hyper_multicore.shmem as shmem

        gid = id(cp_group) if cp_group is not None else 0
        key = (gid, int(num_heads))
        cached = cls._pools.get(key)
        if cached is not None:
            return cached

        send_bytes, recv_bytes = compute_cp_comm_bytes(num_heads)
        if gid not in cls._acquired_groups:
            # Align symmetric heap to 64 MiB granularity (required by HYBM VMM large-page segments)
            align = 64 * 1024 * 1024
            req = (send_bytes + recv_bytes) * 2 + 32 * 1024 * 1024
            heap_bytes = max(512 * 1024 * 1024, ((req + align - 1) // align) * align)
            shmem.acquire(root_group=cp_group, heap_size_bytes=heap_bytes)
            cls._acquired_groups.add(gid)

        send_buf = shmem.empty((send_bytes,), dtype=torch.uint8)
        recv_buf = shmem.empty((recv_bytes,), dtype=torch.uint8)
        send_buf.zero_()
        recv_buf.zero_()
        torch.npu.synchronize(device)
        shmem.host_barrier()
        cls._pools[key] = (send_buf, recv_buf)
        return send_buf, recv_buf

    @classmethod
    def release_all(cls) -> None:
        """Free all symmetric SHMEM buffers and release SHMEM handles before dist.destroy_process_group()."""
        if not cls._pools and not cls._acquired_groups:
            return
        import hyper_multicore.shmem as shmem

        for send_buf, recv_buf in list(cls._pools.values()):
            shmem.free(send_buf)
            shmem.free(recv_buf)
        cls._pools.clear()
        cls._gen_counters.clear()
        n_groups = len(cls._acquired_groups)
        cls._acquired_groups.clear()
        for _ in range(n_groups):
            shmem.release()


def slice_global_cu_seqlens(
    cu_seqlens: Sequence[int] | None,
    *,
    seq_local: int,
    cp_size: int,
    cp_rank: int,
) -> tuple[tuple[int, ...] | None, bool, bool, bool]:
    """Slice global cu_seqlens for rank `cp_rank` and return (local_cu, has_in_prefix, has_out_suffix, zero_trans).

    Supports:
      - Dense (`cu_seqlens is None`): single global sequence of length `cp_size * seq_local`.
      - Global varlen (`cu_seqlens[-1] == cp_size * seq_local`): arbitrary non-64-aligned packed documents.
    """
    if seq_local <= 0 or cp_size <= 0 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP parameters: seq_local={seq_local}, cp_size={cp_size}, cp_rank={cp_rank}")

    # A width-4 causal convolution exchanges three historical tokens with one peer.
    if cp_size > 1 and seq_local < 3:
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

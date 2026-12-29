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
"""Byte sizes and event counts for the MegaKDA buffer layouts."""
from __future__ import annotations

from functools import lru_cache

from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    MegaKdaScheduleSpec,
)

ALIGN_BYTES = 512


def _align_up(value: int, alignment: int = ALIGN_BYTES) -> int:
    """Round value up to the next multiple of alignment."""
    return ((value + alignment - 1) // alignment) * alignment


@lru_cache(maxsize=128)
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


@lru_cache(maxsize=128)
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


@lru_cache(maxsize=128)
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

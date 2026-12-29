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
"""Build and cache document metadata for the local CP rank."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from numbers import Integral
import threading
from typing import Any

import numpy as np
import torch

from hyper_multicore.modules.mega_kda.align import clear_local_varlen_meta_cache, pack_varlen_token_metadata
from hyper_multicore.modules.mega_kda.check import normalize_boundaries

_VARLEN_CACHE_LOCK = threading.Lock()
_GLOBAL_VARLEN_META_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
_GLOBAL_VARLEN_META_CACHE_MAX = 64


def clear_varlen_meta_cache() -> None:
    """Clear the process-wide packed variable-length metadata cache."""
    with _VARLEN_CACHE_LOCK:
        _GLOBAL_VARLEN_META_CACHE.clear()
    clear_local_varlen_meta_cache()


def _normalize_cu_seqlens(
    cu_seqlens: torch.Tensor | Sequence[int] | None,
    cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
    seq_full: int,
) -> tuple[int, ...] | None:
    """Validate and deduplicate global cumulative sequence lengths."""
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    if src is None:
        return None
    if isinstance(src, torch.Tensor):
        if src.ndim != 1:
            raise ValueError("cu_seqlens must be a one-dimensional tensor")
        if src.dtype not in (torch.int32, torch.int64):
            raise TypeError("cu_seqlens must have int32 or int64 dtype")
        return normalize_boundaries(tuple(src.detach().cpu().tolist()), seq_full)
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in src):
        raise TypeError("cu_seqlens must contain integer token offsets")
    return normalize_boundaries(tuple(map(int, src)), seq_full)


def build_varlen_meta(
    cu_tuple: tuple[int, ...],
    seq_local: int,
    cp_rank: int,
    cp_size: int,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build compact uint32 (stored as int32) varlen metadata tensor for this rank.

    Args:
        cu_tuple: Strictly increasing global cumulative sequence boundaries.
        seq_local: Local sequence length on this rank.
        cp_rank: Current context-parallel rank index.
        cp_size: Context-parallel world size.
        chunk_size: Recurrence chunk length.
        device: Target device for the packed metadata tensor.

    Returns:
        1D int32 tensor containing token-level and chunk-level document boundary bitfields.
    """
    if cp_size <= 0 or not 0 <= cp_rank < cp_size:
        raise ValueError(f"Invalid CP rank/size: cp_rank={cp_rank}, cp_size={cp_size}")
    global_start = cp_rank * seq_local
    num_chunks = seq_local // chunk_size
    nc_aligned = (num_chunks + 7) & ~7
    total_elems = (seq_local + nc_aligned + 15) & ~15

    cu_arr = np.asarray(cu_tuple, dtype=np.int64)
    g_coords = np.arange(global_start - 1, global_start + seq_local, dtype=np.int64)
    doc_ids = np.searchsorted(cu_arr, g_coords, side="right") - 1
    if global_start == 0:
        doc_ids[0] = -1

    doc_cur = doc_ids[1:]
    doc_starts = cu_arr[doc_cur]
    doc_ends = cu_arr[doc_cur + 1]
    g_cur = g_coords[1:]

    fwd_valid = np.minimum(3, g_cur - doc_starts).astype(np.uint32)
    bwd_valid = np.minimum(3, (doc_ends - 1) - g_cur).astype(np.uint32)
    is_doc_start = (g_cur == doc_starts).astype(np.uint32)

    doc_2d = doc_cur.reshape(num_chunks, chunk_size)
    prev_doc = doc_ids[:-1:chunk_size]
    first_doc = doc_2d[:, 0]
    last_doc = doc_2d[:, -1]

    is_first_seg = (doc_2d == prev_doc[:, None]).reshape(seq_local).astype(np.uint32)
    is_last_seg = (doc_2d == last_doc[:, None]).reshape(seq_local).astype(np.uint32)
    rev_halo_valid = np.zeros(seq_local, dtype=np.uint32)
    if cp_rank > 0 and seq_local >= 3:
        rev_halo_valid[:3] = (doc_cur[:3] == doc_ids[0]).astype(np.uint32)

    carry_h = (last_doc == prev_doc).astype(np.uint32)
    has_internal = (first_doc != last_doc).astype(np.uint32)
    has_any_first = (first_doc == prev_doc).astype(np.uint32)

    base_bits = (
        fwd_valid
        | (bwd_valid << 2)
        | (is_first_seg << 4)
        | (is_last_seg << 5)
        | (is_doc_start << 6)
        | (rev_halo_valid << 7)
    )
    tok_meta, mixed_diag16 = pack_varlen_token_metadata(
        doc_2d, doc_starts, doc_ends, base_bits, has_internal,
        seq_local, num_chunks, chunk_size, global_start=global_start,
    )
    chunk_meta = carry_h | (has_internal << 1) | (has_any_first << 2) | (mixed_diag16 << 4)

    packed = np.zeros(total_elems, dtype=np.uint32)
    packed[:seq_local] = tok_meta
    packed[seq_local : seq_local + num_chunks] = chunk_meta
    # Synchronous copy avoids host-memory lifetime races with unpinned numpy buffers.
    with torch.inference_mode(False):
        return torch.from_numpy(packed.view(np.int32)).to(device=device)


def cached_varlen_meta(
    cu_tuple: tuple[int, ...], seq_local: int, cp_rank: int, cp_size: int, chunk_size: int, device: torch.device,
) -> torch.Tensor:
    """Reuse packed metadata on an explicitly indexed device."""
    key = (cu_tuple, seq_local, cp_rank, cp_size, chunk_size, str(device))
    with _VARLEN_CACHE_LOCK:
        cached = _GLOBAL_VARLEN_META_CACHE.get(key)
        if cached is not None:
            _GLOBAL_VARLEN_META_CACHE.move_to_end(key)
            return cached
    meta = build_varlen_meta(cu_tuple, seq_local, cp_rank, cp_size, chunk_size, device)
    with _VARLEN_CACHE_LOCK:
        _GLOBAL_VARLEN_META_CACHE[key] = meta
        if len(_GLOBAL_VARLEN_META_CACHE) > _GLOBAL_VARLEN_META_CACHE_MAX:
            _GLOBAL_VARLEN_META_CACHE.popitem(last=False)
    return meta

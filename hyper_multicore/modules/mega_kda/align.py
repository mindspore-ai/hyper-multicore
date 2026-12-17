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
"""Chunk-64 alignment planning, 1-Hop CP boundary shift, and core scatter/gather for MegaKda."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import os
import threading
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from hyper_multicore.modules.mega_kda.resources import normalize_device

ALIGN_VARLEN_ENV = "HYPER_MEGA_KDA_ALIGN_VARLEN"
_LOCAL_META_CACHE_LOCK = threading.Lock()
_LOCAL_VARLEN_META_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
_LOCAL_VARLEN_META_CACHE_MAX = 128
_PLAN_CACHE_LOCK = threading.Lock()
_PLAN_CACHE: OrderedDict[tuple[Any, ...], ChunkAlignPlan | None] = OrderedDict()
_PLAN_CACHE_MAX = 128
_MAX_SLICE_SEGMENTS = 8


def resolve_align_varlen_flag() -> bool:
    """Return whether strict per-document 64-chunk alignment is enabled via HYPER_MEGA_KDA_ALIGN_VARLEN."""
    raw = os.environ.get(ALIGN_VARLEN_ENV, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def clear_local_varlen_meta_cache() -> None:
    """Clear process-wide aligned local varlen metadata and alignment plan caches."""
    with _LOCAL_META_CACHE_LOCK:
        _LOCAL_VARLEN_META_CACHE.clear()
    with _PLAN_CACHE_LOCK:
        _PLAN_CACHE.clear()


@dataclass(frozen=True)
class ChunkAlignPlan:
    """Immutable alignment plan for 1-Hop CP boundary shift and local scatter-pad / gather-unpad."""

    need_shift: bool
    send_right_tokens: int
    recv_left_tokens: int
    seq_local_orig: int
    local_raw_len: int
    local_pad_len: int
    cu_local_padded: tuple[int, ...]
    valid_idx: torch.Tensor | None
    is_tail_pad_only: bool
    is_continuation_head: bool
    is_continuation_tail: bool
    head_prev_len: int
    tail_rem_len: int
    cp_rank: int
    cp_size: int
    copy_spans: tuple[tuple[int, int, int], ...] = ()
    pad_gaps: tuple[tuple[int, int], ...] = ()


def _boundary_shift(cu_global: tuple[int, ...], boundary: int, chunk_size: int) -> int:
    """Return the 0..chunk_size-1 residual tokens of any doc crossing `boundary`."""
    doc_idx = bisect_right(cu_global, boundary - 1) - 1
    doc_start = cu_global[doc_idx]
    doc_end = cu_global[doc_idx + 1]
    if doc_end <= boundary:
        return 0
    return (boundary - doc_start) % chunk_size


def _extract_local_segments(
    cu_global: tuple[int, ...],
    start_g: int,
    end_g: int,
) -> tuple[list[int], bool, bool, int, int]:
    """Slice global doc boundaries onto [start_g, end_g) and report cross-rank continuations."""
    first_doc = bisect_right(cu_global, start_g) - 1
    is_cont_head = cu_global[first_doc] < start_g
    head_prev_len = (start_g - cu_global[first_doc]) if is_cont_head else 0

    lengths: list[int] = []
    cur = start_g
    doc_idx = first_doc
    while cur < end_g:
        doc_end = cu_global[doc_idx + 1]
        seg_end = min(doc_end, end_g)
        lengths.append(seg_end - cur)
        cur = seg_end
        if seg_end == doc_end:
            doc_idx += 1

    last_doc = bisect_right(cu_global, end_g - 1) - 1
    is_cont_tail = cu_global[last_doc + 1] > end_g
    tail_rem_len = (cu_global[last_doc + 1] - end_g) if is_cont_tail else 0
    return lengths, is_cont_head, is_cont_tail, head_prev_len, tail_rem_len


def _build_tail_pad_plan(
    cu_global: tuple[int, ...] | None,
    seq_local: int,
    chunk_size: int,
) -> ChunkAlignPlan:
    """Build a Branch-2 SFT tail-pad plan for CP=1 when seq_local is not a multiple of chunk_size."""
    pad_len = ((seq_local + chunk_size - 1) // chunk_size) * chunk_size
    if cu_global is None:
        cu_padded = (0, seq_local, pad_len)
    else:
        cu_padded = (*cu_global, pad_len)
    return ChunkAlignPlan(
        need_shift=False,
        send_right_tokens=0,
        recv_left_tokens=0,
        seq_local_orig=seq_local,
        local_raw_len=seq_local,
        local_pad_len=pad_len,
        cu_local_padded=cu_padded,
        valid_idx=None,
        is_tail_pad_only=True,
        is_continuation_head=False,
        is_continuation_tail=False,
        head_prev_len=0,
        tail_rem_len=0,
        cp_rank=0,
        cp_size=1,
        copy_spans=((0, 0, seq_local),),
        pad_gaps=((seq_local, pad_len),) if pad_len > seq_local else (),
    )


def _needs_strict_alignment(
    cu_global: tuple[int, ...],
    seq_local: int,
    chunk_size: int,
) -> bool:
    """Return whether seq_local or any global document boundary is not chunk_size-aligned."""
    if seq_local % chunk_size != 0:
        return True
    return any((boundary % chunk_size) != 0 for boundary in cu_global)


def _build_scatter_mapping(
    seg_lengths: list[int],
    chunk_size: int,
    device: torch.device,
) -> tuple[
    tuple[int, ...], torch.Tensor | None, bool, int,
    tuple[tuple[int, int, int], ...], tuple[tuple[int, int], ...],
]:
    """Compute per-segment chunk-aligned boundaries, slice copy spans, pad gaps, and valid indices."""
    cu_aligned = [0]
    raw_spans: list[tuple[int, int, int]] = []
    pad_gaps: list[tuple[int, int]] = []
    src_cur = 0
    for seg_len in seg_lengths:
        dst_start = cu_aligned[-1]
        pad_seg = ((seg_len + chunk_size - 1) // chunk_size) * chunk_size
        if (
            raw_spans
            and raw_spans[-1][0] + raw_spans[-1][2] == src_cur
            and raw_spans[-1][1] + raw_spans[-1][2] == dst_start
        ):
            prev_s, prev_d, prev_l = raw_spans[-1]
            raw_spans[-1] = (prev_s, prev_d, prev_l + seg_len)
        else:
            raw_spans.append((src_cur, dst_start, seg_len))
        if pad_seg > seg_len:
            pad_gaps.append((dst_start + seg_len, dst_start + pad_seg))
        src_cur += seg_len
        cu_aligned.append(dst_start + pad_seg)

    local_pad_len = cu_aligned[-1]
    is_tail_only = len(raw_spans) == 1 and raw_spans[0][1] == 0
    if is_tail_only:
        return tuple(cu_aligned), None, True, local_pad_len, tuple(raw_spans), tuple(pad_gaps)

    chunks = [
        np.arange(cu_aligned[i], cu_aligned[i] + seg_len, dtype=np.int64)
        for i, seg_len in enumerate(seg_lengths)
    ]
    idx_np = np.concatenate(chunks)
    with torch.inference_mode(False):
        valid_idx = torch.from_numpy(idx_np).to(device=device)
    return tuple(cu_aligned), valid_idx, False, local_pad_len, tuple(raw_spans), tuple(pad_gaps)


def build_chunk_align_plan(
    cu_global: tuple[int, ...] | None,
    seq_local: int,
    cp_rank: int,
    cp_size: int,
    chunk_size: int,
    device: torch.device,
    *,
    align_varlen: bool,
) -> ChunkAlignPlan | None:
    """Build or fetch a cached 3-way ChunkAlignPlan (returns None for Branch-3 zero-copy fast path)."""
    if not align_varlen and (seq_local % chunk_size) == 0:
        return None

    dev_key = str(normalize_device(device))
    cache_key = (cu_global, seq_local, cp_rank, cp_size, chunk_size, dev_key, align_varlen)
    with _PLAN_CACHE_LOCK:
        if cache_key in _PLAN_CACHE:
            _PLAN_CACHE.move_to_end(cache_key)
            return _PLAN_CACHE[cache_key]

    plan = _compute_chunk_align_plan(
        cu_global, seq_local, cp_rank, cp_size, chunk_size, device, align_varlen=align_varlen,
    )
    with _PLAN_CACHE_LOCK:
        _PLAN_CACHE[cache_key] = plan
        if len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
            _PLAN_CACHE.popitem(last=False)
    return plan


def _compute_chunk_align_plan(
    cu_global: tuple[int, ...] | None,
    seq_local: int,
    cp_rank: int,
    cp_size: int,
    chunk_size: int,
    device: torch.device,
    *,
    align_varlen: bool,
) -> ChunkAlignPlan | None:
    """Uncached planner implementation for build_chunk_align_plan."""
    seq_full = seq_local * cp_size
    if not align_varlen:
        if seq_local % chunk_size == 0:
            return None
        if cp_size == 1:
            return _build_tail_pad_plan(cu_global, seq_local, chunk_size)

    eff_cu = cu_global if cu_global is not None else (0, seq_full)
    if not _needs_strict_alignment(eff_cu, seq_local, chunk_size):
        return None

    if cp_size > 1 and seq_local < chunk_size:
        raise ValueError(
            f"CP > 1 boundary shift requires seq_local >= chunk_size ({chunk_size}), got seq_local={seq_local}"
        )

    need_shift = False
    send_right = 0
    recv_left = 0
    if cp_size > 1:
        shifts = [
            _boundary_shift(eff_cu, (r + 1) * seq_local, chunk_size)
            for r in range(cp_size - 1)
        ]
        need_shift = any(s > 0 for s in shifts)
        if cp_rank < cp_size - 1:
            send_right = shifts[cp_rank]
        if cp_rank > 0:
            recv_left = shifts[cp_rank - 1]

    start_g = cp_rank * seq_local - recv_left
    end_g = (cp_rank + 1) * seq_local - send_right
    local_raw_len = end_g - start_g
    seg_lengths, is_cont_head, is_cont_tail, head_prev_len, tail_rem_len = _extract_local_segments(
        eff_cu, start_g, end_g,
    )
    cu_aligned, valid_idx, is_tail_only, local_pad_len, copy_spans, pad_gaps = _build_scatter_mapping(
        seg_lengths, chunk_size, device,
    )
    return ChunkAlignPlan(
        need_shift=need_shift,
        send_right_tokens=send_right,
        recv_left_tokens=recv_left,
        seq_local_orig=seq_local,
        local_raw_len=local_raw_len,
        local_pad_len=local_pad_len,
        cu_local_padded=cu_aligned,
        valid_idx=valid_idx,
        is_tail_pad_only=is_tail_only,
        is_continuation_head=is_cont_head,
        is_continuation_tail=is_cont_tail,
        head_prev_len=head_prev_len,
        tail_rem_len=tail_rem_len,
        cp_rank=cp_rank,
        cp_size=cp_size,
        copy_spans=copy_spans,
        pad_gaps=pad_gaps,
    )


def pack_varlen_token_metadata(
    doc_2d: np.ndarray,
    doc_starts: np.ndarray,
    doc_ends: np.ndarray,
    base_bits: np.ndarray,
    has_internal: np.ndarray,
    seq_local: int,
    num_chunks: int,
    chunk_size: int,
    *,
    global_start: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack segment offsets and mixed-diagonal flags in local or global coordinates."""
    if not np.any(has_internal):
        mixed_diag16 = np.zeros(num_chunks, dtype=np.uint32)
        tok_meta = base_bits | (np.uint32(chunk_size - 1) << 24)
        return tok_meta, mixed_diag16

    is_new = np.zeros((num_chunks, chunk_size), dtype=np.uint32)
    is_new[:, 1:] = (doc_2d[:, 1:] != doc_2d[:, :-1]).astype(np.uint32)
    doc_local = np.cumsum(is_new, axis=1, dtype=np.uint32)
    chunk_g0 = global_start + np.arange(num_chunks, dtype=np.int64)[:, None] * chunk_size
    seg_start = np.maximum(0, doc_starts.reshape(num_chunks, chunk_size) - chunk_g0).astype(np.uint32)
    seg_end = np.minimum(
        chunk_size - 1, doc_ends.reshape(num_chunks, chunk_size) - 1 - chunk_g0
    ).astype(np.uint32)
    doc_4 = doc_2d.reshape(num_chunks, 4, chunk_size // 4)
    mixed_4 = (doc_4[:, :, 0] != doc_4[:, :, -1]).astype(np.uint32)
    mixed_diag16 = mixed_4[:, 0] | (mixed_4[:, 1] << 1) | (mixed_4[:, 2] << 2) | (mixed_4[:, 3] << 3)
    tok_meta = (
        base_bits
        | (doc_local.reshape(seq_local) << 8)
        | (seg_start.reshape(seq_local) << 16)
        | (seg_end.reshape(seq_local) << 24)
    )
    return tok_meta, mixed_diag16


def build_local_varlen_meta(
    plan: ChunkAlignPlan,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    """Build or fetch cached packed int32 varlen_meta directly from a ChunkAlignPlan."""
    cu_local = plan.cu_local_padded
    seq_pad = plan.local_pad_len
    has_varlen = (len(cu_local) > 2) or (
        plan.cp_size > 1 and (not plan.is_continuation_head or not plan.is_continuation_tail)
    )
    if not has_varlen:
        with torch.inference_mode(False):
            return torch.zeros((16,), dtype=torch.int32, device=device), False

    cache_key = (
        cu_local, seq_pad, plan.is_continuation_head, plan.is_continuation_tail,
        min(3, plan.head_prev_len), min(3, plan.tail_rem_len), chunk_size, str(normalize_device(device)),
    )
    with _LOCAL_META_CACHE_LOCK:
        cached = _LOCAL_VARLEN_META_CACHE.get(cache_key)
        if cached is not None:
            _LOCAL_VARLEN_META_CACHE.move_to_end(cache_key)
            return cached, True

    num_chunks = seq_pad // chunk_size
    nc_aligned = (num_chunks + 7) & ~7
    total_elems = (seq_pad + nc_aligned + 15) & ~15

    cu_arr = np.asarray(cu_local, dtype=np.int64)
    g_cur = np.arange(0, seq_pad, dtype=np.int64)
    doc_cur = np.searchsorted(cu_arr, g_cur, side="right") - 1
    prev_doc_id = 0 if plan.is_continuation_head else -1
    doc_ids = np.empty(seq_pad + 1, dtype=np.int64)
    doc_ids[0] = prev_doc_id
    doc_ids[1:] = doc_cur

    doc_starts = cu_arr[doc_cur].copy()
    doc_ends = cu_arr[doc_cur + 1].copy()
    if plan.is_continuation_head:
        doc_starts[doc_cur == 0] = -max(3, plan.head_prev_len)
    if plan.is_continuation_tail:
        last_doc_id = len(cu_local) - 2
        doc_ends[doc_cur == last_doc_id] = seq_pad + max(1, plan.tail_rem_len)

    fwd_valid = np.minimum(3, g_cur - doc_starts).astype(np.uint32)
    bwd_valid = np.minimum(3, (doc_ends - 1) - g_cur).astype(np.uint32)
    is_doc_start = (g_cur == doc_starts).astype(np.uint32)

    doc_2d = doc_cur.reshape(num_chunks, chunk_size)
    prev_doc = doc_ids[:-1:chunk_size]
    first_doc = doc_2d[:, 0]
    last_doc = doc_2d[:, -1]

    is_first_seg = (doc_2d == prev_doc[:, None]).reshape(seq_pad).astype(np.uint32)
    is_last_seg = (doc_2d == last_doc[:, None]).reshape(seq_pad).astype(np.uint32)
    rev_halo_valid = np.zeros(seq_pad, dtype=np.uint32)
    if plan.is_continuation_head and seq_pad >= 3:
        rev_halo_valid[:3] = (doc_cur[:3] == 0).astype(np.uint32)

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
        doc_2d, doc_starts, doc_ends, base_bits, has_internal, seq_pad, num_chunks, chunk_size,
    )
    chunk_meta = carry_h | (has_internal << 1) | (has_any_first << 2) | (mixed_diag16 << 4)

    packed = np.zeros(total_elems, dtype=np.uint32)
    packed[:seq_pad] = tok_meta
    packed[seq_pad : seq_pad + num_chunks] = chunk_meta
    with torch.inference_mode(False):
        meta = torch.from_numpy(packed.view(np.int32)).to(device=device)

    with _LOCAL_META_CACHE_LOCK:
        _LOCAL_VARLEN_META_CACHE[cache_key] = meta
        if len(_LOCAL_VARLEN_META_CACHE) > _LOCAL_VARLEN_META_CACHE_MAX:
            _LOCAL_VARLEN_META_CACHE.popitem(last=False)
    return meta, True


def _p2p_peer(cp_group: Any, cp_rank: int) -> int:
    """Resolve the global rank corresponding to cp_rank inside cp_group."""
    return dist.get_global_rank(cp_group, cp_rank)


def _exec_p2p(
    send_tensor: torch.Tensor | None,
    send_peer: int | None,
    recv_tensor: torch.Tensor | None,
    recv_peer: int | None,
    cp_group: Any,
) -> None:
    """Execute one non-blocking 1-Hop send/recv pair via dist.batch_isend_irecv."""
    ops: list[dist.P2POp] = []
    if send_tensor is not None and send_peer is not None:
        ops.append(dist.P2POp(dist.isend, send_tensor, send_peer, group=cp_group))
    if recv_tensor is not None and recv_peer is not None:
        ops.append(dist.P2POp(dist.irecv, recv_tensor, recv_peer, group=cp_group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()


def _zero_offset_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor guaranteed to have storage_offset() == 0."""
    out = tensor.contiguous()
    return out.clone() if out.storage_offset() != 0 else out


def shift_boundary_fwd(
    tensors: tuple[torch.Tensor, ...],
    plan: ChunkAlignPlan,
    cp_group: Any,
) -> tuple[torch.Tensor, ...]:
    """Shift residual tail tokens (r -> r+1) in a single packed 1-Hop P2P round."""
    if not plan.need_shift or (plan.send_right_tokens == 0 and plan.recv_left_tokens == 0):
        return tuple(_zero_offset_contiguous(t) for t in tensors)
    send_n = plan.send_right_tokens
    recv_n = plan.recv_left_tokens
    widths = [t.shape[-1] for t in tensors]
    total_w = sum(widths)
    ref = tensors[0]

    send_buf = None
    send_peer = None
    if send_n > 0:
        send_buf = torch.cat([t[-send_n:] for t in tensors], dim=-1).contiguous()
        send_peer = _p2p_peer(cp_group, plan.cp_rank + 1)

    recv_buf = None
    recv_peer = None
    if recv_n > 0:
        recv_buf = torch.empty((recv_n, total_w), dtype=ref.dtype, device=ref.device)
        recv_peer = _p2p_peer(cp_group, plan.cp_rank - 1)

    _exec_p2p(send_buf, send_peer, recv_buf, recv_peer, cp_group)

    keep_end = plan.seq_local_orig - send_n
    if recv_buf is None:
        return tuple(_zero_offset_contiguous(t[:keep_end]) for t in tensors)

    recv_parts = torch.split(recv_buf, widths, dim=-1)
    return tuple(
        torch.cat((part, t[:keep_end]), dim=0).contiguous()
        for part, t in zip(recv_parts, tensors)
    )


def unshift_output_fwd(
    o_local: torch.Tensor,
    plan: ChunkAlignPlan,
    cp_group: Any,
) -> torch.Tensor:
    """Return shifted head outputs (r+1 -> r) to restore original [seq_local_orig, C]."""
    if not plan.need_shift or (plan.send_right_tokens == 0 and plan.recv_left_tokens == 0):
        return o_local
    send_left_n = plan.recv_left_tokens
    recv_right_n = plan.send_right_tokens

    send_buf = o_local[:send_left_n].contiguous() if send_left_n > 0 else None
    send_peer = _p2p_peer(cp_group, plan.cp_rank - 1) if send_left_n > 0 else None
    recv_buf = (
        torch.empty((recv_right_n, o_local.shape[-1]), dtype=o_local.dtype, device=o_local.device)
        if recv_right_n > 0 else None
    )
    recv_peer = _p2p_peer(cp_group, plan.cp_rank + 1) if recv_right_n > 0 else None

    _exec_p2p(send_buf, send_peer, recv_buf, recv_peer, cp_group)

    body = o_local[send_left_n:]
    if recv_buf is None:
        return body.contiguous()
    return torch.cat((body, recv_buf), dim=0).contiguous()


def shift_boundary_bwd(
    d_o_local: torch.Tensor,
    plan: ChunkAlignPlan,
    cp_group: Any,
) -> torch.Tensor:
    """Shift upstream output gradients (r -> r+1) symmetrically to shift_boundary_fwd."""
    if not plan.need_shift or (plan.send_right_tokens == 0 and plan.recv_left_tokens == 0):
        return _zero_offset_contiguous(d_o_local)
    send_n = plan.send_right_tokens
    recv_n = plan.recv_left_tokens

    send_buf = d_o_local[-send_n:].contiguous() if send_n > 0 else None
    send_peer = _p2p_peer(cp_group, plan.cp_rank + 1) if send_n > 0 else None
    recv_buf = (
        torch.empty((recv_n, d_o_local.shape[-1]), dtype=d_o_local.dtype, device=d_o_local.device)
        if recv_n > 0 else None
    )
    recv_peer = _p2p_peer(cp_group, plan.cp_rank - 1) if recv_n > 0 else None

    _exec_p2p(send_buf, send_peer, recv_buf, recv_peer, cp_group)

    keep_end = plan.seq_local_orig - send_n
    body = d_o_local[:keep_end]
    if recv_buf is None:
        return _zero_offset_contiguous(body)
    return torch.cat((recv_buf, body), dim=0).contiguous()


def unshift_grads_bwd(
    grads: tuple[torch.Tensor, ...],
    plan: ChunkAlignPlan,
    cp_group: Any,
) -> tuple[torch.Tensor, ...]:
    """Return shifted input gradients (r+1 -> r) in a single packed 1-Hop P2P round."""
    if not plan.need_shift or (plan.send_right_tokens == 0 and plan.recv_left_tokens == 0):
        return grads
    send_left_n = plan.recv_left_tokens
    recv_right_n = plan.send_right_tokens
    widths = [g.shape[-1] for g in grads]
    total_w = sum(widths)
    ref = grads[0]

    send_buf = None
    send_peer = None
    if send_left_n > 0:
        send_buf = torch.cat([g[:send_left_n] for g in grads], dim=-1).contiguous()
        send_peer = _p2p_peer(cp_group, plan.cp_rank - 1)

    recv_buf = None
    recv_peer = None
    if recv_right_n > 0:
        recv_buf = torch.empty((recv_right_n, total_w), dtype=ref.dtype, device=ref.device)
        recv_peer = _p2p_peer(cp_group, plan.cp_rank + 1)

    _exec_p2p(send_buf, send_peer, recv_buf, recv_peer, cp_group)

    if recv_buf is None:
        return tuple(g[send_left_n:].contiguous() for g in grads)

    recv_parts = torch.split(recv_buf, widths, dim=-1)
    return tuple(
        torch.cat((g[send_left_n:], part), dim=0).contiguous()
        for g, part in zip(grads, recv_parts)
    )


def _scatter_pad_one(tensor: torch.Tensor, plan: ChunkAlignPlan) -> torch.Tensor:
    """Zero-pad one 2D [local_raw_len, C] tensor into [local_pad_len, C] without full-tensor zeroing."""
    pad_rows = plan.local_pad_len - plan.local_raw_len
    if pad_rows == 0:
        return _zero_offset_contiguous(tensor)
    if plan.is_tail_pad_only:
        return F.pad(tensor, (0, 0, 0, pad_rows))
    if 0 < len(plan.copy_spans) <= _MAX_SLICE_SEGMENTS:
        out = torch.empty((plan.local_pad_len, tensor.shape[-1]), dtype=tensor.dtype, device=tensor.device)
        for src0, dst0, length in plan.copy_spans:
            out[dst0 : dst0 + length].copy_(tensor[src0 : src0 + length])
        for gap0, gap1 in plan.pad_gaps:
            out[gap0:gap1].zero_()
        return out
    assert plan.valid_idx is not None
    if plan.valid_idx.device.type == "npu":
        plan.valid_idx.record_stream(torch.npu.current_stream(plan.valid_idx.device))
    out = torch.zeros((plan.local_pad_len, tensor.shape[-1]), dtype=tensor.dtype, device=tensor.device)
    out.index_copy_(0, plan.valid_idx, tensor)
    return out


def scatter_pad_inputs(
    tensors: tuple[torch.Tensor, ...],
    plan: ChunkAlignPlan,
) -> tuple[torch.Tensor, ...]:
    """Scatter-pad all 6 pre-projected activation tensors to chunk-64 boundaries."""
    return tuple(_scatter_pad_one(t, plan) for t in tensors)


def scatter_pad_grad(d_o_local: torch.Tensor, plan: ChunkAlignPlan) -> torch.Tensor:
    """Scatter-pad upstream d_o_normed [local_raw_len, H*d] with exact zeros on pad rows."""
    return _scatter_pad_one(d_o_local, plan)


def _gather_unpad_one(tensor: torch.Tensor, plan: ChunkAlignPlan) -> torch.Tensor:
    """Gather valid rows [local_raw_len, C] from padded [local_pad_len, C] using slices when sparse."""
    if plan.local_pad_len == plan.local_raw_len:
        return tensor
    if plan.is_tail_pad_only:
        return tensor[: plan.local_raw_len].contiguous()
    if 0 < len(plan.copy_spans) <= _MAX_SLICE_SEGMENTS:
        out = torch.empty((plan.local_raw_len, tensor.shape[-1]), dtype=tensor.dtype, device=tensor.device)
        for src0, dst0, length in plan.copy_spans:
            out[src0 : src0 + length].copy_(tensor[dst0 : dst0 + length])
        return out
    assert plan.valid_idx is not None
    if plan.valid_idx.device.type == "npu":
        plan.valid_idx.record_stream(torch.npu.current_stream(plan.valid_idx.device))
    return tensor.index_select(0, plan.valid_idx)


def gather_unpad_output(o_pad: torch.Tensor, plan: ChunkAlignPlan) -> torch.Tensor:
    """Gather valid rows [local_raw_len, H*d] from padded kernel output [local_pad_len, H*d]."""
    return _gather_unpad_one(o_pad, plan)


def gather_unpad_grads(
    grads: tuple[torch.Tensor, ...],
    plan: ChunkAlignPlan,
) -> tuple[torch.Tensor, ...]:
    """Gather valid rows for all 6 input gradients from padded backward kernel outputs."""
    if plan.local_pad_len == plan.local_raw_len:
        return grads
    return tuple(_gather_unpad_one(g, plan) for g in grads)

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
"""Whole-layer MegaKda PyTorch nn.Module with fused Forward & Backward (CP=1, Ulysses, AllGather, Prefix-Sum)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import math
import os
import threading
from typing import Any
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

from hyper_multicore.modules._precision import preserve_fp32_parameters
from hyper_multicore.modules.mega_kda.align import (
    ChunkAlignPlan,
    build_chunk_align_plan,
    build_local_varlen_meta,
    clear_local_varlen_meta_cache,
    gather_unpad_grads,
    gather_unpad_output,
    resolve_align_varlen_flag,
    scatter_pad_grad,
    scatter_pad_inputs,
    shift_boundary_bwd,
    shift_boundary_fwd,
    unshift_grads_bwd,
    unshift_output_fwd,
)
from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ULYSSES,
    DUMMY_RUNTIME_CONFIG_BYTES,
    MegaKdaScheduleSpec,
    resolve_cp_mode,
    resolve_schedule_spec,
)
from hyper_multicore.modules.mega_kda.resources import (
    MegaKdaBuffers,
    MegaKdaResourcePool,
    compute_bwd_cache_bytes,
    normalize_device,
    probe_external_shmem_owner,
)
from hyper_multicore.torch.ops import mega_kda as mega_kda_op
from hyper_multicore.torch.ops import mega_kda_grad as mega_kda_grad_op

_VARLEN_CACHE_LOCK = threading.Lock()
_GLOBAL_VARLEN_META_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
_GLOBAL_VARLEN_META_CACHE_MAX = 64
_SCHED_CACHE_MAX = 32


def clear_varlen_meta_cache() -> None:
    """Clear the process-wide packed variable-length metadata cache."""
    with _VARLEN_CACHE_LOCK:
        _GLOBAL_VARLEN_META_CACHE.clear()
    clear_local_varlen_meta_cache()


def _detect_num_cube_cores(device: torch.device) -> int:
    """Query the physical AI Cube core count for the given NPU device."""
    from hyper_multicore._device import device_core_limit  # pylint: disable=import-outside-toplevel

    return device_core_limit(device, "cube_core_num")


def _align_up_512(value: int) -> int:
    """Round value up to a 512-byte boundary."""
    return ((value + 511) // 512) * 512


def _ensure_zero_offset_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor guaranteed to have storage_offset() == 0."""
    contig = tensor.contiguous()
    return contig.clone() if contig.storage_offset() != 0 else contig


_VERIFIED_ARCH22_DEVICES: set[int] = set()


def _require_arch22(device: torch.device) -> None:
    """Reject non-arch22 NPU devices (e.g. Ascend 950 / arch35) before kernel launch."""
    if device.type != "npu":
        return
    dev_idx = int(torch.npu.current_device()) if device.index is None else int(device.index)
    if dev_idx in _VERIFIED_ARCH22_DEVICES:
        return
    from hyper_multicore._loader import query_npu_arch  # pylint: disable=import-outside-toplevel

    arch = query_npu_arch(dev_idx)
    if arch != 2201:
        raise NotImplementedError(
            f"MegaKda currently supports arch22 (ascend910b/ascend910_93) only, got arch={arch}"
        )
    _VERIFIED_ARCH22_DEVICES.add(dev_idx)


def _fresh_dummy_bwd_cache(device: torch.device) -> torch.Tensor:
    """Allocate a tiny unshared placeholder buffer for non-saving forward calls."""
    return torch.empty((64,), dtype=torch.uint8, device=device)


class _WeightMajorLinear(torch.autograd.Function):  # pylint: disable=abstract-method
    """Write [out, in] weight gradients directly for large 2-D projections."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Compute linear projection and save operands for backward."""
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute input and weight gradients in weight-major layout."""
        x, weight = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.mm(dy_c, weight) if ctx.needs_input_grad[0] else None
        dw = torch.mm(dy_c.transpose(0, 1), x) if ctx.needs_input_grad[1] else None
        return dx, dw


class _GroupedProjections(torch.autograd.Function):  # pylint: disable=abstract-method
    """Compute independent projections without packing parameters."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run grouped matmul forward over independent projection weights."""
        import torch_npu  # pylint: disable=import-outside-toplevel

        ctx.save_for_backward(x, *weights)
        outputs = torch_npu.npu_grouped_matmul(
            [x] * len(weights), [w.t() for w in weights], split_item=0, group_type=-1
        )
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Compute summed input gradient and individual weight gradients."""
        import torch_npu  # pylint: disable=import-outside-toplevel

        x, *weights = ctx.saved_tensors
        grads_c = [g.contiguous() for g in gradients]
        dx = None
        if ctx.needs_input_grad[0]:
            parts = torch_npu.npu_grouped_matmul(
                grads_c, weights, split_item=0, group_type=-1
            )
            dx = parts[-1]
            for part in reversed(parts[:-1]):
                dx.add_(part)
        dw = [
            torch.mm(dy.t(), x) if needed else None
            for dy, needed in zip(grads_c, ctx.needs_input_grad[1:])
        ]
        return (dx, *dw)


class _UlyssesAllToAll(torch.autograd.Function):  # pylint: disable=abstract-method
    """Differentiable sequence/head all-to-all collective for Ulysses CP."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group: Any,
        scatter_dim: int,
        gather_dim: int,
    ) -> torch.Tensor:
        """Scatter along scatter_dim and gather along gather_dim across CP ranks."""
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        cp_size = dist.get_world_size(group)
        if cp_size == 1:
            return x
        chunks = [t.contiguous() for t in torch.chunk(x, cp_size, dim=scatter_dim)]
        in_buf = torch.stack(chunks, dim=0).contiguous()
        out_buf = torch.empty_like(in_buf)
        dist.all_to_all_single(out_buf, in_buf, group=group)
        return torch.cat(list(out_buf.unbind(0)), dim=gather_dim).contiguous()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        """Apply inverse all-to-all by swapping scatter and gather dimensions."""
        grad_in = _UlyssesAllToAll.apply(grad_out, ctx.group, ctx.gather_dim, ctx.scatter_dim)
        return grad_in, None, None, None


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
        vals = tuple(int(v) for v in src.detach().to("cpu").reshape(-1).tolist())
    else:
        vals = tuple(int(v) for v in src)
    if len(vals) < 2 or vals[0] != 0 or vals[-1] != seq_full:
        raise ValueError(f"cu_seqlens must start at 0 and end at seq_full={seq_full}, got {vals}")
    for prev, nxt in zip(vals, vals[1:]):
        if prev > nxt:
            raise ValueError(f"cu_seqlens must be non-decreasing, got {vals}")
    cleaned = [0]
    for val in vals[1:]:
        if val > cleaned[-1]:
            cleaned.append(val)
    if len(cleaned) <= 2:
        return None
    return tuple(cleaned)


def _pack_varlen_token_metadata(
    doc_2d: np.ndarray,
    doc_starts: np.ndarray,
    doc_ends: np.ndarray,
    base_bits: np.ndarray,
    has_internal: np.ndarray,
    global_start: int,
    seq_local: int,
    num_chunks: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-token document segment metadata and mixed-diagonal chunk flags."""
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
    tok_meta, mixed_diag16 = _pack_varlen_token_metadata(
        doc_2d, doc_starts, doc_ends, base_bits, has_internal,
        global_start, seq_local, num_chunks, chunk_size,
    )
    chunk_meta = carry_h | (has_internal << 1) | (has_any_first << 2) | (mixed_diag16 << 4)

    packed = np.zeros(total_elems, dtype=np.uint32)
    packed[:seq_local] = tok_meta
    packed[seq_local : seq_local + num_chunks] = chunk_meta
    # Synchronous copy avoids host-memory lifetime races with unpinned numpy buffers.
    with torch.inference_mode(False):
        return torch.from_numpy(packed.view(np.int32)).to(device=device)


def _invoke_kda_fwd_kernel(
    dummy_x: torch.Tensor,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    w_fa: torch.Tensor,
    fb_c: torch.Tensor,
    beta_c: torch.Tensor,
    w_ga: torch.Tensor,
    g_c: torch.Tensor,
    wcq_2d: torch.Tensor,
    wck_2d: torch.Tensor,
    wcv_2d: torch.Tensor,
    alog_c: torch.Tensor,
    dt_c: torch.Tensor,
    onorm_c: torch.Tensor,
    w_o: torch.Tensor,
    send_buf: torch.Tensor,
    recv_buf: torch.Tensor,
    cfg_tensor: torch.Tensor,
    event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    bwd_cache: torch.Tensor,
    o_normed: torch.Tensor,
    spec: MegaKdaScheduleSpec,
    *,
    lower_bound: float | None,
    norm_eps: float,
    scale: float,
    save_for_bwd: bool,
    varlen_meta: torch.Tensor,
    has_varlen: bool,
    cp_size_override: int | None = None,
    cp_rank_override: int | None = None,
    cp_mode_override: int | None = None,
) -> None:
    """Dispatch the pre-projected HyperMegaKda ACLNN operator."""
    mega_kda_op(
        dummy_x,
        q_c, k_c, v_c,
        w_fa, fb_c, beta_c,
        w_ga, g_c,
        wcq_2d, wck_2d, wcv_2d,
        alog_c, dt_c, onorm_c, w_o,
        send_buf, recv_buf,
        cfg_tensor, event_counters, diagnostic_buffer,
        bwd_cache,
        o_normed,
        num_heads=spec.num_heads,
        head_dim=spec.head_dim,
        chunk_size=spec.chunk_size,
        cp_size=spec.cp_size if cp_size_override is None else cp_size_override,
        cp_rank=spec.cp_rank if cp_rank_override is None else cp_rank_override,
        head_groups=spec.head_groups,
        num_segs=spec.num_segs,
        proj_m_tile=0,
        o_proj_m_tile=spec.o_proj_m_tile,
        use_full_rank_gate=spec.use_full_rank_gate,
        has_lower_bound=(lower_bound is not None),
        lower_bound=(lower_bound if lower_bound is not None else 0.0),
        norm_eps=norm_eps,
        scale=scale,
        cp_mode=spec.cp_mode if cp_mode_override is None else cp_mode_override,
        save_for_bwd=save_for_bwd,
        varlen_meta=varlen_meta,
        has_varlen=has_varlen,
    )


class _MegaKdaCoreFunction(torch.autograd.Function):  # pylint: disable=abstract-method
    """Differentiable fused core: (q/k/v/g/beta/g_out + conv/gate/norm weights) -> o_normed."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        dummy_x: torch.Tensor,
        w_fa: torch.Tensor,
        w_ga: torch.Tensor,
        w_o: torch.Tensor,
        pool: MegaKdaResourcePool,
        bufs: MegaKdaBuffers,
        cfg_tensor: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        lower_bound: float | None,
        norm_eps: float,
        scale: float,
        varlen_meta: torch.Tensor,
        has_varlen: bool,
        align_plan: ChunkAlignPlan | None = None,
        cp_group: Any = None,
    ) -> torch.Tensor:
        """Launch HyperMegaKda forward with optional 1-Hop shift + scatter-pad and bwd cache."""
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        fb_c = _ensure_zero_offset_contiguous(fb_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        if align_plan is not None:
            shifted = shift_boundary_fwd((q_c, k_c, v_c, fb_c, beta_c, g_c), align_plan, cp_group)
            q_c, k_c, v_c, fb_c, beta_c, g_c = scatter_pad_inputs(shifted, align_plan)
        seq_kernel = q_c.shape[0]
        wcq_2d = _ensure_zero_offset_contiguous(w_conv_q.squeeze(1))
        wck_2d = _ensure_zero_offset_contiguous(w_conv_k.squeeze(1))
        wcv_2d = _ensure_zero_offset_contiguous(w_conv_v.squeeze(1))
        alog_c = _ensure_zero_offset_contiguous(a_log)
        dt_c = _ensure_zero_offset_contiguous(dt_bias)
        onorm_c = _ensure_zero_offset_contiguous(o_norm_weight)
        varlen_c = _ensure_zero_offset_contiguous(varlen_meta)

        cache_bytes = compute_bwd_cache_bytes(seq_kernel, spec.num_heads, spec.head_dim, spec.chunk_size)
        bwd_cache = torch.empty((cache_bytes,), dtype=torch.uint8, device=q_c.device)
        o_pad = torch.empty((1, seq_kernel, spec.num_heads * spec.head_dim), device=q_c.device, dtype=q_c.dtype)

        pool.track_graph(bufs)
        try:
            bufs.prepare_stream(q_c.device)
            _invoke_kda_fwd_kernel(
                dummy_x, q_c, k_c, v_c, w_fa, fb_c, beta_c, w_ga, g_c,
                wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, w_o,
                bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                bufs.event_counters, bufs.diagnostic_buffer, bwd_cache, o_pad, spec,
                lower_bound=lower_bound, norm_eps=norm_eps, scale=scale,
                save_for_bwd=True, varlen_meta=varlen_c, has_varlen=has_varlen,
            )
            bufs.record_completion(q_c.device)
        finally:
            pool.release_graph(bufs)

        if align_plan is not None:
            o_local = gather_unpad_output(o_pad.squeeze(0), align_plan)
            o_normed = unshift_output_fwd(o_local, align_plan, cp_group).unsqueeze(0)
        else:
            o_normed = o_pad

        ctx.save_for_backward(
            q_c, k_c, v_c, fb_c, beta_c, g_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, bwd_cache, varlen_c,
        )
        ctx.pool = pool
        ctx.spec = spec
        ctx.lower_bound = lower_bound
        ctx.norm_eps = norm_eps
        ctx.scale = scale
        ctx.has_varlen = has_varlen
        ctx.w_conv_dtype = w_conv_q.dtype
        ctx.o_norm_dtype = o_norm_weight.dtype
        ctx.align_plan = align_plan
        ctx.cp_group = cp_group
        return o_normed

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, d_o_normed: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Launch fused HyperMegaKdaGrad backward kernel with symmetric shift and scatter/gather."""
        (
            q_c, k_c, v_c, fb_c, beta_c, g_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, bwd_cache, varlen_meta,
        ) = ctx.saved_tensors
        spec: MegaKdaScheduleSpec = ctx.spec
        pool: MegaKdaResourcePool = ctx.pool
        bufs: MegaKdaBuffers = pool.get(spec)
        align_plan: ChunkAlignPlan | None = ctx.align_plan

        pool.track_graph(bufs)
        try:
            d_o_c = _ensure_zero_offset_contiguous(d_o_normed)
            if align_plan is not None:
                d_o_s = shift_boundary_bwd(d_o_c.reshape(-1, spec.num_heads * spec.head_dim), align_plan, ctx.cp_group)
                d_o_kernel = scatter_pad_grad(d_o_s, align_plan).unsqueeze(0)
            else:
                d_o_kernel = d_o_c

            bufs.prepare_stream(q_c.device)
            (
                d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
                d_w_conv, d_a_log, d_dt_bias, d_o_norm_weight,
            ) = mega_kda_grad_op(
                d_o_kernel,
                q_c, k_c, v_c, fb_c, beta_c, g_c,
                wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c,
                bwd_cache, bufs.comm_send_buf, bufs.comm_recv_buf, bufs.event_counters,
                num_heads=spec.num_heads,
                head_dim=spec.head_dim,
                chunk_size=spec.chunk_size,
                cp_size=spec.cp_size,
                cp_rank=spec.cp_rank,
                cp_mode=spec.cp_mode,
                has_lower_bound=(ctx.lower_bound is not None),
                lower_bound=(ctx.lower_bound if ctx.lower_bound is not None else 0.0),
                norm_eps=ctx.norm_eps,
                scale=ctx.scale,
                varlen_meta=varlen_meta,
                has_varlen=ctx.has_varlen,
            )
            bufs.record_completion(q_c.device)

            if align_plan is not None:
                unpadded = gather_unpad_grads((d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out), align_plan)
                d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out = unshift_grads_bwd(
                    unpadded, align_plan, ctx.cp_group,
                )

            d_w_conv_t = d_w_conv.to(ctx.w_conv_dtype)
            return (
                d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
                d_w_conv_t[0].unsqueeze(1), d_w_conv_t[1].unsqueeze(1), d_w_conv_t[2].unsqueeze(1),
                d_a_log, d_dt_bias, d_o_norm_weight.to(ctx.o_norm_dtype),
                None, None, None, None, None, None, None, None, None, None, None, None, None,
                None, None,
            )
        finally:
            pool.release_graph(bufs)


def _finalize_sample_output(
    o_b: torch.Tensor,
    align_plan: ChunkAlignPlan | None,
    cp_group: Any,
) -> torch.Tensor:
    """Unpad and unshift one per-sample kernel output when alignment is active."""
    o_loc = o_b.squeeze(0)
    if align_plan is None:
        return o_loc
    o_loc = gather_unpad_output(o_loc, align_plan)
    return unshift_output_fwd(o_loc, align_plan, cp_group)


class _MegaKdaBatchedStatePassingCoreFunction(torch.autograd.Function):  # pylint: disable=abstract-method
    """Deterministic B>1 state-passing CP core executing b=0..B-1 in lockstep on all ranks."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        dummy_x: torch.Tensor,
        w_fa: torch.Tensor,
        w_ga: torch.Tensor,
        w_o: torch.Tensor,
        pool: MegaKdaResourcePool,
        bufs: MegaKdaBuffers,
        cfg_tensor: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        batch_size: int,
        lower_bound: float | None,
        norm_eps: float,
        scale: float,
        varlen_meta: torch.Tensor,
        has_varlen: bool = False,
        align_plan: ChunkAlignPlan | None = None,
        cp_group: Any = None,
    ) -> torch.Tensor:
        """Run lockstep per-batch state-passing forward kernels and save per-sample caches."""
        bsz = int(batch_size)
        seq_orig = align_plan.seq_local_orig if align_plan is not None else spec.seq_local
        seq_kernel, num_heads, head_dim = spec.seq_local, spec.num_heads, spec.head_dim
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        fb_c = _ensure_zero_offset_contiguous(fb_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        wcq_2d = _ensure_zero_offset_contiguous(w_conv_q.squeeze(1))
        wck_2d = _ensure_zero_offset_contiguous(w_conv_k.squeeze(1))
        wcv_2d = _ensure_zero_offset_contiguous(w_conv_v.squeeze(1))
        alog_c = _ensure_zero_offset_contiguous(a_log)
        dt_c = _ensure_zero_offset_contiguous(dt_bias)
        onorm_c = _ensure_zero_offset_contiguous(o_norm_weight)

        cache_bytes = compute_bwd_cache_bytes(seq_kernel, num_heads, head_dim, spec.chunk_size)
        o_normed_all = torch.empty((bsz, seq_orig, num_heads * head_dim), device=q_c.device, dtype=q_c.dtype)
        bwd_caches: list[torch.Tensor] = []
        saved_aligned: list[torch.Tensor] = []

        pool.track_graph(bufs)
        try:
            bufs.prepare_stream(q_c.device)
            for b_idx in range(bsz):
                s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
                q_b = _ensure_zero_offset_contiguous(q_c[s0:s1])
                k_b = _ensure_zero_offset_contiguous(k_c[s0:s1])
                v_b = _ensure_zero_offset_contiguous(v_c[s0:s1])
                fb_b = _ensure_zero_offset_contiguous(fb_c[s0:s1])
                beta_b = _ensure_zero_offset_contiguous(beta_c[s0:s1])
                g_b = _ensure_zero_offset_contiguous(g_c[s0:s1])
                if align_plan is not None:
                    shifted = shift_boundary_fwd((q_b, k_b, v_b, fb_b, beta_b, g_b), align_plan, cp_group)
                    q_b, k_b, v_b, fb_b, beta_b, g_b = scatter_pad_inputs(shifted, align_plan)
                    saved_aligned.extend((q_b, k_b, v_b, fb_b, beta_b, g_b))
                bwd_cache = torch.empty((cache_bytes,), dtype=torch.uint8, device=q_c.device)
                o_b = torch.empty((1, seq_kernel, num_heads * head_dim), device=q_c.device, dtype=q_c.dtype)
                _invoke_kda_fwd_kernel(
                    dummy_x, q_b, k_b, v_b, w_fa, fb_b, beta_b, w_ga, g_b,
                    wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, w_o,
                    bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                    bufs.event_counters, bufs.diagnostic_buffer, bwd_cache, o_b, spec,
                    lower_bound=lower_bound, norm_eps=norm_eps, scale=scale,
                    save_for_bwd=True, varlen_meta=varlen_meta, has_varlen=has_varlen,
                )
                o_normed_all[b_idx].copy_(_finalize_sample_output(o_b, align_plan, cp_group))
                bwd_caches.append(bwd_cache)
            bufs.record_completion(q_c.device)
        finally:
            pool.release_graph(bufs)

        ctx.save_for_backward(
            q_c, k_c, v_c, fb_c, beta_c, g_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, varlen_meta,
            *bwd_caches, *saved_aligned,
        )
        ctx.pool = pool
        ctx.spec = spec
        ctx.batch_size = bsz
        ctx.seq_orig = seq_orig
        ctx.lower_bound = lower_bound
        ctx.norm_eps = norm_eps
        ctx.scale = scale
        ctx.has_varlen = has_varlen
        ctx.align_plan = align_plan
        ctx.cp_group = cp_group
        ctx.w_conv_dtype = w_conv_q.dtype
        ctx.o_norm_dtype = o_norm_weight.dtype
        return o_normed_all

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, d_o_normed_all: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Run lockstep per-batch state-passing backward kernels and accumulate parameter grads."""
        saved = ctx.saved_tensors
        (
            q_c, k_c, v_c, fb_c, beta_c, g_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, varlen_meta,
        ) = saved[:13]
        bsz = ctx.batch_size
        bwd_caches = saved[13 : 13 + bsz]
        saved_aligned = saved[13 + bsz :]
        spec: MegaKdaScheduleSpec = ctx.spec
        pool: MegaKdaResourcePool = ctx.pool
        bufs: MegaKdaBuffers = pool.get(spec)
        align_plan: ChunkAlignPlan | None = ctx.align_plan
        seq_orig = ctx.seq_orig

        pool.track_graph(bufs)
        try:
            d_o_c = _ensure_zero_offset_contiguous(d_o_normed_all)
            d_q_all, d_k_all, d_v_all = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
            d_g_all, d_beta_all, d_g_out_all = torch.empty_like(fb_c), torch.empty_like(beta_c), torch.empty_like(g_c)
            acc: list[torch.Tensor] | None = None

            bufs.prepare_stream(q_c.device)
            for b_idx in range(bsz):
                s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
                if align_plan is not None:
                    q_b, k_b, v_b, fb_b, beta_b, g_b = saved_aligned[b_idx * 6 : (b_idx + 1) * 6]
                    d_o_s = shift_boundary_bwd(
                        _ensure_zero_offset_contiguous(d_o_c[b_idx]), align_plan, ctx.cp_group
                    )
                    d_o_b = _ensure_zero_offset_contiguous(scatter_pad_grad(d_o_s, align_plan)).unsqueeze(0)
                else:
                    q_b = _ensure_zero_offset_contiguous(q_c[s0:s1])
                    k_b = _ensure_zero_offset_contiguous(k_c[s0:s1])
                    v_b = _ensure_zero_offset_contiguous(v_c[s0:s1])
                    fb_b = _ensure_zero_offset_contiguous(fb_c[s0:s1])
                    beta_b = _ensure_zero_offset_contiguous(beta_c[s0:s1])
                    g_b = _ensure_zero_offset_contiguous(g_c[s0:s1])
                    d_o_b = _ensure_zero_offset_contiguous(d_o_c[b_idx : b_idx + 1])

                grads = mega_kda_grad_op(
                    d_o_b, q_b, k_b, v_b, fb_b, beta_b, g_b,
                    wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c,
                    bwd_caches[b_idx], bufs.comm_send_buf, bufs.comm_recv_buf, bufs.event_counters,
                    num_heads=spec.num_heads, head_dim=spec.head_dim, chunk_size=spec.chunk_size,
                    cp_size=spec.cp_size, cp_rank=spec.cp_rank, cp_mode=spec.cp_mode,
                    has_lower_bound=(ctx.lower_bound is not None),
                    lower_bound=(ctx.lower_bound if ctx.lower_bound is not None else 0.0),
                    norm_eps=ctx.norm_eps, scale=ctx.scale,
                    varlen_meta=varlen_meta, has_varlen=ctx.has_varlen,
                )
                act_grads = grads[:6]
                if align_plan is not None:
                    unpadded = gather_unpad_grads(act_grads, align_plan)
                    act_grads = unshift_grads_bwd(unpadded, align_plan, ctx.cp_group)
                d_q_all[s0:s1].copy_(act_grads[0])
                d_k_all[s0:s1].copy_(act_grads[1])
                d_v_all[s0:s1].copy_(act_grads[2])
                d_g_all[s0:s1].copy_(act_grads[3])
                d_beta_all[s0:s1].copy_(act_grads[4])
                d_g_out_all[s0:s1].copy_(act_grads[5])
                if acc is None:
                    acc = list(grads[6:10])
                else:
                    for dst_g, src_g in zip(acc, grads[6:10]):
                        dst_g.add_(src_g)
            bufs.record_completion(q_c.device)

            assert acc is not None
            d_w_conv_t = acc[0].to(ctx.w_conv_dtype)
            return (
                d_q_all, d_k_all, d_v_all, d_g_all, d_beta_all, d_g_out_all,
                d_w_conv_t[0].unsqueeze(1), d_w_conv_t[1].unsqueeze(1), d_w_conv_t[2].unsqueeze(1),
                acc[1], acc[2], acc[3].to(ctx.o_norm_dtype),
                None, None, None, None, None, None, None, None, None, None, None, None, None,
                None, None, None,
            )
        finally:
            pool.release_graph(bufs)


class MegaKda(nn.Module):
    """Whole-layer Kimi Delta Attention (KDA) megakernel module with Forward & Backward.

    Supports:
    - CP=1 (single NPU, 3-phase L2-resident fused forward & backward, B>=1 and varlen)
    - CP>1 with cp_mode in {"auto", "ulysses", "allgather", "prefix_sum"}
    - Both low-rank output gate (g_a_proj -> g_b_proj) and full-rank g_proj
    - Both safe lower-bounded decay gate (lower_bound=-5.0) and standard softplus gate (lower_bound=None)
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        head_dim: int = 128,
        chunk_size: int = 64,
        conv_size: int = 4,
        use_full_rank_gate: bool = False,
        gate_lower_bound: float | None = -5.0,
        rms_norm_eps: float = 1e-6,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_group: Any = None,
        cp_mode: str = "auto",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        share_pool: bool = True,
    ) -> None:
        """Initialize MegaKda weights without triggering NPU runtime initialization on CPU.

        Args:
            hidden_size: Model hidden dimension.
            num_heads: Total number of attention heads (must be positive and even).
            head_dim: Head dimension (must be 128).
            chunk_size: Recurrence chunk length (must be 64).
            conv_size: Short causal convolution kernel width (must be 4).
            use_full_rank_gate: Use full-rank g_proj instead of low-rank g_a_proj/g_b_proj.
            gate_lower_bound: Optional lower bound for the decay gate (default -5.0).
            rms_norm_eps: Epsilon for gated RMSNorm.
            cp_size: Context-parallel world size.
            cp_rank: Rank index within cp_group.
            cp_group: Optional torch.distributed process group for CP>1.
            cp_mode: CP communication mode ('auto', 'ulysses', 'allgather', or 'prefix_sum').
            dtype: Activation and linear projection weight dtype (must be torch.bfloat16).
            device: Initial device for parameters (None stays on CPU).
            share_pool: Share one process-wide SHMEM buffer pool per ``(device, cp_group)``
                assuming sequential single-stream layer execution (default True). Set False
                if different layers run concurrently on separate NPU streams.
        """
        super().__init__()
        self._validate_init_args(
            hidden_size, num_heads, head_dim, chunk_size, conv_size,
            cp_size, cp_rank, cp_group, cp_mode, dtype,
            gate_lower_bound, rms_norm_eps,
        )

        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.conv_size = int(conv_size)
        self.use_full_rank_gate = bool(use_full_rank_gate)
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = float(rms_norm_eps)
        self.cp_size = int(cp_size)
        self.cp_rank = int(cp_rank)
        self.cp_group = cp_group
        self.cp_mode = str(cp_mode)
        self.share_pool = bool(share_pool)
        self._k_shift_warned = False
        self.scale = 1.0 / math.sqrt(self.head_dim)

        proj_dim = self.num_heads * self.head_dim
        kw = {"dtype": dtype, "device": device}

        self.q_proj = nn.Linear(self.hidden_size, proj_dim, bias=False, **kw)
        self.k_proj = nn.Linear(self.hidden_size, proj_dim, bias=False, **kw)
        self.v_proj = nn.Linear(self.hidden_size, proj_dim, bias=False, **kw)
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False, **kw)
        self.f_b_proj = nn.Linear(self.head_dim, proj_dim, bias=False, **kw)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False, **kw)
        if self.use_full_rank_gate:
            self.g_proj: nn.Linear | None = nn.Linear(self.hidden_size, proj_dim, bias=False, **kw)
            self.g_a_proj: nn.Linear | None = None
            self.g_b_proj: nn.Linear | None = None
        else:
            self.g_proj = None
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False, **kw)
            self.g_b_proj = nn.Linear(self.head_dim, proj_dim, bias=False, **kw)

        self.q_conv1d_weight = nn.Parameter(torch.empty((proj_dim, 1, self.conv_size), **kw))
        self.k_conv1d_weight = nn.Parameter(torch.empty((proj_dim, 1, self.conv_size), **kw))
        self.v_conv1d_weight = nn.Parameter(torch.empty((proj_dim, 1, self.conv_size), **kw))
        self.A_log = nn.Parameter(  # pylint: disable=invalid-name
            torch.zeros((self.num_heads,), dtype=torch.float32, device=device)
        )
        self.dt_bias = nn.Parameter(torch.zeros((proj_dim,), dtype=torch.float32, device=device))
        self.o_norm_weight = nn.Parameter(torch.ones((self.head_dim,), **kw))
        self.o_proj = nn.Linear(proj_dim, self.hidden_size, bias=False, **kw)

        self._register_runtime_buffers(dtype=dtype, device=device)

        self._pool: MegaKdaResourcePool | None = None
        self._pool_device: torch.device | None = None
        self._ulysses_cp1_pool: MegaKdaResourcePool | None = None
        self._ulysses_cp1_device: torch.device | None = None
        self._shmem_coexist_warned = False
        self._sched_cache: OrderedDict[tuple[int, str, int, int, str], MegaKdaScheduleSpec] = OrderedDict()
        self.reset_parameters()

    def _register_runtime_buffers(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        """Register non-persistent runtime placeholder buffers for kernel launch."""
        self.register_buffer("_dummy_x", torch.zeros((1,), dtype=dtype, device=device), persistent=False)
        self.register_buffer(
            "_dummy_varlen_meta", torch.zeros((16,), dtype=torch.int32, device=device), persistent=False,
        )
        self.register_buffer(
            "_dummy_cfg",
            torch.tensor(list(DUMMY_RUNTIME_CONFIG_BYTES), dtype=torch.uint8, device=device),
            persistent=False,
        )

    @staticmethod
    def _validate_cp_group(cp_size: int, cp_rank: int, cp_group: Any, *, require_initialized: bool) -> None:
        """Validate CP process group presence and rank/size consistency."""
        if cp_size <= 1:
            return
        if require_initialized:
            if cp_group is None:
                raise ValueError(f"cp_group is required when cp_size={cp_size} > 1")
            if not dist.is_initialized():
                raise RuntimeError("torch.distributed must be initialized when cp_size > 1")
        if cp_group is not None and dist.is_initialized():
            group_size = dist.get_world_size(cp_group)
            group_rank = dist.get_rank(cp_group)
            if group_size != cp_size or group_rank != cp_rank:
                raise ValueError(
                    f"cp_group mismatch: group has size={group_size}, rank={group_rank}, "
                    f"expected cp_size={cp_size}, cp_rank={cp_rank}"
                )
        elif cp_group is None and dist.is_initialized() and dist.get_world_size() != cp_size:
            raise ValueError(
                f"cp_group is required when cp_size={cp_size} differs from WORLD size {dist.get_world_size()}"
            )

    @staticmethod
    def _validate_int_args(named_values: tuple[tuple[str, Any], ...]) -> None:
        """Ensure integer constructor hyperparameters are strict ints (not bools or floats)."""
        for name, val in named_values:
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"{name} must be an int, got {type(val).__name__}")

    @staticmethod
    def _validate_float_args(gate_lower_bound: float | None, rms_norm_eps: float) -> None:
        """Validate floating-point constructor hyperparameters."""
        if isinstance(rms_norm_eps, bool) or not isinstance(rms_norm_eps, (int, float)):
            raise TypeError(f"rms_norm_eps must be a float, got {type(rms_norm_eps).__name__}")
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be finite and positive, got {rms_norm_eps}")
        if gate_lower_bound is not None:
            if isinstance(gate_lower_bound, bool) or not isinstance(gate_lower_bound, (int, float)):
                raise TypeError(f"gate_lower_bound must be float or None, got {type(gate_lower_bound).__name__}")
            if not math.isfinite(gate_lower_bound):
                raise ValueError(f"gate_lower_bound must be finite or None, got {gate_lower_bound}")

    @staticmethod
    def _validate_init_args(
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        chunk_size: int,
        conv_size: int,
        cp_size: int,
        cp_rank: int,
        cp_group: Any,
        cp_mode: str,
        dtype: torch.dtype,
        gate_lower_bound: float | None,
        rms_norm_eps: float,
    ) -> None:
        """Validate constructor hyperparameters."""
        MegaKda._validate_int_args((
            ("hidden_size", hidden_size),
            ("num_heads", num_heads),
            ("head_dim", head_dim),
            ("chunk_size", chunk_size),
            ("conv_size", conv_size),
            ("cp_size", cp_size),
            ("cp_rank", cp_rank),
        ))
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError(f"hidden_size ({hidden_size}) and num_heads ({num_heads}) must be positive")
        if num_heads % 2 != 0:
            raise ValueError(f"MegaKda requires an even num_heads, got {num_heads}")
        if conv_size != 4:
            raise ValueError(f"MegaKda currently supports conv_size=4, got {conv_size}")
        if head_dim != 128 or chunk_size != 64:
            raise ValueError(
                f"MegaKda currently supports head_dim=128 and chunk_size=64, got {head_dim}, {chunk_size}"
            )
        if cp_size <= 0 or not 0 <= cp_rank < cp_size:
            raise ValueError(f"Invalid CP config: cp_size={cp_size}, cp_rank={cp_rank}")
        if dtype != torch.bfloat16:
            raise ValueError(f"MegaKda currently supports dtype=torch.bfloat16, got {dtype}")
        MegaKda._validate_float_args(gate_lower_bound, rms_norm_eps)
        MegaKda._validate_cp_group(cp_size, cp_rank, cp_group, require_initialized=False)
        resolve_cp_mode(cp_mode, cp_size=cp_size, num_heads=num_heads, seq_local=chunk_size)

    def reset_parameters(self) -> None:
        """Initialize short-convolution parameters deterministically."""
        bound = 1.0 / math.sqrt(self.conv_size)
        with torch.no_grad():
            for param in (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight):
                param.uniform_(-bound, bound)

    def _apply(self, fn: Any, recurse: bool = True) -> MegaKda:
        """Preserve FP32 control parameters (A_log, dt_bias) and release stale device pools."""
        result = super()._apply(
            preserve_fp32_parameters(self, fn, ("A_log", "dt_bias")),
            recurse=recurse,
        )
        new_device = normalize_device(self.q_proj.weight.device)
        if (self._pool is not None and self._pool_device != new_device) or (
            self._ulysses_cp1_pool is not None and self._ulysses_cp1_device != new_device
        ):
            self.release_resources()
        return result

    def _ensure_pool(self, device: torch.device) -> MegaKdaResourcePool:
        """Lazily attach to the process-shared resource pool for the active device."""
        norm_dev = normalize_device(device)
        if self._pool is not None and self._pool_device == norm_dev:
            return self._pool
        if self._pool is not None:
            self._pool.release()
        self._pool = MegaKdaResourcePool(
            norm_dev, cp_group=self.cp_group, cp_size=self.cp_size, share_pool=self.share_pool
        )
        self._pool_device = norm_dev
        return self._pool

    def _ensure_ulysses_cp1_pool(self, device: torch.device) -> MegaKdaResourcePool:
        """Lazily attach to the CP=1 pool used after Ulysses all-to-all."""
        norm_dev = normalize_device(device)
        if self._ulysses_cp1_pool is not None and self._ulysses_cp1_device == norm_dev:
            return self._ulysses_cp1_pool
        if self._ulysses_cp1_pool is not None:
            self._ulysses_cp1_pool.release()
        self._ulysses_cp1_pool = MegaKdaResourcePool(
            norm_dev, cp_group=None, cp_size=1, share_pool=self.share_pool
        )
        self._ulysses_cp1_device = norm_dev
        return self._ulysses_cp1_pool

    def _validate_runtime_state(self, tensor: torch.Tensor, *, check_hidden: bool = True) -> None:
        """Validate NPU device, arch22, BF16 dtypes, FP32 controls, CP group, and hidden size."""
        if tensor.device.type != "npu":
            raise TypeError(f"MegaKda requires NPU hidden_states, got device={tensor.device}")
        _require_arch22(tensor.device)
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"MegaKda requires bfloat16 hidden_states, got dtype={tensor.dtype}")
        if check_hidden and tensor.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden_states last dimension {self.hidden_size}, got {tensor.shape[-1]}"
            )
        if self.A_log.dtype != torch.float32 or self.dt_bias.dtype != torch.float32:
            raise TypeError(
                f"MegaKda requires FP32 A_log and dt_bias, got {self.A_log.dtype} and {self.dt_bias.dtype}"
            )
        in_dev = normalize_device(tensor.device)
        gate_params = (
            (self.g_proj.weight,) if self.use_full_rank_gate
            else (self.g_a_proj.weight, self.g_b_proj.weight)
        )
        bf16_params = (
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.f_a_proj.weight, self.f_b_proj.weight, self.b_proj.weight,
            *gate_params,
            self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
            self.o_norm_weight, self.o_proj.weight,
        )
        for param in bf16_params:
            if param.dtype != torch.bfloat16:
                raise TypeError(f"MegaKda projection/conv/norm parameters must be bfloat16, got {param.dtype}")
            if param.device != in_dev:
                raise RuntimeError(f"MegaKda parameter device {param.device} does not match input device {in_dev}")
        if self.A_log.device != in_dev or self.dt_bias.device != in_dev:
            raise RuntimeError(f"MegaKda FP32 control parameters must reside on input device {in_dev}")
        self._validate_cp_group(self.cp_size, self.cp_rank, self.cp_group, require_initialized=True)

    def _get_schedule(
        self,
        seq_local: int,
        device: torch.device,
        cp_mode_override: str | None = None,
        cp_size_override: int | None = None,
        num_heads_override: int | None = None,
    ) -> tuple[MegaKdaScheduleSpec, torch.Tensor, int]:
        """Resolve and cache schedule parameters keyed by shape, CP settings, and device."""
        mode_str = cp_mode_override if cp_mode_override is not None else self.cp_mode
        cp_s = cp_size_override if cp_size_override is not None else self.cp_size
        cp_r = 0 if cp_s == 1 else self.cp_rank
        n_h = num_heads_override if num_heads_override is not None else self.num_heads
        key = (seq_local, mode_str, cp_s, n_h, str(normalize_device(device)))
        spec = self._sched_cache.get(key)
        if spec is not None:
            self._sched_cache.move_to_end(key)
        else:
            num_cube_cores = _detect_num_cube_cores(device)
            spec = resolve_schedule_spec(
                seq_local=seq_local,
                hidden_size=self.hidden_size,
                num_heads=n_h,
                head_dim=self.head_dim,
                cp_size=cp_s,
                cp_rank=cp_r,
                cp_mode=mode_str,
                chunk_size=self.chunk_size,
                use_full_rank_gate=self.use_full_rank_gate,
                num_cube_cores=num_cube_cores,
            )
            self._sched_cache[key] = spec
            if len(self._sched_cache) > _SCHED_CACHE_MAX:
                self._sched_cache.popitem(last=False)
        return spec, self._dummy_cfg, 256

    def _resolve_align_flag(self) -> bool:
        """Read HYPER_MEGA_KDA_ALIGN_VARLEN and warn once if CLOSE_MATMUL_K_SHIFT != 1."""
        align = resolve_align_varlen_flag()
        if align and not self._k_shift_warned and os.environ.get("CLOSE_MATMUL_K_SHIFT") != "1":
            self._k_shift_warned = True
            warnings.warn(
                "HYPER_MEGA_KDA_ALIGN_VARLEN=1 is active without CLOSE_MATMUL_K_SHIFT=1; "
                "set CLOSE_MATMUL_K_SHIFT=1 to guarantee end-to-end 0-ULP outer linear parity.",
                RuntimeWarning,
                stacklevel=3,
            )
        return align

    def _resolve_effective_cp_mode(self, cp_mode: str | None, seq_local: int) -> tuple[int, str]:
        """Resolve CP mode ID with safe fallback to ulysses for short sequences or active external SHMEM."""
        mode_str = cp_mode if cp_mode is not None else self.cp_mode
        mode_id = resolve_cp_mode(
            mode_str, cp_size=self.cp_size, num_heads=self.num_heads, seq_local=seq_local,
        )
        can_ulysses = self.num_heads % self.cp_size == 0 and (self.num_heads // self.cp_size) % 2 == 0
        if self.cp_size > 1 and mode_id != CP_MODE_ULYSSES and seq_local < self.chunk_size:
            if can_ulysses:
                return CP_MODE_ULYSSES, "ulysses"
            raise ValueError(
                f"CP={self.cp_size} state-passing requires seq_local >= {self.chunk_size} "
                f"(got {seq_local}), and num_heads={self.num_heads} cannot fall back to ulysses"
            )
        if self.cp_size > 1 and mode_id != CP_MODE_ULYSSES and mode_str == "auto":
            has_external, same_root, _ = probe_external_shmem_owner(self._pool, self.cp_group)
            if has_external:
                if can_ulysses:
                    if not self._shmem_coexist_warned:
                        self._shmem_coexist_warned = True
                        warnings.warn(
                            "Detected an active external SHMEM Runtime (e.g. MegaMoeExperts); "
                            "cp_mode='auto' is selecting 'ulysses' to avoid pinning the SHMEM "
                            "reference count and blocking shmem.restart() dynamic growth.",
                            RuntimeWarning,
                            stacklevel=3,
                        )
                    return CP_MODE_ULYSSES, "ulysses"
                if not same_root:
                    raise RuntimeError(
                        "An active external SHMEM Runtime uses a different ordered process group than "
                        f"MegaKda cp_group, and num_heads={self.num_heads} cannot fall back to cp_mode='ulysses'."
                    )
        return mode_id, mode_str

    def _resolve_varlen(
        self,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
        seq_local: int,
        cp_rank: int,
        cp_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, bool]:
        """Return cached or freshly built packed varlen metadata tensor."""
        cu_tuple = _normalize_cu_seqlens(cu_seqlens, cu_seqlens_cpu, seq_local * cp_size)
        if cu_tuple is None:
            return self._dummy_varlen_meta, False
        key = (cu_tuple, seq_local, cp_rank, cp_size, self.chunk_size, str(normalize_device(device)))
        with _VARLEN_CACHE_LOCK:
            cached = _GLOBAL_VARLEN_META_CACHE.get(key)
            if cached is not None:
                _GLOBAL_VARLEN_META_CACHE.move_to_end(key)
                return cached, True
        meta = build_varlen_meta(cu_tuple, seq_local, cp_rank, cp_size, self.chunk_size, device)
        with _VARLEN_CACHE_LOCK:
            _GLOBAL_VARLEN_META_CACHE[key] = meta
            if len(_GLOBAL_VARLEN_META_CACHE) > _GLOBAL_VARLEN_META_CACHE_MAX:
                _GLOBAL_VARLEN_META_CACHE.popitem(last=False)
        return meta, True

    def _needs_grad(self, hidden_states: torch.Tensor) -> bool:
        """Return whether autograd must be recorded for any input or parameter."""
        if not torch.is_grad_enabled():
            return False
        tracked: list[torch.Tensor] = [
            hidden_states,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.f_a_proj.weight, self.f_b_proj.weight, self.b_proj.weight,
            self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
            self.A_log, self.dt_bias, self.o_norm_weight, self.o_proj.weight,
        ]
        if self.use_full_rank_gate:
            assert self.g_proj is not None
            tracked.append(self.g_proj.weight)
        else:
            assert self.g_a_proj is not None and self.g_b_proj is not None
            tracked.extend((self.g_a_proj.weight, self.g_b_proj.weight))
        return any(t.requires_grad for t in tracked)

    def _gate_weight_a(self) -> torch.Tensor:
        """Return g_proj.weight or g_a_proj.weight matching the configured gate mode."""
        if self.use_full_rank_gate:
            assert self.g_proj is not None
            return self.g_proj.weight
        assert self.g_a_proj is not None
        return self.g_a_proj.weight

    def project_inputs(self, x2d: torch.Tensor, *, allow_grouped: bool = True) -> tuple[torch.Tensor, ...]:
        """Project 2D hidden states [T, D] into (q, k, v, fb, beta, g) for inference.

        Args:
            x2d: 2D BF16 input tensor of shape [T, hidden_size].
            allow_grouped: Allow npu_grouped_matmul for large full-rank gate batches.

        Returns:
            Tuple (q_in, k_in, v_in, fb_in, beta_in, g_in).
        """
        grouped = allow_grouped and self.use_full_rank_gate and x2d.device.type == "npu" and x2d.shape[0] >= 512
        if grouped:
            import torch_npu  # pylint: disable=import-outside-toplevel

            assert self.g_proj is not None
            q_in, k_in, v_in, g_in, fa_in, beta_in = torch_npu.npu_grouped_matmul(
                [x2d] * 6,
                [
                    self.q_proj.weight.t(), self.k_proj.weight.t(), self.v_proj.weight.t(),
                    self.g_proj.weight.t(), self.f_a_proj.weight.t(), self.b_proj.weight.t(),
                ],
                split_item=0,
                group_type=-1,
            )
        else:
            q_in = F.linear(x2d, self.q_proj.weight)
            k_in = F.linear(x2d, self.k_proj.weight)
            v_in = F.linear(x2d, self.v_proj.weight)
            if self.use_full_rank_gate:
                assert self.g_proj is not None
                g_in = F.linear(x2d, self.g_proj.weight)
            else:
                assert self.g_a_proj is not None and self.g_b_proj is not None
                g_in = F.linear(F.linear(x2d, self.g_a_proj.weight), self.g_b_proj.weight)
            fa_in = F.linear(x2d, self.f_a_proj.weight)
            beta_in = F.linear(x2d, self.b_proj.weight)
        fb_in = F.linear(fa_in, self.f_b_proj.weight)
        return q_in, k_in, v_in, fb_in, beta_in, g_in

    def _project_inputs_train(
        self, x2d: torch.Tensor, *, allow_grouped: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Project 2D hidden states [T, D] with autograd-optimized GEMM paths."""
        grouped = allow_grouped and self.use_full_rank_gate and x2d.device.type == "npu" and x2d.shape[0] >= 512
        if grouped:
            assert self.g_proj is not None
            q_in, k_in, v_in, g_in, fa_in, beta_in = _GroupedProjections.apply(
                x2d, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight,
                self.f_a_proj.weight, self.b_proj.weight,
            )
        else:
            q_in = _WeightMajorLinear.apply(x2d, self.q_proj.weight)
            k_in = _WeightMajorLinear.apply(x2d, self.k_proj.weight)
            v_in = _WeightMajorLinear.apply(x2d, self.v_proj.weight)
            if self.use_full_rank_gate:
                assert self.g_proj is not None
                g_in = _WeightMajorLinear.apply(x2d, self.g_proj.weight)
            else:
                assert self.g_a_proj is not None and self.g_b_proj is not None
                g_in = F.linear(F.linear(x2d, self.g_a_proj.weight), self.g_b_proj.weight)
            fa_in = F.linear(x2d, self.f_a_proj.weight)
            beta_in = F.linear(x2d, self.b_proj.weight)
        fb_in = F.linear(fa_in, self.f_b_proj.weight)
        return q_in, k_in, v_in, fb_in, beta_in, g_in, grouped

    def _project_output_2d(self, o2d: torch.Tensor, grouped: bool, need_grad: bool) -> torch.Tensor:
        """Apply output projection o_proj on 2D [T, H*d] normalized attention output."""
        if need_grad:
            if grouped:
                out_2d, = _GroupedProjections.apply(o2d, self.o_proj.weight)
                return out_2d
            return _WeightMajorLinear.apply(o2d, self.o_proj.weight)
        if grouped:
            import torch_npu  # pylint: disable=import-outside-toplevel

            out_2d, = torch_npu.npu_grouped_matmul(
                [o2d], [self.o_proj.weight.t()], split_item=0, group_type=-1,
            )
            return out_2d
        return F.linear(o2d, self.o_proj.weight)

    def _prepare_stateful_comm_bufs(
        self,
        device: torch.device,
        bufs: MegaKdaBuffers,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Validate and pack initial_state / conv_state into CP=1 stateful comm buffers."""
        num_heads, head_dim = self.num_heads, self.head_dim
        if initial_state is not None and tuple(initial_state.shape) != (num_heads, head_dim, head_dim):
            raise ValueError(
                f"Expected initial_state shape {(num_heads, head_dim, head_dim)}, got {tuple(initial_state.shape)}"
            )
        if conv_state is not None and tuple(conv_state.shape) != (3, 3, num_heads * head_dim):
            raise ValueError(
                f"Expected conv_state shape {(3, 3, num_heads * head_dim)}, got {tuple(conv_state.shape)}"
            )
        h_bytes = num_heads * head_dim * head_dim * 4
        halo_off = _align_up_512(h_bytes)
        conv_bytes = 3 * 3 * num_heads * head_dim * 2
        if initial_state is not None or conv_state is not None:
            recv_buf = torch.empty((halo_off + _align_up_512(conv_bytes),), dtype=torch.uint8, device=device)
            if initial_state is not None:
                recv_buf[:h_bytes].view(torch.float32).view(num_heads, head_dim, head_dim).copy_(
                    initial_state.to(dtype=torch.float32, device=device)
                )
            if conv_state is not None:
                recv_buf[halo_off : halo_off + conv_bytes].view(torch.bfloat16).view(
                    3, 3, num_heads * head_dim
                ).copy_(conv_state.to(dtype=torch.bfloat16, device=device))
        else:
            recv_buf = bufs.comm_recv_buf
        send_buf = (
            torch.empty((_align_up_512(h_bytes),), dtype=torch.uint8, device=device)
            if return_final_state else bufs.comm_send_buf
        )
        return send_buf, recv_buf, h_bytes

    def _extract_final_state(
        self,
        send_buf: torch.Tensor,
        h_bytes: int,
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        ckpt_idx: int,
        cu_tuple: tuple[int, ...] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract checkpointed recurrent H state and document-bounded 3-token conv state."""
        final_h = send_buf[:h_bytes].view(torch.float32).view(self.num_heads, self.head_dim, self.head_dim)
        end_pos = (ckpt_idx + 1) * self.chunk_size
        final_conv = torch.stack(
            [q_c[end_pos - 3 : end_pos], k_c[end_pos - 3 : end_pos], v_c[end_pos - 3 : end_pos]],
            dim=0,
        ).contiguous()
        if cu_tuple is not None:
            last_doc_start = max((b for b in cu_tuple if b < end_pos), default=0)
            invalid_prefix = max(0, min(3, last_doc_start - (end_pos - 3)))
            if invalid_prefix > 0:
                final_conv[:, :invalid_prefix, :].zero_()
        return final_h, final_conv

    def _run_cp1_stateful_core(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        ckpt_chunk_idx: int | None = None,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute the CP=1 stateful core on pre-projected [S_local, ...] tensors."""
        if self.cp_size != 1:
            raise ValueError("CP=1 stateful core requires cp_size=1")
        seq_local = q_in.shape[0]
        device = q_in.device
        num_chunks = seq_local // self.chunk_size
        spec, cfg_tensor, ev_cap = self._get_schedule(
            seq_local, device, cp_mode_override="auto", cp_size_override=1,
        )
        bufs = self._ensure_pool(device).get(spec, ev_cap)
        cu_tuple = _normalize_cu_seqlens(cu_seqlens, cu_seqlens_cpu, seq_local)
        varlen_meta, has_varlen = self._resolve_varlen(
            cu_seqlens, cu_seqlens_cpu, seq_local, 0, 1, device
        )

        state_flags = (
            (1 if initial_state is not None else 0)
            | (2 if conv_state is not None else 0)
            | (4 if return_final_state else 0)
        )
        cp_mode_val = (8 + state_flags) if state_flags != 0 else spec.cp_mode
        ckpt_idx = (num_chunks - 1) if ckpt_chunk_idx is None else int(ckpt_chunk_idx)
        if state_flags != 0 and not 0 <= ckpt_idx < num_chunks:
            raise ValueError(f"ckpt_chunk_idx={ckpt_idx} out of range [0, {num_chunks})")

        send_buf, recv_buf, h_bytes = self._prepare_stateful_comm_bufs(
            device, bufs, initial_state, conv_state, return_final_state,
        )
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        fb_c = _ensure_zero_offset_contiguous(fb_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        o_normed = torch.empty((1, seq_local, self.num_heads * self.head_dim), device=device, dtype=q_c.dtype)

        bufs.prepare_stream(device)
        _invoke_kda_fwd_kernel(
            self._dummy_x, q_c, k_c, v_c, self.f_a_proj.weight, fb_c, beta_c,
            self._gate_weight_a(), g_c,
            _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.A_log),
            _ensure_zero_offset_contiguous(self.dt_bias),
            _ensure_zero_offset_contiguous(self.o_norm_weight),
            self.o_proj.weight,
            send_buf, recv_buf, cfg_tensor, bufs.event_counters, bufs.diagnostic_buffer,
            _fresh_dummy_bwd_cache(device), o_normed, spec,
            lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
            save_for_bwd=False, varlen_meta=varlen_meta, has_varlen=has_varlen,
            cp_size_override=1,
            cp_rank_override=(ckpt_idx if state_flags != 0 else 0),
            cp_mode_override=cp_mode_val,
        )
        bufs.record_completion(device)

        if not return_final_state:
            return o_normed, None, None
        final_h, final_conv = self._extract_final_state(send_buf, h_bytes, q_c, k_c, v_c, ckpt_idx, cu_tuple)
        return o_normed, final_h, final_conv

    def forward_preprojected(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        ckpt_chunk_idx: int | None = None,
        out_rows: slice | int | None = None,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run CP=1 core and output projection from already-projected [S_local, ...] tensors.

        Args:
            q_in: Pre-projected queries [S_local, H*d].
            k_in: Pre-projected keys [S_local, H*d].
            v_in: Pre-projected values [S_local, H*d].
            fb_in: Pre-projected decay gate logits [S_local, H*d].
            beta_in: Pre-projected beta logits [S_local, H].
            g_in: Pre-projected output gate logits [S_local, H*d].
            initial_state: Optional initial recurrent state [H, d, d].
            conv_state: Optional initial rolling 3-token conv state [3, 3, H*d].
            return_final_state: Whether to return (out, final_h, final_conv).
            ckpt_chunk_idx: Optional chunk index at which to checkpoint final state.
            out_rows: Optional row slice/index before o_proj.
            cu_seqlens: Optional cumulative sequence lengths.
            cu_seqlens_cpu: Optional CPU copy of cu_seqlens.

        Returns:
            Output tensor [S_out, hidden_size], or tuple with final states when requested.
        """
        self._validate_runtime_state(q_in, check_hidden=False)
        if self.cp_size != 1:
            raise ValueError("forward_preprojected requires cp_size=1")
        if torch.is_grad_enabled() and (
            any(t.requires_grad for t in (q_in, k_in, v_in, fb_in, beta_in, g_in))
            or self._needs_grad(q_in)
        ):
            raise ValueError("forward_preprojected is inference-only; wrap in torch.no_grad()")
        o_normed, final_h, final_conv = self._run_cp1_stateful_core(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            initial_state=initial_state, conv_state=conv_state,
            return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        )
        o2d = o_normed.squeeze(0)
        if out_rows is not None:
            o2d = o2d[out_rows]
            if o2d.dim() == 1:
                o2d = o2d.unsqueeze(0)
        out_2d = F.linear(o2d, self.o_proj.weight)
        if return_final_state:
            return out_2d, final_h, final_conv
        return out_2d

    def _run_ulysses_core(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        seq_local: int,
        batch_size: int,
        need_grad: bool,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
        *,
        align_varlen: bool = False,
    ) -> torch.Tensor:
        """Unified Ulysses CP>1 path (both training and inference) via AllToAll + CP=1 fast path."""
        h_local = self.num_heads // self.cp_size
        h0 = self.cp_rank * h_local
        d = self.head_dim
        d0, d1 = h0 * d, (h0 + h_local) * d
        seq_full = seq_local * self.cp_size
        total_full = batch_size * seq_full
        device = q_in.device

        q_u = _UlyssesAllToAll.apply(q_in.view(batch_size, seq_local, self.num_heads * d), self.cp_group, 2, 1)
        k_u = _UlyssesAllToAll.apply(k_in.view(batch_size, seq_local, self.num_heads * d), self.cp_group, 2, 1)
        v_u = _UlyssesAllToAll.apply(v_in.view(batch_size, seq_local, self.num_heads * d), self.cp_group, 2, 1)
        fb_u = _UlyssesAllToAll.apply(fb_in.view(batch_size, seq_local, self.num_heads * d), self.cp_group, 2, 1)
        b_u = _UlyssesAllToAll.apply(beta_in.view(batch_size, seq_local, self.num_heads), self.cp_group, 2, 1)
        g_u = _UlyssesAllToAll.apply(g_in.view(batch_size, seq_local, self.num_heads * d), self.cp_group, 2, 1)

        q_u = q_u.reshape(total_full, h_local * d).contiguous()
        k_u = k_u.reshape(total_full, h_local * d).contiguous()
        v_u = v_u.reshape(total_full, h_local * d).contiguous()
        fb_u = fb_u.reshape(total_full, h_local * d).contiguous()
        b_u = b_u.reshape(total_full, h_local).contiguous()
        g_u = g_u.reshape(total_full, h_local * d).contiguous()

        cu_u = tuple(range(0, total_full + 1, seq_full)) if batch_size > 1 else cu_seqlens
        cu_u_cpu = None if batch_size > 1 else cu_seqlens_cpu
        cu_u_tuple = _normalize_cu_seqlens(cu_u, cu_u_cpu, total_full)
        eff_align = align_varlen or (batch_size > 1 and (seq_full % self.chunk_size) != 0)
        plan_u = build_chunk_align_plan(
            cu_u_tuple, total_full, 0, 1, self.chunk_size, device, align_varlen=eff_align,
        )
        seq_kernel = plan_u.local_pad_len if plan_u is not None else total_full
        spec_u, cfg_u, ev_u = self._get_schedule(
            seq_kernel, device, cp_mode_override="allgather", cp_size_override=1, num_heads_override=h_local,
        )
        pool_u = self._ensure_ulysses_cp1_pool(device)
        bufs_u = pool_u.get(spec_u, ev_u)
        if plan_u is not None:
            varlen_meta_u, has_varlen_u = build_local_varlen_meta(plan_u, self.chunk_size, device)
        else:
            varlen_meta_u, has_varlen_u = self._resolve_varlen(cu_u, cu_u_cpu, total_full, 0, 1, device)

        if need_grad:
            o_norm_u = _MegaKdaCoreFunction.apply(
                q_u, k_u, v_u, fb_u, b_u, g_u,
                self.q_conv1d_weight[d0:d1],
                self.k_conv1d_weight[d0:d1],
                self.v_conv1d_weight[d0:d1],
                self.A_log[h0 : h0 + h_local],
                self.dt_bias[d0:d1],
                self.o_norm_weight,
                self._dummy_x,
                self.f_a_proj.weight.detach(),
                self._gate_weight_a().detach(),
                self.o_proj.weight.detach(),
                pool_u, bufs_u, cfg_u, spec_u,
                self.gate_lower_bound, self.rms_norm_eps, self.scale,
                varlen_meta_u, has_varlen_u, plan_u, None,
            )
        else:
            if plan_u is not None:
                q_u, k_u, v_u, fb_u, b_u, g_u = scatter_pad_inputs((q_u, k_u, v_u, fb_u, b_u, g_u), plan_u)
            o_pad_u = torch.empty((1, seq_kernel, h_local * d), device=device, dtype=q_u.dtype)
            bufs_u.prepare_stream(device)
            _invoke_kda_fwd_kernel(
                self._dummy_x, q_u, k_u, v_u, self.f_a_proj.weight, fb_u, b_u,
                self._gate_weight_a(), g_u,
                _ensure_zero_offset_contiguous(self.q_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.k_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.v_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.A_log[h0 : h0 + h_local]),
                _ensure_zero_offset_contiguous(self.dt_bias[d0:d1]),
                _ensure_zero_offset_contiguous(self.o_norm_weight),
                self.o_proj.weight,
                bufs_u.comm_send_buf, bufs_u.comm_recv_buf, cfg_u,
                bufs_u.event_counters, bufs_u.diagnostic_buffer,
                _fresh_dummy_bwd_cache(device), o_pad_u, spec_u,
                lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
                save_for_bwd=False, varlen_meta=varlen_meta_u, has_varlen=has_varlen_u,
                cp_size_override=1, cp_rank_override=0,
            )
            bufs_u.record_completion(device)
            o_norm_u = (
                gather_unpad_output(o_pad_u.squeeze(0), plan_u).unsqueeze(0)
                if plan_u is not None else o_pad_u
            )

        return _UlyssesAllToAll.apply(o_norm_u.view(batch_size, seq_full, h_local, d), self.cp_group, 1, 2)

    def _forward_b1_stateful(
        self,
        x2d: torch.Tensor,
        *,
        was_3d: bool,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        ckpt_chunk_idx: int | None,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run CP=1 stateful inference for B=1."""
        if self.cp_size != 1:
            raise ValueError("Stateful initial_state/conv_state/return_final_state currently requires cp_size=1")
        q_in, k_in, v_in, fb_in, beta_in, g_in = self.project_inputs(x2d)
        o_normed, final_h, final_conv = self._run_cp1_stateful_core(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            initial_state=initial_state, conv_state=conv_state,
            return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        )
        grouped = self.use_full_rank_gate and x2d.device.type == "npu" and x2d.shape[0] >= 512
        out_2d = self._project_output_2d(o_normed.squeeze(0), grouped, need_grad=False)
        out_ret = out_2d.unsqueeze(0) if was_3d else out_2d
        if return_final_state:
            return out_ret, final_h, final_conv
        return out_ret

    def _forward_batched_stateful(
        self,
        x: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        ckpt_chunk_idx: int | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CP=1 stateful inference for fixed-length B>1 batches."""
        bsz, seq_local, dim = x.shape
        num_heads, head_dim = self.num_heads, self.head_dim
        if self.cp_size != 1:
            raise ValueError("Stateful initial_state/conv_state/return_final_state currently requires cp_size=1")
        if initial_state is not None and tuple(initial_state.shape) != (bsz, num_heads, head_dim, head_dim):
            raise ValueError(
                f"Expected initial_state shape {(bsz, num_heads, head_dim, head_dim)} for B={bsz}, "
                f"got {tuple(initial_state.shape)}"
            )
        if conv_state is not None and tuple(conv_state.shape) != (bsz, 3, 3, num_heads * head_dim):
            raise ValueError(
                f"Expected conv_state shape {(bsz, 3, 3, num_heads * head_dim)} for B={bsz}, "
                f"got {tuple(conv_state.shape)}"
            )
        total_tokens = bsz * seq_local
        x2d = x.view(total_tokens, dim)
        q_in, k_in, v_in, fb_in, beta_in, g_in = self.project_inputs(x2d)
        o_list, h_list, c_list = [], [], []
        for b_idx in range(bsz):
            s0, s1 = b_idx * seq_local, (b_idx + 1) * seq_local
            o_b, h_b, c_b = self._run_cp1_stateful_core(
                _ensure_zero_offset_contiguous(q_in[s0:s1]),
                _ensure_zero_offset_contiguous(k_in[s0:s1]),
                _ensure_zero_offset_contiguous(v_in[s0:s1]),
                _ensure_zero_offset_contiguous(fb_in[s0:s1]),
                _ensure_zero_offset_contiguous(beta_in[s0:s1]),
                _ensure_zero_offset_contiguous(g_in[s0:s1]),
                initial_state=(initial_state[b_idx] if initial_state is not None else None),
                conv_state=(conv_state[b_idx] if conv_state is not None else None),
                return_final_state=return_final_state,
                ckpt_chunk_idx=ckpt_chunk_idx,
            )
            o_list.append(o_b.squeeze(0))
            if return_final_state:
                assert h_b is not None and c_b is not None
                h_list.append(h_b)
                c_list.append(c_b)
        grouped = self.use_full_rank_gate and x2d.device.type == "npu" and total_tokens >= 512
        out_3d = self._project_output_2d(torch.cat(o_list, dim=0), grouped, need_grad=False).view(bsz, seq_local, dim)
        if return_final_state:
            return out_3d, torch.stack(h_list, dim=0), torch.stack(c_list, dim=0)
        return out_3d

    def _forward_batched_state_passing(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        cfg_tensor: torch.Tensor,
        ev_cap: int,
        batch_size: int,
        grouped: bool,
        need_grad: bool,
        *,
        varlen_meta: torch.Tensor | None = None,
        has_varlen: bool = False,
        align_plan: ChunkAlignPlan | None = None,
    ) -> torch.Tensor:
        """Run deterministic lockstep B>1 state-passing CP (AllGather / PrefixSum)."""
        seq_orig = align_plan.seq_local_orig if align_plan is not None else spec.seq_local
        seq_kernel, num_heads, head_dim = spec.seq_local, spec.num_heads, spec.head_dim
        total_tokens = batch_size * seq_orig
        meta = varlen_meta if varlen_meta is not None else self._dummy_varlen_meta
        pool = self._ensure_pool(q_in.device)
        bufs = pool.get(spec, ev_cap)
        if need_grad:
            o_normed_all = _MegaKdaBatchedStatePassingCoreFunction.apply(
                q_in, k_in, v_in, fb_in, beta_in, g_in,
                self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
                self.A_log, self.dt_bias, self.o_norm_weight,
                self._dummy_x,
                self.f_a_proj.weight.detach(),
                self._gate_weight_a().detach(),
                self.o_proj.weight.detach(),
                pool, bufs, cfg_tensor, spec, batch_size,
                self.gate_lower_bound, self.rms_norm_eps, self.scale, meta,
                has_varlen, align_plan, self.cp_group,
            )
            return self._project_output_2d(
                o_normed_all.view(total_tokens, num_heads * head_dim), grouped, need_grad=True
            ).view(batch_size, seq_orig, self.hidden_size)

        wcq = _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1))
        wck = _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1))
        wcv = _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1))
        a_log_c = _ensure_zero_offset_contiguous(self.A_log)
        dt_bias = _ensure_zero_offset_contiguous(self.dt_bias)
        o_norm_c = _ensure_zero_offset_contiguous(self.o_norm_weight)
        o_normed_all = torch.empty((batch_size, seq_orig, num_heads * head_dim), device=q_in.device, dtype=q_in.dtype)
        bufs.prepare_stream(q_in.device)
        for b_idx in range(batch_size):
            s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
            q_b = _ensure_zero_offset_contiguous(q_in[s0:s1])
            k_b = _ensure_zero_offset_contiguous(k_in[s0:s1])
            v_b = _ensure_zero_offset_contiguous(v_in[s0:s1])
            fb_b = _ensure_zero_offset_contiguous(fb_in[s0:s1])
            beta_b = _ensure_zero_offset_contiguous(beta_in[s0:s1])
            g_b = _ensure_zero_offset_contiguous(g_in[s0:s1])
            if align_plan is not None:
                shifted = shift_boundary_fwd((q_b, k_b, v_b, fb_b, beta_b, g_b), align_plan, self.cp_group)
                q_b, k_b, v_b, fb_b, beta_b, g_b = scatter_pad_inputs(shifted, align_plan)
            o_b = torch.empty((1, seq_kernel, num_heads * head_dim), device=q_in.device, dtype=q_in.dtype)
            _invoke_kda_fwd_kernel(
                self._dummy_x, q_b, k_b, v_b, self.f_a_proj.weight, fb_b, beta_b,
                self._gate_weight_a(), g_b,
                wcq, wck, wcv, a_log_c, dt_bias, o_norm_c, self.o_proj.weight,
                bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                bufs.event_counters, bufs.diagnostic_buffer,
                _fresh_dummy_bwd_cache(q_in.device), o_b, spec,
                lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
                save_for_bwd=False, varlen_meta=meta, has_varlen=has_varlen,
            )
            if align_plan is not None:
                o_loc = gather_unpad_output(o_b.squeeze(0), align_plan)
                o_normed_all[b_idx].copy_(unshift_output_fwd(o_loc, align_plan, self.cp_group))
            else:
                o_normed_all[b_idx].copy_(o_b.squeeze(0))
        bufs.record_completion(q_in.device)
        return self._project_output_2d(
            o_normed_all.view(total_tokens, num_heads * head_dim), grouped, need_grad=False
        ).view(batch_size, seq_orig, self.hidden_size)

    def _forward_batched_cp1(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        bsz: int,
        seq_local: int,
        dim: int,
        cp_mode: str | None,
        grouped: bool,
        need_grad: bool,
        align_varlen: bool,
    ) -> torch.Tensor:
        """Run fixed-length B>1 forward on CP=1 using packed varlen or per-sample alignment."""
        total_tokens = bsz * seq_local
        cu_batch = tuple(range(0, total_tokens + 1, seq_local))
        plan = build_chunk_align_plan(
            cu_batch, total_tokens, 0, 1, self.chunk_size, q_in.device,
            align_varlen=(align_varlen or (seq_local % self.chunk_size) != 0),
        )
        seq_kernel = plan.local_pad_len if plan is not None else total_tokens
        spec_f, cfg_f, ev_f = self._get_schedule(seq_kernel, q_in.device, cp_mode_override=cp_mode)
        if plan is not None:
            varlen_meta_f, has_varlen_f = build_local_varlen_meta(plan, self.chunk_size, q_in.device)
        else:
            varlen_meta_f, has_varlen_f = self._resolve_varlen(cu_batch, None, total_tokens, 0, 1, q_in.device)
        o_normed = self._run_core_single(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            spec_f, cfg_f, ev_f, varlen_meta_f, has_varlen_f,
            need_grad=need_grad, align_plan=plan,
        )
        return self._project_output_2d(o_normed.squeeze(0), grouped, need_grad=need_grad).view(bsz, seq_local, dim)

    def _dispatch_batched_state_passing(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        bsz: int,
        seq_local: int,
        eff_mode: str,
        grouped: bool,
        need_grad: bool,
        align_varlen: bool,
    ) -> torch.Tensor:
        """Build optional alignment plan and dispatch B>1 state-passing CP."""
        plan_sp = build_chunk_align_plan(
            None, seq_local, self.cp_rank, self.cp_size, self.chunk_size, q_in.device,
            align_varlen=(align_varlen or (seq_local % self.chunk_size) != 0),
        )
        seq_kernel = plan_sp.local_pad_len if plan_sp is not None else seq_local
        spec, cfg_tensor, ev_cap = self._get_schedule(seq_kernel, q_in.device, cp_mode_override=eff_mode)
        meta_sp, hv_sp = (
            build_local_varlen_meta(plan_sp, self.chunk_size, q_in.device)
            if plan_sp is not None else (self._dummy_varlen_meta, False)
        )
        return self._forward_batched_state_passing(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            spec, cfg_tensor, ev_cap, bsz, grouped, need_grad,
            varlen_meta=meta_sp, has_varlen=hv_sp, align_plan=plan_sp,
        )

    def _forward_batched(
        self,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
        cp_mode: str | None,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        ckpt_chunk_idx: int | None,
        need_grad: bool,
        align_varlen: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch fixed-length B>1 forward across CP=1, Ulysses, and state-passing CP."""
        bsz, seq_local, dim = hidden_states.shape
        if cu_seqlens is not None or cu_seqlens_cpu is not None:
            raise ValueError(f"Varlen cu_seqlens requires B=1 for 3D input, got shape {hidden_states.shape}")

        x = hidden_states.contiguous()
        is_stateful = (
            initial_state is not None or conv_state is not None
            or return_final_state or ckpt_chunk_idx is not None
        )
        if is_stateful:
            if seq_local % self.chunk_size != 0:
                raise ValueError(
                    f"Stateful B>1 requires S_local ({seq_local}) divisible by chunk_size ({self.chunk_size})"
                )
            return self._forward_batched_stateful(
                x, initial_state=initial_state, conv_state=conv_state,
                return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
            )

        total_tokens = bsz * seq_local
        x2d = x.view(total_tokens, dim)
        allow_grouped = not align_varlen
        if need_grad:
            q_in, k_in, v_in, fb_in, beta_in, g_in, grouped = self._project_inputs_train(
                x2d, allow_grouped=allow_grouped
            )
        else:
            grouped = allow_grouped and self.use_full_rank_gate and x2d.device.type == "npu" and total_tokens >= 512
            q_in, k_in, v_in, fb_in, beta_in, g_in = self.project_inputs(x2d, allow_grouped=allow_grouped)

        if self.cp_size == 1:
            return self._forward_batched_cp1(
                q_in, k_in, v_in, fb_in, beta_in, g_in,
                bsz, seq_local, dim, cp_mode, grouped, need_grad, align_varlen,
            )

        mode_id, eff_mode = self._resolve_effective_cp_mode(cp_mode, seq_local)
        if mode_id == CP_MODE_ULYSSES:
            o_normed = self._run_ulysses_core(
                q_in, k_in, v_in, fb_in, beta_in, g_in,
                seq_local, bsz, need_grad, None, None, align_varlen=align_varlen,
            )
            return self._project_output_2d(
                o_normed.reshape(total_tokens, self.num_heads * self.head_dim), grouped, need_grad=need_grad
            ).view(bsz, seq_local, dim)

        return self._dispatch_batched_state_passing(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            bsz, seq_local, eff_mode, grouped, need_grad, align_varlen,
        )

    def _run_core_single(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        fb_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        cfg_tensor: torch.Tensor,
        ev_cap: int,
        varlen_meta: torch.Tensor,
        has_varlen: bool,
        *,
        need_grad: bool,
        align_plan: ChunkAlignPlan | None = None,
    ) -> torch.Tensor:
        """Run one fused MegaKda core invocation (CP=1 or CP>1 state-passing) for train or infer."""
        pool = self._ensure_pool(q_in.device)
        bufs = pool.get(spec, ev_cap)
        if need_grad:
            return _MegaKdaCoreFunction.apply(
                q_in, k_in, v_in, fb_in, beta_in, g_in,
                self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
                self.A_log, self.dt_bias, self.o_norm_weight,
                self._dummy_x,
                self.f_a_proj.weight.detach(),
                self._gate_weight_a().detach(),
                self.o_proj.weight.detach(),
                pool, bufs, cfg_tensor, spec,
                self.gate_lower_bound, self.rms_norm_eps, self.scale,
                varlen_meta, has_varlen, align_plan, self.cp_group,
            )
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        fb_c = _ensure_zero_offset_contiguous(fb_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        if align_plan is not None:
            shifted = shift_boundary_fwd((q_c, k_c, v_c, fb_c, beta_c, g_c), align_plan, self.cp_group)
            q_c, k_c, v_c, fb_c, beta_c, g_c = scatter_pad_inputs(shifted, align_plan)
        o_pad = torch.empty((1, q_c.shape[0], spec.num_heads * spec.head_dim), device=q_c.device, dtype=q_c.dtype)
        bufs.prepare_stream(q_c.device)
        _invoke_kda_fwd_kernel(
            self._dummy_x, q_c, k_c, v_c, self.f_a_proj.weight, fb_c, beta_c,
            self._gate_weight_a(), g_c,
            _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.A_log),
            _ensure_zero_offset_contiguous(self.dt_bias),
            _ensure_zero_offset_contiguous(self.o_norm_weight),
            self.o_proj.weight,
            bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
            bufs.event_counters, bufs.diagnostic_buffer,
            _fresh_dummy_bwd_cache(q_c.device), o_pad, spec,
            lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
            save_for_bwd=False, varlen_meta=varlen_meta, has_varlen=has_varlen,
        )
        bufs.record_completion(q_c.device)
        if align_plan is not None:
            o_local = gather_unpad_output(o_pad.squeeze(0), align_plan)
            return unshift_output_fwd(o_local, align_plan, self.cp_group).unsqueeze(0)
        return o_pad

    def _forward_b1_stateless(
        self,
        x2d: torch.Tensor,
        *,
        was_3d: bool,
        cp_mode: str | None,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
        need_grad: bool,
        align_varlen: bool,
    ) -> torch.Tensor:
        """Run stateless B=1 forward across CP=1, Ulysses, and state-passing CP."""
        seq_local = x2d.shape[0]
        mode_id, eff_mode = self._resolve_effective_cp_mode(cp_mode, seq_local)
        allow_grouped = not align_varlen
        if need_grad:
            q_in, k_in, v_in, fb_in, beta_in, g_in, grouped = self._project_inputs_train(
                x2d, allow_grouped=allow_grouped
            )
        else:
            grouped = allow_grouped and self.use_full_rank_gate and x2d.device.type == "npu" and seq_local >= 512
            q_in, k_in, v_in, fb_in, beta_in, g_in = self.project_inputs(x2d, allow_grouped=allow_grouped)

        if mode_id == CP_MODE_ULYSSES and self.cp_size > 1:
            o_normed = self._run_ulysses_core(
                q_in, k_in, v_in, fb_in, beta_in, g_in,
                seq_local, 1, need_grad, cu_seqlens, cu_seqlens_cpu, align_varlen=align_varlen,
            )
            out_2d = self._project_output_2d(
                o_normed.reshape(seq_local, self.num_heads * self.head_dim), grouped, need_grad=need_grad,
            )
            return out_2d.unsqueeze(0) if was_3d else out_2d

        cu_tuple = _normalize_cu_seqlens(cu_seqlens, cu_seqlens_cpu, seq_local * self.cp_size)
        plan = build_chunk_align_plan(
            cu_tuple, seq_local, self.cp_rank, self.cp_size, self.chunk_size, x2d.device,
            align_varlen=align_varlen,
        )
        seq_kernel = plan.local_pad_len if plan is not None else seq_local
        spec, cfg_tensor, ev_cap = self._get_schedule(seq_kernel, x2d.device, cp_mode_override=eff_mode)
        if plan is not None:
            varlen_meta, has_varlen = build_local_varlen_meta(plan, self.chunk_size, x2d.device)
        else:
            varlen_meta, has_varlen = self._resolve_varlen(
                cu_seqlens, cu_seqlens_cpu, seq_local, spec.cp_rank, spec.cp_size, x2d.device,
            )
        o_normed = self._run_core_single(
            q_in, k_in, v_in, fb_in, beta_in, g_in,
            spec, cfg_tensor, ev_cap, varlen_meta, has_varlen,
            need_grad=need_grad, align_plan=plan,
        )
        out_2d = self._project_output_2d(o_normed.squeeze(0), grouped, need_grad=need_grad)
        return out_2d.unsqueeze(0) if was_3d else out_2d

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None = None,
        cp_mode: str | None = None,
        initial_state: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        ckpt_chunk_idx: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run whole-layer MegaKda forward (and register fused backward when grad is enabled).

        Args:
            hidden_states: BF16 NPU tensor of shape [S_local, D] or [B, S_local, D].
            cu_seqlens: Optional global cumulative sequence boundaries (B=1 only).
            cu_seqlens_cpu: Optional CPU mirror of cu_seqlens to avoid host sync.
            cp_mode: Optional per-call CP mode override.
            initial_state: Optional initial recurrent state (CP=1 inference only).
            conv_state: Optional initial rolling conv state (CP=1 inference only).
            return_final_state: Whether to return final recurrent & conv states (CP=1 inference only).
            ckpt_chunk_idx: Optional checkpoint chunk index for final state extraction.

        Returns:
            Output tensor matching hidden_states shape, or (output, final_h, final_conv).
        """
        self._validate_runtime_state(hidden_states, check_hidden=True)
        need_grad = self._needs_grad(hidden_states)
        align_varlen = self._resolve_align_flag()
        is_stateful = (
            initial_state is not None or conv_state is not None
            or return_final_state or ckpt_chunk_idx is not None
        )
        if need_grad and is_stateful:
            raise ValueError(
                "Stateful arguments (initial_state, conv_state, return_final_state, ckpt_chunk_idx) "
                "are only supported in inference mode (disable autograd or wrap in torch.no_grad())."
            )

        was_3d = hidden_states.dim() == 3
        if was_3d:
            bsz = hidden_states.shape[0]
            if bsz < 1:
                raise ValueError(f"Expected positive batch size B >= 1, got shape {hidden_states.shape}")
            if bsz > 1:
                return self._forward_batched(
                    hidden_states,
                    cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, cp_mode=cp_mode,
                    initial_state=initial_state, conv_state=conv_state,
                    return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
                    need_grad=need_grad, align_varlen=align_varlen,
                )
            x2d = hidden_states.squeeze(0).contiguous()
        elif hidden_states.dim() == 2:
            x2d = hidden_states.contiguous()
        else:
            raise ValueError(f"Expected 2D or 3D hidden_states, got {hidden_states.shape}")

        if is_stateful:
            return self._forward_b1_stateful(
                x2d, was_3d=was_3d, initial_state=initial_state, conv_state=conv_state,
                return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
                cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
            )

        return self._forward_b1_stateless(
            x2d, was_3d=was_3d, cp_mode=cp_mode,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
            need_grad=need_grad, align_varlen=align_varlen,
        )

    def release_resources(self) -> None:
        """Detach this module from shared NPU/SHMEM pools and clear local schedule caches."""
        if self._pool is not None:
            self._pool.release()
            self._pool = None
            self._pool_device = None
        if self._ulysses_cp1_pool is not None:
            self._ulysses_cp1_pool.release()
            self._ulysses_cp1_pool = None
            self._ulysses_cp1_device = None
        self._sched_cache.clear()

    def close(self) -> None:
        """Alias for release_resources matching the MultiCore module lifecycle contract."""
        self.release_resources()

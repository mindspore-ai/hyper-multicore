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
"""Fused MegaKda core PyTorch nn.Module with Forward & Backward (CP=1, Ulysses, AllGather, Prefix-Sum)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from functools import wraps
import math
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from hyper_multicore.modules._precision import preserve_fp32_parameters
from hyper_multicore.modules.mega_kda.align import (
    ChunkAlignPlan,
    build_chunk_align_plan,
    build_local_varlen_meta,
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
from hyper_multicore.modules.mega_kda.check import validate_init_args
from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    MegaKdaScheduleSpec,
    resolve_cp_mode,
    resolve_schedule_spec,
)
from hyper_multicore.modules.mega_kda.resources import (
    MegaKdaBuffers,
    MegaKdaResourcePool,
    normalize_device,
)
from hyper_multicore.modules.mega_kda.varlen import (
    _normalize_cu_seqlens,
    build_varlen_meta as build_varlen_meta,
    cached_varlen_meta,
    clear_varlen_meta_cache as clear_varlen_meta_cache,
)
from hyper_multicore.modules.mega_kda.workspace import _align_up, compute_bwd_cache_bytes
from hyper_multicore.torch.ops import mega_kda as mega_kda_op
from hyper_multicore.torch.ops import mega_kda_grad as mega_kda_grad_op

_SCHED_CACHE_MAX = 32


def _detect_num_cube_cores(device: torch.device) -> int:
    """Query the physical AI Cube core count for the given NPU device."""
    from hyper_multicore._device import device_core_limit  # pylint: disable=import-outside-toplevel

    return device_core_limit(device, "cube_core_num")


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


def _invoke_kda_fwd_kernel(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    g_c: torch.Tensor,
    beta_c: torch.Tensor,
    g_out_c: torch.Tensor,
    wcq_2d: torch.Tensor,
    wck_2d: torch.Tensor,
    wcv_2d: torch.Tensor,
    alog_c: torch.Tensor,
    dt_c: torch.Tensor,
    onorm_c: torch.Tensor,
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
    projection: tuple[torch.Tensor, ...] = (),
) -> None:
    """Dispatch the HyperMegaKda core ACLNN operator."""
    mega_kda_op(
        q_c, k_c, v_c,
        g_c, beta_c, g_out_c,
        wcq_2d, wck_2d, wcv_2d,
        alog_c, dt_c, onorm_c,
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
        has_lower_bound=(lower_bound is not None),
        lower_bound=(lower_bound if lower_bound is not None else 0.0),
        norm_eps=norm_eps,
        scale=scale,
        cp_mode=spec.cp_mode if cp_mode_override is None else cp_mode_override,
        save_for_bwd=save_for_bwd,
        varlen_meta=varlen_meta,
        has_varlen=has_varlen, projection=projection,
    )


def _backward_graph_retained() -> bool:
    """When PyTorch does not expose graph retention, keep the weak pin until ctx dies."""
    autograd = getattr(torch._C, "_autograd", None)
    keep_graph = getattr(autograd, "_get_current_graph_task_keep_graph", None)
    return keep_graph() if callable(keep_graph) else True


def _release_after_backward(backward):
    """A retained graph can run again. Dropped outputs disappear from the weak set."""
    @wraps(backward)
    def run(ctx, *args):
        try:
            result = backward(ctx, *args)
        except Exception:
            ctx.pool.release_graph(ctx)
            raise
        if not _backward_graph_retained():
            ctx.pool.release_graph(ctx)
        return result

    return run


def _align_gate_inputs(q, k, v, projection, plan, group):
    """Shift just Q/K/V and hidden. Gate outputs are already allocated at kernel length."""
    shifted = shift_boundary_fwd((q, k, v, projection[0]), plan, group)
    q, k, v, hidden = scatter_pad_inputs(shifted, plan)
    return q, k, v, (hidden, *projection[1:])


class _MegaKdaCoreFunction(torch.autograd.Function):  # pylint: disable=abstract-method
    """Differentiable fused core: (q/k/v/g/beta/g_out + conv/gate/norm weights) -> o_normed."""
    # pylint: disable=arguments-differ

    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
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
        *projection: torch.Tensor,
    ) -> torch.Tensor:
        """Launch HyperMegaKda forward with optional 1-Hop shift + scatter-pad and bwd cache."""
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_out_c = _ensure_zero_offset_contiguous(g_out)
        kernel_projection = projection
        if align_plan is not None and projection:
            q_c, k_c, v_c, kernel_projection = _align_gate_inputs(
                q_c, k_c, v_c, projection, align_plan, cp_group,
            )
        elif align_plan is not None:
            shifted = shift_boundary_fwd((q_c, k_c, v_c, g_c, beta_c, g_out_c), align_plan, cp_group)
            q_c, k_c, v_c, g_c, beta_c, g_out_c = scatter_pad_inputs(shifted, align_plan)
        seq_kernel = q_c.shape[-2]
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

        pool.begin_launch(bufs)
        try:
            launch_stream = bufs.prepare_training_stream(q_c.device)
            _invoke_kda_fwd_kernel(
                q_c, k_c, v_c, g_c, beta_c, g_out_c,
                wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c,
                bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                bufs.event_counters, bufs.diagnostic_buffer, bwd_cache, o_pad, spec,
                lower_bound=lower_bound, norm_eps=norm_eps, scale=scale,
                save_for_bwd=True, varlen_meta=varlen_c, has_varlen=has_varlen, projection=kernel_projection,
            )
            bufs.record_completion(launch_stream)
        finally:
            pool.end_launch(bufs)

        if align_plan is not None:
            o_local = gather_unpad_output(o_pad.squeeze(0), align_plan)
            o_normed = unshift_output_fwd(o_local, align_plan, cp_group).unsqueeze(0)
        else:
            o_normed = o_pad

        ctx.save_for_backward(
            q_c, k_c, v_c, g_c, beta_c, g_out_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, bwd_cache, varlen_c, *projection,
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
        pool.track_graph(ctx)
        return o_normed

    @staticmethod
    @torch.autograd.function.once_differentiable
    @_release_after_backward
    def backward(ctx: Any, d_o_normed: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Launch fused HyperMegaKdaGrad backward kernel with symmetric shift and scatter/gather."""
        (
            q_c, k_c, v_c, g_c, beta_c, g_out_c,
            wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, bwd_cache, varlen_meta, *projection,
        ) = ctx.saved_tensors
        spec: MegaKdaScheduleSpec = ctx.spec
        pool: MegaKdaResourcePool = ctx.pool
        bufs: MegaKdaBuffers = pool.get(spec)
        align_plan: ChunkAlignPlan | None = ctx.align_plan

        pool.begin_launch(bufs)
        try:
            d_o_c = _ensure_zero_offset_contiguous(d_o_normed)
            if align_plan is not None:
                d_o_s = shift_boundary_bwd(d_o_c.reshape(-1, spec.num_heads * spec.head_dim), align_plan, ctx.cp_group)
                d_o_kernel = scatter_pad_grad(d_o_s, align_plan).unsqueeze(0)
            else:
                d_o_kernel = d_o_c

            launch_stream = bufs.prepare_training_stream(q_c.device)
            (
                d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out,
                d_w_conv, d_a_log, d_dt_bias, d_o_norm_weight,
            ) = mega_kda_grad_op(
                d_o_kernel,
                q_c, k_c, v_c, g_c, beta_c, g_out_c,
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
            bufs.record_completion(launch_stream)

            if align_plan is not None:
                unpadded = gather_unpad_grads((d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out), align_plan)
                d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out = unshift_grads_bwd(
                    unpadded, align_plan, ctx.cp_group,
                )

            # The native gradient operator returns flat token matrices for both input ranks.
            grads = (d_q_in, d_k_in, d_v_in, d_g_in, d_beta_in, d_g_out)
            if q_c.dim() == 3:
                grads = tuple(t.unsqueeze(0) for t in grads)
            gate_grads = ()
            if projection:
                # The owner of the original rows must also own their weight gradients.
                from .gates import gate_backward
                gate_grads = gate_backward(projection, grads[3:])
                grads = (*grads[:3], None, None, None)
            conv_grads = d_w_conv.to(ctx.w_conv_dtype).unsqueeze(2).unbind(0)
            return (
                *grads,
                *conv_grads,
                d_a_log, d_dt_bias, d_o_norm_weight.to(ctx.o_norm_dtype),
                None, None, None, None, None, None, None, None, None, None, None, *gate_grads,
            )
        finally:
            pool.end_launch(bufs)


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
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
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
        g_c = _ensure_zero_offset_contiguous(g_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_out_c = _ensure_zero_offset_contiguous(g_out)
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

        pool.begin_launch(bufs)
        try:
            launch_stream = bufs.prepare_stream(q_c.device)
            for b_idx in range(bsz):
                s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
                q_b = _ensure_zero_offset_contiguous(q_c[s0:s1])
                k_b = _ensure_zero_offset_contiguous(k_c[s0:s1])
                v_b = _ensure_zero_offset_contiguous(v_c[s0:s1])
                g_b = _ensure_zero_offset_contiguous(g_c[s0:s1])
                beta_b = _ensure_zero_offset_contiguous(beta_c[s0:s1])
                go_b = _ensure_zero_offset_contiguous(g_out_c[s0:s1])
                if align_plan is not None:
                    shifted = shift_boundary_fwd((q_b, k_b, v_b, g_b, beta_b, go_b), align_plan, cp_group)
                    q_b, k_b, v_b, g_b, beta_b, go_b = scatter_pad_inputs(shifted, align_plan)
                    saved_aligned.extend((q_b, k_b, v_b, g_b, beta_b, go_b))
                bwd_cache = torch.empty((cache_bytes,), dtype=torch.uint8, device=q_c.device)
                o_b = torch.empty((1, seq_kernel, num_heads * head_dim), device=q_c.device, dtype=q_c.dtype)
                _invoke_kda_fwd_kernel(
                    q_b, k_b, v_b, g_b, beta_b, go_b,
                    wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c,
                    bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                    bufs.event_counters, bufs.diagnostic_buffer, bwd_cache, o_b, spec,
                    lower_bound=lower_bound, norm_eps=norm_eps, scale=scale,
                    save_for_bwd=True, varlen_meta=varlen_meta, has_varlen=has_varlen,
                )
                o_normed_all[b_idx].copy_(_finalize_sample_output(o_b, align_plan, cp_group))
                bwd_caches.append(bwd_cache)
            bufs.record_completion(launch_stream)
        finally:
            pool.end_launch(bufs)

        # With padding, the six per-sample tensors already contain every value
        # needed for backward. Do not retain the original batch storage as well.
        inputs = (q_c, k_c, v_c, g_c, beta_c, g_out_c) if align_plan is None else (None,) * 6
        ctx.save_for_backward(
            *inputs, wcq_2d, wck_2d, wcv_2d, alog_c, dt_c, onorm_c, varlen_meta,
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
        pool.track_graph(ctx)
        return o_normed_all

    @staticmethod
    @torch.autograd.function.once_differentiable
    @_release_after_backward
    def backward(ctx: Any, d_o_normed_all: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Run lockstep per-batch state-passing backward kernels and accumulate parameter grads."""
        saved = ctx.saved_tensors
        (
            q_c, k_c, v_c, g_c, beta_c, g_out_c,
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

        pool.begin_launch(bufs)
        try:
            d_o_c = _ensure_zero_offset_contiguous(d_o_normed_all)
            if align_plan is None:
                d_q_all, d_k_all, d_v_all = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
                d_g_all = torch.empty_like(g_c)
                d_beta_all = torch.empty_like(beta_c)
                d_g_out_all = torch.empty_like(g_out_c)
            else:
                d_q_all, d_k_all, d_v_all, d_g_all, d_beta_all, d_g_out_all = (
                    sample.new_empty((bsz * seq_orig, sample.size(-1))) for sample in saved_aligned[:6]
                )
            acc: list[torch.Tensor] | None = None

            launch_stream = bufs.prepare_stream(d_o_c.device)
            for b_idx in range(bsz):
                s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
                if align_plan is not None:
                    q_b, k_b, v_b, g_b, beta_b, go_b = saved_aligned[b_idx * 6 : (b_idx + 1) * 6]
                    d_o_s = shift_boundary_bwd(
                        _ensure_zero_offset_contiguous(d_o_c[b_idx]), align_plan, ctx.cp_group
                    )
                    d_o_b = _ensure_zero_offset_contiguous(scatter_pad_grad(d_o_s, align_plan)).unsqueeze(0)
                else:
                    q_b = _ensure_zero_offset_contiguous(q_c[s0:s1])
                    k_b = _ensure_zero_offset_contiguous(k_c[s0:s1])
                    v_b = _ensure_zero_offset_contiguous(v_c[s0:s1])
                    g_b = _ensure_zero_offset_contiguous(g_c[s0:s1])
                    beta_b = _ensure_zero_offset_contiguous(beta_c[s0:s1])
                    go_b = _ensure_zero_offset_contiguous(g_out_c[s0:s1])
                    d_o_b = _ensure_zero_offset_contiguous(d_o_c[b_idx : b_idx + 1])

                grads = mega_kda_grad_op(
                    d_o_b, q_b, k_b, v_b, g_b, beta_b, go_b,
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
            bufs.record_completion(launch_stream)

            assert acc is not None
            d_w_conv_t = acc[0].to(ctx.w_conv_dtype)
            return (
                d_q_all, d_k_all, d_v_all, d_g_all, d_beta_all, d_g_out_all,
                d_w_conv_t[0].unsqueeze(1), d_w_conv_t[1].unsqueeze(1), d_w_conv_t[2].unsqueeze(1),
                acc[1], acc[2], acc[3].to(ctx.o_norm_dtype),
                None, None, None, None, None, None, None, None, None, None, None, None,
            )
        finally:
            pool.end_launch(bufs)


class MegaKda(nn.Module):
    """Fused Kimi Delta Attention (KDA) core megakernel module with Forward & Backward.

    Fuses ShortConv1d + SiLU + Q/K L2Norm + decay gate + chunk-64 WY linear attention recurrence +
    SHMEM/Ulysses context parallelism + Gated RMSNorm into a single persistent AscendC megakernel.
    Outer linear projections (q/k/v/f_a/f_b/b/g/o_proj) are owned and executed by the caller.

    Supports:
    - CP=1 (single NPU, 3-phase L2-resident fused forward & backward, B>=1 and varlen)
    - CP>1 with cp_mode in {"auto", "ulysses", "allgather", "prefix_sum"}
    - Both safe lower-bounded decay gate (lower_bound=-5.0) and standard softplus gate (lower_bound=None)
    """

    def __init__(
        self,
        num_heads: int = 16,
        head_dim: int = 128,
        chunk_size: int = 64,
        conv_size: int = 4,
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
        """Initialize MegaKda core weights without triggering NPU runtime initialization on CPU.

        Args:
            num_heads: Total number of attention heads (must be positive and even).
            head_dim: Head dimension (must be 128).
            chunk_size: Recurrence chunk length (must be 64).
            conv_size: Short causal convolution kernel width (must be 4).
            gate_lower_bound: Optional lower bound for the decay gate (default -5.0).
            rms_norm_eps: Epsilon for gated RMSNorm.
            cp_size: Context-parallel world size.
            cp_rank: Rank index within cp_group.
            cp_group: Optional torch.distributed process group for CP>1.
            cp_mode: CP communication mode ('auto', 'ulysses', 'allgather', or 'prefix_sum').
            dtype: Activation and conv/norm weight dtype (must be torch.bfloat16).
            device: Initial device for parameters (None stays on CPU).
            share_pool: Share one process-wide SHMEM buffer pool per ``(device, cp_group)``
                assuming sequential single-stream layer execution (default True). Set False
                if different layers run concurrently on separate NPU streams.
        """
        super().__init__()
        validate_init_args(
            num_heads, head_dim, chunk_size, conv_size,
            cp_size, cp_rank, dtype, gate_lower_bound, rms_norm_eps,
        )
        self._validate_cp_group(cp_size, cp_rank, cp_group, require_initialized=False)
        resolve_cp_mode(cp_mode, cp_size=cp_size, num_heads=num_heads, seq_local=chunk_size)

        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.proj_dim = self.num_heads * self.head_dim
        self.chunk_size = int(chunk_size)
        self.conv_size = int(conv_size)
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = float(rms_norm_eps)
        self.cp_size = int(cp_size)
        self.cp_rank = int(cp_rank)
        self.cp_group = cp_group
        self.cp_mode = str(cp_mode)
        self.share_pool = bool(share_pool)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        kw = {"dtype": dtype, "device": device}
        self.q_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, 1, self.conv_size), **kw))
        self.k_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, 1, self.conv_size), **kw))
        self.v_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, 1, self.conv_size), **kw))
        self.A_log = nn.Parameter(  # pylint: disable=invalid-name
            torch.zeros((self.num_heads,), dtype=torch.float32, device=device)
        )
        self.dt_bias = nn.Parameter(torch.zeros((self.proj_dim,), dtype=torch.float32, device=device))
        self.o_norm_weight = nn.Parameter(torch.ones((self.head_dim,), **kw))

        self._register_runtime_buffers(device=device)

        self._pool: MegaKdaResourcePool | None = None
        self._pool_device: torch.device | None = None
        self._ulysses_cp1_pool: MegaKdaResourcePool | None = None
        self._ulysses_cp1_device: torch.device | None = None
        self._prefix_checked = False
        self._sched_cache: OrderedDict[tuple[int, str, int, int, str], MegaKdaScheduleSpec] = OrderedDict()
        self.reset_parameters()

    @torch.inference_mode(False)
    def _register_runtime_buffers(self, *, device: torch.device | str | None) -> None:
        """Register non-persistent runtime placeholder buffers for kernel launch."""
        self.register_buffer(
            "_dummy_varlen_meta", torch.zeros((16,), dtype=torch.int32, device=device), persistent=False,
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
        new_device = normalize_device(self.q_conv1d_weight.device)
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

    def _validate_input_tensors(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
    ) -> torch.device:
        """Validate NPU device, arch22, BF16 dtypes, and matching 2D/3D shapes for all 6 inputs."""
        if q.device.type != "npu":
            raise TypeError(f"MegaKda requires NPU inputs, got device={q.device}")
        _require_arch22(q.device)
        in_dev = normalize_device(q.device)
        if q.dim() not in (2, 3):
            raise ValueError(f"Expected 2D or 3D inputs, got q shape {tuple(q.shape)}")
        lead_shape = q.shape[:-1]
        expected_last = (
            ("q", q, self.proj_dim),
            ("k", k, self.proj_dim),
            ("v", v, self.proj_dim),
            ("g", g, self.proj_dim),
            ("beta", beta, self.num_heads),
            ("g_out", g_out, self.proj_dim),
        )
        for name, tensor, last_dim in expected_last:
            if tensor.device != in_dev:
                raise RuntimeError(f"MegaKda input {name} device {tensor.device} does not match {in_dev}")
            if tensor.dtype != torch.bfloat16:
                raise TypeError(f"MegaKda requires bfloat16 {name}, got dtype={tensor.dtype}")
            if tensor.shape[:-1] != lead_shape or tensor.shape[-1] != last_dim:
                raise ValueError(
                    f"Expected {name} shape {(*lead_shape, last_dim)}, got {tuple(tensor.shape)}"
                )
        return in_dev

    def _validate_runtime_state(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
    ) -> None:
        """Validate inputs, core parameters, FP32 controls, and CP group."""
        in_dev = self._validate_input_tensors(q, k, v, g, beta, g_out)
        self._validate_core_parameters(in_dev)

    def _validate_core_parameters(self, in_dev: torch.device) -> None:
        """Validate the core parameters and the process group for either producer."""
        if self.A_log.dtype != torch.float32 or self.dt_bias.dtype != torch.float32:
            raise TypeError(
                f"MegaKda requires FP32 A_log and dt_bias, got {self.A_log.dtype} and {self.dt_bias.dtype}"
            )
        for param in (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight, self.o_norm_weight):
            if param.dtype != torch.bfloat16:
                raise TypeError(f"MegaKda conv/norm parameters must be bfloat16, got {param.dtype}")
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
        *,
        gates: bool = False,
        packed: bool = False,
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
                num_heads=n_h,
                head_dim=self.head_dim,
                cp_size=cp_s,
                cp_rank=cp_r,
                cp_mode=mode_str,
                chunk_size=self.chunk_size,
                num_cube_cores=num_cube_cores,
            )
            self._sched_cache[key] = spec
            if len(self._sched_cache) > _SCHED_CACHE_MAX:
                self._sched_cache.popitem(last=False)
        from .plan import check_prefix_group, forward_schedule
        if spec.cp_size > 2 and spec.cp_mode == CP_MODE_PREFIX_SUM and not self._prefix_checked:
            check_prefix_group(self.cp_group, device)
            self._prefix_checked = True
        return spec, forward_schedule(device, spec, gates=gates, packed=packed), 256

    def _resolve_effective_cp_mode(self, cp_mode: str | None, seq_local: int) -> tuple[int, str]:
        """Resolve CP mode ID statically and identically across all ranks in cp_group."""
        mode_str = cp_mode if cp_mode is not None else self.cp_mode
        mode_id = resolve_cp_mode(
            mode_str, cp_size=self.cp_size, num_heads=self.num_heads, seq_local=seq_local,
        )
        # Keep each head's full recurrence in Decode order, even with a per-call mode override.
        if self.cp_size > 1 and mode_id == CP_MODE_ULYSSES:
            return CP_MODE_ULYSSES, "ulysses"
        if self.cp_size > 1 and seq_local < self.chunk_size:
            can_ulysses = self.num_heads % self.cp_size == 0 and (self.num_heads // self.cp_size) % 2 == 0
            if can_ulysses:
                return CP_MODE_ULYSSES, "ulysses"
            raise ValueError(
                f"CP={self.cp_size} state-passing requires seq_local >= {self.chunk_size} "
                f"(got {seq_local}), and num_heads={self.num_heads} cannot fall back to ulysses"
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
        meta = cached_varlen_meta(cu_tuple, seq_local, cp_rank, cp_size, self.chunk_size, normalize_device(device))
        return meta, True

    def _needs_grad(self, *inputs: torch.Tensor) -> bool:
        """Return whether autograd must be recorded for any input or core parameter."""
        if not torch.is_grad_enabled():
            return False
        tracked = (
            *inputs,
            self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
            self.A_log, self.dt_bias, self.o_norm_weight,
        )
        return any(t.requires_grad for t in tracked)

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
        if conv_state is not None and tuple(conv_state.shape) != (3, 3, self.proj_dim):
            raise ValueError(
                f"Expected conv_state shape {(3, 3, self.proj_dim)}, got {tuple(conv_state.shape)}"
            )
        h_bytes = num_heads * head_dim * head_dim * 4
        halo_off = _align_up(h_bytes)
        conv_bytes = 3 * 3 * self.proj_dim * 2
        if initial_state is not None or conv_state is not None:
            recv_buf = torch.empty((halo_off + _align_up(conv_bytes),), dtype=torch.uint8, device=device)
            if initial_state is not None:
                recv_buf[:h_bytes].view(torch.float32).view(num_heads, head_dim, head_dim).copy_(
                    initial_state.to(dtype=torch.float32, device=device)
                )
            if conv_state is not None:
                recv_buf[halo_off : halo_off + conv_bytes].view(torch.bfloat16).view(
                    3, 3, self.proj_dim
                ).copy_(conv_state.to(dtype=torch.bfloat16, device=device))
        else:
            recv_buf = bufs.comm_recv_buf
        send_buf = (
            torch.empty((_align_up(h_bytes),), dtype=torch.uint8, device=device)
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
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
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
        g_c = _ensure_zero_offset_contiguous(g_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_out_c = _ensure_zero_offset_contiguous(g_out)
        o_normed = torch.empty((1, seq_local, self.proj_dim), device=device, dtype=q_c.dtype)

        launch_stream = bufs.prepare_stream(device)
        _invoke_kda_fwd_kernel(
            q_c, k_c, v_c, g_c, beta_c, g_out_c,
            _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.A_log),
            _ensure_zero_offset_contiguous(self.dt_bias),
            _ensure_zero_offset_contiguous(self.o_norm_weight),
            send_buf, recv_buf, cfg_tensor, bufs.event_counters, bufs.diagnostic_buffer,
            _fresh_dummy_bwd_cache(device), o_normed, spec,
            lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
            save_for_bwd=False, varlen_meta=varlen_meta, has_varlen=has_varlen,
            cp_size_override=1,
            cp_rank_override=(ckpt_idx if state_flags != 0 else 0),
            cp_mode_override=cp_mode_val,
        )
        bufs.record_completion(launch_stream)

        if not return_final_state:
            return o_normed, None, None
        final_h, final_conv = self._extract_final_state(send_buf, h_bytes, q_c, k_c, v_c, ckpt_idx, cu_tuple)
        return o_normed, final_h, final_conv

    def _run_ulysses_core(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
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

        q_u = _UlyssesAllToAll.apply(q_in.view(batch_size, seq_local, self.proj_dim), self.cp_group, 2, 1)
        k_u = _UlyssesAllToAll.apply(k_in.view(batch_size, seq_local, self.proj_dim), self.cp_group, 2, 1)
        v_u = _UlyssesAllToAll.apply(v_in.view(batch_size, seq_local, self.proj_dim), self.cp_group, 2, 1)
        g_u = _UlyssesAllToAll.apply(g_in.view(batch_size, seq_local, self.proj_dim), self.cp_group, 2, 1)
        b_u = _UlyssesAllToAll.apply(beta_in.view(batch_size, seq_local, self.num_heads), self.cp_group, 2, 1)
        go_u = _UlyssesAllToAll.apply(g_out.view(batch_size, seq_local, self.proj_dim), self.cp_group, 2, 1)

        q_u = q_u.reshape(total_full, h_local * d).contiguous()
        k_u = k_u.reshape(total_full, h_local * d).contiguous()
        v_u = v_u.reshape(total_full, h_local * d).contiguous()
        g_u = g_u.reshape(total_full, h_local * d).contiguous()
        b_u = b_u.reshape(total_full, h_local).contiguous()
        go_u = go_u.reshape(total_full, h_local * d).contiguous()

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
                q_u, k_u, v_u, g_u, b_u, go_u,
                self.q_conv1d_weight[d0:d1],
                self.k_conv1d_weight[d0:d1],
                self.v_conv1d_weight[d0:d1],
                self.A_log[h0 : h0 + h_local],
                self.dt_bias[d0:d1],
                self.o_norm_weight,
                pool_u, bufs_u, cfg_u, spec_u,
                self.gate_lower_bound, self.rms_norm_eps, self.scale,
                varlen_meta_u, has_varlen_u, plan_u, None,
            )
        else:
            if plan_u is not None:
                q_u, k_u, v_u, g_u, b_u, go_u = scatter_pad_inputs((q_u, k_u, v_u, g_u, b_u, go_u), plan_u)
            o_pad_u = torch.empty((1, seq_kernel, h_local * d), device=device, dtype=q_u.dtype)
            launch_stream = bufs_u.prepare_stream(device)
            _invoke_kda_fwd_kernel(
                q_u, k_u, v_u, g_u, b_u, go_u,
                _ensure_zero_offset_contiguous(self.q_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.k_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.v_conv1d_weight[d0:d1].squeeze(1)),
                _ensure_zero_offset_contiguous(self.A_log[h0 : h0 + h_local]),
                _ensure_zero_offset_contiguous(self.dt_bias[d0:d1]),
                _ensure_zero_offset_contiguous(self.o_norm_weight),
                bufs_u.comm_send_buf, bufs_u.comm_recv_buf, cfg_u,
                bufs_u.event_counters, bufs_u.diagnostic_buffer,
                _fresh_dummy_bwd_cache(device), o_pad_u, spec_u,
                lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
                save_for_bwd=False, varlen_meta=varlen_meta_u, has_varlen=has_varlen_u,
                cp_size_override=1, cp_rank_override=0,
            )
            bufs_u.record_completion(launch_stream)
            o_norm_u = (
                gather_unpad_output(o_pad_u.squeeze(0), plan_u).unsqueeze(0)
                if plan_u is not None else o_pad_u
            )

        return _UlyssesAllToAll.apply(o_norm_u.view(batch_size, seq_full, h_local, d), self.cp_group, 1, 2)

    def _forward_b1_stateful(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor,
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
        o_normed, final_h, final_conv = self._run_cp1_stateful_core(
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            initial_state=initial_state, conv_state=conv_state,
            return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        )
        out_ret = o_normed if was_3d else o_normed.squeeze(0)
        if return_final_state:
            return out_ret, final_h, final_conv
        return out_ret

    def _forward_batched_stateful(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        ckpt_chunk_idx: int | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CP=1 stateful inference for fixed-length B>1 batches."""
        bsz = q.shape[0]
        num_heads, head_dim = self.num_heads, self.head_dim
        if self.cp_size != 1:
            raise ValueError("Stateful initial_state/conv_state/return_final_state currently requires cp_size=1")
        if initial_state is not None and tuple(initial_state.shape) != (bsz, num_heads, head_dim, head_dim):
            raise ValueError(
                f"Expected initial_state shape {(bsz, num_heads, head_dim, head_dim)} for B={bsz}, "
                f"got {tuple(initial_state.shape)}"
            )
        if conv_state is not None and tuple(conv_state.shape) != (bsz, 3, 3, self.proj_dim):
            raise ValueError(
                f"Expected conv_state shape {(bsz, 3, 3, self.proj_dim)} for B={bsz}, "
                f"got {tuple(conv_state.shape)}"
            )
        o_list, h_list, c_list = [], [], []
        for b_idx in range(bsz):
            o_b, h_b, c_b = self._run_cp1_stateful_core(
                _ensure_zero_offset_contiguous(q[b_idx]),
                _ensure_zero_offset_contiguous(k[b_idx]),
                _ensure_zero_offset_contiguous(v[b_idx]),
                _ensure_zero_offset_contiguous(g[b_idx]),
                _ensure_zero_offset_contiguous(beta[b_idx]),
                _ensure_zero_offset_contiguous(g_out[b_idx]),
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
        out_3d = torch.stack(o_list, dim=0)
        if return_final_state:
            return out_3d, torch.stack(h_list, dim=0), torch.stack(c_list, dim=0)
        return out_3d

    def _forward_batched_state_passing(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        cfg_tensor: torch.Tensor,
        ev_cap: int,
        batch_size: int,
        need_grad: bool,
        *,
        varlen_meta: torch.Tensor | None = None,
        has_varlen: bool = False,
        align_plan: ChunkAlignPlan | None = None,
        allow_external_share: bool = True,
    ) -> torch.Tensor:
        """Run deterministic lockstep B>1 state-passing CP (AllGather / PrefixSum)."""
        seq_orig = align_plan.seq_local_orig if align_plan is not None else spec.seq_local
        seq_kernel = spec.seq_local
        meta = varlen_meta if varlen_meta is not None else self._dummy_varlen_meta
        pool = self._ensure_pool(q_in.device)
        bufs = pool.get(spec, ev_cap, allow_external_share=allow_external_share)
        if need_grad:
            return _MegaKdaBatchedStatePassingCoreFunction.apply(
                q_in, k_in, v_in, g_in, beta_in, g_out,
                self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
                self.A_log, self.dt_bias, self.o_norm_weight,
                pool, bufs, cfg_tensor, spec, batch_size,
                self.gate_lower_bound, self.rms_norm_eps, self.scale, meta,
                has_varlen, align_plan, self.cp_group,
            )

        wcq = _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1))
        wck = _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1))
        wcv = _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1))
        a_log_c = _ensure_zero_offset_contiguous(self.A_log)
        dt_bias = _ensure_zero_offset_contiguous(self.dt_bias)
        o_norm_c = _ensure_zero_offset_contiguous(self.o_norm_weight)
        o_normed_all = torch.empty((batch_size, seq_orig, self.proj_dim), device=q_in.device, dtype=q_in.dtype)
        launch_stream = bufs.prepare_stream(q_in.device)
        for b_idx in range(batch_size):
            s0, s1 = b_idx * seq_orig, (b_idx + 1) * seq_orig
            q_b = _ensure_zero_offset_contiguous(q_in[s0:s1])
            k_b = _ensure_zero_offset_contiguous(k_in[s0:s1])
            v_b = _ensure_zero_offset_contiguous(v_in[s0:s1])
            g_b = _ensure_zero_offset_contiguous(g_in[s0:s1])
            beta_b = _ensure_zero_offset_contiguous(beta_in[s0:s1])
            go_b = _ensure_zero_offset_contiguous(g_out[s0:s1])
            if align_plan is not None:
                shifted = shift_boundary_fwd((q_b, k_b, v_b, g_b, beta_b, go_b), align_plan, self.cp_group)
                q_b, k_b, v_b, g_b, beta_b, go_b = scatter_pad_inputs(shifted, align_plan)
            o_b = torch.empty((1, seq_kernel, self.proj_dim), device=q_in.device, dtype=q_in.dtype)
            _invoke_kda_fwd_kernel(
                q_b, k_b, v_b, g_b, beta_b, go_b,
                wcq, wck, wcv, a_log_c, dt_bias, o_norm_c,
                bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
                bufs.event_counters, bufs.diagnostic_buffer,
                _fresh_dummy_bwd_cache(q_in.device), o_b, spec,
                lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
                save_for_bwd=False, varlen_meta=meta, has_varlen=has_varlen,
            )
            o_normed_all[b_idx].copy_(_finalize_sample_output(o_b, align_plan, self.cp_group))
        bufs.record_completion(launch_stream)
        return o_normed_all

    def _forward_batched_cp1(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        bsz: int,
        seq_local: int,
        cp_mode: str | None,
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
            q_in, k_in, v_in, g_in, beta_in, g_out,
            spec_f, cfg_f, ev_f, varlen_meta_f, has_varlen_f,
            need_grad=need_grad, align_plan=plan,
        )
        return o_normed.view(bsz, seq_local, self.proj_dim)

    def _dispatch_batched_state_passing(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        bsz: int,
        seq_local: int,
        eff_mode: str,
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
            q_in, k_in, v_in, g_in, beta_in, g_out,
            spec, cfg_tensor, ev_cap, bsz, need_grad,
            varlen_meta=meta_sp, has_varlen=hv_sp, align_plan=plan_sp,
            allow_external_share=(eff_mode != "auto"),
        )

    def _forward_batched(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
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
        bsz, seq_local, _ = q.shape
        if cu_seqlens is not None or cu_seqlens_cpu is not None:
            raise ValueError(f"Varlen cu_seqlens requires B=1 for 3D input, got shape {tuple(q.shape)}")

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
                q, k, v, g, beta, g_out,
                initial_state=initial_state, conv_state=conv_state,
                return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
            )

        total_tokens = bsz * seq_local
        q_in = q.contiguous().view(total_tokens, self.proj_dim)
        k_in = k.contiguous().view(total_tokens, self.proj_dim)
        v_in = v.contiguous().view(total_tokens, self.proj_dim)
        g_in = g.contiguous().view(total_tokens, self.proj_dim)
        beta_in = beta.contiguous().view(total_tokens, self.num_heads)
        g_out_in = g_out.contiguous().view(total_tokens, self.proj_dim)

        if self.cp_size == 1:
            return self._forward_batched_cp1(
                q_in, k_in, v_in, g_in, beta_in, g_out_in,
                bsz, seq_local, cp_mode, need_grad, align_varlen,
            )

        mode_id, eff_mode = self._resolve_effective_cp_mode(cp_mode, seq_local)
        if mode_id == CP_MODE_ULYSSES:
            o_normed = self._run_ulysses_core(
                q_in, k_in, v_in, g_in, beta_in, g_out_in,
                seq_local, bsz, need_grad, None, None, align_varlen=align_varlen,
            )
            return o_normed.reshape(bsz, seq_local, self.proj_dim)

        return self._dispatch_batched_state_passing(
            q_in, k_in, v_in, g_in, beta_in, g_out_in,
            bsz, seq_local, eff_mode, need_grad, align_varlen,
        )

    def _run_core_single(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        g_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_out: torch.Tensor,
        spec: MegaKdaScheduleSpec,
        cfg_tensor: torch.Tensor,
        ev_cap: int,
        varlen_meta: torch.Tensor,
        has_varlen: bool,
        *,
        need_grad: bool,
        align_plan: ChunkAlignPlan | None = None,
        allow_external_share: bool = True,
        projection: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Run one fused MegaKda core invocation (CP=1 or CP>1 state-passing) for train or infer."""
        pool = self._ensure_pool(q_in.device)
        bufs = pool.get(spec, ev_cap, allow_external_share=allow_external_share)
        if need_grad:
            return _MegaKdaCoreFunction.apply(
                q_in, k_in, v_in, g_in, beta_in, g_out,
                self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
                self.A_log, self.dt_bias, self.o_norm_weight,
                pool, bufs, cfg_tensor, spec,
                self.gate_lower_bound, self.rms_norm_eps, self.scale,
                varlen_meta, has_varlen, align_plan, self.cp_group, *projection,
            )
        q_c = _ensure_zero_offset_contiguous(q_in)
        k_c = _ensure_zero_offset_contiguous(k_in)
        v_c = _ensure_zero_offset_contiguous(v_in)
        g_c = _ensure_zero_offset_contiguous(g_in)
        beta_c = _ensure_zero_offset_contiguous(beta_in)
        g_out_c = _ensure_zero_offset_contiguous(g_out)
        kernel_projection = projection
        if align_plan is not None and projection:
            q_c, k_c, v_c, kernel_projection = _align_gate_inputs(
                q_c, k_c, v_c, projection, align_plan, self.cp_group,
            )
        elif align_plan is not None:
            shifted = shift_boundary_fwd((q_c, k_c, v_c, g_c, beta_c, g_out_c), align_plan, self.cp_group)
            q_c, k_c, v_c, g_c, beta_c, g_out_c = scatter_pad_inputs(shifted, align_plan)
        o_pad = torch.empty((1, q_c.shape[0], self.proj_dim), device=q_c.device, dtype=q_c.dtype)
        launch_stream = bufs.prepare_stream(q_c.device)
        _invoke_kda_fwd_kernel(
            q_c, k_c, v_c, g_c, beta_c, g_out_c,
            _ensure_zero_offset_contiguous(self.q_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.k_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.v_conv1d_weight.squeeze(1)),
            _ensure_zero_offset_contiguous(self.A_log),
            _ensure_zero_offset_contiguous(self.dt_bias),
            _ensure_zero_offset_contiguous(self.o_norm_weight),
            bufs.comm_send_buf, bufs.comm_recv_buf, cfg_tensor,
            bufs.event_counters, bufs.diagnostic_buffer,
            _fresh_dummy_bwd_cache(q_c.device), o_pad, spec,
            lower_bound=self.gate_lower_bound, norm_eps=self.rms_norm_eps, scale=self.scale,
            save_for_bwd=False, varlen_meta=varlen_meta, has_varlen=has_varlen, projection=kernel_projection,
        )
        bufs.record_completion(launch_stream)
        if align_plan is not None:
            o_local = gather_unpad_output(o_pad.squeeze(0), align_plan)
            return unshift_output_fwd(o_local, align_plan, self.cp_group).unsqueeze(0)
        return o_pad

    def forward_with_gates(
        self, q, k, v, hidden, wfa, wfb, wbeta, wg, *, cu_seqlens=None, cu_seqlens_cpu=None,
    ):
        """Run a single local pack with external Q/K/V and bias-free gate projections.

        Q/K/V and hidden use [S,C] or [1,S,C]. Boundaries follow forward().
        The caller retains its own output projection and the Q/K/V autograd graph.
        """
        from .gates import check_gate_inputs
        check_gate_inputs(q, k, v, hidden, wfa, wfb, wbeta, wg, self.num_heads, self.head_dim)
        if q.device.type != "npu":
            raise TypeError("Gate overlap requires NPU inputs")
        _require_arch22(q.device)
        self._validate_core_parameters(q.device)
        projection = tuple(_ensure_zero_offset_contiguous(t) for t in (hidden.view(-1, 4096), wfa, wfb, wbeta, wg))
        return self._forward_b1_stateless(
            q.view(-1, self.proj_dim), k.view(-1, self.proj_dim), v.view(-1, self.proj_dim),
            None, None, None, was_3d=q.ndim == 3, cp_mode=None, cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu, need_grad=self._needs_grad(q, k, v, *projection),
            align_varlen=resolve_align_varlen_flag(), projection=projection,
        )

    def _forward_b1_stateless(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor | None,
        beta2d: torch.Tensor | None,
        g_out2d: torch.Tensor | None,
        *,
        was_3d: bool,
        cp_mode: str | None,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None,
        need_grad: bool,
        align_varlen: bool,
        projection: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Run stateless B=1 forward across CP=1, Ulysses, and state-passing CP."""
        seq_local = q2d.shape[0]
        mode_id, eff_mode = self._resolve_effective_cp_mode(cp_mode, seq_local)

        if projection and self.cp_size > 1 and mode_id != CP_MODE_PREFIX_SUM:
            raise ValueError("Gate overlap requires PrefixSum for CP > 1")
        if mode_id == CP_MODE_ULYSSES and self.cp_size > 1:
            o_normed = self._run_ulysses_core(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                seq_local, 1, need_grad, cu_seqlens, cu_seqlens_cpu, align_varlen=align_varlen,
            )
            out_2d = o_normed.reshape(seq_local, self.proj_dim)
            return out_2d.unsqueeze(0) if was_3d else out_2d

        cu_tuple = _normalize_cu_seqlens(cu_seqlens, cu_seqlens_cpu, seq_local * self.cp_size)
        plan = build_chunk_align_plan(
            cu_tuple, seq_local, self.cp_rank, self.cp_size, self.chunk_size, q2d.device,
            align_varlen=align_varlen,
        )
        seq_kernel = plan.local_pad_len if plan is not None else seq_local
        if plan is not None:
            varlen_meta, has_varlen = build_local_varlen_meta(plan, self.chunk_size, q2d.device)
        else:
            varlen_meta, has_varlen = self._resolve_varlen(
                cu_seqlens, cu_seqlens_cpu, seq_local, self.cp_rank, self.cp_size, q2d.device,
            )
        spec, cfg_tensor, ev_cap = self._get_schedule(
            seq_kernel, q2d.device, cp_mode_override=eff_mode, gates=bool(projection), packed=has_varlen,
        )
        if projection:
            g2d = q2d.new_empty((seq_kernel, self.proj_dim))
            beta2d = q2d.new_empty((seq_kernel, self.num_heads))
            g_out2d = q2d.new_empty((seq_kernel, self.proj_dim))
        o_normed = self._run_core_single(
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            spec, cfg_tensor, ev_cap, varlen_meta, has_varlen,
            need_grad=need_grad, align_plan=plan,
            allow_external_share=(eff_mode != "auto"), projection=projection,
        )
        return o_normed if was_3d else o_normed.squeeze(0)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None = None,
        cp_mode: str | None = None,
        initial_state: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        ckpt_chunk_idx: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run fused MegaKda core forward (and register fused backward when grad is enabled).

        Args:
            q: Pre-projected BF16 queries [S_local, H*d] or [B, S_local, H*d].
            k: Pre-projected BF16 keys [S_local, H*d] or [B, S_local, H*d].
            v: Pre-projected BF16 values [S_local, H*d] or [B, S_local, H*d].
            g: Pre-projected BF16 decay gate logits [S_local, H*d] or [B, S_local, H*d].
            beta: Pre-projected BF16 beta logits [S_local, H] or [B, S_local, H].
            g_out: Pre-projected BF16 output gate logits [S_local, H*d] or [B, S_local, H*d].
            cu_seqlens: Optional global cumulative sequence boundaries (B=1 only).
            cu_seqlens_cpu: Optional CPU mirror of cu_seqlens to avoid host sync.
            cp_mode: Optional per-call CP mode override. Set HYPER_MEGA_KDA_PREFIX_REPLAY=1
                before the first PrefixSum schedule to enable train/inference alignment.
            initial_state: Optional initial recurrent state (CP=1 inference only).
            conv_state: Optional initial rolling conv state (CP=1 inference only).
            return_final_state: Whether to return final recurrent & conv states (CP=1 inference only).
            ckpt_chunk_idx: Optional checkpoint chunk index for final state extraction.

        Returns:
            Normalized gated attention output matching q shape, or (output, final_h, final_conv).
        """
        self._validate_runtime_state(q, k, v, g, beta, g_out)
        need_grad = self._needs_grad(q, k, v, g, beta, g_out)
        align_varlen = resolve_align_varlen_flag()
        is_stateful = (
            initial_state is not None or conv_state is not None
            or return_final_state or ckpt_chunk_idx is not None
        )
        if need_grad and is_stateful:
            raise ValueError(
                "Stateful arguments (initial_state, conv_state, return_final_state, ckpt_chunk_idx) "
                "are only supported in inference mode (disable autograd or wrap in torch.no_grad())."
            )

        was_3d = q.dim() == 3
        if was_3d:
            bsz = q.shape[0]
            if bsz < 1:
                raise ValueError(f"Expected positive batch size B >= 1, got shape {tuple(q.shape)}")
            if bsz > 1:
                return self._forward_batched(
                    q, k, v, g, beta, g_out,
                    cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, cp_mode=cp_mode,
                    initial_state=initial_state, conv_state=conv_state,
                    return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
                    need_grad=need_grad, align_varlen=align_varlen,
                )
            # Fixed B=1 training can pass [1, S, C] directly to ACLNN. Keep the
            # six squeeze operations and their backward nodes out of the graph.
            if (need_grad and self.cp_size > 1 and cu_seqlens is None and cu_seqlens_cpu is None
                    and q.shape[1] % self.chunk_size == 0):
                mode, effective = self._resolve_effective_cp_mode(cp_mode, q.shape[1])
                if mode != CP_MODE_ULYSSES:
                    spec, cfg, capacity = self._get_schedule(q.shape[1], q.device, cp_mode_override=effective)
                    return self._run_core_single(
                        q, k, v, g, beta, g_out, spec, cfg, capacity, self._dummy_varlen_meta, False,
                        need_grad=True, allow_external_share=(effective != "auto"),
                    )
            q2d, k2d, v2d = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
            g2d = g.squeeze(0).contiguous()
            beta2d = beta.squeeze(0).contiguous()
            g_out2d = g_out.squeeze(0).contiguous()
        else:
            q2d, k2d, v2d = q.contiguous(), k.contiguous(), v.contiguous()
            g2d, beta2d, g_out2d = g.contiguous(), beta.contiguous(), g_out.contiguous()

        if is_stateful:
            return self._forward_b1_stateful(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                was_3d=was_3d, initial_state=initial_state, conv_state=conv_state,
                return_final_state=return_final_state, ckpt_chunk_idx=ckpt_chunk_idx,
                cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
            )

        return self._forward_b1_stateless(
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            was_3d=was_3d, cp_mode=cp_mode,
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

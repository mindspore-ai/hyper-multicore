# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Chunk attention on the 950DT MegaKDA scheduler, without convolution or output norm."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import operator
from typing import Sequence

import torch
import torch.distributed as dist

from hyper_multicore.torch.ops import mega_kda_950 as mega_kda_950_op

from . import plan_950 as plan
from .cp_shmem import FsCpShmemPool, slice_global_cu_seqlens, state_document_spans
from .kda950_tiling import build_chunk_indices
from .module import (
    _KdaRuntime,
    _ordered_submission,
    _pack_slices,
    _slice_bwd_scratch_specs,
    _slice_saved_core_specs,
)


@dataclass(frozen=True)
class _Geometry:
    bounds: tuple[int, ...] | None
    prefix: bool
    suffix: bool
    reset: bool
    spans: tuple[tuple[int, int], ...] | None
    scale: float
    lower: float
    epsilon: float
    options: plan.ChunkOptions
    fold_beta: int
    recompute: bool
    save: bool


def _workspace(arena, device, *sizes):
    slices, size = _pack_slices(sizes)
    storage = arena.reserve(size, device)
    return tuple(storage[off:off + count] for off, count in slices)


def _views(storage, specs):
    return [storage[off:off + count] for off, count in specs]


class _Chunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, a_log, bias, initial, module, geometry):
        ctx.set_materialize_grads(False)
        ctx.module = module
        ctx.geometry = geometry
        tensors = (q, k, v, g, beta, a_log, bias, initial)
        out, final, core, cp_initial = module._forward(*tensors, geometry)
        ctx.save_for_backward(*tensors, core, cp_initial)
        return out, final

    @staticmethod
    def backward(ctx, do, dht):
        q, k, v, g, beta, a, bias, initial, core, cp_initial = ctx.saved_tensors
        if do is None:
            do = torch.zeros_like(q)
        cfg = replace(ctx.geometry, options=replace(ctx.geometry.options, final_grad=dht is not None))
        grads = ctx.module._backward(do.contiguous(), q, k, v, g, beta, a, bias, initial, core, cp_initial, dht, cfg)
        return *grads, None, None


class MegaKdaChunk(_KdaRuntime):
    """Run KDA or FGBKDA at the pre-norm attention boundary.

    Use a per-head scalar beta or one logit per element of the value head.
    Parameters and raw projections belong to the caller. Unlike MegaKda this
    module has no parameters. Parameter gradients are always local to the rank.
    A CP caller supplies global document boundaries and contiguous rank slices.
    """

    def __init__(self, num_heads: int, *, cp_size: int = 1, cp_rank: int = 0,
                 cp_group=None, cp_mode: str = "auto", device=None, share_pool: bool = True):
        super().__init__()
        if type(num_heads) is not int or not 1 <= num_heads <= 128:
            raise ValueError("num_heads must be in [1, 128]")
        if not 1 <= cp_size <= 128 or (cp_size & (cp_size - 1)) or not 0 <= cp_rank < cp_size:
            raise ValueError("Expected a power-of-two CP group of at most 128 ranks and a local group rank")
        if cp_size > 1:
            if not dist.is_initialized() or (cp_size, cp_rank) != (dist.get_world_size(cp_group), dist.get_rank(cp_group)):
                raise ValueError("cp_size and cp_rank must match the initialized process group")
        plan.select_cp_policy(cp_size, num_heads, cp_size, cp_mode, reduce_param_grads=False)
        self.num_heads = num_heads
        self.cp_size, self.cp_rank, self.cp_group, self.cp_mode = cp_size, cp_rank, cp_group, cp_mode
        self.share_pool = share_pool
        self.device = None if device is None else torch.device(device)

    def _setup(self, q, cfg):
        tokens, heads, _ = q.shape
        device = q.device
        arena = self._bind_arena(device)
        pad = self._get_dummies(device)
        if cfg.bounds is None:
            cu, ci, n, count, counts = pad["cu"], pad["ci"], 1, (tokens + 63) // 64, None
        else:
            cu, ci, n, count, counts = arena.get_cu_ci_tensors(cfg.bounds, 64, device)
        opts = dict(
            num_cubes=self._launch_cores(device), num_heads=heads, seq_len=tokens,
            total_chunks=count, seq_num=n, seq_chunk_counts=counts, is_varlen=cfg.bounds is not None,
            scale=cfg.scale, lower_bound=cfg.lower, qk_norm_eps=cfg.epsilon, rms_norm_eps=1e-5,
            cp_size=self.cp_size, cp_rank=self.cp_rank, cp_mode=self.cp_mode,
            state_spans=cfg.spans, has_in_prefix=cfg.prefix, has_out_suffix=cfg.suffix, zero_trans=cfg.reset,
            last_seg_start=cfg.bounds[-2] if cfg.bounds else 0, reduce_param_grads=False, chunk=cfg.options, fold_beta=cfg.fold_beta,
        )
        specs, size = _slice_saved_core_specs(tokens, heads, count)
        # The caller retains V. No additional V tensor is needed for the convolution.
        first = 0 if cfg.fold_beta else 1
        offset = specs[first][0]
        core = [(a - offset, b) for a, b in specs[first:]]
        return arena, pad["pad512"], cu, ci, opts, core, size - offset

    def _submit(self, program, buffers, direction):
        device = buffers[1].device
        rt, tasks, events, diag, indices = self._get_plan_device_resources(program, device)
        events.zero_()
        buffers[0] = tasks
        if self.cp_size == 1:
            meta = self._get_launch_meta(program, buffers, device)
            mega_kda_950_op(buffers, rt, events, diag, meta)
        else:
            pool = FsCpShmemPool.get_buffers(self.num_heads, self.cp_group, device, program.cp_policy)
            send, recv = program.cp_slots[:2]
            buffers[send], buffers[recv] = pool.send, pool.recv
            meta = self._get_launch_meta(program, buffers, device)
            with FsCpShmemPool.submission(
                self.num_heads, self.cp_group, pool, direction, tasks, indices, program.cp_halo_gen_index,
            ):
                mega_kda_950_op(buffers, rt, events, diag, meta)

    @_ordered_submission
    def _forward(self, q, k, v, g, beta, a, bias, h0, cfg):
        arena, pad, cu, ci, opts, specs, core_bytes = self._setup(q, cfg)
        program = plan.build_kda950_fwd_plan(**opts, output_save=cfg.save)
        state_shape = (opts["seq_num"], self.num_heads, 128, 128)
        cp = self.cp_size > 1
        state_bytes = self.num_heads * 128 * 128 * 4 if cp else 0
        save_h0 = cp and cfg.recompute and cfg.prefix
        scratch = _workspace(
            arena, q.device, q.nbytes, q.nbytes, program.workspace_bytes, 0 if cfg.save else core_bytes,
            state_bytes * 2, state_bytes, 0 if save_h0 else state_bytes * opts["seq_num"],
            q.nbytes if cfg.fold_beta else 0, k.nbytes if cfg.fold_beta else 0,
        )
        u, qg_scaled, ws, ephemeral, hm, tmp, cp_state, folded_q, folded_k = scratch
        core = q.new_empty(core_bytes, dtype=torch.uint8) if cfg.save else ephemeral
        cv = _views(core, specs)
        if not cfg.fold_beta:
            cv.insert(0, v)
            folded_q, folded_k = q, k
        out = torch.empty_like(q)
        final = q.new_empty(state_shape, dtype=torch.float32) if cfg.options.final else None
        cp_initial = q.new_empty(state_shape, dtype=torch.float32) if save_h0 else None
        buffers = [pad] * plan.FWD_CORE_BUFFER_COUNT
        buffers[1:6] = [q, k, v, g, beta]
        buffers[10:12] = [a, bias]
        buffers[13:18] = [cu, ci, folded_q, folded_k, cv[0]]
        buffers[18:26] = [*cv[6:10], u, cv[10], cv[11], qg_scaled]
        buffers[26:34] = [*cv[1:6], cv[13], cv[12], out]
        buffers[plan.FWD_BUF_WORKSPACE] = ws
        if cp:
            buffers.extend((pad, pad, pad, hm, tmp, cp_initial if save_h0 else cp_state))
        elif cfg.fold_beta or h0 is not None or final is not None:
            buffers.extend((pad if h0 is None else h0, pad if final is None else final))
        if cfg.fold_beta:
            buffers[plan.FWD_BUF_BETA] = self._unit_beta(q.shape[0], self.num_heads, q.device)
            buffers.append(beta)
        self._submit(program, buffers, "fwd")
        return out, final, core if cfg.save else None, cp_initial

    @_ordered_submission
    def _backward(self, do, q, k, v, g, beta, a, bias, h0, saved_core, cp_initial, dht, cfg):
        arena, pad, cu, ci, opts, specs, core_bytes = self._setup(q, cfg)
        program = plan.build_kda950_bwd_plan(**opts, is_recompute=cfg.recompute,
                                             first_seg_end=cfg.bounds[1] if cfg.bounds else q.shape[0])
        scratch_specs, _ = _slice_bwd_scratch_specs(q.shape[0], self.num_heads, opts["total_chunks"],
                                                    2 * opts["num_cubes"], program.workspace_bytes)
        cp = self.cp_size > 1
        state_bytes = self.num_heads * 128 * 128 * 4 if cp else 0
        # dO is already token-major. Produce dQ/dK/dV in their final buffers.
        scratch = _workspace(arena, q.device, *(scratch_specs[i][1] for i in (2, 3, 4, 5, 6, 11)),
                             core_bytes if cfg.recompute else 0, state_bytes * 2, state_bytes,
                             opts["seq_num"] * state_bytes // 2)
        daqk, dv_local, dq_raw, dh, dv_scan, ws, temporary, dhm, tmp, dstate = scratch
        cv = _views(temporary if cfg.recompute else saved_core, specs)
        if not cfg.fold_beta:
            cv.insert(0, v)
        dq, dk, dv = (torch.empty_like(q) for _ in range(3))
        dg = torch.empty_like(g)
        db = q.new_empty(q.shape[:2], dtype=torch.float32)
        da, dbias = torch.empty_like(a), torch.empty_like(bias)
        dh0 = None if h0 is None else torch.empty_like(h0)
        buffers = [pad] * plan.BWD_CORE_BUFFER_COUNT
        buffers[1:6] = [q, k, v, g, beta]
        buffers[10:12] = [a, bias]
        buffers[13:15] = [cu, ci]
        buffers[18:32] = cv
        buffers[32:44] = [do, pad, daqk, dv_local, dq_raw, dh, dv_scan, dq, dk, dv, db, ws]
        buffers[plan.BWD_BUF_DG_OUT] = dg
        buffers[plan.BWD_BUF_DA_LOG_OUT] = da
        buffers[plan.BWD_BUF_DDT_BIAS_OUT] = dbias
        if cp:
            buffers.extend((pad, pad, pad, dhm, tmp, dstate, pad if cp_initial is None else cp_initial))
        elif cfg.fold_beta or h0 is not None or dht is not None:
            buffers.extend((pad if h0 is None else h0, pad if dht is None else dht.contiguous(),
                            pad if dh0 is None else dh0))
        if cfg.fold_beta:
            buffers[plan.BWD_BUF_BETA] = self._unit_beta(q.shape[0], self.num_heads, q.device)
            buffers.append(beta)
            db = torch.empty_like(beta)
            buffers[plan.BWD_BUF_DBETA_OUT] = db
        self._submit(program, buffers, "bwd")
        if not cfg.options.external_step and not cfg.fold_beta:
            value = beta.float().sigmoid()
            db = db * value * (1 - value)
        if cfg.options.external_step:
            da = dbias = None
        return dq, dk, dv, dg, db.to(beta.dtype), da, dbias, dh0

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        a_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: Sequence[int] | None = None,
        chunk_indices: Sequence[int] | None = None,
        layout: str | None = None,
        scale: float = 1.0,
        chunk_size: int = 64,
        lower_bound: float | None = -5.0,
        fuse_preprocess_in_kernel: bool = True,
        epsilon: float = 1e-6,
        allow_neg_eigval: bool = False,
        return_output_final_state: bool = False,
        enable_recompute: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the token outputs and optional FP32 final states. Autograd owns caches.

        Provide contiguous global document offsets on the host, including the leading zero.
        Repeated offsets denote empty documents. Dense BSND/BNSD batches are independent.
        With CP, use B=1 and contiguous equal token partitions. h0 and ht require CP1.
        """
        if layout is None:
            layout = "TND" if q.ndim == 3 else "BSND"
        if layout not in ("TND", "NTD", "BSND", "BNSD") or len(layout) != q.ndim:
            raise ValueError("layout must match the rank of q")
        if chunk_size != 64 or not math.isfinite(scale) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Expected chunk_size=64, finite scale and positive finite epsilon")
        if q.device.type != "npu" or (self.device is not None and self.device.index is not None and q.device != self.device):
            raise ValueError("Expected tensors on the selected NPU")
        if any(x.shape != q.shape or x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, v)):
            raise ValueError("q, k, v must be matching BF16 tensors")
        if g.shape != q.shape or g.device != q.device or g.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Expected a BF16 or FP32 gate with the same shape and device as q")
        if beta.shape not in (q.shape, q.shape[:-1]) or beta.device != q.device or beta.dtype not in (
            torch.bfloat16, torch.float32,
        ):
            raise ValueError("Expected per-head or per-channel beta on the same device as q")
        head_first = layout in ("NTD", "BNSD")
        channel = beta.ndim == q.ndim
        if head_first:
            axis = q.ndim - 3
            q, k, v, g, beta = (x.transpose(axis, axis + 1) for x in (q, k, v, g, beta))
        shape = q.shape
        batch = q.shape[0] if q.ndim == 4 else 1
        length, h, d = q.shape[-3:]
        if batch < 1 or (h, d) != (self.num_heads, 128):
            raise ValueError("Expected a positive batch and configured number of 128-wide heads")
        if self.cp_size > 1 and (batch != 1 or initial_state is not None or return_output_final_state):
            raise ValueError("CP supports B=1 and owns its boundary states")
        if batch > 1 and cu_seqlens is not None:
            raise ValueError("Flatten a packed batch before supplying global document offsets")
        tokens = batch * length
        if cu_seqlens is None:
            bounds = tuple(i * length * self.cp_size for i in range(batch + 1))
        else:
            bounds = _host_tuple(cu_seqlens, "cu_seqlens")
            if (len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != tokens * self.cp_size
                    or any(x > y for x, y in zip(bounds, bounds[1:]))):
                raise ValueError("cu_seqlens must be nondecreasing global offsets including 0 and the token count")
        if chunk_indices is not None:
            ci = _host_tuple(chunk_indices, "chunk_indices")
            if ci != tuple(build_chunk_indices(bounds)):
                raise ValueError("Expected canonical, document-local chunk indices")
        state_shape = (len(bounds) - 1, h, d, d)
        if initial_state is not None and (
            initial_state.dtype != torch.float32 or initial_state.shape != state_shape or initial_state.device != q.device
        ):
            raise ValueError(f"initial_state must have shape {state_shape} and dtype FP32")
        if not fuse_preprocess_in_kernel:
            if a_log is not None or dt_bias is not None or allow_neg_eigval or channel:
                raise ValueError("External preprocessing requires effective scalar beta and no gate parameters")
            a_log = q.new_zeros(h, dtype=torch.float32)
            lower_bound = -5.0
        elif lower_bound is not None and (not math.isfinite(lower_bound) or lower_bound >= 0):
            raise ValueError("Expected a negative finite lower_bound or None for the softplus gate")
        if a_log is None or a_log.dtype != torch.float32 or a_log.shape != (h,) or a_log.device != q.device:
            raise ValueError("a_log must be an FP32 tensor with one value per head")
        if dt_bias is None:
            dt_bias = q.new_zeros(h * d, dtype=torch.float32)
        if dt_bias.device != q.device or dt_bias.dtype != torch.float32 or dt_bias.shape not in ((h, d), (h * d,)):
            raise ValueError("dt_bias must be FP32 with one value per channel")
        if tokens == 0:
            zero = sum(x.reshape(-1)[:0].sum() for x in (q, k, v, g, beta, a_log, dt_bias))
            if initial_state is not None:
                zero = zero + initial_state.reshape(-1)[:0].sum()
            final = None
            if return_output_final_state:
                final = initial_state if initial_state is not None else q.new_zeros(state_shape, dtype=torch.float32)
                final = final + zero
            return (q + zero.to(q.dtype)).transpose(axis, axis + 1) if head_first else q + zero.to(q.dtype), final

        active = [i for i, (x, y) in enumerate(zip(bounds, bounds[1:])) if x < y]
        compact = (0, *(bounds[i + 1] for i in active))
        keep = None
        if len(active) < len(bounds) - 1 and (initial_state is not None or return_output_final_state):
            keep = torch.tensor(active, device=q.device, dtype=torch.int64)
        initial = initial_state
        if initial is not None and keep is not None:
            initial = initial.index_select(0, keep)
        if initial is not None:
            initial = initial.contiguous()
        cu = None if cu_seqlens is None and batch == 1 else compact
        local, prefix, suffix, reset = slice_global_cu_seqlens(
            cu, seq_local=tokens, cp_size=self.cp_size, cp_rank=self.cp_rank, with_convolution=False,
        )
        q, k, v, g = (x.reshape(tokens, h, d).contiguous() for x in (q, k, v, g))
        beta = beta.reshape(tokens, h, d) if channel else beta.reshape(tokens, h)
        external = not fuse_preprocess_in_kernel
        # General FP32 auxiliaries use the native A1 precomputed-step variant. Keep
        # the common BF16 path inside the megakernel, including the channel adjoint.
        if not external and (g.dtype == torch.float32 or beta.dtype == torch.float32
                             or lower_bound is None or (allow_neg_eigval and not channel)):
            q, k = (_l2(x, epsilon) for x in (q, k))
            beta = beta.float().sigmoid() * (2 if allow_neg_eigval else 1)
            if channel:
                weight = torch.sqrt(beta + 1e-10)
                k, v = ((x.float() * weight).to(x.dtype) for x in (k, v))
                beta = torch.ones_like(beta[..., 0])
                channel = False
            z = g.float() + dt_bias.view(h, d)
            rate = a_log.exp().view(h, 1)
            if lower_bound is None:
                g = -rate * torch.nn.functional.softplus(z)
            else:
                g = lower_bound * torch.sigmoid(rate * z)
            a_log = torch.zeros_like(a_log)
            dt_bias = torch.zeros_like(dt_bias)
            external = True
        if external:
            g, beta = g.float(), beta.float()
        operands = (q, k, v, g.contiguous(), beta.contiguous(), a_log.contiguous(),
                    dt_bias.reshape(-1).contiguous(), initial)
        train = torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in operands)
        options = plan.ChunkOptions(initial=initial is not None, final=return_output_final_state, external_step=external)
        multiplier = (2 if allow_neg_eigval else 1) if channel else 0
        spans = state_document_spans(cu, tokens, self.cp_rank) if self.cp_size > 1 else None
        cfg = _Geometry(local, prefix, suffix, reset, spans, scale, -5.0 if external else lower_bound, epsilon,
                        options, multiplier, train and enable_recompute, train and not enable_recompute)
        out, final = _Chunk.apply(*operands, self, cfg)
        if final is not None and keep is not None:
            base = initial_state if initial_state is not None else q.new_zeros(state_shape, dtype=torch.float32)
            final = base.index_copy(0, keep, final)
        out = out.view(shape)
        return (out.transpose(axis, axis + 1) if head_first else out), final


def _host_tuple(data, name):
    if isinstance(data, torch.Tensor):
        if data.device.type != "cpu" or data.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be host-side integer metadata")
        data = data.flatten().tolist()
    return tuple(operator.index(v) for v in data)


def _l2(x, epsilon):
    value = x.float()
    return (value * torch.rsqrt(value.square().sum(-1, keepdim=True) + epsilon)).to(x.dtype)

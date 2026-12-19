# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Flashserve-native HyperMegaKda PyTorch nn.Module (CP=1 & CP=16 PrefixSum SHMEM v1.8.0)."""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Sequence
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from hyper_multicore.tasks.matmul import MatmulTask
from hyper_multicore.torch.ops import (
    mega_kda as mega_kda_op,
    mega_kda_grad as mega_kda_grad_op,
)
from .cp_shmem import FsCpShmemPool, slice_global_cu_seqlens
from .plan import (
    KDA_FS_FLAG_BETA_SIGMOID,
    KDA_FS_FLAG_CP_HAS_IN_PREFIX,
    KDA_FS_FLAG_CP_HAS_OUT_SUFF,
    KDA_FS_FLAG_CP_ZERO_TRANS,
    KDA_FS_FLAG_HAS_CONV_STATE,
    KDA_FS_FLAG_STORE_FINAL_CV,
    KDA_FS_FLAG_STORE_FINAL_ST,
    KDA_FS_FLAG_USE_INIT_STATE,
    build_bwd_schedule,
    build_fwd_schedule,
)
from .workspace import (
    FS_SAVE_MODE_INFER,
    compute_bwd_cache_bytes,
    resolve_save_mode,
)


def _ensure_zero_offset_contiguous(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous() and t.storage_offset() == 0:
        return t
    return t.contiguous().clone()


_CUBE_CORE_CACHE: dict[str, int] = {}


def _detect_num_cube_cores(device: torch.device) -> int:
    key = str(device)
    cached = _CUBE_CORE_CACHE.get(key)
    if cached is not None:
        return cached
    val = 24
    try:
        import torch_npu
        props = torch_npu.npu.get_device_properties(device)
        if hasattr(props, "cube_core_num") and int(props.cube_core_num) > 0:
            val = int(props.cube_core_num)
    except Exception:
        pass
    _CUBE_CORE_CACHE[key] = val
    return val


def build_chunk_indices(cu_seqlens: Sequence[int], chunk_size: int = 64) -> list[int]:
    indices: list[int] = []
    for seq_idx in range(len(cu_seqlens) - 1):
        seg_len = int(cu_seqlens[seq_idx + 1]) - int(cu_seqlens[seq_idx])
        num_c = (seg_len + chunk_size - 1) // chunk_size
        for local_c in range(num_c):
            indices.extend((seq_idx, local_c))
    return indices


class _MegaKdaAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor | None,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        hidden_states2d: torch.Tensor | None,
        g_proj_weight: torch.Tensor | None,
        o_proj_weight: torch.Tensor | None,
        module: "MegaKda",
        cu_seqlens_list: tuple[int, ...] | None,
        save_mode_int: int,
        mm_tilings: tuple[bytes, bytes | None, bytes | None] | None,
        mm_dwo_tiling: bytes | None,
    ) -> torch.Tensor:
        fused_g_proj = mm_tilings is not None
        fused_o_proj = o_proj_weight is not None
        o_core, _fh, _fc, bwd_cache, meta = module._launch_fwd_single(
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            cu_seqlens_list=cu_seqlens_list,
            save_mode_int=save_mode_int,
            initial_state=None,
            conv_state=None,
            return_final_state=False,
            hidden_states2d=hidden_states2d if fused_g_proj else None,
            g_proj_weight=g_proj_weight if fused_g_proj else None,
            mm_g_tiling=mm_tilings[0] if fused_g_proj else None,
        )
        out = F.linear(o_core, o_proj_weight) if fused_o_proj else o_core
        cu_t, ci_t, seq_len, seq_num, total_chunks, is_varlen, num_cores, cp_flags, g_out_used = meta
        ctx.module = module
        ctx.meta = (seq_len, seq_num, total_chunks, is_varlen, num_cores, save_mode_int, cp_flags)
        ctx.w_dtypes = (w_conv_q.dtype, w_conv_k.dtype, w_conv_v.dtype, o_norm_weight.dtype)
        ctx.fused_g_proj = fused_g_proj
        ctx.fused_o_proj = fused_o_proj
        ctx.mm_dxg_tiling = mm_tilings[1] if fused_g_proj else None
        ctx.mm_dwg_tiling = mm_tilings[2] if fused_g_proj else None
        ctx.mm_dwo_tiling = mm_dwo_tiling if fused_o_proj else None
        ctx.save_for_backward(
            q2d, k2d, v2d, g2d, beta2d, g_out_used,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            cu_t, ci_t, bwd_cache,
            hidden_states2d if fused_g_proj else None,
            g_proj_weight if fused_g_proj else None,
            o_core if fused_o_proj else None,
            o_proj_weight if fused_o_proj else None,
        )
        return out

    @staticmethod
    def backward(ctx, d_out2d: torch.Tensor):
        (
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            cu_t, ci_t, bwd_cache,
            hidden_states2d, g_proj_weight,
            o_core_saved, o_proj_weight,
        ) = ctx.saved_tensors
        module: MegaKda = ctx.module
        seq_len, seq_num, total_chunks, is_varlen, num_cores, save_mode_int, cp_flags = ctx.meta
        device = d_out2d.device
        dummies = module._get_dummies(device)
        cp_size = module.cp_size
        cp_rank = module.cp_rank
        if cp_size > 1:
            comm_send, comm_recv = FsCpShmemPool.get_buffers(module.num_heads, module.cp_group, device)
        else:
            comm_send, comm_recv = dummies["comm"], dummies["comm"]

        fused_g_proj = bool(ctx.fused_g_proj)
        if fused_g_proj:
            mm_dxg_tiling = ctx.mm_dxg_tiling if ctx.needs_input_grad[12] else None
            mm_dwg_tiling = ctx.mm_dwg_tiling if ctx.needs_input_grad[13] else None
            hs_in = _ensure_zero_offset_contiguous(hidden_states2d)
            wg_in = _ensure_zero_offset_contiguous(g_proj_weight)
            d_x_g = torch.empty_like(hs_in)
            d_w_g = torch.empty_like(wg_in)
        else:
            mm_dxg_tiling = None
            mm_dwg_tiling = None
            hs_in = dummies["bf16_x"]
            wg_in = dummies["bf16_w"]
            d_x_g = dummies["bf16_dx"]
            d_w_g = dummies["bf16_dw"]

        fused_o_proj = bool(ctx.fused_o_proj)
        d_w_o_ret = None
        if fused_o_proj:
            d_y_cont = _ensure_zero_offset_contiguous(d_out2d)
            d_core_in = torch.matmul(d_y_cont, o_proj_weight)
            need_dwo = bool(ctx.needs_input_grad[14])
            if need_dwo and ctx.mm_dwo_tiling is not None:
                mm_dwo_tiling = ctx.mm_dwo_tiling
                dy_o_in = d_y_cont
                oc_in = _ensure_zero_offset_contiguous(o_core_saved)
                d_w_o = torch.empty_like(o_proj_weight)
                d_w_o_ret = d_w_o
            else:
                mm_dwo_tiling = None
                dy_o_in = dummies["bf16_x"]
                oc_in = dummies["bf16_w"]
                d_w_o = dummies["bf16_dwo"]
                if need_dwo:
                    d_w_o_ret = torch.matmul(d_y_cont.t(), o_core_saved)
        else:
            d_core_in = d_out2d
            mm_dwo_tiling = None
            dy_o_in = dummies["bf16_x"]
            oc_in = dummies["bf16_w"]
            d_w_o = dummies["bf16_dwo"]

        bwd_sched = build_bwd_schedule(
            num_cube_cores=num_cores,
            num_heads=module.num_heads,
            seq_len=seq_len,
            seq_num=seq_num,
            total_chunks=total_chunks,
            is_varlen=is_varlen,
            save_mode=save_mode_int,
            flags=KDA_FS_FLAG_BETA_SIGMOID | cp_flags,
            lower_bound=module.lower_bound,
            scale=module.scale,
            qk_eps=module.qk_norm_eps,
            norm_eps=module.rms_norm_eps,
            device=device,
            cp_size=cp_size,
            cp_rank=cp_rank,
            mm_dxg_tiling=mm_dxg_tiling,
            mm_dwg_tiling=mm_dwg_tiling,
            mm_dwo_tiling=mm_dwo_tiling,
        )

        events = module._get_events(device, bwd_sched.event_capacity)
        d_q = torch.empty_like(q2d)
        d_k = torch.empty_like(k2d)
        d_v = torch.empty_like(v2d)
        d_g = torch.empty_like(g2d)
        d_beta = torch.empty_like(beta2d)
        d_g_out = torch.empty_like(g_out2d)
        d_wcq = torch.empty((module.num_heads * module.head_dim, module.conv_size), dtype=torch.float32, device=device)
        d_wck = torch.empty((module.num_heads * module.head_dim, module.conv_size), dtype=torch.float32, device=device)
        d_wcv = torch.empty((module.num_heads * module.head_dim, module.conv_size), dtype=torch.float32, device=device)
        d_a_log = torch.empty((module.num_heads,), dtype=torch.float32, device=device)
        d_dt_bias = torch.empty((module.num_heads * module.head_dim,), dtype=torch.float32, device=device)
        d_o_norm_w = torch.empty((module.head_dim,), dtype=torch.float32, device=device)

        mega_kda_grad_op(
            _ensure_zero_offset_contiguous(d_core_in),
            _ensure_zero_offset_contiguous(q2d),
            _ensure_zero_offset_contiguous(k2d),
            _ensure_zero_offset_contiguous(v2d),
            _ensure_zero_offset_contiguous(g2d),
            _ensure_zero_offset_contiguous(beta2d),
            _ensure_zero_offset_contiguous(g_out2d),
            _ensure_zero_offset_contiguous(w_conv_q),
            _ensure_zero_offset_contiguous(w_conv_k),
            _ensure_zero_offset_contiguous(w_conv_v),
            _ensure_zero_offset_contiguous(a_log),
            _ensure_zero_offset_contiguous(dt_bias),
            _ensure_zero_offset_contiguous(o_norm_weight),
            cu_t, ci_t,
            bwd_sched.tiling_table, bwd_sched.runtime_config,
            events, dummies["diag"], bwd_cache,
            dummies["dht"], dummies["dh0"],
            comm_send, comm_recv,
            hs_in, wg_in, dy_o_in, oc_in,
            d_q, d_k, d_v, d_g, d_beta, d_g_out,
            d_wcq, d_wck, d_wcv, d_a_log, d_dt_bias, d_o_norm_w,
            d_x_g, d_w_g, d_w_o,
            bwd_sched.num_cube_cores, module.num_heads, seq_len, total_chunks, save_mode_int,
            seq_num, cp_size, cp_rank,
        )

        # CP > 1 parameter gradients are reduced in-kernel via SHMEM butterfly AllReduce.

        wq_dt, wk_dt, wv_dt, on_dt = ctx.w_dtypes
        return (
            d_q, d_k, d_v, d_g, d_beta,
            None if fused_g_proj else d_g_out,
            d_wcq.to(wq_dt), d_wck.to(wk_dt), d_wcv.to(wv_dt),
            d_a_log.to(a_log.dtype), d_dt_bias.to(dt_bias.dtype), d_o_norm_w.to(on_dt),
            (d_x_g if ctx.needs_input_grad[12] else None) if fused_g_proj else None,
            (d_w_g if ctx.needs_input_grad[13] else None) if fused_g_proj else None,
            d_w_o_ret if fused_o_proj else None,
            None, None, None, None, None,
        )


class MegaKda(nn.Module):
    """Fused KDA layer backed by flashserve AscendC kernels (P1-P7) and built-in SHMEM v1.8.0 CP=16."""

    def __init__(
        self,
        num_heads: int = 32,
        head_dim: int = 128,
        chunk_size: int = 64,
        conv_size: int = 4,
        *,
        lower_bound: float = -5.0,
        gate_lower_bound: float | None = None,
        scale: float | None = None,
        qk_norm_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
        save_mode: str = "save",
        head_groups: int = 2,
        num_cube_cores: int | None = None,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_group: Any = None,
        cp_mode: str = "auto",
        share_pool: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        del cp_mode, share_pool
        if head_dim != 128:
            raise ValueError(f"Flashserve MegaKda requires head_dim=128, got {head_dim}")
        if chunk_size != 64:
            raise ValueError(f"Flashserve MegaKda requires chunk_size=64, got {chunk_size}")
        if conv_size != 4:
            raise ValueError(f"Flashserve MegaKda requires conv_size=4, got {conv_size}")
        if cp_size < 1 or (cp_size & (cp_size - 1)) != 0:
            raise ValueError(f"cp_size must be a power of 2, got {cp_size}")
        if cp_rank < 0 or cp_rank >= cp_size:
            raise ValueError(f"cp_rank={cp_rank} out of range for cp_size={cp_size}")

        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.conv_size = int(conv_size)
        self.lower_bound = float(gate_lower_bound if gate_lower_bound is not None else lower_bound)
        self.scale = float(scale if scale is not None else (head_dim ** -0.5))
        self.qk_norm_eps = float(qk_norm_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        self.save_mode = str(save_mode)
        self.head_groups = int(head_groups)
        self._num_cube_cores_override = num_cube_cores
        if cp_group is not None and int(cp_size) == 1 and dist.is_initialized():
            cp_size = dist.get_world_size(cp_group)
            cp_rank = dist.get_rank(cp_group)
        self.cp_size = int(cp_size)
        self.cp_rank = int(cp_rank)
        self.cp_group = cp_group

        factory = {"device": device, "dtype": dtype}
        hd = self.num_heads * self.head_dim
        self.q_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.k_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.v_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.A_log = nn.Parameter(torch.empty((self.num_heads,), device=device, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty((hd,), device=device, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.ones((head_dim,), **factory))

        self.reset_parameters()
        self._dummy_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._event_cache: dict[tuple[str, int], torch.Tensor] = {}
        self._cu_ci_cache: OrderedDict[tuple[tuple[int, ...], str], tuple[torch.Tensor, torch.Tensor, int, int]] = OrderedDict()
        self._slice_cache: OrderedDict[tuple[tuple[int, ...] | None, int, int, int], tuple[tuple[int, ...] | None, bool, bool, bool]] = OrderedDict()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            std = 1.0 / math.sqrt(self.conv_size)
            for p in (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight):
                p.uniform_(-std, std)
            self.A_log.uniform_(-1.0, 0.0)
            self.dt_bias.zero_()
            self.o_norm_weight.fill_(1.0)

    def _get_dummies(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        d = self._dummy_cache.get(key)
        if d is None:
            d = {
                "cu": torch.zeros((2,), dtype=torch.int64, device=device),
                "ci": torch.zeros((2,), dtype=torch.int64, device=device),
                "diag": torch.zeros((64,), dtype=torch.int32, device=device),
                "cache": torch.zeros((64,), dtype=torch.uint8, device=device),
                "comm": torch.zeros((64,), dtype=torch.uint8, device=device),
                "init": torch.zeros((1,), dtype=torch.float32, device=device),
                "conv": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "dht": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "dh0": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "bf16_x": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "bf16_w": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "bf16_dx": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "bf16_dw": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "bf16_dwo": torch.zeros((1,), dtype=torch.bfloat16, device=device),
            }
            self._dummy_cache[key] = d
        return d

    def _get_events(self, device: torch.device, capacity: int) -> torch.Tensor:
        key = (str(device), int(capacity))
        buf = self._event_cache.get(key)
        if buf is None:
            buf = torch.zeros((int(capacity),), dtype=torch.int32, device=device)
            self._event_cache[key] = buf
        else:
            buf.zero_()
        return buf

    def _get_cu_ci_tensors(
        self, local_cu: tuple[int, ...], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        key = (local_cu, str(device))
        cached = self._cu_ci_cache.get(key)
        if cached is not None:
            self._cu_ci_cache.move_to_end(key)
            return cached
        seq_num = len(local_cu) - 1
        ci_list = build_chunk_indices(local_cu, self.chunk_size)
        total_chunks = len(ci_list) // 2
        cu_t = torch.tensor(local_cu, dtype=torch.int64, device=device)
        ci_t = torch.tensor(ci_list, dtype=torch.int64, device=device)
        val = (cu_t, ci_t, seq_num, total_chunks)
        self._cu_ci_cache[key] = val
        while len(self._cu_ci_cache) > 64:
            self._cu_ci_cache.popitem(last=False)
        return val

    def _normalize_cu_seqlens(
        self, cu_seqlens: torch.Tensor | Sequence[int] | None, seq_len: int
    ) -> tuple[int, ...] | None:
        if cu_seqlens is None:
            return None
        cu_list = [int(x) for x in (cu_seqlens.detach().cpu().tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens)]
        expected = seq_len * self.cp_size
        if len(cu_list) < 2 or cu_list[0] != 0 or cu_list[-1] != expected:
            raise ValueError(f"Invalid cu_seqlens={cu_list} for seq_local={seq_len}, cp_size={self.cp_size}")
        return tuple(cu_list)

    def _try_g_proj_tilings(
        self,
        hidden_states2d: torch.Tensor,
        g_proj_weight: torch.Tensor,
        num_cores: int,
        *,
        need_bwd: bool,
    ) -> tuple[bytes, bytes | None, bytes | None] | None:
        if (
            hidden_states2d.dtype != torch.bfloat16
            or g_proj_weight.dtype != torch.bfloat16
            or hidden_states2d.dim() != 2
            or g_proj_weight.dim() != 2
        ):
            return None
        seq_len, k_dim = int(hidden_states2d.shape[0]), int(hidden_states2d.shape[1])
        n_dim, w_k = int(g_proj_weight.shape[0]), int(g_proj_weight.shape[1])
        if n_dim != self.num_heads * self.head_dim or w_k != k_dim:
            return None
        device = hidden_states2d.device
        mm_fwd = MatmulTask(m=seq_len, n=n_dim, k=k_dim, cubes=num_cores, trans_a=False, trans_b=True).try_tiling(device)
        if mm_fwd is None:
            return None
        if not need_bwd:
            return mm_fwd, None, None
        mm_dxg = MatmulTask(m=seq_len, n=k_dim, k=n_dim, cubes=num_cores, trans_a=False, trans_b=False).try_tiling(device)
        mm_dwg = MatmulTask(m=n_dim, n=k_dim, k=seq_len, cubes=num_cores, trans_a=True, trans_b=False).try_tiling(device)
        if mm_dxg is None or mm_dwg is None:
            return None
        return mm_fwd, mm_dxg, mm_dwg

    def _try_o_proj_dwo_tiling(
        self,
        seq_len: int,
        o_proj_weight: torch.Tensor,
        num_cores: int,
    ) -> bytes | None:
        if o_proj_weight.dtype != torch.bfloat16 or o_proj_weight.dim() != 2:
            return None
        hidden_dim, n_dim = int(o_proj_weight.shape[0]), int(o_proj_weight.shape[1])
        if n_dim != self.num_heads * self.head_dim:
            return None
        return MatmulTask(
            m=hidden_dim, n=n_dim, k=seq_len, cubes=num_cores, trans_a=True, trans_b=False
        ).try_tiling(o_proj_weight.device)

    def _launch_fwd_single(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor | None,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        *,
        cu_seqlens_list: tuple[int, ...] | None,
        save_mode_int: int,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        hidden_states2d: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        mm_g_tiling: bytes | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, tuple]:
        device = q2d.device
        seq_len = int(q2d.shape[0])
        num_cores = self._num_cube_cores_override or _detect_num_cube_cores(device)
        dummies = self._get_dummies(device)
        cp_size = self.cp_size
        cp_rank = self.cp_rank

        slice_key = (cu_seqlens_list, seq_len, cp_size, cp_rank)
        sliced = self._slice_cache.get(slice_key)
        if sliced is None:
            sliced = slice_global_cu_seqlens(
                cu_seqlens_list, seq_local=seq_len, cp_size=cp_size, cp_rank=cp_rank
            )
            self._slice_cache[slice_key] = sliced
            while len(self._slice_cache) > 128:
                self._slice_cache.popitem(last=False)
        else:
            self._slice_cache.move_to_end(slice_key)
        local_cu, has_in, has_out, zero_trans = sliced

        is_varlen = local_cu is not None and len(local_cu) > 2
        if is_varlen:
            assert local_cu is not None
            cu_t, ci_t, seq_num, total_chunks = self._get_cu_ci_tensors(local_cu, device)
        else:
            seq_num = 1
            total_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
            cu_t = dummies["cu"]
            ci_t = dummies["ci"]

        cp_flags = 0
        if cp_size > 1:
            if has_in:
                cp_flags |= KDA_FS_FLAG_CP_HAS_IN_PREFIX
            if has_out:
                cp_flags |= KDA_FS_FLAG_CP_HAS_OUT_SUFF
            if zero_trans:
                cp_flags |= KDA_FS_FLAG_CP_ZERO_TRANS
            comm_send, comm_recv = FsCpShmemPool.get_buffers(self.num_heads, self.cp_group, device)
        else:
            comm_send, comm_recv = dummies["comm"], dummies["comm"]

        flags = KDA_FS_FLAG_BETA_SIGMOID | cp_flags
        if initial_state is not None:
            flags |= KDA_FS_FLAG_USE_INIT_STATE
            init_t = _ensure_zero_offset_contiguous(initial_state.to(torch.float32))
        else:
            init_t = dummies["init"]

        if conv_state is not None:
            flags |= KDA_FS_FLAG_HAS_CONV_STATE
            conv_t = _ensure_zero_offset_contiguous(conv_state.to(torch.bfloat16))
        else:
            conv_t = dummies["conv"]

        if return_final_state:
            flags |= KDA_FS_FLAG_STORE_FINAL_ST | KDA_FS_FLAG_STORE_FINAL_CV
            final_state_out = torch.empty(
                (seq_num, self.num_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=device,
            )
            final_conv_out = torch.empty(
                (self.num_heads, 3, 3, self.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
        else:
            final_state_out = dummies["init"]
            final_conv_out = dummies["conv"]

        sched = build_fwd_schedule(
            num_cube_cores=num_cores,
            num_heads=self.num_heads,
            seq_len=seq_len,
            seq_num=seq_num,
            total_chunks=total_chunks,
            is_varlen=is_varlen,
            save_mode=save_mode_int,
            flags=flags,
            lower_bound=self.lower_bound,
            scale=self.scale,
            qk_eps=self.qk_norm_eps,
            norm_eps=self.rms_norm_eps,
            head_groups=self.head_groups,
            device=device,
            cp_size=cp_size,
            cp_rank=cp_rank,
            mm_g_tiling=mm_g_tiling,
        )

        events = self._get_events(device, sched.event_capacity)
        if save_mode_int != FS_SAVE_MODE_INFER:
            cache_bytes = compute_bwd_cache_bytes(
                seq_len, self.num_heads, total_chunks, save_mode_int, cp_size=cp_size
            )
            bwd_cache = torch.empty((cache_bytes,), dtype=torch.uint8, device=device)
        else:
            bwd_cache = dummies["cache"]

        if mm_g_tiling is not None:
            assert hidden_states2d is not None and g_proj_weight is not None
            g_out_used = torch.empty(
                (seq_len, self.num_heads * self.head_dim), dtype=q2d.dtype, device=device
            )
            hs_in = _ensure_zero_offset_contiguous(hidden_states2d)
            wg_in = _ensure_zero_offset_contiguous(g_proj_weight)
        else:
            assert g_out2d is not None
            g_out_used = _ensure_zero_offset_contiguous(g_out2d)
            hs_in = dummies["bf16_x"]
            wg_in = dummies["bf16_w"]

        out = torch.empty_like(q2d)
        mega_kda_op(
            _ensure_zero_offset_contiguous(q2d),
            _ensure_zero_offset_contiguous(k2d),
            _ensure_zero_offset_contiguous(v2d),
            _ensure_zero_offset_contiguous(g2d),
            _ensure_zero_offset_contiguous(beta2d),
            g_out_used,
            _ensure_zero_offset_contiguous(w_conv_q),
            _ensure_zero_offset_contiguous(w_conv_k),
            _ensure_zero_offset_contiguous(w_conv_v),
            _ensure_zero_offset_contiguous(a_log),
            _ensure_zero_offset_contiguous(dt_bias),
            _ensure_zero_offset_contiguous(o_norm_weight),
            cu_t, ci_t,
            sched.tiling_table, sched.runtime_config,
            events, dummies["diag"], bwd_cache,
            init_t, conv_t, final_state_out, final_conv_out,
            comm_send, comm_recv,
            hs_in, wg_in,
            out,
            sched.num_cube_cores, self.num_heads, seq_len, total_chunks, save_mode_int,
            seq_num, cp_size, cp_rank,
        )
        meta = (cu_t, ci_t, seq_len, seq_num, total_chunks, is_varlen, sched.num_cube_cores, cp_flags, g_out_used)
        return (
            out,
            final_state_out if return_final_state else None,
            final_conv_out if return_final_state else None,
            bwd_cache,
            meta,
        )

    def _run_single_sequence(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor | None,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        save_mode_int: int,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
        hidden_states2d: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        o_proj_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        cu_list = self._normalize_cu_seqlens(cu_seqlens, int(q2d.shape[0]))
        num_cores = self._num_cube_cores_override or _detect_num_cube_cores(q2d.device)
        mm_tilings = None
        if g_out2d is None:
            assert hidden_states2d is not None and g_proj_weight is not None
            mm_tilings = self._try_g_proj_tilings(
                hidden_states2d, g_proj_weight, num_cores,
                need_bwd=(save_mode_int != FS_SAVE_MODE_INFER),
            )
            if mm_tilings is None:
                g_out2d = F.linear(hidden_states2d, g_proj_weight)
                hidden_states2d = None
                g_proj_weight = None

        mm_dwo_tiling = None
        if o_proj_weight is not None and save_mode_int != FS_SAVE_MODE_INFER:
            mm_dwo_tiling = self._try_o_proj_dwo_tiling(int(q2d.shape[0]), o_proj_weight, num_cores)

        if save_mode_int != FS_SAVE_MODE_INFER:
            if initial_state is not None or conv_state is not None or return_final_state:
                raise NotImplementedError("Training autograd with initial_state/conv_state is not yet enabled")
            out = _MegaKdaAutogradFn.apply(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
                self.A_log, self.dt_bias, self.o_norm_weight,
                hidden_states2d, g_proj_weight, o_proj_weight,
                self, cu_list, save_mode_int, mm_tilings, mm_dwo_tiling,
            )
            return out, None, None

        out, fh, fc, _, _ = self._launch_fwd_single(
            q2d, k2d, v2d, g2d, beta2d, g_out2d,
            self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
            self.A_log, self.dt_bias, self.o_norm_weight,
            cu_seqlens_list=cu_list,
            save_mode_int=save_mode_int,
            initial_state=initial_state,
            conv_state=conv_state,
            return_final_state=return_final_state,
            hidden_states2d=hidden_states2d if mm_tilings is not None else None,
            g_proj_weight=g_proj_weight if mm_tilings is not None else None,
            mm_g_tiling=mm_tilings[0] if mm_tilings is not None else None,
        )
        if o_proj_weight is not None:
            out = F.linear(out, o_proj_weight)
        return out, fh, fc

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_out: torch.Tensor | None = None,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        cu_seqlens_cpu: torch.Tensor | Sequence[int] | None = None,
        cp_mode: str | None = None,
        initial_state: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        ckpt_chunk_idx: int | None = None,
        save_mode: str | None = None,
        hidden_states: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        o_proj_weight: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del cp_mode, ckpt_chunk_idx
        if g_out is None:
            if hidden_states is None or g_proj_weight is None:
                raise ValueError("MegaKda.forward requires either g_out or both (hidden_states, g_proj_weight)")
        elif hidden_states is not None or g_proj_weight is not None:
            raise ValueError("Pass either g_out or (hidden_states, g_proj_weight), not both")

        cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        grad_inputs = [q, k, v, g, beta, *self.parameters()]
        if g_out is not None:
            grad_inputs.append(g_out)
        if hidden_states is not None:
            grad_inputs.append(hidden_states)
        if g_proj_weight is not None:
            grad_inputs.append(g_proj_weight)
        if o_proj_weight is not None:
            grad_inputs.append(o_proj_weight)
        need_grad = torch.is_grad_enabled() and any(t.requires_grad for t in grad_inputs)
        eff_save_mode = resolve_save_mode(save_mode or self.save_mode, need_grad)

        was_3d = q.dim() == 3
        if was_3d:
            bsz = int(q.shape[0])
            if bsz == 1:
                out, fh, fc = self._run_single_sequence(
                    q.squeeze(0), k.squeeze(0), v.squeeze(0),
                    g.squeeze(0), beta.squeeze(0),
                    None if g_out is None else g_out.squeeze(0),
                    cu_seqlens=cu, save_mode_int=eff_save_mode,
                    initial_state=initial_state, conv_state=conv_state,
                    return_final_state=return_final_state,
                    hidden_states2d=None if hidden_states is None else hidden_states.squeeze(0),
                    g_proj_weight=g_proj_weight,
                    o_proj_weight=o_proj_weight,
                )
                out = out.unsqueeze(0)
                return (out, fh, fc) if return_final_state else out
            if cu is not None:
                raise ValueError("cu_seqlens is only supported for B=1 packed inputs")
            outs, fhs, fcs = [], [], []
            for b_idx in range(bsz):
                init_b = None if initial_state is None else initial_state[b_idx:b_idx + 1]
                conv_b = None if conv_state is None else conv_state[b_idx]
                o_b, fh_b, fc_b = self._run_single_sequence(
                    q[b_idx], k[b_idx], v[b_idx], g[b_idx], beta[b_idx],
                    None if g_out is None else g_out[b_idx],
                    cu_seqlens=None, save_mode_int=eff_save_mode,
                    initial_state=init_b, conv_state=conv_b,
                    return_final_state=return_final_state,
                    hidden_states2d=None if hidden_states is None else hidden_states[b_idx],
                    g_proj_weight=g_proj_weight,
                    o_proj_weight=o_proj_weight,
                )
                outs.append(o_b)
                if return_final_state:
                    fhs.append(fh_b.squeeze(0))
                    fcs.append(fc_b)
            out_all = torch.stack(outs, dim=0)
            if return_final_state:
                return out_all, torch.stack(fhs, dim=0), torch.stack(fcs, dim=0)
            return out_all

        out, fh, fc = self._run_single_sequence(
            q, k, v, g, beta, g_out,
            cu_seqlens=cu, save_mode_int=eff_save_mode,
            initial_state=initial_state, conv_state=conv_state,
            return_final_state=return_final_state,
            hidden_states2d=hidden_states,
            g_proj_weight=g_proj_weight,
            o_proj_weight=o_proj_weight,
        )
        return (out, fh, fc) if return_final_state else out

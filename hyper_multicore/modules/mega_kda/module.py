# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Flashserve-native fused MegaKda module (ShortConv+L2Norm + KDA Core + GatedRMSNorm)."""
from __future__ import annotations

from collections.abc import Sequence
import math
import os
from typing import Any

import torch
from torch import nn

from hyper_multicore.modules.mega_kda.plan import (
    KDA_FS_FLAG_BETA_SIGMOID,
    KDA_FS_FLAG_HAS_CONV_STATE,
    KDA_FS_FLAG_STORE_FINAL_CV,
    KDA_FS_FLAG_STORE_FINAL_ST,
    KDA_FS_FLAG_USE_INIT_STATE,
    build_fwd_schedule,
)
from hyper_multicore.modules.mega_kda.workspace import (
    FS_SAVE_MODE_INFER,
    compute_bwd_cache_bytes,
    resolve_save_mode,
)
from hyper_multicore.torch.ops import mega_kda as mega_kda_op


def _detect_num_cube_cores(device: torch.device) -> int:
    from hyper_multicore._device import device_core_limit  # pylint: disable=import-outside-toplevel
    return int(device_core_limit(device, "cube_core_num"))


def _ensure_zero_offset_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    contig = tensor.contiguous()
    return contig.clone() if contig.storage_offset() != 0 else contig


def _build_cu_seqlens_and_chunk_indices(
    cu_seqlens: torch.Tensor | Sequence[int],
    seq_len: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    if isinstance(cu_seqlens, torch.Tensor):
        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    else:
        cu_list = [int(x) for x in cu_seqlens]
    if len(cu_list) < 2 or cu_list[0] != 0 or cu_list[-1] != seq_len:
        raise ValueError(f"cu_seqlens must start at 0 and end at {seq_len}, got {cu_list}")
    rows: list[list[int]] = []
    for s in range(len(cu_list) - 1):
        seg_len = cu_list[s + 1] - cu_list[s]
        if seg_len <= 0:
            raise ValueError(f"cu_seqlens must be strictly increasing, got {cu_list}")
        n_chunks = (seg_len + chunk_size - 1) // chunk_size
        for c in range(n_chunks):
            rows.append([s, c])
    cu_t = torch.tensor(cu_list, dtype=torch.int64, device=device)
    ci_t = torch.tensor(rows, dtype=torch.int64, device=device)
    return cu_t, ci_t, len(cu_list) - 1, len(rows)


class MegaKda(nn.Module):
    """Fused KDA core layer powered by flashserve arch22 kernels & AIMIX C-V overlap."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int = 128,
        *,
        conv_size: int = 4,
        chunk_size: int = 64,
        head_groups: int = 2,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_mode: str = "auto",
        cp_group: Any = None,
        lower_bound: float | None = -5.0,
        rms_norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-6,
        scale: float | None = None,
        save_mode: str = "save",
        num_cube_cores: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if head_dim != 128 or chunk_size != 64 or conv_size != 4:
            raise ValueError(
                f"MegaKda requires head_dim=128, chunk_size=64, conv_size=4; "
                f"got {head_dim}, {chunk_size}, {conv_size}"
            )
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.proj_dim = self.num_heads * self.head_dim
        self.conv_size = int(conv_size)
        self.chunk_size = int(chunk_size)
        self.head_groups = int(head_groups)
        self.cp_size = int(cp_size)
        self.cp_rank = int(cp_rank)
        self.cp_mode = str(cp_mode)
        self.cp_group = cp_group
        self.lower_bound = -5.0 if lower_bound is None else float(lower_bound)
        self.rms_norm_eps = float(rms_norm_eps)
        self.qk_norm_eps = float(qk_norm_eps)
        self.scale = (1.0 / math.sqrt(self.head_dim)) if scale is None else float(scale)
        self.save_mode = os.environ.get("HYPER_MEGA_KDA_SAVE_MODE", save_mode)
        self._num_cube_cores_override = num_cube_cores

        dev = torch.device(device) if device is not None else None
        self.q_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, self.conv_size), dtype=torch.bfloat16, device=dev))
        self.k_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, self.conv_size), dtype=torch.bfloat16, device=dev))
        self.v_conv1d_weight = nn.Parameter(torch.empty((self.proj_dim, self.conv_size), dtype=torch.bfloat16, device=dev))
        self.A_log = nn.Parameter(torch.empty((self.num_heads,), dtype=torch.float32, device=dev))
        self.dt_bias = nn.Parameter(torch.empty((self.proj_dim,), dtype=torch.float32, device=dev))
        self.o_norm_weight = nn.Parameter(torch.ones((self.head_dim,), dtype=torch.bfloat16, device=dev))
        self.reset_parameters()

        self._dummy_cache: dict[str, dict[str, torch.Tensor]] = {}

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.q_conv1d_weight, mean=0.0, std=0.1)
            nn.init.normal_(self.k_conv1d_weight, mean=0.0, std=0.1)
            nn.init.normal_(self.v_conv1d_weight, mean=0.0, std=0.1)
            self.A_log.uniform_(-1.5, -0.5)
            self.dt_bias.zero_()
            self.o_norm_weight.fill_(1.0)

    def _get_dummies(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        d = self._dummy_cache.get(key)
        if d is None:
            d = {
                "cu": torch.zeros((2,), dtype=torch.int64, device=device),
                "ci": torch.zeros((1, 2), dtype=torch.int64, device=device),
                "diag": torch.zeros((256,), dtype=torch.int32, device=device),
                "cache": torch.empty((64,), dtype=torch.uint8, device=device),
                "init_state": torch.zeros((1,), dtype=torch.float32, device=device),
                "conv_state": torch.zeros((1,), dtype=torch.bfloat16, device=device),
                "final_state": torch.zeros((1,), dtype=torch.float32, device=device),
                "final_conv": torch.zeros((1,), dtype=torch.bfloat16, device=device),
            }
            self._dummy_cache[key] = d
        return d

    def release_resources(self) -> None:
        self._dummy_cache.clear()

    def _run_single_sequence(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None,
        save_mode_int: int,
        initial_state: torch.Tensor | None,
        conv_state: torch.Tensor | None,
        return_final_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        device = q2d.device
        seq_len = int(q2d.shape[0])
        num_cores = self._num_cube_cores_override or _detect_num_cube_cores(device)
        dummies = self._get_dummies(device)

        is_varlen = cu_seqlens is not None
        if is_varlen:
            cu_t, ci_t, seq_num, total_chunks = _build_cu_seqlens_and_chunk_indices(
                cu_seqlens, seq_len, self.chunk_size, device
            )
        else:
            cu_t, ci_t = dummies["cu"], dummies["ci"]
            seq_num = 1
            total_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size

        flags = KDA_FS_FLAG_BETA_SIGMOID
        use_init = initial_state is not None
        has_conv = conv_state is not None
        if use_init:
            flags |= KDA_FS_FLAG_USE_INIT_STATE
            init_t = _ensure_zero_offset_contiguous(initial_state.to(dtype=torch.float32))
        else:
            init_t = dummies["init_state"]
        if has_conv:
            flags |= KDA_FS_FLAG_HAS_CONV_STATE
            conv_t = _ensure_zero_offset_contiguous(conv_state.to(dtype=torch.bfloat16))
        else:
            conv_t = dummies["conv_state"]

        if return_final_state:
            flags |= KDA_FS_FLAG_STORE_FINAL_ST | KDA_FS_FLAG_STORE_FINAL_CV
            final_state_out = torch.empty((seq_num, self.num_heads, 128, 128), dtype=torch.float32, device=device)
            final_conv_out = torch.empty((self.num_heads, 3, 3, 128), dtype=torch.bfloat16, device=device)
        else:
            final_state_out = dummies["final_state"]
            final_conv_out = dummies["final_conv"]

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
        )

        events = torch.zeros((sched.event_capacity,), dtype=torch.int32, device=device)
        if save_mode_int != FS_SAVE_MODE_INFER:
            cache_bytes = compute_bwd_cache_bytes(seq_len, self.num_heads, total_chunks, save_mode_int)
            bwd_cache = torch.empty((cache_bytes,), dtype=torch.uint8, device=device)
        else:
            bwd_cache = dummies["cache"]

        out = torch.empty_like(q2d)
        mega_kda_op(
            _ensure_zero_offset_contiguous(q2d),
            _ensure_zero_offset_contiguous(k2d),
            _ensure_zero_offset_contiguous(v2d),
            _ensure_zero_offset_contiguous(g2d),
            _ensure_zero_offset_contiguous(beta2d),
            _ensure_zero_offset_contiguous(g_out2d),
            _ensure_zero_offset_contiguous(self.q_conv1d_weight),
            _ensure_zero_offset_contiguous(self.k_conv1d_weight),
            _ensure_zero_offset_contiguous(self.v_conv1d_weight),
            _ensure_zero_offset_contiguous(self.A_log),
            _ensure_zero_offset_contiguous(self.dt_bias),
            _ensure_zero_offset_contiguous(self.o_norm_weight),
            cu_t, ci_t,
            sched.tiling_table, sched.runtime_config,
            events, dummies["diag"], bwd_cache,
            init_t, conv_t, final_state_out, final_conv_out,
            out,
            sched.num_cube_cores, self.num_heads, seq_len, total_chunks, save_mode_int,
        )
        return (
            out,
            final_state_out if return_final_state else None,
            final_conv_out if return_final_state else None,
            bwd_cache,
        )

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
        save_mode: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del cp_mode, ckpt_chunk_idx
        cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        need_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (q, k, v, g, beta, g_out, *self.parameters())
        )
        eff_save_mode = resolve_save_mode(save_mode or self.save_mode, need_grad)

        was_3d = q.dim() == 3
        if was_3d:
            bsz = int(q.shape[0])
            if bsz == 1:
                out, fh, fc, _ = self._run_single_sequence(
                    q.squeeze(0), k.squeeze(0), v.squeeze(0),
                    g.squeeze(0), beta.squeeze(0), g_out.squeeze(0),
                    cu_seqlens=cu, save_mode_int=eff_save_mode,
                    initial_state=initial_state, conv_state=conv_state,
                    return_final_state=return_final_state,
                )
                out = out.unsqueeze(0)
                return (out, fh, fc) if return_final_state else out
            if cu is not None:
                raise ValueError("cu_seqlens is only supported for B=1 packed inputs")
            outs, fhs, fcs = [], [], []
            for b_idx in range(bsz):
                init_b = None if initial_state is None else initial_state[b_idx:b_idx + 1]
                conv_b = None if conv_state is None else conv_state[b_idx]
                o_b, fh_b, fc_b, _ = self._run_single_sequence(
                    q[b_idx], k[b_idx], v[b_idx], g[b_idx], beta[b_idx], g_out[b_idx],
                    cu_seqlens=None, save_mode_int=eff_save_mode,
                    initial_state=init_b, conv_state=conv_b,
                    return_final_state=return_final_state,
                )
                outs.append(o_b)
                if return_final_state:
                    fhs.append(fh_b.squeeze(0))
                    fcs.append(fc_b)
            out_all = torch.stack(outs, dim=0)
            if return_final_state:
                return out_all, torch.stack(fhs, dim=0), torch.stack(fcs, dim=0)
            return out_all

        out, fh, fc, _ = self._run_single_sequence(
            q, k, v, g, beta, g_out,
            cu_seqlens=cu, save_mode_int=eff_save_mode,
            initial_state=initial_state, conv_state=conv_state,
            return_final_state=return_final_state,
        )
        return (out, fh, fc) if return_final_state else out

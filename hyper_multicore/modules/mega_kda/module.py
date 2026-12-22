# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Ascend 950DT (arch35) MegaKda PyTorch nn.Module (zero-transpose BSND/TND, pure BF16, AIMix megakernel)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from functools import lru_cache, wraps
import math
import operator
from threading import RLock
from typing import Any, Sequence
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
import torch.nn as nn

from hyper_multicore.torch.ops import mega_kda_950 as mega_kda_950_op

from .cp_shmem import FsCpShmemPool, slice_global_cu_seqlens, state_document_spans
from .kda950_tiling import (
    CP_SHMEM_GEN_RECORD_OFFSET,
    KDA950_SUBTASK_SLOT_BYTES,
    build_chunk_indices,
    pack_launch_descriptor,
)
from .plan_950 import (
    Bf16ProjBlockSpec,
    Kda950BwdPlan,
    Kda950FwdPlan,
    build_kda950_bwd_plan,
    build_kda950_fwd_plan,
    select_cp_policy,
)
from .workspace import (
    FS_SAVE_MODE_SAVE,
    align_up,
    resolve_save_mode,
)


_CUBE_CORE_CACHE: dict[torch.device, int] = {}


def _detect_num_cube_cores(device: torch.device) -> int:
    cached = _CUBE_CORE_CACHE.get(device)
    if cached is not None:
        return cached
    if device.type != "npu":
        raise ValueError(f"MegaKda requires NPU tensors, got device {device}")
    try:
        import torch_npu
        props = torch_npu.npu.get_device_properties(device)
        val = int(props.cube_core_num)
        vectors = int(props.vector_core_num)
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Cannot determine MegaKda core counts on {device}") from exc
    if val <= 0 or vectors != 2 * val:
        raise RuntimeError(f"Expected 1:2 AIC/AIV on {device}, got {val}/{vectors}")
    _CUBE_CORE_CACHE[device] = val
    return val


def _upload_metadata(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Use framework-owned pinned storage so the host allocator tracks the async copy.
    # All consumers (including generation patches) are enqueued on this same stream.
    if device.type == "npu":
        host = host.pin_memory()
    return host.to(device=device, non_blocking=True)


def _build_bf16_proj_blocks(seq_len: int, block_rows: int = 1024) -> tuple[Bf16ProjBlockSpec, ...]:
    """Partition token dimension into contiguous blocks for pipelined GatedRMSNorm -> BF16 OutProj."""
    step = max(256, int(block_rows))
    specs: list[Bf16ProjBlockSpec] = []
    row = 0
    while row < seq_len:
        cur = min(step, seq_len - row)
        specs.append(Bf16ProjBlockSpec(row, cur))
        row += cur
    return tuple(specs)


def _pack_slices(raw_sizes: Sequence[int]) -> tuple[list[tuple[int, int]], int]:
    slices: list[tuple[int, int]] = []
    off = 0
    for sz in raw_sizes:
        sz_aligned = max(512, align_up(int(sz), 512))
        slices.append((off, int(sz)))
        off += sz_aligned
    return slices, off


@lru_cache(maxsize=64)
def _slice_saved_core_specs(seq_len: int, num_heads: int, total_chunks: int) -> tuple[tuple[tuple[int, int], ...], int]:
    """14 backward-needed core buffers in canonical BWD_BUF_V_CONV..BWD_BUF_H order."""
    s, h, tc = seq_len, num_heads, total_chunks
    slices, off = _pack_slices([
        s * h * 128 * 2,           # 0: v_conv (BF16 [S, H, 128])
        h * s * 128 * 2,           # 1: q_hat (BF16 [H, S, 128])
        h * s * 128 * 2,           # 2: k_hat (BF16 [H, S, 128])
        h * s * 4,                 # 3: q_rstd (FP32 [H, S])
        h * s * 4,                 # 4: k_rstd (FP32 [H, S])
        h * s * 4,                 # 5: beta_eff (FP32 [H, S])
        h * s * 128 * 4,           # 6: gk (FP32 [H, S, 128])
        h * s * 64 * 2,            # 7: aqk (BF16 [H, S, 64])
        h * s * 64 * 2,            # 8: akk (BF16 [H, S, 64])
        h * s * 128 * 2,           # 9: w (BF16 [H, S, 128])
        h * s * 128 * 2,           # 10: qg (BF16 [H, S, 128])
        h * s * 128 * 2,           # 11: kg (BF16 [H, S, 128])
        h * s * 128 * 2,           # 12: v_new (BF16 [H, S, 128])
        tc * h * 128 * 128 * 2,    # 13: h (BF16 [tc, H, 128, 128])
    ])
    return tuple(slices), off


@lru_cache(maxsize=64)
def _slice_fwd_scratch_specs(seq_len: int, num_heads: int, workspace_bytes: int) -> tuple[tuple[tuple[int, int], ...], int]:
    """5 ephemeral forward scratch buffers (never saved across backward)."""
    s, h = seq_len, num_heads
    slices, off = _pack_slices([
        s * h * 128 * 2,           # 0: q_conv (BF16 [S, H, 128])
        s * h * 128 * 2,           # 1: k_conv (BF16 [S, H, 128])
        h * s * 128 * 2,           # 2: u (BF16 [H, S, 128])
        h * s * 128 * 2,           # 3: qg_scaled (BF16 [H, S, 128])
        max(512, workspace_bytes), # 4: workspace
    ])
    return tuple(slices), off


@lru_cache(maxsize=64)
def _slice_bwd_scratch_specs(
    seq_len: int, num_heads: int, total_chunks: int, num_vecs: int, workspace_bytes: int
) -> tuple[tuple[tuple[int, int], ...], int]:
    """12 backward scratch buffers in canonical BWD_BUF_D_O_CORE..BWD_BUF_WORKSPACE order."""
    s, h, tc = seq_len, num_heads, total_chunks
    slices, off = _pack_slices([
        s * h * 128 * 2,           # 0 (32): d_o_core (BF16 [S, H, 128])
        num_vecs * 128 * 4,        # 1 (33): d_o_norm_w_partial (FP32 [num_vecs, 128])
        h * s * 64 * 4,            # 2 (34): d_aqk (FP32 [H, S, 64])
        h * s * 128 * 2,           # 3 (35): dv_local (BF16 [H, S, 128], also recompute qg_scaled)
        h * s * 128 * 4,           # 4 (36): dq_raw (FP32 [H, S, 128])
        tc * h * 128 * 128 * 2,    # 5 (37): dh (BF16 [tc, H, 128, 128])
        h * s * 128 * 2,           # 6 (38): dv_scan (BF16 [H, S, 128])
        s * h * 128 * 2,           # 7 (39): dq_conv (BF16 [S, H, 128], also recompute q_conv)
        s * h * 128 * 2,           # 8 (40): dk_conv (BF16 [S, H, 128], also recompute k_conv)
        s * h * 128 * 2,           # 9 (41): dv_conv (BF16 [S, H, 128], also recompute u)
        s * h * 4,                 # 10 (42): d_beta_eff (FP32 [S, H])
        max(512, workspace_bytes), # 11 (43): shared workspace (A1/A2/A5/A6)
    ])
    return tuple(slices), off


def _upload_plan(
    plan: Kda950FwdPlan | Kda950BwdPlan, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    runtime_u8 = _upload_metadata(torch.frombuffer(bytearray(plan.runtime_bytes), dtype=torch.uint8), device)
    # CP generations are patched in-place on NPU with index_fill_.
    subtasks_i32 = _upload_metadata(torch.frombuffer(bytearray(plan.subtask_bytes), dtype=torch.int32), device)
    gen_idx_t: torch.Tensor | None = None
    if plan.cp_gen_record_indices:
        stride_i32 = KDA950_SUBTASK_SLOT_BYTES // 4
        off_i32 = CP_SHMEM_GEN_RECORD_OFFSET // 4
        indices = [idx * stride_i32 + off_i32 for idx in plan.cp_gen_record_indices]
        gen_idx_t = _upload_metadata(torch.tensor(indices, dtype=torch.int64, device="cpu"), device)
    return runtime_u8, subtasks_i32, gen_idx_t


class _ScratchArena:
    """Stream-local scratch and read-only metadata, independent of saved tensors and outputs."""

    def __init__(self, stream: int):
        self.stream = stream
        self.buffer: torch.Tensor | None = None
        self.views: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

        # These allocations are independent of the resizable scratch buffer.
        self._cu_ci_cache: OrderedDict[
            tuple[tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor, int, int, tuple[int, ...]]
        ] = OrderedDict()
        self.templates: OrderedDict[object, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = OrderedDict()
        self.launch_meta: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()

    def reserve(self, size: int, device: torch.device) -> torch.Tensor:
        if self.buffer is None or self.buffer.numel() < size:
            self.views.clear()
            self.buffer = None
            self.buffer = torch.empty(size, device=device, dtype=torch.uint8)
        return self.buffer

    def remember(self, key: tuple[Any, ...], views: Any) -> None:
        self.views[key] = views
        if len(self.views) > 128:
            self.views.popitem(last=False)

    def get_cu_ci_tensors(
        self, local_cu: tuple[int, ...], chunk_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, tuple[int, ...]]:
        key = (local_cu, chunk_size)
        cached = self._cu_ci_cache.get(key)
        if cached is not None:
            self._cu_ci_cache.move_to_end(key)
            return cached
        seq_num = len(local_cu) - 1
        ci_list = build_chunk_indices(local_cu, chunk_size)
        total_chunks = len(ci_list) // 2
        seq_chunk_counts = tuple(
            (local_cu[i + 1] - local_cu[i] + chunk_size - 1) // chunk_size
            for i in range(seq_num)
        )
        cu_t = _upload_metadata(torch.tensor(local_cu, dtype=torch.int64, device="cpu"), device)
        ci_t = _upload_metadata(torch.tensor(ci_list, dtype=torch.int64, device="cpu"), device)
        val = (cu_t, ci_t, seq_num, total_chunks, seq_chunk_counts)
        self._cu_ci_cache[key] = val
        while len(self._cu_ci_cache) > 64:
            self._cu_ci_cache.popitem(last=False)
        return val

    def get_template(
        self, plan: Kda950FwdPlan | Kda950BwdPlan, device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        key = plan.cache_token
        cached = self.templates.get(key)
        if cached is not None:
            self.templates.move_to_end(key)
            return cached
        template = _upload_plan(plan, device)
        self.templates[key] = template
        if len(self.templates) > 128:
            self.templates.popitem(last=False)
        return template


_SHARED_ARENAS: WeakValueDictionary[tuple[torch.device, int], _ScratchArena] = WeakValueDictionary()


@lru_cache(maxsize=None)
def _submission_lock(device: torch.device):
    return RLock()


def _ordered_submission(function):
    """Keep event reset, mutable task patching and enqueue together on the host."""
    @wraps(function)
    def submit(self, first, *args, **kwargs):
        with _submission_lock(first.device):
            return function(self, first, *args, **kwargs)
    return submit


class _MegaKda950AutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor | None,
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
        cu_seqlens_tuple: tuple[int, ...] | None,
        save_mode_int: int,
        proj_block_rows: int,
        history: torch.Tensor | None,
        *gate_weights: torch.Tensor,
    ) -> torch.Tensor:
        (out, out_norm_t, g_out_saved, o_core_t, o_rstd_t, saved_core_arena,
         cp_conv_state_saved, cp_h0_saved, g2d, mids) = (
            module._execute_fwd_950(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
                cu_seqlens_tuple=cu_seqlens_tuple,
                save_mode_int=save_mode_int,
                hidden_states2d=hidden_states2d,
                g_proj_weight=g_proj_weight,
                o_proj_weight=o_proj_weight,
                proj_block_rows=proj_block_rows,
                need_grad=True,
                history=history,
                gate_weights=gate_weights,
            )
        )
        ctx.module = module
        ctx.cu_seqlens_tuple = cu_seqlens_tuple
        ctx.save_mode_int = save_mode_int
        ctx.has_o_proj = (o_proj_weight is not None)
        # Store only the arena through autograd so checkpoint/offload hooks can release its storage.
        ctx.save_for_backward(
            q2d, k2d, v2d, g2d, beta2d, g_out_saved,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            o_core_t, o_rstd_t, saved_core_arena,
            hidden_states2d, g_proj_weight, o_proj_weight, out_norm_t,
            cp_conv_state_saved, cp_h0_saved, history, *gate_weights, *mids,
        )
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        (
            q2d, k2d, v2d, g2d, beta2d, g_out_saved,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            o_core_t, o_rstd_t, saved_core_arena,
            hidden_states2d, g_proj_weight, o_proj_weight, out_norm_t,
            cp_conv_state_saved, cp_h0_saved, history, *gates,
        ) = ctx.saved_tensors
        grads = ctx.module._execute_bwd_950(
            d_out,
            q2d, k2d, v2d, g2d, beta2d, g_out_saved,
            w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight,
            o_core_t, o_rstd_t, saved_core_arena,
            cu_seqlens_tuple=ctx.cu_seqlens_tuple,
            save_mode_int=ctx.save_mode_int,
            hidden_states2d=hidden_states2d,
            g_proj_weight=g_proj_weight,
            history=history,
            gates=gates,
            o_proj_weight=o_proj_weight if ctx.has_o_proj else None,
            out_norm_t=out_norm_t if ctx.has_o_proj else None,
            cp_conv_state_saved=cp_conv_state_saved,
            cp_h0_saved=cp_h0_saved,
        )
        # The history gradient and optional gate gradients follow four non-tensor arguments.
        return (*grads[:15], None, None, None, None, *grads[15:])


class _KdaRuntime(nn.Module):
    """Shared launch resources. Only immutable templates can be reused across modules."""

    def __init__(self) -> None:
        super().__init__()
        self.share_pool = True
        self._num_cube_cores_override = None
        self._dummy_cache: dict[torch.device, dict[str, torch.Tensor]] = {}
        self._plan_device_cache: OrderedDict[tuple[object, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = OrderedDict()
        self._launch_meta_cache: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._arenas: dict[torch.device, _ScratchArena] = {}

    def _bind_arena(self, device: torch.device) -> _ScratchArena:
        stream = torch.accelerator.current_stream(device.index).stream_id
        arena = self._arenas.get(device)
        if arena is None:
            arena = _ScratchArena(stream)
            if self.share_pool:
                arena = _SHARED_ARENAS.setdefault((device, stream), arena)
            self._arenas[device] = arena
        elif arena.stream != stream:
            raise RuntimeError("MegaKda cached events and tasks require one stream per module and device")
        return arena

    def _launch_cores(self, device: torch.device) -> int:
        actual = _detect_num_cube_cores(device)
        override = self._num_cube_cores_override
        if override is not None and override != actual:
            raise ValueError(f"num_cube_cores={override} disagrees with BlockDim={actual} on {device}")
        return actual

    def _get_dummies(self, device: torch.device) -> dict[str, torch.Tensor]:
        d = self._dummy_cache.get(device)
        if d is None:
            d = {
                "cu": torch.zeros((2,), dtype=torch.int64, device=device),
                "ci": torch.zeros((2,), dtype=torch.int64, device=device),
                "pad512": torch.zeros((512,), dtype=torch.uint8, device=device),
            }
            self._dummy_cache[device] = d
        return d

    def _unit_beta(self, tokens: int, heads: int, device: torch.device) -> torch.Tensor:
        # A1's scalar recurrence consumes one after K and V have absorbed sqrt(beta).
        cache = self._get_dummies(device)
        length = tokens * heads
        ones = cache.get("unit_beta")
        if ones is None or ones.numel() < length:
            ones = torch.ones(length, dtype=torch.bfloat16, device=device)
            cache["unit_beta"] = ones
        return ones[:length].view(tokens, heads)

    def _get_plan_device_resources(
        self, plan: Kda950FwdPlan | Kda950BwdPlan, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        key = (plan.cache_token, device)
        cached = self._plan_device_cache.get(key)
        if cached is not None:
            self._plan_device_cache.move_to_end(key)
            return cached
        arena = self._arenas.get(device) if self.share_pool else None
        if arena is None:
            runtime_u8, subtasks_i32, gen_idx_t = _upload_plan(plan, device)
        else:
            runtime, subtasks, gen_idx_t = arena.get_template(plan, device)
            # The native ABI marks runtime and task buffers writable. Never submit the
            # shared originals, even when a plan has no CP generation fields.
            runtime_u8, subtasks_i32 = runtime.clone(), subtasks.clone()
        events_u8 = torch.zeros((plan.event_capacity * 4,), dtype=torch.uint8, device=device)
        diag_u8 = torch.zeros((256,), dtype=torch.uint8, device=device)
        val = (runtime_u8, subtasks_i32, events_u8, diag_u8, gen_idx_t)
        self._plan_device_cache[key] = val
        while len(self._plan_device_cache) > 128:
            self._plan_device_cache.popitem(last=False)
        return val

    def _get_launch_meta(
        self,
        plan: Kda950FwdPlan | Kda950BwdPlan,
        buffers: list[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        arena = self._arenas.get(device) if self.share_pool else None
        cache = arena.launch_meta if arena is not None else self._launch_meta_cache
        buf_bytes = tuple(t.nbytes for t in buffers)
        key = (plan.cache_token, device, buf_bytes)
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached
        meta_bytes = pack_launch_descriptor(
            runtime_bytes=len(plan.runtime_bytes),
            event_bytes=plan.event_capacity * 4,
            buffer_bytes=buf_bytes,
            cube_count=plan.num_cube_cores,
            workspace_bytes=0,
        )
        t = _upload_metadata(torch.frombuffer(bytearray(meta_bytes), dtype=torch.uint8), device)
        cache[key] = t
        while len(cache) > 128:
            cache.popitem(last=False)
        return t


class MegaKda(_KdaRuntime):
    """Fused BF16 KDA for Ascend 950DT.

    With CP, each rank supplies at least three tokens and the same global
    cu_seqlens. Pass an initialized group to infer its size and local rank,
    or supply both explicitly (a missing group then selects WORLD).

    By default backward sums the six module parameter gradients across CP.
    Set reduce_param_grads=False when a framework such as FSDP already
    reduces gradients over the entire CP group. Each rank then receives
    local contributions for all parameters. Caller-owned G/O projection
    gradients are always local, even when fused. Reduce each gradient once.
    For two low-rank gates, pass g=None, hidden_states and low_rank_gate_weights
    in (f_a, f_b, g_a, g_b) order. Q/K/V, beta and O remain external.
    """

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
        beta_mode: str = "scalar",
        a3_use_aiv_mover: bool = False,
        num_cube_cores: int | None = None,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_group: Any = None,
        cp_mode: str = "auto",
        reduce_param_grads: bool = True,
        share_pool: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.share_pool = bool(share_pool)
        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError(f"num_heads must be a positive integer, got {num_heads!r}")
        if dtype != torch.bfloat16:
            raise ValueError(f"MegaKda requires dtype=torch.bfloat16, got {dtype}")
        if head_dim != 128:
            raise ValueError(f"MegaKda 950DT requires head_dim=128, got {head_dim}")
        if chunk_size != 64:
            raise ValueError(f"MegaKda 950DT requires chunk_size=64, got {chunk_size}")
        if conv_size != 4:
            raise ValueError(f"MegaKda 950DT requires conv_size=4, got {conv_size}")
        if cp_size != 1 or cp_group is not None:
            if not dist.is_initialized():
                raise ValueError("MegaKda CP requires an initialized process group")
            cp_group = dist.group.WORLD if cp_group is None else cp_group
            size, rank = dist.get_world_size(cp_group), dist.get_rank(cp_group)
            if (cp_size, cp_rank) == (1, 0):
                # An explicit group alone selects its local size and rank.
                cp_size, cp_rank = size, rank
            elif (cp_size, cp_rank) != (size, rank):
                raise ValueError(
                    f"cp_size={cp_size}, cp_rank={cp_rank} disagree with group size={size}, rank={rank}"
                )
        if not 1 <= cp_size <= 128 or (cp_size & (cp_size - 1)) != 0:
            raise ValueError(f"cp_size must be a power of 2 in [1, 128], got {cp_size}")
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
        if beta_mode not in ("scalar", "channel"):
            raise ValueError("beta_mode must be 'scalar' or 'channel'")
        self.beta_mode = beta_mode
        self.a3_use_aiv_mover = bool(a3_use_aiv_mover)
        self._num_cube_cores_override = num_cube_cores
        self.cp_size = int(cp_size)
        self.cp_rank = int(cp_rank)
        self.cp_group = cp_group
        self.cp_mode = cp_mode
        self.reduce_param_grads = reduce_param_grads
        # Validate explicit mode requests even for CP1. Worker capacity is checked at planning.
        select_cp_policy(
            self.cp_size, self.num_heads, self.cp_size, self.cp_mode, reduce_param_grads=self.reduce_param_grads,
        )

        factory = {"device": device, "dtype": dtype}
        hd = self.num_heads * self.head_dim
        self.q_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.k_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.v_conv1d_weight = nn.Parameter(torch.empty((hd, conv_size), **factory))
        self.A_log = nn.Parameter(torch.empty((self.num_heads,), device=device, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty((hd,), device=device, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.ones((head_dim,), **factory))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            std = 1.0 / math.sqrt(self.conv_size)
            for p in (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight):
                p.uniform_(-std, std)
            self.A_log.uniform_(-1.0, 0.0)
            self.dt_bias.zero_()
            self.o_norm_weight.fill_(1.0)

    def _normalize_cu_seqlens(
        self, cu_seqlens: torch.Tensor | Sequence[int] | None, seq_len: int, *, allow_empty: bool = False
    ) -> tuple[int, ...] | None:
        if cu_seqlens is None:
            return None
        if isinstance(cu_seqlens, torch.Tensor):
            cu_seqlens = cu_seqlens.detach().cpu().tolist()
        try:
            cu = tuple(operator.index(x) for x in cu_seqlens)
        except TypeError as exc:
            raise ValueError("cu_seqlens must be a 1D sequence of integers") from exc
        expected = seq_len * self.cp_size
        if len(cu) < 2 or cu[0] != 0 or cu[-1] != expected or any(
            a > b or (a == b and not allow_empty) for a, b in zip(cu, cu[1:])
        ):
            order = "nondecreasing" if allow_empty else "strictly increasing"
            raise ValueError(f"Expected {order} cu_seqlens [0, ..., {expected}], got {cu}")
        return cu

    def _conv_history(
        self, state: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu: tuple[int, ...], q: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Select local documents, keeping autograd connected to each global input."""
        n, width = len(cu) - 1, self.num_heads * self.head_dim
        length = q.shape[0]
        begin = length * self.cp_rank
        first = bisect_right(cu, begin) - 1 if length else 0
        last = bisect_left(cu, begin + length) if length else n

        def local(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                    or tensor.device != q.device or tensor.layout != torch.strided or tensor.shape != shape):
                raise ValueError(f"initial_state must be FP32 with shape {shape} on {q.device}")
            return tensor[first:last]

        if isinstance(state, tuple):
            if len(state) != 3:
                raise ValueError("initial_state requires three convolution histories (Q, K, V)")
            history = torch.stack([local(t, (n, 4, width)) for t in state], dim=1)
        else:
            history = local(state, (n, 3, 4, width))
        # The attention kernels require strictly increasing boundaries. Empty
        # documents have no convolution rows and receive zero gradient.
        if length and any(a == b for a, b in zip(cu, cu[1:])):
            live = [i - first for i in range(first, last) if cu[i] != cu[i + 1]]
            if len(live) != last - first:
                keep = torch.tensor(live, dtype=torch.int64, device=q.device)
                history = history.index_select(0, keep)
            cu = tuple(dict.fromkeys(cu))
        return history.contiguous(), cu

    def _validate_inputs(self, q, k, v, g, beta, g_out, hidden, g_weight, o_weight, params, gates) -> None:
        """Check typed slots before the bridge erases shapes and dtypes."""
        seq = q.shape[-2]
        hd = self.num_heads * self.head_dim
        shape = (*q.shape[:-1], hd)
        device = q.device

        def check(name, tensor, expected, dtype=torch.bfloat16):
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected or
                    tensor.dtype != dtype or tensor.device != device or tensor.layout != torch.strided):
                raise ValueError(f"{name} must be a strided {dtype} tensor of shape {expected} on device {q.device}")

        for name, tensor in (("q", q), ("k", k), ("v", v)):
            check(name, tensor, shape)
        check("beta", beta, shape if self.beta_mode == "channel" else (*shape[:-1], self.num_heads))
        if gates is None:
            check("g", g, shape)
        if gates is not None:
            if any(t is not None for t in (g, g_out, g_weight, o_weight)):
                raise ValueError("Low-rank gates replace g and g_out and require a separate output projection")
            if not isinstance(gates, tuple) or len(gates) != 4:
                raise ValueError("low_rank_gate_weights must be (f_a, f_b, g_a, g_b)")
            if hidden is None or hidden.ndim not in (2, 3) or hidden.shape[-1] <= 0:
                raise ValueError("Low-rank gates require hidden_states with shape [S, K] or [1, S, K]")
            width = hidden.shape[-1]
            check("hidden_states", hidden, (seq, width) if hidden.ndim == 2 else (1, seq, width))
            for name, weight in zip(("f_a", "f_b", "g_a", "g_b"), gates, strict=True):
                check(name, weight, (self.head_dim, width) if name.endswith("_a") else (hd, self.head_dim))
        elif g_out is not None:
            if hidden is not None or g_weight is not None:
                raise ValueError("g_out conflicts with hidden_states and g_proj_weight")
            check("g_out", g_out, shape)
        else:
            if hidden is None or g_weight is None:
                raise ValueError("Provide g_out or both hidden_states and g_proj_weight")
            if hidden.ndim not in (2, 3) or hidden.shape[-1] <= 0:
                raise ValueError("hidden_states must have shape [S, K] or [1, S, K] with K > 0")
            width = hidden.shape[-1]
            check("hidden_states", hidden, (seq, width) if hidden.ndim == 2 else (1, seq, width))
            check("g_proj_weight", g_weight, (hd, width))
        if o_weight is not None:
            if o_weight.ndim != 2 or o_weight.shape[0] <= 0:
                raise ValueError(f"o_proj_weight must have shape [N, {hd}] with N > 0")
            check("o_proj_weight", o_weight, (o_weight.shape[0], hd))
        wq, wk, wv, a_log, dt_bias, norm = params
        for name, weight in (("q_conv1d_weight", wq), ("k_conv1d_weight", wk), ("v_conv1d_weight", wv)):
            # Depthwise Conv1d may retain a singleton input channel.
            check(name, weight, (hd, 1, self.conv_size) if weight.ndim == 3 else (hd, self.conv_size))
        check("A_log", a_log, (self.num_heads,), torch.float32)
        check("dt_bias", dt_bias, (hd,), torch.float32)
        check("o_norm_weight", norm, (self.head_dim,))

    @_ordered_submission
    def _execute_fwd_950(
        self,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor | None,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor | None,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        *,
        cu_seqlens_tuple: tuple[int, ...] | None,
        save_mode_int: int,
        hidden_states2d: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        o_proj_weight: torch.Tensor | None = None,
        proj_block_rows: int = 1024,
        need_grad: bool = False,
        history: torch.Tensor | None = None,
        gate_weights: tuple[torch.Tensor, ...] = (),
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        tuple[torch.Tensor, ...],
    ]:
        device = q2d.device
        seq_len = int(q2d.shape[0])
        num_heads = self.num_heads
        proj_dim = num_heads * self.head_dim
        num_cubes = self._launch_cores(device)
        arena = self._bind_arena(device)
        dummies = self._get_dummies(device)
        is_cp = self.cp_size > 1

        if is_cp:
            local_cu, has_in_prefix, has_out_suffix, zero_trans = slice_global_cu_seqlens(
                cu_seqlens_tuple, seq_local=seq_len, cp_size=self.cp_size, cp_rank=self.cp_rank,
            )
        else:
            local_cu, has_in_prefix, has_out_suffix, zero_trans = cu_seqlens_tuple, False, False, True

        is_varlen = local_cu is not None
        if is_varlen:
            cu_t, ci_t, seq_num, total_chunks, seq_chunk_counts = arena.get_cu_ci_tensors(
                local_cu, self.chunk_size, device,
            )
            last_seg_start = int(local_cu[-2])
        else:
            cu_t, ci_t = dummies["cu"], dummies["ci"]
            seq_num = 1
            total_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
            seq_chunk_counts = None
            last_seg_start = 0

        # Optional fused pure-BF16 G Proj (runs on idle AICs concurrently with ShortConvSilu)
        g_proj_k_in = 0
        g_proj_extra_bufs: list[torch.Tensor] = []
        if hidden_states2d is not None and g_proj_weight is not None:
            hs2d = hidden_states2d.contiguous()
            wg = g_proj_weight.contiguous()
            g_out2d = torch.empty((seq_len, proj_dim), dtype=q2d.dtype, device=device)
            g_proj_k_in = int(hs2d.shape[1])
            g_proj_extra_bufs = [hs2d, wg]

        mids = ()
        gate_bufs = []
        if gate_weights:
            g2d = q2d.new_empty((seq_len, proj_dim))
            g_out2d = torch.empty_like(g2d)
            mids = (q2d.new_empty((seq_len, self.head_dim)), q2d.new_empty((seq_len, self.head_dim)))
            gate_bufs = [hidden_states2d.contiguous(), *(w.contiguous() for w in gate_weights), *mids]
        if g_out2d is None or g2d is None:
            raise ValueError("MegaKda requires both gates or their projections")

        # Optional fused pure-BF16 OutProj (token-block pipelined behind GatedRMSNorm)
        o_proj_blocks: tuple[Bf16ProjBlockSpec, ...] = ()
        o_proj_n_out = 0
        o_proj_extra_bufs: list[torch.Tensor] = []
        y_out_t: torch.Tensor | None = None
        if o_proj_weight is not None:
            wo = o_proj_weight.contiguous()
            o_proj_n_out = int(wo.shape[0])
            o_proj_blocks = _build_bf16_proj_blocks(seq_len, proj_block_rows)
            y_out_t = torch.empty((seq_len, o_proj_n_out), dtype=q2d.dtype, device=device)
            o_proj_extra_bufs = [wo, y_out_t]

        fold_beta = int(self.beta_mode == "channel")
        conv_history = None
        if history is not None:
            boundary = self.cp_rank * seq_len
            first = bisect_right(cu_seqlens_tuple, boundary) - 1
            conv_history = min(3, boundary - cu_seqlens_tuple[first])
        plan = build_kda950_fwd_plan(
            conv_history=conv_history,
            fold_beta=fold_beta,
            num_cubes=num_cubes,
            num_heads=num_heads,
            seq_len=seq_len,
            total_chunks=total_chunks,
            seq_num=seq_num,
            is_varlen=is_varlen,
            seq_chunk_counts=seq_chunk_counts,
            scale=self.scale,
            lower_bound=self.lower_bound,
            qk_norm_eps=self.qk_norm_eps,
            rms_norm_eps=self.rms_norm_eps,
            output_save=(save_mode_int == FS_SAVE_MODE_SAVE),
            head_groups=self.head_groups,
            a3_use_aiv_mover=self.a3_use_aiv_mover,
            store_final_state=False,
            g_proj_k_in=g_proj_k_in,
            low_rank_hidden=hidden_states2d.shape[1] if gate_weights else 0,
            o_proj_blocks=o_proj_blocks,
            o_proj_n_out=o_proj_n_out,
            cp_size=self.cp_size,
            cp_mode=self.cp_mode,
            state_spans=state_document_spans(cu_seqlens_tuple, seq_len, self.cp_rank) if is_cp else None,
            reduce_param_grads=self.reduce_param_grads,
            cp_rank=self.cp_rank,
            has_in_prefix=has_in_prefix,
            has_out_suffix=has_out_suffix,
            zero_trans=zero_trans,
            last_seg_start=last_seg_start,
        )

        runtime_u8, subtasks_i32, events_u8, diag_u8, gen_idx_t = self._get_plan_device_resources(plan, device)
        events_u8.zero_()

        keep_core_for_bwd = bool(need_grad and save_mode_int == FS_SAVE_MODE_SAVE)
        keep_cp_h0_for_bwd = bool(is_cp and need_grad and save_mode_int != FS_SAVE_MODE_SAVE)
        core_slices, core_bytes = _slice_saved_core_specs(seq_len, num_heads, total_chunks)
        scratch_slices, scratch_bytes = _slice_fwd_scratch_specs(seq_len, num_heads, plan.workspace_bytes)

        eph_total = align_up(scratch_bytes, 512)
        if not keep_core_for_bwd:
            core_eph_off = eph_total
            eph_total += align_up(core_bytes, 512)
        if not need_grad:
            ocore_eph_off = eph_total
            ocore_sz = seq_len * proj_dim * 2
            eph_total += align_up(ocore_sz, 512)
            orstd_eph_off = eph_total
            orstd_sz = seq_len * num_heads * 4
            eph_total += align_up(orstd_sz, 512)
        if is_cp:
            cp_hm_sz = num_heads * 128 * 256 * 4
            cp_tmpb_sz = num_heads * 128 * 128 * 4
            cp_conv_sz = num_heads * 3 * 3 * 128 * 2
            cp_h0_sz = seq_num * num_heads * 128 * 128 * 4
            cp_hm_off = eph_total
            eph_total += align_up(cp_hm_sz, 512)
            cp_tmpb_off = eph_total
            eph_total += align_up(cp_tmpb_sz, 512)
            if not need_grad:
                cp_conv_off = eph_total
                eph_total += align_up(cp_conv_sz, 512)
            if not keep_cp_h0_for_bwd:
                cp_h0_off = eph_total
                eph_total += align_up(cp_h0_sz, 512)
        eph = arena.reserve(eph_total, device)
        fwd_view_key = ("fwd", eph.data_ptr(), seq_len, num_heads, total_chunks, plan.workspace_bytes, keep_core_for_bwd, need_grad, is_cp, keep_cp_h0_for_bwd, seq_num)
        cached_views = arena.views.get(fwd_view_key)
        if cached_views is None:
            sv_c = tuple(eph[off:off + sz] for off, sz in scratch_slices)
            core_eph_c = None if keep_core_for_bwd else eph[core_eph_off:core_eph_off + core_bytes]
            ocore_eph_c = None if need_grad else eph[ocore_eph_off:ocore_eph_off + ocore_sz]
            orstd_eph_c = None if need_grad else eph[orstd_eph_off:orstd_eph_off + orstd_sz]
            if is_cp:
                cp_hm_c = eph[cp_hm_off:cp_hm_off + cp_hm_sz]
                cp_tmpb_c = eph[cp_tmpb_off:cp_tmpb_off + cp_tmpb_sz]
                cp_conv_eph_c = None if need_grad else eph[cp_conv_off:cp_conv_off + cp_conv_sz]
                cp_h0_eph_c = None if keep_cp_h0_for_bwd else eph[cp_h0_off:cp_h0_off + cp_h0_sz]
            else:
                cp_hm_c = cp_tmpb_c = cp_conv_eph_c = cp_h0_eph_c = None
            cached_views = (sv_c, core_eph_c, ocore_eph_c, orstd_eph_c, cp_hm_c, cp_tmpb_c, cp_conv_eph_c, cp_h0_eph_c)
            arena.remember(fwd_view_key, cached_views)
        sv, core_eph_c, ocore_eph_c, orstd_eph_c, cp_hm_c, cp_tmpb_c, cp_conv_eph_c, cp_h0_eph_c = cached_views

        if keep_core_for_bwd:
            core_arena = torch.empty((core_bytes,), dtype=torch.uint8, device=device)
        else:
            core_arena = core_eph_c
        cv = [core_arena[off:off + sz] for off, sz in core_slices]

        if need_grad:
            o_core_t = torch.empty((seq_len, proj_dim), dtype=q2d.dtype, device=device)
            o_rstd_t = torch.empty((seq_len, num_heads), dtype=torch.float32, device=device)
        else:
            o_core_t = ocore_eph_c
            o_rstd_t = orstd_eph_c
        out2d = torch.empty((seq_len, proj_dim), dtype=q2d.dtype, device=device)

        cp_extra_bufs: list[torch.Tensor] = []
        cp_conv_state_saved: torch.Tensor | None = None
        cp_h0_saved: torch.Tensor | None = None
        if is_cp:
            pool = FsCpShmemPool.get_buffers(num_heads, self.cp_group, device, plan.cp_policy)
            if need_grad:
                cp_conv_state_t = torch.empty((num_heads, 3, 3, 128), dtype=torch.bfloat16, device=device)
                cp_conv_state_saved = cp_conv_state_t
            else:
                cp_conv_state_t = cp_conv_eph_c
            if keep_cp_h0_for_bwd:
                cp_h0_t = torch.empty((seq_num, num_heads, 128, 128), dtype=torch.float32, device=device)
                cp_h0_saved = cp_h0_t
            else:
                cp_h0_t = cp_h0_eph_c
            cp_extra_bufs = [pool.send, pool.recv, cp_conv_state_t, cp_hm_c, cp_tmpb_c, cp_h0_t]

        buffers: list[torch.Tensor] = [
            subtasks_i32,
            q2d.contiguous(),
            k2d.contiguous(),
            v2d.contiguous(),
            g2d.contiguous(),
            self._unit_beta(seq_len, num_heads, device) if fold_beta else beta2d.contiguous(),
            g_out2d.contiguous(),
            w_conv_q.contiguous(),
            w_conv_k.contiguous(),
            w_conv_v.contiguous(),
            a_log.contiguous(),
            dt_bias.contiguous(),
            o_norm_weight.contiguous(),
            cu_t,
            ci_t,
            sv[0],   # 15: q_conv
            sv[1],   # 16: k_conv
            cv[0],   # 17: v_conv
            cv[6],   # 18: gk
            cv[7],   # 19: aqk
            cv[8],   # 20: akk
            cv[9],   # 21: w
            sv[2],   # 22: u
            cv[10],  # 23: qg
            cv[11],  # 24: kg
            sv[3],   # 25: qg_scaled
            cv[1],   # 26: q_hat
            cv[2],   # 27: k_hat
            cv[3],   # 28: q_rstd
            cv[4],   # 29: k_rstd
            cv[5],   # 30: beta_eff
            cv[13],  # 31: h
            cv[12],  # 32: v_new
            o_core_t,# 33: o_core
            out2d,   # 34: out (GatedRMSNorm output)
            o_rstd_t,# 35: o_rstd
            sv[4],   # 36: workspace
            *g_proj_extra_bufs,
            *o_proj_extra_bufs,
            *gate_bufs,
            *cp_extra_bufs,
        ]
        if fold_beta:
            buffers.append(beta2d.contiguous())
        if history is not None:
            buffers.append(history)
        launch_meta_u8 = self._get_launch_meta(plan, buffers, device)

        if is_cp:
            with FsCpShmemPool.submission(
                num_heads, self.cp_group, pool, "fwd", subtasks_i32, gen_idx_t, plan.cp_halo_gen_index,
            ):
                mega_kda_950_op(buffers, runtime_u8, events_u8, diag_u8, launch_meta_u8)
        else:
            mega_kda_950_op(buffers, runtime_u8, events_u8, diag_u8, launch_meta_u8)

        out_norm_for_bwd = out2d if (need_grad and o_proj_weight is not None) else None
        saved_core_ret = core_arena if keep_core_for_bwd else None
        return (
            (y_out_t if y_out_t is not None else out2d),
            out_norm_for_bwd,
            g_out2d,
            o_core_t,
            o_rstd_t,
            saved_core_ret,
            cp_conv_state_saved,
            cp_h0_saved,
            g2d,
            mids,
        )

    @_ordered_submission
    def _execute_bwd_950(
        self,
        d_out2d: torch.Tensor,
        q2d: torch.Tensor,
        k2d: torch.Tensor,
        v2d: torch.Tensor,
        g2d: torch.Tensor,
        beta2d: torch.Tensor,
        g_out2d: torch.Tensor,
        w_conv_q: torch.Tensor,
        w_conv_k: torch.Tensor,
        w_conv_v: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        o_core_t: torch.Tensor,
        o_rstd_t: torch.Tensor,
        saved_core_arena: torch.Tensor | None,
        *,
        cu_seqlens_tuple: tuple[int, ...] | None,
        save_mode_int: int,
        hidden_states2d: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        o_proj_weight: torch.Tensor | None = None,
        out_norm_t: torch.Tensor | None = None,
        cp_conv_state_saved: torch.Tensor | None = None,
        cp_h0_saved: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        gates: Sequence[torch.Tensor] = (),
    ) -> tuple[torch.Tensor | None, ...]:
        device = q2d.device
        seq_len = int(q2d.shape[0])
        num_heads = self.num_heads
        proj_dim = num_heads * self.head_dim
        num_cubes = self._launch_cores(device)
        arena = self._bind_arena(device)
        num_vecs = 2 * num_cubes
        dummies = self._get_dummies(device)
        is_cp = self.cp_size > 1

        if is_cp:
            local_cu, has_in_prefix, has_out_suffix, zero_trans = slice_global_cu_seqlens(
                cu_seqlens_tuple, seq_local=seq_len, cp_size=self.cp_size, cp_rank=self.cp_rank,
            )
        else:
            local_cu, has_in_prefix, has_out_suffix, zero_trans = cu_seqlens_tuple, False, False, True

        is_varlen = local_cu is not None
        if is_varlen:
            cu_t, ci_t, seq_num, total_chunks, seq_chunk_counts = arena.get_cu_ci_tensors(
                local_cu, self.chunk_size, device,
            )
            first_seg_end = int(local_cu[1])
        else:
            cu_t, ci_t = dummies["cu"], dummies["ci"]
            seq_num = 1
            total_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
            seq_chunk_counts = None
            first_seg_end = seq_len

        is_recompute = (save_mode_int != FS_SAVE_MODE_SAVE) or (saved_core_arena is None)
        fuse_o_proj = (o_proj_weight is not None and out_norm_t is not None)
        fuse_g_proj = (hidden_states2d is not None and g_proj_weight is not None)
        o_proj_n_out = int(o_proj_weight.shape[0]) if fuse_o_proj else 0
        g_proj_k_in = int(hidden_states2d.shape[1]) if fuse_g_proj else 0

        prefix_history = 0
        if has_in_prefix and cu_seqlens_tuple is not None:
            boundary = self.cp_rank * seq_len
            prefix_history = boundary - cu_seqlens_tuple[bisect_left(cu_seqlens_tuple, boundary) - 1]
        fold_beta = int(self.beta_mode == "channel")
        plan = build_kda950_bwd_plan(
            conv_history=min(prefix_history, 3) if history is not None else None,
            fold_beta=fold_beta,
            prefix_history=prefix_history,
            num_cubes=num_cubes,
            num_heads=num_heads,
            seq_len=seq_len,
            total_chunks=total_chunks,
            seq_num=seq_num,
            is_varlen=is_varlen,
            seq_chunk_counts=seq_chunk_counts,
            scale=self.scale,
            lower_bound=self.lower_bound,
            qk_norm_eps=self.qk_norm_eps,
            rms_norm_eps=self.rms_norm_eps,
            is_recompute=is_recompute,
            o_proj_n_out=o_proj_n_out,
            g_proj_k_in=g_proj_k_in,
            low_rank_hidden=hidden_states2d.shape[1] if gates else 0,
            head_groups=self.head_groups,
            cp_size=self.cp_size,
            cp_mode=self.cp_mode,
            state_spans=state_document_spans(cu_seqlens_tuple, seq_len, self.cp_rank) if is_cp else None,
            reduce_param_grads=self.reduce_param_grads,
            cp_rank=self.cp_rank,
            has_in_prefix=has_in_prefix,
            has_out_suffix=has_out_suffix,
            zero_trans=zero_trans,
            first_seg_end=first_seg_end,
            last_seg_start=int(local_cu[-2]) if is_varlen else 0,
        )

        runtime_u8, subtasks_i32, events_u8, diag_u8, gen_idx_t = self._get_plan_device_resources(plan, device)
        events_u8.zero_()

        core_slices, core_bytes = _slice_saved_core_specs(seq_len, num_heads, total_chunks)
        bwd_slices, bwd_bytes = _slice_bwd_scratch_specs(
            seq_len, num_heads, total_chunks, num_vecs, plan.workspace_bytes
        )
        eph_total = align_up(bwd_bytes, 512)
        if is_recompute:
            recomp_off = eph_total
            eph_total += align_up(core_bytes, 512)
        if is_cp:
            cp_dhm_sz = num_heads * 128 * 256 * 4
            cp_tmpb_sz = num_heads * 128 * 128 * 4
            cp_dht_sz = seq_num * num_heads * 128 * 128 * 2
            cp_dhm_off = eph_total
            eph_total += align_up(cp_dhm_sz, 512)
            cp_tmpb_off = eph_total
            eph_total += align_up(cp_tmpb_sz, 512)
            cp_dht_off = eph_total
            eph_total += align_up(cp_dht_sz, 512)
        eph = arena.reserve(eph_total, device)
        bwd_view_key = ("bwd", eph.data_ptr(), seq_len, num_heads, total_chunks, num_vecs, plan.workspace_bytes, is_recompute, is_cp, seq_num)
        cached_bviews = arena.views.get(bwd_view_key)
        if cached_bviews is None:
            bwd_arena_c = eph[:bwd_bytes]
            bv_c = tuple(bwd_arena_c[off:off + sz] for off, sz in bwd_slices)
            if is_recompute:
                recomp_arena_c = eph[recomp_off:recomp_off + core_bytes]
                recomp_cv_c = tuple(recomp_arena_c[off:off + sz] for off, sz in core_slices)
            else:
                recomp_cv_c = None
            if is_cp:
                cp_dhm_c = eph[cp_dhm_off:cp_dhm_off + cp_dhm_sz]
                cp_tmpb_c = eph[cp_tmpb_off:cp_tmpb_off + cp_tmpb_sz]
                cp_dht_c = eph[cp_dht_off:cp_dht_off + cp_dht_sz]
            else:
                cp_dhm_c = cp_tmpb_c = cp_dht_c = None
            cached_bviews = (bv_c, recomp_cv_c, cp_dhm_c, cp_tmpb_c, cp_dht_c)
            arena.remember(bwd_view_key, cached_bviews)
        bv, recomp_cv_c, cp_dhm_c, cp_tmpb_c, cp_dht_c = cached_bviews
        if is_recompute:
            cv = recomp_cv_c
        else:
            cv = [saved_core_arena[off:off + sz] for off, sz in core_slices]

        # Output gradients
        dq_out = torch.empty_like(q2d, memory_format=torch.contiguous_format)
        dk_out = torch.empty_like(k2d, memory_format=torch.contiguous_format)
        dv_out = torch.empty_like(v2d, memory_format=torch.contiguous_format)
        dg_out = torch.empty_like(g2d, memory_format=torch.contiguous_format)
        dbeta_out = torch.empty_like(beta2d, memory_format=torch.contiguous_format)
        dg_norm_out = torch.empty((seq_len, proj_dim), dtype=q2d.dtype, device=device)
        dw_conv_q = torch.empty_like(w_conv_q, memory_format=torch.contiguous_format)
        dw_conv_k = torch.empty_like(w_conv_k, memory_format=torch.contiguous_format)
        dw_conv_v = torch.empty_like(w_conv_v, memory_format=torch.contiguous_format)
        d_a_log = torch.empty_like(a_log, memory_format=torch.contiguous_format)
        d_dt_bias = torch.empty_like(dt_bias, memory_format=torch.contiguous_format)
        d_o_norm_w = torch.empty_like(o_norm_weight, memory_format=torch.contiguous_format)

        d_out_c = d_out2d.contiguous()
        o_proj_extra_bufs: list[torch.Tensor] = []
        d_w_o: torch.Tensor | None = None
        if fuse_o_proj:
            d_out_norm_buf = torch.empty((seq_len, proj_dim), dtype=q2d.dtype, device=device)
            d_w_o = torch.empty_like(o_proj_weight, memory_format=torch.contiguous_format)
            o_proj_extra_bufs = [d_out_c, o_proj_weight.contiguous(), out_norm_t.contiguous(), d_w_o]
        else:
            d_out_norm_buf = d_out_c

        g_proj_extra_bufs: list[torch.Tensor] = []
        d_x_g: torch.Tensor | None = None
        d_w_g: torch.Tensor | None = None
        if fuse_g_proj:
            d_x_g = torch.empty_like(hidden_states2d, memory_format=torch.contiguous_format)
            d_w_g = torch.empty_like(g_proj_weight, memory_format=torch.contiguous_format)
            g_proj_extra_bufs = [hidden_states2d.contiguous(), g_proj_weight.contiguous(), d_x_g, d_w_g]

        gate_bufs = []
        gate_grads = []
        if gates:
            # Match the plan's X, four weights, two intermediates, four dW, two dX and two dMid.
            x = hidden_states2d.contiguous()
            gate_grads = [torch.empty_like(w, memory_format=torch.contiguous_format) for w in gates[:4]]
            dx_f, dx_g = torch.empty_like(x), torch.empty_like(x)
            gate_bufs = [x, *(t.contiguous() for t in gates), *gate_grads, dx_f, dx_g,
                         torch.empty_like(gates[4]), torch.empty_like(gates[5])]

        cp_extra_bufs: list[torch.Tensor] = []
        if is_cp:
            pool = FsCpShmemPool.get_buffers(num_heads, self.cp_group, device, plan.cp_policy)
            cp_conv_buf = cp_conv_state_saved.contiguous() if cp_conv_state_saved is not None else dummies["pad512"]
            cp_h0_buf = cp_h0_saved.contiguous() if cp_h0_saved is not None else dummies["pad512"]
            cp_extra_bufs = [pool.send, pool.recv, cp_conv_buf, cp_dhm_c, cp_tmpb_c, cp_dht_c, cp_h0_buf]

        buffers: list[torch.Tensor] = [
            subtasks_i32,
            q2d.contiguous(),
            k2d.contiguous(),
            v2d.contiguous(),
            g2d.contiguous(),
            self._unit_beta(seq_len, num_heads, device) if fold_beta else beta2d.contiguous(),
            g_out2d.contiguous(),
            w_conv_q.contiguous(),
            w_conv_k.contiguous(),
            w_conv_v.contiguous(),
            a_log.contiguous(),
            dt_bias.contiguous(),
            o_norm_weight.contiguous(),
            cu_t,
            ci_t,
            d_out_norm_buf,          # 15: d_out_norm
            o_core_t.contiguous(),  # 16: o_core
            o_rstd_t.contiguous(),  # 17: o_rstd
            *cv,                     # 18..31: v_conv .. h
            *bv,                     # 32..43: d_o_core .. workspace
            dq_out,                  # 44
            dk_out,                  # 45
            dv_out,                  # 46
            dg_out,                  # 47
            dbeta_out,               # 48
            dg_norm_out,             # 49
            dw_conv_q,               # 50
            dw_conv_k,               # 51
            dw_conv_v,               # 52
            d_a_log,                 # 53
            d_dt_bias,               # 54
            d_o_norm_w,              # 55
            *o_proj_extra_bufs,      # optional 56..59
            *g_proj_extra_bufs,      # optional 60..63
            *gate_bufs,
            *cp_extra_bufs,
        ]
        if fold_beta:
            buffers.append(beta2d.contiguous())
        # The stateful task replaces its private prefix with the input
        # gradient. Keep the saved history intact for repeated backward.
        d_history = None
        if history is not None:
            d_history = history.clone()
            buffers.append(d_history)
        launch_meta_u8 = self._get_launch_meta(plan, buffers, device)

        if is_cp:
            with FsCpShmemPool.submission(
                num_heads, self.cp_group, pool, "bwd", subtasks_i32, gen_idx_t, plan.cp_halo_gen_index,
            ):
                mega_kda_950_op(buffers, runtime_u8, events_u8, diag_u8, launch_meta_u8)
        else:
            mega_kda_950_op(buffers, runtime_u8, events_u8, diag_u8, launch_meta_u8)

        if gates:
            # Both branches share the same hidden input. Its other contributions remain with autograd.
            d_x_g = dx_f.add_(dx_g)

        return (
            dq_out,
            dk_out,
            dv_out,
            None if gates else dg_out,
            dbeta_out,
            None if fuse_g_proj or gates else dg_norm_out,
            dw_conv_q,
            dw_conv_k,
            dw_conv_v,
            d_a_log,
            d_dt_bias,
            d_o_norm_w,
            d_x_g,
            d_w_g,
            d_w_o,
            d_history,
            *gate_grads,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        beta: torch.Tensor,
        g_out: torch.Tensor | None = None,
        *,
        cu_seqlens: torch.Tensor | Sequence[int] | None = None,
        save_mode: str | None = None,
        hidden_states: torch.Tensor | None = None,
        g_proj_weight: torch.Tensor | None = None,
        o_proj_weight: torch.Tensor | None = None,
        proj_block_rows: int = 1024,
        low_rank_gate_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        initial_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if q.ndim not in (2, 3):
            raise ValueError("q must have shape [S, H*D] or [1, S, H*D]")
        if q.shape[-2] == 0 and initial_state is None:
            raise ValueError("q sequence length must be positive")
        params = (
            self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight,
            self.A_log, self.dt_bias, self.o_norm_weight,
        )
        self._validate_inputs(q, k, v, g, beta, g_out, hidden_states, g_proj_weight, o_proj_weight,
                              params, low_rank_gate_weights)
        gate_weights = low_rank_gate_weights or ()
        is_3d = q.ndim == 3
        if is_3d:
            if q.shape[0] != 1:
                raise ValueError(f"MegaKda 950DT expects batch=1 for 3D inputs, got shape {tuple(q.shape)}")
            q2d, k2d, v2d = q.squeeze(0), k.squeeze(0), v.squeeze(0)
            g2d = g.squeeze(0) if g is not None else None
            beta2d = beta.squeeze(0)
            g_out2d = g_out.squeeze(0) if g_out is not None else None
            hs2d = hidden_states.squeeze(0) if (hidden_states is not None and hidden_states.ndim == 3) else hidden_states
        else:
            q2d, k2d, v2d, g2d, beta2d, g_out2d = q, k, v, g, beta, g_out
            hs2d = hidden_states.squeeze(0) if (hidden_states is not None and hidden_states.ndim == 3) else hidden_states
        seq_len = int(q2d.shape[0])
        cu_tuple = self._normalize_cu_seqlens(cu_seqlens, seq_len, allow_empty=initial_state is not None)
        history = None
        if initial_state is not None:
            bounds = cu_tuple if cu_tuple is not None else (0, seq_len * self.cp_size)
            history, cu_tuple = self._conv_history(initial_state, bounds, q2d)
        sources = (q2d, k2d, v2d, g2d, beta2d, g_out2d, hs2d, *params,
                   g_proj_weight, o_proj_weight, history, *gate_weights)
        need_grad = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in sources)
        mode_int = resolve_save_mode(save_mode if save_mode is not None else self.save_mode, need_grad=need_grad)
        if not seq_len:
            # All documents are empty. Preserve zero gradients even for a NaN padding row.
            width = o_proj_weight.shape[0] if o_proj_weight is not None else q.shape[-1]
            zero = sum(t.reshape(-1)[:0].sum().to(q.dtype) for t in sources if t is not None)
            return q.new_empty((*q.shape[:-1], width)) + zero

        if need_grad:
            out2d = _MegaKda950AutogradFn.apply(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                *params,
                hs2d, g_proj_weight, o_proj_weight,
                self, cu_tuple, mode_int, int(proj_block_rows), history, *gate_weights,
            )
        else:
            out2d, *_ = self._execute_fwd_950(
                q2d, k2d, v2d, g2d, beta2d, g_out2d,
                *params,
                cu_seqlens_tuple=cu_tuple,
                save_mode_int=mode_int,
                hidden_states2d=hs2d,
                g_proj_weight=g_proj_weight,
                o_proj_weight=o_proj_weight,
                proj_block_rows=int(proj_block_rows),
                need_grad=False,
                history=history,
                gate_weights=gate_weights,
            )
        return out2d.unsqueeze(0) if is_3d else out2d

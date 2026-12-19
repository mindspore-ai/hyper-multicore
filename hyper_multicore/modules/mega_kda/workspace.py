# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Exact Python mirror of fs_bwd_cache_layout.h for flashserve-backed MegaKda."""
from __future__ import annotations

FS_SAVE_MODE_INFER = 0
FS_SAVE_MODE_RECOMPUTE = 1
FS_SAVE_MODE_SAVE = 2

FS_ALIGN_BYTES = 512
P1_CORE_WORKSPACE_BYTES = 0x98000  # 608 KiB per logical core
FS_CP_MAX_SCAN_ROUNDS = 5
FS_CP_SIG_STRIDE_INTS = 16
FS_CP_SIG_COUNT = 64


def align_up(num_bytes: int, align: int = FS_ALIGN_BYTES) -> int:
    return (num_bytes + align - 1) & ~(align - 1)


def resolve_save_mode(save_mode: str | int | None, need_grad: bool) -> int:
    if not need_grad:
        return FS_SAVE_MODE_INFER
    if isinstance(save_mode, int):
        if save_mode not in (FS_SAVE_MODE_RECOMPUTE, FS_SAVE_MODE_SAVE):
            raise ValueError(f"Unsupported integer save_mode={save_mode} for training")
        return save_mode
    mode = (save_mode or "save").strip().lower()
    if mode == "save":
        return FS_SAVE_MODE_SAVE
    if mode == "recompute":
        return FS_SAVE_MODE_RECOMPUTE
    raise ValueError(f"Unsupported save_mode={save_mode!r}; expected save or recompute")


def compute_cp_comm_bytes(num_heads: int) -> tuple[int, int]:
    """Return (send_bytes, recv_bytes) matching ComputeFsCpCommLayout in C++."""
    mat_bytes = align_up(num_heads * 128 * 128 * 4)
    halo_bytes = align_up(3 * num_heads * 3 * 128 * 4)
    param_floats = ((3 * num_heads * 128 * 4 + num_heads + num_heads * 128 + 128 + 383) // 384) * 384
    param_bytes = align_up(param_floats * 4)
    sig_count = 64 + (FS_CP_MAX_SCAN_ROUNDS + 1) * 2 * num_heads + FS_CP_MAX_SCAN_ROUNDS * 64
    sig_bytes = align_up(sig_count * FS_CP_SIG_STRIDE_INTS * 4)
    send_total = 2 * mat_bytes + halo_bytes + param_bytes
    recv_total = FS_CP_MAX_SCAN_ROUNDS * (2 * mat_bytes) + mat_bytes + halo_bytes + FS_CP_MAX_SCAN_ROUNDS * param_bytes + sig_bytes
    return send_total, recv_total


def compute_bwd_cache_bytes(
    seq_len: int, num_heads: int, total_chunks: int, save_mode: int, cp_size: int = 1
) -> int:
    """Return required bwd_cache bytes matching ComputeFsBwdCacheLayout in C++."""
    if save_mode == FS_SAVE_MODE_INFER:
        return 0
    hs = num_heads * seq_len
    b128_bf16 = align_up(hs * 128 * 2)
    b128_fp32 = align_up(hs * 128 * 4)
    b64_bf16 = align_up(hs * 64 * 2)
    b1_fp32 = align_up(hs * 4)
    b_h = align_up(total_chunks * num_heads * 128 * 128 * 2)

    total = (
        3 * b128_bf16   # qNorm, kNorm, vConv
        + 2 * b1_fp32   # qRstd, kRstd
        + b128_bf16     # gHm
        + b1_fp32       # betaEff (FP32)
        + b64_bf16      # aqk
        + b64_bf16      # akk
        + b_h           # h
        + b128_bf16     # vNew
        + b128_bf16     # oAttn
        + b1_fp32       # oRstd
    )
    if save_mode == FS_SAVE_MODE_SAVE:
        total += b128_fp32 + 3 * b128_bf16  # gk, w, qg, kg
    if cp_size > 1:
        total += align_up(num_heads * 128 * 128 * 4)        # cpTransM
        total += align_up(num_heads * 3 * 3 * 128 * 2)      # cpConvState
    return total

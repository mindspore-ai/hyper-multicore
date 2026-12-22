# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Host-side byte layout helpers for MegaKDA backward cache and CP SHMEM buffers."""
from __future__ import annotations

FS_SAVE_MODE_INFER = 0
FS_SAVE_MODE_RECOMPUTE = 1
FS_SAVE_MODE_SAVE = 2

FS_ALIGN_BYTES = 512
P1_CORE_WORKSPACE_BYTES = 0x98000  # 608 KiB per logical core
FS_CP_MAX_SCAN_ROUNDS = 8        # covers CP=2..8 direct-AG (8 slots) and up to CP=128 (7 rounds)
FS_CP_SIG_STRIDE_INTS = 16       # 64B cache-line per signal slot
FS_CP_MAX_PARAM_WORKERS = 64     # 64 AIVs on Ascend 950DT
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
    """Return (send_bytes, recv_bytes) matching ComputeKda950CpCommLayout(H) byte-for-byte."""
    if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
        raise ValueError(f"num_heads must be a positive integer, got {num_heads!r}")
    mat_bytes = align_up(num_heads * 128 * 128 * 4)
    halo_bytes = align_up(num_heads * 3 * 3 * 128 * 4)
    raw_param_f = max(3 * num_heads * 128 * 4 + num_heads + num_heads * 128 + 128, num_heads * 1856)
    param_floats = (raw_param_f + 511) & ~511
    param_bytes = align_up(param_floats * 4)

    # commSend: sendM0 + sendM1 + sendB + sendHalo + sendParam
    send_total = 3 * mat_bytes + halo_bytes + param_bytes

    # commRecv: 2 direction halves (fwd/bwd); each half has 2 banks (gen & 1) + per-slot signals
    bank_stride = (
        FS_CP_MAX_SCAN_ROUNDS * 2 * mat_bytes
        + mat_bytes
        + halo_bytes
        + FS_CP_MAX_SCAN_ROUNDS * param_bytes
    )
    sig_slots = (
        (6 + 4 * FS_CP_MAX_SCAN_ROUNDS) * num_heads
        + 2 * FS_CP_MAX_SCAN_ROUNDS * FS_CP_MAX_PARAM_WORKERS
    )
    half_sig_bytes = align_up(sig_slots * FS_CP_SIG_STRIDE_INTS * 4)
    half_stride = 2 * bank_stride + half_sig_bytes
    recv_total = 2 * half_stride
    return send_total, recv_total


def compute_bwd_cache_bytes(
    seq_len: int, num_heads: int, total_chunks: int, save_mode: int, cp_size: int = 1
) -> int:
    """Return required bwd_cache bytes matching device-side cache layout."""
    if save_mode == FS_SAVE_MODE_INFER:
        return 0
    if save_mode not in (FS_SAVE_MODE_RECOMPUTE, FS_SAVE_MODE_SAVE):
        raise ValueError(f"Unsupported save_mode={save_mode}")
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

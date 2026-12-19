# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Heterogeneous AIMIX schedule planner and KdaFsSubtaskRecord packer for HyperMegaKda (CP=1 & CP=16)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import struct
import torch

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import MixGroupScheduleBuilder

SUBTASK_STRIDE_BYTES = 128
RECORD_FMT = "<4IQ8I3fI2If3I"
assert struct.calcsize(RECORD_FMT) == 96

KDA_FS_FLAG_BETA_SIGMOID     = 1 << 0
KDA_FS_FLAG_USE_INIT_STATE   = 1 << 1
KDA_FS_FLAG_STORE_FINAL_ST   = 1 << 2
KDA_FS_FLAG_HAS_CONV_STATE   = 1 << 3
KDA_FS_FLAG_STORE_FINAL_CV   = 1 << 4
KDA_FS_FLAG_HAS_DHT          = 1 << 5
KDA_FS_FLAG_STORE_DH0        = 1 << 6
KDA_FS_FLAG_CP_HAS_IN_PREFIX = 1 << 7
KDA_FS_FLAG_CP_HAS_OUT_SUFF  = 1 << 8
KDA_FS_FLAG_CP_ZERO_TRANS    = 1 << 9

KDA_FS_CP_ROUND_SHIFT   = 0xFF
KDA_FS_CP_ROUND_BARRIER = 0xFE
KDA_FS_CP_ROUND_BWD_BIT = 0x10000

FAST_DEPENDENCY_POLL_INTERVAL_US = 1


def pack_fs_subtask_record(
    *,
    op_kind: int,
    head_offset: int,
    head_count: int,
    total_heads: int,
    workspace_byte_offset: int = 0,
    seq_len: int,
    batch: int = 1,
    seq_num: int = 1,
    total_chunks: int,
    is_varlen: int = 0,
    output_mode: int = 3,
    use_exp2: int = 1,
    has_dt_bias: int = 1,
    lower_bound: float = -5.0,
    scale: float = 0.08838834764831845,
    epsilon: float = 1e-6,
    aiv_elems: int = 0,
    flags: int = 0,
    save_mode: int = 0,
    norm_eps: float = 1e-5,
    cp_size: int = 1,
    cp_rank: int = 0,
    cp_round: int = 0,
) -> bytes:
    raw = struct.pack(
        RECORD_FMT,
        op_kind, head_offset, head_count, total_heads,
        workspace_byte_offset,
        seq_len, batch, seq_num, total_chunks,
        is_varlen, output_mode, use_exp2, has_dt_bias,
        float(lower_bound), float(scale), float(epsilon),
        aiv_elems, flags, save_mode, float(norm_eps),
        cp_size, cp_rank, cp_round,
    )
    return raw + b"\x00" * (SUBTASK_STRIDE_BYTES - len(raw))


@dataclass(frozen=True)
class FwdScheduleArtifact:
    tiling_table: torch.Tensor
    runtime_config: torch.Tensor
    event_capacity: int
    num_cube_cores: int
    head_groups: int


_PLAN_CACHE_MAX = 64
_PLAN_CACHE: OrderedDict[tuple, FwdScheduleArtifact] = OrderedDict()
_BWD_PLAN_CACHE: OrderedDict[tuple, FwdScheduleArtifact] = OrderedDict()


def _cp_scan_rounds(cp_size: int) -> int:
    if cp_size <= 1:
        return 0
    if cp_size & (cp_size - 1) != 0:
        raise ValueError(f"cp_size must be a power of 2, got {cp_size}")
    return int(math.log2(cp_size))


def _set_fast_poll_interval(cfg) -> None:
    """Use 1 us event polling instead of the 50/150 us runtime default."""
    for tid in range(int(cfg.task_num)):
        cfg.all_tasks[tid].dependency_poll_interval_us = FAST_DEPENDENCY_POLL_INTERVAL_US


def build_fwd_schedule(
    *,
    num_cube_cores: int,
    num_heads: int,
    seq_len: int,
    seq_num: int,
    total_chunks: int,
    is_varlen: bool,
    save_mode: int,
    flags: int,
    lower_bound: float,
    scale: float,
    qk_eps: float,
    norm_eps: float,
    head_groups: int,
    device: torch.device,
    cp_size: int = 1,
    cp_rank: int = 0,
    mm_g_tiling: bytes | None = None,
) -> FwdScheduleArtifact:
    """Build or fetch cached forward AIMIX schedule (CP=1 and CP>1 PrefixSum SHMEM v1.8.0)."""
    eff_groups = 2 if (head_groups >= 2 and num_heads >= 4 and num_heads % 2 == 0) else 1
    key = (
        num_cube_cores, num_heads, seq_len, seq_num, total_chunks,
        int(is_varlen), save_mode, flags,
        round(lower_bound, 6), round(scale, 8), round(qk_eps, 9), round(norm_eps, 9),
        eff_groups, cp_size, cp_rank, str(device), mm_g_tiling,
    )
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        _PLAN_CACHE.move_to_end(key)
        return cached

    p1_output_mode = 3 if save_mode == 0 else save_mode
    all_cores = list(range(num_cube_cores))
    all_vecs = list(range(2 * num_cube_cores))

    common = dict(
        head_offset=0, head_count=num_heads, total_heads=num_heads,
        workspace_byte_offset=0, seq_len=seq_len, batch=1, seq_num=seq_num,
        total_chunks=total_chunks, is_varlen=int(is_varlen),
        output_mode=p1_output_mode, use_exp2=1, has_dt_bias=1,
        lower_bound=lower_bound, scale=scale, epsilon=qk_eps,
        flags=flags, save_mode=save_mode, norm_eps=norm_eps,
        cp_size=cp_size, cp_rank=cp_rank,
    )

    tiling_buf = bytearray()
    b = MixGroupScheduleBuilder(num_cube_cores)

    def add_rec(op_kind: int, **overrides) -> int:
        off = len(tiling_buf)
        kw = dict(common)
        kw.update(overrides)
        tiling_buf.extend(pack_fs_subtask_record(op_kind=op_kind, **kw))
        return off

    def add_mm_rec(mm_kind: int, mm_bytes: bytes) -> int:
        off = len(tiling_buf)
        tiling_buf.extend(struct.pack("<Q", mm_kind))
        tiling_buf.extend(mm_bytes)
        rem = len(tiling_buf) & 31
        if rem:
            tiling_buf.extend(b"\x00" * (32 - rem))
        return off

    if mm_g_tiling is not None:
        # Run g_proj MatMulV3 (NT) on 24 AIC concurrently with Wave 0 (CP halo) + Wave 1 (Conv) on 48 AIV.
        # Queued on all 24 AICs ahead of P1 (MIX), so AIC FIFO + P1's ev_p1 barrier guarantee g_out is
        # globally visible in GM well before TASK_KDA_NORM reads it.
        b.add_cube_task_group(
            all_cores, TaskType.TASK_MATMUL,
            dependent_event=EVENT_INVALID_ID,
            trigger_event=EVENT_INVALID_ID,
            tiling_data_offset=add_mm_rec(1, mm_g_tiling),
        )

    ev_prev = EVENT_INVALID_ID
    if cp_size > 1:
        # Wave 0: Parallel 48-AIV SHMEM 3-token conv halo
        ev_halo = b.alloc_event()
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_FS_CP_CONV_HALO,
            trigger_event=ev_halo, tiling_data_offset=add_rec(20),
        )
        ev_prev = ev_halo

    # Wave 1: ShortConv + SiLU + L2Norm + Repack (48 AIV)
    conv_flags = flags | (KDA_FS_FLAG_HAS_CONV_STATE if (cp_size > 1 and (flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX)) else 0)
    ev_conv = b.alloc_event()
    b.add_vector_task_group(
        all_vecs, TaskType.TASK_KDA_CONV,
        dependent_event=ev_prev, trigger_event=ev_conv,
        tiling_data_offset=add_rec(4, flags=conv_flags),
    )

    # Wave 2: P1 FwdPrepare (24 MIX)
    ev_p1 = b.alloc_event()
    b.add_mix_task_group(
        all_cores, TaskType.TASK_KDA_FS_FWD_PREPARE,
        dependent_event=ev_conv, trigger_event=ev_p1,
        tiling_data_offset=add_rec(0),
    )

    # Wave 3: P2 FwdH / CP Summary + Fused PrefixSum Scan
    if cp_size == 1:
        ev_p2 = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_H,
            dependent_event=ev_p1, trigger_event=ev_p2,
            tiling_data_offset=add_rec(1),
        )
    else:
        _cp_scan_rounds(cp_size)  # validate power-of-2
        has_in_prefix = bool(flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX)
        zero_trans = bool(flags & KDA_FS_FLAG_CP_ZERO_TRANS)
        # Last rank with incoming prefix never sends in Fwd Scan and always replays via Pass 2.
        is_last_skip = ((cp_rank + 1) == cp_size) and has_in_prefix

        if is_last_skip:
            ev_scan_in = ev_p1
        elif not zero_trans:
            # Interior spanning rank (seq_num == 1): fused (B_r, M_r) summary replaces Pass 1 + Transition!
            ev_tr = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_CP_TRANSITION,
                dependent_event=ev_p1, trigger_event=ev_tr,
                tiling_data_offset=add_rec(27),
            )
            ev_scan_in = ev_tr
        else:
            # Rank 0 or varlen reset rank: Pass 1 computes final_state (and arena.h/vNew on rank 0),
            # then fast AIV-only zero-transition packs (M_r=0, B_r=final_state).
            p2_p1_flags = (flags & ~KDA_FS_FLAG_USE_INIT_STATE) | KDA_FS_FLAG_STORE_FINAL_ST
            ev_p2_1 = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_FWD_H,
                dependent_event=ev_p1, trigger_event=ev_p2_1,
                tiling_data_offset=add_rec(1, flags=p2_p1_flags),
            )
            ev_tr = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_CP_TRANSITION,
                dependent_event=ev_p2_1, trigger_event=ev_tr,
                tiling_data_offset=add_rec(21),
            )
            ev_scan_in = ev_tr

        # Wave 4: Single-wave fused SHMEM PrefixSum + Exclusive Shift (24 MIX)
        ev_scan = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
            dependent_event=ev_scan_in, trigger_event=ev_scan,
            tiling_data_offset=add_rec(28),
        )
        ev_p2 = ev_scan

        # Wave 5: Pass 2 P2(initial_state = cpInitState) on ranks with incoming prefix
        if cp_rank > 0 and has_in_prefix:
            p2_p2_flags = (flags & ~KDA_FS_FLAG_STORE_FINAL_ST) | KDA_FS_FLAG_USE_INIT_STATE
            if flags & KDA_FS_FLAG_STORE_FINAL_ST:
                p2_p2_flags |= KDA_FS_FLAG_STORE_FINAL_ST
            ev_p2_2 = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_FWD_H,
                dependent_event=ev_scan, trigger_event=ev_p2_2,
                tiling_data_offset=add_rec(19, flags=p2_p2_flags),
            )
            ev_p2 = ev_p2_2

    # Epilogue: P3 + GatedRMSNorm (with 2-group C-V overlap when eff_groups == 2)
    if eff_groups == 1:
        ev_p3 = b.alloc_event()
        b.add_cube_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
            dependent_event=ev_p2, trigger_event=ev_p3,
            tiling_data_offset=add_rec(2),
        )
        ev_norm = b.alloc_event() if cp_size > 1 else EVENT_INVALID_ID
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_NORM,
            dependent_event=ev_p3, trigger_event=ev_norm,
            tiling_data_offset=add_rec(5),
        )
    else:
        half_h = num_heads // 2
        ev_p3_g0 = b.alloc_event()
        ev_p3_g1 = b.alloc_event()
        b.add_cube_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
            dependent_event=ev_p2, trigger_event=ev_p3_g0,
            tiling_data_offset=add_rec(2, head_offset=0, head_count=half_h),
        )
        b.add_cube_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
            dependent_event=ev_p2, trigger_event=ev_p3_g1,
            tiling_data_offset=add_rec(2, head_offset=half_h, head_count=half_h),
        )
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_NORM,
            dependent_event=ev_p3_g0,
            tiling_data_offset=add_rec(5, head_offset=0, head_count=half_h),
        )
        ev_norm = b.alloc_event() if cp_size > 1 else EVENT_INVALID_ID
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_NORM,
            dependent_event=ev_p3_g1, trigger_event=ev_norm,
            tiling_data_offset=add_rec(5, head_offset=half_h, head_count=half_h),
        )

    if cp_size > 1:
        # Final SHMEM completion barrier before exit so comm_recv_buf is safe for next launch
        b.add_vector_task_group(
            [0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
            dependent_event=ev_norm,
            tiling_data_offset=add_rec(26, cp_round=KDA_FS_CP_ROUND_BARRIER),
        )

    cfg = b.finalize()
    _set_fast_poll_interval(cfg)
    cfg_bytes = serialize_runtime_config(cfg)
    artifact = FwdScheduleArtifact(
        tiling_table=torch.frombuffer(tiling_buf, dtype=torch.uint8).to(device),
        runtime_config=torch.frombuffer(bytearray(cfg_bytes), dtype=torch.uint8).to(device),
        event_capacity=int(cfg.event_capacity),
        num_cube_cores=num_cube_cores,
        head_groups=eff_groups,
    )
    _PLAN_CACHE[key] = artifact
    while len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
        _PLAN_CACHE.popitem(last=False)
    return artifact


def build_bwd_schedule(
    *,
    num_cube_cores: int,
    num_heads: int,
    seq_len: int,
    seq_num: int,
    total_chunks: int,
    is_varlen: bool,
    save_mode: int,
    flags: int,
    lower_bound: float,
    scale: float,
    qk_eps: float,
    norm_eps: float,
    device: torch.device,
    cp_size: int = 1,
    cp_rank: int = 0,
    mm_dxg_tiling: bytes | None = None,
    mm_dwg_tiling: bytes | None = None,
    mm_dwo_tiling: bytes | None = None,
) -> FwdScheduleArtifact:
    """Build or fetch cached backward AIMIX schedule (CP=1 and CP>1 SuffixSum SHMEM v1.8.0)."""
    key = (
        num_cube_cores, num_heads, seq_len, seq_num, total_chunks,
        int(is_varlen), save_mode, flags,
        round(lower_bound, 6), round(scale, 8), round(qk_eps, 9), round(norm_eps, 9),
        cp_size, cp_rank, str(device), mm_dxg_tiling, mm_dwg_tiling, mm_dwo_tiling,
    )
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        _BWD_PLAN_CACHE.move_to_end(key)
        return cached

    all_cores = list(range(num_cube_cores))
    all_vecs = list(range(2 * num_cube_cores))
    num_vecs = len(all_vecs)
    is_recompute = (save_mode == 1)
    explicit_store_dh0 = bool(flags & KDA_FS_FLAG_STORE_DH0)

    common = dict(
        head_offset=0, head_count=num_heads, total_heads=num_heads,
        workspace_byte_offset=0, seq_len=seq_len, batch=1, seq_num=seq_num,
        total_chunks=total_chunks, is_varlen=int(is_varlen),
        output_mode=save_mode, use_exp2=1, has_dt_bias=1,
        lower_bound=lower_bound, scale=scale, epsilon=qk_eps,
        aiv_elems=num_vecs, flags=flags, save_mode=save_mode, norm_eps=norm_eps,
        cp_size=cp_size, cp_rank=cp_rank,
    )

    tiling_buf = bytearray()
    b = MixGroupScheduleBuilder(num_cube_cores)

    def add_rec(op_kind: int, **overrides) -> int:
        off = len(tiling_buf)
        kw = dict(common)
        kw.update(overrides)
        tiling_buf.extend(pack_fs_subtask_record(op_kind=op_kind, **kw))
        return off

    def add_mm_rec(mm_kind: int, mm_bytes: bytes) -> int:
        off = len(tiling_buf)
        tiling_buf.extend(struct.pack("<Q", mm_kind))
        tiling_buf.extend(mm_bytes)
        rem = len(tiling_buf) & 31
        if rem:
            tiling_buf.extend(b"\x00" * (32 - rem))
        return off

    # Wave 1: GatedRMSNormBwd (48 AIV) || optional dW_o = dY^T @ o_core (24 AIC MatMulV3 TN)
    ev_prev = b.alloc_event()
    b.add_vector_task_group(
        all_vecs, TaskType.TASK_KDA_NORM_GRAD,
        trigger_event=ev_prev, tiling_data_offset=add_rec(10),
    )
    if mm_dwo_tiling is not None:
        b.add_cube_task_group(
            all_cores, TaskType.TASK_MATMUL,
            dependent_event=EVENT_INVALID_ID,
            trigger_event=EVENT_INVALID_ID,
            tiling_data_offset=add_mm_rec(3, mm_dwo_tiling),
        )

    # Wave 2 (recompute only): P7 BwdRecompute (24 MIX)
    if is_recompute:
        ev_p7 = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_BWD_RECOMPUTE,
            dependent_event=ev_prev, trigger_event=ev_p7,
            tiling_data_offset=add_rec(11),
        )
        ev_prev = ev_p7

    # Wave 3: P4 BwdPrepare (24 MIX)
    ev_p4 = b.alloc_event()
    b.add_mix_task_group(
        all_cores, TaskType.TASK_KDA_FS_BWD_PREPARE,
        dependent_event=ev_prev, trigger_event=ev_p4,
        tiling_data_offset=add_rec(12),
    )
    ev_prev = ev_p4

    # Wave 4 & 5: P5 BwdDhu + CP Fused SuffixSum Scan
    # Opt #2: P5 directly overwrites every element of dh0[seq, h] for all non-empty sequences,
    # so the separate TASK_KDA_FS_DH0_ZERO wave + barrier is eliminated.
    if cp_size == 1:
        ev_p5 = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
            dependent_event=ev_prev, trigger_event=ev_p5,
            tiling_data_offset=add_rec(14),
        )
        ev_prev = ev_p5
    else:
        _cp_scan_rounds(cp_size)  # validate power-of-2
        has_out_suffix = bool(flags & KDA_FS_FLAG_CP_HAS_OUT_SUFF)
        # Rank 0 with outgoing suffix never sends in Bwd Scan and always replays via Pass 2.
        is_first_skip = (cp_rank == 0) and has_out_suffix and (not explicit_store_dh0)

        if is_first_skip:
            ev_scan_in = ev_prev
        else:
            need_dh0 = (cp_rank > 0) or explicit_store_dh0
            p5_p1_flags = (flags & ~KDA_FS_FLAG_HAS_DHT) | (KDA_FS_FLAG_STORE_DH0 if need_dh0 else 0)
            ev_p5_1 = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
                dependent_event=ev_prev, trigger_event=ev_p5_1,
                tiling_data_offset=add_rec(14, flags=p5_p1_flags),
            )
            ev_scan_in = ev_p5_1

        # Single-wave fused Bwd Init + SHMEM SuffixSum + Exclusive Shift (24 MIX, no scalar transpose!)
        ev_scan = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
            dependent_event=ev_scan_in, trigger_event=ev_scan,
            tiling_data_offset=add_rec(38),
        )
        ev_prev = ev_scan

        # Pass 2: P5(dht = cpDht) on ranks with outgoing suffix
        if (cp_rank + 1) < cp_size and has_out_suffix:
            p5_p2_flags = (flags & ~KDA_FS_FLAG_STORE_DH0) | KDA_FS_FLAG_HAS_DHT
            ev_p5_2 = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
                dependent_event=ev_scan, trigger_event=ev_p5_2,
                tiling_data_offset=add_rec(14, flags=p5_p2_flags),
            )
            ev_prev = ev_p5_2

    # Wave 6: P6 BwdFinalize Stages 0..11 (24 MIX, skipStage12=true)
    ev_p6 = b.alloc_event()
    b.add_mix_task_group(
        all_cores, TaskType.TASK_KDA_FS_BWD_FINALIZE,
        dependent_event=ev_prev, trigger_event=ev_p6,
        tiling_data_offset=add_rec(15),
    )

    # Wave 7 (merged): ShortConv + SiLU + Q/K L2Norm Bwd + fused Stage 12 ParamReduce + NormWReduce (48 AIV)
    ev_conv_bwd = b.alloc_event() if cp_size > 1 else EVENT_INVALID_ID
    b.add_vector_task_group(
        all_vecs, TaskType.TASK_KDA_CONV_GRAD,
        dependent_event=ev_p6, trigger_event=ev_conv_bwd,
        tiling_data_offset=add_rec(18),
    )

    if cp_size > 1:
        # Wave 9: Parallel 48-AIV reverse 3-token dz halo + SHMEM param AllReduce + final barrier
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD,
            dependent_event=ev_conv_bwd,
            tiling_data_offset=add_rec(35),
        )

    if mm_dxg_tiling is not None or mm_dwg_tiling is not None:
        # Run g_proj backward dX (NN) and dW (TN) on 24 AIC concurrently with Wave 7 (ConvGrad+Stage12)
        # + Wave 8 (CP ConvHalo Bwd + Param AllReduce) on 48 AIV.
        first_dep = ev_p6
        if mm_dxg_tiling is not None:
            b.add_cube_task_group(
                all_cores, TaskType.TASK_MATMUL,
                dependent_event=first_dep,
                tiling_data_offset=add_mm_rec(1, mm_dxg_tiling),
            )
            first_dep = EVENT_INVALID_ID
        if mm_dwg_tiling is not None:
            b.add_cube_task_group(
                all_cores, TaskType.TASK_MATMUL,
                dependent_event=first_dep,
                tiling_data_offset=add_mm_rec(2, mm_dwg_tiling),
            )

    cfg = b.finalize()
    _set_fast_poll_interval(cfg)
    cfg_bytes = serialize_runtime_config(cfg)
    art = FwdScheduleArtifact(
        tiling_table=torch.frombuffer(tiling_buf, dtype=torch.uint8).to(device),
        runtime_config=torch.frombuffer(bytearray(cfg_bytes), dtype=torch.uint8).to(device),
        event_capacity=int(cfg.event_capacity),
        num_cube_cores=num_cube_cores,
        head_groups=1,
    )
    _BWD_PLAN_CACHE[key] = art
    while len(_BWD_PLAN_CACHE) > _PLAN_CACHE_MAX:
        _BWD_PLAN_CACHE.popitem(last=False)
    return art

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
) -> FwdScheduleArtifact:
    """Build or fetch cached forward AIMIX schedule (CP=1 and CP>1 PrefixSum SHMEM v1.8.0)."""
    eff_groups = 2 if (head_groups >= 2 and num_heads >= 4 and num_heads % 2 == 0) else 1
    key = (
        num_cube_cores, num_heads, seq_len, seq_num, total_chunks,
        int(is_varlen), save_mode, flags,
        round(lower_bound, 6), round(scale, 8), round(qk_eps, 9), round(norm_eps, 9),
        eff_groups, cp_size, cp_rank, str(device),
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

    records: list[bytes] = []
    b = MixGroupScheduleBuilder(num_cube_cores)

    def add_rec(op_kind: int, **overrides) -> int:
        idx = len(records)
        kw = dict(common)
        kw.update(overrides)
        records.append(pack_fs_subtask_record(op_kind=op_kind, **kw))
        return idx * SUBTASK_STRIDE_BYTES

    ev_prev = EVENT_INVALID_ID
    if cp_size > 1:
        # Wave 0: SHMEM 3-token conv halo (AIV 0)
        ev_halo = b.alloc_event()
        b.add_vector_task_group([0], TaskType.TASK_KDA_FS_CP_CONV_HALO,
                                trigger_event=ev_halo, tiling_data_offset=add_rec(20))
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

    # Wave 3: P2 FwdH
    if cp_size == 1:
        ev_p2 = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_H,
            dependent_event=ev_p1, trigger_event=ev_p2,
            tiling_data_offset=add_rec(1),
        )
    else:
        # CP > 1 Pass 1: P2(0) storing final_state -> arena.cpFinalState (B_r)
        p2_p1_flags = (flags & ~KDA_FS_FLAG_USE_INIT_STATE) | KDA_FS_FLAG_STORE_FINAL_ST
        ev_p2_1 = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_FWD_H,
            dependent_event=ev_p1, trigger_event=ev_p2_1,
            tiling_data_offset=add_rec(1, flags=p2_p1_flags),
        )

        # Wave 4: Transition matrix M_r + pack (M_r, B_r) into comm_send_buf
        ev_tr = b.alloc_event()
        b.add_mix_task_group(
            all_cores, TaskType.TASK_KDA_FS_CP_TRANSITION,
            dependent_event=ev_p2_1, trigger_event=ev_tr,
            tiling_data_offset=add_rec(21),
        )
        ev_cur = ev_tr

        # Waves 5..: log2(cp_size) SHMEM PrefixSum rounds (Put -> Sync -> Cube -> Update)
        num_rounds = _cp_scan_rounds(cp_size)
        for r in range(num_rounds):
            ev_put = b.alloc_event()
            b.add_vector_task_group(
                all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                dependent_event=ev_cur, trigger_event=ev_put,
                tiling_data_offset=add_rec(22, cp_round=r),
            )
            ev_sync = b.alloc_event()
            b.add_vector_task_group(
                [0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                dependent_event=ev_put, trigger_event=ev_sync,
                tiling_data_offset=add_rec(23, cp_round=r),
            )
            ev_cube = b.alloc_event()
            b.add_cube_task_group(
                all_cores, TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                dependent_event=ev_sync, trigger_event=ev_cube,
                tiling_data_offset=add_rec(24, cp_round=r),
            )
            ev_upd = b.alloc_event()
            b.add_vector_task_group(
                all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                dependent_event=ev_cube, trigger_event=ev_upd,
                tiling_data_offset=add_rec(25, cp_round=r),
            )
            ev_cur = ev_upd

        # Final exclusive shift (round = 0xFF): curB(r-1) -> cpInitState[0]
        ev_sput = b.alloc_event()
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_PUT,
            dependent_event=ev_cur, trigger_event=ev_sput,
            tiling_data_offset=add_rec(22, cp_round=KDA_FS_CP_ROUND_SHIFT),
        )
        ev_ssync = b.alloc_event()
        b.add_vector_task_group(
            [0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
            dependent_event=ev_sput, trigger_event=ev_ssync,
            tiling_data_offset=add_rec(23, cp_round=KDA_FS_CP_ROUND_SHIFT),
        )
        ev_supd = b.alloc_event()
        b.add_vector_task_group(
            all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
            dependent_event=ev_ssync, trigger_event=ev_supd,
            tiling_data_offset=add_rec(25, cp_round=KDA_FS_CP_ROUND_SHIFT),
        )
        ev_p2 = ev_supd

        # Pass 2: P2(initial_state = cpInitState) on ranks with incoming prefix!
        if cp_rank > 0 and (flags & KDA_FS_FLAG_CP_HAS_IN_PREFIX):
            p2_p2_flags = (flags & ~KDA_FS_FLAG_STORE_FINAL_ST) | KDA_FS_FLAG_USE_INIT_STATE
            if flags & KDA_FS_FLAG_STORE_FINAL_ST:
                p2_p2_flags |= KDA_FS_FLAG_STORE_FINAL_ST
            ev_p2_2 = b.alloc_event()
            b.add_mix_task_group(
                all_cores, TaskType.TASK_KDA_FS_FWD_H,
                dependent_event=ev_supd, trigger_event=ev_p2_2,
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
    tiling_bytes = b"".join(records)
    cfg_bytes = serialize_runtime_config(cfg)
    artifact = FwdScheduleArtifact(
        tiling_table=torch.frombuffer(bytearray(tiling_bytes), dtype=torch.uint8).to(device),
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
) -> FwdScheduleArtifact:
    """Build or fetch cached backward AIMIX schedule (CP=1 and CP>1 SuffixSum SHMEM v1.8.0)."""
    key = (
        num_cube_cores, num_heads, seq_len, seq_num, total_chunks,
        int(is_varlen), save_mode, flags,
        round(lower_bound, 6), round(scale, 8), round(qk_eps, 9), round(norm_eps, 9),
        cp_size, cp_rank, str(device),
    )
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        _BWD_PLAN_CACHE.move_to_end(key)
        return cached

    all_cores = list(range(num_cube_cores))
    all_vecs = list(range(2 * num_cube_cores))
    num_vecs = len(all_vecs)
    is_recompute = (save_mode == 1)
    store_dh0 = bool(flags & KDA_FS_FLAG_STORE_DH0) or (cp_size > 1)

    common = dict(
        head_offset=0, head_count=num_heads, total_heads=num_heads,
        workspace_byte_offset=0, seq_len=seq_len, batch=1, seq_num=seq_num,
        total_chunks=total_chunks, is_varlen=int(is_varlen),
        output_mode=save_mode, use_exp2=1, has_dt_bias=1,
        lower_bound=lower_bound, scale=scale, epsilon=qk_eps,
        aiv_elems=num_vecs, flags=flags, save_mode=save_mode, norm_eps=norm_eps,
        cp_size=cp_size, cp_rank=cp_rank,
    )

    records: list[bytes] = []
    b = MixGroupScheduleBuilder(num_cube_cores)

    def add_rec(op_kind: int, **overrides) -> int:
        idx = len(records)
        kw = dict(common)
        kw.update(overrides)
        records.append(pack_fs_subtask_record(op_kind=op_kind, **kw))
        return idx * SUBTASK_STRIDE_BYTES

    # Wave 1: GatedRMSNormBwd (48 AIV)
    ev_prev = b.alloc_event()
    b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_NORM_GRAD,
                            trigger_event=ev_prev, tiling_data_offset=add_rec(10))

    # Wave 2 (recompute only): P7 BwdRecompute (24 MIX)
    if is_recompute:
        ev_p7 = b.alloc_event()
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_RECOMPUTE,
                             dependent_event=ev_prev, trigger_event=ev_p7,
                             tiling_data_offset=add_rec(11))
        ev_prev = ev_p7

    # Wave 3: P4 BwdPrepare (24 MIX)
    ev_p4 = b.alloc_event()
    b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_PREPARE,
                         dependent_event=ev_prev, trigger_event=ev_p4,
                         tiling_data_offset=add_rec(12))
    ev_prev = ev_p4

    # Wave 4: Dh0 zero (48 AIV) when storing dh0 (always true for CP > 1)
    if store_dh0:
        ev_dh0 = b.alloc_event()
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_DH0_ZERO,
                                dependent_event=ev_prev, trigger_event=ev_dh0,
                                tiling_data_offset=add_rec(13))
        ev_prev = ev_dh0

    # Wave 5: P5 BwdDhu
    if cp_size == 1:
        ev_p5 = b.alloc_event()
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
                             dependent_event=ev_prev, trigger_event=ev_p5,
                             tiling_data_offset=add_rec(14))
        ev_prev = ev_p5
    else:
        # CP > 1 Pass 1: P5(dht=0, store_dh0=True) -> cpDh0[0] = dB_r
        p5_p1_flags = (flags & ~KDA_FS_FLAG_HAS_DHT) | KDA_FS_FLAG_STORE_DH0
        ev_p5_1 = b.alloc_event()
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
                             dependent_event=ev_prev, trigger_event=ev_p5_1,
                             tiling_data_offset=add_rec(14, flags=p5_p1_flags))

        # Wave 6: CP Bwd Init (gen++, cast dh0[0] -> sendB, transpose M_r -> sendM)
        ev_bi = b.alloc_event()
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_CP_BWD_INIT,
                                dependent_event=ev_p5_1, trigger_event=ev_bi,
                                tiling_data_offset=add_rec(30))
        ev_cur = ev_bi

        # Waves 7..: Reverse log2(cp_size) SHMEM SuffixSum rounds
        num_rounds = _cp_scan_rounds(cp_size)
        for r in range(num_rounds):
            rw = r | KDA_FS_CP_ROUND_BWD_BIT
            ev_put = b.alloc_event()
            b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                                    dependent_event=ev_cur, trigger_event=ev_put,
                                    tiling_data_offset=add_rec(31, cp_round=rw))
            ev_sync = b.alloc_event()
            b.add_vector_task_group([0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                                    dependent_event=ev_put, trigger_event=ev_sync,
                                    tiling_data_offset=add_rec(32, cp_round=rw))
            ev_cube = b.alloc_event()
            b.add_cube_task_group(all_cores, TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                                  dependent_event=ev_sync, trigger_event=ev_cube,
                                  tiling_data_offset=add_rec(33, cp_round=rw))
            ev_upd = b.alloc_event()
            b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                                    dependent_event=ev_cube, trigger_event=ev_upd,
                                    tiling_data_offset=add_rec(34, cp_round=rw))
            ev_cur = ev_upd

        # Final exclusive reverse shift (0xFF | BWD_BIT): curB(r+1) -> cpDht[seqNum - 1]
        rw_shift = KDA_FS_CP_ROUND_SHIFT | KDA_FS_CP_ROUND_BWD_BIT
        ev_sput = b.alloc_event()
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                                dependent_event=ev_cur, trigger_event=ev_sput,
                                tiling_data_offset=add_rec(31, cp_round=rw_shift))
        ev_ssync = b.alloc_event()
        b.add_vector_task_group([0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                                dependent_event=ev_sput, trigger_event=ev_ssync,
                                tiling_data_offset=add_rec(32, cp_round=rw_shift))
        ev_supd = b.alloc_event()
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                                dependent_event=ev_ssync, trigger_event=ev_supd,
                                tiling_data_offset=add_rec(34, cp_round=rw_shift))
        ev_prev = ev_supd

        # Pass 2: P5(dht = cpDht) on ranks with outgoing suffix!
        if (cp_rank + 1) < cp_size and (flags & KDA_FS_FLAG_CP_HAS_OUT_SUFF):
            p5_p2_flags = (flags & ~KDA_FS_FLAG_STORE_DH0) | KDA_FS_FLAG_HAS_DHT
            ev_p5_2 = b.alloc_event()
            b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_DHU,
                                 dependent_event=ev_supd, trigger_event=ev_p5_2,
                                 tiling_data_offset=add_rec(14, flags=p5_p2_flags))
            ev_prev = ev_p5_2

    # Wave 6: P6 BwdFinalize Stages 0..11 (24 MIX, skipStage12=true)
    ev_p6 = b.alloc_event()
    b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_BWD_FINALIZE,
                         dependent_event=ev_prev, trigger_event=ev_p6,
                         tiling_data_offset=add_rec(15))

    # Wave 7: Stage 12 ParamReduce (48 AIV)
    ev_param = b.alloc_event()
    b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_FS_PARAM_REDUCE,
                            dependent_event=ev_p6, trigger_event=ev_param,
                            tiling_data_offset=add_rec(16))

    # Wave 8: ShortConv + SiLU + Q/K L2Norm Bwd (48 AIV)
    ev_conv_bwd = b.alloc_event() if cp_size > 1 else EVENT_INVALID_ID
    b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_CONV_GRAD,
                            dependent_event=ev_param, trigger_event=ev_conv_bwd,
                            tiling_data_offset=add_rec(17))

    if cp_size > 1:
        # Wave 9: Reverse 3-token dz halo (AIV 0)
        ev_hbwd = b.alloc_event()
        b.add_vector_task_group([0], TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD,
                                dependent_event=ev_conv_bwd, trigger_event=ev_hbwd,
                                tiling_data_offset=add_rec(35))
        # Wave 10: Final SHMEM completion barrier (AIV 0)
        b.add_vector_task_group([0], TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                                dependent_event=ev_hbwd,
                                tiling_data_offset=add_rec(36, cp_round=KDA_FS_CP_ROUND_BARRIER | KDA_FS_CP_ROUND_BWD_BIT))

    cfg = b.finalize()
    tiling_bytes = b"".join(records)
    cfg_bytes = serialize_runtime_config(cfg)
    art = FwdScheduleArtifact(
        tiling_table=torch.frombuffer(bytearray(tiling_bytes), dtype=torch.uint8).to(device),
        runtime_config=torch.frombuffer(bytearray(cfg_bytes), dtype=torch.uint8).to(device),
        event_capacity=int(cfg.event_capacity),
        num_cube_cores=num_cube_cores,
        head_groups=1,
    )
    _BWD_PLAN_CACHE[key] = art
    while len(_BWD_PLAN_CACHE) > _PLAN_CACHE_MAX:
        _BWD_PLAN_CACHE.popitem(last=False)
    return art

# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Heterogeneous AIMIX schedule planner and KdaFsSubtaskRecord packer for HyperMegaKda."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import struct
import torch

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import MixGroupScheduleBuilder

SUBTASK_STRIDE_BYTES = 128
RECORD_FMT = "<4IQ8I3fI2If3I"
assert struct.calcsize(RECORD_FMT) == 96

KDA_FS_FLAG_BETA_SIGMOID   = 1 << 0
KDA_FS_FLAG_USE_INIT_STATE = 1 << 1
KDA_FS_FLAG_STORE_FINAL_ST = 1 << 2
KDA_FS_FLAG_HAS_CONV_STATE = 1 << 3
KDA_FS_FLAG_STORE_FINAL_CV = 1 << 4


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
) -> bytes:
    raw = struct.pack(
        RECORD_FMT,
        op_kind, head_offset, head_count, total_heads,
        workspace_byte_offset,
        seq_len, batch, seq_num, total_chunks,
        is_varlen, output_mode, use_exp2, has_dt_bias,
        float(lower_bound), float(scale), float(epsilon),
        aiv_elems, flags, save_mode, float(norm_eps),
        0, 0, 0,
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
) -> FwdScheduleArtifact:
    """Build or fetch cached 2-group C-V overlap (or 1-group) forward AIMIX schedule."""
    eff_groups = 2 if (head_groups >= 2 and num_heads >= 4 and num_heads % 2 == 0) else 1
    key = (
        num_cube_cores, num_heads, seq_len, seq_num, total_chunks,
        int(is_varlen), save_mode, flags,
        round(lower_bound, 6), round(scale, 8), round(qk_eps, 9), round(norm_eps, 9),
        eff_groups, str(device),
    )
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        _PLAN_CACHE.move_to_end(key)
        return cached

    # P1 outputMode: 3=Forward (infer, skip bwd-only writes), 1=Recompute, 2=Save
    p1_output_mode = 3 if save_mode == 0 else save_mode
    all_cores = list(range(num_cube_cores))
    all_vecs = list(range(2 * num_cube_cores))

    def make_group_recs(h_off: int, h_cnt: int) -> list[bytes]:
        common = dict(
            head_offset=h_off, head_count=h_cnt, total_heads=num_heads,
            workspace_byte_offset=0, seq_len=seq_len, batch=1, seq_num=seq_num,
            total_chunks=total_chunks, is_varlen=int(is_varlen),
            output_mode=p1_output_mode, use_exp2=1, has_dt_bias=1,
            lower_bound=lower_bound, scale=scale, epsilon=qk_eps,
            flags=flags, save_mode=save_mode, norm_eps=norm_eps,
        )
        return [
            pack_fs_subtask_record(op_kind=4, **common),  # +0 ShortConv+L2Norm+Repack
            pack_fs_subtask_record(op_kind=0, **common),  # +1 P1 FwdPrepare
            pack_fs_subtask_record(op_kind=1, **common),  # +2 P2 FwdH
            pack_fs_subtask_record(op_kind=2, **common),  # +3 P3 FwdFinalize
            pack_fs_subtask_record(op_kind=5, **common),  # +4 GatedRMSNorm
        ]

    b = MixGroupScheduleBuilder(num_cube_cores)
    if eff_groups == 1:
        records = make_group_recs(0, num_heads)
        ev_conv = b.alloc_event()
        ev_p1 = b.alloc_event()
        ev_p2 = b.alloc_event()
        ev_p3 = b.alloc_event()
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_CONV,
                                trigger_event=ev_conv, tiling_data_offset=0 * SUBTASK_STRIDE_BYTES)
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_PREPARE,
                             dependent_event=ev_conv, trigger_event=ev_p1,
                             tiling_data_offset=1 * SUBTASK_STRIDE_BYTES)
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_H,
                             dependent_event=ev_p1, trigger_event=ev_p2,
                             tiling_data_offset=2 * SUBTASK_STRIDE_BYTES)
        b.add_cube_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
                              dependent_event=ev_p2, trigger_event=ev_p3,
                              tiling_data_offset=3 * SUBTASK_STRIDE_BYTES)
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_NORM,
                                dependent_event=ev_p3, tiling_data_offset=4 * SUBTASK_STRIDE_BYTES)
    else:
        # Optimal Full-Width P1/P2 + Split-Epilogue C-V Overlap Pipeline:
        #   Wave 1: ShortConv+L2Norm+Repack (ALL H) [48 AIV]
        #   Wave 2: P1 FwdPrepare (ALL H)           [24 MIX] (zero core underutilization!)
        #   Wave 3: P2 FwdH (ALL H)                 [24 MIX] (zero core underutilization!)
        #   Wave 4: P3 FwdFinalize (G0)             [24 AIC]
        #   Wave 5: P3 FwdFinalize (G1) [24 AIC]  ||  GatedRMSNorm (G0) [48 AIV] <-- Pure C-V Overlap!
        #   Wave 6: GatedRMSNorm (G1)               [48 AIV]
        half_h = num_heads // 2
        full_recs = make_group_recs(0, num_heads)  # 0:Conv, 1:P1, 2:P2
        g0_recs = make_group_recs(0, half_h)       # 5+3=8:P3(G0), 5+4=9:Norm(G0)
        g1_recs = make_group_recs(half_h, half_h)  # 10+3=13:P3(G1), 10+4=14:Norm(G1)
        records = [
            full_recs[0],  # 0: ShortConv(ALL)
            full_recs[1],  # 1: P1(ALL)
            full_recs[2],  # 2: P2(ALL)
            g0_recs[3],    # 3: P3(G0)
            g1_recs[3],    # 4: P3(G1)
            g0_recs[4],    # 5: GatedRMSNorm(G0)
            g1_recs[4],    # 6: GatedRMSNorm(G1)
        ]
        ev_conv = b.alloc_event()
        ev_p1 = b.alloc_event()
        ev_p2 = b.alloc_event()
        ev_p3_g0 = b.alloc_event()
        ev_p3_g1 = b.alloc_event()

        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_CONV,
                                trigger_event=ev_conv, tiling_data_offset=0 * SUBTASK_STRIDE_BYTES)
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_PREPARE,
                             dependent_event=ev_conv, trigger_event=ev_p1,
                             tiling_data_offset=1 * SUBTASK_STRIDE_BYTES)
        b.add_mix_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_H,
                             dependent_event=ev_p1, trigger_event=ev_p2,
                             tiling_data_offset=2 * SUBTASK_STRIDE_BYTES)
        b.add_cube_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
                              dependent_event=ev_p2, trigger_event=ev_p3_g0,
                              tiling_data_offset=3 * SUBTASK_STRIDE_BYTES)
        # Wave 5: P3(G1) [24 AIC] || GatedRMSNorm(G0) [48 AIV] concurrently!
        b.add_cube_task_group(all_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
                              dependent_event=ev_p2, trigger_event=ev_p3_g1,
                              tiling_data_offset=4 * SUBTASK_STRIDE_BYTES)
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_NORM,
                                dependent_event=ev_p3_g0,
                                tiling_data_offset=5 * SUBTASK_STRIDE_BYTES)
        b.add_vector_task_group(all_vecs, TaskType.TASK_KDA_NORM,
                                dependent_event=ev_p3_g1,
                                tiling_data_offset=6 * SUBTASK_STRIDE_BYTES)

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

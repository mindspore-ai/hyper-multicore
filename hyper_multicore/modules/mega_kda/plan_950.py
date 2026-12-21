# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""950DT (arch35) static AIMix schedule planner for MegaKda forward and backward."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import struct

from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN,
    EVENT_INVALID_ID,
    TaskAiCoreType,
    TaskType,
    align_event_capacity,
    event_pair,
)
from hyper_multicore.scheduler.runtime import allocate_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues

from .kda950_tiling import (
    KDA950_A1_FLAG_BETA_SIGMOID,
    KDA950_A1_FLAG_EXTERNAL_STEP,
    KDA950_A1_FLAG_NORM_L2,
    KDA950_A1_FLAG_OUTPUT_SAVE,
    KDA950_A2_FLAG_STORE_FINAL,
    KDA950_A3_FLAG_USE_AIV_MOVER,
    KDA950_A4_FLAG_DO_TOKEN_MAJOR,
    KDA950_A5_FLAG_DO_TOKEN_MAJOR,
    KDA950_A5_FLAG_FP32_BOUNDARY,
    KDA950_A5_FLAG_FP32_PRODUCTS,
    KDA950_FLAG_NATURAL_GK,
    KDA950_A5_FLAG_SKIP_DH0_CLEAR,
    KDA950_A6_FLAG_EXTERNAL_STEP,
    KDA950_BF16_GEMM_TILE_M64_N128,
    KDA950_BF16_GEMM_TILE_M128_N128,
    KDA950_CONVBWD_FLAG_FUSE_BETA_BWD,
    KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE,
    KDA950_CONVBWD_FLAG_FUSE_STAGE12,
    KDA950_CONVBWD_FLAG_HAS_CONV_STATE,
    KDA950_CONVBWD_FLAG_PACK_CP_PARAM,
    KDA950_CONVBWD_FLAG_VARLEN,
    KDA950_CP_FLAG_DIRECT_AG,
    KDA950_CP_FLAG_DIRECT_AG_ACK,
    KDA950_CP_FLAG_DIRECT_MASK_HM,
    KDA950_CP_FLAG_DIRECT_MERGE,
    KDA950_CP_FLAG_DO_TOKEN_MAJOR,
    KDA950_CP_FLAG_FINAL_SHIFT,
    KDA950_CP_FLAG_HAS_IN_PREFIX,
    KDA950_CP_FLAG_HAS_OUT_SUFFIX,
    KDA950_CP_FLAG_IS_BWD,
    KDA950_CP_FLAG_PARAM_DIRECT_ACK,
    KDA950_CP_FLAG_PARAM_DIRECT_AG,
    KDA950_CP_FLAG_PARAM_DIRECT_SUM,
    KDA950_CP_FLAG_PARAM_FUSED,
    KDA950_CP_FLAG_PARAM_PACK,
    KDA950_CP_FLAG_PARAM_REDUCE,
    KDA950_CP_FLAG_PARAM_UNPACK,
    KDA950_CP_FLAG_SHIFT_ACK,
    KDA950_CP_FLAG_SHIFT_MAT,
    KDA950_CP_FLAG_UDMA_SCAN,
    KDA950_CP_FLAG_VARLEN,
    KDA950_CP_FLAG_ZERO_TRANS,
    KDA950_INVALID_BUF,
    KDA950_SHORTCONV_FLAG_HAS_CONV_STATE,
    KDA950_SHORTCONV_FLAG_VARLEN,
    KDA950_SUBTASK_SLOT_BYTES,
    a6_stage12_offsets,
    cp_param_num_rounds,
    cp_scan_num_rounds,
    pack_a1_tiling,
    pack_a2_tiling,
    pack_a3_tiling,
    pack_a4_tiling,
    pack_a5_tiling,
    pack_a6_tiling,
    pack_bf16_gemm_tiling,
    pack_cp_pre_process_bwd_tiling,
    pack_cp_pre_process_fwd_tiling,
    pack_cp_shmem_tiling,
    pack_gated_rmsnorm_tiling,
    pack_shortconv_tiling,
    pack_subtask_record,
)
from .workspace import align_up

# Canonical buffer indices for HyperMegaKda950 CP=1 forward launch
FWD_BUF_SUBTASKS      = 0
FWD_BUF_Q             = 1
FWD_BUF_K             = 2
FWD_BUF_V             = 3
FWD_BUF_G             = 4
FWD_BUF_BETA          = 5
FWD_BUF_G_OUT         = 6
FWD_BUF_W_CONV_Q      = 7
FWD_BUF_W_CONV_K      = 8
FWD_BUF_W_CONV_V      = 9
FWD_BUF_A_LOG         = 10
FWD_BUF_DT_BIAS       = 11
FWD_BUF_O_NORM_W      = 12
FWD_BUF_CU_SEQLENS    = 13
FWD_BUF_CHUNK_INDICES = 14
FWD_BUF_Q_CONV        = 15
FWD_BUF_K_CONV        = 16
FWD_BUF_V_CONV        = 17
FWD_BUF_GK            = 18
FWD_BUF_AQK           = 19
FWD_BUF_AKK           = 20
FWD_BUF_W             = 21
FWD_BUF_U             = 22
FWD_BUF_QG            = 23
FWD_BUF_KG            = 24
FWD_BUF_QG_SCALED     = 25
FWD_BUF_Q_HAT         = 26
FWD_BUF_K_HAT         = 27
FWD_BUF_Q_RSTD        = 28
FWD_BUF_K_RSTD        = 29
FWD_BUF_BETA_EFF      = 30
FWD_BUF_H             = 31
FWD_BUF_V_NEW         = 32
FWD_BUF_O_CORE        = 33
FWD_BUF_OUT           = 34
FWD_BUF_O_RSTD        = 35
FWD_BUF_WORKSPACE     = 36
FWD_CORE_BUFFER_COUNT = 37


@dataclass(frozen=True)
class CpPolicy:
    """State exchange and parameter reduction are independent wire protocols."""

    state: str
    parameters: str


def select_cp_policy(
    cp_size: int, num_heads: int, num_vecs: int, cp_mode: str, *, reduce_param_grads: bool = True,
) -> CpPolicy:
    if not isinstance(reduce_param_grads, bool):
        raise TypeError("reduce_param_grads must be a bool")
    if cp_mode not in ("auto", "allgather", "prefix_sum"):
        raise ValueError(f"Unsupported cp_mode={cp_mode!r}, expected auto, allgather or prefix_sum")
    if cp_size == 1:
        return CpPolicy("local", "local")
    direct = cp_size <= 8 and cp_size <= num_vecs
    if cp_mode == "allgather" and not direct:
        raise ValueError("cp_mode='allgather' requires CP <= 8 and at least one vector worker per rank")
    state = "allgather" if direct and cp_mode != "prefix_sum" else "prefix_sum"
    # Keep ACK indexing independent of sequence length, document cuts and pack fusion.
    if not reduce_param_grads:
        parameters = "local"
    elif direct and num_vecs >= 2 * cp_size:
        parameters = "allgather"
    else:
        parameters = "fused_butterfly" if num_heads <= 64 else "packed_butterfly"
    return CpPolicy(state, parameters)


@dataclass(frozen=True)
class Bf16ProjBlockSpec:
    """One token-block slice for fused pure-BF16 GEMM (G Proj / OutProj)."""

    row_start: int
    row_count: int


@dataclass(frozen=True)
class Kda950FwdPlan:
    """Serialized static RuntimeConfig + SubtaskRecord table + workspace requirements."""

    runtime_bytes: bytes
    subtask_bytes: bytes
    event_capacity: int
    workspace_bytes: int
    num_cube_cores: int
    effective_head_groups: int
    a3_use_aiv_mover: bool
    num_subtask_records: int
    g_proj_slots: tuple[int, ...] = ()   # (hidden, w_g)
    o_proj_slots: tuple[int, ...] = ()   # (w_o, y_out)
    cp_slots: tuple[int, ...] = ()       # (comm_send, comm_recv, cp_conv_state, cp_hm, cp_scan_tmp_b, cp_h0)
    cp_gen_record_indices: tuple[int, ...] = ()
    cp_policy: CpPolicy = CpPolicy("local", "local")
    # Position in cp_gen_record_indices, absent for attention-only plans.
    cp_halo_gen_index: int | None = None
    # Device cache entries can outlive this plan and its Python address.
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)


class _PlanBuilder:
    """Lightweight helper to construct AIMix-valid RuntimeConfigC graphs for HyperMegaKda950."""

    def __init__(self, num_cubes: int, max_tasks: int, max_events: int = 1024) -> None:
        self.num_cubes = int(num_cubes)
        self.num_vecs = 2 * self.num_cubes
        self.event_capacity = align_event_capacity(max_events)
        self.cfg = allocate_runtime_config(
            task_capacity=max_tasks,
            event_capacity=self.event_capacity,
            local_experts=0,
            num_workers=self.num_vecs,
        )
        self.cfg.protocol_version = 1  # pull completion
        self.cfg.atomic_add_values[0] = 1
        self.cube_queues: list[list[int]] = [[] for _ in range(self.num_cubes)]
        self.vec_queues: list[list[int]] = [[] for _ in range(self.num_vecs)]
        self.records: list[bytes] = []
        self._next_task = 0
        self._next_event = ATOMIC_ADD_VALUE_LEN  # reserve slot 0, one atomic update (8 int32 = 32 bytes) per event

    def add_record(self, rec_bytes: bytes) -> int:
        if len(rec_bytes) != KDA950_SUBTASK_SLOT_BYTES:
            raise ValueError(f"Expected {KDA950_SUBTASK_SLOT_BYTES}B subtask record, got {len(rec_bytes)}")
        offset = len(self.records) * KDA950_SUBTASK_SLOT_BYTES
        self.records.append(rec_bytes)
        return offset

    def alloc_event(self, trigger_count: int) -> int:
        ev = self._next_event
        self._next_event += ATOMIC_ADD_VALUE_LEN
        if self._next_event + ATOMIC_ADD_VALUE_LEN > self.event_capacity:
            raise RuntimeError("Event capacity exceeded in Kda950FwdPlan")
        self.cfg.all_event_num_triggers[ev] = int(trigger_count)
        return ev

    def alloc_event_pair(self, first: int, second: int) -> int:
        slot = self._next_event
        self._next_event += ATOMIC_ADD_VALUE_LEN
        if self._next_event + ATOMIC_ADD_VALUE_LEN > self.event_capacity:
            raise RuntimeError("Event capacity exceeded in Kda950FwdPlan")
        return event_pair(self.cfg, slot, first, second)

    def _emit_task(
        self,
        *,
        task_type: TaskType,
        aicore_type: TaskAiCoreType,
        record_offset: int,
        logical_id: int,
        logical_count: int,
        dep_event: int,
        trig_event: int,
    ) -> int:
        tid = self._next_task
        self._next_task += 1
        if tid >= self.cfg.task_capacity:
            raise RuntimeError(f"Task capacity {self.cfg.task_capacity} exceeded")
        t = self.cfg.all_tasks[tid]
        t.task_type = int(task_type)
        t.task_aicore_type = int(aicore_type)
        t.tiling_data_position = 0
        t.tiling_data_offset = int(record_offset)
        t.task_index = tid
        t.extra_value_0 = int(logical_id)
        t.extra_value_1 = int(logical_count)
        t.dependent_event = int(dep_event)
        t.trigger_event = int(trig_event)
        t.dependency_poll_interval_us = 0
        return tid

    def add_mix_stage(
        self,
        *,
        task_type: TaskType,
        record_offset: int,
        cube_begin: int,
        cube_count: int,
        dep_event: int,
        trig_event: int,
    ) -> None:
        """Emit 1:2 AIC+AIV MIX tasks across physical cores [cube_begin, cube_begin + cube_count)."""
        for local_c in range(cube_count):
            phys_c = cube_begin + local_c
            c_tid = self._emit_task(
                task_type=task_type,
                aicore_type=TaskAiCoreType.TASK_AICORE_MIX,
                record_offset=record_offset,
                logical_id=local_c,
                logical_count=cube_count,
                dep_event=dep_event,
                trig_event=trig_event,
            )
            self.cube_queues[phys_c].append(c_tid)
            for sub in (0, 1):
                v_tid = self._emit_task(
                    task_type=task_type,
                    aicore_type=TaskAiCoreType.TASK_AICORE_MIX,
                    record_offset=record_offset,
                    logical_id=local_c,
                    logical_count=cube_count,
                    dep_event=dep_event,
                    trig_event=trig_event,
                )
                self.vec_queues[2 * phys_c + sub].append(v_tid)

    def gate_gemm(
        self, buffers: tuple[int, int, int], m: int, n: int, k: int, layout: str, *,
        dep: int = EVENT_INVALID_ID, done: int = EVENT_INVALID_ID,
        begin: int = 0, count: int | None = None,
    ) -> None:
        # F_B/G_B dX: cover all 128 columns, with at most one full-K tile per Cube.
        workers = self.num_cubes if count is None else count
        tile = 0
        if layout == "NN" and n == 128 and k >= 4096 and k % 256 == 0 and m % 128 == 0:
            if m <= 64 * workers:
                tile = KDA950_BF16_GEMM_TILE_M64_N128
            elif m <= 128 * workers:
                tile = KDA950_BF16_GEMM_TILE_M128_N128
        record = pack_subtask_record(
            kind=int(TaskType.TASK_MATMUL), flags=tile, buf_indices=buffers,
            tiling_bytes=pack_bf16_gemm_tiling(m=m, n=n, k=k, layout=layout),
        )
        self.add_cube_stage(
            task_type=TaskType.TASK_MATMUL, record_offset=self.add_record(record),
            cube_begin=begin, cube_count=workers,
            dep_event=dep, trig_event=done,
        )

    def add_cube_stage(
        self,
        *,
        task_type: TaskType,
        record_offset: int,
        cube_begin: int,
        cube_count: int,
        dep_event: int,
        trig_event: int,
    ) -> None:
        """Emit pure-AIC tasks across physical cores [cube_begin, cube_begin + cube_count)."""
        for local_c in range(cube_count):
            phys_c = cube_begin + local_c
            c_tid = self._emit_task(
                task_type=task_type,
                aicore_type=TaskAiCoreType.TASK_AICORE_CUBE,
                record_offset=record_offset,
                logical_id=local_c,
                logical_count=cube_count,
                dep_event=dep_event,
                trig_event=trig_event,
            )
            self.cube_queues[phys_c].append(c_tid)

    def add_vec_stage(
        self,
        *,
        task_type: TaskType,
        record_offset: int,
        vec_begin: int,
        vec_count: int,
        dep_event: int,
        trig_event: int,
    ) -> None:
        """Emit pure-AIV tasks across physical vector lanes [vec_begin, vec_begin + vec_count)."""
        for local_v in range(vec_count):
            phys_v = vec_begin + local_v
            v_tid = self._emit_task(
                task_type=task_type,
                aicore_type=TaskAiCoreType.TASK_AICORE_VECTOR,
                record_offset=record_offset,
                logical_id=local_v,
                logical_count=vec_count,
                dep_event=dep_event,
                trig_event=trig_event,
            )
            self.vec_queues[phys_v].append(v_tid)

    def finalize(self) -> tuple[bytes, bytes]:
        c_flat = [tid for q in self.cube_queues for tid in q]
        v_flat = [tid for q in self.vec_queues for tid in q]
        for idx, tid in enumerate(c_flat):
            self.cfg.cube_task_indices[idx] = tid
        for idx, tid in enumerate(v_flat):
            self.cfg.vector_task_indices[idx] = tid
        self.cfg.task_index_num[0] = len(c_flat)
        self.cfg.task_index_num[1] = len(v_flat)
        self.cfg.task_index_num[2] = 0
        self.cfg.task_num = self._next_task

        completion_ev = self.alloc_event(self.num_cubes + self.num_vecs)
        self.cfg.completion_event = completion_ev
        self.cfg.ready_event = 0

        installed = install_worker_queues(
            self.cfg,
            self.cube_queues,
            self.vec_queues,
            cube_ready_depth=0,
            vector_ready_depths=[0] * self.num_vecs,
        )
        return serialize_runtime_config(installed), b"".join(self.records)


_FWD_PLAN_CACHE: OrderedDict[tuple, Kda950FwdPlan] = OrderedDict()
_FWD_PLAN_CACHE_LIMIT = 128


def clear_fwd_plan_cache() -> None:
    """Clear cached 950DT forward schedule plans."""
    _FWD_PLAN_CACHE.clear()


@dataclass(frozen=True)
class ChunkOptions:
    """Schedule A1–A6 directly, without the convolution or gated RMSNorm."""

    initial: bool = False
    final: bool = False
    final_grad: bool = False
    external_step: bool = False


def _fold_beta(
    pb: _PlanBuilder, slots: list[int], workers: int, rows: int, epsilon: float,
    multiplier: int, ready: int, *, backward: bool = False,
) -> int:
    """Run on token-major rows, before A1 or between A6 and the convolution gradient."""
    kind = TaskType.TASK_KDA_FS_BETA_FOLD_GRAD if backward else TaskType.TASK_KDA_FS_BETA_FOLD
    if len(slots) != (11 if backward else 7) or not 0 < rows < 2**32:
        raise ValueError("Invalid beta folding shape or slots")
    record = pack_subtask_record(
        kind=int(kind), flags=0, buf_indices=slots, tiling_bytes=struct.pack("<Iff", rows, epsilon, multiplier),
    )
    done = pb.alloc_event(workers)
    pb.add_vec_stage(
        task_type=kind, record_offset=pb.add_record(record), vec_begin=0, vec_count=workers,
        dep_event=ready, trig_event=done,
    )
    return done


def build_kda950_fwd_plan(
    *,
    num_cubes: int,
    num_heads: int,
    seq_len: int,
    total_chunks: int,
    seq_num: int,
    is_varlen: bool,
    seq_chunk_counts: tuple[int, ...] | None,
    scale: float,
    lower_bound: float,
    qk_norm_eps: float,
    rms_norm_eps: float,
    output_save: bool,
    head_groups: int = 2,
    a3_use_aiv_mover: bool = False,
    store_final_state: bool = False,
    g_proj_k_in: int = 0,
    low_rank_hidden: int = 0,
    o_proj_blocks: tuple[Bf16ProjBlockSpec, ...] = (),
    o_proj_n_out: int = 0,
    cp_size: int = 1,
    cp_mode: str = "auto",
    reduce_param_grads: bool = True,
    cp_rank: int = 0,
    has_in_prefix: bool = False,
    has_out_suffix: bool = False,
    zero_trans: bool = True,
    last_seg_start: int = 0,
    chunk: ChunkOptions | None = None,
    fold_beta: int = 0,
) -> Kda950FwdPlan:
    """Compile (or fetch cached) static 950DT AIMix pure-BF16 forward schedule (CP=1 and CP=2..128)."""
    is_cp = int(cp_size) > 1
    external_step = chunk is not None and chunk.external_step
    if fold_beta not in (0, 1, 2) or (external_step and fold_beta):
        raise ValueError("Expected a scalar beta or an internal per-channel sigmoid with multiplier 1 or 2")
    prepared = bool(fold_beta or external_step)
    gate_flags = KDA950_FLAG_NATURAL_GK if prepared else 0
    if chunk is not None:
        if low_rank_hidden or o_proj_n_out or g_proj_k_in or reduce_param_grads:
            raise ValueError("Chunk attention requires external projections and rank-local parameter gradients")
        if is_cp and (chunk.initial or chunk.final or chunk.final_grad):
            raise ValueError("Explicit boundary states require CP1")
    policy = select_cp_policy(
        cp_size, num_heads, 2 * num_cubes, cp_mode, reduce_param_grads=reduce_param_grads,
    )
    if chunk is not None:
        store_final_state = chunk.final
    # CP exchanges a single contiguous range of heads.
    eff_groups = 1 if is_cp or fold_beta else (2 if (head_groups >= 2 and num_heads >= 2 and num_heads % 2 == 0 and num_cubes >= 2) else 1)
    num_scan_rounds = cp_scan_num_rounds(int(cp_size)) if is_cp else 0
    cache_key = (
        chunk,
        fold_beta,
        int(num_cubes),
        int(num_heads),
        int(seq_len),
        int(total_chunks),
        int(seq_num),
        bool(is_varlen),
        seq_chunk_counts,
        float(scale),
        float(lower_bound),
        float(qk_norm_eps),
        float(rms_norm_eps),
        bool(output_save),
        int(eff_groups),
        bool(a3_use_aiv_mover),
        bool(store_final_state),
        int(g_proj_k_in),
        int(low_rank_hidden),
        o_proj_blocks,
        int(o_proj_n_out),
        int(cp_size),
        policy,
        int(cp_rank),
        bool(has_in_prefix) if is_cp else False,
        bool(has_out_suffix) if is_cp else False,
        bool(zero_trans) if is_cp else True,
        int(last_seg_start) if is_cp else 0,
    )
    cached = _FWD_PLAN_CACHE.get(cache_key)
    if cached is not None:
        _FWD_PLAN_CACHE.move_to_end(cache_key)
        return cached

    fuse_g_proj = g_proj_k_in > 0
    fuse_o_proj = len(o_proj_blocks) > 0 and o_proj_n_out > 0

    next_buf = FWD_CORE_BUFFER_COUNT
    g_proj_slots: tuple[int, ...] = ()
    if fuse_g_proj:
        g_proj_slots = (next_buf, next_buf + 1)  # (hidden_states, g_proj_weight)
        next_buf += 2
    o_proj_slots: tuple[int, ...] = ()
    if fuse_o_proj:
        o_proj_slots = (next_buf, next_buf + 1)  # (o_proj_weight, y_out)
        next_buf += 2
    gate_start = next_buf
    if low_rank_hidden:
        if fuse_g_proj or fuse_o_proj or low_rank_hidden < 0:
            raise ValueError("Low-rank gates require separate output projection and no full-rank gate")
        # X, Fa, Fb, Ga, Gb, Fmid, Gmid.
        next_buf += 7
    cp_slots: tuple[int, ...] = ()
    if is_cp:
        # (comm_send, comm_recv, cp_conv_state, cp_hm, cp_scan_tmp_b, cp_h0)
        cp_slots = tuple(range(next_buf, next_buf + 6))
        next_buf += 6

    raw_beta_slot = next_buf + (2 if chunk and not is_cp else 0)
    n_proj_stages = int(bool(fold_beta)) + (4 if low_rank_hidden else 0) + (1 if fuse_g_proj else 0) + 2 * len(o_proj_blocks)
    n_cp_stages = (8 + 3 * num_scan_rounds) if is_cp else 0
    est_tasks = (num_cubes * 3) * (6 + n_proj_stages + n_cp_stages) + 128
    est_events = (16 + n_proj_stages * 3 + n_cp_stages * 2) * ATOMIC_ADD_VALUE_LEN
    pb = _PlanBuilder(num_cubes=num_cubes, max_tasks=est_tasks, max_events=max(2048, est_events))

    cu_slot = FWD_BUF_CU_SEQLENS if is_varlen else KDA950_INVALID_BUF
    ci_slot = FWD_BUF_CHUNK_INDICES if is_varlen else KDA950_INVALID_BUF
    num_vecs = 2 * num_cubes
    cp_gen_records: list[int] = []
    cp_halo_gen_index = None

    def _add_cp_gen_record(rec_bytes: bytes) -> int:
        cp_gen_records.append(len(pb.records))
        return pb.add_record(rec_bytes)

    # Optional fused pure-BF16 G Proj: runs on all 32 idle AICs at t=0 CONCURRENTLY with ShortConvSilu on 64 AIVs!
    # Because G Proj precedes A1 on AIC, A1's completion transitively guarantees g_out is ready before GatedRMSNorm.
    if fuse_g_proj:
        hidden_slot, wg_slot = g_proj_slots
        g_out_dim = num_heads * 128
        g_til = pack_bf16_gemm_tiling(m=seq_len, n=g_out_dim, k=g_proj_k_in, layout="NT", output_bytes=2)
        g_rec = pack_subtask_record(
            kind=int(TaskType.TASK_MATMUL),
            flags=0,
            buf_indices=[hidden_slot, wg_slot, FWD_BUF_G_OUT],
            extra_u64=[0, 0, 0],
            tiling_bytes=g_til,
        )
        g_off = pb.add_record(g_rec)
        pb.add_cube_stage(
            task_type=TaskType.TASK_MATMUL,
            record_offset=g_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=EVENT_INVALID_ID,
            trig_event=EVENT_INVALID_ID,
        )

    # Split the narrow A projections. F must be ready before A1, but G is only read after A3.
    gates_ready = EVENT_INVALID_ID
    if low_rank_hidden:
        x, fa, fb, ga, gb, fmid, gmid = range(gate_start, gate_start + 7)
        split = max(1, num_cubes // 2)
        remainder = max(1, num_cubes - split)
        mids_ready = pb.alloc_event(split + remainder)
        pb.gate_gemm((x, fa, fmid), seq_len, 128, low_rank_hidden, "NT",
                     done=mids_ready, count=split)
        pb.gate_gemm((x, ga, gmid), seq_len, 128, low_rank_hidden, "NT",
                     done=mids_ready, begin=num_cubes - remainder, count=remainder)
        gates_ready = pb.alloc_event(num_cubes if is_cp else 2 * num_cubes)
        pb.gate_gemm((fmid, fb, FWD_BUF_G), seq_len, num_heads * 128, 128, "NT",
                     dep=mids_ready, done=gates_ready)
        if not is_cp:
            pb.gate_gemm((gmid, gb, FWD_BUF_G_OUT), seq_len, num_heads * 128, 128, "NT",
                         dep=mids_ready, done=gates_ready)

    # Partition cores and heads across head_groups (1 or 2)
    group_specs: list[tuple[int, int, int, int]] = []
    if eff_groups == 1:
        group_specs.append((0, num_cubes, 0, num_heads))
    else:
        c0 = num_cubes // 2
        h0 = num_heads // 2
        group_specs.append((0, c0, 0, h0))
        group_specs.append((c0, num_cubes - c0, h0, num_heads - h0))

    ws_cursor = 0
    a3_done_events: list[int] = []
    for cube_begin, cube_count, head_offset, head_count in group_specs:
        vec_begin = 2 * cube_begin
        vec_count = 2 * cube_count
        group_ws_off = ws_cursor
        group_ws_max = 512

        # 0 (CP only). Zero-SyncAll Forward 3-token ShortConv Halo exchange (pure AIV)
        ev_pre_conv = EVENT_INVALID_ID
        conv_state_slot = KDA950_INVALID_BUF
        sc_flags = KDA950_SHORTCONV_FLAG_VARLEN if is_varlen else 0
        if is_cp and chunk is None:
            cp_send_s, cp_recv_s, cp_conv_s, cp_hm_s, cp_tmpb_s, cp_h0_s = cp_slots
            halo_til = pack_cp_shmem_tiling(
                cp_size=cp_size,
                cp_rank=cp_rank,
                total_heads=num_heads,
                head_offset=head_offset,
                head_count=head_count,
                seq_len=seq_len,
                seq_num=seq_num,
                boundary_end=last_seg_start,
                gen=1,
            )
            halo_flags = KDA950_CP_FLAG_HAS_IN_PREFIX if has_in_prefix else 0
            halo_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_CONV_HALO),
                flags=halo_flags,
                buf_indices=[FWD_BUF_Q, FWD_BUF_K, FWD_BUF_V, cp_conv_s, cp_send_s, cp_recv_s],
                tiling_bytes=halo_til,
            )
            cp_halo_gen_index = len(cp_gen_records)
            halo_off = _add_cp_gen_record(halo_rec)
            ev_pre_conv = pb.alloc_event(vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_CONV_HALO,
                record_offset=halo_off,
                vec_begin=vec_begin,
                vec_count=vec_count,
                dep_event=EVENT_INVALID_ID,
                trig_event=ev_pre_conv,
            )
            if has_in_prefix:
                conv_state_slot = cp_conv_s
                sc_flags |= KDA950_SHORTCONV_FLAG_HAS_CONV_STATE

        ev_conv = EVENT_INVALID_ID
        if chunk is None:
            # 1. Zero-transpose token-major ShortConv1d + SiLU (pure AIV)
            sc_til = pack_shortconv_tiling(
                head_offset=head_offset,
                head_count=head_count,
                total_heads=num_heads,
                seq_len=seq_len,
                seq_num=seq_num,
            )
            sc_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_CONV),
                flags=sc_flags,
                buf_indices=[
                    FWD_BUF_Q, FWD_BUF_K, FWD_BUF_V,
                    FWD_BUF_W_CONV_Q, FWD_BUF_W_CONV_K, FWD_BUF_W_CONV_V,
                    cu_slot, conv_state_slot, KDA950_INVALID_BUF,
                    FWD_BUF_Q_CONV, FWD_BUF_K_CONV, FWD_BUF_V_CONV,
                ],
                tiling_bytes=sc_til,
            )
            sc_off = pb.add_record(sc_rec)
            ev_conv = pb.alloc_event(vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_CONV,
                record_offset=sc_off,
                vec_begin=vec_begin,
                vec_count=vec_count,
                dep_event=ev_pre_conv,
                trig_event=ev_conv,
            )

        if fold_beta:
            folded = [FWD_BUF_Q_CONV, FWD_BUF_K_CONV, FWD_BUF_V_CONV]
            source = [FWD_BUF_Q, FWD_BUF_K, FWD_BUF_V] if chunk else folded
            ev_conv = _fold_beta(pb, [*source, raw_beta_slot, *folded], num_vecs, seq_len * num_heads,
                                 qk_norm_eps, fold_beta, ev_conv)

        # 2. A1: chunk_kda_fwd_prepare (arch35 MIX 1:2, built-in Q/K L2Norm + BetaSigmoid + SafeSigmoid)
        a1_til, a1_ws = pack_a1_tiling(
            batch=1,
            seq_num=seq_num,
            seq_len=seq_len,
            num_heads=head_count,
            total_chunks=total_chunks,
            num_cores=cube_count,
            scale=scale,
            lower_bound=lower_bound,
            epsilon=qk_norm_eps,
            is_varlen=is_varlen,
            input_sequence_major=True,
            has_dt_bias=not external_step,
            external_step=external_step,
            use_qk_l2norm=not prepared,
            use_beta_sigmoid=not prepared,
            output_save=output_save,
        )
        group_ws_max = max(group_ws_max, a1_ws)
        a1_flags = 0 if prepared else KDA950_A1_FLAG_NORM_L2 | KDA950_A1_FLAG_BETA_SIGMOID
        if external_step:
            a1_flags |= KDA950_A1_FLAG_EXTERNAL_STEP
        if output_save:
            a1_flags |= KDA950_A1_FLAG_OUTPUT_SAVE
        a1_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_FWD_PREPARE),
            flags=a1_flags,
            buf_indices=[
                FWD_BUF_Q_CONV, FWD_BUF_K_CONV, FWD_BUF_V_CONV, FWD_BUF_G, FWD_BUF_BETA,
                FWD_BUF_A_LOG, FWD_BUF_DT_BIAS, cu_slot, ci_slot,
                FWD_BUF_GK, FWD_BUF_AQK, FWD_BUF_AKK, FWD_BUF_W, FWD_BUF_U,
                FWD_BUF_QG, FWD_BUF_KG, FWD_BUF_QG_SCALED,
                FWD_BUF_Q_HAT, FWD_BUF_K_HAT, FWD_BUF_Q_RSTD, FWD_BUF_K_RSTD, FWD_BUF_BETA_EFF,
                FWD_BUF_WORKSPACE,
            ],
            extra_u64=[group_ws_off, head_offset, num_heads],
            tiling_bytes=a1_til,
        )
        a1_off = pb.add_record(a1_rec)
        ev_a1 = pb.alloc_event(3 * cube_count)
        pb.add_mix_stage(
            task_type=TaskType.TASK_KDA_FS_FWD_PREPARE,
            record_offset=a1_off,
            cube_begin=cube_begin,
            cube_count=cube_count,
            dep_event=pb.alloc_event_pair(ev_conv, gates_ready) if low_rank_hidden else ev_conv,
            trig_event=ev_a1,
        )

        # 2.5 (CP only). Zero-SyncAll Doubling PrefixSum (Head-Group sliced, native FP32 Cube GEMM)
        ev_pre_a2 = ev_a1
        a2_use_init = chunk is not None and chunk.initial
        a2_init_slot = FWD_CORE_BUFFER_COUNT if a2_use_init else KDA950_INVALID_BUF
        final_slot = FWD_CORE_BUFFER_COUNT + 1 if chunk is not None and chunk.final else KDA950_INVALID_BUF
        if is_cp:
            cp_send_s, cp_recv_s, cp_conv_s, cp_hm_s, cp_tmpb_s, cp_h0_s = cp_slots
            use_direct_merge = policy.state == "allgather"
            ev_pre_unpack = ev_a1
            if has_out_suffix:
                pp_til, pp_ws = pack_cp_pre_process_fwd_tiling(
                    head_offset=head_offset,
                    head_count=head_count,
                    total_heads=num_heads,
                    seq_len=seq_len,
                    bos=last_seg_start,
                    eos=seq_len,
                    num_cores=cube_count,
                )
                group_ws_max = max(group_ws_max, pp_ws)
                pp_hm_dst = cp_send_s if use_direct_merge else cp_hm_s
                pp_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_TRANSITION),
                    flags=gate_flags,
                    buf_indices=[FWD_BUF_KG, FWD_BUF_W, FWD_BUF_U, FWD_BUF_GK, pp_hm_dst, FWD_BUF_WORKSPACE],
                    extra_u64=[group_ws_off],
                    tiling_bytes=pp_til,
                )
                pp_off = pb.add_record(pp_rec)
                ev_pre_unpack = pb.alloc_event(3 * cube_count)
                pb.add_mix_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_TRANSITION,
                    record_offset=pp_off,
                    cube_begin=cube_begin,
                    cube_count=cube_count,
                    dep_event=ev_a1,
                    trig_event=ev_pre_unpack,
                )

            base_cp_flags = (
                (KDA950_CP_FLAG_VARLEN if is_varlen else 0)
                | (KDA950_CP_FLAG_HAS_IN_PREFIX if has_in_prefix else 0)
                | (KDA950_CP_FLAG_HAS_OUT_SUFFIX if has_out_suffix else 0)
                | (KDA950_CP_FLAG_ZERO_TRANS if zero_trans else 0)
            )
            is_source_only = (cp_rank == 0)
            is_sink_only = (cp_rank + 1 == cp_size)

            def _emit_fwd_shift_mat_ack(dep_ev: int) -> int:
                s_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=num_scan_rounds, gen=1,
                )
                mat_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=base_cp_flags | KDA950_CP_FLAG_SHIFT_MAT,
                    buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                    tiling_bytes=s_til,
                )
                mat_off = _add_cp_gen_record(mat_rec)
                ev_mat = pb.alloc_event(vec_count)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=mat_off,
                    vec_begin=vec_begin,
                    vec_count=vec_count,
                    dep_event=dep_ev,
                    trig_event=ev_mat,
                )
                ack_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=base_cp_flags | KDA950_CP_FLAG_SHIFT_ACK,
                    buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                    tiling_bytes=s_til,
                )
                ack_off = _add_cp_gen_record(ack_rec)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=ack_off,
                    vec_begin=0,
                    vec_count=1,
                    dep_event=ev_mat,
                    trig_event=EVENT_INVALID_ID,
                )
                return ev_mat

            # While AIV exchanges states, Cube expands G. A3 completion joins all Cube queues.
            if low_rank_hidden:
                pb.gate_gemm((gmid, gb, FWD_BUF_G_OUT), seq_len, num_heads * 128, 128, "NT",
                             dep=ev_pre_unpack)

            if use_direct_merge:
                # CP <= 8 fast path: Zero-Copy Direct PreProcess->commSend + 1-Hop Parallel Multi-Peer
                # Dual-QP UDMA Lower-Triangular Exchange + Arch35 Direct-L0C-to-UB MergeMix!
                ag_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=0, head_count=num_heads,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=0, gen=1,
                )
                ev_pre_ag = ev_pre_unpack
                need_mask = (cp_rank + 1 < cp_size) and ((not has_out_suffix) or (zero_trans and cp_rank > 0))
                if need_mask:
                    mask_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                        flags=base_cp_flags | KDA950_CP_FLAG_DIRECT_MASK_HM,
                        buf_indices=[cp_send_s],
                        tiling_bytes=ag_til,
                    )
                    mask_off = _add_cp_gen_record(mask_rec)
                    ev_pre_ag = pb.alloc_event(vec_count)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                        record_offset=mask_off,
                        vec_begin=vec_begin,
                        vec_count=vec_count,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_pre_ag,
                    )
                ag_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=base_cp_flags | KDA950_CP_FLAG_DIRECT_AG,
                    buf_indices=[cp_send_s, cp_recv_s],
                    tiling_bytes=ag_til,
                )
                ag_off = _add_cp_gen_record(ag_rec)
                if is_source_only:
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ag_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_pre_ag,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_pre_a2 = ev_pre_ag
                else:
                    ev_ag = pb.alloc_event(int(cp_size))
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ag_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_pre_ag,
                        trig_event=ev_ag,
                    )
                    ev_post_merge = ev_ag
                    if has_in_prefix:
                        group_ws_max = max(group_ws_max, 3 * num_heads * 128 * 128 * 4)
                        merge_rec = pack_subtask_record(
                            kind=int(TaskType.TASK_KDA_FS_CP_SCAN_CUBE),
                            flags=base_cp_flags | KDA950_CP_FLAG_DIRECT_MERGE,
                            buf_indices=[cp_recv_s, FWD_BUF_WORKSPACE, cp_h0_s],
                            extra_u64=[group_ws_off],
                            tiling_bytes=ag_til,
                        )
                        merge_off = _add_cp_gen_record(merge_rec)
                        ev_post_merge = pb.alloc_event(3 * cube_count)
                        pb.add_mix_stage(
                            task_type=TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                            record_offset=merge_off,
                            cube_begin=cube_begin,
                            cube_count=cube_count,
                            dep_event=ev_ag,
                            trig_event=ev_post_merge,
                        )
                    ack_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=base_cp_flags | KDA950_CP_FLAG_DIRECT_AG_ACK,
                        buf_indices=[cp_send_s, cp_recv_s],
                        tiling_bytes=ag_til,
                    )
                    ack_off = _add_cp_gen_record(ack_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ack_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_post_merge,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_pre_a2 = ev_post_merge
            elif num_scan_rounds == 0:
                # CP == 2: single-AIV Dual-QP UDMA direct 1-hop shift
                shift_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=0, gen=1,
                )
                if is_source_only:
                    unp_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                        flags=base_cp_flags,
                        buf_indices=[cp_hm_s, cp_send_s],
                        tiling_bytes=shift_til,
                    )
                    unp_off = _add_cp_gen_record(unp_rec)
                    ev_unp = pb.alloc_event(vec_count)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                        record_offset=unp_off,
                        vec_begin=vec_begin,
                        vec_count=vec_count,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_unp,
                    )
                    put_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=base_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                        tiling_bytes=shift_til,
                    )
                    put_off = _add_cp_gen_record(put_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=put_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_unp,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_pre_a2 = ev_unp
                else:
                    wait_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=base_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                        tiling_bytes=shift_til,
                    )
                    wait_off = _add_cp_gen_record(wait_rec)
                    ev_shift = pb.alloc_event(1)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=wait_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_shift,
                    )
                    ev_pre_a2 = _emit_fwd_shift_mat_ack(ev_shift)
            elif is_sink_only:
                # Sink-only rank (rank cpSize-1 fwd): skip Unpack & rounds; single-AIV UDMA ShiftWait -> 64-AIV Mat -> Ack
                shift_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num,
                    round_idx=num_scan_rounds - 1, num_rounds=num_scan_rounds, gen=1,
                )
                wait_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=base_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                    buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                    tiling_bytes=shift_til,
                )
                wait_off = _add_cp_gen_record(wait_rec)
                ev_shift = pb.alloc_event(1)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=wait_off,
                    vec_begin=0,
                    vec_count=1,
                    dep_event=ev_pre_unpack,
                    trig_event=ev_shift,
                )
                ev_pre_a2 = _emit_fwd_shift_mat_ack(ev_shift)
            else:
                # Non-sink ranks: 64-AIV half-head UnpackSummary -> Dual-QP UDMA bulk doubling scan
                unp_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, round_idx=0, num_rounds=num_scan_rounds, gen=1,
                )
                unp_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                    flags=base_cp_flags,
                    buf_indices=[cp_hm_s, cp_send_s],
                    tiling_bytes=unp_til,
                )
                unp_off = _add_cp_gen_record(unp_rec)
                ev_scan_cur = pb.alloc_event(vec_count)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                    record_offset=unp_off,
                    vec_begin=vec_begin,
                    vec_count=vec_count,
                    dep_event=ev_pre_unpack,
                    trig_event=ev_scan_cur,
                )
                if is_source_only:
                    # Rank 0: parallel multi-peer Dual-QP UDMA broadcast across all rounds + FinalShift on AIV 0!
                    bcast_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=base_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                        tiling_bytes=unp_til,
                    )
                    bcast_off = _add_cp_gen_record(bcast_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=bcast_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_scan_cur,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_pre_a2 = ev_scan_cur
                else:
                    for r in range(num_scan_rounds):
                        dist = 1 << r
                        can_send_r = (cp_rank + dist + 1 < cp_size)
                        can_recv_r = (cp_rank >= dist) and (cp_rank + 1 < cp_size)
                        if not (can_send_r or can_recv_r):
                            continue
                        r_til = pack_cp_shmem_tiling(
                            cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                            head_offset=head_offset, head_count=head_count,
                            seq_len=seq_len, seq_num=seq_num,
                            round_idx=r, num_rounds=num_scan_rounds, gen=1,
                        )
                        put_rec = pack_subtask_record(
                            kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                            flags=base_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                            buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                            tiling_bytes=r_til,
                        )
                        put_off = _add_cp_gen_record(put_rec)
                        ev_put_r = pb.alloc_event(1)
                        pb.add_vec_stage(
                            task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                            record_offset=put_off,
                            vec_begin=0,
                            vec_count=1,
                            dep_event=ev_scan_cur,
                            trig_event=ev_put_r,
                        )
                        ev_scan_cur = ev_put_r
                        if can_recv_r:
                            cube_rec = pack_subtask_record(
                                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_CUBE),
                                flags=base_cp_flags,
                                buf_indices=[cp_send_s, cp_recv_s, cp_tmpb_s],
                                tiling_bytes=r_til,
                            )
                            cube_off = _add_cp_gen_record(cube_rec)
                            ev_cube_r = pb.alloc_event(cube_count)
                            pb.add_cube_stage(
                                task_type=TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                                record_offset=cube_off,
                                cube_begin=cube_begin,
                                cube_count=cube_count,
                                dep_event=ev_scan_cur,
                                trig_event=ev_cube_r,
                            )
                            acc_rec = pack_subtask_record(
                                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_SYNC),
                                flags=base_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                                buf_indices=[cp_send_s, cp_recv_s, cp_tmpb_s],
                                tiling_bytes=r_til,
                            )
                            acc_off = _add_cp_gen_record(acc_rec)
                            ev_acc_r = pb.alloc_event(vec_count)
                            pb.add_vec_stage(
                                task_type=TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                                record_offset=acc_off,
                                vec_begin=vec_begin,
                                vec_count=vec_count,
                                dep_event=ev_cube_r,
                                trig_event=ev_acc_r,
                            )
                            ev_scan_cur = ev_acc_r
                    # Final 1-hop shift Put+Wait (1 AIV) -> Materialize (64 AIVs) -> ShiftAck (1 AIV)
                    shift_til = pack_cp_shmem_tiling(
                        cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                        head_offset=head_offset, head_count=head_count,
                        seq_len=seq_len, seq_num=seq_num,
                        round_idx=num_scan_rounds - 1, num_rounds=num_scan_rounds, gen=1,
                    )
                    shift_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=base_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_h0_s],
                        tiling_bytes=shift_til,
                    )
                    shift_off = _add_cp_gen_record(shift_rec)
                    ev_shift = pb.alloc_event(1)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=shift_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_scan_cur,
                        trig_event=ev_shift,
                    )
                    ev_pre_a2 = _emit_fwd_shift_mat_ack(ev_shift)
            if cp_rank > 0 and has_in_prefix:
                a2_use_init = True
                a2_init_slot = cp_h0_s

        # 3. A2: chunk_fwd_h (arch35 MIX 1:2, KEY_GK + FP32 state + balanced varlen partition)
        a2_til, a2_ws = pack_a2_tiling(
            batch=1,
            seq_len=seq_len,
            num_heads=head_count,
            num_cores=cube_count,
            is_varlen=is_varlen,
            seq_num=seq_num,
            seq_chunk_counts=seq_chunk_counts,
            use_initial_state=a2_use_init,
            store_final_state=store_final_state,
            state_head_offset=head_offset,
            state_head_stride=num_heads,
        )
        group_ws_max = max(group_ws_max, a2_ws)
        ws_cursor = align_up(group_ws_off + group_ws_max, 512)
        a2_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_FWD_H),
            flags=gate_flags | (KDA950_A2_FLAG_STORE_FINAL if store_final_state else 0),
            buf_indices=[
                FWD_BUF_KG, FWD_BUF_W, FWD_BUF_U, FWD_BUF_GK,
                a2_init_slot, cu_slot, ci_slot,
                FWD_BUF_H, FWD_BUF_V_NEW, final_slot,
                FWD_BUF_WORKSPACE,
            ],
            extra_u64=[group_ws_off],
            tiling_bytes=a2_til,
        )
        a2_off = pb.add_record(a2_rec)
        ev_a2 = pb.alloc_event(3 * cube_count)
        pb.add_mix_stage(
            task_type=TaskType.TASK_KDA_FS_FWD_H,
            record_offset=a2_off,
            cube_begin=cube_begin,
            cube_count=cube_count,
            dep_event=ev_pre_a2,
            trig_event=ev_a2,
        )

        # 4. A3: chunk_kda_fwd_finalize (default pure AIC on 950DT; direct token-major output)
        a3_til = pack_a3_tiling(
            batch=1,
            seq_num=seq_num,
            seq_len=seq_len,
            num_heads=head_count,
            total_chunks=total_chunks,
            num_cores=cube_count,
            is_varlen=is_varlen,
            output_sequence_major=True,
            state_v_first=False,
        )
        a3_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_FWD_FINALIZE),
            flags=KDA950_A3_FLAG_USE_AIV_MOVER if a3_use_aiv_mover else 0,
            buf_indices=[
                FWD_BUF_QG_SCALED, FWD_BUF_AQK, FWD_BUF_V_NEW, FWD_BUF_H,
                cu_slot, ci_slot, FWD_BUF_O_CORE,
            ],
            extra_u64=[head_offset, num_heads],
            tiling_bytes=a3_til,
        )
        a3_off = pb.add_record(a3_rec)
        if a3_use_aiv_mover:
            ev_a3 = pb.alloc_event(3 * cube_count)
            pb.add_mix_stage(
                task_type=TaskType.TASK_KDA_FS_FWD_FINALIZE,
                record_offset=a3_off,
                cube_begin=cube_begin,
                cube_count=cube_count,
                dep_event=ev_a2,
                trig_event=ev_a3,
            )
        else:
            ev_a3 = pb.alloc_event(cube_count)
            pb.add_cube_stage(
                task_type=TaskType.TASK_KDA_FS_FWD_FINALIZE,
                record_offset=a3_off,
                cube_begin=cube_begin,
                cube_count=cube_count,
                dep_event=ev_a2,
                trig_event=ev_a3,
            )
        a3_done_events.append(ev_a3)

        # 5a. Per-group GatedRMSNorm when OutProj is not fused
        if not fuse_o_proj and chunk is None:
            rn_til = pack_gated_rmsnorm_tiling(
                head_offset=head_offset,
                head_count=head_count,
                total_heads=num_heads,
                seq_len=seq_len,
                rms_eps=rms_norm_eps,
                row_start=0,
                row_count=seq_len,
            )
            rn_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_NORM),
                flags=0,
                buf_indices=[FWD_BUF_O_CORE, FWD_BUF_G_OUT, FWD_BUF_O_NORM_W, FWD_BUF_OUT, FWD_BUF_O_RSTD],
                tiling_bytes=rn_til,
            )
            rn_off = pb.add_record(rn_rec)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_NORM,
                record_offset=rn_off,
                vec_begin=vec_begin,
                vec_count=vec_count,
                dep_event=ev_a3,
                trig_event=EVENT_INVALID_ID,
            )

    # 5b. Token-block pipelined GatedRMSNorm (pure AIV) -> OutProj (pure-AIC BF16 GEMM)
    if fuse_o_proj:
        wo_slot, y_out_slot = o_proj_slots
        proj_dim = num_heads * 128
        a3_all_ev = (
            a3_done_events[0]
            if len(a3_done_events) == 1
            else pb.alloc_event_pair(a3_done_events[0], a3_done_events[1])
        )
        for blk in o_proj_blocks:
            rn_til = pack_gated_rmsnorm_tiling(
                head_offset=0,
                head_count=num_heads,
                total_heads=num_heads,
                seq_len=seq_len,
                rms_eps=rms_norm_eps,
                row_start=blk.row_start,
                row_count=blk.row_count,
            )
            rn_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_NORM),
                flags=0,
                buf_indices=[FWD_BUF_O_CORE, FWD_BUF_G_OUT, FWD_BUF_O_NORM_W, FWD_BUF_OUT, FWD_BUF_O_RSTD],
                tiling_bytes=rn_til,
            )
            rn_off = pb.add_record(rn_rec)
            ev_rn = pb.alloc_event(num_vecs)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_NORM,
                record_offset=rn_off,
                vec_begin=0,
                vec_count=num_vecs,
                dep_event=a3_all_ev,
                trig_event=ev_rn,
            )

            o_til = pack_bf16_gemm_tiling(
                m=blk.row_count, n=o_proj_n_out, k=proj_dim, layout="NT", output_bytes=2,
            )
            o_rec = pack_subtask_record(
                kind=int(TaskType.TASK_MATMUL),
                flags=0,
                buf_indices=[FWD_BUF_OUT, wo_slot, y_out_slot],
                extra_u64=[
                    blk.row_start * proj_dim * 2,
                    0,
                    blk.row_start * o_proj_n_out * 2,
                ],
                tiling_bytes=o_til,
            )
            o_off = pb.add_record(o_rec)
            pb.add_cube_stage(
                task_type=TaskType.TASK_MATMUL,
                record_offset=o_off,
                cube_begin=0,
                cube_count=num_cubes,
                dep_event=ev_rn,
                trig_event=EVENT_INVALID_ID,
            )

    runtime_bytes, subtask_bytes = pb.finalize()
    plan = Kda950FwdPlan(
        runtime_bytes=runtime_bytes,
        subtask_bytes=subtask_bytes,
        event_capacity=pb.event_capacity,
        workspace_bytes=max(512, ws_cursor),
        num_cube_cores=num_cubes,
        cp_policy=policy,
        effective_head_groups=eff_groups,
        a3_use_aiv_mover=bool(a3_use_aiv_mover),
        num_subtask_records=len(pb.records),
        g_proj_slots=g_proj_slots,
        o_proj_slots=o_proj_slots,
        cp_slots=cp_slots,
        cp_gen_record_indices=tuple(cp_gen_records),
        cp_halo_gen_index=cp_halo_gen_index,
    )
    _FWD_PLAN_CACHE[cache_key] = plan
    while len(_FWD_PLAN_CACHE) > _FWD_PLAN_CACHE_LIMIT:
        _FWD_PLAN_CACHE.popitem(last=False)
    return plan


# Canonical buffer indices for HyperMegaKda950 CP=1 backward launch (<= 64 slots)
BWD_BUF_SUBTASKS         = 0
BWD_BUF_Q                = 1
BWD_BUF_K                = 2
BWD_BUF_V                = 3
BWD_BUF_G                = 4
BWD_BUF_BETA             = 5
BWD_BUF_G_OUT            = 6
BWD_BUF_W_CONV_Q         = 7
BWD_BUF_W_CONV_K         = 8
BWD_BUF_W_CONV_V         = 9
BWD_BUF_A_LOG            = 10
BWD_BUF_DT_BIAS          = 11
BWD_BUF_O_NORM_W         = 12
BWD_BUF_CU_SEQLENS       = 13
BWD_BUF_CHUNK_INDICES    = 14
BWD_BUF_D_OUT_NORM       = 15
BWD_BUF_O_CORE           = 16
BWD_BUF_O_RSTD           = 17
# 14 forward-saved (or backward-recomputed) core tensors
BWD_BUF_V_CONV           = 18
BWD_BUF_Q_HAT            = 19
BWD_BUF_K_HAT            = 20
BWD_BUF_Q_RSTD           = 21
BWD_BUF_K_RSTD           = 22
BWD_BUF_BETA_EFF         = 23
BWD_BUF_GK               = 24
BWD_BUF_AQK              = 25
BWD_BUF_AKK              = 26
BWD_BUF_W                = 27
BWD_BUF_QG               = 28
BWD_BUF_KG               = 29
BWD_BUF_V_NEW            = 30
BWD_BUF_H                = 31
# 11 backward scratch tensors (slots 39,40,41,35 double as recompute q_conv,k_conv,u,qg_scaled before A4)
BWD_BUF_D_O_CORE         = 32
BWD_BUF_D_O_NORM_W_PART  = 33
BWD_BUF_D_AQK            = 34
BWD_BUF_DV_LOCAL         = 35  # also recompute qg_scaled before A4
BWD_BUF_DQ_RAW           = 36
BWD_BUF_DH               = 37
BWD_BUF_DV_SCAN          = 38
BWD_BUF_DQ_CONV          = 39  # also recompute q_conv before A4
BWD_BUF_DK_CONV          = 40  # also recompute k_conv before A4
BWD_BUF_DV_CONV          = 41  # also recompute u before A4
BWD_BUF_D_BETA_EFF       = 42
BWD_BUF_WORKSPACE        = 43
# 12 output gradients
BWD_BUF_DQ_OUT           = 44
BWD_BUF_DK_OUT           = 45
BWD_BUF_DV_OUT           = 46
BWD_BUF_DG_OUT           = 47  # grad w.r.t. g (decay gate input)
BWD_BUF_DBETA_OUT        = 48
BWD_BUF_DG_NORM_OUT      = 49  # grad w.r.t. g_out (GatedRMSNorm gate input)
BWD_BUF_DW_CONV_Q        = 50
BWD_BUF_DW_CONV_K        = 51
BWD_BUF_DW_CONV_V        = 52
BWD_BUF_DA_LOG_OUT       = 53
BWD_BUF_DDT_BIAS_OUT     = 54
BWD_BUF_DO_NORM_W_OUT    = 55
BWD_CORE_BUFFER_COUNT    = 56


@dataclass(frozen=True)
class Kda950BwdPlan:
    """Cached, immutable static AIMix schedule for one 950DT backward shape (CP=1 and CP=2..128)."""

    runtime_bytes: bytes
    subtask_bytes: bytes
    event_capacity: int
    workspace_bytes: int
    num_cube_cores: int
    is_recompute: bool
    num_subtask_records: int
    o_proj_slots: tuple[int, ...]  # (d_y, w_o, out_norm, dW_o) when fused
    g_proj_slots: tuple[int, ...]  # (hidden_states, w_g, dX_g, dW_g) when fused
    cp_slots: tuple[int, ...] = () # (comm_send, comm_recv, cp_conv_state, cp_dhm, cp_scan_tmp_b, cp_dht, cp_h0)
    cp_gen_record_indices: tuple[int, ...] = ()
    cp_policy: CpPolicy = CpPolicy("local", "local")
    # Position in cp_gen_record_indices, absent for attention-only plans.
    cp_halo_gen_index: int | None = None
    # Device cache entries can outlive this plan and its Python address.
    cache_token: object = field(default_factory=object, init=False, compare=False, repr=False)


_BWD_PLAN_CACHE: OrderedDict[tuple, Kda950BwdPlan] = OrderedDict()
_BWD_PLAN_CACHE_LIMIT = 128


def clear_bwd_plan_cache() -> None:
    """Clear cached 950DT backward schedule plans."""
    _BWD_PLAN_CACHE.clear()


def build_kda950_bwd_plan(
    *,
    num_cubes: int,
    num_heads: int,
    seq_len: int,
    total_chunks: int,
    seq_num: int,
    is_varlen: bool,
    seq_chunk_counts: tuple[int, ...] | None,
    scale: float,
    lower_bound: float,
    qk_norm_eps: float,
    rms_norm_eps: float,
    is_recompute: bool,
    o_proj_n_out: int = 0,
    g_proj_k_in: int = 0,
    low_rank_hidden: int = 0,
    head_groups: int = 2,
    cp_size: int = 1,
    cp_mode: str = "auto",
    reduce_param_grads: bool = True,
    cp_rank: int = 0,
    has_in_prefix: bool = False,
    has_out_suffix: bool = False,
    zero_trans: bool = True,
    first_seg_end: int = 0,
    last_seg_start: int = 0,
    prefix_history: int = 0,
    chunk: ChunkOptions | None = None,
    fold_beta: int = 0,
) -> Kda950BwdPlan:
    """Build or fetch a cached 950DT pure-BF16 backward AIMix schedule (CP=1 and CP=2..128)."""
    is_cp = int(cp_size) > 1
    external_step = chunk is not None and chunk.external_step
    if fold_beta not in (0, 1, 2) or (external_step and fold_beta):
        raise ValueError("Expected a scalar beta or an internal per-channel sigmoid with multiplier 1 or 2")
    prepared = bool(fold_beta or external_step)
    gate_flags = KDA950_FLAG_NATURAL_GK if prepared else 0
    if chunk is not None:
        if low_rank_hidden or o_proj_n_out or g_proj_k_in or reduce_param_grads:
            raise ValueError("Chunk attention requires external projections and rank-local parameter gradients")
        if is_cp and (chunk.initial or chunk.final or chunk.final_grad):
            raise ValueError("Explicit boundary states require CP1")
    policy = select_cp_policy(
        cp_size, num_heads, 2 * num_cubes, cp_mode, reduce_param_grads=reduce_param_grads,
    )
    # CP exchanges a single contiguous range of heads.
    eff_groups = 1
    num_scan_rounds = cp_scan_num_rounds(int(cp_size)) if is_cp else 0
    eff_first_seg_end = int(first_seg_end) if (is_cp and first_seg_end > 0) else int(seq_len)
    # Only a new, outgoing document shorter than the 4-tap convolution
    # starts with a zero state and fits in the short-suffix epilogue.
    short_suffix = (
        not fold_beta and not chunk and is_cp and is_varlen and has_out_suffix and cp_rank + 1 < cp_size
        and (last_seg_start > 0 or not has_in_prefix) and 0 < seq_len - last_seg_start <= 3
    )
    short_prefix = not chunk and not fold_beta and is_cp and is_varlen and has_in_prefix and 0 < prefix_history <= 3
    cache_key = (
        chunk,
        fold_beta,
        int(num_cubes),
        int(num_heads),
        int(seq_len),
        int(total_chunks),
        int(seq_num),
        bool(is_varlen),
        seq_chunk_counts,
        float(scale),
        float(lower_bound),
        float(qk_norm_eps),
        float(rms_norm_eps),
        bool(is_recompute),
        short_prefix,
        int(o_proj_n_out),
        int(g_proj_k_in),
        int(low_rank_hidden),
        int(eff_groups),
        int(cp_size),
        policy,
        int(cp_rank),
        bool(has_in_prefix) if is_cp else False,
        bool(has_out_suffix) if is_cp else False,
        bool(zero_trans) if is_cp else True,
        eff_first_seg_end if is_cp else 0,
        int(last_seg_start) if is_cp else 0,
    )
    cached = _BWD_PLAN_CACHE.get(cache_key)
    if cached is not None:
        _BWD_PLAN_CACHE.move_to_end(cache_key)
        return cached

    fuse_o_proj = o_proj_n_out > 0
    fuse_g_proj = g_proj_k_in > 0
    proj_dim = num_heads * 128

    next_buf = BWD_CORE_BUFFER_COUNT
    o_proj_slots: tuple[int, ...] = ()
    if fuse_o_proj:
        o_proj_slots = (next_buf, next_buf + 1, next_buf + 2, next_buf + 3)
        next_buf += 4
    g_proj_slots: tuple[int, ...] = ()
    if fuse_g_proj:
        g_proj_slots = (next_buf, next_buf + 1, next_buf + 2, next_buf + 3)
        next_buf += 4
    gate_start = next_buf
    if low_rank_hidden:
        if fuse_g_proj or fuse_o_proj or low_rank_hidden < 0:
            raise ValueError("Low-rank gates require separate output projection and no full-rank gate")
        # X, Fa, Fb, Ga, Gb, Fmid, Gmid. Backward also needs four dW, two dX and two dMid.
        next_buf += 15
    cp_slots: tuple[int, ...] = ()
    if is_cp:
        # (comm_send, comm_recv, cp_conv_state, cp_dhm, cp_scan_tmp_b, cp_dht, cp_h0)
        cp_slots = tuple(range(next_buf, next_buf + 7))
        next_buf += 7

    num_vecs = 2 * num_cubes
    n_cp_stages = (10 + 3 * num_scan_rounds) if is_cp else 0
    raw_beta_slot = next_buf + (3 if chunk and not is_cp else 0)
    est_tasks = (num_cubes * 3) * (10 + (3 if is_recompute else 0) + n_cp_stages) + 128
    if fold_beta:
        est_tasks += 3 * num_vecs
    if low_rank_hidden:
        est_tasks += 8 * num_cubes
    est_events = (32 + n_cp_stages * 2) * ATOMIC_ADD_VALUE_LEN
    pb = _PlanBuilder(num_cubes=num_cubes, max_tasks=est_tasks, max_events=max(2048, est_events))

    cu_slot = BWD_BUF_CU_SEQLENS if is_varlen else KDA950_INVALID_BUF
    ci_slot = BWD_BUF_CHUNK_INDICES if is_varlen else KDA950_INVALID_BUF
    ws_bytes = 512
    cp_gen_records: list[int] = []
    cp_halo_gen_index = None

    def _add_cp_gen_record(rec_bytes: bytes) -> int:
        cp_gen_records.append(len(pb.records))
        return pb.add_record(rec_bytes)

    # Slots mirror forward, then dFa, dFb, dGa, dGb, dXf, dXg, dFmid and dGmid.
    # Branch 0 is F (decay), branch 1 is G (output).
    def gate_a_backward(branch: int, ready: int) -> None:
        a = gate_start + 1 + 2 * branch
        da = a + 6
        dx, dmid = gate_start + 11 + branch, gate_start + 13 + branch
        pb.gate_gemm((dmid, gate_start, da), 128, low_rank_hidden, seq_len, "TN", dep=ready)
        pb.gate_gemm((dmid, a, dx), seq_len, low_rank_hidden, 128, "NN")

    def gate_backward(branch: int, grad: int, ready: int, *, defer_a: bool = False) -> None:
        b = gate_start + 2 + 2 * branch
        db = b + 6
        mid, dmid = gate_start + 5 + branch, gate_start + 13 + branch
        mid_ready = EVENT_INVALID_ID if defer_a else pb.alloc_event(num_cubes)
        pb.gate_gemm((grad, b, dmid), seq_len, 128, proj_dim, "NN", dep=ready, done=mid_ready)
        pb.gate_gemm((grad, mid, db), proj_dim, 128, seq_len, "TN")
        if not defer_a:
            gate_a_backward(branch, mid_ready)

    # Wave B0a/B0b: Optional fused BF16 OutProjBwd on AIC
    ev_do_norm = EVENT_INVALID_ID
    if fuse_o_proj:
        dy_slot, wo_slot, out_norm_slot, dwo_slot = o_proj_slots
        # d_out_norm = d_y @ W_o  (NN: [S, proj_dim] = [S, o_proj_n_out] @ [o_proj_n_out, proj_dim])
        dxo_til = pack_bf16_gemm_tiling(m=seq_len, n=proj_dim, k=o_proj_n_out, layout="NN", output_bytes=2)
        dxo_rec = pack_subtask_record(
            kind=int(TaskType.TASK_MATMUL),
            flags=0,
            buf_indices=[dy_slot, wo_slot, BWD_BUF_D_OUT_NORM],
            extra_u64=[0, 0, 0],
            tiling_bytes=dxo_til,
        )
        dxo_off = pb.add_record(dxo_rec)
        ev_do_norm = pb.alloc_event(num_cubes)
        pb.add_cube_stage(
            task_type=TaskType.TASK_MATMUL,
            record_offset=dxo_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=EVENT_INVALID_ID,
            trig_event=ev_do_norm,
        )
        # dW_o = d_y^T @ out_norm (TN: [o_proj_n_out, proj_dim] = [o_proj_n_out, S] @ [S, proj_dim])
        # Queued right after d_out_norm on AIC -> runs CONCURRENTLY with GatedRMSNormBwd on 64 AIVs!
        dwo_til = pack_bf16_gemm_tiling(m=o_proj_n_out, n=proj_dim, k=seq_len, layout="TN", output_bytes=2)
        dwo_rec = pack_subtask_record(
            kind=int(TaskType.TASK_MATMUL),
            flags=0,
            buf_indices=[dy_slot, out_norm_slot, dwo_slot],
            extra_u64=[0, 0, 0],
            tiling_bytes=dwo_til,
        )
        dwo_off = pb.add_record(dwo_rec)
        pb.add_cube_stage(
            task_type=TaskType.TASK_MATMUL,
            record_offset=dwo_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=EVENT_INVALID_ID,
            trig_event=EVENT_INVALID_ID,
        )

    # Wave B0: GatedRMSNormBwd (pure AIV, 64 workers)
    rn_bwd_til = pack_gated_rmsnorm_tiling(
        head_offset=0,
        head_count=num_heads,
        total_heads=num_heads,
        seq_len=seq_len,
        rms_eps=rms_norm_eps,
        row_start=0,
        row_count=seq_len,
    )
    rn_bwd_rec = pack_subtask_record(
        kind=int(TaskType.TASK_KDA_NORM_GRAD),
        flags=0,
        buf_indices=[
            BWD_BUF_D_OUT_NORM, BWD_BUF_O_CORE, BWD_BUF_G_OUT, BWD_BUF_O_NORM_W, BWD_BUF_O_RSTD,
            BWD_BUF_D_O_CORE, BWD_BUF_DG_NORM_OUT, BWD_BUF_D_O_NORM_W_PART,
        ],
        tiling_bytes=rn_bwd_til,
    )
    rn_bwd_off = pb.add_record(rn_bwd_rec)

    raw_qkv = [BWD_BUF_Q, BWD_BUF_K, BWD_BUF_V] if chunk else [BWD_BUF_DQ_OUT, BWD_BUF_DK_OUT, BWD_BUF_DV_OUT]
    folded_qkv = [BWD_BUF_DQ_CONV, BWD_BUF_DK_CONV, BWD_BUF_V_CONV]

    def recompute_conv(dest: list[int], ready: int) -> int:
        # Materialize the three convolved inputs. In the folded path the final
        # dQ/dK/dV outputs can hold them until the convolution backward consumes them.
        r0_conv_state = cp_slots[2] if (is_cp and has_in_prefix) else KDA950_INVALID_BUF
        r0_flags = (KDA950_SHORTCONV_FLAG_VARLEN if is_varlen else 0) | (
            KDA950_SHORTCONV_FLAG_HAS_CONV_STATE if (is_cp and has_in_prefix) else 0
        )
        sc_til = pack_shortconv_tiling(
            head_offset=0, head_count=num_heads, total_heads=num_heads,
            seq_len=seq_len, seq_num=seq_num,
        )
        sc_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_CONV),
            flags=r0_flags,
            buf_indices=[
                BWD_BUF_Q, BWD_BUF_K, BWD_BUF_V,
                BWD_BUF_W_CONV_Q, BWD_BUF_W_CONV_K, BWD_BUF_W_CONV_V,
                cu_slot, r0_conv_state, KDA950_INVALID_BUF,
                *dest,
            ],
            tiling_bytes=sc_til,
        )
        sc_off = pb.add_record(sc_rec)
        ev_r0 = pb.alloc_event(num_vecs)
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_CONV,
            record_offset=sc_off,
            vec_begin=0,
            vec_count=num_vecs,
            dep_event=ready,
            trig_event=ev_r0,
        )
        return ev_r0

    if is_recompute:
        # In recompute mode with fused g_proj, dX_g can overlap with Wave R0 (ShortConvSilu) on idle AICs!
        if low_rank_hidden or fuse_g_proj:
            ev_norm_done = pb.alloc_event(num_vecs)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_NORM_GRAD, record_offset=rn_bwd_off,
                vec_begin=0, vec_count=num_vecs, dep_event=ev_do_norm, trig_event=ev_norm_done,
            )
        if low_rank_hidden:
            gate_backward(1, BWD_BUF_DG_NORM_OUT, ev_norm_done, defer_a=is_cp)
        elif fuse_g_proj:
            _, wg_slot, dxg_slot, _ = g_proj_slots
            dxg_til = pack_bf16_gemm_tiling(m=seq_len, n=g_proj_k_in, k=proj_dim, layout="NN", output_bytes=2)
            dxg_rec = pack_subtask_record(
                kind=int(TaskType.TASK_MATMUL),
                flags=0,
                buf_indices=[BWD_BUF_DG_NORM_OUT, wg_slot, dxg_slot],
                extra_u64=[0, 0, 0],
                tiling_bytes=dxg_til,
            )
            dxg_off = pb.add_record(dxg_rec)
            pb.add_cube_stage(
                task_type=TaskType.TASK_MATMUL,
                record_offset=dxg_off,
                cube_begin=0,
                cube_count=num_cubes,
                dep_event=ev_norm_done,
                trig_event=EVENT_INVALID_ID,
            )
        elif chunk is None:
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_NORM_GRAD,
                record_offset=rn_bwd_off,
                vec_begin=0,
                vec_count=num_vecs,
                dep_event=ev_do_norm,
                trig_event=EVENT_INVALID_ID,
            )
        ev_r0 = EVENT_INVALID_ID
        if chunk is None:
            ev_r0 = recompute_conv(raw_qkv if fold_beta else folded_qkv, ev_r0)
        if fold_beta:
            ev_r0 = _fold_beta(pb, [*raw_qkv, raw_beta_slot, *folded_qkv], num_vecs, seq_len * num_heads,
                               qk_norm_eps, fold_beta, ev_r0)

        # Wave R1: A1 (MIX 1:2, output_save=True) -> recomputes gk, aqk, akk, w, u(41), qg, kg, qg_scaled(35), q/k_hat, rstd, beta_eff
        a1_til, a1_ws = pack_a1_tiling(
            batch=1, seq_num=seq_num, seq_len=seq_len, num_heads=num_heads,
            total_chunks=total_chunks, num_cores=num_cubes, scale=scale,
            lower_bound=lower_bound, epsilon=qk_norm_eps, is_varlen=is_varlen,
            input_sequence_major=True, has_dt_bias=not external_step, use_qk_l2norm=not prepared,
            external_step=external_step,
            use_beta_sigmoid=not prepared, output_save=True,
        )
        ws_bytes = max(ws_bytes, a1_ws)
        r1_q, r1_k = raw_qkv[:2] if chunk and not fold_beta else folded_qkv[:2]
        prep_flags = 0 if prepared else KDA950_A1_FLAG_NORM_L2 | KDA950_A1_FLAG_BETA_SIGMOID
        if external_step:
            prep_flags |= KDA950_A1_FLAG_EXTERNAL_STEP
        a1_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_FWD_PREPARE),
            flags=KDA950_A1_FLAG_OUTPUT_SAVE | prep_flags,
            buf_indices=[
                r1_q, r1_k, BWD_BUF_V_CONV, BWD_BUF_G, BWD_BUF_BETA,
                BWD_BUF_A_LOG, BWD_BUF_DT_BIAS, cu_slot, ci_slot,
                BWD_BUF_GK, BWD_BUF_AQK, BWD_BUF_AKK, BWD_BUF_W, BWD_BUF_DV_CONV,
                BWD_BUF_QG, BWD_BUF_KG, BWD_BUF_DV_LOCAL,
                BWD_BUF_Q_HAT, BWD_BUF_K_HAT, BWD_BUF_Q_RSTD, BWD_BUF_K_RSTD, BWD_BUF_BETA_EFF,
                BWD_BUF_WORKSPACE,
            ],
            extra_u64=[0, 0, num_heads],
            tiling_bytes=a1_til,
        )
        a1_off = pb.add_record(a1_rec)
        ev_r1 = pb.alloc_event(3 * num_cubes)
        pb.add_mix_stage(
            task_type=TaskType.TASK_KDA_FS_FWD_PREPARE,
            record_offset=a1_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=ev_r0,
            trig_event=ev_r1,
        )
        # Wave R2: A2 (MIX 1:2, store_final=False) -> recomputes h(31), v_new(30)
        r2_use_init = bool(is_cp and cp_rank > 0 and has_in_prefix)
        r2_init_slot = cp_slots[6] if r2_use_init else KDA950_INVALID_BUF
        if chunk is not None and chunk.initial:
            r2_use_init = True
            r2_init_slot = BWD_CORE_BUFFER_COUNT
        a2_til, a2_ws = pack_a2_tiling(
            batch=1, seq_len=seq_len, num_heads=num_heads, num_cores=num_cubes,
            is_varlen=is_varlen, seq_num=seq_num, seq_chunk_counts=seq_chunk_counts,
            use_initial_state=r2_use_init, store_final_state=False,
            state_head_offset=0, state_head_stride=num_heads,
        )
        ws_bytes = max(ws_bytes, a2_ws)
        a2_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_FWD_H),
            flags=gate_flags,
            buf_indices=[
                BWD_BUF_KG, BWD_BUF_W, BWD_BUF_DV_CONV, BWD_BUF_GK,
                r2_init_slot, cu_slot, ci_slot,
                BWD_BUF_H, BWD_BUF_V_NEW, KDA950_INVALID_BUF, BWD_BUF_WORKSPACE,
            ],
            extra_u64=[0],
            tiling_bytes=a2_til,
        )
        a2_off = pb.add_record(a2_rec)
        ev_pre_a4 = pb.alloc_event(3 * num_cubes)
        pb.add_mix_stage(
            task_type=TaskType.TASK_KDA_FS_FWD_H,
            record_offset=a2_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=ev_r1,
            trig_event=ev_pre_a4,
        )
    elif chunk is not None:
        ev_pre_a4 = EVENT_INVALID_ID
    else:
        ev_pre_a4 = pb.alloc_event(num_vecs)
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_NORM_GRAD,
            record_offset=rn_bwd_off,
            vec_begin=0,
            vec_count=num_vecs,
            dep_event=ev_do_norm,
            trig_event=ev_pre_a4,
        )

    # Wave B1: A4 (chunk_kda_bwd_prepare, MIX 1:2, zero workspace, doTokenMajor=True)
    a4_til = pack_a4_tiling(
        batch=1, num_heads=num_heads, seq_len=seq_len, total_chunks=total_chunks,
        seq_num=seq_num, is_varlen=is_varlen, scale=scale,
    )
    a4_rec = pack_subtask_record(
        kind=int(TaskType.TASK_KDA_FS_BWD_PREPARE),
        flags=KDA950_A4_FLAG_DO_TOKEN_MAJOR,
        buf_indices=[
            BWD_BUF_AQK, BWD_BUF_V_NEW, BWD_BUF_D_O_CORE, BWD_BUF_H,
            cu_slot, ci_slot,
            BWD_BUF_D_AQK, BWD_BUF_DV_LOCAL, BWD_BUF_DQ_RAW,
        ],
        tiling_bytes=a4_til,
    )
    a4_off = pb.add_record(a4_rec)
    ev_a4 = pb.alloc_event(3 * num_cubes)
    pb.add_mix_stage(
        task_type=TaskType.TASK_KDA_FS_BWD_PREPARE,
        record_offset=a4_off,
        cube_begin=0,
        cube_count=num_cubes,
        dep_event=ev_pre_a4,
        trig_event=ev_a4,
    )

    # Wave B1.5 (CP only): Zero-SyncAll Head-Group Suffix Doubling PrefixSum -> cp_dht
    ev_pre_a5 = ev_a4
    initial_grad = chunk is not None and chunk.initial
    a5_dht_slot = BWD_CORE_BUFFER_COUNT + 1 if chunk and chunk.final_grad else KDA950_INVALID_BUF
    a5_dh0_slot = BWD_CORE_BUFFER_COUNT + 2 if initial_grad else KDA950_INVALID_BUF
    if is_cp:
        cp_send_s, cp_recv_s, cp_conv_s, cp_dhm_s, cp_tmpb_s, cp_dht_s, _ = cp_slots
        bwd_group_specs: list[tuple[int, int, int, int]] = []
        if eff_groups == 1:
            bwd_group_specs.append((0, num_cubes, 0, num_heads))
        else:
            c0 = num_cubes // 2
            h0 = num_heads // 2
            bwd_group_specs.append((0, c0, 0, h0))
            bwd_group_specs.append((c0, num_cubes - c0, h0, num_heads - h0))

        pp_ws_cursor = 0
        dht_done_events: list[int] = []
        bwd_cp_flags = (
            KDA950_CP_FLAG_IS_BWD
            | (KDA950_CP_FLAG_VARLEN if is_varlen else 0)
            | (KDA950_CP_FLAG_HAS_IN_PREFIX if has_in_prefix else 0)
            | (KDA950_CP_FLAG_HAS_OUT_SUFFIX if has_out_suffix else 0)
            | (KDA950_CP_FLAG_ZERO_TRANS if zero_trans else 0)
        )
        for cube_begin, cube_count, head_offset, head_count in bwd_group_specs:
            vec_begin = 2 * cube_begin
            vec_count = 2 * cube_count
            use_direct_merge = policy.state == "allgather"
            ev_pre_unpack = ev_a4
            if has_in_prefix:
                pp_bwd_til, pp_bwd_ws = pack_cp_pre_process_bwd_tiling(
                    head_offset=head_offset,
                    head_count=head_count,
                    total_heads=num_heads,
                    seq_len=seq_len,
                    bos=0,
                    eos=eff_first_seg_end,
                    num_cores=cube_count,
                    scale=scale,
                )
                pp_bwd_off_ws = pp_ws_cursor
                pp_ws_cursor = align_up(pp_ws_cursor + pp_bwd_ws, 512)
                pp_bwd_dst = cp_send_s if use_direct_merge else cp_dhm_s
                pp_bwd_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_BWD_INIT),
                    flags=gate_flags | KDA950_CP_FLAG_DO_TOKEN_MAJOR,
                    buf_indices=[
                        BWD_BUF_QG, BWD_BUF_KG, BWD_BUF_W, BWD_BUF_D_O_CORE,
                        BWD_BUF_DV_LOCAL, BWD_BUF_GK, pp_bwd_dst, BWD_BUF_WORKSPACE,
                    ],
                    extra_u64=[pp_bwd_off_ws, int(short_prefix)],
                    tiling_bytes=pp_bwd_til,
                )
                pp_bwd_rec_off = pb.add_record(pp_bwd_rec)
                ev_pre_unpack = pb.alloc_event(3 * cube_count)
                pb.add_mix_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_BWD_INIT,
                    record_offset=pp_bwd_rec_off,
                    cube_begin=cube_begin,
                    cube_count=cube_count,
                    dep_event=ev_a4,
                    trig_event=ev_pre_unpack,
                )

            is_bwd_source_only = (cp_rank + 1 == cp_size)
            is_bwd_sink_only = (cp_rank == 0)

            def _emit_bwd_shift_mat_ack(dep_ev: int) -> int:
                s_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=num_scan_rounds, gen=1,
                )
                mat_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=bwd_cp_flags | KDA950_CP_FLAG_SHIFT_MAT,
                    # Last scan GEMM has consumed tmpB. Retain the FP32 tail until Halo backward.
                    buf_indices=[cp_send_s, cp_recv_s, cp_dht_s,
                                 cp_tmpb_s if short_suffix else KDA950_INVALID_BUF],
                    tiling_bytes=s_til,
                )
                mat_off = _add_cp_gen_record(mat_rec)
                ev_mat = pb.alloc_event(vec_count)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=mat_off,
                    vec_begin=vec_begin,
                    vec_count=vec_count,
                    dep_event=dep_ev,
                    trig_event=ev_mat,
                )
                ack_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=bwd_cp_flags | KDA950_CP_FLAG_SHIFT_ACK,
                    buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                    tiling_bytes=s_til,
                )
                ack_off = _add_cp_gen_record(ack_rec)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=ack_off,
                    vec_begin=0,
                    vec_count=1,
                    dep_event=ev_mat,
                    trig_event=EVENT_INVALID_ID,
                )
                return ev_mat

            # During dHT exchange, finish G. In recompute the intervening MIX stages
            # already joined every Cube that wrote dGmid alongside the short convolution.
            if low_rank_hidden:
                if is_recompute:
                    gate_a_backward(1, ev_pre_unpack)
                else:
                    gate_backward(1, BWD_BUF_DG_NORM_OUT, ev_pre_unpack)

            if use_direct_merge:
                # CP <= 8 fast path: Zero-Copy Direct PreProcessBwd->commSend + 1-Hop Parallel Multi-Peer
                # Dual-QP UDMA Upper-Triangular Exchange + Arch35 Direct-L0C-to-UB MergeMix!
                ag_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=0, head_count=num_heads,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=0, gen=1,
                )
                ev_pre_ag = ev_pre_unpack
                need_mask = (cp_rank > 0) and ((not has_in_prefix) or (zero_trans and cp_rank + 1 < cp_size))
                if need_mask:
                    mask_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_DIRECT_MASK_HM,
                        buf_indices=[cp_send_s],
                        tiling_bytes=ag_til,
                    )
                    mask_off = _add_cp_gen_record(mask_rec)
                    ev_pre_ag = pb.alloc_event(vec_count)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                        record_offset=mask_off,
                        vec_begin=vec_begin,
                        vec_count=vec_count,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_pre_ag,
                    )
                ag_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=bwd_cp_flags | KDA950_CP_FLAG_DIRECT_AG,
                    buf_indices=[cp_send_s, cp_recv_s],
                    tiling_bytes=ag_til,
                )
                ag_off = _add_cp_gen_record(ag_rec)
                if is_bwd_source_only:
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ag_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_pre_ag,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_dht_g = ev_pre_ag
                else:
                    ev_ag = pb.alloc_event(int(cp_size))
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ag_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_pre_ag,
                        trig_event=ev_ag,
                    )
                    ev_post_merge = ev_ag
                    if has_out_suffix:
                        ws_bytes = max(ws_bytes, 3 * num_heads * 128 * 128 * 4)
                        merge_rec = pack_subtask_record(
                            kind=int(TaskType.TASK_KDA_FS_CP_SCAN_CUBE),
                            flags=bwd_cp_flags | KDA950_CP_FLAG_DIRECT_MERGE,
                            # Direct merge leaves the doubling scan's FP32 temporary free.
                            buf_indices=[cp_recv_s, BWD_BUF_WORKSPACE, cp_dht_s,
                                         cp_tmpb_s if short_suffix else KDA950_INVALID_BUF],
                            extra_u64=[0],
                            tiling_bytes=ag_til,
                        )
                        merge_off = _add_cp_gen_record(merge_rec)
                        ev_post_merge = pb.alloc_event(3 * cube_count)
                        pb.add_mix_stage(
                            task_type=TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                            record_offset=merge_off,
                            cube_begin=cube_begin,
                            cube_count=cube_count,
                            dep_event=ev_ag,
                            trig_event=ev_post_merge,
                        )
                    ack_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_DIRECT_AG_ACK,
                        buf_indices=[cp_send_s, cp_recv_s],
                        tiling_bytes=ag_til,
                    )
                    ack_off = _add_cp_gen_record(ack_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=ack_off,
                        vec_begin=0,
                        vec_count=int(cp_size),
                        dep_event=ev_post_merge,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_dht_g = ev_post_merge
            elif num_scan_rounds == 0:
                shift_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, num_rounds=0, gen=1,
                )
                if is_bwd_source_only:
                    unp_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                        flags=bwd_cp_flags,
                        buf_indices=[cp_dhm_s, cp_send_s],
                        tiling_bytes=shift_til,
                    )
                    unp_off = _add_cp_gen_record(unp_rec)
                    ev_unp = pb.alloc_event(vec_count)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                        record_offset=unp_off,
                        vec_begin=vec_begin,
                        vec_count=vec_count,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_unp,
                    )
                    put_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                        tiling_bytes=shift_til,
                    )
                    put_off = _add_cp_gen_record(put_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=put_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_unp,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_dht_g = ev_unp
                else:
                    wait_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                        tiling_bytes=shift_til,
                    )
                    wait_off = _add_cp_gen_record(wait_rec)
                    ev_shift = pb.alloc_event(1)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=wait_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_pre_unpack,
                        trig_event=ev_shift,
                    )
                    ev_dht_g = _emit_bwd_shift_mat_ack(ev_shift)
            elif is_bwd_sink_only:
                # Rank 0 in BWD only receives FinalShift from Rank 1 -> skip Unpack & intermediate rounds
                shift_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num,
                    round_idx=num_scan_rounds - 1, num_rounds=num_scan_rounds, gen=1,
                )
                wait_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                    flags=bwd_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                    buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                    tiling_bytes=shift_til,
                )
                wait_off = _add_cp_gen_record(wait_rec)
                ev_shift = pb.alloc_event(1)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                    record_offset=wait_off,
                    vec_begin=0,
                    vec_count=1,
                    dep_event=ev_pre_unpack,
                    trig_event=ev_shift,
                )
                ev_dht_g = _emit_bwd_shift_mat_ack(ev_shift)
            else:
                unp_til = pack_cp_shmem_tiling(
                    cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                    head_offset=head_offset, head_count=head_count,
                    seq_len=seq_len, seq_num=seq_num, round_idx=0, num_rounds=num_scan_rounds, gen=1,
                )
                unp_rec = pack_subtask_record(
                    kind=int(TaskType.TASK_KDA_FS_CP_SCAN_UPDATE),
                    flags=bwd_cp_flags,
                    buf_indices=[cp_dhm_s, cp_send_s],
                    tiling_bytes=unp_til,
                )
                unp_off = _add_cp_gen_record(unp_rec)
                ev_scan_cur = pb.alloc_event(vec_count)
                pb.add_vec_stage(
                    task_type=TaskType.TASK_KDA_FS_CP_SCAN_UPDATE,
                    record_offset=unp_off,
                    vec_begin=vec_begin,
                    vec_count=vec_count,
                    dep_event=ev_pre_unpack,
                    trig_event=ev_scan_cur,
                )
                if is_bwd_source_only:
                    # Rank cpSize-1: parallel multi-peer Dual-QP UDMA broadcast across all rounds + FinalShift on AIV 0!
                    bcast_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                        tiling_bytes=unp_til,
                    )
                    bcast_off = _add_cp_gen_record(bcast_rec)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=bcast_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_scan_cur,
                        trig_event=EVENT_INVALID_ID,
                    )
                    ev_dht_g = ev_scan_cur
                else:
                    for r in range(num_scan_rounds):
                        dist = 1 << r
                        can_send_r = (cp_rank > dist)
                        can_recv_r = (cp_rank > 0) and (cp_rank + dist < cp_size)
                        if not (can_send_r or can_recv_r):
                            continue
                        r_til = pack_cp_shmem_tiling(
                            cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                            head_offset=head_offset, head_count=head_count,
                            seq_len=seq_len, seq_num=seq_num,
                            round_idx=r, num_rounds=num_scan_rounds, gen=1,
                        )
                        put_rec = pack_subtask_record(
                            kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                            flags=bwd_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                            buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                            tiling_bytes=r_til,
                        )
                        put_off = _add_cp_gen_record(put_rec)
                        ev_put_r = pb.alloc_event(1)
                        pb.add_vec_stage(
                            task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                            record_offset=put_off,
                            vec_begin=0,
                            vec_count=1,
                            dep_event=ev_scan_cur,
                            trig_event=ev_put_r,
                        )
                        ev_scan_cur = ev_put_r
                        if can_recv_r:
                            cube_rec = pack_subtask_record(
                                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_CUBE),
                                flags=bwd_cp_flags,
                                buf_indices=[cp_send_s, cp_recv_s, cp_tmpb_s],
                                tiling_bytes=r_til,
                            )
                            cube_off = _add_cp_gen_record(cube_rec)
                            ev_cube_r = pb.alloc_event(cube_count)
                            pb.add_cube_stage(
                                task_type=TaskType.TASK_KDA_FS_CP_SCAN_CUBE,
                                record_offset=cube_off,
                                cube_begin=cube_begin,
                                cube_count=cube_count,
                                dep_event=ev_scan_cur,
                                trig_event=ev_cube_r,
                            )
                            acc_rec = pack_subtask_record(
                                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_SYNC),
                                flags=bwd_cp_flags | KDA950_CP_FLAG_UDMA_SCAN,
                                buf_indices=[cp_send_s, cp_recv_s, cp_tmpb_s],
                                tiling_bytes=r_til,
                            )
                            acc_off = _add_cp_gen_record(acc_rec)
                            ev_acc_r = pb.alloc_event(vec_count)
                            pb.add_vec_stage(
                                task_type=TaskType.TASK_KDA_FS_CP_SCAN_SYNC,
                                record_offset=acc_off,
                                vec_begin=vec_begin,
                                vec_count=vec_count,
                                dep_event=ev_cube_r,
                                trig_event=ev_acc_r,
                            )
                            ev_scan_cur = ev_acc_r
                    shift_til = pack_cp_shmem_tiling(
                        cp_size=cp_size, cp_rank=cp_rank, total_heads=num_heads,
                        head_offset=head_offset, head_count=head_count,
                        seq_len=seq_len, seq_num=seq_num,
                        round_idx=num_scan_rounds - 1, num_rounds=num_scan_rounds, gen=1,
                    )
                    shift_rec = pack_subtask_record(
                        kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                        flags=bwd_cp_flags | KDA950_CP_FLAG_FINAL_SHIFT | KDA950_CP_FLAG_UDMA_SCAN,
                        buf_indices=[cp_send_s, cp_recv_s, cp_dht_s],
                        tiling_bytes=shift_til,
                    )
                    shift_off = _add_cp_gen_record(shift_rec)
                    ev_shift = pb.alloc_event(1)
                    pb.add_vec_stage(
                        task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                        record_offset=shift_off,
                        vec_begin=0,
                        vec_count=1,
                        dep_event=ev_scan_cur,
                        trig_event=ev_shift,
                    )
                    ev_dht_g = _emit_bwd_shift_mat_ack(ev_shift)
            dht_done_events.append(ev_dht_g)

        ws_bytes = max(ws_bytes, pp_ws_cursor)
        ev_pre_a5 = (
            dht_done_events[0]
            if len(dht_done_events) == 1
            else pb.alloc_event_pair(dht_done_events[0], dht_done_events[1])
        )
        if (cp_rank + 1 < cp_size) and has_out_suffix:
            a5_dht_slot = cp_dht_s

    # Wave B2: A5 (chunk_gated_delta_rule_bwd_dhu, MIX 1:2, doTokenMajor=True, skipDh0Clear=True)
    fp32_products = chunk is not None or bool(fold_beta)
    a5_til, a5_ws = pack_a5_tiling(
        batch=1, num_heads=num_heads, seq_len=seq_len, total_chunks=total_chunks,
        seq_num=seq_num, is_varlen=is_varlen, has_dh0=initial_grad, scale=scale,
        num_cores=num_cubes, fp32_products=fp32_products, natural_gk=prepared,
    )
    ws_bytes = max(ws_bytes, a5_ws)
    a5_flags = KDA950_A5_FLAG_DO_TOKEN_MAJOR | KDA950_A5_FLAG_SKIP_DH0_CLEAR
    if fp32_products:
        a5_flags |= KDA950_A5_FLAG_FP32_PRODUCTS
    if cp_size == 1 and chunk is not None and (chunk.initial or chunk.final_grad):
        a5_flags |= KDA950_A5_FLAG_FP32_BOUNDARY
    a5_rec = pack_subtask_record(
        kind=int(TaskType.TASK_KDA_FS_BWD_DHU),
        flags=a5_flags,
        buf_indices=[
            BWD_BUF_QG, BWD_BUF_KG, BWD_BUF_W, BWD_BUF_D_O_CORE,
            BWD_BUF_GK, BWD_BUF_DV_LOCAL, a5_dht_slot,
            cu_slot, ci_slot,
            BWD_BUF_DH, a5_dh0_slot, BWD_BUF_DV_SCAN,
            BWD_BUF_WORKSPACE,
        ],
        extra_u64=[0],
        tiling_bytes=a5_til,
    )
    a5_off = pb.add_record(a5_rec)
    ev_a5 = pb.alloc_event(3 * num_cubes)
    pb.add_mix_stage(
        task_type=TaskType.TASK_KDA_FS_BWD_DHU,
        record_offset=a5_off,
        cube_begin=0,
        cube_count=num_cubes,
        dep_event=ev_pre_a5,
        trig_event=ev_a5,
    )

    # Wave B3: A6 (chunk_kda_bwd_finalize, MIX 1:2, hasQkL2Norm=True, zero-transpose token-major outputs)
    a6_til, a6_ws = pack_a6_tiling(
        batch=1, num_heads=num_heads, seq_len=seq_len, total_chunks=total_chunks,
        seq_num=seq_num, is_varlen=is_varlen, has_qk_l2norm=not prepared,
        scale=scale, lower_bound=lower_bound, num_cores=num_cubes,
        output_token_major=True, qk_token_major=False, v_token_major=True, raw_token_major=True,
    )
    ws_bytes = max(ws_bytes, a6_ws)
    gate_part_off, dt_bias_part_off = a6_stage12_offsets(num_cubes, total_chunks, num_heads)
    a6_rec = pack_subtask_record(
        kind=int(TaskType.TASK_KDA_FS_BWD_FINALIZE),
        flags=KDA950_A6_FLAG_EXTERNAL_STEP if external_step else 0,
        buf_indices=[
            BWD_BUF_Q_HAT, BWD_BUF_K_HAT, BWD_BUF_V_CONV, BWD_BUF_GK, BWD_BUF_BETA_EFF,
            BWD_BUF_AKK, BWD_BUF_V_NEW, BWD_BUF_H, BWD_BUF_DH, BWD_BUF_DV_SCAN,
            BWD_BUF_D_AQK, BWD_BUF_DQ_RAW,
            BWD_BUF_Q_RSTD, BWD_BUF_DQ_CONV, BWD_BUF_DV_CONV,
            BWD_BUF_K_RSTD, BWD_BUF_DK_CONV, BWD_BUF_D_BETA_EFF,
            BWD_BUF_G, BWD_BUF_A_LOG, BWD_BUF_DT_BIAS, BWD_BUF_DG_OUT,
            cu_slot, ci_slot, BWD_BUF_WORKSPACE,
        ],
        extra_u64=[0],
        tiling_bytes=a6_til,
    )
    a6_off = pb.add_record(a6_rec)
    ev_a6 = pb.alloc_event(3 * num_cubes)
    pb.add_mix_stage(
        task_type=TaskType.TASK_KDA_FS_BWD_FINALIZE,
        record_offset=a6_off,
        cube_begin=0,
        cube_count=num_cubes,
        dep_event=ev_a5,
        trig_event=ev_a6,
    )

    conv_ready = ev_a6
    if fold_beta:
        if chunk is None and not is_recompute:
            conv_ready = recompute_conv(raw_qkv, ev_a6)
        derivatives = [BWD_BUF_DQ_CONV, BWD_BUF_DK_CONV, BWD_BUF_DV_CONV]
        conv_ready = _fold_beta(
            pb, [*raw_qkv, raw_beta_slot, *derivatives, *derivatives, BWD_BUF_DBETA_OUT],
            num_vecs, seq_len * num_heads, qk_norm_eps, fold_beta, conv_ready, backward=True,
        )

    def finish() -> Kda950BwdPlan:
        runtime_bytes, subtask_bytes = pb.finalize()
        plan = Kda950BwdPlan(
            runtime_bytes=runtime_bytes,
            subtask_bytes=subtask_bytes,
            event_capacity=pb.event_capacity,
            workspace_bytes=align_up(ws_bytes, 512),
            num_cube_cores=num_cubes,
            cp_policy=policy,
            is_recompute=bool(is_recompute),
            num_subtask_records=len(pb.records),
            o_proj_slots=o_proj_slots,
            g_proj_slots=g_proj_slots,
            cp_slots=cp_slots,
            cp_gen_record_indices=tuple(cp_gen_records),
            cp_halo_gen_index=cp_halo_gen_index,
        )
        _BWD_PLAN_CACHE[cache_key] = plan
        while len(_BWD_PLAN_CACHE) > _BWD_PLAN_CACHE_LIMIT:
            _BWD_PLAN_CACHE.popitem(last=False)
        return plan


    if external_step:
        # A6 wrote the FP32 reverse scan. No parameter partials are produced.
        return finish()
    if chunk is not None:
        # No convolution tail, beta-logit chain rule or norm-weight reduction.
        # A6 still writes one FP32 gate and bias partial per head and chunk.
        reduce_record = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_PARAM_REDUCE),
            flags=0,
            buf_indices=[BWD_BUF_WORKSPACE, BWD_BUF_DA_LOG_OUT, BWD_BUF_DDT_BIAS_OUT],
            tiling_bytes=a6_til,
        )
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_FS_PARAM_REDUCE,
            record_offset=pb.add_record(reduce_record),
            vec_begin=0,
            vec_count=num_vecs,
            dep_event=conv_ready,
            trig_event=EVENT_INVALID_ID,
        )
        return finish()

    # Wave B4 (AIV): High-throughput ShortConvSiluBwd (+ split-token deterministic reduction for large shapes)
    # Dense uses HT=2, BT=56 -> N_TB=4 gives 3*(H/2)*4 = 192 tasks (exact 3 tasks/AIV across 64 AIVs, halves partials);
    # Varlen uses HT=4, BT=28 -> N_TB=8 gives 3*(H/4)*8 = 192 tasks (exact 3 tasks/AIV across 64 AIVs).
    # dwPartial aliases dead BWD_BUF_DQ_RAW (size H*S*128*4B >> N_TB*12*H*128*4B for S >= 96).
    dense_wide_conv = (not is_varlen) and (num_heads % 2 == 0)
    if dense_wide_conv and seq_len >= 512 and num_heads >= 16:
        conv_bwd_ntb = 4
    elif (not dense_wide_conv) and seq_len >= 512 and num_heads >= 16 and (num_heads % 4 == 0):
        conv_bwd_ntb = 8
    else:
        conv_bwd_ntb = 1
    conv_bwd_state_slot = cp_slots[2] if (is_cp and has_in_prefix) else KDA950_INVALID_BUF
    conv_bwd_state_flag = KDA950_CONVBWD_FLAG_HAS_CONV_STATE if (is_cp and has_in_prefix) else 0
    conv_bwd_til = pack_shortconv_tiling(
        head_offset=0, head_count=num_heads, total_heads=num_heads,
        seq_len=seq_len, seq_num=seq_num, num_token_blocks=conv_bwd_ntb,
    )
    tail_flags = (
        (0 if fold_beta else KDA950_CONVBWD_FLAG_FUSE_BETA_BWD)
        | KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE
        | KDA950_CONVBWD_FLAG_FUSE_STAGE12
    )
    # A pool shares one backward generation across sequence lengths. The ACK slot
    # layout must stay fixed even when the convolution changes its token blocking.
    use_direct_param_ag = policy.parameters == "allgather"
    fuse_param_pack = use_direct_param_ag and conv_bwd_ntb > 1
    ev_local_grads = EVENT_INVALID_ID
    ev_conv_bwd = EVENT_INVALID_ID
    if conv_bwd_ntb > 1:
        conv_bwd_flags = (KDA950_CONVBWD_FLAG_VARLEN if is_varlen else 0) | conv_bwd_state_flag
        conv_bwd_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_CONV_GRAD),
            flags=conv_bwd_flags,
            buf_indices=[
                BWD_BUF_Q, BWD_BUF_K, BWD_BUF_V,
                BWD_BUF_DQ_CONV, BWD_BUF_DK_CONV, BWD_BUF_DV_CONV,
                BWD_BUF_W_CONV_Q, BWD_BUF_W_CONV_K, BWD_BUF_W_CONV_V,
                cu_slot,
                BWD_BUF_DQ_OUT, BWD_BUF_DK_OUT, BWD_BUF_DV_OUT,
                BWD_BUF_DW_CONV_Q, BWD_BUF_DW_CONV_K, BWD_BUF_DW_CONV_V,
                KDA950_INVALID_BUF, KDA950_INVALID_BUF, KDA950_INVALID_BUF,
                KDA950_INVALID_BUF, KDA950_INVALID_BUF,
                KDA950_INVALID_BUF, KDA950_INVALID_BUF, KDA950_INVALID_BUF,
                BWD_BUF_DQ_RAW,       # 24: dwPartial (aliases dead dq_raw after A6)
                conv_bwd_state_slot,  # 25: cpConvStateIn
            ],
            extra_u64=[0, total_chunks, gate_part_off, dt_bias_part_off, num_vecs],
            tiling_bytes=conv_bwd_til,
        )
        conv_bwd_off = pb.add_record(conv_bwd_rec)
        ev_conv_bwd = pb.alloc_event(num_vecs)
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_CONV_GRAD,
            record_offset=conv_bwd_off,
            vec_begin=0,
            vec_count=num_vecs,
            dep_event=conv_ready,
            trig_event=ev_conv_bwd,
        )
        if fuse_param_pack:
            # Overlap Track 1 (AIV 0..31: ParamReduce+DirectPack -> 1-Hop UDMA ParamAG -> SumUnpack -> Ack)
            # concurrently with Track 2 (AIV 32..63: ConvHaloBwd) immediately upon ev_conv_bwd!
            param_vec_count = num_vecs // 2
            red_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_PARAM_REDUCE),
                flags=tail_flags | KDA950_CONVBWD_FLAG_PACK_CP_PARAM,
                buf_indices=[
                    BWD_BUF_DQ_RAW,
                    BWD_BUF_DW_CONV_Q, BWD_BUF_DW_CONV_K, BWD_BUF_DW_CONV_V,
                    BWD_BUF_D_BETA_EFF, BWD_BUF_BETA, BWD_BUF_DBETA_OUT,
                    BWD_BUF_D_O_NORM_W_PART, BWD_BUF_DO_NORM_W_OUT,
                    BWD_BUF_WORKSPACE, BWD_BUF_DA_LOG_OUT, BWD_BUF_DDT_BIAS_OUT,
                    cp_slots[0],  # 12: commSend (pack reduced FP32 params directly!)
                ],
                extra_u64=[0, total_chunks, gate_part_off, dt_bias_part_off, num_vecs],
                tiling_bytes=conv_bwd_til,
            )
            red_off = pb.add_record(red_rec)
            ev_local_grads = pb.alloc_event(param_vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_PARAM_REDUCE,
                record_offset=red_off,
                vec_begin=0,
                vec_count=param_vec_count,
                dep_event=ev_conv_bwd,
                trig_event=ev_local_grads,
            )
        else:
            red_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_PARAM_REDUCE),
                flags=tail_flags,
                buf_indices=[
                    BWD_BUF_DQ_RAW,
                    BWD_BUF_DW_CONV_Q, BWD_BUF_DW_CONV_K, BWD_BUF_DW_CONV_V,
                    BWD_BUF_D_BETA_EFF, BWD_BUF_BETA, BWD_BUF_DBETA_OUT,
                    BWD_BUF_D_O_NORM_W_PART, BWD_BUF_DO_NORM_W_OUT,
                    BWD_BUF_WORKSPACE, BWD_BUF_DA_LOG_OUT, BWD_BUF_DDT_BIAS_OUT,
                ],
                extra_u64=[0, total_chunks, gate_part_off, dt_bias_part_off, num_vecs],
                tiling_bytes=conv_bwd_til,
            )
            red_off = pb.add_record(red_rec)
            ev_local_grads = pb.alloc_event(num_vecs) if is_cp else EVENT_INVALID_ID
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_PARAM_REDUCE,
                record_offset=red_off,
                vec_begin=0,
                vec_count=num_vecs,
                dep_event=ev_conv_bwd,
                trig_event=ev_local_grads,
            )
    else:
        conv_bwd_flags = (KDA950_CONVBWD_FLAG_VARLEN if is_varlen else 0) | conv_bwd_state_flag | tail_flags
        conv_bwd_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_CONV_GRAD),
            flags=conv_bwd_flags,
            buf_indices=[
                BWD_BUF_Q, BWD_BUF_K, BWD_BUF_V,
                BWD_BUF_DQ_CONV, BWD_BUF_DK_CONV, BWD_BUF_DV_CONV,
                BWD_BUF_W_CONV_Q, BWD_BUF_W_CONV_K, BWD_BUF_W_CONV_V,
                cu_slot,
                BWD_BUF_DQ_OUT, BWD_BUF_DK_OUT, BWD_BUF_DV_OUT,
                BWD_BUF_DW_CONV_Q, BWD_BUF_DW_CONV_K, BWD_BUF_DW_CONV_V,
                BWD_BUF_D_BETA_EFF, BWD_BUF_BETA, BWD_BUF_DBETA_OUT,
                BWD_BUF_D_O_NORM_W_PART, BWD_BUF_DO_NORM_W_OUT,
                BWD_BUF_WORKSPACE, BWD_BUF_DA_LOG_OUT, BWD_BUF_DDT_BIAS_OUT,
                KDA950_INVALID_BUF,
                conv_bwd_state_slot,  # 25: cpConvStateIn
            ],
            extra_u64=[0, total_chunks, gate_part_off, dt_bias_part_off, num_vecs],
            tiling_bytes=conv_bwd_til,
        )
        conv_bwd_off = pb.add_record(conv_bwd_rec)
        ev_local_grads = pb.alloc_event(num_vecs) if is_cp else EVENT_INVALID_ID
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_CONV_GRAD,
            record_offset=conv_bwd_off,
            vec_begin=0,
            vec_count=num_vecs,
            dep_event=conv_ready,
            trig_event=ev_local_grads,
        )

    # Wave B4.5: only the internal reduction reserves workers for parameter traffic.
    # With local gradients the post-conv stage above writes all six outputs directly.
    halo_vec_begin = 0
    if policy.parameters != "local":
        param_vec_begin = 0
        param_vec_count = num_vecs // 2
        halo_vec_begin = param_vec_count
        param_bufs = [
            BWD_BUF_DW_CONV_Q, BWD_BUF_DW_CONV_K, BWD_BUF_DW_CONV_V,
            BWD_BUF_DA_LOG_OUT, BWD_BUF_DDT_BIAS_OUT, BWD_BUF_DO_NORM_W_OUT,
            cp_send_s, cp_recv_s,
        ]
        param_til = pack_cp_shmem_tiling(
            cp_size=cp_size,
            cp_rank=cp_rank,
            total_heads=num_heads,
            head_offset=0,
            head_count=num_heads,
            seq_len=seq_len,
            seq_num=seq_num,
            num_rounds=cp_param_num_rounds(int(cp_size)),
            gen=1,
        )
        # The single-block convolution emits local gradients, not a packed send
        # buffer. Reuse the same flat FP32 pack as the large-head butterfly.
        use_fused_butterfly = policy.parameters == "fused_butterfly"
        ev_param_ready = ev_local_grads
        if not fuse_param_pack and not use_fused_butterfly:
            ppack_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_PACK,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            ppack_off = _add_cp_gen_record(ppack_rec)
            ev_param_ready = pb.alloc_event(param_vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=ppack_off,
                vec_begin=param_vec_begin,
                vec_count=param_vec_count,
                dep_event=ev_local_grads,
                trig_event=ev_param_ready,
            )

        if use_direct_param_ag:
            # 1-hop parallel multi-peer Dual-QP UDMA ParamAllGather (~10 us) -> Deterministic Ascending SumUnpack -> Ack
            pag_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_DIRECT_AG,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            pag_off = _add_cp_gen_record(pag_rec)
            ev_pag = pb.alloc_event(int(cp_size))
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=pag_off,
                vec_begin=param_vec_begin,
                vec_count=int(cp_size),
                dep_event=ev_param_ready,
                trig_event=ev_pag,
            )

            psum_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_DIRECT_SUM,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            psum_off = _add_cp_gen_record(psum_rec)
            ev_psum = pb.alloc_event(param_vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=psum_off,
                vec_begin=param_vec_begin,
                vec_count=param_vec_count,
                dep_event=ev_pag,
                trig_event=ev_psum,
            )

            pack_ack_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_DIRECT_ACK,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            pack_ack_off = _add_cp_gen_record(pack_ack_rec)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=pack_ack_off,
                vec_begin=param_vec_begin,
                vec_count=int(cp_size),
                dep_event=ev_psum,
                trig_event=EVENT_INVALID_ID,
            )
        elif use_fused_butterfly:
            # Single-stage 100% UB-resident per-head Butterfly AllReduce (zero Pack/Unpack GM barriers!)
            pfused_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_FUSED,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            pfused_off = _add_cp_gen_record(pfused_rec)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=pfused_off,
                vec_begin=param_vec_begin,
                vec_count=param_vec_count,
                dep_event=ev_local_grads,
                trig_event=EVENT_INVALID_ID,
            )
        else:
            pred_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_REDUCE,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            pred_off = _add_cp_gen_record(pred_rec)
            ev_preduce = pb.alloc_event(param_vec_count)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=pred_off,
                vec_begin=param_vec_begin,
                vec_count=param_vec_count,
                dep_event=ev_param_ready,
                trig_event=ev_preduce,
            )

            punp_rec = pack_subtask_record(
                kind=int(TaskType.TASK_KDA_FS_CP_SCAN_PUT),
                flags=KDA950_CP_FLAG_PARAM_UNPACK,
                buf_indices=param_bufs,
                tiling_bytes=param_til,
            )
            punp_off = _add_cp_gen_record(punp_rec)
            pb.add_vec_stage(
                task_type=TaskType.TASK_KDA_FS_CP_SCAN_PUT,
                record_offset=punp_off,
                vec_begin=param_vec_begin,
                vec_count=param_vec_count,
                dep_event=ev_preduce,
                trig_event=EVENT_INVALID_ID,
            )

    # Halo and short-suffix dbeta are sequence dependencies in both modes.
    if is_cp:
        halo_bwd_til = pack_cp_shmem_tiling(
            cp_size=cp_size,
            cp_rank=cp_rank,
            total_heads=num_heads,
            head_offset=0,
            head_count=num_heads,
            seq_len=seq_len,
            seq_num=seq_num,
            boundary_end=eff_first_seg_end,
            last_seg_start=last_seg_start,
            gen=1,
        )
        halo_bwd_flags = (
            (KDA950_CP_FLAG_HAS_IN_PREFIX if has_in_prefix else 0)
            | (KDA950_CP_FLAG_HAS_OUT_SUFFIX if has_out_suffix else 0)
        )
        # Run after the ordinary beta write. The scan path still uses A5's BF16 state.
        beta_bufs = []
        if short_suffix:
            beta_bufs = [
                a5_dht_slot, BWD_BUF_GK, BWD_BUF_BETA_EFF, BWD_BUF_AKK, BWD_BUF_DV_LOCAL, BWD_BUF_DBETA_OUT,
                cp_tmpb_s,
            ]
            halo_bwd_til += struct.pack("<f", qk_norm_eps)
        halo_bwd_rec = pack_subtask_record(
            kind=int(TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD),
            flags=halo_bwd_flags,
            buf_indices=[
                BWD_BUF_Q, BWD_BUF_K, BWD_BUF_V,
                BWD_BUF_DQ_CONV, BWD_BUF_DK_CONV, BWD_BUF_DV_CONV,
                BWD_BUF_W_CONV_Q, BWD_BUF_W_CONV_K, BWD_BUF_W_CONV_V,
                cp_conv_s,
                BWD_BUF_DQ_OUT, BWD_BUF_DK_OUT, BWD_BUF_DV_OUT,
                cp_send_s, cp_recv_s,
                *beta_bufs,
            ],
            tiling_bytes=halo_bwd_til,
        )
        cp_halo_gen_index = len(cp_gen_records)
        halo_bwd_off = _add_cp_gen_record(halo_bwd_rec)
        pb.add_vec_stage(
            task_type=TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD,
            record_offset=halo_bwd_off,
            vec_begin=halo_vec_begin,
            vec_count=num_vecs - halo_vec_begin,
            dep_event=(ev_conv_bwd if fuse_param_pack and not short_suffix else ev_local_grads),
            trig_event=EVENT_INVALID_ID,
        )

    # A6 produces the F derivative. Only single-device save still needs G here.
    if low_rank_hidden:
        if not is_recompute and not is_cp:
            gate_backward(1, BWD_BUF_DG_NORM_OUT, ev_a6)
        gate_backward(0, BWD_BUF_DG_OUT, ev_a6)

    # Wave B4 (AIC, concurrent with AIV tail): optional fused pure-BF16 G Proj backward (dX_g + dW_g)
    if fuse_g_proj:
        hs_slot, wg_slot, dxg_slot, dwg_slot = g_proj_slots
        if not is_recompute:
            # dX_g = d_g_out @ W_g (in recompute mode, dX_g already overlapped with Wave R0 above!)
            dxg_til = pack_bf16_gemm_tiling(m=seq_len, n=g_proj_k_in, k=proj_dim, layout="NN", output_bytes=2)
            dxg_rec = pack_subtask_record(
                kind=int(TaskType.TASK_MATMUL),
                flags=0,
                buf_indices=[BWD_BUF_DG_NORM_OUT, wg_slot, dxg_slot],
                extra_u64=[0, 0, 0],
                tiling_bytes=dxg_til,
            )
            dxg_off = pb.add_record(dxg_rec)
            pb.add_cube_stage(
                task_type=TaskType.TASK_MATMUL,
                record_offset=dxg_off,
                cube_begin=0,
                cube_count=num_cubes,
                dep_event=EVENT_INVALID_ID,
                trig_event=EVENT_INVALID_ID,
            )
        # dW_g = d_g_out^T @ hidden_states (TN: [proj_dim, g_proj_k_in] = [proj_dim, S] @ [S, g_proj_k_in])
        dwg_til = pack_bf16_gemm_tiling(m=proj_dim, n=g_proj_k_in, k=seq_len, layout="TN", output_bytes=2)
        dwg_rec = pack_subtask_record(
            kind=int(TaskType.TASK_MATMUL),
            flags=0,
            buf_indices=[BWD_BUF_DG_NORM_OUT, hs_slot, dwg_slot],
            extra_u64=[0, 0, 0],
            tiling_bytes=dwg_til,
        )
        dwg_off = pb.add_record(dwg_rec)
        pb.add_cube_stage(
            task_type=TaskType.TASK_MATMUL,
            record_offset=dwg_off,
            cube_begin=0,
            cube_count=num_cubes,
            dep_event=EVENT_INVALID_ID,
            trig_event=EVENT_INVALID_ID,
        )

    return finish()

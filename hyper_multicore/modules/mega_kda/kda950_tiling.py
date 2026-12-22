# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""ABI-locked host tiling & descriptor packers for HyperMegaKda950 (Ascend 950DT / arch35)."""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
import struct

from .workspace import align_up

KDA950_LAUNCH_MAGIC = 0x4B443935  # "KD95"
KDA950_LAUNCH_VERSION = 3
KDA950_BUFFER_LIMIT = 80
KDA950_INVALID_BUF = 0xFFFFFFFF
KDA950_SUBTASK_SLOT_BYTES = 512
KDA950_SUBTASK_MAX_BUFS = 28
KDA950_SUBTASK_MAX_EXTRA = 6
KDA950_SUBTASK_TILING_BYTES = 344

KDA950_A1_FLAG_OUTPUT_SAVE = 1 << 0
KDA950_A1_FLAG_NORM_L2 = 1 << 1
KDA950_A1_FLAG_BETA_SIGMOID = 1 << 2
KDA950_A1_FLAG_EXTERNAL_STEP = 1 << 3
KDA950_A2_FLAG_STORE_FINAL = 1 << 0
KDA950_A3_FLAG_USE_AIV_MOVER = 1 << 0
KDA950_A4_FLAG_DO_TOKEN_MAJOR = 1 << 0
KDA950_A5_FLAG_DO_TOKEN_MAJOR = 1 << 0
KDA950_A5_FLAG_SKIP_DH0_CLEAR = 1 << 1
KDA950_A5_FLAG_FP32_BOUNDARY = 1 << 2
KDA950_A5_FLAG_FP32_PRODUCTS = 1 << 3
KDA950_FLAG_NATURAL_GK = 1 << 7
KDA950_A6_FLAG_EXTERNAL_STEP = 1 << 0
KDA950_SHORTCONV_FLAG_VARLEN = 1 << 0
KDA950_SHORTCONV_FLAG_HAS_CONV_STATE = 1 << 1
KDA950_SHORTCONV_FLAG_STORE_FINAL_CONV = 1 << 2
KDA950_CONVBWD_FLAG_VARLEN = 1 << 0
KDA950_CONVBWD_FLAG_FUSE_BETA_BWD = 1 << 1
KDA950_CONVBWD_FLAG_FUSE_NORM_W_REDUCE = 1 << 2
KDA950_CONVBWD_FLAG_FUSE_STAGE12 = 1 << 3
KDA950_CONVBWD_FLAG_HAS_CONV_STATE = 1 << 4
KDA950_CONVBWD_FLAG_PACK_CP_PARAM = 1 << 5
KDA950_CP_FLAG_IS_BWD = 1 << 0
KDA950_CP_FLAG_VARLEN = 1 << 1
KDA950_CP_FLAG_HAS_IN_PREFIX = 1 << 2
KDA950_CP_FLAG_HAS_OUT_SUFFIX = 1 << 3
KDA950_CP_FLAG_ZERO_TRANS = 1 << 4
KDA950_CP_FLAG_FINAL_SHIFT = 1 << 5
KDA950_CP_FLAG_PARAM_PACK = 1 << 6
KDA950_CP_FLAG_PARAM_REDUCE = 1 << 7
KDA950_CP_FLAG_PARAM_UNPACK = 1 << 8
KDA950_CP_FLAG_DO_TOKEN_MAJOR = 1 << 9
KDA950_CP_FLAG_PARAM_FUSED = 1 << 10
KDA950_CP_FLAG_UDMA_SCAN = 1 << 13
KDA950_CP_FLAG_SHIFT_MAT = 1 << 14
KDA950_CP_FLAG_SHIFT_ACK = 1 << 15
KDA950_CP_FLAG_DIRECT_MASK_HM = 1 << 16
KDA950_CP_FLAG_DIRECT_AG = 1 << 17
KDA950_CP_FLAG_DIRECT_AG_ACK = 1 << 18
KDA950_CP_FLAG_DIRECT_MERGE = 1 << 19
KDA950_CP_FLAG_PARAM_DIRECT_AG = 1 << 20
KDA950_CP_FLAG_PARAM_DIRECT_SUM = 1 << 21
KDA950_CP_FLAG_PARAM_DIRECT_ACK = 1 << 22
KDA950_CP_FLAG_STATE_READY = 1 << 23
KDA950_CP_FLAG_B_ONLY = 1 << 24
KDA950_BF16_GEMM_TILE_M64_N128 = 1
KDA950_BF16_GEMM_TILE_M128_N128 = 2
KDA950_BF16_GEMM_NN = 0
KDA950_BF16_GEMM_NT = 1
KDA950_BF16_GEMM_TN = 2

PPFM_CORE_WS_BYTES = 768 * 1024  # 768 KiB per AIC core for pre_process_fwd_kernel_merged

KDA950_A2_MAX_CORE_BOUNDS = 32
A1_WORKSPACE_BYTES_PER_CORE = 4 * 0x1A400  # 4 slots * 107,520 B per AIC core
A6_SLOT_BYTES_PER_CORE = 4 * 160 * 1024   # 4 slots * 160 KiB per AIC core
ARCH35_UB_SIZE_BYTES = 256 * 1024
ARCH35_UB_GUARD_BYTES = 16 * 1024


class Kda950LaunchDescriptorC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950LaunchDescriptor (680 bytes)."""

    _fields_ = [
        ("runtime_bytes", ctypes.c_uint64),
        ("event_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("buffer_count", ctypes.c_uint32),
        ("cube_count", ctypes.c_uint32),
        ("buffer_bytes", ctypes.c_uint64 * KDA950_BUFFER_LIMIT),
    ]


class Kda950SubtaskRecordC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950SubtaskRecord (512 bytes, 64B aligned)."""

    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("buf_idx", ctypes.c_uint32 * KDA950_SUBTASK_MAX_BUFS),
        ("extra_u64", ctypes.c_uint64 * KDA950_SUBTASK_MAX_EXTRA),
        ("tiling_bytes", ctypes.c_uint8 * KDA950_SUBTASK_TILING_BYTES),
    ]


class A1PrepareRuntimeTilingC(ctypes.Structure):
    """Exact mirror of KdaPrepare::PrepareRuntimeTiling (72 bytes)."""

    _fields_ = [
        ("batch", ctypes.c_uint32),
        ("seqNum", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("qkHeadNum", ctypes.c_uint32),
        ("valueHeadNum", ctypes.c_uint32),
        ("totalChunks", ctypes.c_uint32),
        ("usedCoreNum", ctypes.c_uint32),
        ("headsPerPartition", ctypes.c_uint32),
        ("epsilon", ctypes.c_float),
        ("lowerBound", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("isVarLen", ctypes.c_bool),
        ("inputSequenceMajor", ctypes.c_bool),
        ("hasDtBias", ctypes.c_bool),
        ("normMode", ctypes.c_uint32),
        ("betaMode", ctypes.c_uint32),
        ("gateMode", ctypes.c_uint32),
        ("outputMode", ctypes.c_uint32),
        ("pipelineVariant", ctypes.c_uint32),
        ("useExp2", ctypes.c_bool),
    ]


class A3FinalizeTilingC(ctypes.Structure):
    """Exact mirror of KdaFinalize::ChunkKdaFwdFinalizeTilingData (32 bytes)."""

    _fields_ = [
        ("batch", ctypes.c_uint32),
        ("seqNum", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("valueHeadNum", ctypes.c_uint32),
        ("totalChunks", ctypes.c_uint32),
        ("usedCoreNum", ctypes.c_uint32),
        ("headsPerPartition", ctypes.c_uint32),
        ("isVarLen", ctypes.c_bool),
        ("outputSequenceMajor", ctypes.c_bool),
        ("stateVFirst", ctypes.c_bool),
    ]


class A5BwdDhuTilingC(ctypes.Structure):
    """Exact mirror of GDN::ChunkGatedDeltaRuleBwdDhuTilingData (312 bytes)."""

    _fields_ = [
        ("B", ctypes.c_int64),
        ("HK", ctypes.c_int64),
        ("HV", ctypes.c_int64),
        ("T", ctypes.c_int64),
        ("K", ctypes.c_int64),
        ("V", ctypes.c_int64),
        ("HRatio", ctypes.c_int64),
        ("chunkSize", ctypes.c_int64),
        ("chunkNumForT", ctypes.c_int64),
        ("totalChunkNum", ctypes.c_int64),
        ("chunkTaskNum", ctypes.c_int64),
        ("seqNum", ctypes.c_int64),
        ("headsPerTask", ctypes.c_int64),
        ("headWindowNum", ctypes.c_int64),
        ("taskNum", ctypes.c_int64),
        ("isVariable", ctypes.c_int64),
        ("hasDh0", ctypes.c_int64),
        ("dh0ClearCoreNum", ctypes.c_int64),
        ("dh0ClearElemsPerCore", ctypes.c_int64),
        ("dh0ClearTailElems", ctypes.c_int64),
        ("hasGk", ctypes.c_int64),
        ("useExp2", ctypes.c_int64),
        ("stateVFirst", ctypes.c_int64),
        ("workspaceElemsPerSubBlock", ctypes.c_int64),
        ("qgWorkspaceOffset", ctypes.c_int64),
        ("stateWorkspaceOffset", ctypes.c_int64),
        ("dvStateWorkspaceOffset", ctypes.c_int64),
        ("termQWorkspaceOffset", ctypes.c_int64),
        ("dv2WorkspaceOffset", ctypes.c_int64),
        ("termWWorkspaceOffset", ctypes.c_int64),
        ("qgWorkspaceElems", ctypes.c_int64),
        ("stateWorkspaceElems", ctypes.c_int64),
        ("dvStateWorkspaceElems", ctypes.c_int64),
        ("termQWorkspaceElems", ctypes.c_int64),
        ("dv2WorkspaceElems", ctypes.c_int64),
        ("termWWorkspaceElems", ctypes.c_int64),
        ("vecRow", ctypes.c_int64),
        ("stateResident", ctypes.c_int64),
        ("scale", ctypes.c_float),
    ]


class A6BwdFinalizeTilingC(ctypes.Structure):
    """Exact mirror of KDA::ChunkKdaBwdFinalizeTilingData (184 bytes)."""

    _fields_ = [
        ("B", ctypes.c_int64),
        ("NQ", ctypes.c_int64),
        ("NV", ctypes.c_int64),
        ("T", ctypes.c_int64),
        ("K", ctypes.c_int64),
        ("V", ctypes.c_int64),
        ("denseChunkNum", ctypes.c_int64),
        ("totalChunkNum", ctypes.c_int64),
        ("chunkTaskNum", ctypes.c_int64),
        ("headWindowNum", ctypes.c_int64),
        ("workTaskNum", ctypes.c_int64),
        ("seqNum", ctypes.c_int64),
        ("chunkSize", ctypes.c_int64),
        ("isVariable", ctypes.c_uint32),
        ("hasQkL2Norm", ctypes.c_uint32),
        ("safeGate", ctypes.c_uint32),
        ("useGateInKernel", ctypes.c_uint32),
        ("useExp2", ctypes.c_uint32),
        ("stateVFirst", ctypes.c_uint32),
        ("outputTokenMajor", ctypes.c_uint32),
        ("qkTokenMajor", ctypes.c_uint32),
        ("vTokenMajor", ctypes.c_uint32),
        ("rawTokenMajor", ctypes.c_uint32),
        ("gateOutputTokenMajor", ctypes.c_uint32),
        ("betaMode", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("lowerBound", ctypes.c_float),
        ("slotWorkspaceOffset", ctypes.c_uint64),
        ("gatePartialOffset", ctypes.c_uint64),
        ("dtBiasPartialOffset", ctypes.c_uint64),
    ]


class A4BwdPrepareTilingC(ctypes.Structure):
    """Exact mirror of KDA::ChunkKdaBwdPrepareTilingData (112 bytes)."""

    _fields_ = [
        ("B", ctypes.c_int64),
        ("NV", ctypes.c_int64),
        ("T", ctypes.c_int64),
        ("K", ctypes.c_int64),
        ("V", ctypes.c_int64),
        ("denseChunkNum", ctypes.c_int64),
        ("totalChunkNum", ctypes.c_int64),
        ("chunkTaskNum", ctypes.c_int64),
        ("headWindowNum", ctypes.c_int64),
        ("workTaskNum", ctypes.c_int64),
        ("seqNum", ctypes.c_int64),
        ("chunkSize", ctypes.c_int64),
        ("stateVFirst", ctypes.c_uint32),
        ("isVariable", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("inputLayout", ctypes.c_uint32),
    ]


class A2FwdHTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950A2FwdHTiling (344 bytes)."""

    _fields_ = [
        ("batch", ctypes.c_uint32),
        ("seqlen", ctypes.c_uint32),
        ("kNumHead", ctypes.c_uint32),
        ("vNumHead", ctypes.c_uint32),
        ("kHeadDim", ctypes.c_uint32),
        ("vHeadDim", ctypes.c_uint32),
        ("chunkSize", ctypes.c_uint32),
        ("shapeBatch", ctypes.c_uint32),
        ("tokenBatch", ctypes.c_uint32),
        ("coreBoundCount", ctypes.c_uint32),
        ("vWorkspaceOffset", ctypes.c_uint64),
        ("vUpdateWorkspaceOffset", ctypes.c_uint64),
        ("kDecayWorkspaceOffset", ctypes.c_uint64),
        ("hWorkspaceOffset", ctypes.c_uint64),
        ("stateHeadOffset", ctypes.c_uint32),
        ("stateHeadStride", ctypes.c_uint32),
        ("useInitialState", ctypes.c_uint8),
        ("storeFinalState", ctypes.c_uint8),
        ("isVariedLen", ctypes.c_uint8),
        ("pad0", ctypes.c_uint8),
        ("pad1", ctypes.c_uint32),
        ("coreTaskBounds", ctypes.c_int64 * KDA950_A2_MAX_CORE_BOUNDS),
    ]


class ShortConvTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950ShortConvTiling (32 bytes)."""

    _fields_ = [
        ("headOffset", ctypes.c_uint32),
        ("headCount", ctypes.c_uint32),
        ("totalHeads", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("seqNum", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class GatedRmsNormTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950GatedRmsNormTiling (32 bytes)."""

    _fields_ = [
        ("headOffset", ctypes.c_uint32),
        ("headCount", ctypes.c_uint32),
        ("totalHeads", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("rmsEps", ctypes.c_float),
        ("rowStart", ctypes.c_uint32),
        ("rowCount", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class Bf16GemmTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950Bf16GemmTiling (32 bytes)."""

    _fields_ = [
        ("m", ctypes.c_uint64),
        ("n", ctypes.c_uint64),
        ("k", ctypes.c_uint64),
        ("layout", ctypes.c_uint32),
        ("outputBytes", ctypes.c_uint32),
    ]


class CpPreProcessFwdTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950CpPreProcessFwdTiling (32 bytes)."""

    _fields_ = [
        ("headOffset", ctypes.c_uint32),
        ("headCount", ctypes.c_uint32),
        ("totalHeads", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("bos", ctypes.c_uint32),
        ("eos", ctypes.c_uint32),
        ("usedAicNum", ctypes.c_uint32),
        ("colSplit", ctypes.c_uint32),
    ]


class CpPreProcessBwdTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950CpPreProcessBwdTiling (40 bytes)."""

    _fields_ = [
        ("headOffset", ctypes.c_uint32),
        ("headCount", ctypes.c_uint32),
        ("totalHeads", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("bos", ctypes.c_uint32),
        ("eos", ctypes.c_uint32),
        ("usedCoreNum", ctypes.c_uint32),
        ("halfSplit", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
    ]


class CpShmemTilingC(ctypes.Structure):
    """Exact mirror of MulticoreKda950::Kda950CpShmemTiling (48 bytes)."""

    _fields_ = [
        ("cpSize", ctypes.c_uint32),
        ("cpRank", ctypes.c_uint32),
        ("totalHeads", ctypes.c_uint32),
        ("headOffset", ctypes.c_uint32),
        ("headCount", ctypes.c_uint32),
        ("seqLen", ctypes.c_uint32),
        ("seqNum", ctypes.c_uint32),
        ("roundIdx", ctypes.c_uint32),
        ("numRounds", ctypes.c_uint32),
        ("boundaryEnd", ctypes.c_uint32),
        ("gen", ctypes.c_uint32),
        ("lastSegStart", ctypes.c_uint32),
    ]


# Byte offset of `gen` (uint32) inside a 512-byte Kda950SubtaskRecordC holding CpShmemTilingC.
CP_SHMEM_GEN_RECORD_OFFSET = Kda950SubtaskRecordC.tiling_bytes.offset + CpShmemTilingC.gen.offset


assert ctypes.sizeof(Kda950LaunchDescriptorC) == 680
assert ctypes.sizeof(Kda950SubtaskRecordC) == KDA950_SUBTASK_SLOT_BYTES
assert ctypes.sizeof(A1PrepareRuntimeTilingC) == 72
assert ctypes.sizeof(A2FwdHTilingC) == KDA950_SUBTASK_TILING_BYTES
assert ctypes.sizeof(A3FinalizeTilingC) == 32
assert ctypes.sizeof(A4BwdPrepareTilingC) == 112
assert ctypes.sizeof(A5BwdDhuTilingC) == 312
assert ctypes.sizeof(A6BwdFinalizeTilingC) == 184
assert ctypes.sizeof(ShortConvTilingC) == 32
assert ctypes.sizeof(GatedRmsNormTilingC) == 32
assert ctypes.sizeof(Bf16GemmTilingC) == 32
assert ctypes.sizeof(CpPreProcessFwdTilingC) == 32
assert ctypes.sizeof(CpPreProcessBwdTilingC) == 40
assert ctypes.sizeof(CpShmemTilingC) == 48


def build_chunk_indices(cu_seqlens: Sequence[int], chunk_size: int = 64) -> list[int]:
    """Build canonical sequence-major flat [seq_idx, local_chunk_idx, ...] table for varlen KDA."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(cu_seqlens) < 2 or cu_seqlens[0] != 0:
        raise ValueError("cu_seqlens must have >= 2 elements starting at 0")
    indices: list[int] = []
    for seq_idx in range(len(cu_seqlens) - 1):
        begin = int(cu_seqlens[seq_idx])
        end = int(cu_seqlens[seq_idx + 1])
        if end < begin:
            raise ValueError(f"cu_seqlens must be non-decreasing: {begin} > {end}")
        n_chunks = (end - begin + chunk_size - 1) // chunk_size
        for local_chunk in range(n_chunks):
            indices.extend((seq_idx, local_chunk))
    return indices


def pack_launch_descriptor(
    *,
    runtime_bytes: int,
    event_bytes: int,
    buffer_bytes: Sequence[int],
    cube_count: int,
    workspace_bytes: int = 0,
) -> bytes:
    """Serialize Kda950LaunchDescriptorC for the dynamic buffer TensorList launch."""
    if not (0 < len(buffer_bytes) <= KDA950_BUFFER_LIMIT):
        raise ValueError(f"buffer_count must be in [1, {KDA950_BUFFER_LIMIT}], got {len(buffer_bytes)}")
    if cube_count <= 0:
        raise ValueError("cube_count must be positive")
    desc = Kda950LaunchDescriptorC()
    desc.runtime_bytes = int(runtime_bytes)
    desc.event_bytes = int(event_bytes)
    desc.workspace_bytes = int(workspace_bytes)
    desc.magic = KDA950_LAUNCH_MAGIC
    desc.version = KDA950_LAUNCH_VERSION
    desc.buffer_count = len(buffer_bytes)
    desc.cube_count = int(cube_count)
    for i, nbytes in enumerate(buffer_bytes):
        if nbytes < 0:
            raise ValueError(f"Negative buffer size at slot {i}: {nbytes}")
        desc.buffer_bytes[i] = int(nbytes)
    return bytes(desc)


def pack_subtask_record(
    *,
    kind: int,
    flags: int,
    buf_indices: Sequence[int],
    extra_u64: Sequence[int] = (),
    tiling_bytes: bytes = b"",
) -> bytes:
    """Serialize one 512-byte self-describing Kda950SubtaskRecordC slot."""
    if len(buf_indices) > KDA950_SUBTASK_MAX_BUFS:
        raise ValueError(f"Too many buffer indices: {len(buf_indices)} > {KDA950_SUBTASK_MAX_BUFS}")
    if len(extra_u64) > KDA950_SUBTASK_MAX_EXTRA:
        raise ValueError(f"Too many extra_u64 entries: {len(extra_u64)} > {KDA950_SUBTASK_MAX_EXTRA}")
    if len(tiling_bytes) > KDA950_SUBTASK_TILING_BYTES:
        raise ValueError(f"tiling_bytes too large: {len(tiling_bytes)} > {KDA950_SUBTASK_TILING_BYTES}")
    rec = Kda950SubtaskRecordC()
    rec.kind = int(kind)
    rec.flags = int(flags)
    for i in range(KDA950_SUBTASK_MAX_BUFS):
        rec.buf_idx[i] = KDA950_INVALID_BUF
    for i, bidx in enumerate(buf_indices):
        rec.buf_idx[i] = int(bidx)
    for i, val in enumerate(extra_u64):
        rec.extra_u64[i] = int(val)
    if tiling_bytes:
        ctypes.memmove(ctypes.addressof(rec.tiling_bytes), tiling_bytes, len(tiling_bytes))
    return bytes(rec)


def pack_a1_tiling(
    *,
    batch: int,
    seq_num: int,
    seq_len: int,
    num_heads: int,
    total_chunks: int,
    num_cores: int,
    scale: float,
    lower_bound: float = -5.0,
    epsilon: float = 1e-6,
    is_varlen: bool = False,
    input_sequence_major: bool = True,
    has_dt_bias: bool = True,
    use_qk_l2norm: bool = True,
    use_beta_sigmoid: bool = True,
    external_step: bool = False,
    output_save: bool = True,
    heads_per_partition: int = 2,
) -> tuple[bytes, int]:
    """Pack A1 (chunk_kda_fwd_prepare arch35) runtime tiling and return (tiling_bytes, workspace_bytes)."""
    if num_cores <= 0:
        raise ValueError("num_cores must be positive")
    t = A1PrepareRuntimeTilingC(
        batch=batch,
        seqNum=seq_num,
        seqLen=seq_len,
        qkHeadNum=num_heads,
        valueHeadNum=num_heads,
        totalChunks=total_chunks,
        usedCoreNum=num_cores,
        headsPerPartition=min(heads_per_partition, num_heads),
        epsilon=epsilon,
        lowerBound=lower_bound,
        scale=scale,
        isVarLen=is_varlen,
        inputSequenceMajor=input_sequence_major,
        hasDtBias=has_dt_bias,
        normMode=1 if use_qk_l2norm else 0,
        betaMode=1 if use_beta_sigmoid else 0,
        gateMode=0 if external_step else 2,
        outputMode=2 if output_save else 1,
        pipelineVariant=0,
        useExp2=use_qk_l2norm,
    )
    # One FP32 band buffer per active A1 slot, shared by V1 and C2.
    # Four slots and (3 + 4 + 5 + 6) matrices of 16 x 128 per slot.
    score_bytes = 0 if use_qk_l2norm else 4 * 18 * 16 * 128 * 4
    return bytes(t), align_up(num_cores * (A1_WORKSPACE_BYTES_PER_CORE + score_bytes), 512)


def _compute_a2_balanced_core_bounds(
    seq_chunk_counts: Sequence[int] | None,
    num_heads: int,
    num_cores: int,
) -> list[int]:
    """Mirror FLA ChunkFwdHTilingProcessor::FillBalancedCoreBounds for varlen load balancing."""
    if not seq_chunk_counts or num_cores <= 0 or num_cores > KDA950_A2_MAX_CORE_BOUNDS:
        return []
    total_tasks = len(seq_chunk_counts) * num_heads
    if total_tasks < num_cores:
        return []
    units: list[tuple[int, int]] = []  # (weight, task_begin)
    cursor = 0
    for chunks in seq_chunk_counts:
        if chunks <= 0:
            return []
        for h in range(0, num_heads, 2):
            pair_h = 2 if (h + 1 < num_heads) else 1
            units.append((pair_h * chunks, cursor))
            cursor += pair_h
    if cursor != total_tasks or not units or num_cores > len(units):
        return []

    weights = [w for w, _ in units]
    lo, hi = max(weights), sum(weights)

    def _greedy_spans(cap: int) -> int:
        spans, acc = 1, 0
        for w in weights:
            if acc + w > cap and acc > 0:
                spans += 1
                acc = w
            else:
                acc += w
        return spans

    while lo < hi:
        mid = (lo + hi) // 2
        if _greedy_spans(mid) <= num_cores:
            hi = mid
        else:
            lo = mid + 1
    cap = lo

    bounds: list[int] = []
    span_count = 1
    acc = 0
    for idx, (w, task_begin) in enumerate(units):
        remaining_units = len(units) - idx
        remaining_spans = num_cores - span_count
        must_split = (acc > 0 and (acc + w > cap or remaining_units <= remaining_spans))
        if must_split and span_count < num_cores:
            bounds.append(task_begin)
            span_count += 1
            acc = w
        else:
            acc += w
    bounds.append(total_tasks)
    if len(bounds) != num_cores:
        return []
    return bounds


def pack_a2_tiling(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    num_cores: int,
    is_varlen: bool = False,
    seq_num: int = 1,
    seq_chunk_counts: Sequence[int] | None = None,
    use_initial_state: bool = False,
    store_final_state: bool = False,
    state_head_offset: int = 0,
    state_head_stride: int = 0,
) -> tuple[bytes, int]:
    """Pack A2 (chunk_fwd_h arch35, KEY_GK + FP32 state) tiling and return (tiling_bytes, workspace_bytes)."""
    if num_cores <= 0:
        raise ValueError("num_cores must be positive")
    shape_batch = 1 if is_varlen else batch
    token_batch = seq_num if is_varlen else 1
    eff_batch = token_batch if is_varlen else shape_batch

    ws_off = 0
    v_ws_off = ws_off
    ws_off += align_up(num_cores * 4 * 64 * 128 * 4, 512)
    v_upd_off = ws_off
    ws_off += align_up(num_cores * 4 * 64 * 128 * 2, 512)
    k_dec_off = ws_off
    ws_off += align_up(num_cores * 4 * 128 * 128 * 4, 512)
    h_ws_off = ws_off
    ws_off += align_up(num_cores * 4 * 128 * 128 * 4, 512)

    bounds = _compute_a2_balanced_core_bounds(seq_chunk_counts, num_heads, num_cores) if is_varlen else []
    t = A2FwdHTilingC(
        batch=eff_batch,
        seqlen=seq_len,
        kNumHead=num_heads,
        vNumHead=num_heads,
        kHeadDim=128,
        vHeadDim=128,
        chunkSize=64,
        shapeBatch=shape_batch,
        tokenBatch=token_batch,
        coreBoundCount=len(bounds),
        vWorkspaceOffset=v_ws_off,
        vUpdateWorkspaceOffset=v_upd_off,
        kDecayWorkspaceOffset=k_dec_off,
        hWorkspaceOffset=h_ws_off,
        stateHeadOffset=state_head_offset,
        stateHeadStride=state_head_stride,
        useInitialState=1 if use_initial_state else 0,
        storeFinalState=1 if store_final_state else 0,
        isVariedLen=1 if is_varlen else 0,
    )
    for i, b in enumerate(bounds):
        t.coreTaskBounds[i] = int(b)
    return bytes(t), align_up(ws_off, 512)


def pack_shortconv_tiling(
    *,
    head_offset: int,
    head_count: int,
    total_heads: int,
    seq_len: int,
    seq_num: int = 1,
    num_token_blocks: int = 1,
) -> bytes:
    """Pack zero-transpose token-major ShortConv1d + SiLU tiling (32 bytes)."""
    t = ShortConvTilingC(
        headOffset=head_offset,
        headCount=head_count,
        totalHeads=total_heads,
        seqLen=seq_len,
        seqNum=seq_num,
    )
    t.reserved[0] = max(1, int(num_token_blocks))
    return bytes(t)


def pack_gated_rmsnorm_tiling(
    *,
    head_offset: int,
    head_count: int,
    total_heads: int,
    seq_len: int,
    rms_eps: float = 1e-5,
    row_start: int = 0,
    row_count: int = 0,
) -> bytes:
    """Pack zero-transpose token-major GatedRMSNorm tiling (32 bytes)."""
    return bytes(
        GatedRmsNormTilingC(
            headOffset=head_offset,
            headCount=head_count,
            totalHeads=total_heads,
            seqLen=seq_len,
            rmsEps=rms_eps,
            rowStart=row_start,
            rowCount=row_count,
        )
    )


def pack_bf16_gemm_tiling(
    *,
    m: int,
    n: int,
    k: int,
    layout: str = "NT",
    output_bytes: int = 2,
) -> bytes:
    """Pack pure-AIC BF16 Blaze GEMM tiling (32 bytes; zero quantization)."""
    layout_map = {
        "NN": KDA950_BF16_GEMM_NN,
        "NT": KDA950_BF16_GEMM_NT,
        "TN": KDA950_BF16_GEMM_TN,
    }
    if layout not in layout_map:
        raise ValueError(f"Unsupported BF16 GEMM layout {layout!r}; expected NN, NT, or TN")
    if output_bytes not in (2, 4) or (output_bytes == 4 and layout != "TN"):
        raise ValueError(f"Unsupported BF16 GEMM output_bytes={output_bytes} for layout={layout}")
    return bytes(
        Bf16GemmTilingC(
            m=m,
            n=n,
            k=k,
            layout=layout_map[layout],
            outputBytes=output_bytes,
        )
    )


def pack_a3_tiling(
    *,
    batch: int,
    seq_num: int,
    seq_len: int,
    num_heads: int,
    total_chunks: int,
    num_cores: int,
    is_varlen: bool = False,
    output_sequence_major: bool = True,
    state_v_first: bool = False,
    heads_per_partition: int = 4,
) -> bytes:
    """Pack A3 (chunk_kda_fwd_finalize arch35) runtime tiling."""
    if num_cores <= 0:
        raise ValueError("num_cores must be positive")
    t = A3FinalizeTilingC(
        batch=batch,
        seqNum=seq_num,
        seqLen=seq_len,
        valueHeadNum=num_heads,
        totalChunks=total_chunks,
        usedCoreNum=num_cores,
        headsPerPartition=min(heads_per_partition, num_heads),
        isVarLen=is_varlen,
        outputSequenceMajor=output_sequence_major,
        stateVFirst=state_v_first,
    )
    return bytes(t)


def pack_a4_tiling(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    total_chunks: int,
    seq_num: int,
    is_varlen: bool,
    scale: float,
) -> bytes:
    """Pack A4 (chunk_kda_bwd_prepare arch35) tiling (112 bytes; zero workspace on arch35)."""
    dense_chunks = 0 if is_varlen else (seq_len + 63) // 64
    eff_total = total_chunks if is_varlen else batch * dense_chunks
    head_win = (num_heads + 3) // 4
    t = A4BwdPrepareTilingC(
        B=1 if is_varlen else batch,
        NV=num_heads,
        T=seq_len,
        K=128,
        V=128,
        denseChunkNum=dense_chunks,
        totalChunkNum=eff_total,
        chunkTaskNum=eff_total,
        headWindowNum=head_win,
        workTaskNum=eff_total * head_win,
        seqNum=seq_num,
        chunkSize=64,
        stateVFirst=0,
        isVariable=1 if is_varlen else 0,
        scale=scale,
        inputLayout=2 if is_varlen else 0,  # NTD=2 (varlen), BNSD=0 (dense)
    )
    return bytes(t)


def a6_stage12_offsets(num_cores: int, total_chunks: int, num_heads: int) -> tuple[int, int]:
    """Return (gatePartialOffset, dtBiasPartialOffset) matching pack_a6_tiling."""
    slot_bytes = num_cores * A6_SLOT_BYTES_PER_CORE
    gate_bytes = align_up(total_chunks * num_heads * 32, 512)
    return slot_bytes, slot_bytes + gate_bytes


def pack_a5_tiling(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    total_chunks: int,
    seq_num: int,
    is_varlen: bool,
    has_dh0: bool,
    scale: float,
    num_cores: int,
    ub_size: int = ARCH35_UB_SIZE_BYTES,
    fp32_products: bool = False,
    natural_gk: bool = False,
) -> tuple[bytes, int]:
    """Pack A5 (chunk_gated_delta_rule_bwd_dhu arch35) tiling matching FLA GetVecRow & WorkspaceTiling.

    Note: vecRow MUST remain >= 16 (L0C 16x16 fractal row alignment for CopyL0CToUB on arch35).
    """
    if num_cores <= 0:
        raise ValueError("num_cores must be positive")
    t = A5BwdDhuTilingC()
    t.B = batch
    t.HK = num_heads
    t.HV = num_heads
    t.T = seq_len
    t.K = 128
    t.V = 128
    t.HRatio = 1
    t.chunkSize = 64
    t.chunkNumForT = (seq_len + 63) // 64
    t.totalChunkNum = total_chunks
    t.chunkTaskNum = total_chunks if is_varlen else batch * t.chunkNumForT
    t.seqNum = seq_num

    max_heads = min(4, num_heads)
    best_heads, best_cost = max_heads, 1 << 60
    for heads in range(1, max_heads + 1):
        tn = seq_num * ((num_heads + heads - 1) // heads)
        rounds = (tn + min(num_cores, tn) - 1) // min(num_cores, tn)
        aiv_chains = (heads + 1) // 2
        cost = rounds * (max(20 * heads, 32 * aiv_chains) + 5)
        if cost <= best_cost:
            best_cost, best_heads = cost, heads
    t.headsPerTask = best_heads
    t.headWindowNum = (num_heads + best_heads - 1) // best_heads
    t.taskNum = seq_num * t.headWindowNum
    t.isVariable = 1 if is_varlen else 0
    t.hasDh0 = 1 if has_dh0 else 0
    t.hasGk = 1
    t.useExp2 = 0 if natural_gk else 1
    t.stateVFirst = 0

    # Exact FLA GetVecRow() for K=V=128 bf16 + fp32 gk on arch35 (enforcing row >= 16 L0C fractal alignment).
    fixed_bytes = 2 * align_up(128 * 4, 32) + align_up(4 * 128 * 4, 32)
    resident_bytes = 2 * align_up(128 * 128 * 4, 32)

    def _vec_tile_bytes(row: int) -> int:
        out_r = max(row, 16)
        # TermQ shares the input pair. FP32 CV data is consumed in-place,
        # eliminating the temporary conversion buffer for dvState/termW.
        itemsize = 4 if fp32_products else 2
        return (
            2 * align_up(row * 128 * itemsize, 32)
            + 2 * align_up(out_r * 128 * 2, 32)
            + (1 if fp32_products else 2) * align_up(row * 128 * 4, 32)
            + 2 * align_up(row * 128 * itemsize, 32)
        )

    row = 128
    while row > 16 and fixed_bytes + _vec_tile_bytes(row) + resident_bytes + ARCH35_UB_GUARD_BYTES > ub_size:
        row //= 2
    if fixed_bytes + _vec_tile_bytes(row) + resident_bytes + ARCH35_UB_GUARD_BYTES <= ub_size:
        t.vecRow = row
        t.stateResident = 1
    else:
        row = 128
        while row > 16 and (
            fixed_bytes + _vec_tile_bytes(row) + 2 * align_up(row * 128 * 4, 32) + ARCH35_UB_GUARD_BYTES > ub_size
        ):
            row //= 2
        t.vecRow = row
        t.stateResident = 0

    t.qgWorkspaceElems = 64 * 128
    t.stateWorkspaceElems = align_up(128 * 128 * 4, 32) // 2
    t.dvStateWorkspaceElems = 64 * 128
    t.termQWorkspaceElems = 128 * 128 * (2 if fp32_products else 1)
    t.dv2WorkspaceElems = 0
    # FP32 specialization always uses direct L0C -> UB for V=128 and chunk=64.
    t.termWWorkspaceElems = 0 if fp32_products else 128 * 128

    off = 0
    t.qgWorkspaceOffset = off
    off += t.qgWorkspaceElems
    off = align_up(off * 2, 32) // 2
    t.stateWorkspaceOffset = off
    off += t.stateWorkspaceElems
    t.dvStateWorkspaceOffset = off
    off += t.dvStateWorkspaceElems
    t.termQWorkspaceOffset = off
    off += t.termQWorkspaceElems
    t.dv2WorkspaceOffset = off
    off += t.dv2WorkspaceElems
    t.termWWorkspaceOffset = off
    off += t.termWWorkspaceElems
    t.workspaceElemsPerSubBlock = off
    t.scale = scale

    ws_bytes = align_up(num_cores * 8 * off * 2, 512)
    return bytes(t), ws_bytes


def pack_a6_tiling(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    total_chunks: int,
    seq_num: int,
    is_varlen: bool,
    has_qk_l2norm: bool,
    scale: float,
    lower_bound: float,
    num_cores: int,
    output_token_major: bool = True,
    qk_token_major: bool = False,
    v_token_major: bool = True,
    raw_token_major: bool = True,
) -> tuple[bytes, int]:
    """Pack A6 (chunk_kda_bwd_finalize arch35 + Stage12Reduce) tiling and return (tiling_bytes, workspace_bytes)."""
    if num_cores <= 0:
        raise ValueError("num_cores must be positive")
    t = A6BwdFinalizeTilingC()
    t.B = batch
    t.NQ = num_heads
    t.NV = num_heads
    t.T = seq_len
    t.K = 128
    t.V = 128
    t.denseChunkNum = 0 if is_varlen else (seq_len + 63) // 64
    t.totalChunkNum = total_chunks if is_varlen else batch * t.denseChunkNum
    t.chunkTaskNum = t.totalChunkNum
    t.headWindowNum = (num_heads + 1) // 2
    t.workTaskNum = t.headWindowNum * t.chunkTaskNum
    t.seqNum = seq_num
    t.chunkSize = 64
    t.isVariable = 1 if is_varlen else 0
    t.hasQkL2Norm = 1 if has_qk_l2norm else 0
    t.safeGate = 1
    t.useGateInKernel = 1
    t.useExp2 = int(has_qk_l2norm)
    t.stateVFirst = 0
    t.outputTokenMajor = 1 if output_token_major else 0
    t.qkTokenMajor = 1 if qk_token_major else 0
    t.vTokenMajor = 1 if v_token_major else 0
    t.rawTokenMajor = 1 if raw_token_major else 0
    t.gateOutputTokenMajor = 1 if (raw_token_major or output_token_major) else 0
    t.betaMode = 0
    t.scale = scale
    t.lowerBound = lower_bound

    slot_bytes = num_cores * A6_SLOT_BYTES_PER_CORE
    task_heads = t.totalChunkNum * num_heads
    gate_bytes = align_up(task_heads * 32, 512)
    dt_bytes = align_up(task_heads * 128 * 4, 512)
    t.slotWorkspaceOffset = 0
    t.gatePartialOffset = slot_bytes
    t.dtBiasPartialOffset = slot_bytes + gate_bytes
    ws_bytes = align_up(slot_bytes + gate_bytes + dt_bytes, 512)
    return bytes(t), ws_bytes


def pack_mx_bmm_descriptor(
    *,
    tiling_key: int,
    tiling_data: bytes,
    output_bytes: int = 2,
    split_k_flag: int = 0,
    x_row_stride: int = 0,
    y_row_stride: int = 0,
) -> bytes:
    """Pack MulticoreMx::MxBmmDescriptor (24B header + 64B BmmTiling = 88 bytes)."""
    if len(tiling_data) != 64:
        raise ValueError(f"Expected 64-byte standard MXFP8 BmmTiling (non-Stream-K), got {len(tiling_data)}")
    if output_bytes not in (2, 4):
        raise ValueError(f"output_bytes must be 2 (bf16) or 4 (fp32), got {output_bytes}")
    header = struct.pack("<Q4I", tiling_key, x_row_stride, y_row_stride, output_bytes, split_k_flag)
    return header + tiling_data


def cp_scan_num_rounds(cp_size: int) -> int:
    """Return number of doubling scan rounds before final 1-hop shift: ceil(log2(cp_size - 1))."""
    if cp_size <= 2:
        return 0
    return (cp_size - 2).bit_length()


def cp_param_num_rounds(cp_size: int) -> int:
    """Return number of butterfly all-reduce rounds: log2(cp_size) (power-of-two cp_size)."""
    if cp_size <= 1 or (cp_size & (cp_size - 1)) != 0:
        raise ValueError(f"cp_size must be a power of two >= 2, got {cp_size}")
    return cp_size.bit_length() - 1


def pack_cp_pre_process_fwd_tiling(
    *,
    head_offset: int,
    head_count: int,
    total_heads: int,
    seq_len: int,
    bos: int,
    eos: int,
    num_cores: int,
) -> tuple[bytes, int]:
    """Pack arch35 pre_process_fwd_kernel_merged tiling and return (tiling_bytes, workspace_bytes)."""
    if num_cores <= 0 or head_count <= 0:
        raise ValueError(f"num_cores ({num_cores}) and head_count ({head_count}) must be positive")
    # Use colSplit=2 when head_count <= num_cores // 2 so all assigned AICs participate.
    col_split = 2 if (head_count * 2 <= num_cores) else 1
    used_aic = min(num_cores, head_count * col_split)
    t = CpPreProcessFwdTilingC(
        headOffset=head_offset,
        headCount=head_count,
        totalHeads=total_heads,
        seqLen=seq_len,
        bos=bos,
        eos=eos,
        usedAicNum=used_aic,
        colSplit=col_split,
    )
    ws_bytes = align_up(used_aic * PPFM_CORE_WS_BYTES, 512)
    return bytes(t), ws_bytes


def pack_cp_pre_process_bwd_tiling(
    *,
    head_offset: int,
    head_count: int,
    total_heads: int,
    seq_len: int,
    bos: int,
    eos: int,
    num_cores: int,
    scale: float,
) -> tuple[bytes, int]:
    """Pack arch35 pre_process_bwd_kernel_merged tiling and return (tiling_bytes, workspace_bytes)."""
    if num_cores <= 0 or head_count <= 0:
        raise ValueError(f"num_cores ({num_cores}) and head_count ({head_count}) must be positive")
    aiv_per_block = 2
    half_split = 1 if (head_count <= num_cores) else 0
    block_dim = min(head_count, num_cores) if half_split else min((head_count + 1) // 2, num_cores)
    wg = block_dim * aiv_per_block
    K, V, M, win, mz = 128, 128, 64, 2, 1
    slot_bytes = align_up(M * (3 * K + 2 * V) * 2 + K * 4, 512)
    ws_bytes = (
        512  # metaWs
        + wg * win * slot_bytes
        + align_up(wg * 2 * K * V * 4, 512)                     # dhWs
        + align_up(wg * win * K * V * 2, 512)                   # dhBfWs
        + align_up(wg * win * K * (V + mz * K) * 4, 512)        # dvPreWs
        + align_up(wg * win * K * V * 4, 512)                   # dvHatWs
        + align_up(wg * win * K * K * 2, 512)                   # wtermWs
        + align_up(wg * win * K * K * 4, 512)                   # t1Ws
        + align_up(wg * win * (2 * M * K + K * K) * 2, 512)     # aOperWs
        + align_up(wg * win * (2 * M + mz * K) * (V + mz * K) * 2, 512)  # bOperWs
        + align_up(wg * 2 * K * K * 4, 512)                     # pWs
    )
    t = CpPreProcessBwdTilingC(
        headOffset=head_offset,
        headCount=head_count,
        totalHeads=total_heads,
        seqLen=seq_len,
        bos=bos,
        eos=eos,
        usedCoreNum=num_cores,
        halfSplit=half_split,
        scale=scale,
        reserved=0,
    )
    return bytes(t), align_up(ws_bytes, 512)


def pack_cp_shmem_tiling(
    *,
    cp_size: int,
    cp_rank: int,
    total_heads: int,
    head_offset: int,
    head_count: int,
    seq_len: int,
    seq_num: int,
    round_idx: int = 0,
    num_rounds: int = 0,
    boundary_end: int = 0,
    gen: int = 1,
    last_seg_start: int = 0,
) -> bytes:
    """Pack zero-SyncAll 950DT SHMEM CP doubling PrefixSum / Halo / ParamAllReduce tiling (48 bytes)."""
    return bytes(
        CpShmemTilingC(
            cpSize=cp_size,
            cpRank=cp_rank,
            totalHeads=total_heads,
            headOffset=head_offset,
            headCount=head_count,
            seqLen=seq_len,
            seqNum=seq_num,
            roundIdx=round_idx,
            numRounds=num_rounds,
            boundaryEnd=boundary_end,
            gen=gen,
            lastSegStart=last_seg_start,
        )
    )

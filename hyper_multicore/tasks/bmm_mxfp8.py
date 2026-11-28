# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Lower Dense MXFP8 BMM tilings into Cube and Stream-K reduction tasks."""
from dataclasses import dataclass, field
from functools import lru_cache
import struct
from threading import Lock

from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.utils import fill_expert_compute_tasks

_TRANSPOSE = {"NN": 0, "NT": 4, "TN": 1}
_DENSE_BLAZE = 0x20010
_TILING_BYTES = 64
# Both device readers index an 88-byte slot. Stream-K uses three consecutive slots.
_BMM_HEADER = struct.Struct("<Q4I")
_BMM_SLOT_BYTES = _BMM_HEADER.size + _TILING_BYTES
_STREAMK_TILING_BYTES = 168
_STREAMK_RECORD_BYTES = _BMM_HEADER.size + _STREAMK_TILING_BYTES
_STREAMK_SLOTS = (_STREAMK_RECORD_BYTES + _BMM_SLOT_BYTES - 1) // _BMM_SLOT_BYTES
_STREAMK_MATMUL_OFFSET = 88
_STREAMK_SPLIT_OFFSET = 128
_STREAMK_TILE_EDGE = 256
_STREAMK_KEY = 11 << 8
_PLATFORM_LOCK = Lock()


@dataclass(frozen=True)
class MxBmmTiling:
    key: int
    data: bytes
    native_cubes: int = 0

    @property
    def scratch_bytes(self) -> int:
        # The CANN Stream-K ABI allocates a full 256x256 FP32 slot per native Cube.
        return self.native_cubes * _STREAMK_TILE_EDGE ** 2 * 4


def _native_tiling(device, cubes, inputs, output, attrs):
    import torch
    from tbe.common import platform
    from tbe.common.utils.op_tiling import do_op_tiling

    with _PLATFORM_LOCK, torch.npu.device(device):
        # The TBE compile platform is process-wide, separate from the runtime device.
        current = tuple(platform.get_soc_spec(name) for name in ("SOC_VERSION", "AICORE_TYPE", "CORE_NUM"))
        target = (torch.npu.get_device_name(device), "AiCore", cubes)
        if target == current:
            return do_op_tiling("QuantBatchMatmulV3", {}, inputs, [output], attrs=attrs)
        try:
            platform.set_current_compile_soc_info(*target)
            return do_op_tiling("QuantBatchMatmulV3", {}, inputs, [output], attrs=attrs)
        finally:
            platform.set_current_compile_soc_info(*current)


def _nd_tensor(shape, dtype):
    return {"shape": shape, "ori_shape": shape, "format": "ND", "ori_format": "ND", "dtype": dtype}


@lru_cache(maxsize=64)
def make_mx_bmm_tiling(layout, m, n, k, output_bytes, cubes, *, device) -> MxBmmTiling:
    """Resolve the supported unbatched CANN kernel for one matrix product."""
    base_key = _DENSE_BLAZE | _TRANSPOSE[layout]
    if output_bytes != 2 and (layout != "TN" or output_bytes != 4):
        raise ValueError(f"Unsupported MXFP8 BMM output for {layout}: {output_bytes} bytes")
    if not m or not k:
        return MxBmmTiling(base_key, struct.pack("<3I52x", m, n, k))

    transpose_x, transpose_w = layout[0] == "T", layout[1] == "T"
    scale_k = (k + 63) // 64
    x_shape, x_scale = ((k, m), (scale_k, m, 2)) if transpose_x else ((m, k), (m, scale_k, 2))
    w_shape, w_scale = ((n, k), (n, scale_k, 2)) if transpose_w else ((k, n), (scale_k, n, 2))
    inputs = [_nd_tensor(x_shape, "float8_e4m3fn"), _nd_tensor(w_shape, "float8_e4m3fn"),
              _nd_tensor(w_scale, "float8_e8m0"), None, None, _nd_tensor(x_scale, "float8_e8m0")]
    fp32 = output_bytes == 4
    dtype = "float32" if fp32 else "bfloat16"
    attrs = [{"name": name, "dtype": kind, "value": value} for name, kind, value in (
        ("dtype", "int", 0 if fp32 else 27), ("transpose_x1", "bool", transpose_x),
        ("transpose_x2", "bool", transpose_w), ("group_size", "int", (1 << 32) | (1 << 16) | 32),
    )]
    try:
        result = _native_tiling(device, cubes, inputs, _nd_tensor((m, n), dtype), attrs)
    except (AttributeError, KeyError) as error:
        raise ValueError(f"CANN QuantBatchMatmulV3 tiler failed: {error}") from error
    try:
        key = result["tiling_key"]
        data = bytes(result["tiling_data"])
    except KeyError as error:
        raise ValueError(f"CANN QuantBatchMatmulV3 tiler response is missing {error}") from error

    if key == (base_key | _STREAMK_KEY):
        native_cubes = result.get("block_dim")
        if len(data) != _STREAMK_TILING_BYTES or not isinstance(native_cubes, int) or native_cubes <= 0:
            raise ValueError(f"Invalid MXFP8 Stream-K record for {layout} {(m, n, k)} -> {dtype}")
        stream_m, stream_n, stream_k, base_m, base_n, base_k = struct.unpack_from("<6I", data, _STREAMK_MATMUL_OFFSET)
        single_core_k, k_l1 = struct.unpack_from("<2I", data, _STREAMK_SPLIT_OFFSET)
        if ((stream_m, stream_n, stream_k) != (m, n, k) or not min(base_m, base_n, base_k, single_core_k, k_l1)
                or max(base_m, base_n) > _STREAMK_TILE_EDGE or single_core_k % 64):
            raise ValueError(f"Incompatible MXFP8 Stream-K record for {layout} {(m, n, k)} -> {dtype}")
        tiles = ((m + base_m - 1) // base_m) * ((n + base_n - 1) // base_n)
        splits = (k + single_core_k - 1) // single_core_k
        if not (0 < (tiles % native_cubes) * splits <= native_cubes):
            raise ValueError(f"Invalid MXFP8 Stream-K tail coverage for {layout} {(m, n, k)} -> {dtype}")
        return MxBmmTiling(key, data, native_cubes)

    variants = (0, 1) if fp32 else (0, 1, 9, 10)
    if (key not in {base_key | (variant << 8) for variant in variants}
            or len(data) != _TILING_BYTES
            or struct.unpack_from("<3I", data) != (m, n, k)):
        raise ValueError(f"Unsupported MXFP8 BMM tiling for {layout} {(m, n, k)} -> {dtype}: "
                         f"key={key:#x}, bytes={len(data)}")
    # The pinned worker uses a four-tile window and derives L0 shapes itself.
    window, m_l0, n_l0 = struct.unpack_from("<IHH", data, 56)
    if window not in (0, 4) or m_l0 or n_l0:
        raise ValueError(f"Incompatible MXFP8 BMM tiling key={key:#x}: window={window}, L0={(m_l0, n_l0)}")
    base = struct.unpack_from("<3H", data, 24)
    tail_splits = struct.unpack_from("<4H", data, 36)
    if 0 in base or 0 in tail_splits or data[50]:  # isBias
        raise ValueError(f"Incompatible MXFP8 BMM tiling key={key:#x}: base={base}, tail={tail_splits}, bias={data[50]}")
    return MxBmmTiling(key, data)


@dataclass
class Mxfp8BmmFillConfig:
    tiling: MxBmmTiling
    workers: int
    x_scale: int
    w_scale: int
    records: list[bytes]
    record_slot: int = field(init=False)

    def fill(self, cfg, op, values):
        self.record_slot = len(self.records)
        tiling = self.tiling
        output_bytes = op.outputs[0].dtype_size
        header = _BMM_HEADER.pack(tiling.key, self.x_scale, self.w_scale, output_bytes, tiling.native_cubes)
        record = header + tiling.data
        if tiling.native_cubes:
            task = TaskType.TASK_MX_BMM_PARTIAL
            record = record.ljust(_STREAMK_SLOTS * _BMM_SLOT_BYTES, b"\0")
            self.records.extend(record[i:i + _BMM_SLOT_BYTES] for i in range(0, len(record), _BMM_SLOT_BYTES))
        else:
            m, _, k = struct.unpack_from("<3I", tiling.data)
            # Empty shared weight gradients are initialized by the host launch path.
            task = TaskType.TASK_BEGIN_TASK_GRAPH if m and not k else TaskType.TASK_MX_BMM
            self.records.append(record)
        fill_expert_compute_tasks(cfg, op, values, task, self.workers, False,
                                  [self.record_slot] * self.workers, cube=True)


@dataclass
class Mxfp8BmmReduceFillConfig:
    partial: Mxfp8BmmFillConfig

    @property
    def workers(self):
        return self.partial.workers

    def fill(self, cfg, op, values):
        fill_expert_compute_tasks(cfg, op, values, TaskType.TASK_MX_BMM_REDUCE, self.workers, False,
                                  [self.partial.record_slot] * self.workers, cube=False)

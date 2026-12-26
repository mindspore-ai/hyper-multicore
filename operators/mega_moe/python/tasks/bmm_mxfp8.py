# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Lower Dense MXFP8 BMM tilings into Cube and Stream-K reduction tasks."""
from __future__ import annotations

from typing import Any, Iterator, TYPE_CHECKING
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
import struct
from threading import RLock

from hyper_multicore.scheduler import TaskType
from hyper_multicore.tasks import (
    quant_batch_matmul_tiling, tiling_cache_context, typed_tiling as _cann_typed_tiling,
)
from hyper_multicore.tasks.utils import fill_expert_compute_tasks

if TYPE_CHECKING:
    from hyper_multicore.scheduler import RuntimeConfigC
    import torch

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
_PLATFORM_LOCK = RLock()
_TILING_SCOPE = ContextVar("_TILING_SCOPE", default=None)


@dataclass(frozen=True)
class MxBmmTiling:
    key: int
    data: bytes
    native_cubes: int = 0

    @property
    def scratch_bytes(self) -> int:
        """Count the bytes needed for split-K partial sums."""
        # The CANN Stream-K ABI allocates a full 256x256 FP32 slot per native Cube.
        return self.native_cubes * _STREAMK_TILE_EDGE ** 2 * 4


@contextmanager
def _compile_platform(device, cubes):
    """Read platform attributes lazily from the active NPU."""
    # Keep CANN and Torch imports lazy for CPU-only planning.
    import torch  # pylint: disable=import-outside-toplevel
    from tbe.common import platform  # pylint: disable=import-outside-toplevel

    with _PLATFORM_LOCK, torch.npu.device(device):
        # The TBE compile platform is process-wide, separate from the runtime device.
        current = tuple(platform.get_soc_spec(name) for name in ("SOC_VERSION", "AICORE_TYPE", "CORE_NUM"))
        target = (torch.npu.get_device_name(device), "AiCore", cubes)
        if target == current:
            yield
            return
        try:
            platform.set_current_compile_soc_info(*target)
            yield
        finally:
            platform.set_current_compile_soc_info(*current)


@contextmanager
def mx_bmm_tiling_scope(device: torch.device, cubes: int) -> Iterator[None]:
    """Keep the target compile platform active from the first cache miss."""
    target = (device, cubes)
    active = _TILING_SCOPE.get()
    if active is not None and active[0] == target:
        yield
        return
    with ExitStack() as stack:
        entered = False

        def enter_platform() -> None:
            """Enter the platform lazily on the first tiling cache miss."""
            nonlocal entered
            if not entered:
                stack.enter_context(_compile_platform(device, cubes))
                entered = True

        token = _TILING_SCOPE.set((target, enter_platform, tiling_cache_context()))
        try:
            yield
        finally:
            _TILING_SCOPE.reset(token)


def _native_tiling(device, cubes, inputs, output, attrs):
    scope = _TILING_SCOPE.get()
    if scope is not None and scope[0] == (device, cubes):
        scope[1]()
        return quant_batch_matmul_tiling(inputs, output, attrs)
    with _compile_platform(device, cubes):
        return quant_batch_matmul_tiling(inputs, output, attrs)


def _nd_tensor(shape, dtype):
    return {"shape": shape, "ori_shape": shape, "format": "ND", "ori_format": "ND", "dtype": dtype}


def make_mx_bmm_tiling(
    layout: str, m: int, n: int, k: int, output_bytes: int, cubes: int, *, device: torch.device,
) -> MxBmmTiling:
    """Resolve a shape against the active CANN tiling context."""
    scope = _TILING_SCOPE.get()
    context = scope[2] if scope is not None and scope[0] == (device, cubes) else tiling_cache_context()
    if context is None:
        return _compute_mx_bmm_tiling(layout, m, n, k, output_bytes, cubes, device, None)
    return _cached_mx_bmm_tiling(context, layout, m, n, k, output_bytes, cubes, device)


# Cache complete shapes, including short and tail shapes revisited by later microbatches.
@lru_cache(maxsize=1024)
def _cached_mx_bmm_tiling(context, layout, m, n, k, output_bytes, cubes, device):
    return _compute_mx_bmm_tiling(layout, m, n, k, output_bytes, cubes, device, context)


def clear_mx_bmm_tiling_cache() -> None:
    """Reset the shared Dense tiling results for reproducible measurements."""
    _cached_mx_bmm_tiling.cache_clear()


def _compute_mx_bmm_tiling(layout, m, n, k, output_bytes, cubes, device, context):
    """Build and validate one unbatched CANN matrix descriptor."""
    base_key = _DENSE_BLAZE | _TRANSPOSE[layout]
    if output_bytes != 2 and (layout != "TN" or output_bytes != 4):
        raise ValueError(f"Unsupported MXFP8 BMM output for {layout}: {output_bytes} bytes")
    if not m or not k:
        return MxBmmTiling(base_key, struct.pack("<3I52x", m, n, k))

    if context is not None:
        typed = _cann_typed_tiling.tile(device, cubes, layout, m, n, k, output_bytes, context)
        if typed is not None:
            try:
                tiling = _decode_mx_bmm_tiling(typed, layout, m, n, k, output_bytes)
            except ValueError:
                _cann_typed_tiling.announce_result(device, valid=False)
            else:
                _cann_typed_tiling.announce_result(device, valid=True)
                return tiling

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
    return _decode_mx_bmm_tiling(result, layout, m, n, k, output_bytes)


def _decode_streamk_bmm_tiling(result, key, data, layout, m, n, k, dtype):
    """Decode and validate the grouped matmul Stream-K tail record."""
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
    if not 0 < (tiles % native_cubes) * splits <= native_cubes:
        raise ValueError(f"Invalid MXFP8 Stream-K tail coverage for {layout} {(m, n, k)} -> {dtype}")
    return MxBmmTiling(key, data, native_cubes)


def _decode_mx_bmm_tiling(result, layout, m, n, k, output_bytes):
    """Decode the CANN grouped matmul tiling for a single expert group."""
    base_key = _DENSE_BLAZE | _TRANSPOSE[layout]
    fp32 = output_bytes == 4
    dtype = "float32" if fp32 else "bfloat16"
    try:
        key = result["tiling_key"]
        data = bytes(result["tiling_data"])
    except KeyError as error:
        raise ValueError(f"CANN QuantBatchMatmulV3 tiler response is missing {error}") from error

    if key == (base_key | _STREAMK_KEY):
        return _decode_streamk_bmm_tiling(result, key, data, layout, m, n, k, dtype)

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
    """Fill runtime tasks for a packed MXFP8 matrix operation."""
    tiling: MxBmmTiling
    workers: int
    x_scale: int
    w_scale: int
    records: list[bytes]
    record_slot: int = field(init=False)

    def encode(self, tiling: MxBmmTiling, output_bytes: int) -> bytes:
        """Encode an exact tiling against the task's operand positions."""
        header = _BMM_HEADER.pack(tiling.key, self.x_scale, self.w_scale, output_bytes, tiling.native_cubes)
        record = header + tiling.data
        return record.ljust(_STREAMK_SLOTS * _BMM_SLOT_BYTES, b"\0") if tiling.native_cubes else record

    def bind(self, descriptors: bytearray, tiling: MxBmmTiling, output_bytes: int) -> None:
        """Replace the record for this task in a copy of the descriptor table."""
        record = self.encode(tiling, output_bytes)
        start = self.record_slot * _BMM_SLOT_BYTES
        descriptors[start:start + len(record)] = record

    def fill(self, cfg: RuntimeConfigC, op: Any, values: Any) -> None:
        """Bind packed MXFP8 operands and split work across Cube cores."""
        self.record_slot = len(self.records)
        tiling = self.tiling
        record = self.encode(tiling, op.outputs[0].dtype_size)
        if tiling.native_cubes:
            task = TaskType.TASK_MX_BMM_PARTIAL
        else:
            m, _, k = struct.unpack_from("<3I", tiling.data)
            # Empty shared weight gradients are initialized by the host launch path.
            task = TaskType.TASK_BEGIN_TASK_GRAPH if m and not k else TaskType.TASK_MX_BMM
        self.records.extend(record[i:i + _BMM_SLOT_BYTES] for i in range(0, len(record), _BMM_SLOT_BYTES))
        fill_expert_compute_tasks(cfg, op, values, task, self.workers, False,
                                  [self.record_slot] * self.workers, cube=True)


@dataclass
class Mxfp8BmmReduceFillConfig:
    """Reduce partial results produced by a split-K matmul."""
    partial: Mxfp8BmmFillConfig

    @property
    def workers(self) -> int:
        """Return the number of partial matmul workers."""
        return self.partial.workers

    def fill(self, cfg: RuntimeConfigC, op: Any, values: Any) -> None:
        """Bind reduction tasks to the partial outputs."""
        fill_expert_compute_tasks(cfg, op, values, TaskType.TASK_MX_BMM_REDUCE, self.workers, False,
                                  [self.partial.record_slot] * self.workers, cube=False)

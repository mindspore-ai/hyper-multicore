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

from dataclasses import dataclass, field
from functools import lru_cache
import struct
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks import _cann_typed_tiling
from hyper_multicore.tasks._cann_typed_tiling import Matrix, TilingError
from hyper_multicore.tasks.utils import fill_expert_compute_tasks

if TYPE_CHECKING:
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


@dataclass(frozen=True)
class MxBmmTiling:
    key: int
    data: bytes
    native_cubes: int = 0

    @property
    def scratch_bytes(self) -> int:
        """Reserve a full 256x256 FP32 slot per native Cube for Stream-K."""
        return self.native_cubes * _STREAMK_TILE_EDGE ** 2 * 4


def make_mx_bmm_tilings(shapes: tuple[Matrix, ...], cubes: int, *, device: torch.device) -> tuple[MxBmmTiling, ...]:
    """Resolve one group of matrices sharing the same token extent, including empty ranks."""
    if all(not m or not k for _, m, _, k, _ in shapes):
        return tuple(MxBmmTiling(_DENSE_BLAZE | _TRANSPOSE[layout], struct.pack("<3I52x", m, n, k))
                     for layout, m, n, k, _ in shapes)
    return _cached_tilings(*_cann_typed_tiling.context(device, cubes), shapes)


@lru_cache(maxsize=256)
def _cached_tilings(platform, level, shapes):
    records = _cann_typed_tiling.tile(platform, level, shapes)
    tilings = []
    for index, (record, shape) in enumerate(zip(records, shapes, strict=True)):
        try:
            tilings.append(_decode_mx_bmm_tiling(record, *shape))
        except ValueError as error:
            raise TilingError(index, str(error)) from error
    return tuple(tilings)


def clear_mx_bmm_tiling_cache() -> None:
    """Reset shape results without unloading the registered CANN operator."""
    _cached_tilings.cache_clear()


def _decode_streamk_bmm_tiling(result, key, data, layout, m, n, k, dtype):
    """Decode and validate the grouped matmul Stream-K tail record."""
    native_cubes = result.block_dim
    if len(data) != _STREAMK_TILING_BYTES or native_cubes <= 0:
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
    key, data = result.key, result.payload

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

    def fill(self, cfg, op, values):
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
    partial: Mxfp8BmmFillConfig

    @property
    def workers(self):
        return self.partial.workers

    def fill(self, cfg, op, values):
        fill_expert_compute_tasks(cfg, op, values, TaskType.TASK_MX_BMM_REDUCE, self.workers, False,
                                  [self.partial.record_slot] * self.workers, cube=False)

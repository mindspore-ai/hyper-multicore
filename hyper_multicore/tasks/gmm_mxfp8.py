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
"""Versioned MX GMM side records; the existing runtime task ABI stays unchanged."""

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from hyper_multicore.scheduler.config import TaskDescC, TaskSplitValue
from hyper_multicore.scheduler.graph import OperatorNode
from hyper_multicore.tasks.utils import fill_expert_compute_tasks

MX_GMM_MAGIC = 0x4D58474D
MX_GMM_VERSION = 1
MX_GMM_TASK_TYPE = 142
MX_GMM_MAX_BUFFERS = 64
MX_GMM_DYNAMIC_GROUP = 1
MX_GMM_PREZEROED_OUTPUT = 2
MX_GMM_SCHEDULE_SHIFT = 10  # Low ten bits belong to group, pre-zero and row waves.
MX_GMM_ARGUMENT_SHIFT = MX_GMM_SCHEDULE_SHIFT + 3
MX_GMM_ARGUMENT_LIMIT = 1 << (32 - MX_GMM_ARGUMENT_SHIFT)
MX_GMM_LAYOUTS = {'NN': 0, 'NT': 1, 'TN': 2}
MX_GMM_OUTPUT_BF16 = 0
MX_GMM_OUTPUT_FP32 = 1
MX_GMM_TILES = {
    'baseline': (64, 128, 128, 256),
    't1': (128, 128, 128, 256),
    't2': (64, 256, 128, 256),
    't3': (128, 128, 128, 512),
    't4': (256, 128, 128, 256),
    't5': (128, 256, 128, 256),
    't6': (256, 256, 128, 256),
}


class MxGmmSchedule(IntEnum):
    """Full-K assignment for one indexed projection. Zero preserves the ordinary scheduler."""
    DEFAULT = 0
    UP_CLAIM = 1
    DOWN_PUBLISH = 2
    NT_FIRST = 3
    NT_SECOND = 4
    TN_CLAIM = 5


class MxGmmDescriptor(ctypes.LittleEndianStructure):
    """One pointer-free, per-expert/per-worker MX task record."""

    _fields_ = [(name, ctypes.c_uint32) for name in (
        'magic', 'version', 'size', 'layout', 'flags',
        'x_scale_position', 'w_scale_position', 'cube_index', 'cube_count',
        'm', 'n', 'k', 'base_m', 'base_n', 'base_k',
        'k_al1', 'k_bl1', 'scale_k', 'db_l0c', 'output_dtype',
    )] + [(name, ctypes.c_uint64) for name in (
        'x_offset', 'w_offset', 'y_offset', 'x_scale_offset', 'w_scale_offset', 'group_list_offset',
    )]

    @property
    def schedule(self) -> MxGmmSchedule:
        """Return the typed schedule independent of the existing row-wave fields."""
        return MxGmmSchedule((self.flags >> MX_GMM_SCHEDULE_SHIFT) & 7)

    @property
    def schedule_argument(self) -> int:
        """Counter word for claims, pool start for publication, or peer N tiles for paired NT."""
        return self.flags >> MX_GMM_ARGUMENT_SHIFT

    def set_schedule(self, schedule: MxGmmSchedule, argument: int) -> None:
        """Bind a verified projection without changing record size or row-wave encoding."""
        if not isinstance(schedule, MxGmmSchedule) or not schedule or self.flags >> MX_GMM_SCHEDULE_SHIFT:
            raise ValueError("MX GMM needs one non-default projection schedule")
        if not isinstance(argument, int) or isinstance(argument, bool) or not 0 < argument < MX_GMM_ARGUMENT_LIMIT:
            raise ValueError("MX GMM schedule argument exceeds its field")
        self.flags |= (schedule << MX_GMM_SCHEDULE_SHIFT) | (argument << MX_GMM_ARGUMENT_SHIFT)


def resolve_mx_gmm_tile(tile: str | None = None) -> str:
    """Resolve the configured GMM tile before encoding a descriptor."""
    tile = 't6' if tile is None else tile
    if tile not in MX_GMM_TILES:
        raise ValueError(f'Unsupported MX GMM tile: {tile}; expected one of {tuple(MX_GMM_TILES)}')
    return tile


def make_mx_gmm_descriptor(
    *, layout: str, m: int, n: int, k: int,
    x_scale_position: int, w_scale_position: int,
    cube_count: int, cube_index: int = 0,
    x_offset: int = 0, w_offset: int = 0, y_offset: int = 0,
    x_scale_offset: int = 0, w_scale_offset: int = 0,
    group_list_offset: int = 0, output_dtype: int = MX_GMM_OUTPUT_BF16, tile: str | None = None,
) -> MxGmmDescriptor:
    """Create conservative arch35 tiling and offsets measured in bytes.

    Group-list offset selects an expert endpoint in the original cumulative list.
    The worker replaces M (NN/NT) or K (TN) with that expert's actual received rows.
    The task builder may supply an explicit tile; the standard path uses t6.
    """
    if layout not in MX_GMM_LAYOUTS:
        raise ValueError(f'Unsupported MX GMM layout: {layout}')
    tile = resolve_mx_gmm_tile(tile)
    if cube_count <= 0 or not 0 <= cube_index < cube_count:
        raise ValueError(f'Invalid MX cube worker {cube_index}/{cube_count}')
    values = {"m": m, "n": n, "k": k, "x_scale_position": x_scale_position, "w_scale_position": w_scale_position,
              "x_offset": x_offset, "w_offset": w_offset, "y_offset": y_offset,
              "x_scale_offset": x_scale_offset, "w_scale_offset": w_scale_offset,
              "group_list_offset": group_list_offset}
    if any(value < 0 for value in values.values()) or n == 0:
        raise ValueError(f'Invalid MX GMM dimensions/offsets: {values}')
    if output_dtype not in (MX_GMM_OUTPUT_BF16, MX_GMM_OUTPUT_FP32):
        raise ValueError(f'Unsupported MX output dtype: {output_dtype}')
    if group_list_offset % 8:
        raise ValueError('MX group_list_offset must address an INT64 endpoint')
    record = MxGmmDescriptor()
    if max(x_scale_position, w_scale_position) >= MX_GMM_MAX_BUFFERS:
        raise ValueError('MX scale positions must be within the 64-slot buffer list')
    record.flags = MX_GMM_DYNAMIC_GROUP
    record.magic = MX_GMM_MAGIC
    record.version = MX_GMM_VERSION
    record.size = ctypes.sizeof(MxGmmDescriptor)
    record.layout = MX_GMM_LAYOUTS[layout]
    record.cube_index = cube_index
    record.cube_count = cube_count
    record.base_m, record.base_n, record.base_k, record.k_al1 = MX_GMM_TILES[tile]
    record.k_bl1 = record.scale_k = record.k_al1
    record.db_l0c = 1 if tile == 't6' else 2
    record.output_dtype = output_dtype
    for name, value in values.items():
        field = dict(MxGmmDescriptor._fields_)[name]  # pylint: disable=protected-access
        if value >= 1 << (8 * ctypes.sizeof(field)):
            raise ValueError(f'MX field {name} exceeds its serialized range: {value}')
        setattr(record, name, value)
    return record


def mx_gmm_l1_bytes(record: MxGmmDescriptor) -> int:
    """Return conservative double-buffered data and scale L1 storage."""
    data = 2 * (record.base_m * record.k_al1 + record.base_n * record.k_bl1)
    scales = 2 * (record.base_m + record.base_n) * ((record.scale_k + 63) // 64) * 2
    return data + scales


def serialize_mx_gmm_descriptors(records: Sequence[MxGmmDescriptor]) -> bytes:
    """Serialize records without embedding live gathered-weight pointers."""
    return b''.join(bytes(record) for record in records)



@dataclass
class Mxfp8GmmFillConfig:
    """Attach one MX grouped matmul descriptor to each expert worker."""
    layout: str
    m: int
    n: int
    k: int
    x_scale: int
    w_scale: int
    workers: int
    records: list
    tile: str | None = None
    first: bool = False
    guest_weights: tuple[int, int, int, int] | None = None
    guest_output: tuple[int, int] | None = None
    prezeroed_output: bool = False
    diagnostic_waves: int = 1

    def diagnostic_parameter_position(self, task: TaskDescC, io: str, index: int, position: int) -> int:
        """Resolve the two ABI operands that differ between home and guest experts."""
        expert = task.task_index // (self.workers * self.diagnostic_waves)
        if io == 'input' and index == 1 and self.guest_weights is not None and expert >= self.guest_weights[0]:
            return self.guest_weights[1]
        if io == 'output' and index == 0 and self.guest_output is not None and expert >= self.guest_output[0]:
            return self.guest_output[1]
        return position

    def fill(self, cfg: Any, op: OperatorNode, tsv: TaskSplitValue) -> None:
        """Populate the runtime tasks and keep their descriptor indices in sync."""
        indices = []
        for expert in range(tsv.single_rank_expert_num):
            slot, weight_scale = expert, self.w_scale
            if self.guest_weights is not None and expert >= self.guest_weights[0]:
                slot -= self.guest_weights[0]
                weight_scale = self.guest_weights[2]
            output_slot = expert
            if self.guest_output is not None and expert >= self.guest_output[0]:
                output_slot -= self.guest_output[0]
            for worker in range(self.workers):
                indices.append(len(self.records))
                self.records.append(make_mx_gmm_descriptor(
                    layout=self.layout, m=self.m, n=self.n, k=self.k,
                    x_scale_position=self.x_scale, w_scale_position=weight_scale,
                    cube_count=self.workers, cube_index=worker, group_list_offset=expert * 8,
                    w_offset=0 if self.layout == 'TN' else slot * self.n * self.k,
                    w_scale_offset=0 if self.layout == 'TN' else slot * self.n * self.k // 32,
                    y_offset=output_slot * self.m * self.n * op.outputs[0].dtype_size if self.layout == 'TN' else 0,
                    output_dtype=MX_GMM_OUTPUT_FP32 if op.outputs[0].dtype_size == 4 else MX_GMM_OUTPUT_BF16,
                    tile=self.tile,
                ))
                if self.prezeroed_output:
                    self.records[-1].flags |= MX_GMM_PREZEROED_OUTPUT
        stage_start = tsv.pre_task_num
        fill_expert_compute_tasks(cfg, op, tsv, MX_GMM_TASK_TYPE, self.workers, self.first, indices, cube=True)
        if self.guest_weights is not None:
            home, position, _, ready_position = self.guest_weights
            for offset in range(home * self.workers, len(indices)):
                task = cfg.all_tasks[stage_start + offset]
                task.inputs[1].input_position = position
                task.extra_value_1 = ready_position + 1
        if self.guest_output is not None:
            home, position = self.guest_output
            for offset in range(home * self.workers, len(indices)):
                cfg.all_tasks[stage_start + offset].outputs[0].input_position = position

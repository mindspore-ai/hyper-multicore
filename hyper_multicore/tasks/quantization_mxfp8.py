# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Versioned side records for group-aware BF16 MX quantization tasks."""

from dataclasses import dataclass
from enum import IntEnum
import struct
from typing import Any, Iterable

from hyper_multicore.scheduler.config import TaskSplitValue
from hyper_multicore.scheduler.graph import OperatorNode
from hyper_multicore.tasks.utils import fill_expert_compute_tasks

MX_QUANT_TASK = 143
MX_SWIGLU_TASK = 145
MX_SWIGLU_GRAD_TASK = 146
MX_ACTIVATION_SITU_GLU = 2
MX_ACTIVATION_SITU_GLU_PIECEWISE = 3
MX_QUANT_MAGIC = 0x4D585154
_RECORD = struct.Struct('<IHH10I2Q')


class MxQuantAxes(IntEnum):
    # TaskDesc.extra_value_1 for MX quantization tasks.
    DUAL = 0
    ROW = 1
    COLUMN = 2


@dataclass(frozen=True)
class MxQuantDescriptor:
    """Describe one logical vector worker processing one expert's tokens.

    ``columns`` is always the quantized output width: H for plain quantization,
    I for SwiGLU forward, and 2I for SwiGLU backward. The cumulative group list
    supplies the actual token range at execution time. Scale storage retains the
    original packed64*2 grouped-column convention, including empty-group gaps.
    Zero clamp bits select the unclamped activation specialization.
    """

    columns: int
    expert_index: int
    worker_index: int = 0
    worker_count: int = 1
    task_type: int = MX_QUANT_TASK
    clamp_limit_bits: int = 0
    dense_swiglu_grad: int | bool = False
    probability_position: int = 0
    origin_position: int = 0
    probability_stride: int = 0

    def __post_init__(self) -> None:
        fields = (self.columns, self.expert_index, self.worker_index, self.worker_count,
                  self.task_type, self.clamp_limit_bits, self.probability_position, self.origin_position)
        if any(not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF
               for value in fields):
            raise ValueError('MX quant descriptor fields must be nonnegative uint32 integers')
        if self.columns == 0 or self.columns % 64:
            raise ValueError('MX quant columns must be a positive multiple of 64')
        if self.worker_count == 0 or self.worker_index >= self.worker_count:
            raise ValueError('MX quant worker_index must be smaller than positive worker_count')
        if self.task_type not in (MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK):
            raise ValueError('Unsupported MX quant task type')
        if self.task_type == MX_SWIGLU_GRAD_TASK and self.columns % 128:
            raise ValueError('SwiGLU backward output columns must be a multiple of 128')
        if self.clamp_limit_bits >= 0x7F800000 or (self.task_type == MX_QUANT_TASK and self.clamp_limit_bits):
            raise ValueError('MX clamp bits require an activation task and a finite nonnegative float32')
        self._validate_probability_operands()

    def _validate_probability_operands(self) -> None:
        """Validate optional row weights and activation ports."""
        if (not isinstance(self.probability_stride, int) or isinstance(self.probability_stride, bool)
                or not 0 <= self.probability_stride < 2**64):
            raise ValueError('MX probability stride must be a uint64 row count')
        if self.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU:
            self._validate_joint_situ()
            return
        if self.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU_PIECEWISE:
            if self.task_type not in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK) or self.clamp_limit_bits:
                raise ValueError('Piecewise SiTUGLU activation requires an unclamped activation task')
            self._validate_row_weights()
            return
        if self.dense_swiglu_grad not in (0, 1, False, True):
            raise ValueError('Unsupported MX activation variant')
        self._validate_row_weights()
        if self.dense_swiglu_grad and (self.task_type != MX_SWIGLU_GRAD_TASK or self.clamp_limit_bits):
            raise ValueError('Dense SwiGLU backward requires an unclamped backward task')

    def _validate_joint_situ(self) -> None:
        """The postweighted joint variant stores its two limits in the stride word."""
        if (self.task_type not in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK) or self.clamp_limit_bits
                or self.probability_position or self.origin_position or self.probability_stride == 0):
            raise ValueError('SiTUGLU activation requires an unclamped activation task and packed parameters')

    def _validate_row_weights(self) -> None:
        """Check the physical ports shared by both preweighted activation kinds."""
        if self.probability_position:
            if (self.task_type == MX_QUANT_TASK or self.dense_swiglu_grad == 1
                    or not 0 < self.probability_position < 64 or not 0 < self.origin_position < 64
                    or self.probability_position == self.origin_position or self.probability_stride <= 0):
                raise ValueError('Weighted MX activation requires distinct bounded probability/origin ports and stride')
        elif self.origin_position or self.probability_stride:
            raise ValueError('Unweighted MX activation cannot declare probability operands')

    @property
    def block_rows(self) -> int:
        """Match the upstream packed-column quantization block height."""
        return 64

    @property
    def block_columns(self) -> int:
        """Keep the backward three-input scratch footprint within the native UB."""
        return 128 if self.task_type == MX_SWIGLU_GRAD_TASK else 256

    def serialize(self) -> bytes:
        """Return the 64-byte little-endian native record."""
        return _RECORD.pack(MX_QUANT_MAGIC, 3, 2, self.columns, self.expert_index,
                            self.worker_index, self.worker_count, self.block_rows, self.block_columns,
                            self.task_type, _RECORD.size, self.clamp_limit_bits, self.dense_swiglu_grad,
                            self.probability_position | (self.origin_position << 32), self.probability_stride)


@dataclass(frozen=True)
class MxReplicaQuantDescriptor(MxQuantDescriptor):
    """Replica versions store a single port, stride and row wave in the final 20 bytes."""
    row_wave: int = 0

    def _validate_probability_operands(self) -> None:
        for value in (self.row_wave, self.probability_stride):
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
                raise ValueError("MX replica wave and stride must be uint32 integers")
        if self.row_wave > 2:
            raise ValueError("MX row wave requires a valid range")
        if (self.dense_swiglu_grad or self.origin_position or self.probability_position >= 63
                or self.probability_stride and not self.probability_position
                or self.probability_position and self.task_type == MX_QUANT_TASK):
            raise ValueError("MX replica probability operands require a SwiGLU task and implicit origin")

    def serialize(self) -> bytes:
        """Use the paired-wave versions only when a row wave is selected."""
        version = (3 if self.probability_position else 2) + (2 if self.row_wave else 0)
        return _RECORD.pack(MX_QUANT_MAGIC, version, 2, self.columns, self.expert_index,
                            self.worker_index, self.worker_count, self.block_rows, self.block_columns,
                            self.task_type, _RECORD.size, self.clamp_limit_bits,
                            self.probability_position, self.probability_stride, self.row_wave)


def serialize_mx_quant_descriptors(records: Iterable[MxQuantDescriptor]) -> bytes:
    """Concatenate records for a contiguous uint8 side-table buffer."""
    return b''.join(record.serialize() for record in records)



@dataclass
class Mxfp8QuantFillConfig:
    """Describe the per-expert MX quantization tasks."""
    kind: int
    columns: int
    workers: int
    first: bool
    records: list
    clamp_limit_bits: int = 0
    dense_swiglu_grad: int | bool = False
    probability_position: int = 0
    origin_position: int = 0
    probability_stride: int = 0
    axes: MxQuantAxes = MxQuantAxes.DUAL
    descriptor: type[MxQuantDescriptor] = MxQuantDescriptor

    def fill(self, cfg: Any, op: OperatorNode, tsv: TaskSplitValue) -> None:
        """Populate the runtime task table and MX quantization records."""
        indices = []
        for expert in range(tsv.single_rank_expert_num):
            for worker in range(self.workers):
                indices.append(len(self.records))
                self.records.append(self.descriptor(
                    columns=self.columns, expert_index=expert, worker_index=worker,
                    worker_count=self.workers, task_type=self.kind, clamp_limit_bits=self.clamp_limit_bits,
                    dense_swiglu_grad=self.dense_swiglu_grad,
                    probability_position=self.probability_position, origin_position=self.origin_position,
                    probability_stride=self.probability_stride,
                ))
        start = tsv.pre_task_num
        fill_expert_compute_tasks(cfg, op, tsv, self.kind, self.workers, self.first, indices, cube=False)
        if self.axes != MxQuantAxes.DUAL:
            for task_id in range(start, tsv.pre_task_num):
                cfg.all_tasks[task_id].extra_value_1 = self.axes

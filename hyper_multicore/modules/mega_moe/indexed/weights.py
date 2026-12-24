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
"""Resolve current physical expert weights after each FSDP gather phase."""

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class MXFP8PhysicalWeight:
    """Borrow one phase of the indexed operands. BF16 leaves the scale ports empty."""

    logical_shape: tuple[int, int, int]
    col_data: torch.Tensor | None = None
    col_scale: torch.Tensor | None = None
    row_data: torch.Tensor | None = None
    row_scale: torch.Tensor | None = None


@dataclass(frozen=True)
class BF16ExpertWeightBinding:
    """Keep the original dense root and convert routed EOI weights per phase."""

    root: torch.Tensor
    logical_shape: tuple[int, int, int]
    forward_axis: Literal["row", "col"] = "col"
    layout: Literal["EIO", "EOI"] = "EIO"
    joint: bool = False

    def resolve(self, phase: Literal["forward", "backward"]) -> MXFP8PhysicalWeight:
        """Materialize the compute copy only after the current FSDP unshard."""
        if self.root.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Indexed BF16 weights require BF16 or FP32 roots")
        data = self.root.detach()
        if self.layout == "EOI":
            data = data.transpose(1, 2)
        # A same-dtype to() can return the strided view even with a memory format.
        data = data.to(torch.bfloat16, memory_format=torch.contiguous_format).contiguous()
        data = data.view(self.root.shape if self.joint else self.logical_shape)
        unused = data.new_empty((data.shape[0], 0), dtype=torch.uint8)
        if (phase == "forward") == (self.forward_axis == "col"):
            return MXFP8PhysicalWeight(self.logical_shape, col_data=data, col_scale=unused)
        return MXFP8PhysicalWeight(self.logical_shape, row_data=data, row_scale=unused)


@dataclass(frozen=True)
class MXFP8ExpertWeightBinding:
    """Retain the original unsharded root, never a phase-specific quantized view.

    The parameter owner refreshes the root's physical fields in place during backward
    all-gather. A 3-D MXFP8 wrapper constructed during forward does not receive
    those replacements. Autograd contexts keep this binding and resolve it again
    after pre-backward hooks have materialized the current root.
    """

    root: torch.Tensor
    logical_shape: tuple[int, int, int]
    forward_axis: Literal["row", "col"] = "col"
    block_fp8: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.root, torch.Tensor):
            raise TypeError('MegaMoE MXFP8 weights require an original tensor root with physical MX storage.')
        if len(self.logical_shape) != 3 or any(size <= 0 for size in self.logical_shape):
            raise ValueError(f'MegaMoE MXFP8 expert shape must be positive [E,M,N], got {self.logical_shape}.')
        experts, rows, columns = self.logical_shape
        if rows % 64 or columns % 64:
            raise ValueError(f'MegaMoE MXFP8 expert shape requires M/N divisible by 64, got {self.logical_shape}.')
        accepted = ((experts * rows, columns), self.logical_shape)
        if tuple(self.root.shape) not in accepted:
            raise ValueError(
                f'MegaMoE MXFP8 root shape {tuple(self.root.shape)} does not match expert shape {self.logical_shape}.')

    def _weight_storage(self, direction):
        """Read the current root after any FSDP reshard and gather."""
        if self.block_fp8:
            field = 'scale2' if direction == 'col' else 'scale1'
            data, scale = getattr(self.root, 'qdata', None), getattr(self.root, field, None)
            if data is None or scale is None:
                raise ValueError(f'Block FP8 current root is missing required {direction} qdata/{field}.')
            return data, scale
        data = getattr(self.root, f'{direction}_data', None)
        scale = getattr(self.root, f'{direction}_scale', None)
        if data is None or scale is None:
            raise ValueError(f'MegaMoE MXFP8 current root is missing required {direction} data/scale.')
        return data, scale

    def _physical_pair(self, direction: Literal['row', 'col']) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate and return the required packed weight axis."""
        data, scale = self._weight_storage(direction)
        if data.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
            raise TypeError('MegaMoE MXFP8 physical storage requires E4M3FN data and packed uint8 E8M0 scales.')
        if not data.is_contiguous() or not scale.is_contiguous():
            raise ValueError("MX physical data and scale must be contiguous; implicit copies are forbidden")
        if data.device != self.root.device or scale.device != self.root.device:
            raise ValueError("MX physical data, scales and current root must share a device")
        experts, rows, columns = self.logical_shape
        scale_shape = ((experts, rows, columns // 64, 2) if direction == 'row'
                       else (experts, rows // 64, columns, 2))
        if self.block_fp8:
            # Reject transposed or swapped grids even when the element counts match.
            flat_scale = (scale_shape[0] * scale_shape[1], *scale_shape[2:])
            if data.shape not in (self.logical_shape, (experts * rows, columns)):
                raise ValueError(f'Block FP8 qdata must match EIO shape {self.logical_shape}')
            if scale.shape not in (scale_shape, flat_scale):
                raise ValueError(f'Block FP8 {direction} scale must match packed shape {scale_shape}')
        return data.view(self.logical_shape), scale.view(scale_shape)

    def resolve(self, phase: Literal['forward', 'backward']) -> MXFP8PhysicalWeight:
        """Resolve only the axis consumed by the current execution phase."""
        if phase == 'forward':
            axis = self.forward_axis
        elif phase == 'backward':
            axis = 'row' if self.forward_axis == 'col' else 'col'
        else:
            raise ValueError(f'MegaMoE MXFP8 phase must be forward/backward, got {phase!r}.')
        data, scale = self._physical_pair(axis)
        if axis == 'col':
            return MXFP8PhysicalWeight(self.logical_shape, col_data=data, col_scale=scale)
        return MXFP8PhysicalWeight(self.logical_shape, row_data=data, row_scale=scale)


ExpertWeightBinding = BF16ExpertWeightBinding | MXFP8ExpertWeightBinding


@dataclass(frozen=True)
class MXFP8ForwardWeights:
    """Borrow the checked forward views and keep their root bindings for backward."""

    bindings: tuple[ExpertWeightBinding, ExpertWeightBinding]
    physical: tuple[MXFP8PhysicalWeight, MXFP8PhysicalWeight]

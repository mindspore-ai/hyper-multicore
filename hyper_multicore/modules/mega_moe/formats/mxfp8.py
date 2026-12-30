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
"""Physical matrix axes and scale storage for MXFP8."""
from typing import Any

import torch


def row_buffers(rows: int, columns: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate row-major FP8 values and one scale byte per block of 32 columns."""
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, columns // 64, 2), dtype=torch.uint8, device=device))


def column_buffers(rows: int, columns: int, experts: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Include one additional scale tile for the partially filled rows of each expert."""
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty(((rows + 63) // 64 + experts, columns, 2), dtype=torch.uint8, device=device))


def quantized_buffers(rows: int, columns: int, experts: int, device: Any,
                       *, row_only: bool = False) -> tuple[torch.Tensor, ...]:
    """Allocate packed axes, sharing a single placeholder for absent columns."""
    row, scale = row_buffers(rows, columns, device)
    if row_only:
        empty = torch.empty(0, dtype=torch.uint8, device=device)
        return row, scale, empty, empty
    return row, scale, *column_buffers(rows, columns, experts, device)

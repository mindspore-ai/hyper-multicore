# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Physical matrix axes and scale storage for MXFP8."""
from typing import Any

import torch


def row_buffers(rows, columns, device):
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, columns // 64, 2), dtype=torch.uint8, device=device))


def column_buffers(rows, columns, experts, device):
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

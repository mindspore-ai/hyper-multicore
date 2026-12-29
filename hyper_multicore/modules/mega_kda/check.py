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
"""Pure configuration and sequence boundary checks."""
from __future__ import annotations

import math
from typing import Any

import torch


def _validate_int_args(named_values: tuple[tuple[str, Any], ...]) -> None:
    """Ensure integer constructor hyperparameters are strict ints (not bools or floats)."""
    for name, val in named_values:
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an int, got {type(val).__name__}")


def _validate_float_args(gate_lower_bound: float | None, rms_norm_eps: float) -> None:
    """Validate floating-point constructor hyperparameters."""
    if isinstance(rms_norm_eps, bool) or not isinstance(rms_norm_eps, (int, float)):
        raise TypeError(f"rms_norm_eps must be a float, got {type(rms_norm_eps).__name__}")
    if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0.0:
        raise ValueError(f"rms_norm_eps must be finite and positive, got {rms_norm_eps}")
    if gate_lower_bound is not None:
        if isinstance(gate_lower_bound, bool) or not isinstance(gate_lower_bound, (int, float)):
            raise TypeError(f"gate_lower_bound must be float or None, got {type(gate_lower_bound).__name__}")
        if not math.isfinite(gate_lower_bound) or gate_lower_bound > 0:
            raise ValueError(f"gate_lower_bound must be finite and non-positive or None, got {gate_lower_bound}")


def validate_init_args(
    num_heads: int,
    head_dim: int,
    chunk_size: int,
    conv_size: int,
    cp_size: int,
    cp_rank: int,
    dtype: torch.dtype,
    gate_lower_bound: float | None,
    rms_norm_eps: float,
) -> None:
    """Validate constructor hyperparameters."""
    _validate_int_args((
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("chunk_size", chunk_size),
        ("conv_size", conv_size),
        ("cp_size", cp_size),
        ("cp_rank", cp_rank),
    ))
    if num_heads <= 0:
        raise ValueError(f"num_heads ({num_heads}) must be positive")
    if num_heads % 2 != 0:
        raise ValueError(f"MegaKda requires an even num_heads, got {num_heads}")
    if conv_size != 4:
        raise ValueError(f"MegaKda currently supports conv_size=4, got {conv_size}")
    if head_dim != 128 or chunk_size != 64:
        raise ValueError(
            f"MegaKda currently supports head_dim=128 and chunk_size=64, got {head_dim}, {chunk_size}"
        )
    if cp_size <= 0 or not 0 <= cp_rank < cp_size:
        raise ValueError(f"Invalid CP config: cp_size={cp_size}, cp_rank={cp_rank}")
    if dtype != torch.bfloat16:
        raise ValueError(f"MegaKda currently supports dtype=torch.bfloat16, got {dtype}")
    _validate_float_args(gate_lower_bound, rms_norm_eps)


def normalize_boundaries(vals: tuple[int, ...], seq_full: int) -> tuple[int, ...] | None:
    """Collapse empty documents while preserving the original token coordinates."""
    if len(vals) < 2 or vals[0] != 0 or vals[-1] != seq_full:
        raise ValueError(f"cu_seqlens must start at 0 and end at seq_full={seq_full}, got {vals}")
    for prev, nxt in zip(vals, vals[1:]):
        if prev > nxt:
            raise ValueError(f"cu_seqlens must be non-decreasing, got {vals}")
    cleaned = [0]
    for val in vals[1:]:
        if val > cleaned[-1]:
            cleaned.append(val)
    if len(cleaned) <= 2:
        return None
    return tuple(cleaned)

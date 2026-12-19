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
"""Shared receive and growth limits, independent of the execution backend."""

import math

_DEFAULT_CAPACITY_FACTOR = 1.25


def _capacity_factor(name: str, value: float | None, default: float = _DEFAULT_CAPACITY_FACTOR) -> float:
    """Normalize an optional capacity multiplier before binding EP resources."""
    if value is None:
        return default
    try:
        valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        valid = valid_type and math.isfinite(value) and value >= 1.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite number at least 1.0, got {value!r}")
    return float(value)


def _resolve_capacity_factors(
    dispatch_mode: str,
    initial_capacity_factor: float | None,
    capacity_growth_factor: float | None,
) -> tuple[float, float]:
    """Resolve factors for the initial directional buffer and dynamic growth."""
    if dispatch_mode not in ("push", "pull"):
        raise ValueError("dispatch_mode must be push or pull")
    initial_default = 1.0 if dispatch_mode == "pull" else _DEFAULT_CAPACITY_FACTOR
    return (
        _capacity_factor("initial_capacity_factor", initial_capacity_factor, initial_default),
        _capacity_factor("capacity_growth_factor", capacity_growth_factor),
    )

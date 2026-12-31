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
"""MoonEP placement on top of MegaMoE's logical route exchange."""

from dataclasses import dataclass
from math import ceil


def moon_receive_rows(mean_bound: int, home: int, factor: float | None) -> int:
    """Reserve workspace independently of the per-step MoonEP quotas."""
    if factor is not None:
        if factor > 2**31 - 1:
            raise ValueError("MoonEP device_route_receive_factor exceeds the INT32 row limit")
        return ceil(mean_bound * factor)
    # Keep the existing bounded workspace layout for large inputs.
    # This headroom never increases a rank's target in the device planner.
    if mean_bound < 3 * home * 64:
        return mean_bound
    return mean_bound + (64 + 63) * home


@dataclass(frozen=True)
class MoonEPPlanner:
    """Select MoonEP balancing, physical slot order and ordered Top8 reductions.

    Uses only MegaMoE's device planner and transport. Each rank reserves one
    guest slot per home expert. Rank loads differ by at most one row.
    Bounded routing reserves workspace independently of these quotas.
    Exact routing uses the live placement.
    """

    @staticmethod
    def configuration_key() -> str:
        """Identify the fixed device policy in the collective configuration."""
        return "moonep"

    @staticmethod
    def validate(spec: dict) -> None:
        """Check the numerical contract for matching MoonEP outputs and dX."""
        width = spec["hidden_size"]
        if spec["top_k"] != 8 or not spec["apply_probs_before_fc2"] or width > 5120 or width % 64:
            raise ValueError("MoonEPPlanner requires Top8, FC2 preweighting and 64-aligned hidden_size <= 5120")

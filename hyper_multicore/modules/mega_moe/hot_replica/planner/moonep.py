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
    """Reserve rows without changing MoonEPPlan::Match or its K64 boundaries."""
    if factor is not None:
        if factor > 2**31 - 1:
            raise ValueError("MoonEP device_route_receive_factor exceeds the INT32 row limit")
        return ceil(mean_bound * factor)
    # Small inputs use exact cuts. Above the threshold, each physical interval
    # can gain at most 63 rows. A receiver matches its target before rounding
    # (2 * home intervals). Only non-receivers can retain 64 * home excess.
    if mean_bound < 3 * home * 64:
        return mean_bound
    return mean_bound + (64 + 63) * home


@dataclass(frozen=True)
class MoonEPPlanner:
    """Select MoonEP balancing, physical slot order and ordered Top-K reductions.

    Uses only MegaMoE's device planner and transport. Each rank reserves one
    guest slot per home expert. Bounded routing covers the balance tolerance
    and K64 rounding unless an explicit receive factor overrides the reservation.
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
        if not 1 <= spec["top_k"] <= 512 or not spec["apply_probs_before_fc2"] or width <= 0 or width % 64:
            raise ValueError(
                "MoonEPPlanner requires Top-K in [1, 512], FC2 preweighting and positive 64-aligned hidden_size")

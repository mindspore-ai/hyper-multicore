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
    """Select MoonEP balancing, physical slot order and ordered Top8 reductions.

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
        if spec["top_k"] != 8 or not spec["apply_probs_before_fc2"] or width > 5120 or width % 64:
            raise ValueError("MoonEPPlanner requires Top8, FC2 preweighting and 64-aligned hidden_size <= 5120")


@dataclass(frozen=True)
class MoonEPDevicePlanner:
    """Bind external MoonEP placement without model, transport or Top-K restrictions of the fused executor."""

    replica_slots_per_rank: int | None = None

    def bind_device(self, *, ep_size, num_experts, top_k, hidden_size, token_bound,
                    receive_factor, device, rank_nodes=(), mte_edges=()):
        """Bind once per topology. All peers must use the same node labels and allowed edges."""
        from ..mx_fixed_route import ExternalMoonPlanner

        slots = self.replica_slots_per_rank
        if slots is not None and (type(slots) is not int or slots < 1):
            raise ValueError("MoonEP requires a positive number of replica slots")
        return ExternalMoonPlanner(ep_size, num_experts, top_k, hidden_size, token_bound,
                                   receive_factor, slots, device, rank_nodes, mte_edges)


@dataclass(frozen=True)
class MoonEPReadinessPlanner(MoonEPDevicePlanner):
    """Compare complete dispatch, expert and return schedules in equivalent rows."""

    replica_cost_rows: tuple[int, int, int] = (0, 0, 0)
    gradient_overlap_rows: int = 0

    def bind_device(self, **kwargs):
        from .readiness import ReadinessSchedule

        if (len(self.replica_cost_rows) != 3 or any(type(x) is not int or not 0 <= x <= 2**30
                for x in (*self.replica_cost_rows, self.gradient_overlap_rows))):
            raise ValueError("Expected three nonnegative replica costs and a gradient overlap budget")
        return ReadinessSchedule(super().bind_device(**kwargs), self.replica_cost_rows, self.gradient_overlap_rows)

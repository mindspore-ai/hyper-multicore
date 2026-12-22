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
"""Source-ordered, single-guest MoonEP placement for the BF16 host planner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .api import BasePlanner, ExpertPlacement, PlacementRequest

_BLOCK = 64


def _match(totals: np.ndarray, *, slack: int, fill: bool) -> np.ndarray | None:
    """Move rows from the largest excess to the largest deficit, breaking ties by rank."""
    ranks = len(totals)
    mean, extra = divmod(int(totals.sum()), ranks)
    balance = totals - mean - (np.arange(ranks) < extra)
    quotas = np.diag(totals)
    for _ in range(ranks - 1):
        donor, dst = balance.argmax(), balance.argmin()
        excess, need = balance[donor], -balance[dst]
        if max(excess, need) <= slack:
            break
        # The exact policy tries a minimal transfer first. If that needs two
        # donors on one rank, restart and retire each receiver in one move.
        if not fill and quotas[:, dst].sum() != quotas[dst, dst]:
            return None
        moved = need if fill else min(excess, need)
        quotas[donor, dst] += moved
        quotas[donor, donor] -= moved
        balance[donor] -= moved
        balance[dst] += moved
    return quotas


def _place(source: np.ndarray, *, aligned: bool) -> ExpertPlacement | None:
    """Intersect each guest interval with source-major ranges of its logical expert."""
    ranks = len(source)
    totals = source.sum(axis=0)
    slack = _BLOCK if aligned and totals.sum() // ranks >= 3 * _BLOCK else 0
    quotas = _match(totals, slack=slack, fill=aligned)
    if quotas is None:
        quotas = _match(totals, slack=0, fill=True)

    # Include the home rank in destination order. Only interior boundaries
    # round down: the final interval always receives the unaligned tail.
    ends = quotas.cumsum(axis=1)
    np.fill_diagonal(quotas, 0)
    expert, dst = np.nonzero(quotas)
    hi = ends[expert, dst]
    lo = hi - quotas[expert, dst]
    if slack:
        lo = lo // _BLOCK * _BLOCK
        hi = np.where(hi < totals[expert], hi // _BLOCK * _BLOCK, hi)
    active = hi > lo
    if not active.any():
        return None
    expert, dst, lo, hi = (v[active] for v in (expert, dst, lo, hi))

    count = source[:, expert]
    stop = count.cumsum(axis=0)
    borrowed = np.maximum(0, np.minimum(stop, hi) - np.maximum(stop - count, lo))
    guests = np.full(ranks, -1, dtype=np.int64)
    guests[dst] = expert
    dispatch = np.zeros((ranks, 2 * ranks), dtype=np.int64)
    dispatch[:, ::2] = source
    dispatch[:, 2 * dst + 1] = borrowed
    # One hot expert may serve several receivers.
    np.subtract.at(dispatch.T, 2 * expert, borrowed.T)
    return ExpertPlacement(tuple((int(e),) for e in guests), dispatch.tolist())


@dataclass(frozen=True)
class BF16MoonEPPlanner(BasePlanner):
    """Host policy for one home expert and at most one guest per EP rank.

    With align_to_64, use MoonEP's block tolerance and ordered boundaries.
    Fall back to exact balancing when no guest survives. With alignment
    disabled, minimize transfers before trying a full-deficit assignment.
    This policy requires all-to-all reachability within the EP group.
    """

    align_to_64: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.align_to_64, bool):
            raise TypeError("align_to_64 must be a bool")

    def configuration_key(self) -> str:
        return f"align_to_64={self.align_to_64}"

    def plan(self, request: PlacementRequest) -> ExpertPlacement | None:
        source = np.asarray(request.counts_by_source)
        ranks = len(request.counts_by_source)
        if not ranks or source.shape != (ranks, ranks):
            raise ValueError("BF16MoonEPPlanner requires one home expert per EP rank")
        if (source.dtype.kind not in "iu" or source.min() < 0 or source.max() > 2**31 - 1
                or source.sum(dtype=np.int64) > 2**31 - 1):
            raise ValueError("BF16MoonEPPlanner requires non-negative INT32 routing counts and total")
        source = source.astype(np.int64, copy=False)
        if self.align_to_64:
            placement = _place(source, aligned=True)
            if placement is not None:
                return placement
        return _place(source, aligned=False)

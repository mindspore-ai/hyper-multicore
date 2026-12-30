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
"""Plan one expert placement over validated EP counts."""
from __future__ import annotations

from dataclasses import dataclass, fields
from sys import float_info

import numpy as np

from .api import BasePlanner, ExpertPlacement, PlacementRequest
from .plan import ExpertExecutionPlan, ExpertReplicaConfig
from .receive import ReplicaCost, bf16_cost, receive_limit, receive_percent, select_replica_plan


@dataclass(frozen=True, kw_only=True, init=False)  # pylint: disable=unexpected-keyword-arg
class _HotReplicaSettings:
    """Keep field defaults separate from the read-only planner properties for dataclasses.replace."""

    replica_slots_per_rank: int | None = None
    cross_node_cost: float | None = None
    preserve_token_order: bool = False


@dataclass(frozen=True, init=False)
class HotReplicaPlanner(BasePlanner, _HotReplicaSettings):
    """Select guest slots and the source order within each physical slot."""

    def __init__(
        self, *, replica_slots_per_rank: int | None = None,
        cross_node_cost: float | None = None,
        preserve_token_order: bool = False,
    ) -> None:
        """Set placement limits and optionally preserve source order within each MXFP8 slot."""
        # Placement settings use exact Python scalar types in their collective configuration key.
        # pylint: disable=unidiomatic-typecheck
        if replica_slots_per_rank is not None and (
            type(replica_slots_per_rank) is not int or replica_slots_per_rank <= 0
        ):
            raise ValueError("replica_slots_per_rank must be a positive integer")
        if cross_node_cost is not None:
            if type(cross_node_cost) not in (int, float) or not 0 < cross_node_cost <= float_info.max:
                raise ValueError("cross_node_cost must be a finite positive multiplier")
            cross_node_cost = float(cross_node_cost)
        if type(preserve_token_order) is not bool:
            raise TypeError("preserve_token_order must be a bool")
        # pylint: enable=unidiomatic-typecheck
        object.__setattr__(self, "_preserve_token_order", preserve_token_order)
        object.__setattr__(self, "_replica_slots_per_rank", replica_slots_per_rank)
        object.__setattr__(self, "_cross_node_cost", cross_node_cost)

    @property
    def replica_slots_per_rank(self) -> int | None:
        """Return the optional cap on active guest experts on each rank."""
        return self._replica_slots_per_rank

    @property
    def cross_node_cost(self) -> float | None:
        """Return the optional cross-node replica transfer multiplier."""
        return self._cross_node_cost

    @property
    def preserve_token_order(self) -> bool:
        """Keep each MXFP8 slot in source rank order, including across transfer waves."""
        return self._preserve_token_order

    def __setstate__(self, state):
        """Restore both planner field spellings and any subclass attributes or slots."""
        attributes, slots = state if isinstance(state, tuple) else (state, {})
        extra = dict(attributes or {})
        settings = {}
        for field in fields(HotReplicaPlanner):
            prior = extra.pop("_" + field.name, field.default)
            settings[field.name] = extra.pop(field.name, prior)
        HotReplicaPlanner.__init__(self, **settings)
        for values in (extra, slots or {}):
            for name, value in values.items():
                object.__setattr__(self, name, value)

    def configuration_key(self) -> str:
        """Include the explicit limits in the configuration agreed by EP ranks."""
        settings = []
        if self.replica_slots_per_rank is not None:
            settings.append(f"replica_slots_per_rank={self.replica_slots_per_rank}")
        if self.cross_node_cost not in (None, 1.0):
            settings.append(f"cross_node_cost={self.cross_node_cost}")
        if self.preserve_token_order:
            settings.append("preserve_token_order=True")
        return ",".join(settings)

    def _resource_options(self, num_experts: int, ep_size: int) -> dict[str, int | None]:
        """Freeze the effective configuration used by MegaMoE resource sharing."""
        slots = self.replica_slots_per_rank
        # The common specification validates expert counts and group divisibility.
        # pylint: disable-next=unidiomatic-typecheck
        if slots is not None and type(num_experts) is int and num_experts % ep_size == 0:
            replica_slot_budget(num_experts // ep_size, slots)
        return {"replica_slots_per_rank": slots}

    def _search(
        self, counts: np.ndarray, config: ExpertReplicaConfig, nodes: tuple[int, ...],
        prices: ReplicaCost, limit: int | None,
    ) -> ExpertExecutionPlan | None:
        """Search one admitted route with this planner's topology and cost policy."""
        return select_replica_plan(counts, config, nodes=nodes, prices=prices, limit=limit,
                                   cross_node_cost=self.cross_node_cost)

    @staticmethod
    def _policy(hidden_size, intermediate_size, cube_cores, training, transport_engine, peak, total, ranks, percent):
        """Use one cost, capacity and home-admission rule for both planner callers."""
        prices = bf16_cost(
            hidden_size, intermediate_size, cube_cores, training, transport_engine=transport_engine,
            search_single_slot=percent is None,
        )
        limit = receive_limit(percent, total, ranks)
        return prices, limit, prices.keep_home(peak, total, ranks, limit=limit)

    def plan(self, request: PlacementRequest) -> ExpertPlacement | None:
        """Return host quotas if saved work repays movement."""
        plan = self._execution_plan(request)
        return None if plan is None else as_placement(plan)

    def _execution_plan(self, request: PlacementRequest) -> ExpertExecutionPlan | None:
        """Keep the native quota table available to the built-in executor before API conversion."""
        counts = np.asarray(request.counts_by_source)
        if counts.ndim != 2 or counts.size == 0:
            raise ValueError("HotReplica counts must describe an ordered EP topology")
        ranks, experts = counts.shape
        if not 0 <= request.rank < ranks or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError("HotReplica requires integer counts and a valid EP rank")
        if experts % ranks:
            raise ValueError("num_experts must be divisible by ep_size")
        if counts.min() < 0 or counts.max() > 2**31 - 1 or counts.sum(dtype=np.int64) > 2**31 - 1:
            raise ValueError("HotReplica counts must be nonnegative and within the INT32 planner limit")
        home = experts // ranks
        budget = replica_slot_budget(home, self.replica_slots_per_rank)
        config = ExpertReplicaConfig(experts, ranks, budget)
        totals = counts.sum(axis=0, dtype=np.int64)
        peak = int(totals.reshape(ranks, home).sum(axis=1, dtype=np.int64).max())
        total = int(totals.sum(dtype=np.int64))
        prices, limit, keep_home = self._policy(
            request.hidden_size, request.intermediate_size, request.cube_cores, request.training,
            request.transport_engine, peak, total, ranks, receive_percent(request.device_route_receive_factor),
        )
        if keep_home:
            return None
        return self._search(counts, config, request.rank_nodes, prices, limit)


def replica_slot_budget(home: int, requested: int | None) -> int:
    """Return the effective slot cap and reject out-of-range explicit requests."""
    if requested is not None and requested > home:
        raise ValueError(f"Requested {requested} guest slots, but at most {home} are supported per rank")
    return home if requested is None else requested


def as_placement(plan: ExpertExecutionPlan) -> ExpertPlacement:
    """Expose compact quotas without generating per-token device metadata."""
    config = plan.config
    stop = config.home_experts + plan.compact_borrowed_width
    stride = config.slots_per_rank
    copies = tuple(row[config.home_experts:stop] for row in plan.slot_to_logical)
    dispatch = tuple(
        tuple(count for offset in range(0, len(row), stride) for count in row[offset:offset + stop])
        for row in plan.dispatch_counts
    )
    return ExpertPlacement(copies, dispatch)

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


@dataclass(frozen=True, kw_only=True)  # pylint: disable=unexpected-keyword-arg
class HotReplicaPlanner:
    """Select guest slots and the source order within each physical slot.

    Omitting replica_slots_per_rank derives a budget from the receive factor.
    """

    replica_slots_per_rank: int | None = None
    preserve_token_order: bool = False

    def __post_init__(self) -> None:
        # Placement settings use exact Python scalar types in their collective configuration key.
        # pylint: disable=unidiomatic-typecheck
        slots = self.replica_slots_per_rank
        if slots is not None and (type(slots) is not int or slots <= 0):
            raise ValueError("replica_slots_per_rank must be a positive integer")
        if type(self.preserve_token_order) is not bool:
            raise TypeError("preserve_token_order must be a bool")
        # pylint: enable=unidiomatic-typecheck

    def __reduce_ex__(self, protocol):
        """Keep legacy setting names in serialized configurations."""
        factory, args, state, *tail = super().__reduce_ex__(protocol)
        attributes, slots = state if isinstance(state, tuple) else (state, None)
        aliases = {item.name: "_" + item.name for item in fields(HotReplicaPlanner)}
        legacy = {aliases.get(key, key): value for key, value in attributes.items()}
        return factory, args, (legacy, slots) if slots else legacy, *tail

    def __setstate__(self, state):
        """Restore experimental configurations including subclass slots."""
        attributes, slots = state if isinstance(state, tuple) else (state, {})
        names = {"_" + item.name: item.name for item in fields(HotReplicaPlanner)}
        for key, value in attributes.items():
            if key in ("cross_node_cost", "_cross_node_cost"):
                if value not in (None, 1.0):
                    raise ValueError("Device HotReplica does not support cross_node_cost")
                continue
            object.__setattr__(self, names.get(key, key), value)
        for key, value in slots.items():
            object.__setattr__(self, key, value)
        self.__post_init__()

    def configuration_key(self) -> str:
        """Include the explicit limits in the configuration agreed by EP ranks."""
        settings = []
        if self.replica_slots_per_rank is not None:
            settings.append(f"replica_slots_per_rank={self.replica_slots_per_rank}")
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


def replica_slot_budget(home: int, requested: int | None) -> int:
    """Return the effective slot cap and reject out-of-range explicit requests."""
    if requested is not None and requested > home:
        raise ValueError(f"Requested {requested} guest slots, but at most {home} are supported per rank")
    return home if requested is None else requested

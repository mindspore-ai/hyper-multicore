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
"""Resolve replica policy and capacity before creating shared execution resources."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..capacity import _capacity_factor
from ..spec import MegaMoeSpec, _COMMUNICATION_SPLIT
from .planner.api import BasePlanner
from .planner.hot_replica import HotReplicaPlanner
from .planner.moonep import MoonEPPlanner, moon_receive_rows
from .planner.receive import receive_limit, receive_percent

if TYPE_CHECKING:
    from hyper_multicore.experimental import MegaMoeTuningOptions


def supports_indexed_replica(
    tuning: MegaMoeTuningOptions, *, stable: bool, preset: str | None, wave: bool, reduction: str | None,
) -> bool:
    """Separate the transfer dtype from route indexing and preserve legacy defaults."""
    if type(tuning.expert_placement) not in (HotReplicaPlanner, MoonEPPlanner):
        return False
    if "mxfp8" in (tuning.forward_dispatch_dtype, tuning.backward_dispatch_dtype) or tuning.fuse_route_metadata:
        return True
    if wave or reduction == "expert_order_fp32":
        return True
    if stable:
        return preset is not None
    return (preset is not None and isinstance(tuning.expert_placement, HotReplicaPlanner)
            and tuning.route_mode == "bounded_device" and tuning.dispatch_mode in (None, "push")
            and tuning.forward_dispatch_dtype is None)


def _placement_options(planner, replica_bank, precision, ep_size, num_experts):
    """Resolve the placement contract used for resource compatibility and EP agreement."""
    options = {
        "hot_replica": planner is not None,
        "planner_key": None,
        "replica_bank": replica_bank,
        "replica_slots_per_rank": None,
        "cross_node_cost": None,
        "receive_percent": None,
    }
    if planner is None:
        return options
    if precision == "mxfp8":
        if type(planner) not in (HotReplicaPlanner, MoonEPPlanner):
            raise ValueError("MXFP8 HotReplica requires the built-in planner or MoonEPPlanner")
    elif precision != "bf16":
        raise ValueError("HotReplica requires BF16 or MXFP8 precision")
    if ep_size <= 1:
        raise ValueError("HotReplica requires an explicit EP group with more than one rank")
    if isinstance(planner, HotReplicaPlanner):
        options.update(planner._resource_options(num_experts, ep_size))  # pylint: disable=protected-access
    elif isinstance(planner, MoonEPPlanner):
        # Native virtual IDs use a fixed [home | guest] stride on every rank.
        # The wire checks twice the live mean independently of the workspace.
        # MoonEP peaks stay below that ceiling even when the input shrinks.
        options.update(replica_slots_per_rank=num_experts // ep_size, receive_percent=200)
    settings = planner.configuration_key()
    if not isinstance(settings, str):
        raise TypeError("Planner configuration_key() must return a string")
    options["planner_key"] = (type(planner).__module__, type(planner).__qualname__, settings)
    return options


def _use_device_planner(tuning, precision, device):
    """Keep legacy host plans for custom placement and exact BF16 without ordered bands."""
    planner = tuning.expert_placement
    if planner is None:
        return False
    if precision == "bf16" and tuning.route_mode == "bounded_device":
        if type(planner) not in (HotReplicaPlanner, MoonEPPlanner):
            raise ValueError("Bounded BF16 HotReplica requires HotReplicaPlanner or MoonEPPlanner")
    if device or precision == "mxfp8" or tuning.route_mode == "bounded_device":
        return True
    if isinstance(planner, MoonEPPlanner):
        return True
    return type(planner) is HotReplicaPlanner and planner.preserve_token_order  # pylint: disable=unidiomatic-typecheck


def resolve_replica_options(
    tuning: MegaMoeTuningOptions, precision: str, ep_size: int, num_experts: int, *, device: bool, indexed: bool,
) -> dict[str, Any]:
    """Resolve the planner and verify its EP placement."""
    planner = tuning.expert_placement
    if planner is not None and not isinstance(planner, (BasePlanner, MoonEPPlanner)):
        raise TypeError("expert_placement must be a BasePlanner or MoonEPPlanner or None")
    if tuning.replica_bank not in ("shared", "dedicated"):
        raise ValueError("replica_bank must be shared or dedicated")
    if tuning.replica_bank == "dedicated" and planner is None:
        raise ValueError("A dedicated replica bank requires expert_placement")
    placement_options = _placement_options(planner, tuning.replica_bank, precision, ep_size, num_experts)
    factor = tuning.device_route_receive_factor
    if planner is None:
        factor = _capacity_factor("device_route_receive_factor", factor, MegaMoeSpec.device_route_receive_factor)
    elif isinstance(planner, HotReplicaPlanner):
        placement_options["receive_percent"] = receive_percent(factor)
    elif factor is not None:
        if not isinstance(planner, MoonEPPlanner) or tuning.route_mode != "bounded_device":
            raise ValueError("device_route_receive_factor requires HotReplicaPlanner or bounded_device MoonEPPlanner")
        factor = _capacity_factor("device_route_receive_factor", factor)
    placement_options["device_route_receive_factor"] = factor
    placement_options["device_replica_planner"] = _use_device_planner(tuning, precision, device)
    placement_options["ordered_replica"] = isinstance(planner, MoonEPPlanner)
    placement_options["indexed_moonep"] = indexed and placement_options["ordered_replica"]
    return placement_options


def _minimum_replica_percent(home, slots):
    """Sufficient load envelope before K64 rounding, with slack for the final partial block."""
    # For a = slots * percent / 100, require a > slots + 1 and
    # 2 * sqrt(home * a) >= home + slots + 1. See the device placement design.
    area = home * slots
    return max(100 * (slots + 1) // slots + 1, (25 * (home + slots + 1)**2 + area - 1) // area)


def _resolve_hot_budget(spec, home):
    """Infer the device HotReplica slot count or live receive factor."""
    if spec["cross_node_cost"] is not None:
        raise ValueError("Device HotReplica does not support cross_node_cost")
    slots, percent = spec["replica_slots_per_rank"], spec["receive_percent"]
    if percent is None:
        percent = spec["receive_percent"] = 125 if slots is None else _minimum_replica_percent(home, slots)
    if slots is None:
        # Keep the full budget for tighter, best-effort requests.
        spec["replica_slots_per_rank"] = next(
            (n for n in range(1, home + 1) if _minimum_replica_percent(home, n) <= percent), home)
    if percent > 2**31 - 1:
        raise ValueError("HotReplica requires an INT32 receive percentage")
    spec["device_route_receive_factor"] = percent / 100


def resolve_replica_receive_bound(spec: dict[str, Any], planner: BasePlanner | MoonEPPlanner) -> None:
    """Keep placement policy separate from the bounded workspace reservation."""
    home = spec["num_experts"] // spec["ep_size"]
    if isinstance(planner, HotReplicaPlanner):
        _resolve_hot_budget(spec, home)
    tokens, top_k = spec["device_route_token_bound"], spec["top_k"]
    if tokens is None:
        return
    if (spec["local_num_tokens"] * max(spec["hidden_size"], top_k) > 2**31 - 1
            or tokens * top_k * spec["ep_size"] > 2**31 - 1):
        raise ValueError("device_route_token_bound exceeds the native INT32 route limit")
    if isinstance(planner, MoonEPPlanner):
        rows = moon_receive_rows(tokens * top_k, home, spec["device_route_receive_factor"])
    else:
        rows = receive_limit(spec["receive_percent"], tokens * top_k, 1)
    if not 0 < rows <= 2**31 - _COMMUNICATION_SPLIT:
        raise ValueError("Replica receive capacity must fit INT32 after tile alignment")
    spec["max_receive_rows"] = rows


def check_indexed_scratch(spec: dict[str, Any], explicit: bool | None) -> None:
    """Mirror the count worker's 48 KiB UB budget without reading invocation data."""
    def _align(n):
        return (n + 7) // 8 * 8

    peers, logical = spec["ep_size"], spec["num_experts"]
    copies = peers * spec["replica_slots_per_rank"]
    planes = 4 if spec.get("indexed_moonep") else 3
    decision = (_align(logical) + _align(peers * peers) + 6 * _align(peers) + _align(logical + 3) +
                _align(3 * peers) + planes * _align(copies))
    render = (_align(logical + 3) + _align(logical) + 2 * _align(peers) + 2 * _align(logical + copies + 3) +
              _align(5 * logical) + 8 * peers + _align(logical + copies))
    if 4 * max(decision, render, (peers + 1) * 16) > 48 * 1024:
        if explicit:
            raise ValueError("Indexed replica route exceeds the fused planner UB budget")
        spec["fuse_route_metadata"] = False

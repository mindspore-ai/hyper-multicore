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
"""Routing configuration shared by ordinary and replicated MegaMoE execution."""

from dataclasses import dataclass, replace
from typing import Literal, TYPE_CHECKING

from .capacity import _capacity_factor
from .hot_replica.planner.hot_replica import HotReplicaPlanner
from .hot_replica.planner.moonep import MoonEPPlanner

if TYPE_CHECKING:
    from hyper_multicore.experimental import MegaMoeTuningOptions


@dataclass(frozen=True, kw_only=True)  # pylint: disable=unexpected-keyword-arg
class MegaMoeRoutingOptions:
    """Choose a device planner, receive budget and transfer precision.

    A missing planner keeps ordinary expert ownership. With a planner, exact
    routing sizes the workspace from the current exchange. Set token_bound to
    the maximum input tokens on any rank for bounded routing. The bound counts
    tokens before Top-K expansion. receive_factor controls the HotReplica live
    load cap or the MoonEP bounded workspace reservation, respectively.

    Switching to token waves preserves the resolved transport and reduction
    order. An omitted transfer dtype inherits the execution preset. MXFP8
    transfers require indexed MXFP8 execution. BF16 execution always exchanges
    BF16 rows. input_replay_dtype applies when recomputing the permutation.
    Ascend950 replicas use FP32 weight-gradient partials. MoonEPPlanner
    requires apply_probs_before_fc2=True in MegaMoeNumericsOptions.
    """

    planner: HotReplicaPlanner | MoonEPPlanner | None = None
    token_bound: int | None = None
    receive_factor: float | None = None
    dispatch_mode: Literal["push", "pull"] | None = None
    forward_dispatch_dtype: Literal["bf16", "mxfp8"] | None = None
    backward_dispatch_dtype: Literal["bf16", "mxfp8"] | None = None
    input_replay_dtype: Literal["bf16", "mxfp8"] | None = None

    def __post_init__(self):
        if self.planner is not None and type(self.planner) not in (HotReplicaPlanner, MoonEPPlanner):
            raise TypeError("planner must be HotReplicaPlanner, MoonEPPlanner or None")
        if self.token_bound is not None and (type(self.token_bound) is not int  # pylint: disable=unidiomatic-typecheck
                                              or self.token_bound <= 0):
            raise ValueError("token_bound must be a positive integer")
        if self.dispatch_mode not in (None, "push", "pull"):
            raise ValueError("dispatch_mode must be push or pull")
        for name in ("forward_dispatch_dtype", "backward_dispatch_dtype", "input_replay_dtype"):
            if getattr(self, name) not in (None, "bf16", "mxfp8"):
                raise ValueError(f"{name} must be bf16 or mxfp8")
        if self.receive_factor is not None:
            object.__setattr__(self, "receive_factor", _capacity_factor("receive_factor", self.receive_factor))
            if self.token_bound is None and not isinstance(self.planner, HotReplicaPlanner):
                raise ValueError("receive_factor requires token_bound or HotReplicaPlanner")
        if isinstance(self.planner, HotReplicaPlanner) and self.planner.cross_node_cost not in (None, 1.0):
            raise ValueError("Device HotReplica does not support cross_node_cost")


def apply_routing_options(
    tuning: "MegaMoeTuningOptions", routing: MegaMoeRoutingOptions | None,
) -> "MegaMoeTuningOptions":
    """Normalize one source of route settings before resolving execution defaults."""
    if routing is None:
        return tuning
    if not isinstance(routing, MegaMoeRoutingOptions):
        raise TypeError("routing_options must be MegaMoeRoutingOptions or None")
    settings = {
        "expert_placement": routing.planner,
        "route_mode": "exact" if routing.token_bound is None else "bounded_device",
        "device_route_token_bound": routing.token_bound,
        "device_route_receive_factor": routing.receive_factor,
        "dispatch_mode": routing.dispatch_mode,
        "forward_dispatch_dtype": routing.forward_dispatch_dtype,
        "backward_dispatch_dtype": routing.backward_dispatch_dtype,
        "input_replay_dtype": routing.input_replay_dtype,
    }
    for name in settings:
        if getattr(tuning, name) != getattr(type(tuning), name):
            raise ValueError(f"routing_options conflicts with tuning_options.{name}")
    return replace(tuning, **settings)

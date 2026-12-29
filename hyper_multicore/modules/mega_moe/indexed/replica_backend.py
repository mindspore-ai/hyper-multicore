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
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from ..transport import replica_striping
from .autograd import execute_mxfp8_experts
from .backend import (_device_runtime, _MXFP8Plan, Resources as RoutedResources, prepare_shared_tilings,
                      prepare_shared_weights, prepare_weights)
from .recompute import build_input_recompute_runtime
from .replica_execution import MXFP8Execution
from .replica_graph import build_mxfp8_runtime
from .replica_input_pipeline import fuse_replica_input_replay

if TYPE_CHECKING:
    import torch
    from ..module import MegaMoeExperts
    from ..route import PreparedTopKRoute
    from .shared_expert import SharedMatmulTilings
    from .weights import MXFP8ForwardWeights


__all__ = ["Resources", "forward", "prepare_weights", "prepare_shared_weights", "prepare_shared_tilings"]


class Resources(RoutedResources):
    """Cache the FIFO plans for the physical home and guest slots."""

    def plan_for_capacity(
        self, capacity: int, device: torch.device, *, tokens: int | None = None,
        shared_tilings: SharedMatmulTilings | None = None, retain_backward: bool = True,
        route_experts: int | None = None, row_only_input: bool = False, packed_input: bool = False,
        guest_bands: bool = False, replay_route: bool = False,
    ) -> _MXFP8Plan:
        """Select capacity and format without caching placement contents."""
        if replay_route:
            raise ValueError("Joint route replay is unavailable on the MXFP8 replica backend")
        tokens = self.spec.local_num_tokens if tokens is None else tokens
        if tokens > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        shared_key = retain_backward if shared_tilings is None else shared_tilings.plan_key()
        key = tokens, capacity, route_experts, row_only_input, packed_input, guest_bands, shared_key
        if key not in self._plans:
            spec = replace(self.route_spec(route_experts), local_num_tokens=tokens, receive_capacity=capacity)
            stripe = replica_striping(spec)
            common = {"home_experts": self.spec.local_experts, "guest_bands": guest_bands, "stripe": stripe}
            forward_plan = build_mxfp8_runtime(spec, forward=True, row_only_input=row_only_input,
                                               packed_input=packed_input, shared_tilings=shared_tilings, **common)
            backward = None
            restore = spec.recompute.permute and not packed_input
            need_backward = retain_backward if shared_tilings is None else shared_tilings.backward is not None
            if need_backward:
                host = build_mxfp8_runtime(spec, forward=False, shared_tilings=shared_tilings, **common)
                if restore and spec.dispatch_mode == "push":
                    host = fuse_replica_input_replay(host, spec)
                backward = _device_runtime(host, device, spec)
            replay = None
            if restore and backward is not None and not backward.host.replica_replay:
                # Preserve the shared event layout, but replay only the routed input columns.
                columns = replace(spec, apply_probs_before_fc2=False, shared_single_axis=False)
                plain = build_mxfp8_runtime(columns, forward=True, include_shared=False, **common)
                replay = _device_runtime(build_input_recompute_runtime(columns, replica_forward=plain), device, columns)
            self._plans[key] = _MXFP8Plan(spec, _device_runtime(forward_plan, device, spec),
                                         backward, input_recompute=replay)
        self._plans.move_to_end(key)
        while len(self._plans) > 8:
            self._plans.popitem(last=False)
        return self._plans[key]


def forward(
    module: MegaMoeExperts, hidden_states: torch.Tensor, hidden_flat: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, weights: MXFP8ForwardWeights,
    resources: Resources, route: PreparedTopKRoute, *,
    shared_weights: MXFP8ForwardWeights | None = None,
    shared_tilings: SharedMatmulTilings | None = None,
    weight_grad_buffers: Callable | None = None,
    routed_up_offload: Callable | None = None,
) -> torch.Tensor:
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    execution = MXFP8Execution(resources, route.weight_binding, module.nograd_no_clone, shared_tilings)
    return execute_mxfp8_experts(
        hidden_states, route, topk_weights, weights, execution, shared_weights=shared_weights,
        weight_grad_buffers=weight_grad_buffers, direct_weight_grad=True, routed_up_offload=routed_up_offload,
    )

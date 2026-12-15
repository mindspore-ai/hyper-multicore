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
"""BF16 autograd launch and restoration over the common invocation lifecycle."""
from typing import Any, TYPE_CHECKING
import torch

from ...route import PreparedTopKRoute, restore_topk_output

from .autograd import execute_mega_moe_with_permutation, _execute_mega_moe_without_autograd

if TYPE_CHECKING:
    from .resources import BF16Resources


def forward(
    module: Any, hidden_states: torch.Tensor, hidden_flat: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor], resources: "BF16Resources",
    route: PreparedTopKRoute,
) -> torch.Tensor:
    """Launch BF16 experts over the route prepared by the frontend."""
    del module
    pull = resources.spec.dispatch_mode == "pull"
    before_fc2 = resources.spec.apply_probs_before_fc2
    binding = route.weight_binding
    plan_options = _plan_options(resources.spec, weights, binding)
    if route.forward_preparation is None or not plan_options.get("weight_gradients", True):
        plan = resources.plan_for_tokens(route.metadata.plan_tokens, hidden_flat.device, **plan_options)
    else:
        plan = route.forward_preparation[0]
    options = {} if binding is None else {"weight_binding": binding}
    if not torch.is_grad_enabled():
        output = _execute_mega_moe_without_autograd(
            topk_weights, *weights, route, plan, resources.workspace,
            workspace_claimed=pull, **options)
    else:
        integrated_unpermute = pull or before_fc2
        output = execute_mega_moe_with_permutation(
            hidden_flat, topk_ids, *weights, route, plan, resources.workspace,
            topk_weights=topk_weights if integrated_unpermute else None,
            workspace_claimed=pull, **options)
        if not integrated_unpermute:
            output = restore_topk_output(output, route.unpermute_mapping, topk_weights)
    if binding is not None:
        resources.placement.record_submission(binding.mode)
    return output.reshape_as(hidden_states)


def _plan_options(spec, weights, binding):
    """Build a full or input-only plan from the EP-agreed weight flags."""
    # Dynamic routing already checks both requires_grad bits across the EP group.
    frozen = spec.architecture == 2201 and spec.dynamic_tokens and not any(w.requires_grad for w in weights)
    plan_options = {} if binding is None else _replica_plan_options(
        binding, spec.num_experts, weight_gradients=not frozen)
    if frozen:
        plan_options["weight_gradients"] = False
    return plan_options


def _replica_plan_options(binding, num_experts, *, weight_gradients=True):
    """Match the plan to the execution slots and gradient return workers."""
    options = {"replica_pipeline": True, "reserve_merge_workers": weight_gradients}
    route_experts = binding.placement.counts_by_source.shape[1]
    if route_experts != num_experts:
        options["route_experts"] = route_experts
    return options

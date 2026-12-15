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

from ...hot_replica.checkpoint import ActivationReservation
from ...route import PreparedTopKRoute, restore_topk_output

from .autograd import _CheckpointedMegaMoeFunction, execute_mega_moe_with_permutation, _execute_mega_moe_without_autograd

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
    record = getattr(route, "checkpoint_record", None)
    if not torch.is_grad_enabled():
        save = None
        if _can_save_checkpoint(record, before_fc2, hidden_flat, plan.spec):
            save = _save_replay_activations(record, plan.spec, route, hidden_flat, topk_weights)
        output = _execute_mega_moe_without_autograd(
            topk_weights, *weights, route, plan, resources.workspace,
            workspace_claimed=pull, save_activation=save, **options)
    elif record is not None and record.allow_activation:
        resources.placement.statistics["skipped_recomputes"] += 1
        return _CheckpointedMegaMoeFunction.apply(
            hidden_flat, *weights, route.metadata, plan, resources.workspace,
            record.activation, topk_weights, binding,
        ).reshape_as(hidden_states)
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


def _can_save_checkpoint(record, before_fc2, hidden, spec):
    """Only the original full-activation BF16 layout is reusable across reentrant calls."""
    return (record is not None and before_fc2 and hidden.shape[0] and not spec.recompute.permute
            and not spec.recompute.activation)


def _save_replay_activations(record, spec, route, hidden: torch.Tensor, probs: torch.Tensor):
    """Reserve optional copies within the same per-device checkpoint budget."""
    rows, hidden_size = hidden.shape
    required = (
        (route.metadata.expert_capacity * (hidden_size + 3 * spec.intermediate_size) + 2 * rows * hidden_size)
        * hidden.element_size() + rows * spec.top_k * (4 + probs.element_size())
    )
    reservation = ActivationReservation.reserve(hidden, required, spec.ep_group)
    if reservation is None:
        return None

    def save(
        output: torch.Tensor, dispatch: torch.Tensor, up: torch.Tensor,
        activation: torch.Tensor, mapping: torch.Tensor,
    ) -> None:
        """Retain owned tensors beyond the forward workspace lease."""
        record.inputs = hidden.detach(), probs.detach()
        record.input_versions = hidden._version, probs._version  # pylint: disable=protected-access
        record.activation = output.detach().clone(), dispatch, up, activation, mapping, reservation

    return save

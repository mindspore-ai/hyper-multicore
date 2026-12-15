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
"""Joint execution of two BF16 expert banks with independent weights."""

from functools import partial

import torch

from hyper_multicore._loader import validate_native_compatibility
from hyper_multicore._native_manifest import select_shmem_backend
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions

from .backends.bf16.autograd import execute_mega_moe_with_permutation
from .hot_replica.bf16.bank import ReplicaExecutionMode
from .hot_replica.bf16.joint import _select_joint_placement
from .invocation import prepare_expert_invocation
from .module import MegaMoeExperts, _InvalidExpertWeights
from .numerics import MegaMoeNumericsOptions
from .route import restore_topk_output


_ExpertInput = tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]


class JointMegaMoeExperts(MegaMoeExperts):
    """Run equally shaped trainable and frozen experts with one EP route.

    The caller owns both parameter sets and the original executor. Only trainable
    experts can be replicated. Each output preserves its bank's input shape.
    """

    def __init__(self, executor: MegaMoeExperts) -> None:
        """Use the first bank's configuration and optional replica resources for A3 Push."""
        if executor.precision != "bf16" or isinstance(executor, JointMegaMoeExperts):
            raise ValueError("Joint execution requires an ordinary BF16 executor")
        if executor._planner is not None and executor._planner.__class__ is not HotReplicaPlanner:
            raise ValueError("Joint execution supports only the built-in HotReplicaPlanner")
        native = validate_native_compatibility()
        _, backend = select_shmem_backend(native["manifest"], 2201)
        if not backend.get("capabilities", {}).get("frozen_expert_bank", False):
            raise RuntimeError("The loaded HMC vendor has no A3 joint expert kernel")
        config = executor._resource_group.specification
        super().__init__(
            hidden_size=executor.hidden_size, intermediate_size=executor.intermediate_size,
            num_experts=2 * executor.num_experts, top_k=executor.top_k,
            ep_group=executor._ep_group, activation=executor.activation,
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=executor.apply_probs_before_fc2,
                partial_weight_grad_dtype=config["partial_weight_grad_dtype"]),
            tuning_options=MegaMoeTuningOptions(dispatch_mode="push", expert_placement=HotReplicaPlanner()),
        )
        self._trainable = executor
        self._home = executor.local_experts
        self._weight_shapes = {layout: tuple((self._home, *shape[1:]) for shape in shapes)
                               for layout, shapes in self._weight_shapes.items()}
        self._id_maps = {}

    def _infer_weight_layout(self, shape1, shape2):
        """Reject either bank in EIO before a second pair can replace the pending layout."""
        layout = super()._infer_weight_layout(shape1, shape2)
        if layout != "EOI":
            raise _InvalidExpertWeights("Joint experts require EOI weights for both banks")
        return layout

    def _bank_rows(self, hidden, ids, probs):
        """Flatten each bank independently so either one can have zero local rows."""
        if hidden.shape[-1] != self.hidden_size:
            raise ValueError("Incorrect hidden size for joint expert input")
        rows = hidden.reshape(-1, self.hidden_size)
        if ids.shape != probs.shape or ids.shape != (rows.shape[0], self.top_k):
            raise ValueError("Each bank requires a [tokens, top_k] route")
        if ids.device != hidden.device or probs.device != hidden.device:
            raise ValueError("Route tensors must be on the same device as their bank")
        return rows

    def _join_ids(self, left, right):
        """Interleave home experts by rank while keeping each bank's token order."""
        device = left.device
        if device not in self._id_maps:
            logical = torch.arange(self.num_experts // 2, dtype=torch.int32, device="cpu")
            first = logical + (logical // self._home) * self._home
            self._id_maps[device] = (first.to(device), (first + self._home).to(device))
        first, second = self._id_maps[device]
        return torch.cat((first.index_select(0, left.flatten()),
                          second.index_select(0, right.flatten()))).view(-1, self.top_k)

    def _joint_plan(self, resources, route, device):
        """Compile the current physical width while keeping owner gradients compact."""
        binding = route.weight_binding
        options = {"frozen_home_experts": self._home, "weight_gradients": route.weight_gradients_required}
        if binding is not None:
            options.update(route_experts=binding.route.counts_by_source.shape[1], replica_pipeline=True,
                           reserve_merge_workers=binding.owns_returns and route.weight_gradients_required)
            if binding.mode is ReplicaExecutionMode.FP32_BAND:
                options["weight_grad_dtype"] = torch.float32
        return resources.plan_for_tokens(route.metadata.plan_tokens, device, **options)

    # pylint: disable=arguments-differ,protected-access
    def forward(self, *, trainable: _ExpertInput, frozen: _ExpertInput) -> tuple[torch.Tensor, torch.Tensor]:
        """Pass each bank as (hidden_states, topk_ids, topk_weights, expert_weights)."""
        if is_tensor_dump_active():
            raise ValueError("Joint experts do not support tensor dumps")
        x1, ids1, probs1, weights = trainable
        x2, ids2, probs2, frozen_weights = frozen
        if x1.device != x2.device or x1.dtype != x2.dtype or probs1.dtype != probs2.dtype:
            raise ValueError("Joint experts require matching devices and dtypes")
        left = self._bank_rows(x1, ids1, probs1)
        right = self._bank_rows(x2, ids2, probs2)
        ids = self._join_ids(ids1, ids2)
        probs = torch.cat((probs1, probs2))
        hidden, error, _ = self._prepare_forward_inputs(torch.cat((left, right)), ids, probs, weights)
        if not error:
            _, error, _ = self._prepare_forward_inputs(hidden, ids, probs, frozen_weights)
        error = error or any(weight.requires_grad for weight in frozen_weights)
        resources = self._get_execution_resources(hidden)
        spec = resources.spec
        if spec.architecture != 2201 or spec.expert_weight_layout != "EOI" or spec.transport_engine != "mte":
            raise ValueError("Joint experts require A3 BF16 EOI weights and MTE")
        executor = self._trainable
        original = None
        if executor._planner is not None:
            _, invalid, _ = executor._prepare_forward_inputs(left, ids1, probs1, weights)
            error |= invalid
            original = executor._get_execution_resources(hidden)
        selector = partial(_select_joint_placement, resources, original, executor._planner)
        with prepare_expert_invocation(
            hidden, ids, probs, None, weights, resources, weight_error=error,
            select_placement=selector,
        ) as route:
            binding = route.weight_binding
            plan = self._joint_plan(resources, route, hidden.device)
            output = execute_mega_moe_with_permutation(
                hidden, ids, *weights, route, plan, resources.workspace,
                topk_weights=probs if spec.apply_probs_before_fc2 else None,
                weight_binding=binding, frozen_weights=frozen_weights,
            )
            if not spec.apply_probs_before_fc2:
                output = restore_topk_output(output, route.unpermute_mapping, probs)
        if binding is not None:
            original.placement.record_submission(binding.mode)
        split = left.shape[0]
        return output[:split].reshape_as(x1), output[split:].reshape_as(x2)

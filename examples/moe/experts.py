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

"""Ordinary EP experts and MegaMoe replacement under the same routed-expert interface."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from torch import nn

from examples._layers import SwiGLUMLP
from examples._native import GroupedExperts
from hyper_multicore import MegaMoeExperts

if TYPE_CHECKING:
    from examples.moe.model import MoeTransformerConfig


class ModelExperts(nn.Module):
    """Own packed expert parameters and delegate execution to MegaMoe."""

    def __init__(self, config: MoeTransformerConfig, ep_group: Any | None) -> None:
        """Initialize local expert parameters outside the executor."""
        super().__init__()
        self.executor = MegaMoeExperts(
            hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
            num_experts=config.num_experts, top_k=config.top_k, ep_group=ep_group,
        )
        local = self.executor.local_experts
        self.gate_up_weight = nn.Parameter(torch.empty(local, config.hidden_size, config.intermediate_size * 2))
        self.down_weight = nn.Parameter(torch.empty(local, config.intermediate_size, config.hidden_size))
        for expert in range(local):
            nn.init.xavier_uniform_(self.gate_up_weight[expert])
            nn.init.xavier_uniform_(self.down_weight[expert])

    def forward(self, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                *, tokens_per_expert: torch.Tensor | None = None) -> torch.Tensor:
        """Pass the current model-owned parameters into the executor."""
        return self.executor(hidden_states, topk_ids, topk_weights,
                             expert_weights=(self.gate_up_weight, self.down_weight),
                             tokens_per_expert=tokens_per_expert)

    def close(self) -> None:
        """Release the executor after its outstanding backwards complete."""
        self.executor.close()


class NativeExperts(torch.nn.Module):
    """Expose standard EP routed experts through the MoE Transformer expert interface."""

    def __init__(
        self,
        config: MoeTransformerConfig,
        source: ModelExperts,
        ep_group: Any,
        device: torch.device,
    ) -> None:
        """Shard common experts and copy one local MegaMoe expert shard."""
        super().__init__()
        self.module = GroupedExperts(
            dim=config.hidden_size,
            hidden_dim=config.intermediate_size,
            num_experts=config.num_experts,
            use_grouped_mm=True,
        ).to(device=device, dtype=torch.bfloat16)
        self.module.shard_experts(ep_group)
        gate_weight, up_weight = source.gate_up_weight.split(
            config.intermediate_size,
            dim=-1,
        )
        with torch.no_grad():
            self.module.w1.copy_(gate_weight.transpose(1, 2))
            self.module.w3.copy_(up_weight.transpose(1, 2))
            self.module.w2.copy_(
                source.down_weight.transpose(1, 2)
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        tokens_per_expert: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the common routed-expert implementation.

        Args:
            hidden_states: Routed-expert input activations.
            topk_ids: Selected expert identifiers.
            topk_weights: Routing weights for selected experts.
            tokens_per_expert: Optional token counts for each expert.
        """
        if tokens_per_expert is None:
            tokens_per_expert = torch.bincount(
                topk_ids.reshape(-1).to(torch.int64), minlength=self.module.num_experts,
            )
        routed_input, mapping = torch_npu.npu_moe_token_permute(
            hidden_states.reshape(-1, hidden_states.shape[-1]), topk_ids,
        )
        expert_output = self.module(routed_input, tokens_per_expert)
        output = torch_npu.npu_moe_token_unpermute(
            expert_output, mapping, probs=topk_weights.float().contiguous(),
        )
        return output.reshape(hidden_states.shape)

    @staticmethod
    def close() -> None:
        """Match the managed expert lifecycle without owning SHMEM."""


class MoeTransformerBlock(nn.Module):
    """One sqrt-softplus router, routed-expert, and shared-expert block."""

    def __init__(
        self,
        config: MoeTransformerConfig,
        ep_group: Any | None,
        mega_kernels: tuple[str, ...],
    ) -> None:
        """Initialize the router, routed experts, and shared expert."""
        super().__init__()
        self.config = config
        # NativeExperts also serves as the reference for a standalone expert wheel.

        self.gate = import_module("examples.moe.gate").Gate(
            hidden_size=config.hidden_size, num_experts=config.num_experts, top_k=config.top_k,
            routed_scaling_factor=config.routed_scaling_factor, use_mega_gate="gate" in mega_kernels,
        )
        self.experts = ModelExperts(config, ep_group)
        shared_source = nn.Module()
        shared_source.gate_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        shared_source.up_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        shared_source.down_proj = nn.Linear(config.shared_expert_intermediate_size, config.hidden_size, bias=False)
        self.shared_expert = SwiGLUMLP(module=shared_source)

    def use_native_experts(self, ep_group: Any, device: torch.device) -> None:
        """Replace MegaMoe with equal-weight ordinary EP experts before building the optimizer.

        Args:
            ep_group: Process group defining the original expert ownership.
            device: Execution device used for the parameters and workspace.
        """
        source = self.experts
        native = NativeExperts(self.config, source, ep_group, device)
        source.close()
        self.experts = native

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run learned routed experts and the always-active shared expert.

        Args:
            hidden_states: Input activations preserving the batch, sequence and hidden dimensions.
        """
        _, topk_weights, topk_ids = self.gate(hidden_states)
        routed_output = self.experts(hidden_states, topk_ids=topk_ids, topk_weights=topk_weights)
        return routed_output + self.shared_expert(hidden_states)

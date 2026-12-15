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
"""BF16 plan selection over the shared MoE resource owner."""
from dataclasses import replace
from typing import Any
import torch
from ...resources import _MegaMoeExecutionResources
from .plan import build_mega_moe_plan

def _bank_plan_key(key, frozen_home_experts):
    """Do not share physical addressing plans with ordinary single-bank calls."""
    return (key, "frozen_bank", frozen_home_experts) if frozen_home_experts else key


class BF16Resources(_MegaMoeExecutionResources):
    """Own and reuse the BF16 execution plans for one workspace."""
    def _initial_plan(self, tensor: torch.Tensor) -> Any:
        """Precision implementations supply plans while sharing the resource lifecycle."""
        dtype = torch.float32 if self.spec.partial_weight_grad_dtype == "float32" else None
        options = {} if dtype is None else {"weight_grad_dtype": dtype}
        return build_mega_moe_plan(self.spec, tensor.device, **options) if not self.spec.dynamic_tokens else None

    def prepare_forward(self, tokens: int, capacity: int, rows: torch.Tensor) -> Any:
        """Reuse the immutable plan and allocate this invocation's own activations."""
        from .autograd import _prepare_forward_execution  # pylint: disable=import-outside-toplevel
        plan = self.plan_for_tokens(tokens, rows.device)
        return plan, _prepare_forward_execution(self.workspace, plan, rows, capacity)

    def plan_for_tokens(
        self, tokens: int, device: Any, *, weight_grad_dtype: torch.dtype | None = None,
        route_experts: int | None = None,
        replica_pipeline: bool = False, reserve_merge_workers: bool = False,
        weight_gradients: bool = True,
        frozen_home_experts: int = 0,
    ) -> Any:
        """Reuse one covering plan per geometric bucket within committed capacity.

        Args:
            tokens: EP group maximum input rows, already aligned to 128.
            device: Execution device used for the parameters and workspace.
            weight_grad_dtype: Optional FP32 native output for partial expert weight
                gradients. Autograd and the caller control the final gradient dtype.
            replica_pipeline: Build the split-weight replica GMM plan for ascend910_93.
            reserve_merge_workers: Reserve the even AIV workers on this owner rank.
            weight_gradients: Include both expert weight-gradient projections.
            frozen_home_experts: Number of read-only home slots following the trainable slots.

        Returns:
            Immutable plan covering the requested rows without enlarging storage.
        """
        if weight_grad_dtype is None and self.spec.partial_weight_grad_dtype == "float32":
            weight_grad_dtype = torch.float32
        if tokens > self._token_capacity:
            raise RuntimeError(f"MegaMoe schedule exceeds committed token capacity: "
                               f"requested={tokens}, capacity={self._token_capacity}")
        bucket = 1 << (max(128, tokens) - 1).bit_length()
        key = bucket if weight_grad_dtype is None else (bucket, weight_grad_dtype)
        if route_experts is not None:
            key = (key, route_experts)
        if replica_pipeline:
            key = (key, replica_pipeline, reserve_merge_workers)
        if not weight_gradients:
            key = (key, weight_gradients)
        key = _bank_plan_key(key, frozen_home_experts)
        plan = self._plans.get(key)
        if plan is None or plan.spec.plan_tokens < tokens:
            spec = self._route_spec(route_experts)
            schedule_tokens = min(bucket, self._token_capacity)
            options = {} if weight_grad_dtype is None else {"weight_grad_dtype": weight_grad_dtype}
            if not weight_gradients:
                options["weight_gradients"] = False
            if frozen_home_experts:
                options["frozen_home_experts"] = frozen_home_experts
            if replica_pipeline:
                if spec.batch_experts:
                    spec = replace(spec, batch_experts=False)
                options.update(replica_pipeline=True, reserve_merge_workers=reserve_merge_workers)
            plan = build_mega_moe_plan(replace(spec, schedule_tokens=schedule_tokens), device, **options)
            # INT32 route bounds allow at most 25 buckets starting at 128 rows.
            # A growing partial bucket replaces its plan; backward keeps the old object.
            self._plans[key] = plan
        return plan

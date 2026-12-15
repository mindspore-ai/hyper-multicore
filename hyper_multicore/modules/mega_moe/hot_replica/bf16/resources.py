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
"""Internal placement and weight binding for the existing BF16 execution backend."""

from __future__ import annotations

from typing import Any

import torch

from ..device_route import DevicePlacement
from ..placement import _LoweredPlacement
from ..pool import acquire_bank
from .native import load_bridge
from .bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from .pipeline import ReplicaPipeline


def _bf16_pool(parent, tensor, extent, dedicated):
    """Size and instantiate the same BF16 layout for heap planning and execution."""
    spec, manager = parent.spec, parent.heap_manager
    pool = SharedExpertPool(
        tensor, spec.ep_group, spec.local_experts, spec.intermediate_size,
        spec.num_cube_cores, spec.expert_weight_layout, root=manager, access=manager.access,
    )
    pool.bank_experts = extent
    pool.pipeline = ReplicaPipeline(pool, shared_layouts=not dedicated)
    return pool


class DeviceBF16Placement(DevicePlacement):
    """Use the shared device route and the platform BF16 gradient protocol."""

    @staticmethod
    def initial_bank_bytes(parent: Any, tensor: torch.Tensor, specification: dict[str, Any]) -> int:
        """Include the mandatory bank in the first adaptive heap reservation."""
        dedicated = specification.get("replica_bank") == "dedicated"
        return _bf16_pool(parent, tensor, _bank_extent(parent.spec), dedicated).allocation_bytes

    @property
    def bank_extent(self) -> int:
        """Match the size reserved before the first symmetric allocation."""
        return _bank_extent(self.parent.spec)

    def _ensure_pool(self, hidden, plan_tokens, cap):
        if self.pool is None:
            extent = self.bank_extent
            self.pool = acquire_bank(
                hidden, self, tokens=plan_tokens, received=cap,
                create=lambda: _bf16_pool(self.parent, hidden, extent, self.dedicated_bank),
                key_tail=(SharedExpertPool, extent), signature_tail=(extent,),
            )

    def bind_device(self, placement: _LoweredPlacement, bands: bool, moon: bool) -> ExpertWeightBinding:
        """The same role tensor drives both weight publication and gradient return."""
        if bands:
            raise ValueError("BF16 device placement requires contiguous physical expert rows")
        spec = self.parent.spec
        bf16 = spec.partial_weight_grad_dtype != "float32"
        copies, groups = placement.copies, placement.route_metadata.group_list
        home, slots = spec.local_experts, placement.borrowed_capacity
        if groups.numel() == 2 * home + slots:
            # A joint route interleaves trainable and frozen homes. The role kernel
            # consumes only trainable home offsets and infers home from the length.
            copies = copies - (copies.clamp_min(0) // (2 * home)) * home
            groups = groups[:home + slots]
        role = load_bridge().replica_role(copies, groups, spec.rank_id, bf16)
        mode = ReplicaExecutionMode.BF16_BAND if bf16 else ReplicaExecutionMode.FP32_BAND
        return ExpertWeightBinding(
            self.pool, placement, spec.expert_weight_layout, device_role=role, ordered_reduction=moon,
            mode=mode, full_projection=spec.architecture == 3510,
        )

    def record_submission(self, mode: ReplicaExecutionMode) -> None:
        """Count a submitted forward using the final execution protocol."""
        self.statistics["placements"] += 1
        mode_key = mode.value + "_bindings"
        self.statistics[mode_key] = self.statistics.get(mode_key, 0) + 1


def _bank_extent(spec):
    """Owners need one BF16 weight span and one partial dW span per projection."""
    return (3 if spec.partial_weight_grad_dtype == "float32" else 2) * spec.local_experts

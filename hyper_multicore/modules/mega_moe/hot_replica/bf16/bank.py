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
"""Managed HotReplica expert banks over HyperMulticore's private SHMEM heap.

The bank completion event includes native compute and gradient return. It is
independent of the native token workspace event, whose lease can end earlier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from ..pool import ReplicaPool
from ..placement import _LoweredPlacement


class SharedExpertPool(ReplicaPool):
    """Bind optional projection signals and mapped BF16 weight transfers to the shared lease."""

    pool_kind = "hot_replica_expert_bank"


class ReplicaExecutionMode(Enum):
    """The weight and dW protocol selected before an invocation launches."""

    FP32_BAND = "fp32_band"
    BF16_BAND = "bf16_band"


@dataclass
class ExpertWeightBinding:
    """Per-call ownership; the autograd function saves current owner parameters."""

    pool: SharedExpertPool
    placement: _LoweredPlacement
    layout: str
    device_role: torch.Tensor
    mode: ReplicaExecutionMode
    token: object = field(default_factory=object)
    gradient_storage: tuple = ()
    full_projection: bool = False
    ordered_reduction: bool = False

    def acquire(
        self, weights: tuple[torch.Tensor, ...], *, backward: bool = False, fresh_cast: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Lease reusable banks and publish this graph's saved owner weights."""
        self.pool.claim(self.layout)
        try:
            # Publication runs inside the consuming kernel. The bank completion
            # event therefore orders both the weights and their last reader.
            with self.pool.access():
                result = self.pool.pipeline.begin(weights, self, backward, fresh_cast=fresh_cast)
            stats = self.pool.statistics
            stats["fused_prefetches"] = stats.get("fused_prefetches", 0) + 1
            return result
        except BaseException:
            self.pool.pipeline.resident = None
            self.pool.release()
            raise

    def runtime(self, ordinary: torch.Tensor, gradients: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        """Select split weights and optional in-kernel dW for this launch."""
        return self.pool.pipeline.runtime(
            ordinary, self, gradients,
            bf16_partials=self.mode is ReplicaExecutionMode.BF16_BAND,
        )

    def record_gradient_return(self) -> None:
        """Count the fused return already submitted by the backward kernel."""
        stats = self.pool.statistics
        stats["fused_gradient_returns"] = stats.get("fused_gradient_returns", 0) + 1

    def release(self) -> None:
        """Record completion after both expert compute and peer gradient reads."""
        self.gradient_storage = ()
        self.pool.release()

    def track_graph(self, ctx: Any) -> None:
        """Prevent resource cleanup while a backward graph can still execute."""
        self.pool.track_graph(ctx)

    def release_graph(self, ctx: Any) -> None:
        """Release only completed, non-retained graphs."""
        self.pool.release_graph(ctx)

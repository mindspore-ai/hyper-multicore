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
"""Device-planned execution slots shared by both precision backends."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyper_multicore.modules.mega_moe.route import RouteMetadata


@dataclass(frozen=True)
class _LoweredPlacement:
    """Per-invocation route and weight-copy metadata owned by MegaMoE."""

    counts_by_source: torch.Tensor
    copies: torch.Tensor
    borrowed_capacity: int
    receive_capacity: int
    route_metadata: RouteMetadata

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
"""Publish owner weights and fill borrowed expert slots."""

from functools import lru_cache
from types import ModuleType

import torch

from .native import load_native_extension


@lru_cache(maxsize=1)
def load_bridge() -> ModuleType:
    """Load the selected Torch/PTA adapter's expert-transfer bridge."""
    return load_native_extension("_hot_replica_shared_bridge")


def prefetch_banks(
    weights: tuple[torch.Tensor, ...],
    banks: tuple[torch.Tensor, ...],
    copies: torch.Tensor,
    rank: int,
    blocks: int,
) -> None:
    """Publish home weights before peers fetch their selected borrowed records."""
    local = banks[0].shape[0] // 2
    extra = copies.shape[1]
    for weight, bank in zip(weights, banks):
        bank[:local].copy_(weight.reshape_as(bank[:local]))
    for i, bank in enumerate(banks):
        load_bridge().prefetch(
            bank, bank[local : local + extra], copies[rank], rank, copies.shape[0], blocks, i == 0, i + 1 == len(banks)
        )

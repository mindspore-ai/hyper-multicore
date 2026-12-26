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
"""Shared FX executor handles for per-layer graph replay."""
from itertools import count
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

import torch
from torch import Tensor

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts


_next_id = count()
_executors = WeakValueDictionary()


def register_executor(executor: "MegaMoeExperts") -> tuple[int, Tensor]:
    """Register an executor and return its ID and CPU tensor handle."""
    # A tensor input lets blocks share a compiled graph across different executors.
    executor_id = next(_next_id)
    _executors[executor_id] = executor
    return executor_id, torch.tensor(executor_id, dtype=torch.int64, device="cpu")


def resolve_executor(handle: Tensor) -> "MegaMoeExperts":
    """Resolve a concrete runtime handle outside tracing."""
    return _executors[handle.item()]


def executor_handle(executor: "MegaMoeExperts") -> Tensor:
    """Construct the CPU handle in the active fake tensor mode during make_fx."""
    # The handle belongs to the executor registered by this bridge.
    # pylint: disable=protected-access
    if torch.compiler.is_compiling():
        return executor._fx_handle
    return torch.scalar_tensor(executor._fx_id, dtype=torch.int64, device="cpu")

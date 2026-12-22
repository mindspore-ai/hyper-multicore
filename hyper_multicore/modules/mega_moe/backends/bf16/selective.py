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
"""Scope a BF16 activation replay to a single non-reentrant checkpoint."""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

import torch

_ACTIVE = ContextVar("mega_moe_activation_replay", default=None)


def current_replay() -> MergedOutput | None:
    """Return this context's active replay, never a module-global last output."""
    return _ACTIVE.get()


@dataclass
class MergedOutput:
    """One invocation's real expert + shared output, managed by the caller's swap policy."""

    output: torch.Tensor
    version: int
    consumed: bool = False

    @classmethod
    def record(cls, output: torch.Tensor) -> MergedOutput:
        """Retain an alias, not a copy or the forward autograd graph."""
        if not output.is_contiguous() or output.dtype != torch.bfloat16:
            raise ValueError("Merged expert output must be contiguous BF16")
        return cls(output.detach(), output._version)

    def replay(self, routed: Callable[[], torch.Tensor], shared: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Recreate the tensors saved for backward. Discard the routed return.

        Only for checkpoint replay. The caller must restore the original output
        storage and supply the same input, router decisions, weights and RNG.
        All EP ranks must use this mode for the same invocation.
        """
        if self.consumed or current_replay() is not None:
            raise RuntimeError("Nested or repeated MegaMoE activation replay")
        if self.output._version != self.version:
            raise RuntimeError("Merged expert output modified before replay")
        end = (self.output.storage_offset() + self.output.numel()) * self.output.element_size()
        if self.output.untyped_storage().nbytes() < end:
            raise RuntimeError("Merged expert output storage has not been restored")
        if not torch.is_grad_enabled():
            raise RuntimeError("Activation replay requires a grad-enabled non-reentrant checkpoint")
        token = _ACTIVE.set(self)
        try:
            routed()
        finally:
            _ACTIVE.reset(token)
        if not self.consumed:
            raise RuntimeError("Expected the native BF16 activation replay plan")
        shared()
        return self.output


def replay_output(rows: int, width: int, reference: torch.Tensor) -> torch.Tensor:
    """Supply a shape-only alias to the discarded expert return, never to a consumer."""
    rec = current_replay()
    if rec is None or rec.consumed:
        raise RuntimeError("No matching checkpoint for the current activation plan")
    if (rec.output.numel() != rows * width or rec.output.device != reference.device
            or rec.output.dtype != reference.dtype):
        raise ValueError("Merged expert checkpoint shape, device or dtype mismatch")
    rec.consumed = True
    return rec.output.view(rows, width)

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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import weakref

import torch

if TYPE_CHECKING:
    from ...hot_replica.planner.plan import ExpertExecutionPlan


@dataclass
class _Invocation:
    """Host-only metadata for one routed call. Never hold a module or its tensors."""

    owner: weakref.ReferenceType | None = None
    key: tuple | None = None
    plan: ExpertExecutionPlan | None = None


_ACTIVE = ContextVar("mega_moe_activation_replay", default=None)
_CAPTURE = ContextVar("mega_moe_activation_capture", default=None)


def bind_invocation(module: object) -> None:
    """Reject accidental reuse across modules and multiple routed calls."""
    capture = _CAPTURE.get()
    if capture is not None:
        if capture.owner is not None:
            raise RuntimeError("Expected a single BF16 MegaMoE invocation")
        capture.owner = weakref.ref(module)
    replay = current_replay()
    if replay is not None and replay.invocation is not None:
        owner = replay.invocation.owner
        if owner is None or owner() is not module:
            raise RuntimeError("BF16 replay must use the captured MegaMoE module")


def invocation_plan(key: tuple, build: Callable[[], ExpertExecutionPlan | None]) -> ExpertExecutionPlan | None:
    """Reuse a pure policy result only on an exact match inside the same checkpoint."""
    replay = current_replay()
    if replay is not None and replay.invocation is not None and replay.invocation.key == key:
        return replay.invocation.plan
    plan = build()
    capture = _CAPTURE.get()
    if capture is not None:
        capture.key, capture.plan = key, plan
    return plan


def current_replay() -> MergedOutput | None:
    """Return this context's active replay, never a module-global last output."""
    return _ACTIVE.get()


@dataclass
class MergedOutput:
    """One invocation's real expert + shared output, managed by the caller's swap policy."""

    output: torch.Tensor
    version: int
    consumed: bool = False
    invocation: _Invocation | None = field(default=None, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)

    @classmethod
    def capture(
        cls, routed: Callable[[], torch.Tensor], shared: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, MergedOutput]:
        """Run one expert pair and retain its sum plus any eligible host plan."""
        if _CAPTURE.get() is not None or current_replay() is not None:
            raise RuntimeError("Nested MegaMoE activation capture")
        invocation = _Invocation()
        token = _CAPTURE.set(invocation)
        try:
            expert = routed()
        finally:
            _CAPTURE.reset(token)
        if invocation.owner is None:
            raise RuntimeError("Expected one BF16 MegaMoE invocation during capture")
        merged = expert + shared()
        record = cls.record(merged)
        record.invocation = invocation
        return merged, record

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
        if self._started or self.consumed or current_replay() is not None or _CAPTURE.get() is not None:
            raise RuntimeError("Nested or repeated MegaMoE activation replay")
        if self.output._version != self.version:
            raise RuntimeError("Merged expert output modified before replay")
        end = (self.output.storage_offset() + self.output.numel()) * self.output.element_size()
        if self.output.untyped_storage().nbytes() < end:
            raise RuntimeError("Merged expert output storage has not been restored")
        if not torch.is_grad_enabled():
            raise RuntimeError("Activation replay requires a grad-enabled non-reentrant checkpoint")
        self._started = True
        token = _ACTIVE.set(self)
        try:
            routed()
        finally:
            _ACTIVE.reset(token)
            self.invocation = None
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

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
"""Checkpoint ownership and layout replay for a pair of BF16 expert banks."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from typing import Literal

import torch

from .backends.bf16.autograd import JOINT_REPLAY_SCOPE
from .route import _permute_and_count


class JointReplay:
    """Own one forward/recomputation pair for a bounded BF16 Joint executor.

    Use contexts() for a non-reentrant checkpoint with early stopping disabled.
    Pass this object to the matching joint calls. Router indices must alias
    their original unmodified storage. The caller must keep parameters fixed
    across the pair. Layout reuse retains no routed activations.
    """

    def __init__(self, *, reuse_indexed_layout: bool = False,
                 push_replay: Literal["baseline", "sort", "mapping"] = "baseline") -> None:
        """Select optional layout reuse independently of the model's checkpoint scheduler."""
        if push_replay not in ("baseline", "sort", "mapping"):
            raise ValueError("Unknown joint Push replay mode")
        self.reuse_indexed_layout = reuse_indexed_layout
        self.push_replay = push_replay
        self.replay = self.indexed = self.fused = self.separate_receive = self.push_claimed = False
        self._phase = "new"
        self._called = False
        self._executor = self._routers = self._ids = self._signature = self._layout = None

    def contexts(self) -> tuple[AbstractContextManager, AbstractContextManager]:
        """Return the two one-shot contexts in checkpoint order."""
        return self.phase(False), self.phase(True)

    @contextmanager
    def phase(self, replay: bool) -> Iterator[None]:
        """Require exactly one complete invocation in each phase."""
        if self._phase != ("ready" if replay else "new"):
            raise RuntimeError("Unexpected joint checkpoint phase")
        self._phase = "active"
        self.replay = replay
        self._called = False
        try:
            yield
            if not self._called:
                raise RuntimeError("Incomplete checkpointed joint execution")
            if not self.indexed or self.separate_receive:
                if len(getattr(self, "proof", (None,))) != (2 if replay else 0):
                    raise RuntimeError("Missing owned joint checkpoint tensors")
            self._phase = "finished" if replay else "ready"
        finally:
            if self._phase != "ready":
                self._phase = "finished"
                self._executor = self._routers = self._ids = self._signature = self._layout = None

    def _join_ids(self, executor, left, right, join):
        """Validate borrowed IDs before reusing a layout without a device read."""
        # PyTorch's version counter is the only read-free check for in-place ID mutations.
        # pylint: disable=protected-access
        if self._phase != "active" or self._called:
            raise RuntimeError("Joint replay requires one invocation in an active phase")
        if self.replay:
            if self._executor is not executor:
                raise RuntimeError("A different executor attempted joint replay")
            for current, (saved, version) in zip((left, right), self._routers):
                if (current.data_ptr() != saved.data_ptr() or current._version != version
                        or current.shape != saved.shape or current.stride() != saved.stride()
                        or current.dtype != saved.dtype or current.device != saved.device):
                    raise RuntimeError("Expected original ordered router indices for joint replay")
        else:
            if self._executor is not None:
                raise RuntimeError("Multiple invocations in one joint checkpoint")
            self._executor = executor
            self._routers = tuple((value.detach(), value._version) for value in (left, right))
            self._ids = join(left, right)
        return self._ids

    def _validate(self, resources, original, hidden, probs, weights):
        """Validate the stream, resource owner and gradient participation without retaining values."""
        spec = resources.spec
        if spec.route_mode != "bounded_device" or not torch.is_grad_enabled():
            raise RuntimeError("Expected bounded BF16 joint training")
        if not self.replay:
            self.indexed = spec.fuse_token_permute
            self.fused = spec.fuse_route_metadata
            self.separate_receive = spec.separate_replay_receive
            if self.indexed:
                if not spec.fuse_token_unpermute:
                    raise RuntimeError("Indexed joint replay requires fused token restoration")
                if self.reuse_indexed_layout and (not self.separate_receive or spec.dispatch_mode != "push"):
                    raise RuntimeError("Layout reuse requires separate indexed Push replay storage")
            elif spec.dispatch_mode != "push":
                raise RuntimeError("Joint replay requires BF16 Push")
        signature = (resources, original, torch.npu.current_stream(hidden.device), tuple(hidden.shape),
                     tuple(item.requires_grad for item in (hidden, probs, *weights)))
        if self.replay and self._signature != signature:
            raise RuntimeError("Changed joint invocation during recompute")
        self._signature = signature

    def _restore(self, hidden, ids, probs, resources, replay_push):
        """Consume a checkpoint-owned layout and refresh only its input values."""
        layout, self._layout = self._layout, None
        if self.indexed:
            return nullcontext(layout)
        if self.push_replay != "baseline":
            return replay_push(layout, hidden, ids, probs, resources, reuse_mapping=self.push_replay == "mapping")
        with torch.no_grad():
            resources.prepare_auto_workspace(layout.metadata.plan_tokens, layout.maximum_received_slots)
            resources.workspace.wait_for_reuse(stream=self._signature[2])
            (rows, inverse), _ = _permute_and_count(hidden, ids, resources.spec)
        return nullcontext(replace(layout, routed_tokens=rows, unpermute_mapping=inverse, push_claimed=False))

    def _save(self, route):
        if route.forward_preparation is not None:
            raise RuntimeError("Cannot retain transient forward preparation in a joint checkpoint")
        if not self.indexed:
            self._layout = replace(route, routed_tokens=None, push_claimed=False)
        elif self.reuse_indexed_layout:
            if route.routed_tokens is not None or route.dispatch_records is None:
                raise RuntimeError("Missing independent joint dispatch records")
            binding = replace(route.weight_binding, planner_inputs=())
            self._layout = replace(route, weight_binding=binding, route_operands=(), route_mask=0)

    def _accept_route(self, route, reuse):
        """Ensure dispatch came from the selected planner, with no alternate route."""
        if route.weight_binding is None or not route.weight_binding.placement.copies.is_npu:
            raise RuntimeError("Expected device placement for joint replay")
        if self.indexed and (not route.indexed_dispatch
                             or bool(route.route_operands) != (self.fused and not reuse)):
            raise RuntimeError("Unexpected indexed joint dispatch provider")
        if not self.replay:
            self._save(route)
        self.push_claimed = route.push_claimed

    @contextmanager
    def _route(self, prepare, replay_push, hidden, ids, probs, weights, resources, original, *, overlap, wait):
        """Run ready work once, before the weight fence, also on layout replay."""
        self._validate(resources, original, hidden, probs, weights)
        reuse = self.replay and (not self.indexed or self.reuse_indexed_layout)
        if overlap is not None and (reuse or self.fused):
            overlap()
            overlap = None
        provider = (self._restore(hidden, ids, probs, resources, replay_push)
                    if reuse else prepare(overlap=overlap))
        with provider as route:
            self._accept_route(route, reuse)
            if wait is not None:
                wait()
            # Keep callbacks and independent experts outside the classic autograd ticket.
            token = None if self.indexed else JOINT_REPLAY_SCOPE.set(self)
            try:
                yield route
                self._called = True
            finally:
                if token is not None:
                    JOINT_REPLAY_SCOPE.reset(token)

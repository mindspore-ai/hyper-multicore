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
"""CPU checks for joint expert routing and execution."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import JointMegaMoeExperts
from hyper_multicore.modules.mega_moe import joint, module
from hyper_multicore.modules.mega_moe.route import (
    _FROZEN_BANK_MASK, _INVALID_CALLBACK_MASK, _INVALID_ROUTE_INPUT_MASK, _validate_route_flags,
)


def test_frozen_bank_and_invalid_callback_have_distinct_votes():
    """A frozen bank is a valid participation bit and cannot mask a callback failure."""
    frozen = _FROZEN_BANK_MASK
    assert frozen == 1 << 21 and not frozen & _INVALID_ROUTE_INPUT_MASK
    _validate_route_flags([[0, 1, frozen], [0, 2, frozen]])
    with pytest.raises(ValueError, match="framework callback"):
        _validate_route_flags([[0, 1, frozen], [0, 2, frozen | _INVALID_CALLBACK_MASK]])


@pytest.fixture(name="executor")
def _executor(monkeypatch):
    """Avoid loading a device runtime in CPU tests."""
    monkeypatch.setattr(module, "_resolve_ep_size", lambda group: 2)
    monkeypatch.setattr(joint, "validate_native_compatibility", lambda: {"manifest": {}})
    monkeypatch.setattr(joint, "select_shmem_backend",
                        lambda *_: ("arch22", {"capabilities": {"frozen_expert_bank": True}}))
    base = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=1)
    combined = JointMegaMoeExperts(base)
    try:
        yield combined
    finally:
        combined.close()
        base.close()


def _bank(rows):
    """Build a bank with two home experts."""
    ids = torch.tensor(rows, dtype=torch.int32).view(-1, 1)
    weights = (torch.randn(2, 128, 128, dtype=torch.bfloat16), torch.randn(2, 128, 64, dtype=torch.bfloat16))
    return torch.randn(len(rows), 128, dtype=torch.bfloat16), ids, torch.ones_like(ids, dtype=torch.float32), weights


@pytest.mark.parametrize("left,right,expected", [([0, 3], [1], [0, 5, 3]), ([], [3], [7]), ([1], [], [1])])
def test_joint_forward(monkeypatch, executor, left, right, expected):
    """Check rank interleaving and independent weights in a single launch."""
    first, second = _bank(left), _bank(right)
    spec = SimpleNamespace(architecture=2201, dynamic_tokens=True, device_replica_planner=False,
                           expert_weight_layout="EOI",
                           transport_engine="mte", apply_probs_before_fc2=True)
    resources = SimpleNamespace(spec=spec, plan_for_tokens=Mock(), workspace=Mock())
    prepared = SimpleNamespace(weight_binding=None, metadata=SimpleNamespace(plan_tokens=128))
    events = []

    def _prepare(hidden, ids, probs, counts, weights, context, **kwargs):
        del hidden, probs, counts, context
        assert not kwargs["weight_error"]
        assert ids.flatten().tolist() == expected and weights is first[3]
        events.append("route")
        return nullcontext(prepared)

    def _launch(hidden, *args, **kwargs):
        del args
        assert kwargs["frozen_weights"] is second[3]
        events.append("launch")
        return hidden

    monkeypatch.setattr(MegaMoeExperts, "_validate_tensors", lambda *args: args[-1])
    monkeypatch.setattr(MegaMoeExperts, "_get_execution_resources", lambda *_: resources)
    monkeypatch.setattr(joint, "prepare_expert_invocation", _prepare)
    monkeypatch.setattr(joint, "execute_mega_moe_with_permutation", _launch)
    outputs = executor(trainable=first, frozen=second)
    assert torch.equal(outputs[0], first[0])
    assert torch.equal(outputs[1], second[0])
    assert events == ["route", "launch"]


def test_joint_route_shapes(executor):
    """A token count mismatch must be caught before remapping bank IDs."""
    first, second = _bank([0]), _bank([2])
    first[1].resize_(2, 1)
    with pytest.raises(ValueError, match="tokens"):
        executor(trainable=first, frozen=second)


def test_joint_rejects_eio(executor):
    """A trainable EIO pair cannot be hidden by the subsequent frozen EOI pair."""
    with pytest.raises(ValueError, match="EOI weights for both banks"):
        executor._infer_weight_layout((2, 128, 128), (2, 64, 128))  # pylint: disable=protected-access

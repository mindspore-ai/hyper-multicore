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
"""Joint replay ownership and graph selection on the host."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore.experimental import JointReplay
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import MXBindings
from hyper_multicore.modules.mega_moe.route import PreparedTopKRoute
from hyper_multicore.modules.mega_moe.indexed import execution, replica_backend


def test_mxfp8_cannot_consume_joint_replay():
    """MXFP8 replicas own their own dispatch operands and guest weights."""
    with pytest.raises(ValueError, match="Joint route replay"):
        replica_backend.Resources.plan_for_capacity(Mock(), 64, torch.device("cpu"), replay_route=True)


def _forward_graph(ticket, resources, route, rows):
    """Record the actual plan key supplied across the executor/graph boundary."""
    executor = execution.MXFP8Execution(resources)
    executor.checkpoint = ticket
    with patch.object(execution, "_prepare_forward_buffers"):
        # pylint: disable-next=protected-access
        executor._prepare_forward_plan(route, resources, resources.spec, 64, rows, True)
    return resources.plan_for_capacity.call_args.kwargs.get("replay_route", False)


def _indexed_record():
    ids = torch.arange(4, dtype=torch.int32)
    placement = SimpleNamespace(copies=SimpleNamespace(is_npu=True))
    binding = MXBindings(placement, None, None, planner_inputs=(ids,))
    return PreparedTopKRoute(
        None, ids, ids, SimpleNamespace(plan_tokens=4, expert_capacity=64), weight_binding=binding,
        indexed_dispatch=True, dispatch_records=ids, route_operands=(ids,), route_mask=1 << 14,
    )


@pytest.mark.parametrize("reuse", [False, True])
def test_matching_indexed_replay_plan(reuse, monkeypatch):
    """Only replaying a saved layout may skip fused route operand binding."""
    spec = SimpleNamespace(dispatch_mode="push", route_mode="bounded_device", fuse_token_permute=True,
                           fuse_token_unpermute=True, fuse_route_metadata=True,
                           separate_replay_receive=True, compute_split=None)
    host = SimpleNamespace(save_x_columns=False, combine_event=1)
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(host=host))
    resources = SimpleNamespace(spec=spec, plan_for_capacity=Mock(return_value=plan), workspace=object())
    ticket = JointReplay(reuse_indexed_layout=reuse)
    rows, ids = torch.ones(4, 16, requires_grad=True), torch.arange(4)
    ready, binding = _indexed_record(), []
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: 7))
    prepare = Mock(return_value=nullcontext(ready))
    for replay, context in enumerate(ticket.contexts()):
        saved = bool(reuse and replay)
        with context:
            # pylint: disable=protected-access
            ticket._join_ids(resources, ids, ids, lambda a, b: torch.cat((a, b)))
            with ticket._route(prepare, None, rows, ids, rows, (), resources, resources,
                               overlap=lambda: binding.append("overlap"),
                               wait=lambda: binding.append("wait")) as route:
                assert _forward_graph(ticket, resources, route, rows) == saved
                assert bool(route.route_operands) == bool(route.weight_binding.planner_inputs) == (not saved)
                assert bool(route.route_mask) == (not saved)
                assert route.dispatch_records is ready.dispatch_records
                ticket.proof = [1, 2] if replay else []
    assert prepare.call_count == (1 if reuse else 2)
    assert binding == ["overlap", "wait"] * 2
    assert ticket._layout is ticket._routers is ticket._ids is None  # pylint: disable=protected-access


def test_joint_context_order_and_cleanup():
    """Reject a partial invocation, an out-of-order replay and a failed ticket's second use."""
    ticket = JointReplay()
    with pytest.raises(RuntimeError, match="phase"), ticket.phase(True):
        pass
    with pytest.raises(RuntimeError, match="Incomplete"), ticket.phase(False):
        pass
    with pytest.raises(RuntimeError, match="phase"), ticket.phase(False):
        pass


@pytest.mark.parametrize("mutation", ["executor", "version", "order"])
def test_replay_router_ownership(mutation):
    """Reject stale or reordered layouts before handing them to a device worker."""
    left, right = torch.arange(3), torch.arange(3, 6)
    ticket, owner = JointReplay(), object()
    # pylint: disable=protected-access
    with ticket.phase(False):
        ticket._join_ids(owner, left, right, lambda a, b: torch.cat((a, b)))
        ticket.indexed = ticket._called = True
    if mutation == "version":
        left.add_(1)
    elif mutation == "order":
        left, right = right, left
    else:
        owner = object()
    with pytest.raises(RuntimeError, match="executor|indices"), ticket.phase(True):
        ticket._join_ids(owner, left, right, None)
    assert ticket._executor is ticket._routers is ticket._ids is None

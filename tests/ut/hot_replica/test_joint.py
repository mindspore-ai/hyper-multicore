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

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRoutingOptions
from hyper_multicore.experimental import (
    HotReplicaPlanner, JointMegaMoeExperts, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
)
from hyper_multicore.modules.mega_moe import joint, module, spec as spec_module
from hyper_multicore.modules.mega_moe.backends.bf16.activation import prepare_activation_tiling
from hyper_multicore.modules.mega_moe.configuration import ExpertOptions
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.numerics import SiTUGLUParameters, SwiGLUParameters
from hyper_multicore.modules.mega_moe.route import (
    _FROZEN_BANK_MASK, _INVALID_CALLBACK_MASK, _INVALID_ROUTE_INPUT_MASK, _validate_route_flags,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, _validate_piecewise_situ
from hyper_multicore.tasks.quantization_mxfp8 import MX_ACTIVATION_SITU_GLU, MX_SWIGLU_GRAD_TASK, MX_SWIGLU_TASK


def test_frozen_bank_and_invalid_callback_have_distinct_votes():
    """A frozen bank is a valid participation bit and cannot mask a callback failure."""
    frozen = _FROZEN_BANK_MASK
    assert frozen == 1 << 21 and not frozen & _INVALID_ROUTE_INPUT_MASK
    _validate_route_flags([[0, 1, frozen], [0, 2, frozen]])
    with pytest.raises(ValueError, match="framework callback"):
        _validate_route_flags([[0, 1, frozen], [0, 2, frozen | _INVALID_CALLBACK_MASK]])


@pytest.fixture(name="mock_runtime", autouse=True)
def _mock_runtime(monkeypatch):
    """Avoid loading a device runtime in CPU tests."""
    monkeypatch.setattr(module, "_resolve_ep_size", lambda group: 2)
    monkeypatch.setattr(joint, "validate_native_compatibility", lambda: {"manifest": {}})
    monkeypatch.setattr(joint, "select_shmem_backend",
                        lambda *_: ("arch22", {"capabilities": {"frozen_expert_bank": True,
                                                                 "indexed_joint_bf16": True}}))


@pytest.fixture(name="executor")
def _executor():
    """Provide a joint executor with the default non-replica schedule."""
    base = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=1)
    combined = JointMegaMoeExperts(base)
    try:
        yield combined
    finally:
        combined.close()
        base.close()


@pytest.mark.parametrize("depth", [None, 8, 256])
def test_joint_uses_trainable_queue_depth(monkeypatch, depth):
    """Rebuilding the two-bank route must preserve the resolved ready window."""
    resolved = []
    specification = ExpertOptions.specification

    def _capture(options, **kwargs):
        spec = specification(options, **kwargs)
        resolved.append(spec["ready_depth"])
        return spec

    monkeypatch.setattr(ExpertOptions, "specification", _capture)
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=128,
        expert_placement=HotReplicaPlanner(replica_slots_per_rank=1),
        scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=depth),
    )
    base = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=1,
                          ep_group=object(), tuning_options=tuning)
    try:
        combined = JointMegaMoeExperts(base)
        try:
            expected, actual = resolved
            assert actual == expected
            if depth is not None:
                assert expected == depth
        finally:
            combined.close()
    finally:
        base.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_joint_exact_route_uses_device_and_shares_only_trainable_slots(legacy):
    """Reconstructing a device route through the old tuning field would select host placement."""
    planner = HotReplicaPlanner()
    settings = ({"tuning_options": MegaMoeTuningOptions(expert_placement=planner, device_route_receive_factor=1.10)}
                if legacy else {"routing_options": MegaMoeRoutingOptions(planner=planner, receive_factor=1.10)})
    base = MegaMoeExperts(hidden_size=128, intermediate_size=64, num_experts=4, top_k=1,
                          ep_group=object(), **settings)
    try:
        combined = JointMegaMoeExperts(base)
        try:
            original = base._resource_group.specification  # pylint: disable=protected-access
            joint_spec = combined._resource_group.specification  # pylint: disable=protected-access
            assert original["host_replica_planner"] is legacy
            assert joint_spec["device_replica_planner"] and not joint_spec["host_replica_planner"]
            assert joint_spec["route_mode"] == "exact" and joint_spec["receive_percent"] == 110
            assert joint_spec["replica_slots_per_rank"] == base.local_experts
        finally:
            combined.close()
    finally:
        base.close()


def _bank(rows):
    """Build a bank with two home experts."""
    ids = torch.tensor(rows, dtype=torch.int32).view(-1, 1)
    weights = (torch.randn(2, 128, 128, dtype=torch.bfloat16), torch.randn(2, 128, 64, dtype=torch.bfloat16))
    return torch.randn(len(rows), 128, dtype=torch.bfloat16), ids, torch.ones_like(ids, dtype=torch.float32), weights


@pytest.mark.parametrize("left,right,expected", [([0, 3], [1], [0, 5, 3]), ([], [3], [7]), ([1], [], [1])])
@pytest.mark.parametrize("integrated", [False, True])
def test_joint_forward(monkeypatch, executor, left, right, expected, integrated):
    """Check rank interleaving and independent weights in a single launch."""
    first, second = _bank(left), _bank(right)
    monkeypatch.setattr(executor, "_integrated_output", integrated)
    first[0].requires_grad_()
    second[0].requires_grad_()
    spec = SimpleNamespace(architecture=2201, dynamic_tokens=True, device_replica_planner=False,
                           expert_weight_layout="EOI",
                           transport_engine="mte", apply_probs_before_fc2=True)
    resources = SimpleNamespace(spec=spec, plan_for_tokens=Mock(), workspace=Mock())
    prepared = SimpleNamespace(weight_binding=None, metadata=SimpleNamespace(plan_tokens=128), push_claimed=False)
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
        assert not kwargs["workspace_claimed"]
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
    values = (first[0], second[0])
    for index in (0, 1):
        grads = torch.autograd.grad(outputs[index].sum(), values, retain_graph=True)
        assert torch.equal(grads[index], torch.ones_like(values[index]))
        assert torch.equal(grads[1 - index], torch.zeros_like(values[1 - index]))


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


@pytest.mark.parametrize("activation,width,expected_mode", [
    (SwiGLUParameters(), 256, 0),
    (SiTUGLUParameters(beta=4.0, linear_beta=25.0), 256, MX_ACTIVATION_SITU_GLU),
    (SiTUGLUParameters(beta=2.0, linear_beta=0.0), 1408, MX_ACTIVATION_SITU_GLU),
])
def test_indexed_joint_supports_general_activations(activation, width, expected_mode):
    """Dual-bank indexed joint works with standard SwiGLU and SiTUGLU at arbitrary width."""
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=128,
        expert_placement=HotReplicaPlanner(replica_slots_per_rank=1),
    )
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=False, partial_weight_grad_dtype="float32")
    base = MegaMoeExperts(hidden_size=128, intermediate_size=width, num_experts=4, top_k=1,
                          ep_group=object(), activation=activation, numerics_options=numerics,
                          tuning_options=tuning)
    try:
        combined = JointMegaMoeExperts(base, indexed_dispatch="push")
        try:
            assert combined._resource_group.specification["indexed_joint"] is True  # pylint: disable=protected-access
            spec = MegaMoeSpec(
                128, 128, width, 8, 1, 1.0, 256, 2, None, 0, 24,
                graph_kind="staged", architecture=2201, precision="bf16",
                dispatch_mode="push", transport_engine="mte",
                fuse_token_permute=True, fuse_token_unpermute=True,
                apply_probs_before_fc2=False, device_replica_planner=True,
                indexed_home_experts=4, indexed_joint=True,
                activation_parameters=activation,
            )
            for forward in (True, False):
                runtime = build_mxfp8_runtime(spec, forward=forward, include_shared=False)
                modes = {r.dense_swiglu_grad for r in runtime.graph.get_op(
                    "swiglu_quant" if forward else "swiglu_grad_quant").fill_config.records
                    if r.task_type in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK)}
                assert modes == {expected_mode}
        finally:
            combined.close()
    finally:
        base.close()


def test_piecewise_situ_uses_negative_gate_sentinel():
    """Piecewise SiTU uses a negative gate word in both forward and backward."""
    import struct  # pylint: disable=import-outside-toplevel

    act = SiTUGLUParameters(beta=4.0, linear_beta=25.0, piecewise=True)
    spec = MegaMoeSpec(
        128, 128, 1408, 8, 1, 1.0, 256, 2, None, 0, 24,
        graph_kind="staged", architecture=2201, precision="bf16",
        dispatch_mode="push", transport_engine="mte",
        fuse_token_permute=True, fuse_token_unpermute=True,
        apply_probs_before_fc2=False, device_replica_planner=True,
        indexed_home_experts=4, indexed_joint=True,
        activation_parameters=act,
    )
    for forward in (True, False):
        runtime = build_mxfp8_runtime(spec, forward=forward, include_shared=False)
        records = [r for r in runtime.graph.get_op(
            "swiglu_quant" if forward else "swiglu_grad_quant").fill_config.records
            if r.task_type in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK)]
        assert records
        for rec in records:
            assert rec.dense_swiglu_grad == MX_ACTIVATION_SITU_GLU
            beta, linear_beta = struct.unpack("<ff", struct.pack("<Q", rec.probability_stride))
            assert beta == -4.0 and linear_beta == 25.0


@pytest.mark.parametrize("width,gate,up", [(512, .5, 0.), (1408, 2., 7.), (2112, 4., 25.)])
def test_piecewise_capabilities_and_plan_words(monkeypatch, width, gate, up):
    """Reject old narrow binaries before allocating a wider program on any rank."""
    import struct  # pylint: disable=import-outside-toplevel

    capabilities = {"piecewise_situ_fp32": True}
    monkeypatch.setattr(spec_module, "validate_native_compatibility", lambda: {"manifest": {}})
    monkeypatch.setattr(spec_module, "select_shmem_backend",
                        lambda *_: (None, {"capabilities": capabilities}))
    activation = SiTUGLUParameters(beta=gate, linear_beta=up, piecewise=True)
    packed = SiTUGLUParameters(beta=4., linear_beta=25., piecewise=True)
    _validate_piecewise_situ(packed, 1408, 2201)
    with pytest.raises(RuntimeError, match="width and thresholds"):
        _validate_piecewise_situ(activation, width, 2201)
    capabilities["piecewise_situ_tiled"] = True
    _validate_piecewise_situ(activation, width, 2201)
    with pytest.raises(ValueError, match="A3"):
        _validate_piecewise_situ(activation, width, 3510)
    for backward in (True, False):
        words = prepare_activation_tiling(activation, backward=backward, rows_per_task=257,
                                          intermediate_size=width, num_cube_cores=24)
        assert struct.unpack("<ff", words) == (-gate, up)
        original = SiTUGLUParameters(beta=gate, linear_beta=up)
        words = prepare_activation_tiling(original, backward=backward, rows_per_task=257,
                                          intermediate_size=width, num_cube_cores=24)
        assert struct.unpack("<ff", words) == (gate, up)


def test_joint_transport_stays_local_to_the_second_executor():
    """The trainable executor and an indexed joint may select different transfer widths."""
    tuning = MegaMoeTuningOptions(dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=128,
                                  expert_placement=HotReplicaPlanner(replica_slots_per_rank=1))
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=False, partial_weight_grad_dtype="float32")
    base = MegaMoeExperts(hidden_size=128, intermediate_size=128, num_experts=4, top_k=1,
                          ep_group=object(), numerics_options=numerics, tuning_options=tuning)
    try:
        with pytest.raises(ValueError, match="indexed joint Push"):
            JointMegaMoeExperts(base, indexed_dispatch="pull", compact_transport=True)
        combined = JointMegaMoeExperts(base, indexed_dispatch="push", compact_transport=True)
        try:
            assert combined._resource_group.specification["compact_transport"]  # pylint: disable=protected-access
            assert not base._resource_group.specification["compact_transport"]  # pylint: disable=protected-access
        finally:
            combined.close()
    finally:
        base.close()

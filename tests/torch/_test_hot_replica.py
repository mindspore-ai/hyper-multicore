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
"""HotReplica placement and checkpoint regression."""
from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext
from datetime import timedelta
from itertools import product
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_multicore import (
    HotReplicaPlanner, MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions,
    MegaMoeRoutingOptions, MoonEPPlanner, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.torch import ops as multicore_ops
from hyper_multicore._loader import query_npu_arch
from hyper_multicore.diagnostics import dumper, profiler
from hyper_multicore.experimental import (
    BasePlanner, ExpertPlacement, JointMegaMoeExperts, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    JointReplay, PlacementRequest, bounded_push,
)
from hyper_multicore.modules.mega_moe.backends.bf16 import autograd
from hyper_multicore.modules.mega_moe.hot_replica.bf16.native import load_bridge, load_native_extension
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import DeviceBF16Placement, ExpertWeightBinding
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint
from hyper_multicore.modules.mega_moe.hot_replica.placement import _LoweredPlacement
from tests.torch._test_mega_moe_device_route import _reject_route_readback
from tests.common.multicore._mega_moe_utils import capture_bf16_weight_grads


@contextmanager
def _capture_placements():
    """Record the real device plan for assertions outside the measured invocation."""
    original = DeviceBF16Placement.bind_device
    placements = []

    def bind(self: DeviceBF16Placement, placement: _LoweredPlacement, bands: bool, moon: bool) -> ExpertWeightBinding:
        """Keep the placement while using the original binding and publication path."""
        placements.append(placement)
        return original(self, placement, bands, moon)

    with patch.object(DeviceBF16Placement, "bind_device", bind):
        yield placements


@contextmanager
def _ep():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        yield rank, torch.device("npu", rank)
    finally:
        dist.destroy_process_group()


def _expert(hidden, intermediate, home, top_k, planner=None, *, group=None, numerics=None, activation=None,
            recompute=None, legacy=False, **tuning):
    group = dist.group.WORLD if group is None else group
    # Device-planner tests must request the device implementation even without a static token bound.
    routing = None
    if not legacy and isinstance(planner, HotReplicaPlanner) and tuning.get("route_mode", "exact") == "exact":
        routing = MegaMoeRoutingOptions(planner=planner, dispatch_mode=tuning.pop("dispatch_mode", None),
                                        receive_factor=tuning.pop("device_route_receive_factor", None))
        planner = None
    return MegaMoeExperts(
        hidden_size=hidden, intermediate_size=intermediate, num_experts=home * dist.get_world_size(group),
        top_k=top_k, ep_group=group, activation=activation, numerics_options=numerics,
        tuning_options=MegaMoeTuningOptions(expert_placement=planner, **tuning), recompute_options=recompute,
        routing_options=routing,
    )


def _train(op, ids, inputs, upstream, *, counts=None):
    hidden, probs, *weights = inputs
    output = op(hidden, ids, probs, expert_weights=tuple(weights), tokens_per_expert=counts)
    return (output, *torch.autograd.grad(output, inputs, upstream))


def _compare(observed, reference, *, rtol=0, atol=0):
    for actual, expected in zip(observed, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _receipt(rank, **fields):
    if result_dir := os.environ.get("HOT_REPLICA_TEST_RESULTS"):
        (Path(result_dir) / f"rank{rank}.json").write_text(json.dumps({"rank": rank, **fields}))


def _check_empty_partials(device):
    """The upper 32 local experts need a separate zero mask, including bit 63."""
    bridge = load_bridge()
    ids = torch.arange(64, dtype=torch.int32, device=device)
    copies = torch.stack((torch.full_like(ids, -1), ids))
    rows = torch.ones(128, dtype=torch.int64)
    rows[[0, 31, 34, 63]] = 0
    role = bridge.replica_role(copies, rows.cumsum(0).to(device), 0, False)
    scratch = torch.ones((2, 64, 64), dtype=torch.float32, device=device)
    headers = torch.zeros((2, 16), dtype=torch.int64)
    headers[:, :5] = torch.tensor([64, 64, 1, 8, 8])
    for i, projection in enumerate(scratch):
        headers[i, 12] = projection.data_ptr()
    packed = headers.view(torch.uint8).flatten().to(device)
    with pytest.raises(RuntimeError, match="gradient protocol"):
        bridge.replica_gradient_bands(role, packed, 64, False)
    # Protocol 2 converts FP32 partials to BF16 owners and requires zeroed owner scratch.
    table = bridge.replica_gradient_bands(role, packed, 64, 2)
    assert table.view(torch.int64)[0].item() == 2
    expected = rows[:64].float().view(1, 64, 1)
    torch.testing.assert_close(scratch.cpu(), expected.expand_as(scratch), atol=0, rtol=0)


def _device_replica_batches(rank, device, hidden, intermediate, home, top_k):
    """Include empty sources that must still serve as guests and an all-empty step."""
    def _sample(*shape):
        return (torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()

    for owner, length in ((rank, 512), (0, (511, 0, 65, 127)[rank]), (2, 1),
                          (3, (0, 191, 512, 0)[rank]), (0, 0), (rank, 512)):
        ids = torch.arange(owner * home, owner * home + top_k, dtype=torch.int32, device=device)
        x = _sample(length, hidden)
        probs = torch.rand(length, top_k, device=device).softmax(-1).requires_grad_()
        inputs = x, probs, _sample(home, hidden, 2 * intermediate), _sample(home, intermediate, hidden)
        yield ids.expand(length, top_k).contiguous(), inputs, torch.randn_like(x) * .2


def _reject_first_invalid_source(op, sample, rank):
    """An invalid peer joins the binding vote and can retry without a device trap."""
    ids, (hidden, probs, *weights), _ = sample
    with pytest.raises(ValueError, match="destinations require MXFP8"):
        op(hidden, ids, probs, expert_weights=weights, weight_grad_buffers=(lambda _: None) if rank == 0 else None)
    if rank == 0:
        hidden, ids, probs = (torch.cat((value, value[:1])) for value in (hidden, ids, probs))
    with pytest.raises(ValueError, match="device_route_token_bound"):
        op(hidden, ids, probs, expert_weights=weights)
    assert op._resource_group.resources is None  # pylint: disable=protected-access


def _reject_partial_placement(op, sample, rank):
    """All peers unwind a late, local placement failure before the next first use."""
    constructor = DeviceBF16Placement.__init__
    parents = []

    def fail_one(placement: object, parent: object, *args: object, **kwargs: object) -> None:
        """Fail one rank after the placement has acquired its resources."""
        parents.append(parent)
        constructor(placement, parent, *args, **kwargs)
        if rank == 0:
            raise RuntimeError("injected placement failure")

    with patch.object(DeviceBF16Placement, "__init__", fail_one):
        with pytest.raises(RuntimeError, match="injected placement failure|resource construction"):
            _train(op, *sample)
    parent, = parents
    assert parent.workspace not in parent.heap_manager.workspaces
    assert op._resource_group.resources is None  # pylint: disable=protected-access
    assert op._pending_layout is None  # pylint: disable=protected-access


def test_device_replica_training():
    """Each backward must retain its own plan when later forwards reverse the placement."""
    shape = 512, 256, 8, 8
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    with _ep() as (rank, device):
        torch.manual_seed(1847 + rank)
        _check_empty_partials(device)
        for dtype in (None, "float32"):
            batches = list(_device_replica_batches(rank, device, *shape))
            options = MegaMoeNumericsOptions(partial_weight_grad_dtype=dtype, apply_probs_before_fc2=dtype is None)
            with closing(_expert(*shape, numerics=options, dispatch_mode=dispatch)) as ordinary:
                expected = [_train(ordinary, *batch) for batch in batches]
            planner = HotReplicaPlanner()
            with closing(_expert(*shape, planner, numerics=options, dispatch_mode=dispatch,
                                 route_mode="bounded_device", device_route_token_bound=512,
                                 device_route_receive_factor=1.60)) as op:
                _reject_first_invalid_source(op, batches[0], rank)
                if dispatch == "pull" and dtype is None:
                    _reject_partial_placement(op, batches[0], rank)
                _train(op, *batches[0])
                with _reject_route_readback():
                    outputs = [op(x, ids, p, expert_weights=(w1, w2)) for ids, (x, p, w1, w2), _ in batches]
                    calls = zip(outputs, batches, strict=True)
                    results = [(out, *torch.autograd.grad(out, inputs, dy))
                               for out, (_, inputs, dy) in reversed(list(calls))]
                for actual, reference in zip(reversed(results), expected, strict=True):
                    _compare(actual, reference, rtol=.02, atol=.002)
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.replica_slots_per_rank == 3
                assert owner.pool.statistics["fused_gradient_returns"] == len(batches) + 1
                assert owner.pool.statistics["device_publications"] >= len(batches)
        _receipt(rank, dispatch=dispatch, arch=query_npu_arch(device.index))


def _check_receive_calls(op, batches, group, rank):
    """The second call must not overwrite the first call's live backward plan."""
    def _bounded(ids, inputs):
        x, probs, *weights = inputs
        return bounded_push(op, x, ids, probs, expert_weights=tuple(weights), shape_group=group)

    ids, inputs, _ = batches[-1]
    with pytest.raises(ValueError, match="Incompatible bounded"):
        _bounded(ids.repeat((3, 1)) if rank == 0 else ids, inputs)
    expected = [_train(op, *batch) for batch in batches]
    with _reject_route_readback():
        outputs = [_bounded(ids, inputs) for ids, inputs, _ in batches]
        result = [(value, *torch.autograd.grad(value, inputs, upstream))
                  for value, (_, inputs, upstream) in reversed(list(zip(outputs, batches, strict=True)))]
        restored = _train(op, *batches[-1])
    for actual, reference in zip(reversed(result), expected, strict=True):
        _compare(actual, reference)
    _compare(restored, expected[-1])


def test_final_push_backward():
    """A retained graph keeps its FC1 rows. Only the final backward may overwrite them."""
    with _ep() as (rank, device):
        torch.manual_seed(472 + rank)
        cases = ((384, SwiGLUParameters(), False),
                 (1408, SiTUGLUParameters(beta=4, linear_beta=25, piecewise=True), True),
                 (1408, SiTUGLUParameters(beta=3, linear_beta=25, piecewise=True), False))
        observed = [_verify_final_push(rank, device, width, activation, frozen)
                    for width, activation, frozen in cases]
        _receipt(rank, alias=observed)


def _verify_final_push(rank, device, width, activation, frozen):
    """Compare each activation and both input gradients across the two real backward launches."""
    home, hidden, tokens = 2, 512, 256
    ids = torch.arange(tokens * 2, device=device, dtype=torch.int32).view(-1, 2)
    ids = (ids + rank) % (home * dist.get_world_size())
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16).requires_grad_()
    prob = torch.rand(tokens, 2, device=device).softmax(-1).requires_grad_()
    weights = tuple((torch.randn(shape, dtype=torch.bfloat16, device=device) * .1).requires_grad_(not frozen)
                    for shape in ((home, 2 * width, hidden), (home, hidden, width)))
    leaves = (x, prob) if frozen else (x, prob, *weights)
    alias = []
    # pylint: disable-next=protected-access
    launch = autograd._launch_backward_kernel

    def _record(plan, saved, source, execution, **options):
        alias.append(execution.intermediates.swiglu_grad.data_ptr() == saved.up_proj.data_ptr())
        return launch(plan, saved, source, execution, **options)

    with closing(_expert(hidden, width, home, 2, HotReplicaPlanner(), activation=activation, dispatch_mode="push",
                         route_mode="bounded_device", device_route_token_bound=tokens,
                         device_route_receive_factor=1.5)) as layer:
        output = layer(x, ids, prob, expert_weights=weights)
        grad = torch.randn_like(output)
        with patch.object(autograd, "_launch_backward_kernel", side_effect=_record):
            kept = torch.autograd.grad(output, leaves, grad, retain_graph=True)
            final = torch.autograd.grad(output, leaves, grad)
        _compare(final, kept)
    # Engines lacking the query conservatively preserve the input on both calls.
    engine = getattr(torch._C, "_autograd", None)  # pylint: disable=protected-access
    can_release = callable(getattr(engine, "_get_current_graph_task_keep_graph", None))
    assert alias == [False, can_release and getattr(activation, "beta", 4) == 4], alias
    return alias


def test_bounded_push():
    """Cover unequal sources including zero rows for multiple slot budgets and both planners."""
    with _ep() as (rank, device):
        torch.manual_seed(376 + rank)
        group = dist.new_group(backend="gloo")
        configs = tuple(product((False, True), ((8, 4, 1.25), (8, 4, 1.50), (6, 3, 1.60), (6, 0, None))))
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32",
                                          token_reduction="default")
        try:
            for indexed, (home, slots, factor) in configs:
                shape = 512, 256, home, min(8, home)
                full, sparse, *_ = _device_replica_batches(rank, device, *shape)
                planner = HotReplicaPlanner(replica_slots_per_rank=slots) if slots else MoonEPPlanner()
                split = 512 if indexed else 128
                with closing(_expert(*shape, planner, numerics=numerics, dispatch_mode="push",
                                     route_mode="bounded_device", device_route_token_bound=1024,
                                     device_route_receive_factor=factor, dispatch_split=split, combine_split=split,
                                     indexed_bf16=indexed, fuse_route_metadata=indexed,
                                     compact_transport=indexed)) as op:
                    _check_receive_calls(op, (sparse, full), group, rank)
        finally:
            dist.destroy_process_group(group)
        _receipt(rank, bounded_push=configs, reverse_backward=True)


def test_bf16_variable_repair():
    """Replan a K64 split after an empty table without exceeding a 64-token reservation."""
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    with _ep() as (rank, device):
        torch.manual_seed(3390 + rank)
        options = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32", apply_probs_before_fc2=True)
        routing = MegaMoeRoutingOptions(planner=HotReplicaPlanner(), dispatch_mode=dispatch, token_bound=64)
        replay = MegaMoeRecomputeOptions(permute=True, activation=True)

        def tensor(*shape: int) -> torch.Tensor:
            """Create a differentiable BF16 input on this rank."""
            return (torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()

        weights = tensor(1, 1024, 1024), tensor(1, 512, 1024)
        batches = [(torch.zeros((n, 1), dtype=torch.int32, device=device),
                    (tensor(n, 1024), tensor(n, 1), *weights), tensor(n, 1024).detach())
                   for n in (64, 16, 32, 64)]
        with closing(_expert(1024, 512, 1, 1, numerics=options, dispatch_mode=dispatch)) as ordinary:
            expected = [_train(ordinary, *batch) for batch in batches]
        with closing(MegaMoeExperts(hidden_size=1024, intermediate_size=512, num_experts=4, top_k=1,
                                    ep_group=dist.group.WORLD, numerics_options=options,
                                    recompute_options=replay, routing_options=routing)) as op:
            _train(op, *batches[0])
            with _reject_route_readback():
                results = [_train(op, *batch) for batch in batches]
            for values, reference in zip(results, expected, strict=True):
                _compare(values[:3], reference[:3])
                _compare(values[3:], reference[3:], rtol=.02, atol=2e-3)
        _receipt(rank, dispatch=dispatch, arch=query_npu_arch(device.index))


def test_device_replica_checkpoint():
    """Compare both layouts with exact training, including trusted counts and recomputation."""
    tokens, hidden, intermediate, home, top_k = 512, 512, 256, 4, 2
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)
        hidden_states = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16).requires_grad_()
        upstream = torch.randn_like(hidden_states) * .02
        ids = torch.arange(top_k, device=device, dtype=torch.int32).expand(tokens, -1).contiguous()
        counts = torch.bincount(ids.cpu().flatten().long(), minlength=home * dist.get_world_size()).int().to(device)
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        geometry = hidden, intermediate, home, top_k
        opts = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")
        for transpose in (False, True):
            def _weight(rows, columns, eoi=transpose):
                shape = (home, columns, rows) if eoi else (home, rows, columns)
                return (torch.randn(shape, device=device, dtype=torch.float32) * .02).requires_grad_()

            inputs = hidden_states, probs, _weight(hidden, 2 * intermediate), _weight(intermediate, hidden)
            with closing(_expert(*geometry, numerics=opts, dispatch_mode=dispatch)) as reference:
                expected = _train(reference, ids, inputs, upstream, counts=counts)
            with closing(_expert(*geometry, HotReplicaPlanner(),
                                 numerics=opts, dispatch_mode=dispatch, route_mode="bounded_device",
                                 device_route_token_bound=tokens, device_route_receive_factor=1.60)) as op:
                def _call(x, p, first, second, executor=op):
                    return executor(x, ids, p, expert_weights=(first, second), tokens_per_expert=counts)

                output = checkpoint(_call, *inputs, use_reentrant=False)
                actual = (output, *torch.autograd.grad(output, inputs, upstream))
                _compare(actual, expected, rtol=.02, atol=.002)
                for grad, ref in zip(actual[-2:], expected[-2:], strict=True):
                    # Casting BF16 back to FP32 would pass the dtype check alone.
                    assert grad.dtype == ref.dtype == torch.float32
                    assert (grad - ref).norm() <= 1e-5 * ref.norm()
                pool = op._resource_group.resources.placement.pool  # pylint: disable=protected-access
                assert pool.statistics["device_publications"] >= 2
            assert pool.closed
        _receipt(rank, dispatch=dispatch, arch=query_npu_arch(device.index))


def _check_ordered_sum(device):
    """Preserve cancellation-sensitive FP32 addition and round once on both architectures."""
    for tokens, width, choices in ((0, 64, 8), (1, 64, 8), (131, 5120, 8), (65, 5184, 8), (129, 7168, 8),
                                   (15, 10304, 8), (301, 64, 1), (133, 5184, 3), (257, 7168, 6), (37, 128, 9),
                                   (3, 64, 512)):
        data = torch.randn((tokens * choices, width), dtype=torch.bfloat16)
        mapping = torch.randperm(tokens * choices, dtype=torch.int32)
        ordered = data[mapping.long()].view(tokens, choices, width).float()
        if tokens and choices >= 3:
            ordered[0, :3, 0] = torch.tensor([2.**25, 1., -2.**25])
            data[mapping[:3].long(), 0] = ordered[0, :3, 0].bfloat16()
        expected = ordered[:, 0]
        for index in range(1, choices):
            expected = expected + ordered[:, index]
        result = multicore_ops.ordered_route_sum(data.to(device), mapping.to(device), choices)
        assert torch.equal(result.cpu().view(torch.int16), (expected + 0.).bfloat16().view(torch.int16))


def test_bf16_moon_roles():
    """Verify a rank that publishes its home weights and receives a guest during the same call."""
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    tokens, hidden, intermediate, home, choices = 256, (7168 if dispatch == "pull" else 512), 256, 8, 8
    with _ep() as (rank, device):
        torch.manual_seed(9181 + rank)
        _check_ordered_sum(device)
        # Per-expert loads 320/320/320/64 make rank 0 send to 3, then borrow from 1.
        owner = (rank * tokens + torch.arange(tokens)) // 320
        ids = (owner[:, None] * home + torch.arange(choices)).int().to(device)

        def _weight(*shape):
            return (torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()

        x = _weight(tokens, hidden)
        p = torch.rand((tokens, choices), device=device).softmax(-1).requires_grad_()
        inputs = x, p, _weight(home, hidden, 2 * intermediate), _weight(home, intermediate, hidden)
        upstream = torch.randn_like(x) * .03
        opts = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
        fields = {"numerics": opts, "dispatch_mode": dispatch}
        shape = hidden, intermediate, home, choices
        with closing(_expert(*shape, **fields)) as reference:
            expected = _train(reference, ids, inputs, upstream)
        for bound in (None, tokens):
            routing = MegaMoeRoutingOptions(planner=MoonEPPlanner(), token_bound=bound, dispatch_mode=dispatch)
            with closing(MegaMoeExperts(
                    hidden_size=hidden, intermediate_size=intermediate, num_experts=4 * home, top_k=choices,
                    ep_group=dist.group.WORLD, numerics_options=opts, routing_options=routing)) as op:
                output = op(x, ids, p, expert_weights=inputs[2:])
                # Read back the completed diagnostic sample outside the bounded hot path.
                binding = output.grad_fn.next_functions[0][0].weight_binding
                assert binding.ordered_reduction
                copies = binding.placement.copies.cpu()
                assert (copies[0] // home == 1).any() and (copies[3] // home == 0).any()
                actual = (output, *torch.autograd.grad(output, inputs, upstream))
                _compare(actual, expected, rtol=.02, atol=.002)
                with torch.no_grad():
                    restored = op(x, ids, p, expert_weights=inputs[2:])
                _compare((restored,), (output.detach(),))
        _receipt(rank, dispatch=dispatch, hidden=hidden, arch=query_npu_arch(device.index), dual_role=0)


def _check_bf16_replay_batches(op, batches, expected):
    """Replay older saved inputs after a second forward reused the workspace."""
    # Construction agrees the process-group manifest on Host once. Audit steady-state calls.
    _train(op, *batches[0])
    pending = []
    with _reject_route_readback():
        for ids, inputs, upstream in batches:
            x, probs, *weights = inputs
            pending.append(op(x, ids, probs, expert_weights=weights))
    for index in reversed(range(len(batches))):
        _, inputs, upstream = batches[index]
        output = pending.pop()
        actual = (output, *torch.autograd.grad(output, inputs, upstream))
        for found, want in zip(actual, expected[index], strict=True):
            assert torch.equal(found.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


def test_bf16_replica_replay():
    """Preserve all four gradients across independent Dispatch and activation replay."""
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    with _ep() as (rank, device):
        torch.manual_seed(1920 + rank)

        def _weight(*shape):
            return (torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()

        # Pull also covers a contiguous EOI checkpoint, including K=6.
        roots = _weight(8, 512, 512), _weight(8, 512, 256) if dispatch == "pull" else _weight(8, 256, 512)
        batches = []
        for tokens, spread in ((192 + rank, 8), (129 * rank, 16)):
            ids = ((torch.arange(tokens)[:, None] + torch.arange(8)) % spread).int().to(device)
            probs = torch.rand((tokens, 8), device=device).softmax(-1).requires_grad_()
            inputs = _weight(tokens, 512), probs, *roots
            batches.append((ids, inputs, torch.randn_like(inputs[0]) * .03))
        modes = []
        for planner, pre, choices, parameters in (
            (HotReplicaPlanner(), False, 8, SwiGLUParameters(clamp_limit=.01, clamp_after_silu=True)),
            (HotReplicaPlanner(), True, 8, SiTUGLUParameters(beta=.1, linear_beta=.25)),
            (MoonEPPlanner(), True, 8, None),
            (MoonEPPlanner(), True, 6, SiTUGLUParameters(beta=.1, linear_beta=0)),
        ):
            samples = [(ids[:, :choices].contiguous(), (x, p[:, :choices].contiguous(), *weights), grad)
                       for ids, (x, p, *weights), grad in batches]
            numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=pre, partial_weight_grad_dtype="float32")
            options = {
                "hidden_size": 512, "intermediate_size": 256, "num_experts": 8 * dist.get_world_size(),
                "ep_group": dist.group.WORLD, "top_k": choices, "activation": parameters,
                "numerics_options": numerics,
                "routing_options": MegaMoeRoutingOptions(planner=planner, dispatch_mode=dispatch, token_bound=224),
            }
            with closing(MegaMoeExperts(**options)) as reference:
                expected = [_train(reference, *batch) for batch in samples]
            for permute, activation in ((False, True), (True, False), (True, True)):
                mode = (type(planner).__name__, choices, pre, permute, activation, repr(parameters))
                print("BF16 selective replay", mode, flush=True)
                config = MegaMoeRecomputeOptions(permute=permute, activation=activation)
                with closing(MegaMoeExperts(**options, recompute_options=config)) as op:
                    _check_bf16_replay_batches(op, samples, expected)
                modes.append(mode)
        _receipt(rank, dispatch=dispatch, arch=query_npu_arch(device.index), replay=modes)


def _interleaved_samples(rank, device):
    """Reverse skew and grow the workspace while an older graph still needs its saved route."""
    def _weight(*shape):
        return (torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()

    for i, tokens in enumerate((65 + 3 * rank, 4096 - 2 * rank, 256 if rank else 0)):
        owner = torch.arange(tokens) % 3 + 1 if i == 0 else torch.full((tokens,), i - 1)
        ids = (owner[:, None] * 8 + torch.arange(8)).int().to(device)
        p = torch.rand((tokens, 8), device=device).softmax(-1).requires_grad_()
        x = _weight(tokens, 512).requires_grad_(i != 1)
        yield ids, (x, p, _weight(8, 512, 512), _weight(8, 256, 512)), torch.randn_like(x) * .03


def _differentiable(output, batch, *, retain=False):
    _, inputs, grad = batch
    targets = tuple(t for t in inputs if t.requires_grad)
    return (output, *torch.autograd.grad(output, targets, grad, retain_graph=retain))


def _interleave_backward(layers, samples, streams):
    """Re-enter the first graph after both a newer forward and a newer backward."""
    pending, results = [], []
    for index, (ids, inputs, _) in enumerate(samples):
        with torch.npu.stream(streams[index % 2]):
            op = layers[index % 2]
            x, probs, *roots = inputs
            pending.append(op(x, ids, probs, expert_weights=roots))
    for step in (0, 2, 1, 0):
        with torch.npu.stream(streams[step % 2]):
            results.append(_differentiable(pending[step], samples[step], retain=not results))
    for stream in streams:
        stream.synchronize()
    return results


def test_bf16_interleaved_replay():
    """Share a workspace while changing capacities and streams on delayed backward graphs."""
    dispatch = os.environ["HOT_REPLICA_DISPATCH_MODE"]
    with _ep() as (rank, device):
        torch.manual_seed(3001 + rank)
        samples = list(_interleaved_samples(rank, device))
        streams = torch.npu.current_stream(), torch.npu.Stream()
        streams[1].wait_stream(streams[0])
        targets = []
        for planner in (HotReplicaPlanner(), MoonEPPlanner()):
            route = MegaMoeRoutingOptions(planner=planner, dispatch_mode=dispatch)
            args = {
                "hidden_size": 512, "intermediate_size": 256, "top_k": 8, "num_experts": 32,
                "ep_group": dist.group.WORLD, "routing_options": route,
                "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
                "tuning_options": MegaMoeTuningOptions(dispatch_split=128, combine_split=128),
            }
            with closing(MegaMoeExperts(**args)) as baseline:
                reference = []
                for ids, inputs, dy in samples:
                    output = baseline(inputs[0], ids, inputs[1], expert_weights=inputs[2:])
                    reference.append(_differentiable(output, (ids, inputs, dy)))
            for activation in (False, True):
                print("interleaved", type(planner).__name__, dispatch, activation, flush=True)
                cfg = MegaMoeRecomputeOptions(permute=True, activation=activation)
                with closing(MegaMoeExperts(**args, recompute_options=cfg)) as first, \
                        closing(MegaMoeExperts(**args, recompute_options=cfg)) as second:
                    layers = first, second
                    MegaMoeExperts.share_execution_resources(layers)
                    actual = _interleave_backward(layers, samples, streams)
                    for observed, index in zip(actual, (0, 2, 1, 0), strict=True):
                        for value, want in zip(observed, reference[index], strict=True):
                            assert torch.equal(value.contiguous().view(torch.uint8),
                                               want.contiguous().view(torch.uint8))
                targets.append((type(planner).__name__, activation))
        _receipt(rank, dispatch=dispatch, arch=query_npu_arch(device.index), interleaved=targets)


def _check_guest_weight_waits(events, projection, gmm, home):
    waits = events["forward", f"ReplicaW{projection}WeightWait"]
    assert waits
    tasks = defaultdict(list)
    for task in events["forward", gmm]:
        tasks[task["block_id"], task["owner_id"]].append(task)
    for wait in waits:
        assert wait["rank"] == 0
        assert wait["owner_id"] == home + wait["stage_task_index"]
        assert any(task["start_cycle"] <= wait["start_cycle"] <= wait["end_cycle"] <= task["end_cycle"]
                   for task in tasks[wait["block_id"], wait["owner_id"]])


def _check_replica_trace(trace, rank, copies_by_rank, home):
    """Check the trace's stage coverage and physical owner identifiers."""
    metadata = trace["megaKernelCycleTrace"]
    assert metadata["invocationCount"] == 2 and metadata["droppedRecordCount"] == 0
    events = defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] == "X":
            args = event["args"]
            events[args["direction"], event["name"]].append(args)
    width = home + len(copies_by_rank[rank])
    physical_owners = {rank * width + expert % home for expert in copies_by_rank[0] if expert >= 0}
    for projection, gmm in (("13", "GMM1"), ("2", "GMM2")):
        if rank == 0:
            _check_guest_weight_waits(events, projection, gmm, home)
            assert events["backward", f"ReplicaDW{projection}GuestAckWait"]
        else:
            assert events["forward", f"ReplicaW{projection}WeightPut"]
            waiting = events["backward", f"ReplicaDW{projection}LongestBandReadyWait"]
            assert waiting and all(args["rank"] == rank and args["owner_id"] in physical_owners for args in waiting)
            assert events["backward", f"ReplicaDW{projection}AckPublish"]


def _check_replica_dump(op, inputs, ids, upstream, result_dir, rank, reference):
    """Reject forward dumps even when the device plan is empty and skip late captures."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    forward = dumper.DumpConfig(result_dir / "forward", ranks=0, directions="forward", roles="final_output")
    with (dumper.dump(forward) if rank == 0 else nullcontext()):
        with pytest.raises(RuntimeError, match="Tensor Dump mode differs across EP ranks"):
            _train(op, ids, inputs, upstream)
    with dumper.dump(forward) as capture:
        with pytest.raises(RuntimeError, match="Active HotReplica does not support Tensor Dump"):
            _train(op, ids, inputs, upstream)
    assert not capture.last_manifest_paths
    assert owner.statistics["placements"] == 1

    backward = dumper.DumpConfig(result_dir / "backward", directions="backward")
    for selected in (True, rank == 0):
        output = op(inputs[0], ids, inputs[1], expert_weights=inputs[2:])
        with (dumper.dump(backward) if selected else nullcontext()) as capture:
            gradients = torch.autograd.grad(output, inputs, upstream)
        if capture is not None:
            assert not capture.last_manifest_paths
        _compare((output, *gradients), reference)

    balanced = dumper.DumpConfig(result_dir / "balanced", ranks=0, roles="final_output")
    placements = owner.statistics["placements"]
    home_ids = ids - ids.shape[1] if rank == 0 else ids
    with dumper.dump(balanced) as capture:
        with pytest.raises(RuntimeError, match="Active HotReplica does not support Tensor Dump"):
            _train(op, home_ids, inputs, upstream)
    assert not capture.last_manifest_paths and owner.statistics["placements"] == placements


def test_placement_diagnostics():
    """Check group dump agreement, ordinary capture, and both projections of the fused trace."""
    result_dir = Path(os.environ["HOT_REPLICA_TEST_RESULTS"])
    tokens, hidden, intermediate, home = 256, 512, 256, 2
    with _ep() as (rank, device):
        torch.manual_seed(519 + rank)
        ids = torch.arange(home, 2 * home, dtype=torch.int32, device=device).expand(tokens, -1).contiguous()
        probs = torch.full((tokens, home), .5, dtype=torch.float32, device=device, requires_grad=True)
        x, w13, w2 = ((torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()
                      for shape in ((tokens, hidden), (home, hidden, 2 * intermediate), (home, intermediate, hidden)))
        inputs, upstream = (x, probs, w13, w2), torch.randn_like(x)
        numerics = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")
        for mode in ("push", "pull"):
            planner = HotReplicaPlanner()
            with closing(_expert(hidden, intermediate, home, home, planner, numerics=numerics,
                                 dispatch_mode=mode)) as op:
                reference = _train(op, ids, inputs, upstream)
                _check_replica_dump(op, inputs, ids, upstream, result_dir / f"{mode}-dump", rank, reference)
                with _capture_placements() as placements, profiler.profile() as capture:
                    observed = _train(op, ids, inputs, upstream)
                _compare(observed, reference)
                trace = capture.export_chrome_trace(result_dir / f"{mode}-rank{rank}-trace.json")
                _check_replica_trace(trace, rank, placements[0].copies.tolist(), home)
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["placements"] == owner.statistics["fp32_band_bindings"] == 4
        _receipt(rank)


def _check_checkpoint_placement(op, dispatch_mode, layout):
    """Check the active protocol and keep the bank for the close assertion."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    assert owner.statistics["invocations"] == owner.statistics["placements"] == 2
    assert owner.pool is not None, "The hot route must admit a replica"
    assert owner.pool.statistics["fused_gradient_returns"] == 1
    spec = owner.parent.spec
    assert (spec.dispatch_mode, spec.transport_engine, spec.expert_weight_layout) == (dispatch_mode, "mte", layout)
    assert spec.compact_pull == (dispatch_mode == "pull")
    return owner.pool


def test_placement_checkpoint_and_close():
    """Verify default-cost placement, checkpoint gradients and resource cleanup."""
    dispatch_mode = os.environ.get("HOT_REPLICA_DISPATCH_MODE", "push")
    layout = os.environ.get("HOT_REPLICA_WEIGHT_LAYOUT", "EIO")
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)
        # This large hot route crosses the default cost gate without overriding policy.
        tokens, hidden, intermediate = 12288, 5120, 1792
        def sample(*dims: int) -> torch.Tensor:
            """Create deterministic BF16 samples on the local NPU."""
            return torch.randn(*dims, dtype=torch.bfloat16, device=device) * 0.02
        x = sample(tokens, hidden)
        probs = torch.rand(tokens, 2, device=device).softmax(-1)
        weights = (sample(4, hidden, 2 * intermediate), sample(4, intermediate, hidden))
        if layout == "EOI":
            weights = tuple(weight.transpose(1, 2).contiguous() for weight in weights)
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        upstream = sample(tokens, hidden)
        leaves = tuple(v.requires_grad_() for v in (x, probs, *weights))
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
        with closing(_expert(hidden, intermediate, 4, 2, numerics=numerics)) as ordinary:
            reference = tuple(t.detach().cpu() for t in _train(ordinary, ids, leaves, upstream))
        selective = os.environ.get("HOT_REPLICA_SELECTIVE") == "1"
        recompute = MegaMoeRecomputeOptions(activation=selective, permute=selective)
        with closing(_expert(hidden, intermediate, 4, 2, HotReplicaPlanner(), recompute=recompute,
                             numerics=numerics, dispatch_mode=dispatch_mode)) as op:
            def _run(h, p, w13, w2):
                return op(h, ids, p, expert_weights=(w13, w2))

            out = checkpoint(_run, *leaves, use_reentrant=True)
            out.backward(upstream)
            observed = tuple(t.detach().cpu() for t in (out, *(value.grad for value in leaves)))
            _compare(observed, reference, rtol=.02, atol=.002)
            pool = _check_checkpoint_placement(op, dispatch_mode, layout)
            del out
        assert pool.closed
        _receipt(rank, dispatch_mode=dispatch_mode, layout=layout, placements=2)


class _SourceLocalPlanner(BasePlanner):
    """Place source one's rows on a guest while keeping source zero at home."""

    def __init__(self) -> None:
        """Start in the mode that exercises a remote expert."""
        self.mode = "guest"

    def plan(self, request: PlacementRequest) -> ExpertPlacement | None:
        """Select identical quotas, the empty plan or an intentionally inconsistent plan."""
        if self.mode == "none" or (self.mode == "disagree" and request.rank == 0):
            return None
        tokens = request.counts_by_source[0][0]
        assert request.counts_by_source == ((tokens, 0, 0, 0),) * 2
        # Destination order is home x 2, then the single guest, on each rank.
        return ExpertPlacement(((-1,), (0,)), ((tokens, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, tokens)))


def test_host_replica_training():
    """Check custom quota agreement, ordinary fallback and owner gradients on both transfers."""
    with _ep() as (rank, device):
        torch.manual_seed(1906 + rank)
        dispatch = os.environ.get("HOT_REPLICA_DISPATCH_MODE", "push")
        tokens, hidden, width = 512, 512, 256
        ids = torch.zeros((tokens, 1), dtype=torch.int32, device=device)
        x, w1, w2 = ((torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()
                     for shape in ((tokens, hidden), (2, hidden, 2 * width), (2, width, hidden)))
        probs = torch.rand(tokens, 1, device=device, requires_grad=True)
        inputs, upstream = (x, probs, w1, w2), torch.randn_like(x)
        with closing(_expert(hidden, width, 2, 1, dispatch_mode=dispatch)) as ordinary:
            reference = tuple(t.detach().cpu() for t in _train(ordinary, ids, inputs, upstream))
        planner = _SourceLocalPlanner()
        with closing(_expert(hidden, width, 2, 1, planner, dispatch_mode=dispatch)) as op:
            for mode in ("guest", "none", "disagree", "guest"):
                planner.mode = mode
                if mode == "disagree":
                    with pytest.raises(ValueError, match="differs across EP ranks"):
                        _train(op, ids, inputs, upstream)
                else:
                    actual = tuple(t.detach().cpu() for t in _train(op, ids, inputs, upstream))
                    _compare(actual, reference, rtol=.02, atol=.002)
                    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                    assert (owner.bounded.geometry is None) == (mode == "none")
            geometry = owner.bounded.geometry
            assert len(owner.rank_nodes) == 2 and geometry.owners == ((-1,), (0,))
            assert geometry.width == 1 and geometry.peak == tokens
            assert geometry.owner_rows == ((tokens, 0) if rank == 0 else (0, 0))
            assert torch.equal(geometry.lower(x, ids, None).virtual_ids, torch.full_like(ids, rank * 5))
            assert owner.statistics["invocations"] == 3 and owner.pool is not None
            counts = torch.tensor([tokens, 0, 0, 0], dtype=torch.int32, device=device)
            _check_checkpoint_count_rejections(op, inputs, ids, counts, rank, host=True)
            _compare(_train(op, ids, inputs, upstream), tuple(value.to(device) for value in reference),
                     rtol=.02, atol=.002)
        _receipt(rank, dispatch=dispatch, host_placements=2)


def test_nonreentrant_checkpoint_replay():
    """Compare non-reentrant replay with and without a supplied logical histogram."""
    with _ep() as (rank, device):
        torch.manual_seed(817 + rank)
        tokens, hidden, intermediate = 1024, 512, 256
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * .02
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        counts = torch.tensor([tokens, tokens] + [0] * 6, dtype=torch.int32, device=device)
        probs = torch.rand(tokens, 2, device=device).softmax(-1)
        weights = tuple(torch.randn(shape, dtype=torch.bfloat16, device=device) * .02
                        for shape in ((4, hidden, 2 * intermediate), (4, intermediate, hidden)))
        upstream = torch.randn_like(x)
        reference = None
        for supplied in (None, counts):
            with closing(_expert(hidden, intermediate, 4, 2, HotReplicaPlanner())) as op:
                def _run(h, p, w1, w2, *, expert=op, histogram=supplied):
                    return expert(h, ids, p, expert_weights=(w1, w2), tokens_per_expert=histogram)

                leaves = tuple(t.detach().requires_grad_() for t in (x, probs, *weights))
                out = checkpoint(_run, *leaves, use_reentrant=False)
                observed = tuple(t.detach().cpu() for t in (out, *torch.autograd.grad(out, leaves, upstream)))
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                # Non-reentrant checkpoint may stop at its last saved tensor
                # before record_submission. Check both plans and their actual
                # weight bindings independently of the Python forward return.
                assert owner.statistics["invocations"] == 2 and owner.pool is not None
                assert owner.pool.statistics["device_publications"] >= 2
                del out
                if supplied is None:
                    reference = observed
                else:
                    _compare(observed, reference)
                    _check_checkpoint_count_rejections(op, (x, probs, *weights), ids, counts, rank)
        _receipt(rank, route_invocations_per_graph=2)


def test_frozen_expert_input_gradients():
    """Compare the live BF16 graph, including router and upstream attention gradients."""
    with _ep() as (rank, device):
        _compare_frozen_gradients(rank, device)


def _check_frozen_graph(observed, reference, full, frozen, candidate_trace):
    """Prove the zero-dW path and compare its gradients with the full graph."""
    _compare(observed, reference)
    assert full["weight_gradients"] and full["allocated_dw_bytes"] > 0
    assert full["tasks"]["w1_grad"] and full["tasks"]["w2_grad"]
    assert not frozen["weight_gradients"] and frozen["allocated_dw_bytes"] == 0
    assert "w1_grad" not in frozen["tasks"] and "w2_grad" not in frozen["tasks"]
    assert not any(name in ("W1Grad", "W2Grad") or name.startswith("ReplicaDW")
                   for name in candidate_trace)


def _compare_frozen_gradients(rank, device):
    """Use identical attention inputs for the full and input-only graphs."""
    output_dir = Path(os.environ["HOT_REPLICA_TEST_RESULTS"])
    torch.manual_seed(831 + rank)
    length, heads, width, intermediate, home = 256, 8, 64, 256, 2
    hidden = heads * width
    attention = tuple(
        torch.randn(1, heads, length, width, dtype=torch.bfloat16, device=device) * .2
        for _ in range(3)
    )
    weights = tuple(torch.randn(shape, dtype=torch.bfloat16, device=device) * .02
                    for shape in ((home, hidden, 2 * intermediate), (home, intermediate, hidden)))
    probability = torch.rand(length, 2, device=device).softmax(-1)
    upstream = torch.randn(length, hidden, dtype=torch.bfloat16, device=device)
    real_launch = autograd._launch_backward_kernel  # pylint: disable=protected-access

    def _case(replica, empty, before_fc2):
        tokens = 0 if empty and rank == 0 else length
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        planner = HotReplicaPlanner() if replica else None
        op = MegaMoeExperts(
            hidden_size=hidden, intermediate_size=intermediate, num_experts=2 * home, top_k=2,
            ep_group=dist.group.WORLD, routing_options=MegaMoeRoutingOptions(planner=planner) if replica else None,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2),
        )

        def _run(enabled, mixed=False):
            q, k, v = (value.detach().requires_grad_() for value in attention)
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)  # pylint: disable=not-callable
            x = x.transpose(1, 2).reshape(length, hidden)[:tokens]
            prob = probability[:tokens].detach().requires_grad_()
            w1 = weights[0].detach().requires_grad_(mixed or not enabled)
            w2 = weights[1].detach().requires_grad_(not enabled)
            launches = []

            def _recorded(plan, saved, source, execution, **options):
                stages = {node.name: node.task_num for node in plan.backward_graph.topological_sort()}
                partials = execution.intermediates
                launches.append({"weight_gradients": plan.weight_gradients, "tasks": stages,
                                     "allocated_dw_bytes": sum(
                                         t.nbytes for t in (partials.grad_weight1, partials.grad_weight2)
                                         if t is not None)})
                return real_launch(plan, saved, source, execution, **options)

            def _experts(rows, scores, gate, down):
                return op(rows, ids, scores, expert_weights=(gate, down))

            leaves = (x, prob, q, k, v)
            label = f"rank{rank}-{replica}-{empty}-{before_fc2}-{enabled}-{mixed}"
            dist.barrier()
            print(f"Start {label}", flush=True)
            with (patch.object(autograd, "_launch_backward_kernel", side_effect=_recorded),
                  profiler.profile() as capture):
                out = checkpoint(_experts, x, prob, w1, w2, use_reentrant=False)
                grads = torch.autograd.grad(out, (*leaves, w1) if mixed else leaves, upstream[:tokens])
            print(f"Complete {label}", flush=True)
            dist.barrier()
            trace = capture.export_chrome_trace(output_dir / f"{label}.json")
            events = trace["traceEvents"]
            backward = [event["name"] for event in events
                        if event.get("args", {}).get("direction") == "backward"]
            assert len(launches) == 1
            return tuple(t.detach() for t in (out, *grads)), launches[0], backward

        try:
            reference, full, baseline_trace = _run(False)
            observed, frozen, candidate_trace = _run(True)
            _check_frozen_graph(observed, reference, full, frozen, candidate_trace)
            if replica:
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["invocations"] == 4
                assert owner.pool.statistics["fused_gradient_returns"] == 1
            if not replica and not empty:
                _, mixed_plan, _ = _run(True, mixed=True)
                assert mixed_plan["weight_gradients"] and mixed_plan["allocated_dw_bytes"] > 0
            return {"replica": replica, "source_rows": tokens, "probabilities_before_fc2": before_fc2,
                    "full": full, "frozen": frozen, "baseline_trace": sorted(set(baseline_trace)),
                    "frozen_trace": sorted(set(candidate_trace)), "bitwise": True}
        finally:
            op.close()

    cases = ((False, False, False), (True, False, True), (True, True, False))
    reports = [_case(*case) for case in cases]
    (output_dir / f"rank{rank}-frozen-experts.json").write_text(json.dumps(reports, indent=2))


def _check_checkpoint_count_rejections(op, inputs, ids, counts, rank, *, host=False):
    """Reject rank-local counts errors before planning a replacement route."""
    placement = op._resource_group.resources.placement  # pylint: disable=protected-access
    calls, before = 0, placement.statistics["invocations"]
    leaves = tuple(value.detach().requires_grad_() for value in inputs)

    def _run(hidden, probs, w1, w2):
        nonlocal calls
        calls += 1
        local_counts = counts[:-1] if rank == 1 and calls == 2 else counts
        return op(hidden, ids, probs, expert_weights=(w1, w2), tokens_per_expert=local_counts)

    options = {"context_fn": ReplayCheckpoint(lambda: 1).contexts} if host else {}
    output = checkpoint(_run, *leaves, use_reentrant=False, **options)
    with pytest.raises(ValueError, match="tokens_per_expert"):
        torch.autograd.grad(output, leaves, torch.ones_like(output))
    assert calls == 2 and placement.statistics["invocations"] == before + 1


def _shadow_ids(placement, ids, rank, home):
    """Independently assign stable source occurrences to the measured physical counts."""
    owners = placement.copies.tolist()
    width = home + placement.borrowed_capacity
    logical = ids.cpu().reshape(-1)
    result = torch.full_like(logical, -1)
    counts = placement.counts_by_source[rank].tolist()
    for expert in logical.unique().tolist():
        matching = torch.where(logical == expert)[0]
        destinations = [expert // home * width + expert % home]
        destinations.extend(peer * width + home + slot for peer, row in enumerate(owners)
                            for slot, value in enumerate(row) if expert == value)
        offset = 0
        for dest in destinations:
            size = counts[dest]
            result[matching[offset:offset + size]] = dest
            offset += size
        assert offset == len(matching)
    assert torch.all(result >= 0)
    return result.reshape_as(ids).to(ids.device)


def _check_split_weight_gradients(geometry, rank, inputs, ids, upstream, dtype, observed):
    """Run the same physical expert partition without HotReplica, then merge the local partials."""
    hidden, probs, *weights = inputs
    owners = geometry.copies.tolist()
    ranks = len(owners)
    home = weights[0].shape[0]
    virtual_ids = _shadow_ids(geometry, ids, rank, home)
    copies = owners[rank]

    def gather(tensor: torch.Tensor) -> list[torch.Tensor]:
        """Gather matching physical slot tensors from each EP rank."""
        peers = [torch.empty_like(tensor) for _ in range(ranks)]
        dist.all_gather(peers, tensor.contiguous())
        return peers

    operands = []
    for weight in weights:
        roots = gather(weight.detach())
        guests = [roots[expert // home][expert % home] if expert >= 0 else torch.zeros_like(weight[0])
                  for expert in copies]
        operands.append(torch.cat((weight.detach(), torch.stack(guests))).requires_grad_())
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype=dtype)
    shadow = _expert(hidden.shape[1], weights[1].shape[1], home + geometry.borrowed_capacity,
                     ids.shape[1], numerics=numerics)
    try:
        with capture_bf16_weight_grads() as observations:
            out = shadow(hidden, virtual_ids, probs, expert_weights=tuple(operands))
            torch.autograd.grad(out, operands, upstream)
        (partials,) = observations
        for actual, partial in zip(observed, partials, strict=True):
            assert partial.dtype == (torch.bfloat16 if dtype is None else torch.float32)
            peers = gather(partial)
            merged = peers[rank][:home].float()
            for peer, row in zip(peers, owners, strict=True):
                for slot, expert in enumerate(row):
                    if expert >= 0 and expert // home == rank:
                        merged[expert % home].add_(peer[home + slot].float())
            torch.testing.assert_close(actual, merged.to(actual.dtype).cpu(), rtol=0, atol=0)
    finally:
        shadow.close()


def _wide_route_ids(tokens, home, top_k, rank, device):
    """Force eight guests and one split with rows on both owner and guest."""
    rows = torch.arange(tokens, dtype=torch.int32).unsqueeze(1)
    ids = (rows + torch.arange(top_k, dtype=torch.int32)) % home
    if rank == 1:
        # Shift one aligned block from expert 0 to expert 8. The eighth
        # guest must split an expert without exceeding the exact limit.
        ids[:64 * home:home, 0] = top_k
    return ids.to(device)


def _check_wide_binding(op, geometry, rank, home, peak, dtype):
    """Require both the forced token split and the configured physical return protocol."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    counts = geometry.counts_by_source.sum(0).view(2, -1)
    assert geometry.borrowed_capacity == 8 and counts.sum(1).max().item() == peak
    if rank == 0:
        assert any(counts[0, expert] > 0 for expert in geometry.copies[1].tolist() if expert >= 0)
    protocol, records_per_expert = ("bf16_band", 2) if dtype is None else ("fp32_band", 3)
    assert owner.statistics["placements"] == owner.statistics[f"{protocol}_bindings"] == 1
    assert owner.pool.bank_experts == records_per_expert * home
    assert owner.pool.statistics["fused_gradient_returns"] == 1
    return geometry, protocol


def test_wide_placement_and_hard_receive_limit():
    """Force eight guest slots and an exact physical receive limit."""
    tokens, hidden, intermediate, home, top_k = 2048, 512, 256, 16, 8
    receipts = []
    with _ep() as (rank, device):
        torch.manual_seed(713 + rank)
        ids = _wide_route_ids(tokens, home, top_k, rank, device)
        x = (torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) * .02).requires_grad_()
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        weights = tuple((torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()
                        for shape in ((home, hidden, 2 * intermediate), (home, intermediate, hidden)))
        upstream = torch.randn_like(x)
        inputs = x, probs, *weights
        references = {}
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
        with closing(_expert(hidden, intermediate, home, top_k, numerics=numerics)) as ordinary:
            home_reference = tuple(t.detach().cpu() for t in _train(ordinary, ids, inputs, upstream))
        for mode, (slots, dtype) in product(("push", "pull"), ((8, None), (8, "float32"))):
            planner = HotReplicaPlanner(replica_slots_per_rank=slots)
            numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype=dtype)
            with closing(_expert(hidden, intermediate, home, top_k, planner, numerics=numerics,
                                 device_route_receive_factor=1.0, dispatch_mode=mode,
                                 capacity_growth_factor=1.0, initial_capacity_factor=2.5)) as op:
                with _capture_placements() as placements:
                    received = tuple(t.detach().cpu() for t in _train(op, ids, inputs, upstream))
                _compare(received, home_reference, rtol=.02, atol=.002)
                geometry, protocol = _check_wide_binding(op, placements[0], rank, home, tokens * top_k, dtype)
                if dtype not in references:
                    _check_split_weight_gradients(
                        geometry, rank, inputs, ids, upstream, dtype, received[-2:])
                    references[dtype] = received
                else:
                    _compare(received, references[dtype])
                receipts.append({"mode": mode, "protocol": protocol, "actual_slots": geometry.borrowed_capacity,
                                 "peak_rows": tokens * top_k, "fused_returns": 1})
        _receipt(rank, placements=receipts)


def test_compact_replica_backward():
    """Check that EP8 compact backward completes and matches dense execution without replicas."""
    tokens, hidden, intermediate, home, top_k = 8192, 2560, 768, 64, 8
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)

        # Start with one expert per rank. Redirect 3/4 of rank 0's routes to four hot
        # experts on rank 3. The offset keeps the two rank 3 choices distinct.
        rows = torch.arange(tokens) + rank
        ids = home * torch.arange(top_k) + rows[:, None] % home
        hot_rows = 3 * tokens // 4
        ids[:hot_rows, 0] = 3 * home + (rows[:hot_rows] + 1) % 4
        ids = ids.to(device, dtype=torch.int32)

        def _sample(*shape):
            return (torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()

        x = _sample(tokens, hidden)
        upstream = torch.randn_like(x) * .02
        w13 = _sample(home, hidden, 2 * intermediate)
        w2 = _sample(home, intermediate, hidden)
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        inputs = x, probs, w13, w2

        shape = hidden, intermediate, home, top_k
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
        with closing(_expert(*shape, planner=HotReplicaPlanner(), numerics=numerics, dispatch_mode="push")) as op:
            output = op(x, ids, probs, expert_weights=(w13, w2))
            torch.npu.synchronize()
            placement = op._resource_group.resources.placement  # pylint: disable=protected-access
            assert placement.statistics["fp32_band_bindings"] == 1
            print(f"Rank {rank} completed HotReplica forward, starting backward", flush=True)
            gradients = torch.autograd.grad(output, inputs, upstream)
            torch.npu.synchronize()

            dense = MegaMoeSchedulerOptions(lowering="dense")
            with closing(_expert(*shape, numerics=numerics, dispatch_mode="push", scheduler=dense)) as reference:
                expected = _train(reference, ids, inputs, upstream)
                _compare((output, *gradients), expected, rtol=.02, atol=.002)
        _receipt(rank, compact=True, partial="float32", root="bfloat16")


def test_multirank_weight_publication_and_gradient_return():
    """Compare home execution to repeated cross-rank replicated execution (supports SSH_STORE_PORT)."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    timeout = timedelta(seconds=300)
    if port := os.environ.get("SSH_STORE_PORT"):
        store = dist.TCPStore("127.0.0.1", int(port), world_size=None, is_master=False, timeout=timeout)
        dist.init_process_group("hccl", store=store, rank=int(os.environ["RANK"]),
                                world_size=int(os.environ["WORLD_SIZE"]), timeout=timeout)
    else:
        dist.init_process_group("hccl", timeout=timeout)
    device = torch.device("npu", local_rank)
    try:
        assert dist.get_world_size() == 2
        ep_group = dist.new_group(ranks=(1, 0))
        rank, global_rank = dist.get_rank(ep_group), dist.get_rank()
        planner = HotReplicaPlanner(replica_slots_per_rank=1)
        options = {"group": ep_group, "capacity_growth_factor": 1.0, "initial_capacity_factor": 2.5,
                   "numerics": MegaMoeNumericsOptions(apply_probs_before_fc2=True)}
        results = []
        with (closing(_expert(512, 256, 2, 1, **options)) as home,
              closing(_expert(512, 256, 2, 1, planner, device_route_receive_factor=1.0, **options)) as replica):
            for round_index in range(3):
                gen = torch.Generator(device="cpu").manual_seed(519 + rank)
                x = (torch.randn((256, 512), generator=gen) * 0.02).to(device=device, dtype=torch.bfloat16)
                x.requires_grad_()
                weights = tuple(
                    (torch.randn(shape, generator=gen) * 0.02 + round_index * 0.001)
                    .to(device=device, dtype=torch.bfloat16).requires_grad_()
                    for shape in ((2, 512, 512), (2, 256, 512))
                )
                probs = torch.ones((256, 1), dtype=torch.float32, device=device, requires_grad=True)
                ids = torch.zeros((256, 1), dtype=torch.int32, device=device)
                upstream = torch.randn((256, 512), generator=gen).to(device=device, dtype=torch.bfloat16)
                inputs = (ids, (x, probs, *weights), upstream)
                with _capture_placements() as placements:
                    _compare(_train(replica, *inputs), _train(home, *inputs), rtol=.02, atol=.002)
                placement = replica._resource_group.resources.placement  # pylint: disable=protected-access
                assert placement.pool is not None and placement.statistics["placements"]
                owners = tuple(map(tuple, placements[0].copies.tolist()))
                assert owners == ((-1,), (0,)) and placement.pool.statistics.get("fused_gradient_returns", 0) > 0
                shmem_rank, shmem_size = load_native_extension("_hot_replica_shared_bridge").runtime_state()
                assert (shmem_rank, shmem_size) == (rank, 2), (rank, shmem_rank, shmem_size)
                nodes = placement.nodes
                results.append({
                    "ep_rank": rank, "global_rank": global_rank, "shmem_pe": shmem_rank, "world_size": shmem_size,
                    "rank_nodes": nodes, "guest_owners": owners, "remote_edge": nodes[0] != nodes[1],
                    "execution_modes": dict(placement.statistics), "bank_statistics": dict(placement.pool.statistics),
                })
            torch.npu.synchronize()
        result = {"ep_rank": rank, "global_rank": global_rank, "rounds": results}
        (Path(os.environ["HOT_REPLICA_TEST_RESULTS"]) / f"rank-{global_rank}.json").write_text(
            json.dumps(result, indent=2) + "\n")
        print("HOT_REPLICA_MULTIRANK_RESULT " + json.dumps(result), flush=True)
        dist.destroy_process_group(ep_group)
    finally:
        dist.destroy_process_group()


def _check_indexed_joint(primary, banks, leaves, upstream, expected, gradients):
    """Check post-FC2 weighting for both banks against ordinary expert calls."""
    for direction in ("push", "pull"):
        with closing(JointMegaMoeExperts(primary, indexed_dispatch=direction)) as combined:
            actual = combined(**banks)
            observed = torch.autograd.grad(actual, leaves, upstream)
            # Indexed reduction can change the order of BF16 accumulation.
            for value, ref in zip((*actual, *observed), (*expected, *gradients), strict=True):
                error = (value.float() - ref.float()).norm()
                assert error <= 0.02 * ref.float().norm(), direction


def _check_joint_layout(primary, banks, leaves, upstream, expected, gradients):
    """Compare owned replay with two independent banks for both kinds of Push."""
    for mode in ("baseline", "sort", "mapping", "indexed"):
        indexed = mode == "indexed"
        ticket = JointReplay(reuse_indexed_layout=indexed, push_replay="baseline" if indexed else mode)
        print("Joint replay mode", mode, flush=True)
        joint = JointMegaMoeExperts(
            primary, indexed_dispatch="push" if indexed else None, indexed_split=512,
            compact_transport=indexed, separate_replay_receive=True, integrated_output=True,
            forward_push_out=mode == "mapping")
        with closing(joint):
            actual, observed = _checkpoint_joint(ticket, joint, banks, leaves, upstream)
            for value, ref in zip((*actual, *observed), (*expected, *gradients), strict=True):
                assert (value.float() - ref.float()).norm() <= 0.02 * ref.float().norm(), mode


def _checkpoint_joint(ticket, joint, banks, leaves, upstream):
    """Run real callbacks with explicit activation replay and frozen dW disabled."""
    events = []

    def _run(**values):
        return joint(**values, checkpoint=ticket, overlap=lambda: events.append(("overlap", ticket.replay)),
                     wait=lambda: events.append(("wait", ticket.replay)))

    with torch.utils.checkpoint.set_checkpoint_early_stop(False):
        actual = checkpoint(_run, **banks, use_reentrant=False, context_fn=ticket.contexts)
        assert ticket.push_claimed == (ticket.push_replay == "mapping")
        observed = torch.autograd.grad(actual, leaves, upstream)
        assert ticket.push_claimed == (ticket.push_replay in ("mapping", "sort"))
    assert events == [("overlap", False), ("wait", False), ("overlap", True), ("wait", True)]
    assert ticket.indexed == joint.indexed and ticket.separate_receive
    if ticket.indexed:
        assert ticket.fused
    return actual, observed


def _piecewise_reference(x, scores, first, second, parameters):
    """Use independent dense FP32 derivatives with BF16 projection boundaries."""
    def _limit(values, threshold):
        if threshold <= 0:
            return values
        clipped = values.clamp(-threshold, threshold)
        return clipped + threshold * ((values - clipped) / threshold).tanh()

    gate, up = (x.float() @ first[0].float().T).bfloat16().float().chunk(2, -1)
    limited_gate = _limit(gate, parameters.beta)
    act = (torch.nn.functional.silu(limited_gate) * _limit(up, parameters.linear_beta)).bfloat16()
    y = (act.float() @ second[0].float().T).bfloat16()
    return (scores * y.float()).bfloat16()


def _piecewise_inputs(width):
    """Cover the fast, sparse gate, dense gate and saturated up cases, including partial tiles."""
    rows, hidden = 257, 512
    x = torch.ones(rows, hidden, dtype=torch.bfloat16)
    x[32:64, 0] = 7
    x[64:96, :256] = 9
    x[96:128, :256] = -6
    x[128:160, 256:] = 31
    x[160:192, 256:] = -39
    x[192:224, :256], x[192:224, 256:] = 6, 29
    x[224:, :256], x[224:, 256:] = -4, 25
    first = torch.zeros(2, 2 * width, hidden, dtype=torch.bfloat16)
    second = torch.zeros(2, hidden, width, dtype=torch.bfloat16)
    cols = torch.arange(width)
    first[0, cols, cols % 256] = 1
    first[0, width + cols, 256 + cols % 256] = 1
    # Select both sides of every tile boundary, including the last column.
    sample = torch.linspace(0, width - 1, hidden).long()
    second[0, torch.arange(hidden), sample] = 1
    scores = torch.full((rows, 1), .5)
    return x, scores, first, second


def _piecewise_layer(width, activation, indexed):
    """Exercise the ordinary and explicitly preweighted execution paths."""
    if not indexed:
        return _expert(512, width, 2, 1, dispatch_mode="push", activation=activation)
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32",
                                     token_reduction="default")
    return _expert(512, width, 2, 1, HotReplicaPlanner(replica_slots_per_rank=1),
                   activation=activation, numerics=numerics, dispatch_mode="push", indexed_bf16=True,
                   fuse_route_metadata=True, route_mode="bounded_device", device_route_token_bound=512,
                   dispatch_split=512, combine_split=512, device_route_receive_factor=1.25)


def _check_piecewise(rank, device, width, beta, linear_beta, indexed=False):
    """Record relative errors and per-rank digests on each projection layout."""
    activation = SiTUGLUParameters(beta=beta, linear_beta=linear_beta, piecewise=True)
    data = _piecewise_inputs(width)
    leaves = tuple(t.requires_grad_() for t in data)
    value = _piecewise_reference(*leaves, activation)
    upstream = torch.full_like(value, .25)
    expected = (value,) + torch.autograd.grad(value, leaves, upstream)
    ids = torch.full((value.shape[0], 1), rank * 2, dtype=torch.int32, device=device)
    inputs = tuple(t.detach().to(device).requires_grad_() for t in data)
    with closing(_piecewise_layer(width, activation, indexed)) as ordinary:
        actual = tuple(t.detach().cpu() for t in _train(ordinary, ids, inputs, upstream.to(device)))
    hashes, errors = {}, {}
    for name, observed, ref in zip(("output", "dx", "dp", "dw1", "dw2"), actual, expected, strict=True):
        error = (observed.float() - ref.float()).norm()
        errors[name] = float(error / ref.float().norm())
        hashes[name] = hashlib.sha256(observed.contiguous().view(torch.uint8).numpy()).hexdigest()
        assert torch.isfinite(observed).all() and errors[name] <= .02, (name, errors)
    return {"width": width, "gate": beta, "up": linear_beta, "errors": errors, "hashes": hashes}


def test_piecewise_expert_gradients():
    """Compare both slopes, partial rows, column tails and disabled up limiting to dense CPU autograd."""
    with _ep() as (rank, device):
        cases = [(1408, 4., 25.), (1408, 2., 7.), (512, 2., 0.), (1088, 3., 9.), (2112, .5, 2.)]
        _receipt(rank, results=[_check_piecewise(rank, device, *case) for case in cases])


def test_indexed_piecewise_expert_gradients():
    """Check direct EOI binding with FP32 preweighting on packed and tiled projections."""
    with _ep() as (rank, device):
        results = [_check_piecewise(rank, device, width, 4., 25., indexed=True) for width in (1408, 1088)]
        _receipt(rank, results=results)


def test_joint_expert_banks():
    """Exercise both projection address sets, gradients, replica returns and recompute."""

    with _ep() as (rank, device):
        torch.manual_seed(753 + rank)
        hidden, intermediate, home, k = 512, 256, 2, 2

        def _make_bank(rows, train):
            def _sample(*shape, grad=True):
                return (torch.randn(*shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_(grad)

            weights = (_sample(home, 2 * intermediate, hidden, grad=train),
                       _sample(home, hidden, intermediate, grad=train))
            ids = torch.arange(k, device=device, dtype=torch.int32).expand(rows, k).contiguous()
            if not train:
                ids = ids + home
            probs = torch.rand(rows, k, device=device).softmax(-1).requires_grad_()
            return _sample(rows, hidden), ids, probs, weights

        cases = tuple(product(("home", "legacy", "exact", "device"), (False, True)))
        for mode, before_fc2 in cases:
            replicated = mode != "home"
            bounded = mode == "device"
            numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2)
            x1, ids1, probs1, weights = _make_bank(512, True)
            x2, ids2, probs2, frozen = _make_bank(0 if before_fc2 and rank == 0 else 127 + rank, False)
            planner = HotReplicaPlanner() if replicated else None
            options = {"device_route_receive_factor": 1.10} if replicated else {}
            if bounded:
                options.update(route_mode="bounded_device", device_route_token_bound=640,
                               device_route_receive_factor=1.60)
            leaves = (x1, probs1, *weights, x2, probs2)
            grad = (torch.randn_like(x1), torch.randn_like(x2))
            with closing(_expert(hidden, intermediate, home, k, dispatch_mode="push", numerics=numerics)) as plain:
                expected = (plain(x1, ids1, probs1, expert_weights=weights),
                            plain(x2, ids2, probs2, expert_weights=frozen))
                gradients = torch.autograd.grad(expected, leaves, grad)
            primary = _expert(hidden, intermediate, home, k, planner, dispatch_mode="push",
                              numerics=numerics, legacy=mode == "legacy", **options)
            with closing(primary) as op, closing(JointMegaMoeExperts(op)) as combined:
                banks = {"trainable": (x1, ids1, probs1, weights), "frozen": (x2, ids2, probs2, frozen)}
                if bounded:
                    with torch.no_grad():
                        combined(**banks)
                with _reject_route_readback() if bounded else nullcontext():
                    with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                        actual = checkpoint(combined, **banks, use_reentrant=False)
                    observed = torch.autograd.grad(actual, leaves, grad)
                assert all(w.grad is None for w in frozen)
                owner = combined._resource_group.resources.placement  # pylint: disable=protected-access
                if replicated:
                    assert owner.statistics["invocations"] == (3 if bounded else 2)
                _compare(actual, expected)
                _compare(observed[:2] + observed[4:], gradients[:2] + gradients[4:])
                if replicated:
                    pool = op._resource_group.resources.placement.pool  # pylint: disable=protected-access
                    assert pool.statistics["device_publications"] >= 2
                    assert pool.statistics["fused_gradient_returns"] == 1
                    _compare(observed[2:4], gradients[2:4], atol=2e-4, rtol=2e-2)
                else:
                    _compare(observed[2:4], gradients[2:4])
                if bounded and not before_fc2:
                    _check_indexed_joint(op, banks, leaves, grad, expected, gradients)
                    _check_joint_layout(op, banks, leaves, grad, expected, gradients)
        _receipt(rank, replica_preweight=cases, recompute=True)


if __name__ == "__main__":
    test_placement_checkpoint_and_close()

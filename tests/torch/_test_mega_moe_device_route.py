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
"""Real-device bounded metadata and equal-input BF16/MXFP8 training checks."""
import os
import json
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, SwiGLUParameters, shmem
from hyper_multicore.experimental import (
    CubeScheduleOptions, HotReplicaPlanner, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    MoonEPPlanner, PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore._loader import query_npu_arch
from hyper_multicore._device import device_ub_bytes
from hyper_multicore.modules.mega_moe import configuration
from hyper_multicore.modules.mega_moe.indexed import backend as mx_backend
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import MXPlacementResources
from hyper_multicore.modules.mega_moe.hot_replica.device_route import DeviceReplicaRoute
from hyper_multicore.modules.mega_moe.route import (
    RouteMetadata,
    _INVALID_WEIGHT_MASK,
    _PendingDeviceRoute,
    _align_capacity,
    _compute_route_metadata,
    _unpack_route_offsets,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, _device_route_capacity
from hyper_multicore.torch import ops
from tests.common.multicore._mega_moe_utils import (
    mxfp8_test_device_supported, start_shmem_lifetime, write_evidence,
)
from tests.common.multicore.owned_mega_moe import OwnedMegaMoeExperts
from tests.torch._test_mega_moe_dynamic_tokens import (
    _assert_close, _check_gradients, _forward, _inputs, _rounded_oracle, _weights,
)
from tests.torch._test_mega_moe_mxfp8_bitwise import _outputs_and_grads, _quantize, _weight_root


def _assert_metadata_equal(actual, expected, hidden_size):
    """Compare row and element views against the current counts."""
    fields = ('dispatch_src_off', 'dispatch_target_off', 'dispatch_size', 'combine_src_off',
              'combine_target_off', 'combine_size', 'group_list')
    for unit in sorted({1, hidden_size}):
        found, target = actual.for_kernel(unit), expected.for_kernel(unit)
        for name in fields:
            torch.testing.assert_close(getattr(found, name).cpu(), getattr(target, name), rtol=0, atol=0)


def test_shared_metadata_entries():
    """Compare exact, summary and bounded entries with the same count oracle."""
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    device = torch.device('npu', torch.npu.current_device())
    if query_npu_arch(device.index) == 2201:
        _check_mapped_command(device)
    checked = []
    for ep, experts, tokens, topk in ((1, 3, 17, 2), (2, 2, 17, 2), (2, 4, 128, 2), (2, 32, 17, 2),
                                      (3, 3, 17, 2), (2, 6, 129, 2), (3, 21, 127, 3),
                                      (2, 12, 4096, 8), (4, 24, 4096, 8),
                                      (8, 48, 257, 8), (9, 54, 17, 3), (17, 17, 17, 3),
                                      (64, 384, 4096, 8)):
        for unequal in (False, True):
            lengths = [tokens + (peer % 3 if unequal else 0) for peer in range(ep)]
            counts = torch.stack([torch.bincount((torch.arange(n * topk) + peer * 13) % experts,
                                                minlength=experts).int()
                                  for peer, n in enumerate(lengths)])
            headers = torch.tensor([[0, n, 15] for n in lengths], dtype=torch.int32)
            # Exercise the actual row stride rather than assuming a packed table.
            padded = torch.full((ep, experts + 12), -99, dtype=torch.int32, device=device)
            padded[:, :experts + 3] = torch.cat((headers, counts), 1).to(device)
            payload = padded[:, :experts + 3]
            local = experts // ep
            received = counts.long().sum(0).reshape(ep, local)
            capacity = max(128, ((int(received.sum(1).max()) + 127) // 128) * 128)
            summary_expected = torch.tensor([
                [0, lengths[i], 15, int(counts[i].sum()), int(counts[i].min()), int(counts[i].max()),
                 int(received[i].sum()), int(bool((received[i] > 0).all()))] for i in range(ep)
            ], dtype=torch.int64)
            for hidden in (1, 5120):
                for rank in sorted({0, ep // 2, ep - 1}):
                    spec = MegaMoeSpec(local_num_tokens=lengths[rank], hidden_size=hidden,
                                       intermediate_size=1792, num_experts=experts, top_k=topk,
                                       initial_capacity_factor=None, receive_capacity=0,
                                       ep_size=ep, ep_group=None, rank_id=rank, num_cube_cores=24,
                                       auto_tokens=True, dispatch_mode='pull')
                    expected = _compute_route_metadata(counts[rank], counts, None, spec, capacity)
                    offsets, sizes = ops.route_offsets(payload[:, 3:], rank, device_ub_bytes(device.index), hidden)
                    exact = _unpack_route_offsets(offsets, sizes, spec, capacity)
                    offsets, sizes = ops.route_offsets(counts.to(device), rank, device_ub_bytes(device.index), hidden)
                    compact = _unpack_route_offsets(offsets, sizes, spec, capacity)
                    offsets, sizes, summary = ops.prepare_route(payload, rank, device_ub_bytes(device.index), hidden)
                    prepared = _unpack_route_offsets(offsets, sizes, spec, capacity)
                    torch.testing.assert_close(summary.cpu(), summary_expected, rtol=0, atol=0)
                    actual = [exact, compact, prepared]
                    if not unequal:
                        views = ops.bounded_route(payload, rank, device_ub_bytes(device.index), hidden,
                                                  capacity, tokens, topk)
                        elements = None if hidden == 1 else (hidden, RouteMetadata(*views[7:], capacity))
                        actual.append(RouteMetadata(*views[:7], capacity, _elements=elements))
                    for value in actual:
                        _assert_metadata_equal(value, expected, hidden)
                    checked.append({'ep': ep, 'hidden': hidden, 'unequal': unequal, 'rank': rank})
    output = Path(os.environ['HP_MEGA_MOE_EVIDENCE_DIR'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'shared-metadata.json').write_text(json.dumps(checked, indent=2))


def _balanced_ids(tokens, topk, peers, experts, shift=0):
    """Cycle over destinations before cycling the local expert within each."""
    slots = torch.arange(tokens * topk).reshape(tokens, topk) + shift
    local = experts // peers
    return ((slots % peers) * local + (slots // peers) % local).int()


def _assert_indexed_peer_staging(payload, counts, spec, capacity, ids):
    """Require one directory offset per peer and non-overlapping receive staging."""
    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.modules.mega_moe.workspace import indexed_route_words

    ep, rank, device = spec.ep_size, spec.rank_id, payload.device
    routes = ids.numel()
    begin, words = indexed_route_words(routes, ep)
    args = (payload, rank, device_ub_bytes(device.index), spec.hidden_size, capacity,
            spec.local_num_tokens, spec.top_k, ids.to(device),
            torch.arange(routes, dtype=torch.float32, device=device),
            torch.empty(routes, dtype=torch.int32, device=device))
    scratch = torch.empty(words, dtype=torch.int32, device=device)
    workers = 2 * spec.num_cube_cores
    with pytest.raises(RuntimeError, match='invalid indexed route operands'):
        ops.bounded_indexed_route(*args, scratch[:words - ep + spec.num_cube_cores], workers)
    ops.bounded_indexed_route(*args, scratch, workers)
    ordered = ids.argsort(stable=True)
    torch.testing.assert_close(args[-1].cpu(), ordered.argsort().int(), rtol=0, atol=0)
    records = scratch[begin:begin + 2 * routes].cpu().view(-1, 2)
    torch.testing.assert_close(records[:, 0], (ordered // spec.top_k).int(), rtol=0, atol=0)
    torch.testing.assert_close(records[:, 1].contiguous().view(torch.float32), ordered.float(), rtol=0, atol=0)
    first = rank * spec.local_experts
    rows = counts[:, first:first + spec.local_experts].sum(1)
    rows[rank] = 0  # Local Dispatch reads the original records.
    aligned_rows = (rows + 3) // 4 * 4
    expected_offsets = (aligned_rows.cumsum(0) - aligned_rows).int()
    torch.testing.assert_close(scratch[-ep:].cpu(), expected_offsets, rtol=0, atol=0)


def _check_mapped_command(device):
    """Verify the queue-free MTE return record and the assigned-empty guest rule."""
    words = 16 + 3 + 2
    copies = torch.tensor([[-1, -1], [1, -1]], device=device, dtype=torch.int32)
    groups = torch.tensor([1, 1, 2, 2, 2], device=device, dtype=torch.int64)
    values = tuple(torch.ones((count, width, 64), device=device, dtype=torch.float32)
                   for count, width in ((3, 16), (3, 32), (2, 16), (2, 32)))
    packet = torch.full((11 + 2 * words,), -1, dtype=torch.int64, device=device)
    ops.stage_mx_replica(packet.view(torch.uint8), copies, 17, 1, 22, values, groups)
    table = packet.cpu().tolist()
    assert table[0] == 17 and table[5] == copies.data_ptr()
    for index, address in enumerate((values[1].data_ptr(), values[0].data_ptr())):
        offset = 11 + index * words
        assert table[offset + 3] == 22 + index and table[offset + 5] == address
        assert table[offset + 10] == copies.data_ptr()
        assert table[offset + words - 1] == -1
    for index, value in enumerate(values):
        expected = torch.ones(value.shape, dtype=torch.float32)
        expected[1 if index < 2 else 0].zero_()
        torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=0)


def test_bounded_metadata():
    """Exercise actual count tables up to EP64 without needing 64 physical cards."""
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    device = torch.device('npu', torch.npu.current_device())
    checked = []
    for ep, experts, tokens, topk in ((2, 4, 257, 2), (8, 48, 257, 8), (64, 384, 4096, 8)):
        for changed in (False, True):
            counts = []
            for peer in range(ep):
                ids = _balanced_ids(tokens, topk, ep, experts, peer * 13 if changed else 0).flatten()
                counts.append(torch.bincount(ids, minlength=experts).int())
            counts = torch.stack(counts)
            payload = torch.cat((torch.tensor([[0, tokens, 15]] * ep).int(), counts), 1).to(device)
            for rank in (0, ep - 1):
                spec = MegaMoeSpec(local_num_tokens=tokens, hidden_size=5120, intermediate_size=1792,
                                   num_experts=experts, top_k=topk, initial_capacity_factor=None,
                                   receive_capacity=0, ep_size=ep, ep_group=None, rank_id=rank,
                                   num_cube_cores=24, auto_tokens=True, dispatch_mode='pull',
                                   route_mode="bounded_device")
                capacity = _device_route_capacity(spec, tokens)
                scratch_bytes = 16388 if ep == 8 and changed else 0
                views = ops.bounded_route(payload, rank, device_ub_bytes(device.index), 5120,
                                          capacity, tokens, topk, scratch_bytes=scratch_bytes)
                if scratch_bytes:
                    scratch = views.pop()
                    assert scratch.shape == (scratch_bytes,) and scratch.dtype == torch.uint8
                    assert not torch.count_nonzero(scratch).item()
                elements = RouteMetadata(*views[7:], capacity)
                actual = RouteMetadata(*views[:7], capacity, _elements=(5120, elements))
                expected = _compute_route_metadata(counts[rank], counts, None, spec, capacity)
                _assert_metadata_equal(actual, expected, 5120)
                if ep == 64 and changed:
                    ids = _balanced_ids(tokens, topk, ep, experts, rank * 13).flatten()
                    _assert_indexed_peer_staging(payload, counts, spec, capacity, ids)
                checked.append({'ep': ep, 'changed': changed, 'rank': rank, 'capacity': capacity})
    output = Path(os.environ['HP_MEGA_MOE_EVIDENCE_DIR'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'bounded-metadata.json').write_text(json.dumps({'bounded_metadata': checked}, indent=2))


@contextmanager
def _reject_route_readback():
    """Forbid device-to-host transfers during the bounded execution under test."""
    original_cpu, original_tolist = torch.Tensor.cpu, torch.Tensor.tolist

    def _cpu(value, *args, **kwargs):
        assert value.device.type != 'npu', 'unexpected NPU D2H during MegaMoE'
        return original_cpu(value, *args, **kwargs)

    def _tolist(value, *args, **kwargs):
        assert value.device.type != 'npu', 'unexpected count D2H during MegaMoE'
        return original_tolist(value, *args, **kwargs)

    with (patch.object(torch.Tensor, 'cpu', _cpu), patch.object(torch.Tensor, 'tolist', _tolist),
          patch.object(_PendingDeviceRoute, 'finish', side_effect=AssertionError('count D2H'))):
        yield


def test_bounded_training():
    """Retain actual per-call counts and autograd outputs with no NPU-to-CPU reads."""
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    torch.set_num_threads(1)
    dist.init_process_group('hccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', torch.npu.current_device())
    start_shmem_lifetime()
    experts, topk = 6 * world, 2
    weights = _weights(experts)
    mega = OwnedMegaMoeExperts(
        hidden_size=512, intermediate_size=128, num_experts=experts,
        top_k=topk, ep_group=dist.group.WORLD,
        tuning_options=MegaMoeTuningOptions(dispatch_mode='pull', route_mode='bounded_device'),
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        mega.gate_up_weight.copy_(weights[0][rank*6:(rank+1)*6])
        mega.down_weight.copy_(weights[1][rank*6:(rank+1)*6])
    def _balanced_inputs(tokens):
        states, _, probs, upstream = _inputs([tokens] * world, experts, topk)
        ids = [_balanced_ids(tokens, topk, world, experts, peer * topk) for peer in range(world)]
        return states, ids, probs, upstream

    evidence = []
    try:
        # Full, changed, cold-expert and empty local expert work; fixed input
        # shape per group, including retained ctx across changing input sizes.
        for tokens, distribution in ((128, 'balanced'), (257, 'balanced'), (257, 'cold'),
                                     (257, 'concentrated'), (0, 'balanced')):
            inputs = _balanced_inputs(tokens)
            if distribution == 'cold':
                # Each destination receives its usual total but only two of its
                # six local experts are active. This is not a cached fix route.
                indices = [((x // 6) * 6 + x % 2).int() for x in inputs[1]]
                inputs = (inputs[0], indices, *inputs[2:])
            elif distribution == 'concentrated':
                # Distinct expert IDs for each token, one active expert per
                # destination. Rank totals still fit, but a single expert's M
                # exceeds local T: cached plans must cover this legal skew.
                selected = torch.arange(topk, dtype=torch.int32) * 6
                indices = [selected.repeat(tokens, 1) for _ in range(world)]
                inputs = (inputs[0], indices, *inputs[2:])
            expected = _rounded_oracle(weights, inputs)
            mega.zero_grad(set_to_none=True)
            # First use and source growth use the framework's cold-path
            # configuration collectives. Exclude these from steady-state D2H.
            warm = _forward(mega, inputs, rank, device)
            (warm[2] * warm[3]).sum().backward()
            mega.zero_grad(set_to_none=True)
            # Any regression into the exact-count Host path must fail this test.
            with _reject_route_readback():
                invocation = _forward(mega, inputs, rank, device)
                x, probs, output, dy = invocation
                (output * dy).sum().backward()
            begin, end = rank * tokens, (rank + 1) * tokens
            actual = (output, x.grad, probs.grad, mega.gate_up_weight.grad, mega.down_weight.grad)
            expected = (expected[0][begin:end], expected[1][begin:end], expected[2][begin:end],
                        expected[3][rank*6:(rank+1)*6], expected[4][rank*6:(rank+1)*6])
            errors = [_assert_close(str(index), found, want)
                      for index, (found, want) in enumerate(zip(actual, expected))]
            evidence.append({'tokens': tokens, 'distribution': distribution, 'max_errors': errors})
        # New early-prepared buffers must survive several later source writes.
        batches = [_balanced_inputs(n) for n in (128, 257, 128)]
        expected_batches = [_rounded_oracle(weights, batch) for batch in batches]
        pending = [_forward(mega, batch, rank, device) for batch in batches]
        for index in (2, 0, 1):
            mega.zero_grad(set_to_none=True)
            errors = _check_gradients(mega, pending[index], expected_batches[index],
                                                [pending[index][0].shape[0]] * world, rank)
            evidence.append({'pending_invocation': index, 'errors': errors})
    finally:
        mega.close()
    write_evidence({'device_route_training': evidence})
    dist.destroy_process_group()


def test_bounded_rejection():
    """Run each fatal Device assertion in its own disposable process."""
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    device = torch.device('npu', torch.npu.current_device())
    kind = os.environ['HMC_BOUNDED_REJECTION']
    payload = torch.tensor([[0, 256, 15, 128, 128, 128, 128]] * 2, dtype=torch.int32, device=device)
    capacity = 512 if kind == 'capacity' else 640
    if kind == 'capacity':
        # A single extra row on a destination already at the average must fail.
        payload[0, 3] += 1
        payload[0, 5] -= 1
    topk = 2
    if kind in ('remote_source', 'remote_capacity'):
        counts = torch.full((64, 384), 5, dtype=torch.int32, device=device)
        counts[:, :128] = 6
        capacity, topk = 4096, 8
        if kind == 'remote_capacity':
            counts.zero_()
            counts[:, -8:] = 256
            capacity = 65536
        payload = torch.cat((torch.tensor([[0, 256, 15]] * 64, dtype=torch.int32, device=device), counts), 1)
        if kind == 'remote_source':
            payload[-1, 1] = 255
    if kind == 'negative':
        payload[0, 3] = -1
    if kind == 'tokens':
        payload[1, 1] = 255
    if kind == 'weights':
        payload[1, 2] = _INVALID_WEIGHT_MASK
    if kind == 'participation':
        payload[1, 2] = 7
    try:
        ops.bounded_route(payload, 0, device_ub_bytes(device.index), 512, capacity, 256, topk)
        torch.npu.synchronize()
    except RuntimeError as error:
        # A trapping context cannot be reused. The launcher owns process and
        # device cleanup; leave evidence before skipping Python finalizers.
        Path(os.environ['HMC_REJECTION_RESULT']).write_text(json.dumps(
            {'kind': kind, 'rejected': True, 'error': str(error)}), encoding='utf-8')
        os._exit(0)
    raise AssertionError(f'Device accepted invalid bounded metadata: {kind}')


def _check_mxfp8_backward_failures(module, fixture, roots, reset_axes):
    """Verify local framework errors before any rank submits the backward kernel."""
    evidence = []
    def _fail_restore():
        """Inject a failure on the rank owning this callback."""
        raise RuntimeError("injected GMM1 restore failure")

    def _offload(tensor):
        """Inject the same restore failure independently on each rank."""
        del tensor
        return _fail_restore

    def _grad_buffers(weight_roots):
        """Give each rank fewer destinations than its routed weights."""
        del weight_roots
        return (), 0, lambda: None

    x, probabilities, ids, dy = fixture
    options = (
        ({"weight_grad_buffers": _grad_buffers}, "corresponding gradient destination", False),
        ({"routed_up_offload": _offload}, "injected GMM1 restore failure", False),
        ({"weight_grad_buffers": lambda _: None}, "missing required row data/scale", True),
    )
    for callbacks, local_message, missing_axis in options:
        reset_axes()
        value = x.detach().clone().requires_grad_()
        probs = probabilities.detach().clone().requires_grad_()
        result = module(value, ids, probs, expert_weights=tuple(roots), **callbacks)
        reset_axes(True)
        if missing_axis:
            del roots[0].row_data
        with pytest.raises((ValueError, RuntimeError), match=local_message):
            torch.autograd.grad(result, (value, probs, *roots), grad_outputs=dy, retain_graph=True)
        with pytest.raises(RuntimeError, match="backward already failed for this output"):
            torch.autograd.grad(result, (value, probs, *roots), grad_outputs=dy)
        evidence.append({"local_failure": local_message, "same_graph_rejected": True})
    return evidence


def _check_exact_pull_ub_fallback(options, fixture, invoke, gradients, rank):
    """Compare indexed Pull with ordinary Pull when one rank lacks a UB-table entry."""
    options = dict(options, preset=None, tuning_options=MegaMoeTuningOptions(dispatch_mode="pull"),
                   numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True))
    with closing(MegaMoeExperts(**options)) as baseline:
        expected = gradients(invoke(baseline, fixture))
        spec = baseline._resource_group.resources.spec  # pylint: disable=protected-access
        assert spec.fuse_token_permute and spec.fuse_token_unpermute

    missing_ub = None if rank == 0 else device_ub_bytes(torch.npu.current_device())
    with (
        patch("hyper_multicore.modules.mega_moe.resources.device_ub_bytes", return_value=missing_ub),
        patch("hyper_multicore.modules.mega_moe.route.device_ub_bytes", return_value=missing_ub),
        closing(MegaMoeExperts(**options)) as fallback,
    ):
        found = gradients(invoke(fallback, fixture))
        spec = fallback._resource_group.resources.spec  # pylint: disable=protected-access
        assert not spec.fuse_token_permute and not spec.fuse_token_unpermute
    for actual, reference in zip(found, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def _check_mxfp8_phase_schedules(options, tuning, fixtures, invoke, gradients):
    """Compare phase overrides with the baseline and require actual Vector remapping."""
    base = tuning.scheduler or MegaMoeSchedulerOptions()
    original = replace(
        base, backward=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="default")),
    )
    scheduler = replace(
        base, forward=PhaseScheduleOptions(cube=CubeScheduleOptions(order="builder_order")),
        backward=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
    )
    with (
        closing(MegaMoeExperts(**options, tuning_options=replace(tuning, scheduler=original))) as baseline,
        closing(MegaMoeExperts(**options, tuning_options=replace(tuning, scheduler=scheduler))) as scheduled,
    ):
        # Capture the compiled plans to distinguish actual placement from a no-op.
        compile_runtime = mx_backend._device_runtime  # pylint: disable=protected-access
        with patch.object(mx_backend, '_device_runtime', wraps=compile_runtime) as build:
            for fixture in fixtures:
                expected = gradients(invoke(baseline, fixture))
                actual = gradients(invoke(scheduled, fixture))
                for found, want in zip(actual, expected):
                    torch.testing.assert_close(found, want, rtol=0, atol=0)
        plans = [call.args[0].config.schedule_info for call in build.call_args_list]
    moved = [plan['vector_tasks_moved'] for plan in plans
             if plan.get('comm_aiv_work_sharing') == 'swiglu_grad_quant']
    assert moved and min(moved) > 0, plans
    assert any(plan.get('cube_order') == 'builder_order' and plan['phase'] == 'forward' for plan in plans)
    return {'phase_schedules': 'bitwise', 'dispatch': tuning.dispatch_mode, 'vector_tasks_moved': moved}


def test_mxfp8_bounded_training():
    """Compare exact and bounded routing with changing counts and fresh weight axes."""
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    if not mxfp8_test_device_supported():
        return
    torch.set_num_threads(1)
    dist.init_process_group('hccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', torch.npu.current_device())
    start_shmem_lifetime()
    h, intermediate, local, topk = 512, 128, 6, 2
    experts = local * world
    generator = torch.Generator().manual_seed(2971 + rank)
    roots, physical = [], []
    for shape in ((local, h, 2 * intermediate), (local, intermediate, h)):
        weight = (torch.randn(shape, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
        roots.append(torch.nn.Parameter(weight))
        physical.append(torch_npu.npu_dynamic_mx_quant_with_dual_axis(
            weight, dst_type=torch.float8_e4m3fn, scale_alg=1))
    def _axes(backward=False):
        for root, data in zip(roots, physical):
            # Resolve current physical roots on every launch, including backward
            # after subsequent forwards have replaced the Python attributes.
            root.row_data, root.row_scale = [t.clone() for t in data[:2]] if backward else (None, None)
            root.col_data, root.col_scale = [t.clone() for t in data[2:]]
    modules = []
    for mode in ('exact', 'bounded_device'):
        modules.append(MegaMoeExperts(hidden_size=h, intermediate_size=intermediate,
            num_experts=experts, top_k=topk, precision='mxfp8', ep_group=dist.group.WORLD,
            tuning_options=MegaMoeTuningOptions(dispatch_mode='pull', route_mode=mode)))
    def _invoke(module, fixture):
        x, probabilities, ids, dy = fixture
        x, probabilities = x.detach().clone().requires_grad_(), probabilities.detach().clone().requires_grad_()
        _axes()
        output = module(x, ids, probabilities, expert_weights=tuple(roots))
        return x, probabilities, output, dy
    def _gradients(invocation):
        x, probabilities, output, dy = invocation
        _axes(True)
        return (output.detach(), *torch.autograd.grad(output, (x, probabilities, *roots), grad_outputs=dy))
    def _compare(actual, expected):
        errors = []
        for found, want in zip(actual, expected):
            torch.testing.assert_close(found, want, rtol=0.03, atol=0.003)
            assert bool(found.isfinite().all().item())
            errors.append(float((found.float() - want.float()).abs().max().item()) if found.numel() else 0.)
        return errors
    fixtures = []
    for tokens, cold in ((128, False), (257, False), (257, True), (128, False), (0, False)):
        x = (torch.randn(tokens, h, generator=generator) * 0.1).to(device=device, dtype=torch.bfloat16)
        probabilities = torch.softmax(torch.randn(tokens, topk, generator=generator), -1).to(device)
        ids = _balanced_ids(tokens, topk, world, experts, rank * 13)
        if cold:
            ids = (ids // local) * local + ids % topk
        fixtures.append((x, probabilities, ids.to(device), torch.full_like(x, 0.01)))
    evidence = []
    try:
        for fixture in fixtures:
            expected = _gradients(_invoke(modules[0], fixture))
            # Warm source growth and collectives separately from count-D2H audit.
            _gradients(_invoke(modules[1], fixture))
            with _reject_route_readback():
                _axes()
                with torch.no_grad():
                    first = modules[1](fixture[0], fixture[2], fixture[1], expert_weights=tuple(roots))
                actual = _gradients(_invoke(modules[1], fixture))
            torch.testing.assert_close(first, actual[0], rtol=0, atol=0)
            evidence.append({'tokens': len(fixture[0]), 'errors': _compare(actual, expected)})
        expected = [_gradients(_invoke(modules[0], f)) for f in fixtures[:3]]
        pending = [_invoke(modules[1], f) for f in fixtures[:3]]
        for index in (2, 0, 1):
            evidence.append({'pending': index, 'errors': _compare(_gradients(pending[index]), expected[index])})

        for module in modules:
            evidence.extend(_check_mxfp8_backward_failures(module, fixtures[0], roots, _axes))
            # A rejected backward releases the graph, and the next ordinary invocation still works.
            _compare(_gradients(_invoke(module, fixtures[0])), expected[0])
        options = {"hidden_size": h, "intermediate_size": intermediate, "num_experts": experts,
                       "top_k": topk, "precision": "mxfp8", "ep_group": dist.group.WORLD}
        ragged = tuple(tensor[:65 + rank * 64] for tensor in fixtures[1])
        _check_exact_pull_ub_fallback(options, ragged, _invoke, _gradients, rank)
        evidence.append({"exact_pull_ub_fallback": "bitwise"})
        evidence.append(_check_mxfp8_phase_schedules(
            options, MegaMoeTuningOptions(dispatch_mode='pull'), (fixtures[0], ragged), _invoke, _gradients))
        evidence.append(_check_mxfp8_phase_schedules(
            options, MegaMoeTuningOptions(dispatch_mode='push'), (fixtures[0], ragged), _invoke, _gradients))
    finally:
        for module in reversed(modules):
            module.close()
    write_evidence({'mxfp8_device_route_training': evidence})
    dist.destroy_process_group()


def _check_replica_routes(reference, replica, fixtures, x, probs, dy, roots, bound, shared=()):
    """Check active and empty device plans against ordinary Pull, including unequal sources."""
    plans = []
    prepare = DeviceReplicaRoute.prepare
    bind = MXPlacementResources.bind_fused_route

    def _bind(*args):
        result = bind(*args)
        plans.append(result.placement.copies)
        return result

    def _capture(*args):
        result = prepare(*args)
        plans.append(result[1])
        return result

    with torch.no_grad():
        replica(x[:32], fixtures[0][:32], probs[:32], expert_weights=roots, shared_expert_weights=shared or None)
    for ids in fixtures:
        hidden, weights, grad = x[:len(ids)], probs[:len(ids)], dy[:len(ids)]
        expected = (_outputs_and_grads(reference, hidden, ids, weights, grad, None, roots, shared) if len(ids)
                    else tuple(torch.zeros_like(t) for t in (hidden, hidden, weights, *roots, *shared)))
        audit = _reject_route_readback() if bound else nullcontext()
        with (patch.object(DeviceReplicaRoute, 'prepare', _capture),
              patch.object(MXPlacementResources, 'bind_fused_route', _bind), audit):
            with torch.no_grad():
                first = replica(hidden, ids, weights, expert_weights=roots, shared_expert_weights=shared or None)
            actual = _outputs_and_grads(replica, hidden, ids, weights, grad, None, roots, shared)
        if ids is fixtures[0] or ids is fixtures[1]:
            assert plans and all(bool((plan >= 0).any()) == (ids is fixtures[1]) for plan in plans)
        plans.clear()
        torch.testing.assert_close(first, actual[0], atol=0, rtol=0)
        for value, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, target, atol=0.003 if len(ids) else 0, rtol=0.03)


def test_mxfp8_replica_training():
    """Force capacity repair, then return to the balanced placement on the same plan."""
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    if not mxfp8_test_device_supported():
        return
    dist.init_process_group('hccl')
    start_shmem_lifetime()
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', torch.npu.current_device())
    torch.manual_seed(61216 + rank)
    h, width, local, topk, tokens = 512, 128, 6, 2, 2048
    roots = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                  for shape in ((local, h, 2 * width), (local, width, h)))
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.randn(tokens, topk, device=device).softmax(-1).requires_grad_()
    dy = torch.randn_like(x)
    balanced = _balanced_ids(tokens, topk, world, local * world, rank).to(device)
    local_ids = _balanced_ids(tokens, topk, 1, local).add(rank * local).to(device)
    # Three ranks' worth of rows on one owner cannot fit a 200% receive bound.
    hot = torch.where(balanced < 3 * local, balanced // local, balanced)
    options = {"hidden_size": h, "intermediate_size": width, "num_experts": world * local, "top_k": topk,
               "precision": "mxfp8", "ep_group": dist.group.WORLD, "numerics_options": MegaMoeNumericsOptions(
                   apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")}
    modes = []
    reference = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(dispatch_mode="pull"))
    uneven = hot[:tokens - rank * 13]
    fixtures = (balanced, hot, local_ids, balanced[:0], uneven, balanced)
    with closing(reference):
        for dispatch in ("push", "pull"):
            for mode in ("bounded_device", "exact"):
                bound = tokens if mode == "bounded_device" else None
                tuning = MegaMoeTuningOptions(dispatch_mode=dispatch, route_mode=mode, device_route_token_bound=bound,
                                              forward_dispatch_dtype="bf16", device_route_receive_factor=2.0,
                                              expert_placement=HotReplicaPlanner())
                for replay in ((False, True) if bound else (False,)):
                    policy = MegaMoeRecomputeOptions(activation=replay, permute=replay)
                    with closing(MegaMoeExperts(**options, tuning_options=tuning, recompute_options=policy)) as replica:
                        _check_replica_routes(reference, replica, fixtures, x, probs, dy, roots, bound)
                        expected_qps = int(os.environ.get("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8"))
                        assert shmem.debug_state()["config"]["udma_qp_count"] == expected_qps
                    modes.append((dispatch, mode, replay))
    shared = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                   for shape in ((2 * width, h), (h, width)))
    options["shared_intermediate_size"] = width
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=tokens,
        scheduler=MegaMoeSchedulerOptions(
            priority=MegaMoePriorityOptions(shared={"forward": "down", "backward": "dx"})),
        device_route_receive_factor=2.0, expert_placement=HotReplicaPlanner(), forward_dispatch_dtype="bf16",
    )
    with (closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(dispatch_mode="pull"))) as dense,
          closing(MegaMoeExperts(**options, tuning_options=tuning,
                                  recompute_options=MegaMoeRecomputeOptions(shared="full"))) as fused):
        _check_replica_routes(dense, fused, (balanced, hot, uneven, balanced),
                              x, probs, dy, roots, tokens, shared)
        _check_indexed_placement(options, tuning, dense, fixtures, x, probs, dy, roots, shared)
    _check_indexed_moon(options, tuning, x, dy, roots, shared)
    write_evidence({"mxfp8_replica_training": modes, "shared_full": True, "indexed_replay": True, "moon_top8": True})
    dist.destroy_process_group()


def _check_indexed_placement(options, tuning, reference, fixtures, x, probs, dy, roots, shared):
    """Use both device routing paths and reverse the lifetime of two different placements."""
    tuning = replace(tuning, forward_dispatch_dtype="mxfp8")
    options = dict(options, recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True, shared="full"))
    with closing(MegaMoeExperts(**options, tuning_options=tuning)) as replica:
        _check_replica_routes(reference, replica, fixtures, x, probs, dy, roots, len(x), shared)
    batches = [(x, ids, probs, dy,
                torch.bincount(ids.flatten().cpu(), minlength=options['num_experts']).to(ids.device))
               for ids in fixtures[:2]]
    _compare_fused_routes(options, tuning, batches, roots, shared)


def _check_indexed_moon(options, tuning, x, dy, roots, shared):
    """Compare fused and standalone MoonEP with empty and multi-slot placements."""
    options = dict(options, top_k=8, recompute_options=MegaMoeRecomputeOptions(
        permute=True, activation=True, shared="full"))
    tuning = replace(tuning, expert_placement=MoonEPPlanner(), device_route_receive_factor=None,
                     forward_dispatch_dtype=None, device_route_token_bound=512, fuse_route_metadata=None)
    experts = options["num_experts"]
    rank, world = dist.get_rank(), dist.get_world_size()
    balanced = _balanced_ids(256, 8, world, experts, rank)
    # Two high-numbered owners send to earlier ranks. Exercise their shifted source starts.
    skew = (torch.arange(257 + rank)[:, None] + torch.tensor([9, 0, 4, 2, 7, 1, 11, 8])) % 12 + experts - 12
    batches = []
    for ids in (balanced, skew):
        probs = torch.randn(len(ids), 8, device=x.device).softmax(-1).requires_grad_()
        counts = torch.bincount(ids.flatten(), minlength=experts).to(x.device)
        batches.append((x[:len(ids)], ids.int().to(x.device), probs, dy[:len(ids)], counts))

    original = DeviceReplicaRoute.prepare
    bind = MXPlacementResources.bind_fused_route
    expected, actual = [], []

    def _standalone(*args):
        result = original(*args)
        expected.append((result[0][:, 3:], result[1]))
        return result

    def _fused(*args):
        result = bind(*args)
        actual.append((result.placement.counts_by_source, result.placement.copies))
        return result

    with (patch.object(DeviceReplicaRoute, "prepare", _standalone),
          patch.object(MXPlacementResources, "bind_fused_route", _fused)):
        for dtype in ("bf16", "mxfp8"):
            variant = replace(tuning, backward_dispatch_dtype=dtype, input_replay_dtype=dtype)
            _compare_fused_routes(options, variant, batches, roots, shared)
    assert len(actual) == len(expected) == 4
    for index, ((counts, copies), (ref_counts, ref_copies)) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(copies, ref_copies) and torch.equal(counts, ref_counts)
        borrowed = (copies >= 0).sum(1).max().item()
        assert borrowed >= 2 if index % 2 else borrowed == 0


def _replica_dispatch_batches(rank, peers, device):
    """Alternate balanced, concentrated and uneven batches at one allocated capacity."""
    tokens, local = 256, 8
    base = _balanced_ids(tokens, 8, peers, peers * local, rank)
    hot = ((torch.arange(tokens + rank)[:, None] + torch.arange(8)) % local + (peers - 1) * local).int()
    # Two nonempty peers, both with unaligned record counts. Reuse the
    # directory after a split plan and a zero-token invocation.
    destinations = (rank + 1 + (torch.arange(8) >= 5)) % peers
    sparse = ((torch.arange(131)[:, None] + torch.arange(8)) % local + destinations * local).int()
    for ids in (base, hot, base[:0], sparse, base[:129 - rank]):
        x = torch.randn(len(ids), 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(len(ids), 8, device=device).softmax(-1).requires_grad_()
        yield x, ids.to(device), p, torch.randn_like(x) * .02, torch.bincount(
            ids.flatten(), minlength=peers * local).to(device)


def _exercise_replica_dispatch(options, config, batches, roots):
    """Compare the actual outputs and all four gradients to indexed Push."""
    with closing(MegaMoeExperts(**options, tuning_options=config)) as base:
        expected = [_outputs_and_grads(base, *batch, roots) for batch in batches]
    with closing(MegaMoeExperts(**options, tuning_options=replace(config, dispatch_mode="pull"))) as candidate:
        _outputs_and_grads(candidate, *batches[0], roots)
        for batch, want in zip(batches, expected, strict=True):
            x, ids, p, *_ = batch
            audit = _reject_route_readback() if config.device_route_token_bound else nullcontext()
            with audit:
                with torch.no_grad():
                    first = candidate(x, ids, p, expert_weights=roots)
                actual = _outputs_and_grads(candidate, *batch, roots)
            _compare_replay_gradients((first, *actual), (want[0], *want), bitwise=True)


def test_bf16_replica_indexed():
    """Check dense expert operands and gradients on both indexed transports."""
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    device_id = torch.npu.current_device()
    name = torch.npu.get_device_name(device_id).lower()
    mapped = query_npu_arch(device_id) == 2201 and any(part in name for part in ("910_93", "910c"))
    if mapped:
        os.environ["HYPER_MULTICORE_SHMEM_DATA_ENGINE"] = "mte"
        os.environ.pop("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", None)
    elif not mxfp8_test_device_supported():
        return
    dist.init_process_group('hccl')
    start_shmem_lifetime()
    rank, peers = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', torch.npu.current_device())
    torch.manual_seed(91219 + rank)
    roots = tuple((torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02).float().requires_grad_()
                  for shape in ((8, 512, 256), (8, 128, 512), (256, 512), (512, 128)))
    options = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 8 * peers, "top_k": 8,
        "ep_group": dist.group.WORLD,
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32",
                                                    token_reduction="default"),
    }
    config = MegaMoeTuningOptions(dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=320,
                                  expert_placement=HotReplicaPlanner())
    batches = list(_replica_dispatch_batches(rank, peers, device))
    plain = MegaMoeTuningOptions(indexed_bf16=True, dispatch_mode="pull", route_mode="exact",
                                 fuse_route_metadata=False)
    _check_segmented_restore(options, plain, rank, peers, device)
    for field in ("fuse_token_unpermute", "fuse_backward_epilogue"):
        _check_staged_switch(options, plain, roots[:2], batches, field)
    _check_staged_switch(options, replace(config, indexed_bf16=True), roots[:2], batches, "fuse_route_metadata")
    for shared in (False, True):
        _check_dense_indexed(options, config, roots, batches, shared)
    routed, cancellation = _bf16_cancellation_case(rank, peers, device)
    _check_dense_indexed(options, config, routed, [cancellation], False)
    if mapped:
        _check_dense_activation_tiles(options, config, rank, peers, device)
    write_evidence({"indexed_bf16": len(batches), "bf16_cancellation": True})
    dist.destroy_process_group()


def _check_dense_activation_tiles(options, config, rank, peers, device):
    """Exercise the second vector tile of a 56-row slice in the mapped BF16 gradient."""
    rows = 896
    ids = _balanced_ids(rows, 8, peers, 8 * peers, rank)
    x = torch.randn(rows, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn(rows, 8, device=device).softmax(-1).requires_grad_()
    counts = torch.bincount(ids.flatten(), minlength=8 * peers).to(device)
    batch = x, ids.to(device), p, torch.randn_like(x) * .02, counts
    roots = tuple((torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()
                  for shape in ((8, 512, 512), (8, 256, 512)))
    _check_dense_indexed({**options, "intermediate_size": 256},
                         replace(config, device_route_token_bound=rows), roots, [batch], False)


def _check_segmented_restore(options, tuning, rank, peers, device):
    """Expose the same FP32 cancellation in Y and dX, with segment shifts across tokens."""
    numerics = replace(options["numerics_options"], token_reduction="expert_order_fp32")
    roots, batch = _bf16_cancellation_case(rank, peers, device)
    up, down = roots
    x, ids, probs, dy, _ = batch
    with torch.no_grad():
        # The first channel has zero gate and unit derivative after multiplying
        # by the value. The second produces SiLU(32) * 2 / 8 = 8 in BF16.
        up[:, 1, 1], up[:, 1, 129] = 16, 1
        terms = torch.tensor([2. ** 26, 0., -2. ** 26, 1.], device=device)
        down[:4, 0, 0], down[:4, 1, 1] = terms * 8, terms / 8
    with closing(MegaMoeExperts(**{**options, "numerics_options": numerics}, tuning_options=tuning)) as layer:
        for tokens in (9, 13, 19):
            hidden = x[:tokens]
            y = layer(hidden, ids[:tokens], probs[:tokens], expert_weights=roots)
            dx, = torch.autograd.grad(y, (hidden,), dy[:tokens])
            cores = layer.bound_resources.spec.reduction_cores
            span = (tokens * 8 + cores - 1) // cores
            # The unit survives iff +A and -A cancel before adding it.
            heads = span - torch.arange(tokens) * 8 % span
            expected = ((heads >= 3) | (span == 1)).to(dtype=torch.bfloat16)
            assert torch.equal(y[:, 1].cpu(), expected)
            assert torch.equal(dx[:, 0].cpu(), expected)


def _bf16_cancellation_case(rank, peers, device):
    """Expose serial versus four-way FP32 dX summation even at a small hidden size."""
    up = torch.zeros(8, 512, 256)
    down = torch.zeros(8, 128, 512)
    # Gate zero and value two make the gate derivative one. With uniform
    # probabilities the first four routes contribute 1, 2^-26, -1, 2^-26.
    up[:, 0, 0] = 1
    up[:, 1, 128] = 1
    down[:4, 0, 0] = torch.tensor([8., 2. ** -23, -8., 2. ** -23])
    routed = tuple(w.to(device).requires_grad_() for w in (up, down))
    x = torch.zeros((128, 512), dtype=torch.bfloat16, device=device)
    x[:, 1] = 2
    dy = torch.zeros_like(x)
    dy[:, 0] = 1
    ids = (torch.arange(8, dtype=torch.int32) + 8 * rank).repeat(128, 1)
    counts = torch.bincount(ids.flatten(), minlength=8 * peers)
    probs = torch.full(ids.shape, 0.125, device=device, requires_grad=True)
    return routed, (x.requires_grad_(), ids.to(device), probs, dy, counts.to(device))


def _check_staged_switch(options, tuning, roots, batches, field, reset_axes=None):
    """Change a single internal option before allocation, then check the bound worker on every rank."""
    resolve = configuration._resolve_capacity  # pylint: disable=protected-access
    reference = None
    for enabled in (False, True):
        def _override(specification, value=enabled):
            selected = {**specification, field: value}
            if field == "fuse_token_permute":
                selected["fuse_token_unpermute"] = False
            return resolve(selected)

        with patch.object(configuration, "_resolve_capacity", side_effect=_override):
            layer = MegaMoeExperts(**options, tuning_options=tuning)
        with closing(layer):
            results = []
            for hidden, ids, probs, dy, counts in batches:
                if reset_axes:
                    reset_axes()
                x = hidden.detach().requires_grad_()
                weights = probs.detach().requires_grad_()
                output = layer(x, ids, weights, expert_weights=roots, tokens_per_expert=counts)
                if reset_axes:
                    reset_axes()
                gradients = torch.autograd.grad(output, (x, weights, *roots), dy)
                results.append(tuple(item.detach().clone() for item in (output, *gradients)))
            bound = layer._resource_group.resources.spec  # pylint: disable=protected-access
            assert bound.graph_kind == "staged" and getattr(bound, field) is enabled
            assert bound.dispatch_mode == tuning.dispatch_mode and bound.apply_probs_before_fc2
            assert (bound.forward_dispatch_dtype, bound.backward_dispatch_dtype) == ("bf16", "bf16")
            if field == "fuse_token_permute":
                assert bound.transport_engine == "udma" and not bound.fuse_token_unpermute
            else:
                assert bound.fuse_token_permute
            if reference is None:
                reference = results
            else:
                for actual, expected in zip(results, reference, strict=True):
                    _compare_replay_gradients(actual, expected, bitwise=True)


def _check_dense_indexed(options, config, roots, batches, shared):
    """Compare whole and tiled plans with input replay to saved BF16 inputs."""
    weights = (roots[:2], roots[2:] if shared else ())
    options = {**options, "shared_intermediate_size": 128 if shared else None}
    base = replace(config, indexed_bf16=shared, fuse_route_metadata=False)
    with closing(MegaMoeExperts(**options, tuning_options=base)) as layer:
        expected = [_outputs_and_grads(layer, *batch, *weights) for batch in batches]
    replay = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full" if shared else "none")
    for wave in (False, True):
        schedule = MegaMoeSchedulerOptions(policy="token_wave") if wave else None
        for mode in ("push", "pull"):
            tuning = replace(config, indexed_bf16=True, dispatch_mode=mode,
                             fuse_route_metadata=not wave, scheduler=schedule)
            with closing(MegaMoeExperts(**options, tuning_options=tuning, recompute_options=replay)) as layer:
                _outputs_and_grads(layer, *batches[0], *weights)
                for batch, want in zip(batches, expected, strict=True):
                    with _reject_route_readback():
                        result = _outputs_and_grads(layer, *batch, *weights)
                    _compare_replay_gradients(result, want, bitwise=True)


def test_mxfp8_replica_indexed():
    """Check the two planners on fused, standalone and exact indexed routes."""
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    if not mxfp8_test_device_supported():
        return
    dist.init_process_group('hccl')
    start_shmem_lifetime()
    rank, peers = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', torch.npu.current_device())
    torch.manual_seed(91219 + rank)
    roots = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                  for shape in ((8, 512, 256), (8, 128, 512)))
    options = {
        "hidden_size": 512, "intermediate_size": 128, "num_experts": 8 * peers, "top_k": 8,
        "precision": "mxfp8", "ep_group": dist.group.WORLD,
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32"),
    }
    batches = list(_replica_dispatch_batches(rank, peers, device))
    tested = []
    for planner in (HotReplicaPlanner(), MoonEPPlanner()):
        for fusion, x, dy, replay in ((True, "mxfp8", "bf16", "bf16"), (False, "mxfp8", "mxfp8", "mxfp8"),
                                     (True, "bf16", "mxfp8", "bf16"), (None, "mxfp8", "bf16", None)):
            config = MegaMoeTuningOptions(
                dispatch_mode="push", route_mode="exact" if fusion is None else "bounded_device",
                device_route_token_bound=None if fusion is None else 320, expert_placement=planner,
                fuse_route_metadata=fusion, forward_dispatch_dtype=x, backward_dispatch_dtype=dy,
                input_replay_dtype=replay)
            options["recompute_options"] = MegaMoeRecomputeOptions(
                activation=replay is not None, permute=replay is not None)
            case = (type(planner).__name__, fusion, x, dy, replay)
            print("Replica dispatch", case, flush=True)
            _exercise_replica_dispatch(options, config, batches, roots)
            tested.append(case)
    write_evidence({"indexed_push_pull": tested})
    dist.destroy_process_group()


def test_repeated_metadata_launches():
    """Stress descriptor lifetime and compact protocol strides without profiling."""
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    device = torch.device('npu', torch.npu.current_device())
    for peers, experts in ((2, 12), (4, 24), (8, 48), (64, 384)):
        tokens, topk = 4096, 8
        counts = torch.stack([torch.bincount(_balanced_ids(tokens, topk, peers, experts, rank * 13).flatten(),
                                            minlength=experts).int() for rank in range(peers)])
        payload = torch.cat((torch.tensor([[0, tokens, 15]] * peers).int(), counts), 1).to(device)
        capacity = _align_capacity(tokens * topk)
        for entry in ('offsets', 'summary', 'bounded'):
            for _ in range(128):
                if entry == 'offsets':
                    value = ops.route_offsets(payload[:, 3:], 0, device_ub_bytes(device.index), 5120)
                elif entry == 'summary':
                    value = ops.prepare_route(payload, 0, device_ub_bytes(device.index), 5120)
                else:
                    value = ops.bounded_route(payload, 0, device_ub_bytes(device.index), 5120,
                                              capacity, tokens, topk)
            torch.npu.synchronize()
            assert value[0].device == device


def test_mxfp8_selective_recompute():
    """EP2 replay parity with zero scores, cold groups, pending contexts and fresh axes."""
    _check_mxfp8_replay(fuse_permutations=False)


def test_mxfp8_permutation_fusion():
    """EP2 checks both fusions on NPU_ARCH=3510 with exact counts, source growth and uneven lengths."""
    _check_mxfp8_replay(fuse_permutations=True)


def _mxfp8_replay_fixtures(rank, world, h, local, topk, device, fuse_permutations):
    """Include ragged, empty-source and skewed traffic in the indexed paths."""
    fixtures = []
    scenarios = [(128, False), (193, True)]
    if fuse_permutations:
        scenarios.extend(((65 + rank * 64, False), (0 if rank == 0 else 129, False), (193, True)))
    for index, (tokens, cold) in enumerate(scenarios):
        hidden = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
        ids = _balanced_ids(tokens, topk, world, local * world, rank * 13)
        if cold:
            active_experts = 1 if fuse_permutations else topk
            ids = (ids // local) * local + ids % active_experts
        if fuse_permutations and index == len(scenarios) - 1:
            ids = torch.arange(topk).expand(tokens, -1)
        counts = torch.bincount(ids.flatten(), minlength=local * world).to(device=device, dtype=torch.int32)
        probs = torch.rand(tokens, topk, device=device)
        probs[::3, 0] = 0
        fixtures.append((hidden, ids.to(device=device, dtype=torch.int32), probs,
                         torch.randn_like(hidden) * 0.01, counts))
    return fixtures


def _compare_replay_gradients(actual, expected, *, bitwise):
    """Compare replay gradients in their required numerical mode."""
    for found, want in zip(actual, expected, strict=True):
        if bitwise:
            assert torch.equal(found.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))
        else:
            torch.testing.assert_close(found, want, rtol=3e-5, atol=1e-5)
        if found.numel():
            assert bool(found.isfinite().all().item())


@contextmanager
def _replay_pair(options, mode, fuse_permutations):
    """Isolate replay or permutation fusion from the preset's numerical and transport defaults."""
    transport = {"dispatch_mode": mode}
    if fuse_permutations:
        transport["dispatch_split"] = 256
    indexed_push = fuse_permutations and mode == "push"
    if indexed_push:
        transport["forward_dispatch_dtype"] = "mxfp8"
        reference = dict(transport, route_mode="bounded_device", device_route_token_bound=512,
                         fuse_route_metadata=False)
    else:
        reference = transport

    recompute = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")
    resolve = configuration._resolve_capacity  # pylint: disable=protected-access

    def _unfused(specification):
        return resolve({**specification, "fuse_token_permute": False, "fuse_token_unpermute": False})

    unfused_pull = fuse_permutations and not indexed_push
    override = patch.object(configuration, "_resolve_capacity", side_effect=_unfused)
    with override if unfused_pull else nullcontext():
        baseline = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(**reference),
                                  recompute_options=recompute if fuse_permutations else None)
    with (
        closing(baseline),
        closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(**transport),
                               recompute_options=recompute)) as candidate,
    ):
        yield baseline, candidate, unfused_pull


def _check_mxfp8_replay(*, fuse_permutations):
    """Compare routed and shared gradients across replay and permutation modes."""

    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    if not mxfp8_test_device_supported():
        return
    dist.init_process_group('hccl')
    start_shmem_lifetime()
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('npu', local_rank)
    torch.manual_seed(61202 + rank)
    h, width, local, topk = 512, 128, 4, 2
    roots = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                  for shape in ((local, h, 2 * width), (local, width, h)))
    shared = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                   for shape in ((2 * width, h), (h, width)))
    physical = [_quantize(root.detach().to(torch.bfloat16)) for root in (*roots, *shared)]

    def axes():
        for root, data in zip((*roots, *shared), physical):
            root.row_data, root.row_scale, root.col_data, root.col_scale = (value.clone() for value in data)

    fixtures = _mxfp8_replay_fixtures(rank, world, h, local, topk, device, fuse_permutations)
    if fuse_permutations:
        options = {
            "hidden_size": h,
            "intermediate_size": width,
            "num_experts": local * world,
            "top_k": topk,
            "precision": 'mxfp8',
            "ep_group": dist.group.WORLD,
            "numerics_options": MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, token_reduction='default', partial_weight_grad_dtype='float32'),
        }
        tuning = MegaMoeTuningOptions(dispatch_mode="pull", route_mode="exact", fuse_route_metadata=False,
                                      forward_dispatch_dtype="bf16", backward_dispatch_dtype="bf16")
        _check_staged_switch(options, tuning, roots, fixtures, "fuse_token_permute", axes)
        axes()

    def invoke(module, fixture):
        hidden, ids, probs, dy, counts = fixture
        hidden, probs = hidden.detach().clone().requires_grad_(), probs.detach().clone().requires_grad_()
        axes()
        output = module(hidden, ids, probs, tokens_per_expert=counts,
                        expert_weights=roots, shared_expert_weights=shared)
        return output, hidden, probs, dy

    def gradients(invocation):
        output, hidden, probs, dy = invocation
        axes()
        return (output.detach(), *torch.autograd.grad(output, (hidden, probs, *roots, *shared), dy))

    configurations = (('pull', True), ('push', True)) if fuse_permutations else (
        ('pull', False), ('pull', True), ('push', False), ('push', True))
    reports = []
    try:
        for mode, weighted in configurations:
            options = {
                "preset": None, "hidden_size": h, "intermediate_size": width, "shared_intermediate_size": width,
                "num_experts": local * world, "top_k": topk, "precision": "mxfp8", "ep_group": dist.group.WORLD,
                "numerics_options": MegaMoeNumericsOptions(
                    apply_probs_before_fc2=weighted, partial_weight_grad_dtype="float32"),
            }
            with _replay_pair(options, mode, fuse_permutations) as (baseline, candidate, bitwise):
                expected = [gradients(invoke(baseline, fixture)) for fixture in fixtures]
                pending = [invoke(candidate, fixture) for fixture in fixtures]
                for index in reversed(range(len(pending))):
                    actual = gradients(pending[index])
                    _compare_replay_gradients(actual, expected[index], bitwise=bitwise)
                reports.append({'mode': mode, 'before_fc2': weighted, 'pending_replay': True, 'passed': True})
        key = 'mxfp8_permutation_fusion' if fuse_permutations else 'mxfp8_selective_recompute'
        write_evidence({'rank': rank, key: reports})
    finally:
        dist.destroy_process_group()


def _vlm_route_inputs(rank, experts, device):
    """Preserve eight local experts and exercise both ID widths and both count sources."""
    generator = torch.Generator().manual_seed(1215 + rank)
    for tokens in (4096, 4045 - rank):
        # A narrow view of a padded batch exercises direct BF16 source binding.
        width = 3584 if tokens == 4096 else 3584 + 32
        x = (torch.randn(tokens, width, device=device, dtype=torch.bfloat16) * 0.25)[:, :3584]
        if tokens == 4096:
            ids = torch.arange(tokens * 8, dtype=torch.int32).view(tokens, 8) % experts
            counts = None
        else:
            ids = torch.rand(tokens, experts, generator=generator).topk(8).indices
            counts = torch.bincount(ids.flatten(), minlength=experts).to(device)
        p = torch.rand(tokens, 8, device=device).softmax(-1)
        yield x.requires_grad_(), ids.to(device), p.requires_grad_(), torch.randn_like(x) * 0.125, counts


def _compare_fused_routes(options, tuning, batches, routed, shared):
    """Validate reverse-order replay against sequential unfused execution."""
    def _apply_batch(model, batch):
        """Use identical roots and routing decisions for both variants."""
        x, ids, probs, _, counts = batch
        return model(x, ids, probs, expert_weights=routed, shared_expert_weights=shared, tokens_per_expert=counts)

    def _gradients(y, batch):
        """Return the output and all input and expert gradients."""
        x, _, probs, dy, _ = batch
        return (y.detach(), *torch.autograd.grad(y, (x, probs, *routed, *(shared or ())), dy))

    # Compare the new defaults with standalone routing and the previous backward placement.
    baseline = replace(
        tuning.scheduler or MegaMoeSchedulerOptions(), early_replay_quant_experts=0,
        backward=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="default")),
    )
    reference = replace(tuning, fuse_route_metadata=False, scheduler=baseline)
    with closing(MegaMoeExperts(**options, tuning_options=reference)) as original:
        expected = [_gradients(_apply_batch(original, batch), batch) for batch in batches]
    with closing(MegaMoeExperts(**options, tuning_options=tuning)) as fused:
        with (patch("hyper_multicore.modules.mega_moe.route._start_dynamic_gather",
                    side_effect=AssertionError("unexpected count collective")),
              patch.object(ops, "bounded_indexed_route", side_effect=AssertionError("standalone metadata"))):
            pending = [_apply_batch(fused, batch) for batch in batches]
        # The second launch must not overwrite the first invocation's replay records.
        for index in reversed(range(len(batches))):
            actual = _gradients(pending.pop(), batches[index])
            _compare_replay_gradients(actual, expected[index], bitwise=True)


def _check_skewed_route(device, ep, local):
    """Concentrate all routes on the last rank with a non-aligned source length."""
    hidden, width, tokens, topk = 512, 128, 129, 2
    experts = local * ep
    options = {
        "hidden_size": hidden, "intermediate_size": width, "num_experts": experts, "top_k": topk,
        "precision": "mxfp8", "ep_group": dist.group.WORLD,
        "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True,
                                                   partial_weight_grad_dtype="float32"),
        "recompute_options": MegaMoeRecomputeOptions(permute=True, activation=True),
    }
    # Equal source lengths need no token bound. The hot destination receives all slots.
    tuning = MegaMoeTuningOptions(dispatch_mode="push", forward_dispatch_dtype="mxfp8",
                                 route_mode="bounded_device", device_route_receive_factor=ep)
    shapes = ((local, hidden, 2 * width), (local, width, hidden))
    weights = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                    for shape in shapes)
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    probs = torch.rand(tokens, topk, device=device)
    ids = torch.arange(tokens * topk).view(tokens, topk) % local + experts - local
    batch = (x.requires_grad_(), ids.to(device), probs.requires_grad_(), torch.randn_like(x), None)
    for direction in ("push", "pull"):
        _compare_fused_routes(options, replace(tuning, dispatch_mode=direction), [batch], weights, None)


def test_mxfp8_fused_route_metadata():
    """Check Y, dX, dP and four expert gradients on interleaved, unequal source lengths."""

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if not mxfp8_test_device_supported():
        return
    dist.init_process_group("hccl")
    try:
        start_shmem_lifetime()
        rank, experts = dist.get_rank(), dist.get_world_size() * 8
        device = torch.device("npu", torch.npu.current_device())
        torch.manual_seed(9512 + rank)
        h, width = 3584, 1792
        shapes = ((8, h, 2 * width), (8, width, h), (2 * width, h), (h, width))
        roots = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)
                      for shape in shapes)
        options = {
            "hidden_size": h, "intermediate_size": width, "num_experts": experts, "top_k": 8,
            "precision": "mxfp8", "ep_group": dist.group.WORLD, "shared_intermediate_size": width,
            "activation": SwiGLUParameters(clamp_limit=10.0),
            "numerics_options": MegaMoeNumericsOptions(apply_probs_before_fc2=True, token_reduction="default",
                                                       partial_weight_grad_dtype="float32"),
            "recompute_options": MegaMoeRecomputeOptions(permute=True, activation=True, shared="full"),
        }
        tuning = MegaMoeTuningOptions(
            dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=4096,
            device_route_receive_factor=1.25,  # The second microbatch uses random Top-K routes.
            forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
            scheduler=MegaMoeSchedulerOptions(
                queue_ready_lookahead=8,
                priority=MegaMoePriorityOptions(shared={"forward": "down", "backward": "dx"}, routed=True),
            ),
        )
        batches = list(_vlm_route_inputs(rank, experts, device))
        _compare_fused_routes(options, tuning, batches, roots[:2], roots[2:])
        options["numerics_options"] = replace(options["numerics_options"], token_reduction="expert_order_fp32")
        for direction in ("push", "pull"):
            for dtype in ("bf16", "mxfp8"):
                variant = replace(tuning, dispatch_mode=direction, forward_dispatch_dtype=dtype,
                                  input_replay_dtype=dtype)
                _compare_fused_routes(options, variant, batches, roots[:2], roots[2:])
        # EP8 covers resident buckets (264 experts) and tiled counts with GM metadata (3080).
        for local in (33, 385):
            _check_skewed_route(device, dist.get_world_size(), local)
        write_evidence({"rank": rank, "bitwise": True, "tokens": [batch[0].shape[0] for batch in batches]})
    finally:
        dist.destroy_process_group()

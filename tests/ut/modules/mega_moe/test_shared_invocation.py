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
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Shared error convergence, source leases and dynamic MX plan bounds."""
from collections import OrderedDict
from contextlib import closing
from dataclasses import replace
import struct
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeRecomputeOptions, SwiGLUParameters
from hyper_multicore.modules.mega_moe import invocation, route as route_module
from hyper_multicore.modules.mega_moe.heap_manager import _HeapCapacityError
from hyper_multicore.modules.mega_moe.route import _INVALID_WEIGHT_MASK
from hyper_multicore.modules.mega_moe.indexed import backend, execution
from hyper_multicore.modules.mega_moe.indexed.execution import (
    _mx_private_sizes, _mx_private_views, _mx_receive_views, _prepare_forward_buffers, _shared_forward_state,
)
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace, _bound_workspace_allocations
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks import bmm_mxfp8
from hyper_multicore.tasks.quantization_mxfp8 import MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK


@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_error_converges_in_existing_route_and_releases_source_lease(mode):
    """Use the existing collective to reject weights and release the Pull lease."""
    resources = SimpleNamespace(spec=SimpleNamespace(dispatch_mode=mode, auto_tokens=True,
                                                   route_mode="exact", fuse_route_metadata=False,
                                                   forward_dispatch_dtype="bf16"),
                                workspace=Mock(), prepare_auto_workspace=Mock(), placement=None)
    hidden, ids, probs = torch.ones(1, 64), torch.zeros(1, 1), torch.ones(1, 1)
    def _reject(*args, **options):
        del args
        assert options['autograd_mask'] == _INVALID_WEIGHT_MASK
        options['prepare_workspace'](128, 0)
        raise ValueError('collective invalid weight')
    # Invalid roots are deliberately not inspected before the collective.
    with patch.object(invocation, 'prepare_topk_route', side_effect=_reject) as route:
        with pytest.raises(ValueError, match='collective invalid weight'):
            with invocation.prepare_expert_invocation(hidden, ids, probs, None, (None, None),
                                                       resources, weight_error=True):
                pytest.fail('invalid roots must never reach a backend')
    route.assert_called_once()
    assert resources.workspace.release.call_count == int(mode == 'pull')


def test_framework_callbacks_use_existing_route_agreement():
    """Reject rank-dependent callback participation in the exact route header."""
    # pylint: disable-next=protected-access
    flags = route_module._FRAMEWORK_CALLBACKS_MASK
    with pytest.raises(RuntimeError, match="framework callbacks differ"):
        # pylint: disable-next=protected-access
        route_module._validate_route_flags([[0, 1, flags], [0, 1, 0]])
    # pylint: disable-next=protected-access
    route_module._validate_route_flags([[0, 1, flags], [0, 1, flags]])


@pytest.mark.parametrize("hook", ["weight_grad_buffers", "routed_up_offload"])
def test_invalid_callback_joins_exact_route(hook):
    """Both the initial binding and a warm count exchange must reject one malformed hook."""
    spec = SimpleNamespace(auto_tokens=True, num_experts=16)
    resources = SimpleNamespace(spec=spec, heap_manager=SimpleNamespace(device=torch.device("cpu")))
    x = torch.empty(1)
    work = Mock()
    with (patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=2),
          closing(MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=16, top_k=8,
                                 precision="mxfp8", preset=None)) as layer,
          patch.object(layer, "_reject_execution_binding") as vote,
          patch.object(torch, "npu", create=True) as npu,
          patch.object(route_module, "_start_dynamic_gather", return_value=(x, work)) as gather):
        # pylint: disable-next=protected-access
        group = layer._resource_group
        config = group.specification
        assert not config["fuse_route_metadata"] and config["route_mode"] == "exact"
        with pytest.raises(TypeError, match=hook) as cold:
            layer(x, x, x, expert_weights=(), **{hook: 1})
        vote.assert_called_once_with(cold.value)
        gather.assert_not_called()
        with patch.object(group, "resources", resources):
            with pytest.raises(TypeError, match=hook):
                layer(x, x, x, expert_weights=(), **{hook: 1})
        vote.assert_called_once()
        gather.assert_called_once()
        work.wait.assert_called_once()
        npu.current_stream.return_value.synchronize.assert_called_once()
        payload, target = gather.call_args.args
        assert target is spec and payload.shape == (19,) and payload.dtype == torch.int32
        valid, invalid = [0, 1, 0], payload[:3].tolist()
        for rows in ([valid, invalid], [invalid, valid], [invalid, invalid]):
            with pytest.raises(ValueError, match="framework callback"):
                route_module._validate_route_flags(rows)  # pylint: disable=protected-access


@pytest.mark.parametrize("claim", [False, True, "capacity"])
def test_device_placement_failure_releases_only_claimed_pull_workspace(claim):
    """An error while binding a replica bank must not leak a Pull publication lease."""
    spec = SimpleNamespace(fuse_route_metadata=False, dispatch_mode="pull", device_replica_planner=True)
    workspace = Mock()
    resources = SimpleNamespace(spec=spec, workspace=workspace, prepare_auto_workspace=Mock(), placement=Mock())
    hidden = torch.ones(1, 64)
    ids, probs = torch.zeros(1, 1), torch.ones(1, 1)

    def _fail(rows, token_ids, probabilities, counts, mask, prepare_workspace, planner):
        del counts, mask, planner
        assert rows is hidden and token_ids is ids and probabilities is probs
        if claim:
            prepare_workspace(64, 1)
        raise RuntimeError("injected placement error")

    resources.placement.prepare_route.side_effect = _fail
    failure = _HeapCapacityError("injected capacity error")
    if claim == "capacity":
        resources.prepare_auto_workspace.side_effect = failure
    with pytest.raises(RuntimeError, match="injected .* error") as caught:
        with invocation.prepare_expert_invocation(hidden, ids, probs, None, (hidden, hidden), resources):
            pytest.fail("invalid placement reached the graph")
    if claim == "capacity":
        assert caught.value is failure
    assert resources.prepare_auto_workspace.call_count == int(bool(claim))
    assert workspace.release.call_count == int(claim is True)


@pytest.mark.parametrize("route_mode", ["exact", "bounded_device"])
def test_early_forward_preparation_preserves_the_pull_lease(route_mode):
    """Pass early preparation only to device routing and keep the lease through execution."""
    prepared = Mock()
    resources = SimpleNamespace(
        spec=SimpleNamespace(dispatch_mode="pull", auto_tokens=True, route_mode=route_mode,
                             compute_split=None, fuse_route_metadata=False, forward_dispatch_dtype="mxfp8"),
        workspace=Mock(), prepare_auto_workspace=Mock(), prepare_forward=Mock(return_value=prepared), placement=None,
    )
    hidden, weights = torch.ones(1, 64), (torch.ones(1), torch.ones(1))
    ids, probs = torch.zeros(1, 1), torch.ones(1, 1)
    route = SimpleNamespace(forward_preparation=None)

    def _prepare(*_args, **options):
        options["prepare_workspace"](128, 1)
        if route_mode == "bounded_device":
            route.forward_preparation = options["prepare_execution"](128, 1, hidden)
            resources.prepare_forward.assert_called_once_with(128, 1, hidden, retain_backward=False)
        else:
            assert "prepare_execution" not in options
        return route

    with patch.object(invocation, "prepare_topk_route", side_effect=_prepare):
        with invocation.prepare_expert_invocation(hidden, ids, probs, None, weights, resources) as result:
            assert result is route
            assert route.forward_preparation is (prepared if route_mode == "bounded_device" else None)
            resources.workspace.release.assert_not_called()
    resources.prepare_auto_workspace.assert_called_once_with(128, 1)
    resources.workspace.release.assert_called_once()


@pytest.mark.usefixtures("compile_tiling_only")
@pytest.mark.parametrize("rank", [0, 1])
def test_shared_tiling_failure_reports_rank_and_local_cause(monkeypatch, rank):
    """Check shared tiling failure reports rank and local cause."""
    spec = MegaMoeSpec(128, 64, 64, 2, 1, None, 256, 2, None, rank, 32, auto_tokens=True,
                       precision='mxfp8', shared_intermediate_size=64)
    tokens = 1 - rank
    hidden = torch.empty((tokens, 64), dtype=torch.bfloat16)
    ids, probs = torch.zeros((tokens, 1), dtype=torch.int32), torch.ones((tokens, 1))
    workspace = Mock(route_cache=OrderedDict(), route_header_cache=OrderedDict())
    resources = SimpleNamespace(spec=spec, workspace=workspace, prepare_auto_workspace=Mock(), placement=None)
    layer = SimpleNamespace(
        ep_size=2, _planner=None, _prepare_forward_inputs=Mock(return_value=(hidden, (hidden, hidden), None)),
        _get_execution_resources=Mock(return_value=resources),
        _backend=SimpleNamespace(prepare_shared_tilings=backend.prepare_shared_tilings, forward=Mock()),
    )
    # pylint: disable-next=protected-access
    layer._prepare_invocation = MethodType(MegaMoeExperts._prepare_invocation, layer)
    healthy = [[0, 1, 0, 1, 0], [0, 0, 0, 0, 0]]
    # pylint: disable-next=protected-access
    cached = Mock(raw=healthy, signature=route_module._route_cache_signature(spec, hidden.device))
    if rank == 1:
        # pylint: disable-next=protected-access
        key = cached.signature, route_module._route_descriptor_key(healthy)
        workspace.route_cache[key] = cached
        workspace.route_cache_probe_after = 0
    # pylint: disable-next=protected-access
    failed = [[0, 1, route_module._SHARED_TILING_ERROR_MASK, 1, 0], healthy[1]]

    def gather(output, payload, *, group, async_op):
        assert group is spec.ep_group and async_op
        assert payload.tolist() == failed[rank]
        output.copy_(torch.tensor(failed, dtype=payload.dtype).flatten())
        return Mock()

    monkeypatch.setattr(torch.npu, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(route_module.dist, 'all_gather_into_tensor', gather)
    monkeypatch.setattr(route_module, '_permute_topk_input', lambda x, indices: (x, indices.flatten()))
    monkeypatch.setattr(bmm_mxfp8, '_native_tiling', Mock(side_effect=AttributeError('missing DoOpTilingForCompile')))
    bmm_mxfp8.clear_mx_bmm_tiling_cache()
    try:
        with torch.no_grad(), pytest.raises(ValueError, match=r"tiling failed on EP ranks \[0\]") as caught:
            MegaMoeExperts.forward(layer, hidden, ids, probs, expert_weights=(hidden, hidden),
                                   shared_expert_weights=(hidden, hidden))
    finally:
        bmm_mxfp8.clear_mx_bmm_tiling_cache()
    assert (caught.value.__cause__ is not None) == (rank == 0)
    assert ('Shared expert up (NT, (1, 128, 64))' in str(caught.value)) == (rank == 0)
    assert ('missing DoOpTilingForCompile' in str(caught.value)) == (rank == 0)
    cached.wait.assert_not_called()
    resources.prepare_auto_workspace.assert_not_called()
    # pylint: disable-next=protected-access
    layer._backend.forward.assert_not_called()


@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_mx_tail_plans_keep_complete_communication_coverage(mode):
    """Cover every source and destination fragment in a tail plan."""
    spec = MegaMoeSpec(640, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       dispatch_mode=mode, dispatch_split=512, combine_split=512,
                       transport_engine='udma', precision='mxfp8')
    for forward in (True, False):
        program = build_mxfp8_runtime(spec, forward=forward)
        for name in ('dispatch', 'combine'):
            op = program.graph.get_op(name)
            assert op.task_num == spec.num_experts * 2
            assert op.split_value == 512
        assert program.config.queue_layout == 2


@pytest.mark.parametrize("forward,activation_task", [(True, MX_SWIGLU_TASK), (False, MX_SWIGLU_GRAD_TASK)])
@pytest.mark.parametrize("clamp_limit", [None, 0.5])
def test_mx_clamp_descriptor(forward, activation_task, clamp_limit):
    """Send the same clamp to every activation worker without clipping inputs or upstream gradients."""
    spec = MegaMoeSpec(128, 512, 128, 24, 8, 1.25, 1024, 4, None, 0, 32,
                       architecture=3510, precision="mxfp8",
                       activation_parameters=SwiGLUParameters(clamp_limit=clamp_limit))
    data = build_mxfp8_runtime(spec, forward=forward).quant_descriptors
    records = list(struct.iter_unpack("<IHH8IfI2Q", data))
    expected_tasks = {activation_task, MX_QUANT_TASK}
    assert {record[9] for record in records} == expected_tasks
    for record in records:
        assert record[1] == 3
        expected = (clamp_limit or 0.0) if record[9] == activation_task else 0.0
        assert record[11] == expected


def _plan_resources(spec):
    """Use the production plan caches without allocating an NPU workspace."""
    resources = backend.Resources.__new__(backend.Resources)
    resources.spec = spec
    resources._token_capacity = spec.local_num_tokens  # pylint: disable=protected-access
    resources._plans = OrderedDict()  # pylint: disable=protected-access
    resources._shared_templates = OrderedDict()  # pylint: disable=protected-access
    return resources


def test_mx_plan_cache_distinguishes_committed_token_coverage():
    """Check plan coverage and reuse within the committed source capacity."""
    resources = backend.Resources.__new__(backend.Resources)
    resources.spec = MegaMoeSpec(128, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                                 transport_engine='udma', precision='mxfp8')
    resources._token_capacity = 1024  # pylint: disable=protected-access
    resources._plans = OrderedDict()  # pylint: disable=protected-access
    with patch.object(backend, '_device_runtime', side_effect=lambda host, device, spec: host):
        small = resources.plan_for_capacity(8192, 'cpu', tokens=128)
        large = resources.plan_for_capacity(8192, 'cpu', tokens=640)
        assert resources.plan_for_capacity(8192, 'cpu', tokens=128) is small
        assert small.spec.local_num_tokens == 128
        assert large.spec.local_num_tokens == 640
        assert small.forward.graph.get_op('dispatch').task_num < large.forward.graph.get_op('dispatch').task_num
        with pytest.raises(ValueError, match='committed'):
            resources.plan_for_capacity(8192, 'cpu', tokens=2048)


def test_mx_checkpoint_rebuilds_saved_columns_only_for_training():
    """Replaying a checkpoint must retain columns even after caching a no-grad forward."""
    spec = MegaMoeSpec(128, 512, 128, 8, 2, None, 512, 2, None, 0, 4, dispatch_mode='pull',
                       transport_engine='udma', architecture=3510, precision='mxfp8', apply_probs_before_fc2=True,
                       fuse_token_permute=True, forward_dispatch_dtype='mxfp8')
    resources = _plan_resources(spec)
    with patch.object(backend, '_device_runtime', side_effect=lambda host, device, spec: host):
        no_grad = resources.plan_for_capacity(512, 'cpu', retain_backward=False)
        training = resources.plan_for_capacity(512, 'cpu')
        assert not no_grad.forward.save_x_columns and no_grad.backward is None
        assert training.forward.save_x_columns and training.backward is not None
        assert resources.plan_for_capacity(512, 'cpu', retain_backward=False) is no_grad


def test_mx_plan_cache_promotes_forward_only_shared_plan():
    """Dual-axis inference and training share the forward plan for equal row counts."""
    spec = MegaMoeSpec(128, 512, 128, 8, 2, 1.25, 512, 2, None, 0, 32,
                       precision="mxfp8", shared_intermediate_size=128, shared_single_axis=False)
    resources = _plan_resources(spec)
    inference = backend.SharedMatmulTilings(128, {}, None)
    training = backend.SharedMatmulTilings(128, {}, {})
    with (patch.object(backend, 'build_mxfp8_runtime'), patch.object(backend, '_device_runtime') as upload,
          patch.object(backend, '_bind_shared_tilings', side_effect=lambda template, *_: template) as rebind):
        first = resources.plan_for_capacity(512, 'cpu', shared_tilings=inference)
        assert first.backward is None
        assert resources.plan_for_capacity(512, 'cpu', shared_tilings=inference) is first
        promoted = resources.plan_for_capacity(512, 'cpu', shared_tilings=training)
        assert promoted.forward is first.forward and promoted.backward is not None
        rebind.assert_called_once_with(first.forward, training.forward, training.rows)
        assert resources.plan_for_capacity(512, 'cpu', shared_tilings=training) is promoted
        assert upload.call_count == 2


@pytest.mark.parametrize("streamk", [False, True])
def test_whole_shared_queues_rebind_exact_tilings_on_token_change(monkeypatch, streamk):
    """Fresh Dense and Stream-K plans agree byte for byte with template reuse."""
    spec = MegaMoeSpec(
        256, 512, 128, 8, 2, 1.25, 512, 2, None, 0, 32, architecture=3510, precision="mxfp8",
        transport_engine="udma", shared_intermediate_size=128, shared_stage_endpoints=("down", "dx"),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True), apply_probs_before_fc2=True,
        fuse_token_permute=True, forward_dispatch_dtype="mxfp8", shared_single_axis=True,
    )

    def make_tiling(layout, m, n, k, *_args, **_kwargs):
        key = {"NT": 0x20014, "NN": 0x20010, "TN": 0x20011}[layout]
        if streamk and layout == "NN":
            return bmm_mxfp8.MxBmmTiling(key | (11 << 8), struct.pack("<3I156x", m, n, k), 16)
        return bmm_mxfp8.MxBmmTiling(key, struct.pack("<3I52x", m, n, k))

    monkeypatch.setattr("hyper_multicore.modules.mega_moe.indexed.shared_expert.make_mx_bmm_tiling", make_tiling)
    device = torch.device("cpu")

    resources = _plan_resources(spec)
    first_tilings = backend.prepare_shared_tilings(spec, 255, device, with_backward=True)
    next_tilings = backend.prepare_shared_tilings(spec, 250, device, with_backward=True)
    first = resources.plan_for_capacity(512, device, shared_tilings=first_tilings)
    with patch.object(backend, "build_mxfp8_runtime", side_effect=AssertionError("rebuilt whole-expert queues")):
        rebound = resources.plan_for_capacity(512, device, shared_tilings=next_tilings)
        assert resources.plan_for_capacity(512, device, shared_tilings=first_tilings) is first
        # A changed CANN context may change bytes for an otherwise identical shape.
        old_forward = dict(first_tilings.forward)
        up = next(iter(old_forward))
        old = old_forward[up]
        changed_data = old.data[:-1] + bytes([old.data[-1] ^ 1])
        old_forward[up] = replace(old, data=changed_data)
        changed = resources.plan_for_capacity(512, device, shared_tilings=replace(first_tilings, forward=old_forward))
        assert changed is not first
        assert changed.forward.runtime is first.forward.runtime
        assert changed.forward.host.bmm_descriptors != first.forward.host.bmm_descriptors
        assert resources.plan_for_capacity(512, device, shared_tilings=first_tilings) is first
    fresh = _plan_resources(spec).plan_for_capacity(512, device, shared_tilings=next_tilings)
    for original, actual, expected in ((first.forward, rebound.forward, fresh.forward),
                                       (first.backward, rebound.backward, fresh.backward)):
        assert actual.runtime is original.runtime
        assert actual.bmm is not original.bmm
        assert serialize_runtime_config(actual.host.config) == serialize_runtime_config(expected.host.config)
        assert actual.host.shared_buffer_names == expected.host.shared_buffer_names
        assert actual.host.shared_scratch_bytes == expected.host.shared_scratch_bytes
        assert actual.host.bmm_descriptors == expected.host.bmm_descriptors
        assert not torch.equal(actual.bmm, original.bmm)
    assert first.forward.shared_group.item() == 255
    assert rebound.forward.shared_group.item() == 250


def test_push_mx_receive_views_follow_restarted_storage():
    """Rebuild aliases even when a heap restart preserves the receive capacity."""
    spec = MegaMoeSpec(128, 64, 128, 2, 1, None, 128, 1, None, 0, 32,
                       precision="mxfp8", dispatch_mode="push", forward_dispatch_dtype="mxfp8")
    workspace = MegaMoeWorkspace(shared=True)
    hidden = torch.empty(128, 64, dtype=torch.bfloat16)
    previous = None
    for capacity in (128, 128, 256):
        allocations = _bound_workspace_allocations(spec, hidden.dtype, capacity)
        tensors = tuple(torch.empty(target.shape, dtype=target.dtype) for _, target in allocations)
        workspace.bind_restarted_allocations(spec, hidden.dtype, hidden.device, capacity, tensors)
        assert workspace.mx_receive_views is None and workspace.shared_forward_scratch is None
        with torch.inference_mode():
            q, scale = _mx_receive_views(workspace, spec.hidden_size)
        assert not q.is_inference() and not scale.is_inference()
        assert q.data_ptr() == workspace.expert_buffer.data_ptr()
        assert scale.data_ptr() == q.data_ptr() + capacity * spec.hidden_size
        assert previous is None or previous.data_ptr() != q.data_ptr()
        repeated = _mx_receive_views(workspace, spec.hidden_size)
        assert repeated[0] is q and repeated[1] is scale
        previous = q
        workspace.shared_forward_scratch = ((), {})


@pytest.mark.parametrize("rows", [1, 65, 8192])
def test_pull_mx_receive_views_use_private_allocations(rows):
    """Batched Pull allocation must retain one byte per element and two scales per 64 columns."""
    spec = MegaMoeSpec(128, 128, 128, 2, 1, None, rows, 1, None, 0, 32,
                       precision="mxfp8", dispatch_mode="pull")
    workspace = MegaMoeWorkspace(shared=True)
    elements, height, width = _mx_private_sizes(spec, rows)
    assert (elements, height, width) == (rows * 128, rows, 4)
    data = torch.empty(elements, dtype=torch.uint8)
    aux = torch.empty(height, width, dtype=torch.uint8)
    (x, scale), source, scratch = _mx_private_views(workspace, spec, data, aux)
    assert x.shape == (rows, 128) and x.dtype == torch.float8_e4m3fn
    assert scale.shape == (rows, 2, 2) and scale.dtype == torch.uint8
    assert x.data_ptr() == data.data_ptr() and scale.data_ptr() == aux.data_ptr()
    assert source is None and scratch is None and workspace.mx_receive_views is None


def test_full_replay_scratch_uses_current_input_and_separates_streams():
    """Keep only destinations, and drop them when shape, scratch size or stream changes."""
    spec = MegaMoeSpec(128, 64, 128, 2, 1, None, 128, 1, None, 0, 32,
                       precision="mxfp8", shared_intermediate_size=128, shared_single_axis=True,
                       recompute=MegaMoeRecomputeOptions(shared="full"))
    workspace = MegaMoeWorkspace(shared=True, lease_stream=object())
    hidden = torch.empty(128, 64, dtype=torch.bfloat16)

    def prepare(tensor, scratch=256):
        return execution.prepare_shared_forward_buffers(tensor, spec, scratch, retain_backward=True,
                                                        workspace=workspace)

    first = prepare(hidden)
    first.update(w1=hidden, group=torch.tensor([128]))
    saved = _shared_forward_state(hidden, first, spec.recompute)
    assert saved[0] is first['group'] and saved[1] is hidden
    assert all(tensor.numel() == 0 for tensor in saved[2:])
    other = torch.ones_like(hidden)
    second = prepare(other)
    assert second['output'] is first['output'] and second['gate_up'] is first['gate_up']
    assert second['x'].data_ptr() == other.data_ptr()
    assert not {'w1', 'group', 'x'}.intersection(workspace.shared_forward_scratch[1])
    workspace.lease_stream = object()
    switched = prepare(hidden)
    assert switched['output'] is not first['output']
    resized = prepare(hidden, 512)
    assert resized['bmm_scratch'].numel() == 512
    assert resized['gate_up'] is not switched['gate_up']
    shorter = prepare(hidden[:63], 512)
    assert shorter['gate_up'].shape == (63, 256)
    workspace._free_local_tensors()  # pylint: disable=protected-access
    assert workspace.shared_forward_scratch is None


def test_mx_early_preparation_preserves_pending_invocation_buffers():
    """A shared plan must never reuse activations or event views of an older call."""
    resources = backend.Resources.__new__(backend.Resources)
    resources.spec = SimpleNamespace(dispatch_mode='pull', hidden_size=64,
                                     intermediate_size=128, local_experts=6, forward_dispatch_dtype='bf16')
    first_event, second_event = torch.zeros(16), torch.ones(16)
    resources.workspace = SimpleNamespace(prepare_event_counters=Mock(side_effect=[first_event, second_event]))
    plan = SimpleNamespace(spec=resources.spec, forward=SimpleNamespace(host=SimpleNamespace(save_x_columns=False)))
    resources.plan_for_capacity = Mock(return_value=plan)
    rows = torch.empty((128, 64), dtype=torch.bfloat16)
    first = resources.prepare_forward(128, 128, rows)
    tilings = object()
    second = resources.prepare_forward(256, 256, rows, shared_tilings=tilings)
    assert first[0] is second[0] is plan
    for prepared_invocation, capacity, event in ((first, 128, first_event), (second, 256, second_event)):
        buffers, found_event = prepared_invocation[1]
        assert found_event is event
        assert buffers.dispatch.shape == (capacity, 64)
        assert buffers.up.shape == (capacity, 256)
        assert buffers.down.shape == (capacity, 64)
        assert buffers.x[0].shape == (capacity, 64)
        assert buffers.activation[0].shape == (capacity, 128)
    assert first[1][0].dispatch.data_ptr() != second[1][0].dispatch.data_ptr()
    assert first[1][0].x[2].data_ptr() != second[1][0].x[2].data_ptr()
    assert first[1][0].up.data_ptr() != second[1][0].up.data_ptr()
    assert [call.kwargs for call in resources.plan_for_capacity.call_args_list] == [
        {'tokens': 128, 'shared_tilings': None, 'retain_backward': True},
        {'tokens': 256, 'shared_tilings': tilings, 'retain_backward': True},
    ]


@pytest.mark.parametrize('early, wave, missing_combine', [
    (False, False, False), (True, False, False), (True, True, False), (True, False, True),
])
def test_mx_forward_consumes_current_invocation_preparation(early, wave, missing_combine):
    """Default and budget launches bind this invocation's operands and events."""
    hidden = torch.zeros(2, 64, dtype=torch.bfloat16)
    spec = MegaMoeSpec(2, 64, 128, 2, 1, None, 128, 1, None, 0, 32,
                       dispatch_mode='pull', precision='mxfp8', fuse_token_unpermute=missing_combine)
    workspace = SimpleNamespace(source_buffer=torch.empty(8, 64), routed_buffer=torch.zeros(4, 64),
                                prepare_event_counters=Mock(return_value=torch.zeros(16)))
    host = SimpleNamespace(combine_event=0, save_x_columns=False)
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(gmm=torch.empty(1), quant=torch.empty(1), host=host))
    resources = SimpleNamespace(spec=spec, workspace=workspace, plan_for_capacity=Mock(return_value=plan))
    prepared = _prepare_forward_buffers(workspace, spec, 128, hidden)
    events = torch.zeros(32)
    metadata = Mock(expert_capacity=128, plan_tokens=2)
    metadata.for_kernel.return_value = metadata
    wave_scratch = torch.zeros(32, dtype=torch.uint8) if wave else None
    route = SimpleNamespace(metadata=metadata, routed_tokens=hidden, unpermute_mapping=torch.arange(2),
                            forward_preparation=(plan, (prepared, events)) if early else None,
                            launch_scratch=wave_scratch, indexed_dispatch=False)
    weight = SimpleNamespace(col_data=torch.empty(1), col_scale=torch.empty(1))
    adapter = execution.MXFP8Execution(resources)
    with (patch.object(adapter, '_launch') as launch,
          patch.object(execution.torch_npu, 'npu_moe_token_unpermute', return_value=hidden.clone())):
        if missing_combine:
            with pytest.raises(RuntimeError, match="fuse_token_unpermute requires a forward Combine completion event"):
                adapter.forward(hidden, route, torch.ones(2, 1), weight, weight, True)
            launch.assert_not_called()
            return
        adapter.forward(hidden, route, torch.ones(2, 1), weight, weight, True)
    buffers, runtime, found_events = launch.call_args.args
    assert launch.call_args.kwargs.get('wave_scratch') is wave_scratch
    assert runtime is plan.forward
    assert buffers[2] is workspace.source_buffer
    if early:
        assert buffers[0] is prepared.dispatch and found_events is events
        resources.plan_for_capacity.assert_not_called()
        workspace.prepare_event_counters.assert_not_called()
    else:
        resources.plan_for_capacity.assert_called_once_with(128, hidden.device, tokens=2, shared_tilings=None,
                                                               retain_backward=True)
        workspace.prepare_event_counters.assert_called_once_with(forward=True)

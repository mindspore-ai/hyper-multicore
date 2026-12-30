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
"""Device routing configuration and the no-readback routing contract."""
from contextlib import closing, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.modules.mega_moe import route
from hyper_multicore.modules.mega_moe.indexed import fused_route
from hyper_multicore.modules.mega_moe.indexed.backend import Resources
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.route import (
    _allocate_route_indices,
    _prepare_device_metadata_route,
    _unpack_route_offsets,
)
from hyper_multicore.modules.mega_moe.spec import _device_route_capacity
from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN
from tests.ut.modules.mega_moe.test_preparation import specification, packed_metadata


def test_device_route_is_opt_in_and_resolved_once():
    """Keep exact and bounded selection local to the executor configuration."""
    kwargs = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 8, "top_k": 2}
    # pylint: disable=protected-access
    exact = MegaMoeExperts(**kwargs)
    bounded = MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(route_mode="bounded_device"))
    try:
        assert exact._resource_group.specification['route_mode'] == 'exact'
        assert bounded._resource_group.specification['route_mode'] == 'bounded_device'
    finally:
        exact.close()
        bounded.close()


def test_device_route_rejects_bf16_push():
    with pytest.raises(ValueError, match='requires Pull'):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2,
                       tuning_options=MegaMoeTuningOptions(dispatch_mode='push', route_mode='bounded_device'))


def test_invalid_device_route_setting_is_rejected():
    kwargs = {"hidden_size": 512, "intermediate_size": 128, "num_experts": 8, "top_k": 2}
    with pytest.raises(ValueError, match='route_mode must be exact or bounded_device'):
        MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(route_mode='invalid'))
    with pytest.raises(ValueError, match='bounded_device route_mode'):
        MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(device_route_token_bound=4096))


def test_pull_keeps_balanced_receive_capacity():
    spec = replace(specification(), num_experts=384, ep_size=64, top_k=8,
                   hidden_size=5120, dispatch_mode="pull", route_mode="bounded_device")
    assert _device_route_capacity(spec, 4096) == 32768
    assert _device_route_capacity(spec, 0) == 128
    with pytest.raises(ValueError, match='int32'):
        _device_route_capacity(spec, 2**30)


@pytest.mark.parametrize('mode', ['exact', 'bounded_device'])
def test_exact_and_bounded_routes_keep_separate_selection(mode):
    """Only the explicit device routing option selects the bounded route."""
    spec = replace(specification(), auto_tokens=True, route_mode=mode)
    tensor = SimpleNamespace(device=SimpleNamespace(type='npu'))
    workspace = object()
    expected = object()
    with (patch.object(route, '_validate_topk_inputs'),
          patch.object(route, '_prepare_dynamic_route', return_value=expected) as exact,
          patch.object(route, '_prepare_device_metadata_route', return_value=expected) as bounded):
        found = route.prepare_topk_route(tensor, torch.empty(0, dtype=torch.int32), object(), spec, None, workspace,
                                         prepare_workspace=Mock())
    assert found is expected
    assert exact.called == (mode == "exact")
    assert bounded.called == (mode == "bounded_device")


@pytest.mark.parametrize(('device', 'auto_tokens', 'workspace', 'message'), [
    ('cpu', True, object(), 'requires automatic NPU'),
    ('npu', False, object(), 'requires automatic NPU'),
    ('npu', True, None, 'requires automatic NPU'),
])
def test_explicit_device_route_never_falls_back(device, auto_tokens, workspace, message):
    """Reject unsupported inputs when device routing is enabled."""
    spec = replace(specification(), auto_tokens=auto_tokens, route_mode="bounded_device")
    tensor = SimpleNamespace(device=SimpleNamespace(type=device))
    with (patch.object(route, '_validate_topk_inputs'),
          pytest.raises(ValueError, match=message)):
        route.prepare_topk_route(tensor, torch.empty(0, dtype=torch.int32), object(), spec, None, workspace)


@pytest.mark.parametrize('initial_tokens,ep,wave', [(0, 64, False), (4096, 64, True), (16512, 64, True),
                                                   (16512, 1, False)],
                         ids=['cold', 'grow-wave', 'warm-wave', 'warm-singleton'])
def test_long_unaligned_route_keeps_indexed_dispatch(initial_tokens, ep, wave, monkeypatch):
    """Preserve indexed Dispatch when a large route creates or grows the source buffer."""
    tokens, plan_tokens, experts, top_k = 16385, 16512, 16 * ep, 8
    spec = replace(specification(), route_mode="bounded_device", ep_size=ep, num_experts=experts,
                   num_cube_cores=32, top_k=top_k, fuse_token_permute=True)
    hidden = torch.zeros((tokens, spec.hidden_size), dtype=torch.bfloat16)
    flat_ids = torch.arange(tokens * top_k, dtype=torch.int32) % experts
    ids = flat_ids.view(tokens, top_k)
    probabilities = torch.ones_like(ids, dtype=torch.float32)
    counts = torch.zeros((ep, experts), dtype=torch.int32)
    metadata = _unpack_route_offsets(*packed_metadata(counts, spec), spec, plan_tokens)
    fields = ('dispatch_src_off', 'dispatch_target_off', 'dispatch_size', 'combine_src_off',
              'combine_target_off', 'combine_size', 'group_list')
    views = [getattr(metadata.for_kernel(unit), attr) for unit in (1, spec.hidden_size) for attr in fields]
    workspace = SimpleNamespace(routed_slots=0, source_buffer=None, dispatch_indices=None,
                                route_preparation_stream=Mock(), wait_for_reuse=Mock())

    def reserve(rows, capacity):
        del capacity
        slots = rows * top_k
        if workspace.routed_slots < slots:
            index_words = 8 * ((slots + 7) // 8 * 8) + 3 * ep
            workspace.source_buffer = torch.empty((slots, spec.hidden_size), dtype=hidden.dtype)
            workspace.dispatch_indices = torch.zeros(index_words, dtype=torch.int32)
            workspace.routed_slots = slots

    reserve(initial_tokens, None)
    expected_sort_words = 6 * ((flat_ids.numel() + 7) // 8 * 8)
    expected_end = 8 * ((flat_ids.numel() + 7) // 8 * 8) + 3 * ep
    submitted_indices = []
    recorded_tensors = []

    scratch = torch.zeros(256, dtype=torch.uint8) if wave else None

    def _indexed(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound, expert_order):
        assert not expert_order
        assert pull and wave_compute_rows == source_token_bound == 0
        assert scratch_bytes == (256 if wave else 0)
        if ep == 1:
            workspace.wait_for_reuse.assert_called_once_with(stream=workspace.route_preparation_stream)
        else:
            workspace.wait_for_reuse.assert_not_called()
        payload = operands[-2]
        assert operands[-1] == 64
        assert (payload is workspace.dispatch_indices) == (initial_tokens == plan_tokens)
        submitted_indices.append(payload)
        payload[expected_sort_words:expected_end].fill_(5)
        return [*views, scratch] if wave else views

    monkeypatch.setattr(route.torch.npu, 'current_stream', lambda _: Mock())
    monkeypatch.setattr(route.torch.npu, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(route, '_dynamic_route_payload', lambda *_, **__: (counts[0], object(), False))
    monkeypatch.setattr(route, '_start_dynamic_gather', lambda *_: (counts, Mock()))
    monkeypatch.setattr(route.multicore_ops, 'bounded_indexed_route', _indexed)
    monkeypatch.setattr(route, '_permute_dynamic_pull', Mock(side_effect=AssertionError('external Permute')))
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda tensor, _: recorded_tensors.append(tensor))
    monkeypatch.setattr(route, 'device_ub_bytes', lambda _: 256 * 1024)
    result = _prepare_device_metadata_route(hidden, ids, flat_ids, spec, None, workspace, 15, reserve,
                                    size_launch_scratch=(lambda _: 256) if wave else None,
                                    probabilities=probabilities)
    assert result.indexed_dispatch
    assert result.launch_scratch is scratch
    assert result.metadata.local_num_tokens == tokens
    assert result.metadata.plan_tokens == plan_tokens
    assert workspace.routed_slots == plan_tokens * top_k
    assert any(tensor is submitted_indices[0] for tensor in recorded_tensors) == (initial_tokens < plan_tokens)
    assert int(workspace.dispatch_indices[expected_sort_words]) == 5
    assert int(workspace.dispatch_indices[expected_end - 1]) == 5


@pytest.mark.parametrize("dispatch_mode", ["pull", "push"])
def test_exact_indexed_route_uses_group_bound_and_local_execution_capacity(monkeypatch, dispatch_mode):
    """Different source lengths share a record stride while retaining only real token slots."""
    pull = dispatch_mode == "pull"
    spec = replace(specification(), fuse_token_permute=True, route_mode="exact", dispatch_mode=dispatch_mode,
                   forward_dispatch_dtype="bf16" if pull else "mxfp8")
    hidden = torch.ones((3, spec.hidden_size), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]] * 3, dtype=torch.int32)
    wire = torch.tensor([[0, 3, 15, 3, 3, 0, 0], [0, 129, 15, 10, 10, 119, 119]], dtype=torch.int32)
    counts = wire[:, 3:]
    metadata = _unpack_route_offsets(*packed_metadata(counts, spec), spec, 256)
    fields = ('dispatch_src_off', 'dispatch_target_off', 'dispatch_size', 'combine_src_off',
              'combine_target_off', 'combine_size', 'group_list')
    views = [getattr(metadata.for_kernel(unit), name) for unit in (1, spec.hidden_size) for name in fields]
    workspace = SimpleNamespace(routed_slots=0, expert_capacity=0, source_buffer=None, dispatch_indices=None,
                                route_preparation_stream=Mock())
    extent = 256 * spec.top_k
    record_begin, scratch_words = 6 * extent, 8 * extent + 3 * spec.ep_size

    def _reserve(tokens, maximum):
        assert (tokens, maximum) == (256, 238)
        workspace.routed_slots = extent
        workspace.source_buffer = torch.empty((extent, spec.hidden_size), dtype=hidden.dtype)
        workspace.dispatch_indices = torch.zeros(scratch_words, dtype=torch.int32)

    def _indexed(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound, expert_order):
        assert not expert_order
        assert operands[4:7] == (238, 3, 2)
        assert pull == (dispatch_mode == "pull")
        assert not scratch_bytes and not wave_compute_rows and source_token_bound == 256
        assert operands[9].numel() == ids.numel()
        storage = operands[10]
        if pull:
            assert storage.numel() == scratch_words
            storage[record_begin:].fill_(5)
        return views

    monkeypatch.setattr(route.torch.npu, 'current_stream', lambda _: Mock())
    monkeypatch.setattr(route.torch.npu, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(route, '_dynamic_route_payload', lambda *_, **__: (counts[0], wire, False))
    monkeypatch.setattr(route, '_start_dynamic_gather', lambda *_: (wire, Mock()))
    monkeypatch.setattr(route.multicore_ops, 'bounded_indexed_route', _indexed)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *_: None)
    monkeypatch.setattr(route, 'device_ub_bytes', lambda _: 256 * 1024)
    result = _prepare_device_metadata_route(hidden, ids, ids.flatten(), spec, None, workspace, 15, _reserve,
                                    probabilities=torch.ones_like(ids, dtype=torch.float32))
    assert result.indexed_dispatch and result.maximum_received_slots == 238
    assert result.metadata.expert_capacity == 26
    assert result.unpermute_mapping.numel() == ids.numel()
    if pull:
        assert result.indexed_layout_mapping.numel() == extent
        assert result.unpermute_mapping.data_ptr() == result.indexed_layout_mapping.data_ptr()
        assert int(workspace.dispatch_indices[record_begin]) == 5
    else:
        assert result.indexed_layout_mapping is None
        assert result.dispatch_records.numel() == 2 * ids.numel()


def test_oversized_pull_participates_before_rejecting_source(monkeypatch):
    """Peers must receive the invalid length without writing past symmetric storage."""
    spec = replace(specification(), dispatch_mode="pull", route_mode="bounded_device",
                   ep_size=2, num_experts=8, top_k=2, fuse_token_permute=True, device_route_token_bound=128)
    source = torch.zeros(128, spec.hidden_size)
    workspace = SimpleNamespace(routed_slots=256, source_buffer=source)
    hidden = torch.ones(129, spec.hidden_size)
    ids = torch.zeros(129, 2, dtype=torch.int32)
    work, prepare = Mock(), Mock()
    monkeypatch.setattr(route.torch.npu, "current_stream", lambda _: Mock())
    monkeypatch.setattr(route.torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(route, "_dynamic_route_payload", lambda *_, **__: (None, None, False))
    monkeypatch.setattr(route, "_start_dynamic_gather", lambda *_: (None, work))
    with pytest.raises(ValueError, match="device_route_token_bound"):
        _prepare_device_metadata_route(hidden, ids, ids.flatten(), spec, None, workspace, 15, prepare)
    work.wait.assert_called_once_with()
    prepare.assert_not_called()
    assert not source.count_nonzero()


@pytest.mark.parametrize("tokens,same_device,factor,capacity", [(4045, True, 1.25, 40960), (4096, False, 1.0, 32768)])
def test_variable_indexed_push_uses_actual_rows_without_host_sync(tokens, same_device, factor, capacity, monkeypatch):
    """Hold the EP workspace constant without padding the mapping or adding a synchronization."""
    bound, topk = 4096, 8
    spec = replace(specification(), dispatch_mode="push", ep_size=32, num_experts=256, top_k=topk,
                   fuse_token_permute=True, forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
                   device_route_token_bound=bound, device_route_receive_factor=factor)
    hidden = torch.empty((tokens, spec.hidden_size), dtype=torch.bfloat16)
    flat_ids = torch.arange(tokens * topk, dtype=torch.int32) % spec.num_experts
    ids = flat_ids.view(tokens, topk)
    counts = torch.zeros(spec.num_experts, dtype=torch.int32)
    payload = object()
    workspace = SimpleNamespace(routed_slots=bound * topk, expert_capacity=capacity, dispatch_indices=None)
    caller = Mock()
    gather = Mock(return_value=(payload, Mock()))
    prepare_workspace = Mock()

    def _bind(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound, expert_order):
        assert not expert_order
        assert operands[0] is payload
        assert operands[4:7] == (capacity, tokens, topk)
        assert operands[7].numel() == operands[9].numel() == tokens * topk
        assert not pull and not scratch_bytes and not wave_compute_rows and source_token_bound == bound
        return ([counts] * 6 + [counts[:spec.local_experts]]) * 2

    monkeypatch.setattr(route.torch.npu, "current_stream", lambda _: caller)
    scope = Mock(return_value=nullcontext())
    monkeypatch.setattr(route.torch.npu, "current_device", lambda: hidden.device.index if same_device else 1)
    monkeypatch.setattr(route.torch.npu, "stream", scope)
    monkeypatch.setattr(route, "_dynamic_route_payload", lambda *_, **__: (counts, payload, False))
    monkeypatch.setattr(route, "_start_dynamic_gather", gather)
    monkeypatch.setattr(route.multicore_ops, "bounded_indexed_route", _bind)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(route, "device_ub_bytes", lambda _: 256 * 1024)
    meta = _prepare_device_metadata_route(
        hidden, ids, flat_ids, spec, None, workspace, 15, prepare_workspace,
        probabilities=torch.ones_like(ids, dtype=torch.float32),
    )
    assert meta.caller_stream is (caller if same_device else None)
    assert scope.call_count == int(not same_device)
    assert meta.received_counts.shape == (spec.ep_size, spec.local_experts)
    assert meta.received_counts.data_ptr() == meta.metadata.combine_size.data_ptr()
    assert meta.metadata.local_num_tokens == tokens
    assert meta.metadata.plan_tokens == bound and meta.metadata.expert_capacity == capacity
    assert meta.dispatch_records.numel() == 2 * tokens * topk
    prepare_workspace.assert_called_once_with(bound, capacity)
    gather.assert_called_once_with(payload, spec)
    caller.synchronize.assert_not_called()


@pytest.mark.parametrize('fail,growth,feature', [
    (False, False, None), (False, True, None), (True, False, None), (True, True, None),
    (False, False, 'wave'), (False, True, 'wave'),
    (False, False, 'shared'), (False, True, 'shared'), (True, False, 'shared'), (False, False, 'invalid_shared'),
    (False, False, 'shared_wave'), (False, True, 'shared_wave'),
])
def test_bounded_route_orders_permutation_and_metadata_without_host_readback(fail, growth, feature):
    """Overlap steady permutation with count exchange and order scratch with metadata."""
    wave = feature in ('wave', 'shared_wave')
    invalid_shared = feature == 'invalid_shared'
    shared = feature in ('shared', 'shared_wave', 'invalid_shared')
    spec = replace(specification(), route_mode="bounded_device",
                   shared_intermediate_size=64 if shared else None)
    tokens, plan_tokens = 3, 128
    events = []
    work = Mock()
    work.wait.side_effect = lambda: events.append('gather_wait')
    caller = SimpleNamespace(wait_stream=lambda stream: events.append('join'))
    side = SimpleNamespace(wait_stream=lambda stream: None,
                           synchronize=lambda: events.append('validate'))
    source = SimpleNamespace(shape=(256, 4)) if not growth else None
    workspace = SimpleNamespace(route_preparation_stream=side, source_buffer=source,
                                routed_slots=256)
    tensor = SimpleNamespace(shape=(tokens, 4), device=SimpleNamespace(type='npu', index=0),
                             numel=lambda: tokens,
                             record_stream=lambda stream: None)
    counts = torch.tensor([2, 1, 2, 1], dtype=torch.int32)
    packed = packed_metadata(torch.stack((counts, counts)), spec)
    metadata = _unpack_route_offsets(*packed, spec, plan_tokens)
    fields = ('dispatch_src_off', 'dispatch_target_off', 'dispatch_size', 'combine_src_off',
              'combine_target_off', 'combine_size', 'group_list')
    views = [getattr(metadata.for_kernel(unit), name) for unit in (1, spec.hidden_size) for name in fields]
    prepared = object()
    launch_scratch = Mock() if wave else None
    shared_buffers = object() if shared and not invalid_shared else None

    def _prepare_local():
        events.append('shared')
        return shared_buffers

    size_launch_scratch = Mock(return_value=256) if wave else None
    prepare_local = Mock(side_effect=_prepare_local) if shared_buffers is not None else None
    def _prepare(*args):
        assert args == (plan_tokens, plan_tokens, tensor)
        events.append('prepare')
        return prepared
    def _permute(*_):
        events.append('permute')
        return tensor, tensor
    def _bind(*_, **options):
        assert options == ({'scratch_bytes': 256} if wave else {})
        events.append('metadata')
        if fail:
            raise RuntimeError('native launch failed')
        return [*views, launch_scratch] if wave else views
    def _prepare_workspace(*_):
        events.append('workspace')
    with (patch.object(route.torch.npu, 'current_stream', return_value=caller),
          patch.object(route.torch.npu, 'stream', return_value=nullcontext()) as stream_scope,
          patch.object(route, '_dynamic_route_payload', return_value=(counts, object(), False)),
          patch.object(route, '_start_dynamic_gather', return_value=(counts, work)),
          patch.object(route.multicore_ops, 'bounded_route', side_effect=_bind),
          patch.object(route, 'device_ub_bytes', return_value=192*1024),
          patch.object(route, '_permute_dynamic_pull', side_effect=_permute),
          patch.object(torch.Tensor, 'record_stream'),
          patch.object(route, '_read_cached_route', side_effect=AssertionError('D2H')),
          patch.object(route, '_read_dynamic_route', side_effect=AssertionError('D2H')),
          patch.object(torch.Tensor, 'tolist', side_effect=AssertionError('D2H'))):
        if fail:
            with pytest.raises(RuntimeError, match='native launch'):
                _prepare_device_metadata_route(
                    tensor, tensor, tensor, spec, None, workspace, 15, _prepare_workspace, _prepare,
                    prepare_local=prepare_local,
                )
        elif invalid_shared:
            with pytest.raises(RuntimeError, match='rejected local expert preparation'):
                _prepare_device_metadata_route(
                    # pylint: disable-next=protected-access
                    tensor, tensor, tensor, spec, None, workspace, route._SHARED_TILING_ERROR_MASK,
                    _prepare_workspace, _prepare,
                )
        else:
            result = _prepare_device_metadata_route(
                tensor, tensor, tensor, spec, None, workspace, 15, _prepare_workspace, _prepare,
                prepare_local=prepare_local, size_launch_scratch=size_launch_scratch,
            )
            assert result.forward_preparation is prepared
            assert result.launch_scratch is launch_scratch
            assert result.local_preparation is shared_buffers
            assert result.metadata.expert_capacity == plan_tokens
            torch.testing.assert_close(result.metadata.group_list, torch.tensor([4, 6]))
            if wave:
                size_launch_scratch.assert_called_once_with(128)
                launch_scratch.record_stream.assert_called_once_with(caller)
            if prepare_local is not None:
                prepare_local.assert_called_once_with()
    if growth or invalid_shared:
        stream_scope.assert_called_once_with(side)
        expected = ['gather_wait', 'metadata']
        if not fail:
            expected.append('validate')
            if shared_buffers is not None:
                expected.append('shared')
            if not invalid_shared:
                expected.extend(['workspace', 'permute', 'prepare'])
        expected.append('join')
    else:
        stream_scope.assert_called_once_with(caller)
        expected = ['workspace', 'permute', 'gather_wait', 'metadata']
        if not fail:
            if shared_buffers is not None:
                expected.append('shared')
            expected.append('prepare')
    assert events == expected


def _route_module(monkeypatch, ep, experts, **kwargs):
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    options = {"dispatch_mode": "push", "forward_dispatch_dtype": "mxfp8", "route_mode": "bounded_device"}
    with patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=ep):
        return MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=experts, top_k=2,
                              precision="mxfp8", tuning_options=MegaMoeTuningOptions(**(options | kwargs)),
                              numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
                              recompute_options=MegaMoeRecomputeOptions(permute=True))


@pytest.mark.parametrize("fault,reason", [("shape", "topk_ids must have shape"),
                                          ("counts", "tokens_per_expert must have shape")])
def test_fused_route_rejected_binding_reports_local_error(monkeypatch, fault, reason):
    """Publish the original error in the first resource exchange before any kernel launch."""
    model = _route_module(monkeypatch, 2, 8)
    try:
        with (patch("hyper_multicore._automatic.register"),
              patch("hyper_multicore._automatic.exchange", side_effect=lambda value: [value]) as exchange,
              pytest.raises(ValueError, match=reason) as error):
            ids = torch.zeros(3, 1 if fault == "shape" else 2, dtype=torch.int32)
            model(torch.empty(3, 512), ids, torch.ones(3, 2), expert_weights=(),
                  tokens_per_expert=torch.zeros(7, dtype=torch.int32))
        exchange.assert_called_once()
        assert exchange.call_args.args[0][-1] == ("ValueError", str(error.value))
    finally:
        model.close()


def test_fused_route_rejects_hidden_shape_only_with_known_envelope():
    """A bound is needed to publish an abort when the source geometry is invalid."""
    spec = replace(specification(), route_mode="bounded_device", device_route_token_bound=256, top_k=2, ep_size=2)
    device = torch.device("cpu")
    resources = SimpleNamespace(workspace=object(), prepare_auto_workspace=Mock(), heap_manager=Mock(device=device))
    with patch.object(fused_route, "abort_fused_route") as reject:
        for bound in (None, 256):
            resources.spec = replace(spec, device_route_token_bound=bound)
            fused_route.reject_input(resources, torch.empty(4), ValueError("shape"))
    reject.assert_called_once_with(spec, resources.workspace, device)
    resources.prepare_auto_workspace.assert_called_once()


@pytest.mark.parametrize("ep,experts", [(1, 257), (3, 261), (64, 256), (65, 1105), (257, 2313)])
def test_fused_route_accepts_divisible_topologies(monkeypatch, ep, experts):
    model = _route_module(monkeypatch, ep, experts)
    try:
        assert model.local_experts == experts // ep
    finally:
        model.close()


@pytest.mark.parametrize("options,reason", [
    ({"fuse_route_metadata": 1}, "fuse_route_metadata"),
    ({"scheduler": MegaMoeSchedulerOptions(policy="token_wave")}, "whole-expert"),
    ({"route_mode": "exact"}, "bounded_device"),
    ({"fuse_route_metadata": False, "route_mode": "exact", "device_route_receive_factor": 1.0}, "bounded_device"),
    ({"device_route_token_bound": -1}, "positive integer"),
])
def test_fused_route_rejects_unsupported_config(monkeypatch, options, reason):
    """Reject incompatible protocols and invalid limits before allocating SHMEM."""
    with pytest.raises((TypeError, ValueError), match=reason):
        _route_module(monkeypatch, 8, 64, **({"fuse_route_metadata": True} | options))


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("dtype", ["bf16", "mxfp8"])
@pytest.mark.parametrize("fused", [True, False])
def test_indexed_capacity_is_independent_of_transport(monkeypatch, mode, dtype, fused):
    """A common source bound and a skew allowance are valid with either metadata producer."""
    with closing(_route_module(monkeypatch, 8, 64, dispatch_mode=mode, forward_dispatch_dtype=dtype,
                               fuse_route_metadata=fused, device_route_token_bound=4071,
                               device_route_receive_factor=1.25)) as layer:
        options = layer._resource_group.specification  # pylint: disable=protected-access
        assert options["fuse_token_permute"] and options["fuse_token_unpermute"]
        assert options["fuse_route_metadata"] is fused
        spec = replace(specification(), dispatch_mode=mode, ep_size=8, num_experts=64, top_k=8,
                       fuse_token_permute=True, device_route_receive_factor=options["device_route_receive_factor"],
                       route_mode="bounded_device")
        assert _device_route_capacity(spec, options["device_route_token_bound"]) == 40832


@pytest.mark.parametrize("factor", [True, 0, 0.99, float("nan"), float("inf"), "1.25", 10**400])
def test_invalid_receive_factor(monkeypatch, factor):
    with pytest.raises(ValueError, match="device_route_receive_factor must be a finite number"):
        _route_module(monkeypatch, 8, 64, device_route_receive_factor=factor)


@pytest.mark.parametrize("override", [
    {"fuse_route_metadata": False},
    {"device_route_receive_factor": 1.0},
    {"input_replay_dtype": "mxfp8"},
    {"scheduler": MegaMoeSchedulerOptions(early_replay_quant_experts=0)},
])
def test_indexed_push_override_requires_separate_workspace(monkeypatch, override):
    """Each override changes the route, storage or replay contract independently."""
    with (
        closing(_route_module(monkeypatch, 8, 64)) as implicit,
        closing(_route_module(monkeypatch, 8, 64, **override)) as changed,
        pytest.raises(ValueError, match="identical configuration"),
    ):
        MegaMoeExperts.share_execution_resources([implicit, changed])


def test_bounded_wave_keeps_standalone_route(monkeypatch):
    """Wave defaults remain compatible with standalone routing and deferred replay."""
    wave = MegaMoeSchedulerOptions(policy="token_wave")
    deferred = replace(wave, early_replay_quant_experts=0)
    with (
        closing(_route_module(monkeypatch, 8, 64, scheduler=wave)) as implicit,
        closing(_route_module(monkeypatch, 8, 64, scheduler=deferred, fuse_route_metadata=False)) as standalone,
    ):
        MegaMoeExperts.share_execution_resources([implicit, standalone])


def test_receive_factor_bounds_skew_without_changing_source_capacity():
    """Bound receive rows by both the requested headroom and distinct expert placement."""
    spec = replace(specification(), route_mode="bounded_device", dispatch_mode="push", top_k=8,
                   hidden_size=3584, num_experts=256, ep_size=32)
    assert _device_route_capacity(spec, 4096) == 40960
    spec = replace(spec, device_route_receive_factor=1.0)
    assert _device_route_capacity(spec, 4096) == 32768
    assert _device_route_capacity(spec, 0) == 128
    assert _device_route_capacity(spec, 129) == 1152
    assert _device_route_capacity(replace(spec, device_route_receive_factor=1.00001), 128) == 1152
    # A token selects distinct experts. At most min(Top-K, local experts) can be on one rank.
    assert _device_route_capacity(replace(spec, ep_size=1), 4096) == 32768
    assert _device_route_capacity(replace(spec, ep_size=8, num_experts=8), 4096) == 32768
    assert _device_route_capacity(replace(spec, num_experts=64, device_route_receive_factor=1e308), 4096) == 262144
    with pytest.raises(ValueError, match="receive capacity"):
        _device_route_capacity(replace(spec, device_route_receive_factor=32), 4096)


@pytest.mark.parametrize("ep,tokens,ids,probs,reason", [
    (1, 257, 257, 257, "device_route_token_bound"),
    (2, 257, 257, 257, "device_route_token_bound"),
    (2, 128, 127, 128, "topk_ids"),
    (2, 128, 128, 129, "topk_weights"),
])
def test_fused_route_rejects_local_error_without_stranding_peers(monkeypatch, ep, tokens, ids, probs, reason):
    """Reject once using the bound workspace and preserve the input error."""
    model = _route_module(monkeypatch, ep, 8, device_route_token_bound=256)
    resources = Resources.__new__(Resources)
    resources.spec = replace(specification(), route_mode="bounded_device", device_route_token_bound=256,
                             device_route_receive_factor=1.0,
                             top_k=2, ep_size=ep, num_experts=8, dispatch_mode="push", fuse_route_metadata=True)
    resources.workspace = object()
    resources.heap_manager = Mock(device=torch.device("cpu"))
    fault = RuntimeError("device rejected this invocation")
    try:
        with (patch.object(model._resource_group, "resources", resources),  # pylint: disable=protected-access
              patch.object(resources, "prepare_auto_workspace") as reserve,
              patch.object(fused_route, "abort_fused_route", side_effect=fault) as reject,
              pytest.raises(ValueError, match=reason) as error):
            model(torch.empty(tokens, 512), torch.zeros(ids, 2, dtype=torch.int32), torch.ones(probs, 2),
                  expert_weights=())
        if ep == 1:
            reserve.assert_not_called()
            reject.assert_not_called()
        else:
            reserve.assert_called_once_with(256, 512)
            reject.assert_called_once_with(resources.spec, resources.workspace, resources.heap_manager.device)
            assert error.value.__cause__ is fault
    finally:
        model.close()


@pytest.mark.parametrize("ep,experts,mode,dtype", [
    (1, 8, "push", "mxfp8"), (32, 256, "push", "mxfp8"), (64, 512, "push", "mxfp8"),
    (2, 2, "pull", "mxfp8"), (8, 64, "pull", "bf16"), (8, 64, "push", "bf16"),
])
def test_fused_route_events_do_not_alias_dispatch_or_backward(ep, experts, mode, dtype):
    """Count all route participants independently of the local quantizers."""
    spec = replace(specification(), graph_kind="staged", architecture=3510, precision="mxfp8",
                   num_experts=experts,
                   ep_size=ep, rank_id=0, num_cube_cores=32, top_k=min(8, experts), hidden_size=3584,
                   intermediate_size=1792, local_num_tokens=4096, receive_capacity=32768,
                   dispatch_mode=mode, route_mode="bounded_device", device_route_token_bound=4096,
                   transport_engine="udma", forward_dispatch_dtype=dtype, backward_dispatch_dtype="mxfp8",
                   fuse_token_permute=True, fuse_token_unpermute=True, apply_probs_before_fc2=True,
                   fuse_route_metadata=True, fuse_backward_epilogue=True,
                   recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    forward = build_mxfp8_runtime(spec, forward=True)
    assert forward.row_plan.route_bound == spec.device_route_token_bound
    event = forward.row_plan.route_event
    if ep > 1:
        assert event >= forward.config.ready_event + 2 * ATOMIC_ADD_VALUE_LEN
    joins = 7 if mode == "pull" and ep > 1 else 4
    assert forward.config.all_event_num_triggers[event:event + joins] == [spec.num_cube_cores] * joins
    if dtype == "mxfp8":
        assert forward.config.all_event_num_triggers[forward.source_quant_event] == spec.num_cube_cores - int(ep > 1)
    else:
        assert not forward.source_quant_event
    backward = build_mxfp8_runtime(spec, forward=False)
    assert backward.row_plan.route_event == 0
    # The extra row index is an operand only. It cannot consume a readiness/join counter.
    for is_forward, original in ((True, forward), (False, backward)):
        ordered = build_mxfp8_runtime(replace(spec, reduction_cores=64), forward=is_forward)
        assert ordered.buffer_count == original.buffer_count + int(is_forward)
        assert ordered.row_plan == original.row_plan
        assert ordered.combine_event == original.combine_event
        assert serialize_runtime_config(ordered.config) == serialize_runtime_config(original.config)
        if not is_forward:
            restore = ordered.graph.get_op("backward_restore_dx")
            assert restore.diagnostic_stage_name == "BackwardRestoreDxExpertOrder"


def test_expert_order_accepts_wide_rows_and_requires_exact_sort_keys():
    """H tiling is independent of the FP32 representation of expert IDs."""
    resources = Resources.__new__(Resources)
    spec = replace(specification(), graph_kind="staged", architecture=3510, precision="mxfp8", reduction_cores=64,
                   transport_engine="udma", fuse_token_permute=True, fuse_token_unpermute=True)
    # pylint: disable=protected-access
    with patch("hyper_multicore.modules.mega_moe.indexed.backend.require_mxfp8_backend"):
        for hidden in (3584, 9856, 9920, 12288, 16384, 32768):
            resources.spec = replace(spec, hidden_size=hidden, num_experts=256)
            resources._initial_plan(None)
        resources.spec = replace(spec, hidden_size=512, num_experts=2**24 + 2)
        with pytest.raises(ValueError, match="expert IDs"):
            resources._initial_plan(None)


@pytest.mark.parametrize("mode", ["pull", "push"])
def test_all_empty_exact_records_use_positive_address_bound(monkeypatch, mode):
    """The operator needs a positive address limit even when no rank has a live row."""
    spec = replace(specification(), graph_kind="staged", fuse_token_permute=True,
                   route_mode="exact", dispatch_mode=mode)
    wire = torch.zeros(spec.ep_size, spec.num_experts + 3, dtype=torch.int32)
    ids, probs = torch.empty(0, dtype=torch.int32), torch.empty(0)
    hidden = torch.empty(0, spec.hidden_size, dtype=torch.bfloat16)
    workspace = Mock(dispatch_indices=torch.empty(64, dtype=torch.int32))
    monkeypatch.setattr(route, "device_ub_bytes", lambda _: 192 * 1024)
    with patch.object(route.multicore_ops, "bounded_indexed_route", return_value=[]) as launch:
        mapping, _, records, _ = _allocate_route_indices(
            spec, ids, 128, workspace, pull=mode == "pull", needs_growth=False, early_source=True, stream=None)
        route._build_device_metadata(  # pylint: disable=protected-access
            spec, wire, hidden, 0, 0, ids, probs, mapping, records, mode == "pull", 0, 0, 128)
    assert launch.call_args.args[4:6] == (1, 0)
    assert launch.call_args.args[7].numel() == launch.call_args.args[8].numel() == 0
    assert not wire.count_nonzero()


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_exact_private_indices_do_not_publish_invalid_peer_counts(monkeypatch, mode):
    """Only Push has local geometry before the readback. Neither mode can publish invalid rows."""
    spec = replace(specification(mode), graph_kind="staged", fuse_token_permute=True, route_mode="exact")
    hidden = torch.ones((3, spec.hidden_size), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]] * 3, dtype=torch.int32)
    wire = torch.tensor([[0, 3, 15, 3, 3, 0, 0], [0, 3, 15, 3, 4, 0, 0]], dtype=torch.int32)
    caller, workspace, reserve = Mock(), Mock(), Mock()
    monkeypatch.setattr(route, "_select_metadata_stream", lambda *_: (caller, False, caller, nullcontext(caller)))
    monkeypatch.setattr(route, "_gather_device_route", lambda *_: (wire[0, 3:], wire, 0, None))
    with (patch.object(route, "_allocate_route_indices", wraps=_allocate_route_indices) as allocate,
          patch.object(route, "_build_device_metadata") as submit,
          patch.object(route, "_publish_indexed_records") as publish):
        with pytest.raises(RuntimeError, match="actual distinct Top-K routes"):
            _prepare_device_metadata_route(hidden, ids, ids.flatten(), spec, None, workspace, 15, reserve)
    assert allocate.call_count == int(mode == "push")
    assert not workspace.mock_calls
    reserve.assert_not_called()
    submit.assert_not_called()
    publish.assert_not_called()

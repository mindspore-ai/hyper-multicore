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
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import route
from hyper_multicore.modules.mega_moe.route import _prepare_device_metadata_route, _unpack_route_offsets
from hyper_multicore.modules.mega_moe.spec import _device_route_capacity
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
    with pytest.raises(ValueError, match='token_bound requires bounded_device'):
        MegaMoeExperts(**kwargs, tuning_options=MegaMoeTuningOptions(device_route_token_bound=4096))


def test_receive_bound_uses_known_input_not_received_counts():
    spec = replace(specification(), num_experts=384, ep_size=64, top_k=8,
                   hidden_size=5120, route_mode="bounded_device")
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
    with (patch.object(route, '_validate_topk_inputs', return_value=object()),
          patch.object(route, '_prepare_dynamic_route', return_value=expected) as exact,
          patch.object(route, '_prepare_device_metadata_route', return_value=expected) as bounded):
        found = route.prepare_topk_route(tensor, object(), object(), spec, None, workspace,
                                         prepare_workspace=Mock())
    assert found is expected
    assert exact.called == (mode == "exact")
    assert bounded.called == (mode == "bounded_device")


@pytest.mark.parametrize(('device', 'auto_tokens', 'workspace', 'placement', 'message'), [
    ('cpu', True, object(), None, 'requires automatic NPU'),
    ('npu', False, object(), None, 'requires automatic NPU'),
    ('npu', True, None, None, 'requires automatic NPU'),
    ('npu', True, object(), Mock(), 'does not support expert placement'),
])
def test_explicit_device_route_never_falls_back(device, auto_tokens, workspace, placement, message):
    """Reject unsupported inputs when device routing is enabled."""
    spec = replace(specification(), auto_tokens=auto_tokens, route_mode="bounded_device")
    tensor = SimpleNamespace(device=SimpleNamespace(type=device))
    with (patch.object(route, '_validate_topk_inputs', return_value=object()),
          pytest.raises(ValueError, match=message)):
        route.prepare_topk_route(tensor, object(), object(), spec, None, workspace, select_placement=placement)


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

    def indexed(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound):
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
    monkeypatch.setattr(route.multicore_ops, 'bounded_indexed_route', indexed)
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

    def _indexed(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound):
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


@pytest.mark.parametrize("tokens, same_device", [(4045, True), (4096, False)])
def test_variable_indexed_push_uses_actual_rows_without_host_sync(tokens, same_device, monkeypatch):
    """Hold the EP workspace constant without padding the mapping or adding a synchronization."""
    bound, topk = 4096, 8
    spec = replace(specification(), dispatch_mode="push", ep_size=32, num_experts=256, top_k=topk,
                   fuse_token_permute=True, forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
                   device_route_token_bound=bound)
    hidden = torch.empty((tokens, spec.hidden_size), dtype=torch.bfloat16)
    flat_ids = torch.arange(tokens * topk, dtype=torch.int32) % spec.num_experts
    ids = flat_ids.view(tokens, topk)
    counts = torch.zeros(spec.num_experts, dtype=torch.int32)
    payload = object()
    workspace = SimpleNamespace(routed_slots=bound * topk, expert_capacity=bound * topk, dispatch_indices=None)
    caller = Mock()
    gather = Mock(return_value=(payload, Mock()))
    prepare_workspace = Mock()

    def bind(*operands, scratch_bytes, pull, wave_compute_rows, source_token_bound):
        assert operands[0] is payload
        assert operands[4:7] == (bound * topk, tokens, topk)
        assert operands[7].numel() == operands[9].numel() == tokens * topk
        assert not pull and not scratch_bytes and not wave_compute_rows and source_token_bound == bound
        return ([counts] * 6 + [counts[:spec.local_experts]]) * 2

    monkeypatch.setattr(route.torch.npu, "current_stream", lambda _: caller)
    scope = Mock(return_value=nullcontext())
    monkeypatch.setattr(route.torch.npu, "current_device", lambda: hidden.device.index if same_device else 1)
    monkeypatch.setattr(route.torch.npu, "stream", scope)
    monkeypatch.setattr(route, "_dynamic_route_payload", lambda *_, **__: (counts, payload, False))
    monkeypatch.setattr(route, "_start_dynamic_gather", gather)
    monkeypatch.setattr(route.multicore_ops, "bounded_indexed_route", bind)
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
    assert meta.metadata.plan_tokens == bound and meta.metadata.expert_capacity == bound * topk
    assert meta.dispatch_records.numel() == 2 * tokens * topk
    prepare_workspace.assert_called_once_with(bound, bound * topk)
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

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
"""Immutable launch bounds must not retain a previous invocation's operands."""
from collections import OrderedDict
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend
from hyper_multicore.modules.mega_moe.backends.mxfp8 import launch
from hyper_multicore.modules.mega_moe.backends.mxfp8 import execution
from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_execution
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch import _require_mxfp8_capability, prepare_mxfp8_launch
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import MxLaunchDescriptor, MxRowPlan
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


def specification() -> MegaMoeSpec:
    """Return the fixed launch geometry for the test."""
    return MegaMoeSpec(local_num_tokens=4096,hidden_size=5120,intermediate_size=1792,
                       num_experts=384,top_k=8,initial_capacity_factor=None,
                       receive_capacity=32768,ep_size=64,ep_group=None,rank_id=48,
                       num_cube_cores=32,precision='mxfp8',architecture=3510)


def test_launch_reuses_bounds_for_fresh_storage_and_rejects_stale_sizes():
    """Reuse cached bounds only for matching storage sizes."""
    cache=OrderedDict()
    runtime=torch.empty(128,dtype=torch.uint8)
    events=torch.empty(256,dtype=torch.uint8)
    spec=specification()
    first=prepare_mxfp8_launch([torch.empty(64)],runtime,events,spec,cache=cache)
    same=prepare_mxfp8_launch([torch.ones(64)],runtime,events,spec,cache=cache)
    assert first is same
    larger=prepare_mxfp8_launch([torch.empty(65)],runtime,events,spec,cache=cache)
    assert larger is not first
    record=MxLaunchDescriptor.from_buffer_copy(larger.numpy().tobytes())
    assert record.buffer_bytes[0]==65*4
    changed=prepare_mxfp8_launch([torch.empty(65)],runtime,events,replace(spec,rank_id=49),cache=cache)
    assert changed is not larger
    assert len(cache)==3


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_push_launch_orders_cached_descriptor_on_workspace_stream(monkeypatch, direction):
    """A new consumer waits for the upload and keeps the descriptor alive on its stream."""
    cache = OrderedDict()
    spec = replace(specification(), dispatch_mode="push")
    runtime = torch.empty(128, dtype=torch.uint8)
    events = torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64)]
    prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache, direction=direction)
    descriptor, producer, ready, consumer = Mock(), Mock(), Mock(), Mock()
    cache[next(iter(cache))] = descriptor, producer, ready
    resources = SimpleNamespace(launch_cache=cache, workspace=SimpleNamespace(lease_stream=consumer))
    plan = SimpleNamespace(runtime=runtime, event_capacity=64, wave=None, spec=spec)
    monkeypatch.setattr(execution, 'mx_profile_capture_enabled', lambda: False)
    monkeypatch.setattr(execution, 'launch_mxfp8_experts', Mock())
    # Test the descriptor hand-off directly, without launching an NPU kernel.
    # pylint: disable-next=protected-access
    execution.MXFP8Execution(resources)._launch(buffers, plan, events, direction=direction)
    consumer.wait_event.assert_called_once_with(ready)
    descriptor.record_stream.assert_called_once_with(consumer)


def test_push_backward_upload_tracks_exact_bounds_and_producer(monkeypatch):
    """A hit waits for the original upload and a size change uploads new byte bounds."""
    runtime = SimpleNamespace(device=Mock(type="npu"), numel=lambda: 128)
    cache = OrderedDict()
    prepare = partial(prepare_mxfp8_launch, runtime=runtime, events=torch.empty(256),
                      spec=specification(), cache=cache, direction="backward", async_upload=True)
    producer, consumer, ready = Mock(), Mock(), Mock()
    current = Mock(return_value=producer)
    upload = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(torch.npu, "current_stream", current)
    monkeypatch.setattr(torch.npu, "Event", Mock(side_effect=[ready, Mock()]))
    monkeypatch.setattr(launch, "_upload_route_tensor", upload)

    first = prepare([torch.empty(64)], stream=producer)
    ready.record.assert_called_once_with(producer)
    producer.wait_stream.assert_not_called()
    assert prepare([torch.ones(64)], stream=consumer) is first
    current.assert_called_once_with(runtime.device)
    consumer.wait_event.assert_called_once_with(ready)
    first.record_stream.assert_called_once_with(consumer)
    assert prepare([torch.empty(65)], stream=producer) is not first
    assert len(cache) == upload.call_count == 2
    for call, count in zip(upload.call_args_list, (64, 65)):
        host, device = call.args
        assert device is runtime.device
        record = MxLaunchDescriptor.from_buffer_copy(host.numpy().tobytes())
        assert record.buffer_bytes[0] == count * 4


@pytest.mark.parametrize("cached", [False, True])
def test_push_backward_upload_orders_first_use_on_another_stream(monkeypatch, cached):
    """An explicit consumer may differ from the current stream even on a cache miss."""
    producer, consumer, ready, descriptor = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: producer)
    monkeypatch.setattr(torch.npu, "Event", lambda: ready)
    monkeypatch.setattr(launch, "_upload_route_tensor", Mock(return_value=descriptor))
    runtime = SimpleNamespace(device=Mock(type="npu"), numel=lambda: 128)
    cache = OrderedDict() if cached else None
    result = prepare_mxfp8_launch([torch.empty(64)], runtime, torch.empty(256), specification(),
                                  cache=cache, direction="backward", stream=consumer, async_upload=True)
    assert result is descriptor
    consumer.wait_stream.assert_called_once_with(producer)
    descriptor.record_stream.assert_called_once_with(consumer)
    if cached:
        ready.record.assert_called_once_with(producer)
        assert next(iter(cache.values())) == (descriptor, producer, ready)
    else:
        ready.record.assert_not_called()


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_replica_descriptor_upload_preserves_both_directions(direction):
    """Replica launches keep their original pinned path independently of ordinary Push."""
    runtime = SimpleNamespace(device=Mock(type="npu"), numel=lambda: 128)
    spec = replace(specification(), device_replica_planner=True)
    with patch.object(launch, "_upload_route_tensor") as upload:
        result = prepare_mxfp8_launch([torch.empty(64)] * 32, runtime, torch.empty(256), spec,
                                       direction=direction, replica=True, stream=Mock())
    assert result is upload.return_value
    assert upload.call_count == 1 and upload.call_args.args[1] is runtime.device


def test_launch_cache_is_bounded_and_eviction_preserves_live_descriptors():
    """Keep live descriptors valid after cache eviction."""
    cache=OrderedDict()
    runtime=torch.empty(128,dtype=torch.uint8)
    events=torch.empty(256,dtype=torch.uint8)
    spec=specification()
    retained=prepare_mxfp8_launch([torch.empty(1)],runtime,events,spec,cache=cache)
    for count in range(2,16):
        prepare_mxfp8_launch([torch.empty(count)],runtime,events,spec,cache=cache)
    assert len(cache)==8
    assert retained.numel()==ctypes.sizeof(MxLaunchDescriptor)
    assert MxLaunchDescriptor.from_buffer_copy(retained.numpy().tobytes()).buffer_bytes[0]==4


@pytest.mark.parametrize("replica", [False, True])
def test_cache_hit_avoids_reserializing_but_tracks_changed_bounds(replica):
    """Serialize again when the launch bounds change."""
    cache = OrderedDict()
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    spec = specification()
    buffers = [torch.empty(64)] * 32
    prepare = partial(prepare_mxfp8_launch, replica=replica)
    with patch.object(launch, "serialize_mx_launch_metadata", wraps=launch.serialize_mx_launch_metadata) as serialize:
        first = prepare(buffers, runtime, events, spec, cache=cache)
        same = prepare([torch.ones(64)] * 32, runtime.clone(), events.clone(), spec, cache=cache)
        assert same is first and serialize.call_count == 1
        other = prepare(buffers, runtime, events[:128], spec, cache=cache)
        assert other is not first and serialize.call_count == 2
        record = MxLaunchDescriptor.from_buffer_copy(other.numpy().tobytes())
        assert record.event_bytes == 128
        changed = prepare(buffers, runtime, events, replace(spec, local_num_tokens=8192), cache=cache)
        assert changed is not first and serialize.call_count == 3
    if replica:
        assert first is not prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache)
        for size in range(1, 10):
            assert first is not prepare([torch.empty(size), *buffers[1:]], runtime, events, spec, cache=cache)
        assert len(cache) == 8
        assert first is not prepare(buffers, runtime, events, spec, cache=cache)


def test_launch_cache_distinguishes_wave_metadata():
    """Use each launch format even when all operand sizes match."""
    cache = OrderedDict()
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64), torch.empty(48, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)]
    spec = specification()
    baseline = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache)
    wave_spec = replace(spec, compute_split=256)
    wave = prepare_mxfp8_launch(buffers, runtime, events, wave_spec, cache=cache)
    assert wave is prepare_mxfp8_launch(buffers, runtime, events, wave_spec, cache=cache)
    assert wave is not baseline
    record = MxLaunchDescriptor.from_buffer_copy(wave.numpy().tobytes())
    assert (record.version, record.wave_buffer) == (2, 1)


@pytest.mark.parametrize("mode,forward_version,backward_version", [("pull", 9, 11), ("push", 18, 14)])
def test_indexed_backward_has_its_own_launch_format(mode, forward_version, backward_version):
    """Separate the indexed bindings by direction even when byte sizes match."""
    cache = OrderedDict()
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64)] * 41
    spec = replace(specification(), dispatch_mode=mode)
    forward = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache, indexed_dispatch=True)
    backward = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache,
                                    indexed_dispatch=True, direction='backward')
    assert backward is not forward
    assert MxLaunchDescriptor.from_buffer_copy(backward.numpy().tobytes()).version == backward_version
    assert MxLaunchDescriptor.from_buffer_copy(forward.numpy().tobytes()).version == forward_version
    assert backward is prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache,
                                            indexed_dispatch=True, direction='backward')
    with_wave = prepare_mxfp8_launch(buffers, runtime, events, replace(spec, compute_split=256),
                                    indexed_dispatch=True, direction='backward')
    record = MxLaunchDescriptor.from_buffer_copy(with_wave.numpy().tobytes())
    assert record.version == backward_version
    assert (record.wave_buffer, record.buffer_count) == (len(buffers) - 2, len(buffers))


def test_ordered_backward_uses_no_forward_event(monkeypatch):
    """Backward uses the RestoreDx task dependencies and the actual route span."""
    monkeypatch.setattr(launch, "device_ub_bytes", lambda _: 253952)
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64)] * 41
    cache = OrderedDict()
    spec = specification()
    args = (buffers, runtime, events, spec)
    for span in (0, 65, 64):
        tensor = prepare_mxfp8_launch(*args, direction='backward', cache=cache,
                                      indexed_dispatch=True, reduction_span=span)
        record = MxLaunchDescriptor.from_buffer_copy(tensor.numpy().tobytes())
        assert (record.unpermute_event, record.unpermute_top_k, record.reduction_span) == (0, 0, span)
        assert record.unpermute_ub_bytes == (253952 if span else 0)
    with pytest.raises(ValueError, match="indexed"):
        prepare_mxfp8_launch(*args, direction='backward', reduction_span=65)
    with pytest.raises(ValueError, match="indexed"):
        prepare_mxfp8_launch(*args, indexed_dispatch=True, reduction_span=65)


def test_launch_cache_distinguishes_token_unpermute(monkeypatch):
    """Bind the forward stage to this graph's Combine event and Top-K."""
    monkeypatch.setattr(launch, "device_ub_bytes", lambda _: 253952)
    cache = OrderedDict()
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64)] * 36
    spec = replace(specification(), dispatch_mode="pull")
    disabled = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache, indexed_dispatch=True)
    enabled = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache,
                                   indexed_dispatch=True, unpermute_event=32)
    assert enabled is not disabled
    record = MxLaunchDescriptor.from_buffer_copy(enabled.numpy().tobytes())
    assert (record.version, record.unpermute_event, record.unpermute_top_k) == (9, 32, spec.top_k)
    assert record.unpermute_ub_bytes == 253952
    assert record.reduction_span == 0
    ordered = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache,
                                   indexed_dispatch=True, unpermute_event=32, reduction_span=506)
    assert ordered is not enabled
    assert MxLaunchDescriptor.reduction_span.offset == 804
    assert MxLaunchDescriptor.from_buffer_copy(ordered.numpy().tobytes()).reduction_span == 506
    assert enabled is prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache,
                                          indexed_dispatch=True, unpermute_event=32)
    wave = prepare_mxfp8_launch([*buffers, *buffers[:2]], runtime, events, replace(spec, compute_split=256),
                                 indexed_dispatch=True, unpermute_event=32)
    record = MxLaunchDescriptor.from_buffer_copy(wave.numpy().tobytes())
    assert (record.version, record.wave_buffer, record.unpermute_event) == (9, len(buffers), 32)
    with pytest.raises(ValueError, match='requires forward'):
        prepare_mxfp8_launch(buffers, runtime, events, spec, direction='backward', unpermute_event=32)


@pytest.mark.parametrize('direction,indexed,unpermute', [
    ('forward', False, 0), ('backward', True, 0), ('forward', True, 32),
])
@pytest.mark.parametrize('dispatch_mode', ['pull', 'push'])
def test_profiled_execution_reuses_bounds_without_retaining_operands(
        monkeypatch, direction, indexed, unpermute, dispatch_mode):
    """Entering profiling must not bypass bounds caching or reuse stale operands."""
    spec = replace(specification(), dispatch_mode=dispatch_mode,
                   forward_dispatch_dtype="mxfp8" if direction == "forward" and indexed else "bf16")
    normal = torch.empty(128, dtype=torch.uint8)
    profiled = torch.empty_like(normal)
    events = torch.empty(256, dtype=torch.uint8)
    diagnostic = torch.empty(64, dtype=torch.uint8)

    @contextmanager
    def diagnostic_call(parameters, **_):
        # Profile metadata has independent storage but identical ABI byte bounds.
        assert parameters[-4] is normal
        yield SimpleNamespace(runtime_config_tensor=profiled, event_counters=events,
                              diagnostic_buffer=diagnostic)

    expected_ready = 18 if indexed and direction == "forward" and dispatch_mode == "push" else 0
    runtime = SimpleNamespace(runtime=normal, event_capacity=64, wave=None, spec=spec,
                              host=SimpleNamespace(source_quant_event=expected_ready, row_plan=MxRowPlan(),
                                                   shared_buffer_names=(), replica_replay=False),
                              diagnostics=SimpleNamespace(launch=diagnostic_call))
    resources = SimpleNamespace(launch_cache=OrderedDict(), workspace=SimpleNamespace(lease_stream=None))
    runner = execution.MXFP8Execution(resources)
    enabled = False
    calls = []

    def submit(buffers, config, counters, trace, descriptor, **_):
        assert counters is events
        calls.append((buffers[0], config, trace, descriptor))

    monkeypatch.setattr(execution, 'mx_profile_capture_enabled', lambda: enabled)
    monkeypatch.setattr(execution, 'launch_mxfp8_experts', submit)
    monkeypatch.setattr(launch, 'device_ub_bytes', lambda _: 253952)
    first, fresh, larger = torch.empty(64), torch.ones(64), torch.empty(65)
    arguments = {"direction": direction, "indexed_dispatch": indexed, "unpermute_event": unpermute}
    with patch.object(launch, 'serialize_mx_launch_metadata', wraps=launch.serialize_mx_launch_metadata) as serialize:
        # pylint: disable-next=protected-access
        runner._launch([first], runtime, events, **arguments)
        enabled = True
        # pylint: disable-next=protected-access
        runner._launch([fresh], runtime, events, **arguments)
        assert serialize.call_count == 1
        assert calls[0][3] is calls[1][3]
        assert calls[1][:3] == (fresh, profiled, diagnostic)
        # pylint: disable-next=protected-access
        runner._launch([larger], runtime, events, **arguments)
        assert serialize.call_count == 2
        assert calls[2][3] is not calls[1][3]
        record = MxLaunchDescriptor.from_buffer_copy(calls[2][3].numpy().tobytes())
        assert record.buffer_bytes[0] == larger.numel() * larger.element_size()
        assert record.source_quant_event == expected_ready
    if dispatch_mode == "push" and not indexed:
        assert calls[0][3].numel() == 816 and MxLaunchDescriptor.from_buffer_copy(bytes(calls[0][3])).version == 1
        # Uncached replica profiling must upload the V19 bounds for each call.
        resources.launch_cache = None
        replica = replica_execution.MXFP8Execution(resources, SimpleNamespace(placement=None), True)
        for _ in range(2):
            # pylint: disable-next=protected-access
            replica._launch([fresh] * 32, runtime, events, direction)
            raw = bytes(calls[-1][3])
            assert calls[-1][:3] == (fresh, profiled, diagnostic)
            assert len(raw) == 824 and MxLaunchDescriptor.from_buffer_copy(raw).version == 19
            assert int.from_bytes(raw[816:], "little") == 88
        assert calls[-2][3].data_ptr() != calls[-1][3].data_ptr()


@pytest.mark.parametrize(('mode', 'ordinary_version', 'quantized_version'), [('pull', 11, 15), ('push', 14, 16)])
def test_launch_cache_distinguishes_backward_dispatch_dtype(monkeypatch, mode, ordinary_version, quantized_version):
    """Check launch cache distinguishes backward dispatch dtype."""
    monkeypatch.setattr(launch, 'device_ub_bytes', lambda _: 253952)
    cache = OrderedDict()
    runtime, events = torch.empty(128, dtype=torch.uint8), torch.empty(256, dtype=torch.uint8)
    buffers = [torch.empty(64)] * 46
    spec = replace(specification(), dispatch_mode=mode, forward_dispatch_dtype='mxfp8')
    options = {'cache': cache, 'direction': 'backward', 'indexed_dispatch': True, 'source_quant_event': 42}
    ordinary = prepare_mxfp8_launch(buffers, runtime, events, spec, **options)
    low = replace(spec, backward_dispatch_dtype='mxfp8')
    quantized = prepare_mxfp8_launch(buffers, runtime, events, low, **options)
    assert MxLaunchDescriptor.from_buffer_copy(ordinary.numpy().tobytes()).version == ordinary_version
    record = MxLaunchDescriptor.from_buffer_copy(quantized.numpy().tobytes())
    assert (record.version, record.source_quant_event, record.source_quant_ub_bytes) == (quantized_version, 42, 253952)
    assert quantized is prepare_mxfp8_launch(buffers, runtime, events, low, **options)


def test_shared_row_quantization_keeps_the_original_dispatch_version(monkeypatch):
    monkeypatch.setattr(launch, 'device_ub_bytes', lambda _: 253952)
    spec = replace(specification(), shared_single_axis=True, shared_intermediate_size=128)
    runtime = torch.empty(128, dtype=torch.uint8)
    events = torch.empty(256, dtype=torch.uint8)
    bounds = prepare_mxfp8_launch([torch.empty(64)], runtime, events, spec)
    record = MxLaunchDescriptor.from_buffer_copy(bounds.numpy().tobytes())
    assert record.version == 1
    assert record.source_quant_event == 0
    assert record.source_quant_ub_bytes == 253952


@pytest.mark.parametrize("name", ["before_fc2", "row_quant_input", "source_packet", "packet_row_offsets",
                                  "packet_empty_credits", "indexed_moonep", "replica_shared_qp"])
def test_capability_rechecks_only_failures(monkeypatch, name):
    """A missing feature must not cache a failure or eagerly probe other ops."""
    require = _require_mxfp8_capability
    require.cache_clear()
    provider, capability = SimpleNamespace(), Mock(side_effect=[False, True])
    monkeypatch.setattr(torch.ops, "hyper_multicore", provider)
    monkeypatch.setattr(launch, "mxfp8_backend_version", Mock(side_effect=[34, 35, 35, 35]))
    with pytest.raises(RuntimeError, match="expected 35, found 34"):
        require(name)
    with pytest.raises(RuntimeError, match="provider lacks"):
        require(name)
    setattr(provider, "mega_moe_mxfp8_" + name, capability)
    with pytest.raises(RuntimeError, match="provider lacks"):
        require(name)
    try:
        require(name)
        require(name)
        assert capability.call_count == 2
    finally:
        require.cache_clear()


def test_fused_route_launch_cache_tracks_participation_and_token_bound(monkeypatch):
    """Equal buffer sizes can share a launch only within the same count protocol."""
    monkeypatch.setattr(launch, "device_ub_bytes", lambda _: 192 * 1024)
    cache = OrderedDict()
    spec = replace(specification(), rank_id=0, ep_size=32, num_experts=256, dispatch_mode="push",
                   forward_dispatch_dtype="mxfp8", device_route_token_bound=4096, fuse_route_metadata=True)
    runtime = torch.empty(128, dtype=torch.uint8)
    events = torch.empty(65536, dtype=torch.uint8)

    def _descriptor(config, mask, received=32768):
        """Deserialize exactly what the driver will consume."""
        plan = MxRowPlan(route_event=32, route_bound=config.device_route_token_bound)
        tensor = prepare_mxfp8_launch([runtime], runtime, events, config, cache=cache, indexed_dispatch=True,
                                      unpermute_event=8, source_quant_event=16, row_plan=plan, route_mask=mask,
                                      route_receive_bound=received)
        return MxLaunchDescriptor.from_buffer_copy(tensor.numpy().tobytes())

    assert _descriptor(spec, 0).route_event == 32
    assert _descriptor(spec, 3).route_mask == 3
    assert _descriptor(replace(spec, device_route_token_bound=4095), 3).route_bound == 4095
    assert _descriptor(spec, 3, 32767).route_receive_bound == 32767
    # Equal physical widths may represent different logical home and guest layouts.
    for home in (6, 5, 6, 0):
        assert _descriptor(replace(spec, indexed_home_experts=home), 3).replica_operands == home
    assert len(cache) == 6


@pytest.mark.parametrize("boundary", (32, 34, 41, 43))
def test_replica_operand_boundary_preserves_weight_and_return_ports(boundary):
    """Dense operands extend the byte list without moving the replica protocol."""
    meta = partial(launch.serialize_mx_launch_metadata, [64] * (boundary + 18),
                   rank=1, ep=8, experts=80, hidden=3584, local_tokens=4096,
                   cube_count=32, runtime_bytes=1024, event_bytes=4096)
    raw = meta(replica=True, replica_operands=boundary, shared_quant_ub_bytes=128 * 1024)
    desc = MxLaunchDescriptor.from_buffer_copy(raw)
    assert len(raw) == 824 and MxLaunchDescriptor.replica_operands.offset == 808
    assert desc.version == 19 and int.from_bytes(raw[816:], 'little') == 88
    assert desc.replica_operands == boundary and desc.buffer_count == boundary + 18
    assert desc.source_quant_ub_bytes == 128 * 1024
    with pytest.raises(ValueError, match="operand boundary"):
        meta(replica=True, replica_operands=boundary + 18)
    with pytest.raises(ValueError, match="operand boundary"):
        meta(replica_operands=boundary)


@pytest.mark.parametrize("cores,span", [(0, 0), (64, 3), (1, 130)])
def test_indexed_replica_restore_span(cores, span):
    """Forward and backward use the actual route count for ordered reduction, even with guest operands."""
    runtime = SimpleNamespace(spec=SimpleNamespace(reduction_cores=cores, indexed_home_experts=2))
    binding = MagicMock()
    binding.prefetch.lease.return_value.__enter__.return_value = ((), object())
    binding.gradients.native_return.return_value.__enter__.return_value = ()
    runner = execution.MXFP8Execution(None)
    runner.binding = binding
    mapping = torch.empty(130, dtype=torch.int32)
    route = SimpleNamespace(unpermute_mapping=mapping, route_operands=(), route_mask=0, launch_scratch=None)
    with patch.object(runner, "_launch") as submit:
        # pylint: disable=protected-access
        runner._launch_replica([None] * 29, runtime, None, (), route, 1)
        buffers = [None] * 35
        buffers[19] = torch.tensor([1, 2, 2])
        runner._launch_replica(buffers, runtime, None, (), None, 0, mapping)
    assert [call.kwargs['reduction_span'] for call in submit.call_args_list] == [span, span]


def test_indexed_replica_requires_command_staging_before_first_lease(monkeypatch):
    """An older provider can implement indexed dispatch without the staging command."""
    require = _require_mxfp8_capability
    require.cache_clear()
    provider = SimpleNamespace(mega_moe_mxfp8_indexed_replica=lambda: True)
    monkeypatch.setattr(torch.ops, "hyper_multicore", provider)
    monkeypatch.setattr(launch, "mxfp8_backend_version", lambda: 35)
    try:
        with pytest.raises(RuntimeError, match="command staging"):
            require("indexed_replica")
        provider.stage_mx_replica_ = Mock()
        require("indexed_replica")
        provider.stage_mx_replica_.assert_not_called()
    finally:
        require.cache_clear()


@pytest.mark.parametrize(
    ("mode", "dispatch", "indexed", "split", "local_rows", "expected"),
    [
        ("exact", "push", True, None, 1, 1),
        ("exact", "push", True, None, 511, 511),
        ("exact", "push", True, None, 8192, 8192),
        ("exact", "push", False, None, 511, 8192),
        ("exact", "push", True, 256, 511, 8192),
        ("bounded_device", "push", True, None, 511, 8192),
        ("exact", "pull", True, None, 511, 8192),
    ],
)
def test_exact_indexed_push_sizes_private_buffers_independently(mode, dispatch, indexed, split, local_rows, expected):
    """Keep cached transport bounds even on a rank with a single local placeholder row."""
    route = SimpleNamespace(forward_preparation=None, indexed_dispatch=indexed,
                            metadata=SimpleNamespace(expert_capacity=local_rows, plan_tokens=256))
    spec = SimpleNamespace(route_mode=mode, dispatch_mode=dispatch, compute_split=split, fuse_token_unpermute=False)
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(host=SimpleNamespace(save_x_columns=False)))
    resources = SimpleNamespace(plan_for_capacity=Mock(return_value=plan), workspace=object())
    executor = execution.MXFP8Execution(resources)
    rows = torch.empty((256, 64))
    with patch.object(execution, "_prepare_forward_buffers") as prepare:
        # Test the boundary between symmetric transport and private buffers before launch.
        # pylint: disable-next=protected-access
        result = executor._prepare_forward_plan(route, resources, spec, 8192, rows, True)
    resources.plan_for_capacity.assert_called_once_with(8192, rows.device, tokens=256, shared_tilings=None,
                                                       retain_backward=True)
    prepare.assert_called_once_with(resources.workspace, spec, expected, rows, save_x_columns=False)
    assert result == (plan, prepare.return_value, None, 0)


def _ordinary_push_buffers(local_rows, capacity, stable):
    """Exercise the real private allocations with shape-only tensors and a symmetric dispatch buffer."""
    spec = replace(specification(), receive_capacity=capacity)
    route = SimpleNamespace(forward_preparation=None, indexed_dispatch=False,
                            metadata=SimpleNamespace(expert_capacity=max(1, local_rows),
                                                     plan_tokens=spec.local_num_tokens))
    dispatch = torch.empty((capacity, spec.hidden_size), device="meta", dtype=torch.bfloat16)
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(host=SimpleNamespace(save_x_columns=False)))
    resources = SimpleNamespace(plan_for_capacity=Mock(return_value=plan),
                                workspace=SimpleNamespace(expert_buffer=dispatch))
    executor = execution.MXFP8Execution(resources, stable_recompute_shapes=stable)
    rows = dispatch[:spec.local_num_tokens]
    # pylint: disable-next=protected-access
    _, prepared, _, _ = executor._prepare_forward_plan(route, resources, spec, capacity, rows, True)
    resources.plan_for_capacity.assert_called_once_with(capacity, rows.device, tokens=spec.local_num_tokens,
                                                       shared_tilings=None, retain_backward=True)
    assert prepared.dispatch is dispatch
    return [prepared.dispatch, *prepared.x, *prepared.activation, prepared.up, prepared.down]


@pytest.mark.parametrize("local_rows,expected", [(0, 128), (4065, 4096), (4096, 4096), (4097, 4224)])
def test_stable_recompute_shapes_survive_workspace_growth(local_rows, expected):
    """Replaying the same route preserves private shapes while the dispatch storage grows."""
    first = _ordinary_push_buffers(local_rows, 4224, True)
    replay = _ordinary_push_buffers(local_rows, 7168, True)
    assert first[0].shape[0] == 4224 and replay[0].shape[0] == 7168
    assert first[-2].shape[0] == first[-1].shape[0] == expected
    assert [buf.shape for buf in first[1:]] == [buf.shape for buf in replay[1:]]


@pytest.mark.parametrize("stable", [False, True])
def test_dynamic_push_launch_cache_reuses_buckets_and_rebuilds_evicted_bounds(stable):
    """Hit within a bucket and serialize exact byte bounds after growth or LRU eviction."""
    cache = OrderedDict()
    spec = replace(specification(), receive_capacity=8192)
    runtime = torch.empty(128, dtype=torch.uint8)
    events = torch.empty(256, dtype=torch.uint8)

    def _submit(local_rows):
        buffers = _ordinary_push_buffers(local_rows, spec.receive_capacity, stable)
        descriptor = prepare_mxfp8_launch(buffers, runtime, events, spec, cache=cache)
        record = MxLaunchDescriptor.from_buffer_copy(descriptor.numpy().tobytes())
        assert record.buffer_count == len(buffers)
        assert list(record.buffer_bytes[:len(buffers)]) == [buf.numel() * buf.element_size() for buf in buffers]
        return descriptor

    with patch.object(launch, "serialize_mx_launch_metadata", wraps=launch.serialize_mx_launch_metadata) as serialize:
        first = _submit(4096)
        second = _submit(4097)
        assert (second is not first) == stable
        for _ in range(2):
            for rows in range(4096, 4106):
                assert _submit(rows) is (first if rows == 4096 else second)
        assert serialize.call_count == (2 if stable else 1)
        # Eight fresh buckets evict both original entries. Default Push retains a single high-water key.
        for offset in range(8):
            _submit(4225 + offset * 128)
        assert len(cache) == (8 if stable else 1)
        assert (_submit(4096) is not first) == stable
        assert serialize.call_count == (11 if stable else 1)


def _push_layer(precision):
    return MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2, precision=precision,
                          tuning_options=MegaMoeTuningOptions(dispatch_mode="push"))


@pytest.mark.parametrize("precision", ["mxfp8", "block_fp8"])
def test_stable_recompute_shapes_is_per_invocation(precision):
    """Only a stable MXFP8 backward uploads asynchronously, even on a shared execution backend."""
    stream = Mock()
    # Force a miss for each invocation so cached descriptors cannot hide a change in upload policy.
    resources = SimpleNamespace(launch_cache=None, workspace=SimpleNamespace(lease_stream=stream))
    invocation = nullcontext((None, None, resources, None))
    with (closing(_push_layer(precision)) as layer, patch.object(layer, "_prepare_invocation", return_value=invocation),
          patch.object(backend, "execute_mxfp8_experts") as execute):
        # Both public formats resolve to the same MXFP8 schedule.
        # pylint: disable-next=protected-access
        config = layer._resource_group.specification
        assert layer.precision == precision and config["precision"] == "mxfp8"
        spec = SimpleNamespace(**config, rank_id=0, num_cube_cores=32, indexed_home_experts=0)
        if precision == "mxfp8":
            layer(None, None, None, expert_weights=(None, None), stable_recompute_shapes=True)
        layer(None, None, None, expert_weights=(None, None))
        runners = [call.args[4] for call in execute.call_args_list]
        expected_modes = [True, False] if precision == "mxfp8" else [False]
        assert [runner.stable_recompute_shapes for runner in runners] == expected_modes
        runtime = SimpleNamespace(device=Mock(type="npu"), numel=lambda: 128)
        plan = SimpleNamespace(runtime=runtime, event_capacity=64, wave=None, spec=spec)
        with (patch.object(torch.npu, "current_stream", return_value=stream),
              patch.object(execution, "mx_profile_capture_enabled", return_value=False),
              patch.object(execution, "launch_mxfp8_experts") as submit,
              patch.object(launch, "_upload_route_tensor") as upload, patch.object(torch.Tensor, "to") as copy):
            for runner in runners:
                for direction in ("forward", "backward"):
                    # pylint: disable-next=protected-access
                    runner._launch([torch.empty(64)], plan, torch.empty(256), direction=direction)
                    expected = upload if runner.stable_recompute_shapes and direction == "backward" else copy
                    assert submit.call_args.args[4] is expected.return_value


@pytest.mark.parametrize("precision,overrides,planner", [
    ("bf16", {}, None),
    ("block_fp8", {}, None),
    ("mxfp8", {"dispatch_mode": "pull"}, None),
    ("mxfp8", {"route_mode": "bounded_device"}, None),
    ("mxfp8", {"compute_split": 128}, None),
    ("mxfp8", {"fuse_token_permute": True}, None),
    ("mxfp8", {}, object()),
])
def test_stable_recompute_shapes_rejects_unsupported_paths_before_binding(precision, overrides, planner):
    """Validate the effective execution mode before acquiring any shared resource."""
    # pylint: disable-next=protected-access
    with (closing(_push_layer(precision)) as layer, patch.dict(layer._resource_group.specification, overrides),
          patch.object(layer, "_planner", planner), patch.object(layer, "_prepare_invocation") as prepare):
        with pytest.raises(ValueError, match="ordinary whole-expert MXFP8 exact Push"):
            layer(None, None, None, expert_weights=(None, None), stable_recompute_shapes=True)
        prepare.assert_not_called()


def test_stable_recompute_shapes_requires_boolean():
    """Avoid accepting a truthy non-boolean as an opt-in."""
    with closing(_push_layer("mxfp8")) as layer, pytest.raises(TypeError, match="stable_recompute_shapes"):
        layer(None, None, None, expert_weights=(None, None), stable_recompute_shapes=1)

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
"""Weighted MX task ABI and selective replay dependency checks (no device execution)."""
from collections import OrderedDict
from dataclasses import replace
from itertools import product
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeRecomputeOptions, SwiGLUParameters
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe import resources as resources_module, spec as spec_module
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend, execution
from hyper_multicore.modules.mega_moe.resources import _MegaMoeExecutionResources
from hyper_multicore.modules.mega_moe.route import PreparedTopKRoute, RouteMetadata
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import MxLaunchDescriptor
from hyper_multicore.modules.mega_moe.backends.mxfp8.recompute import build_input_recompute_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, expert_event_layout
from hyper_multicore.modules.mega_moe.task_options import transport_payload, MegaMoeTransportPayload
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.quantization_mxfp8 import (
    MxQuantAxes, MxQuantDescriptor, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK,
)
from tests.common.multicore.weighted_swiglu_reference import weighted_swiglu_grad_reference, weighted_swiglu_reference
from tests.common.native_sources import native_source


def _spec(**kwargs):
    return MegaMoeSpec(128, 512, 128, 8, 2, None, 512, 2, None, 0, 4,
                       precision='mxfp8', architecture=3510, dispatch_mode='pull', **kwargs)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("fp32", [False, True])
def test_weighted_activation_replay_only_emits_fc2_rows(weighted, replay, fp32):
    """Only weighted replay can drop both columns and the FP32 dP input in forward."""
    spec = _spec(apply_probs_before_fc2=weighted, recompute=MegaMoeRecomputeOptions(activation=replay),
                 activation_parameters=SwiGLUParameters(fp32=fp32))
    host = build_mxfp8_runtime(spec, forward=True)
    op = host.graph.get_op("swiglu_quant")
    row_only = replay and weighted and fp32
    ports = [8, 20] if row_only else [8, 20, 21, 22]
    assert [x.param_position for x in op.outputs] == ports
    if weighted:
        assert len(op.tensor_effects) == (1 if row_only else 2)
    tasks = task_ranges(host.graph)[op.name]
    assert tasks
    for index in tasks:
        task = host.config.all_tasks[index]
        assert task.num_outputs == len(ports)
        assert task.extra_value_1 == (MxQuantAxes.ROW if row_only else MxQuantAxes.DUAL)


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("forward", [False, True])
def test_swiglu_precision_descriptor(fp32, forward):
    """Leave ordinary MXFP8 quantization independent of the activation precision."""
    spec = _spec(activation_parameters=SwiGLUParameters(fp32=fp32), apply_probs_before_fc2=True)
    host = build_mxfp8_runtime(spec, forward=forward)
    records = list(struct.iter_unpack("<IHBB10I2Q", host.quant_descriptors))
    assert any(record[10] == (MX_SWIGLU_TASK if forward else MX_SWIGLU_GRAD_TASK) for record in records)
    for record in records:
        assert record[2] == 2
        assert record[3] == (fp32 and record[10] in (MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK))


def test_swiglu_precision_default_and_validation():
    """Check legacy precision and reject ambiguous or unsupported activation options."""
    assert SwiGLUParameters().fp32 is False
    with pytest.raises(TypeError, match="fp32"):
        SwiGLUParameters(fp32=1)
    with pytest.raises(ValueError, match="requires MXFP8"):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2,
                       activation=SwiGLUParameters(fp32=True))


def test_selective_options_validate_before_resource_allocation():
    """Reject invalid or unsupported recompute options before allocating workspace."""
    with pytest.raises(TypeError):
        MegaMoeRecomputeOptions(activation=1)
    with pytest.raises(ValueError, match='requires MXFP8'):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2,
                       recompute_options=MegaMoeRecomputeOptions(activation=True))
    with pytest.raises(ValueError, match='requires a fused shared'):
        MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2, precision='mxfp8',
                       recompute_options=MegaMoeRecomputeOptions(shared="full"))
    with pytest.raises(ValueError, match="shared recompute"):
        MegaMoeRecomputeOptions(shared="unsupported")


@pytest.mark.parametrize('mode, ep, depth, activation', [('pull', 2, 1, False), ('push', 64, 8, True)])
def test_saved_input_columns_are_independent_of_up(mode, ep, depth, activation):
    """Keep column work on AIV0 and the dY credit separate from the dX join."""
    spec = replace(_spec(), num_experts=4 * ep, ep_size=ep, rank_id=ep // 2, dispatch_mode=mode,
                   transport_engine='udma', ready_depth=depth, apply_probs_before_fc2=True,
                   fuse_token_permute=True, forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8',
                   recompute=MegaMoeRecomputeOptions(activation=activation))
    forward = build_mxfp8_runtime(spec, forward=True)
    graph, cfg = forward.graph, forward.config
    columns = graph.get_op('requantize_x_col')
    assert columns.predecessors == graph.get_op('up').predecessors == [graph.get_op('dispatch')]
    assert [tensor.param_position for tensor in columns.outputs] == [18, 19]
    tasks = task_ranges(graph)[columns.name]
    assert all(cfg.all_tasks[tid].num_inputs == 4 for tid in tasks)
    for lane in range(spec.num_cube_cores):
        queue = cfg.worker_queues[spec.num_cube_cores + 2 * lane]
        ids = cfg.vector_task_indices[queue.begin:queue.end]
        assert [tid for tid in ids if tid in tasks] == list(tasks[lane::spec.num_cube_cores])
    backward = build_mxfp8_runtime(spec, forward=False)
    event = backward.source_quant_event
    assert 0 < event < backward.config.event_capacity == cfg.event_capacity
    assert event not in {task.trigger_event for task in backward.config.all_tasks[:backward.config.task_num]}
    assert backward.config.all_event_num_triggers[event] == spec.num_cube_cores - int(mode == 'push')


def test_forward_unpermute_is_a_logical_stage_without_queue_tasks():
    spec = _spec(apply_probs_before_fc2=True)
    ordinary = build_mxfp8_runtime(spec, forward=True)
    fused = build_mxfp8_runtime(replace(spec, fuse_token_unpermute=True), forward=True)
    unpermute = fused.graph.get_op('token_unpermute')
    assert unpermute.predecessors == [fused.graph.get_op('combine')]
    assert unpermute.inputs[0] is unpermute.predecessors[0].outputs[0]
    assert unpermute.param_positions[1:] == [ordinary.buffer_count, ordinary.buffer_count + 1]
    assert serialize_runtime_config(fused.config) == serialize_runtime_config(ordinary.config)


@pytest.mark.parametrize('weighted,recompute,mode', product((False, True), (False, True), ('push', 'pull')))
def test_backward_restore_precedes_dw2_with_original_probability_completion(weighted, recompute, mode):
    """Check backward restore precedes dw2 with original probability completion."""
    spec = replace(_spec(apply_probs_before_fc2=weighted), dispatch_mode=mode,
                   recompute=MegaMoeRecomputeOptions(activation=recompute))
    graph = build_mxfp8_runtime(spec, forward=False)
    assert bool(serialize_runtime_config(graph.config))
    names = [node.name for node in graph.graph.topological_sort()]
    assert ('restore_activation' in names) == recompute
    if recompute:
        assert names.index('quant_dy') < names.index('restore_activation') < names.index('dw2')
    for record in struct.iter_unpack('<IHH10I2Q', graph.quant_descriptors):
        assert record[1] == 3
        kind, packed_ports, stride = record[9], record[-2], record[-1]
        if weighted and kind != 143:
            assert packed_ports == 33 | (34 << 32)
            assert stride == spec.ep_size * spec.routed_slots
        else:
            assert packed_ports == stride == 0
    assert graph.buffer_count == 33 + 2 * weighted
    if recompute:
        restored = graph.graph.get_op('restore_activation')
        assert [operand.param_position for operand in restored.outputs] == [5, 24]
    for task in graph.config.all_tasks[:graph.config.task_num]:
        assert max(task.num_inputs, task.num_outputs) <= 4


@pytest.mark.parametrize('weighted,mode', product((False, True), ('push', 'pull')))
def test_input_recompute_has_no_gmm_and_no_math_behind_terminate(weighted, mode):
    """Check input recompute has no gmm and no math behind terminate."""
    spec = replace(_spec(apply_probs_before_fc2=weighted), dispatch_mode=mode)
    runtime = build_input_recompute_runtime(spec)
    cfg = runtime.config
    assert bool(serialize_runtime_config(cfg))
    assert not cfg.task_index_num[0]
    assert {task.task_type for task in cfg.all_tasks[:cfg.task_num]} <= {105, 141, 143}
    assert [op.name for op in runtime.graph.topological_sort()] == ['dispatch', 'quant_x']
    assert [operand.param_position for operand in runtime.graph.get_op('quant_x').outputs] == [18, 19]
    assert runtime.buffer_count == 27
    assert not runtime.graph.get_op('dispatch').tensor_effects
    for task in cfg.all_tasks[:cfg.task_num]:
        if task.task_type == 143:
            assert task.num_outputs == 2
            assert [task.outputs[i].input_position for i in range(2)] == [18, 19]
        else:
            assert transport_payload(task) == MegaMoeTransportPayload.TOKENS
            assert task.num_outputs == 1
    completion = cfg.all_tasks[cfg.task_num].dependent_event
    assert cfg.all_event_num_triggers[completion] == 2 * spec.num_cube_cores * spec.local_experts
    queues = cfg.worker_queues[spec.num_cube_cores:]
    for worker, queue in enumerate(queues):
        tasks = [cfg.all_tasks[i] for i in cfg.vector_task_indices[queue.begin:queue.end]]
        assert not (worker % 2 and any(t.task_type == 143 for t in tasks))
        for index, task in enumerate(tasks):
            if task.task_type == TaskType.TASK_TERMINATE:
                assert index == len(tasks) - 1


def test_weighted_quant_descriptor_agrees_with_native_reader(tmp_path):
    """Check weighted quant descriptor agrees with native reader."""
    header = native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_quant_descriptor.h'), tmp_path)
    descriptor = MxQuantDescriptor(128, 0, task_type=MX_SWIGLU_TASK,
                                   probability_position=27, origin_position=28, probability_stride=1024)
    (tmp_path / 'record.bin').write_bytes(descriptor.serialize())
    (tmp_path / 'reader.cpp').write_text('''
#include "mx_quant_descriptor.h"
#include <fstream>
int main(int argc, char** argv) {
  MulticoreMx::MxQuantDescriptor r{};
  std::ifstream(argv[1], std::ios::binary).read(reinterpret_cast<char*>(&r), sizeof(r));
  if (!MulticoreMx::IsMxQuantDescriptorValid(r) || r.probability_position != 27 ||
      r.origin_position != 28 || r.probability_stride != 1024) return 1;
  r.version = 2;
  return MulticoreMx::IsMxQuantDescriptorValid(r) ? 2 : 0;
}
''')
    binary = tmp_path / 'reader'
    subprocess.run(['g++', '-std=c++17', '-I', str(header.parent), str(tmp_path / 'reader.cpp'),
                    '-o', str(binary)], check=True)
    subprocess.run([str(binary), str(tmp_path / 'record.bin')], check=True)


@pytest.mark.parametrize('permute,activation', product((False, True), repeat=2))
def test_saved_state_discards_requested_axes_and_keeps_original_input(permute, activation, monkeypatch):
    """Inspect actual invocation state without treating a mocked kernel as numeric evidence."""

    spec = replace(_spec(recompute=MegaMoeRecomputeOptions(permute=permute, activation=activation)),
                   local_num_tokens=2)
    hidden = torch.zeros((2, spec.hidden_size), dtype=torch.bfloat16)
    routed = hidden.repeat_interleave(spec.top_k, dim=0)
    workspace = SimpleNamespace(source_buffer=torch.empty_like(routed), routed_buffer=torch.zeros_like(routed),
                                prepare_event_counters=Mock(return_value=torch.zeros(1024, dtype=torch.uint8)))
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(
        gmm=torch.empty(1), quant=torch.empty(1), event_capacity=16,
        host=SimpleNamespace(save_x_columns=False)))
    resources = SimpleNamespace(spec=spec, workspace=workspace, plan_for_capacity=Mock(return_value=plan))
    offsets = torch.zeros(spec.num_experts, dtype=torch.int64)
    sizes = torch.zeros(spec.num_experts, dtype=torch.int32)
    route_metadata = RouteMetadata(offsets, offsets, sizes, offsets, offsets, sizes,
                                   torch.tensor([1, 2, 3, 4]), 128, local_num_tokens=2, plan_tokens=2)
    route = PreparedTopKRoute(metadata=route_metadata, routed_tokens=routed,
                              unpermute_mapping=torch.arange(4, dtype=torch.int32),
                              tokens_per_expert=sizes)
    weight = SimpleNamespace(col_data=torch.empty(1), col_scale=torch.empty(1))
    adapter = execution.MXFP8Execution(resources)
    monkeypatch.setattr(adapter, '_launch', Mock())
    monkeypatch.setattr(execution.torch_npu, 'npu_moe_token_unpermute', lambda *a, **k: hidden.clone())
    state = adapter.forward(hidden, route, torch.full((2, 2), .5), weight, weight, True)
    x, x_scale, act, act_scale, up = state.saved_tensors[:5]
    if permute:
        assert x.data_ptr() == hidden.data_ptr() and not x_scale.numel()
    else:
        assert x.dtype == torch.float8_e4m3fn and x_scale.numel()
    assert bool(act.numel()) == (not activation)
    assert bool(act_scale.numel()) == (not activation)
    assert up.shape == (128, 2 * spec.intermediate_size)


def test_input_recompute_preserves_shared_workspace_generation_offset():
    """Persistent ready generations start after the complete workspace counter region."""
    spec = replace(_spec(), num_experts=224, shared_intermediate_size=128)
    capacity, _ = expert_event_layout(spec.num_experts, spec.ep_size, 'mxfp8', spec.shared_intermediate_size)
    plain_capacity, _ = expert_event_layout(spec.num_experts, spec.ep_size, 'mxfp8', None)
    assert capacity != plain_capacity
    runtime = build_input_recompute_runtime(spec)
    assert runtime.config.event_capacity == capacity
    assert not runtime.shared_buffer_names


def test_token_wave_permutes_with_a_separate_expert_replay_launch(monkeypatch):
    """The public option must reach replay without using the main graph's Wave ABI."""
    layer = MegaMoeExperts(
        hidden_size=512, intermediate_size=128, num_experts=8, top_k=2, precision='mxfp8',
        tuning_options=MegaMoeTuningOptions(dispatch_mode='pull',
                                           scheduler=MegaMoeSchedulerOptions(policy='token_wave')),
        recompute_options=MegaMoeRecomputeOptions(permute=True),
    )
    try:
        # pylint: disable-next=protected-access
        options = layer._resource_group.specification
        resources = backend.Resources.__new__(backend.Resources)
        resources.spec = _spec(schedule_policy=options['schedule_policy'], compute_split=options['compute_split'],
                               recompute=options['recompute'], transport_engine='udma')
        # pylint: disable-next=protected-access
        resources._token_capacity = 128
        # pylint: disable-next=protected-access
        resources._plans = OrderedDict()
        resources.launch_cache = OrderedDict()
        plan = resources.plan_for_capacity(512, torch.device('cpu'))
        replay = plan.input_recompute
        assert plan.forward.wave is not None and plan.backward.wave is not None
        assert replay.wave is None
        assert replay.event_capacity == plan.forward.event_capacity
        assert [op.name for op in replay.host.graph.topological_sort()] == ['dispatch', 'quant_x']

        launch = Mock()
        monkeypatch.setattr(execution, 'launch_mxfp8_experts', launch)
        adapter = execution.MXFP8Execution(resources)
        for runtime, direction, expected_version in ((replay, 'forward', 1), (plan.backward, 'backward', 2)):
            buffers = [torch.empty(1, dtype=torch.uint8)] * runtime.host.buffer_count
            events = torch.empty(runtime.event_capacity * 4, dtype=torch.uint8)
            # pylint: disable-next=protected-access
            adapter._launch(buffers, runtime, events, direction)
            assert launch.call_args.kwargs['direction'] == direction
            metadata = MxLaunchDescriptor.from_buffer_copy(bytes(launch.call_args.args[-1].tolist()))
            assert metadata.version == expected_version
            assert metadata.buffer_count == len(buffers)
            assert metadata.wave_buffer == (runtime.host.buffer_count if expected_version == 2 else 0)
    finally:
        layer.close()


def test_indexed_wave_replay_uses_templates_without_routed_priority():
    """Indexed replay belongs to the backward Wave graph regardless of routed priority."""
    spec = _spec(
        schedule_policy='token_wave', compute_split=256, transport_engine='udma',
        fuse_token_permute=True, apply_probs_before_fc2=True, prioritize_routed=False,
        recompute=MegaMoeRecomputeOptions(permute=True),
    )
    runtime = build_mxfp8_runtime(spec, forward=False)
    start, count = runtime.config.schedule_info['template_stages']['restore_input_quant']
    assert count == spec.local_experts * spec.num_cube_cores
    assert set(range(start, start + count)) <= runtime.config.template_task_ids


def test_mismatched_recompute_is_rejected_before_ep_kernel_submission(monkeypatch):
    """Different replay launch counts must converge as a configuration error, not hang."""

    resource = _MegaMoeExecutionResources.__new__(_MegaMoeExecutionResources)
    resource.spec = _spec()

    def _gather(outputs, report, **_kwargs):
        """Keep the peer capability unchanged and vary only the recompute options."""
        outputs[0] = report
        manifest, has_ub, failure = report
        local = manifest[-1][0]
        other = (*local[:-1], MegaMoeRecomputeOptions(permute=True))
        outputs[1] = ((*manifest[:-1], (other,)), has_ub, failure)

    monkeypatch.setattr(resources_module.dist, 'all_gather_object', _gather)
    with pytest.raises(ValueError, match='differ across EP ranks'):
        # pylint: disable-next=protected-access
        resource._validate_distributed_configuration(({'recompute': MegaMoeRecomputeOptions()},))


def test_public_recompute_options_survive_device_spec_binding(monkeypatch):
    """Constructor choices must reach the physical plan, not stop at frontend metadata."""

    options = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full")
    layer = MegaMoeExperts(hidden_size=512, intermediate_size=128, num_experts=8, top_k=2,
                           precision='mxfp8', shared_intermediate_size=128, recompute_options=options)
    try:
        monkeypatch.setattr(spec_module.torch, 'device', lambda _: SimpleNamespace(type='npu', index=0))
        monkeypatch.setattr(spec_module, 'get_device_core_spec', lambda _: SimpleNamespace(num_cube_cores=32))
        monkeypatch.setattr(spec_module, 'query_npu_arch', lambda _: 3510)
        monkeypatch.setattr(spec_module.dist, 'is_initialized', lambda: False)
        # pylint: disable-next=protected-access
        bound = spec_module.bind_mega_moe_spec(layer._resource_group.specification,
                                              SimpleNamespace(device='npu:0', dtype=torch.bfloat16))
        assert bound.recompute is options
    finally:
        layer.close()


@pytest.mark.parametrize('weighted', (False, True))
def test_input_replay_binds_only_column_storage(weighted, monkeypatch):

    """Check input replay binds only column storage."""
    spec = _spec(apply_probs_before_fc2=weighted)
    hidden = torch.zeros((2, spec.hidden_size), dtype=torch.bfloat16)
    runtime = SimpleNamespace(host=SimpleNamespace(buffer_count=27), gmm=torch.empty(0), quant=torch.empty(0),
                              event_capacity=16)
    workspace = SimpleNamespace(source_buffer=torch.empty((4, spec.hidden_size), dtype=torch.bfloat16),
                                prepare_event_counters=Mock(return_value=torch.empty(1)))
    adapter = execution.MXFP8Execution(SimpleNamespace(workspace=workspace))
    launch = Mock()
    monkeypatch.setattr(adapter, '_launch', launch)
    monkeypatch.setattr(execution.multicore_ops, 'moe_token_permute_from_mapping_out', Mock())
    monkeypatch.setattr(execution, '_row_buffers', Mock(side_effect=AssertionError('unused row allocation')))
    # pylint: disable-next=protected-access
    columns, scale = execution._column_buffers(4, spec.hidden_size, spec.local_experts, hidden.device)
    route = (torch.empty(1),) * 3
    # pylint: disable-next=protected-access
    adapter._restore_input(hidden, torch.ones((2, 2)), torch.arange(4), torch.tensor([4]),
                           4, columns, scale, route, SimpleNamespace(spec=spec, input_recompute=runtime))
    buffers = launch.call_args.args[0]
    assert buffers[16].numel() == buffers[17].numel() == 0
    assert buffers[18] is columns and buffers[19] is scale


@pytest.mark.parametrize('shared', (False, True))
def test_replay_retires_before_backward_gradient_allocations(shared, monkeypatch):

    """Check replay retires before backward gradient allocations."""
    spec = replace(_spec(), dispatch_mode='push', shared_intermediate_size=128 if shared else None,
                   recompute=MegaMoeRecomputeOptions(
                       permute=True, activation=True, shared="full" if shared else "none"))
    hidden = torch.zeros((2, spec.hidden_size), dtype=torch.bfloat16)
    empty = torch.empty(0)
    saved = (hidden, empty, empty, empty, torch.zeros((4, 2 * spec.intermediate_size)), empty,
             torch.ones((2, 2)), torch.arange(4), *(torch.empty(0) for _ in range(7)))
    if shared:
        saved += (empty, hidden, empty, empty, empty, empty)
    workspace = SimpleNamespace(claim=Mock(), release=Mock(), lease_stream=object())
    adapter = execution.MXFP8Execution(SimpleNamespace(workspace=workspace))
    seen = []
    monkeypatch.setattr(adapter, '_restore_input', lambda *args: seen.append('input_replay'))
    def _shared_replay(*_args):
        seen.append('shared_fc1_replay')
        return empty, empty, empty, None
    monkeypatch.setattr(execution, '_replay_shared_up', _shared_replay)
    class StopAfterReplay(Exception):
        pass
    def _allocate_gradients(*_args):
        seen.append('_allocate_gradients')
        raise StopAfterReplay
    monkeypatch.setattr(execution, '_prepare_backward_buffers', _allocate_gradients)
    # This plan replays FC1 before launch. The fused variant binds w1_restore in the backward graph.
    backward = SimpleNamespace(host=SimpleNamespace(shared_buffer_names=()))
    plan = SimpleNamespace(spec=spec, input_recompute=object(), backward=backward)
    # pylint: disable-next=protected-access
    meta = execution._ExecutionMetadata(plan, tuple(hidden.shape), 4, torch.float32)
    with pytest.raises(StopAfterReplay):
        adapter.backward(hidden, saved, meta, None, None, (None, None) if shared else None)
    assert seen == ['input_replay'] + (['shared_fc1_replay'] if shared else []) + ['_allocate_gradients']
    workspace.claim.assert_called_once()
    workspace.release.assert_called_once_with(stream=workspace.lease_stream)


@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('ordered', [False, True])
def test_indexed_backward_uses_the_route_saved_by_its_forward(recompute, ordered, monkeypatch):
    """Check indexed backward uses the route saved by its forward."""
    spec = replace(_spec(apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=ordered,
                         fuse_backward_epilogue=ordered, partial_weight_grad_dtype="float32",
                         reduction_cores=2 if ordered else 0,
                         recompute=MegaMoeRecomputeOptions(permute=recompute)), local_num_tokens=4)
    hidden = torch.ones((2, spec.hidden_size), dtype=torch.bfloat16)
    dy = torch.zeros_like(hidden)
    rows = 2 * spec.top_k
    empty = torch.empty(0)
    indices = torch.tensor([1, 0], dtype=torch.int32).repeat_interleave(spec.top_k)
    probs = torch.full((2, spec.top_k), 0.5, dtype=torch.bfloat16)
    received_probs = torch.arange(rows, dtype=torch.float32) / rows
    later_indices, later_probs = indices.flip(0), received_probs.flip(0)
    saved_routes = iter(((indices, received_probs), (later_indices, later_probs)))
    offsets = torch.zeros(spec.num_experts, dtype=torch.int64)
    counts = torch.zeros(spec.num_experts, dtype=torch.int32)
    metadata = RouteMetadata(offsets, offsets, counts, offsets, offsets, counts, offsets, rows,
                             local_num_tokens=2, plan_tokens=4)
    route = PreparedTopKRoute(hidden.repeat_interleave(spec.top_k, dim=0), torch.arange(rows, dtype=torch.int32),
                              counts, metadata, indexed_dispatch=True)
    if ordered:
        route = replace(route, reduction_mapping=route.unpermute_mapping.view_as(probs).flip(1).flatten())
    planes = torch.zeros((4, rows), dtype=torch.float32)
    planes[3].copy_(received_probs)
    probabilities = SimpleNamespace(planes=planes, slice=lambda _, gradient=False: planes[3 if gradient else 0])
    workspace = SimpleNamespace(
        claim=Mock(), release=Mock(), prepare_event_counters=Mock(return_value=empty),
        routed_buffer=torch.zeros_like(route.routed_tokens),
        source_buffer=torch.empty((2 * spec.local_num_tokens, spec.hidden_size), dtype=hidden.dtype),
        dispatch_indices=empty, probabilities=lambda _: probabilities,
    )
    kernels = SimpleNamespace(gmm=empty, quant=empty, event_capacity=16,
                              host=SimpleNamespace(combine_event=32, save_x_columns=False))
    plan = SimpleNamespace(spec=spec, forward=kernels, backward=kernels)
    runner = execution.MXFP8Execution(SimpleNamespace(spec=spec, workspace=workspace,
                                                      plan_for_capacity=Mock(return_value=plan)))

    def launch_kernel(buffers, *_args, direction="forward", indexed_dispatch=False, **_kwargs):
        if direction == "forward" and indexed_dispatch and buffers[-2].numel():
            token_ids, route_probs = next(saved_routes)
            buffers[-2].copy_(token_ids)
            buffers[-1].copy_(route_probs)

    launch, permute = Mock(side_effect=launch_kernel), Mock()
    monkeypatch.setattr(runner, "_launch", launch)
    monkeypatch.setattr(execution.torch_npu, "npu_scatter_nd_update_", Mock())
    monkeypatch.setattr(execution.multicore_ops, "moe_token_permute_from_mapping_out", permute)
    monkeypatch.setattr(execution.multicore_ops, "moe_token_permute_grad", Mock(return_value=dy))
    weight = SimpleNamespace(row_data=empty, row_scale=empty, col_data=empty, col_scale=empty,
                             logical_shape=(rows, spec.hidden_size))
    indexed = runner.forward(hidden, route, probs, weight, weight, True)
    assert indexed.saved_tensors[6] is probs
    later_hidden = torch.full_like(hidden, 2)
    later_route = replace(route, reduction_mapping=route.unpermute_mapping.clone()) if ordered else route
    later = runner.forward(later_hidden, later_route, probs, weight, weight, True)
    with torch.no_grad():
        inference = runner.forward(hidden, route, probs, weight, weight, False)
    assert not inference.saved_tensors
    assert all(not data.numel() for data in launch.call_args.args[0][-2:])
    launch.reset_mock()
    with pytest.raises(RuntimeError, match="fuse_token_permute requires a matching indexed Dispatch route"):
        runner.forward(hidden, replace(route, indexed_dispatch=False), probs, weight, weight, True)
    launch.assert_not_called()
    for state, expected_x, expected_ids, expected_probs in (
        (later, later_hidden, later_indices, later_probs), (indexed, hidden, indices, received_probs),
    ):
        _, dp, *_ = runner.backward(dy, state.saved_tensors, state.metadata, weight, weight)
        torch.testing.assert_close(dp, received_probs.view_as(probs).to(dp.dtype))
        assert launch.call_args.kwargs["indexed_dispatch"]
        buffers = launch.call_args.args[0]
        if ordered:
            expected_order = later_route.reduction_mapping if state is later else route.reduction_mapping
            assert buffers[-5] is expected_order
            assert launch.call_args.kwargs["reduction_span"] == rows // spec.reduction_cores
        dy_source = buffers[2]
        replay_source, saved_indices, saved_probabilities = buffers[-3:]
        assert saved_indices is state.saved_tensors[-2]
        assert saved_probabilities is state.saved_tensors[-1]
        torch.testing.assert_close(saved_indices, expected_ids)
        torch.testing.assert_close(saved_probabilities, expected_probs)
        torch.testing.assert_close(dy_source[:len(dy)], dy)
        if recompute:
            assert replay_source.untyped_storage().data_ptr() == dy_source.untyped_storage().data_ptr()
            assert replay_source.data_ptr() - dy_source.data_ptr() == dy_source.numel() * dy_source.element_size()
            torch.testing.assert_close(replay_source[:len(expected_x)], expected_x)
        else:
            assert not replay_source.numel()
            assert buffers[17] is state.saved_tensors[0]
    permute.assert_not_called()


@pytest.mark.parametrize('weighted,dtype,strided',
                         product((False, True), (torch.float32, torch.bfloat16), (False, True)))
@pytest.mark.parametrize("fp32", [False, True])
def test_probability_conversion_follows_its_first_consumer(weighted, dtype, strided, fp32, monkeypatch):
    """A post-FC2 probability copy must not block core launch; pre-FC2 needs it."""
    spec = replace(_spec(apply_probs_before_fc2=weighted, activation_parameters=SwiGLUParameters(fp32=fp32)),
                   local_num_tokens=2)
    hidden = torch.zeros((2, spec.hidden_size), dtype=torch.bfloat16)
    routed = hidden.repeat_interleave(spec.top_k, dim=0)
    planes = torch.empty((4,), dtype=torch.float32)
    probability_buffer = SimpleNamespace(planes=planes, slice=lambda count: planes[:count])
    workspace = SimpleNamespace(source_buffer=torch.empty_like(routed), routed_buffer=torch.zeros_like(routed),
                                probabilities=lambda _: probability_buffer,
                                prepare_event_counters=Mock(return_value=torch.zeros(1024, dtype=torch.uint8)))
    plan = SimpleNamespace(spec=spec, forward=SimpleNamespace(
        gmm=torch.empty(1), quant=torch.empty(1), event_capacity=16,
        host=SimpleNamespace(save_x_columns=False)))
    resources = SimpleNamespace(spec=spec, workspace=workspace, plan_for_capacity=Mock(return_value=plan))
    offsets = torch.zeros(spec.num_experts, dtype=torch.int64)
    sizes = torch.zeros(spec.num_experts, dtype=torch.int32)
    metadata = RouteMetadata(offsets, offsets, sizes, offsets, offsets, sizes,
                             torch.tensor([1, 2, 3, 4]), 128, local_num_tokens=2, plan_tokens=2)
    route = SimpleNamespace(metadata=metadata, routed_tokens=routed, indexed_dispatch=False,
                            unpermute_mapping=torch.arange(4, dtype=torch.int32), forward_preparation=None,
                            launch_scratch=None)
    weight = SimpleNamespace(col_data=torch.empty(1), col_scale=torch.empty(1))
    probabilities = torch.tensor([[.25, .75], [.5, .5]], dtype=dtype)
    if strided:
        probabilities = probabilities.t()
    expected = probabilities.float().contiguous()
    history = []
    original_float = torch.Tensor.float

    def _convert(tensor, *args, **kwargs):
        if tensor is probabilities:
            history.append('convert')
        return original_float(tensor, *args, **kwargs)

    def _scatter(destination, mapping, values):
        del mapping
        history.append('scatter')
        assert values.dtype == torch.float32 and values.is_contiguous()
        torch.testing.assert_close(values, expected.reshape(-1))
        return destination.copy_(values)

    def _unpermute(*_args, **kwargs):
        history.append('unpermute')
        if not weighted:
            torch.testing.assert_close(kwargs['probs'], expected)
            assert kwargs['probs'].is_contiguous()
        return hidden.clone()

    adapter = execution.MXFP8Execution(resources)
    monkeypatch.setattr(torch.Tensor, 'float', _convert)
    monkeypatch.setattr(adapter, '_launch', lambda *args: history.append('core'))
    monkeypatch.setattr(execution.torch_npu, 'npu_scatter_nd_update_', _scatter, raising=False)
    monkeypatch.setattr(execution.torch_npu, 'npu_moe_token_unpermute', _unpermute)
    monkeypatch.setattr(execution.multicore_ops, 'moe_token_permute_grad', _unpermute)
    state = adapter.forward(hidden, route, probabilities, weight, weight, True)
    if weighted:
        assert state.saved_tensors[4].dtype == torch.bfloat16
        assert state.saved_tensors[-1].dtype == (torch.float32 if fp32 else torch.bfloat16)
        assert state.saved_tensors[-1].shape == (128, spec.intermediate_size)
        assert history.index('convert') < history.index('scatter') < history.index('core')
    else:
        assert history.index('core') < history.index('convert') < history.index('unpermute')
    torch.testing.assert_close(state.saved_tensors[6], expected)
    assert state.saved_tensors[6].is_contiguous()
    assert state.metadata.probs_dtype == dtype


@pytest.mark.parametrize("fp32", [False, True])
def test_origin_and_column_replay_buffers(fp32):
    """The saved and regenerated dP operands have the same storage contract."""
    spec = _spec(apply_probs_before_fc2=True, recompute=MegaMoeRecomputeOptions(activation=True))
    spec = replace(spec, activation_parameters=SwiGLUParameters(fp32=fp32))
    dy = torch.empty((3, spec.hidden_size), dtype=torch.bfloat16)
    # pylint: disable-next=protected-access
    replay = execution._prepare_backward_buffers(None, spec, 65, dy, None, None)
    assert replay.activation[2].dtype == (torch.float32 if fp32 else torch.bfloat16)
    assert replay.activation[2].shape == (65, spec.intermediate_size)
    assert replay.da.dtype == replay.dx.dtype == torch.bfloat16
    # pylint: disable-next=protected-access
    saved = execution._prepare_backward_buffers(
        None, replace(spec, recompute=MegaMoeRecomputeOptions()), 65, dy, replay.x_columns, replay.activation)
    assert saved.activation[2] is replay.activation[2]


def test_weighted_swiglu_reference_rounding_and_expert_boundaries():
    """Distinguish the two removed BF16 casts and restart column blocks at each expert."""
    rng = torch.Generator().manual_seed(32)
    up = torch.randn(66, 256, generator=rng).bfloat16()
    p = torch.linspace(0, 1, 66)
    group = torch.tensor([65, 65, 66])
    (row, rs, col, cs), origin = weighted_swiglu_reference(up, p, group, clamp_limit=2)
    gate, linear = up.float().chunk(2, dim=1)
    gate = gate.clamp(max=2)
    expected = (gate * torch.sigmoid(gate)) * linear.clamp(-2, 2)
    assert not torch.equal(expected, (gate / (1 + torch.exp(-gate))) * linear.clamp(-2, 2))
    assert torch.equal(origin, expected) and not torch.equal(origin, origin.bfloat16().float())
    assert origin[0].abs().sum() > 0 and not row[0].float().any() and not rs[0].any()
    weighted = expected * p[:, None]
    wrong = (expected.bfloat16().float() * p[:, None]).bfloat16().float()
    for data, scales, values in ((row, rs, weighted), (col[:64].T, cs[:1].transpose(0, 1), weighted[:64].T)):
        inverse = torch.exp2(127 - scales.float().reshape(values.shape[0], -1, 1))
        q = (values.unflatten(-1, (-1, 32)) * inverse).clamp(-448, 448).to(torch.float8_e4m3fn)
        assert torch.equal(data.view(torch.uint8), q.flatten(-2).view(torch.uint8))
    wrong_q = wrong.unflatten(-1, (-1, 32)) * torch.exp2(127 - rs.float().reshape(66, -1, 1))
    wrong_q = wrong_q.clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
    assert not torch.equal(wrong_q.view(torch.uint8), row.view(torch.uint8))
    assert not cs[1, :, 1].any() and not cs[2].any()
    assert cs[3, :, 0].any() and not cs[3, :, 1].any()


def test_weighted_swiglu_grad_clamp_and_zero_probability():
    """An unselected route can have nonzero dP even when its activation gradient vanishes."""
    up = torch.tensor([[2., -2., 3., 1., 2., -2., 1., -3.]] * 2, dtype=torch.bfloat16)
    p = torch.tensor([0., 0.75])
    da = torch.tensor([[1., -2., 3., 1.]] * 2, dtype=torch.bfloat16)
    du, dp = weighted_swiglu_grad_reference(up, p, da, clamp_limit=2)
    x = up.float().requires_grad_()
    w = p.clone().requires_grad_()
    gate, linear = x.chunk(2, dim=-1)
    y = torch.nn.functional.silu(gate.clamp(max=2)) * linear.clamp(-2, 2) * w[:, None]
    dx, dw = torch.autograd.grad(y, (x, w), da.float())
    assert torch.equal(du, dx.bfloat16())
    assert torch.equal(dp, dw) and dp[0] != 0
    assert du[0].count_nonzero() == 0
    assert du[1, 2] == du[1, 7] == 0

# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Verify local shared-expert task edges and the public weight/gradient contract."""

import json
import struct
import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeRecomputeOptions, SwiGLUParameters
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe import invocation, workspace
from hyper_multicore.modules.mega_moe.backends.mxfp8 import (
    backend, execution, replica_backend, replica_execution, replica_graph, shared_expert,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import RUNTIME_INPUT_COUNT
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.route import PreparedTopKRoute, RouteMetadata
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, SharedBackwardStage
from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, EVENT_PAIR_FLAG, MIN_EVENT_CAPACITY, READY_CACHE_LINE_BYTES,
    TaskAiCoreType, TaskType,
)
from hyper_multicore.scheduler.graph import OpType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import worker_queue_bounds
from hyper_multicore.tasks import _cann_tiling, bmm_mxfp8
from hyper_multicore.tasks.bmm_mxfp8 import MxBmmTiling, clear_mx_bmm_tiling_cache, make_mx_bmm_tiling
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantAxes


@pytest.fixture(name="dense_tiler")
def _dense_tiler_fixture(monkeypatch):
    """Supply a Dense tiler and record the requested shapes."""
    calls = []

    def tiling(layout, m, n, k, output_bytes, cubes, *, device):
        del cubes, device
        calls.append((layout, m, n, k, output_bytes))
        return MxBmmTiling(0x20010, struct.pack("<3I52x", m, n, k))

    monkeypatch.setattr(shared_expert, "make_mx_bmm_tiling", tiling)
    return calls


@pytest.fixture(name="compile_platform")
def _compile_platform_fixture(monkeypatch, compile_tiling_only):
    """Supply a test platform context for the compile provider."""
    del compile_tiling_only
    state = {"SOC_VERSION": "Ascend310B1", "AICORE_TYPE": "AiCore", "CORE_NUM": 1}

    def switch(*settings):
        state.update(zip(state, settings))

    platform = SimpleNamespace(get_soc_spec=state.__getitem__, set_current_compile_soc_info=switch)
    opts = {"enable_deterministic_mode": False, "deterministic_level": 0}
    tbe = SimpleNamespace(
        _RT_BANK_CACHE="", get_op_context=lambda: None,
        op_context=SimpleNamespace(get_context=lambda: None), OpContext=type("OpContext", (), {}),
        get_current_build_config=opts.__getitem__,
    )
    monkeypatch.setitem(sys.modules, "tbe.common.utils.op_tiling", tbe)
    monkeypatch.setitem(sys.modules, "tbe.common", SimpleNamespace(platform=platform))
    monkeypatch.setattr(torch.npu, "get_device_name", lambda _: "Ascend950DT_9582")
    return state


def _bmm_data(dims, window=0):
    data = bytearray(struct.pack("<3I44xI4x", *dims, window))
    struct.pack_into("<3H", data, 24, 256, 256, 128)
    struct.pack_into("<4H", data, 36, 1, 1, 1, 1)
    return bytes(data)


@pytest.mark.parametrize(
    "layout,dims,output_bytes,key,shapes",
    [
        ("NT", (4096, 2560, 3584), 2, 0x20914, ((4096, 3584), (2560, 3584), (2560, 56, 2), (4096, 56, 2))),
        ("NN", (4096, 1280, 3584), 2, 0x20910, ((4096, 3584), (3584, 1280), (56, 1280, 2), (4096, 56, 2))),
        ("TN", (3584, 1280, 4096), 4, 0x20011, ((4096, 3584), (4096, 1280), (64, 1280, 2), (64, 3584, 2))),
    ],
)
def test_bmm_tiler_consumes_the_native_storage_shapes(monkeypatch, compile_platform, layout, dims,
                                                    output_bytes, key, shapes):
    """Check bmm tiler consumes the native storage shapes."""
    active_device = torch.device("npu", 0)
    target_device = torch.device("npu", 1)

    @contextmanager
    def use_device(device):
        nonlocal active_device
        previous, active_device = active_device, device
        try:
            yield
        finally:
            active_device = previous

    def cann_tiler(op, compile_info, inputs, outputs, *, attrs):
        del compile_info
        assert active_device == target_device
        assert tuple(compile_platform.values()) == ("Ascend950DT_9582", "AiCore", 32)
        assert op == "QuantBatchMatmulV3"
        assert tuple(desc["shape"] for desc in inputs if desc is not None) == shapes
        assert outputs[0]["dtype"] == ("float32" if output_bytes == 4 else "bfloat16")
        params = {attr["name"]: attr["value"] for attr in attrs}
        assert params["transpose_x1"] == (layout[0] == "T")
        assert params["transpose_x2"] == (layout[1] == "T")
        assert params["group_size"] == 4295032864
        window_len = 4 if target_device.index == 1 else 0
        data = _bmm_data(dims, window_len)
        return {"tiling_key": key, "block_dim": 32, "tiling_data": data}

    monkeypatch.setitem(sys.modules, "tbe.common.utils.op_tiling", SimpleNamespace(do_op_tiling=cann_tiler))
    monkeypatch.setattr(torch.npu, "device", use_device)
    clear_mx_bmm_tiling_cache()
    try:
        newer = make_mx_bmm_tiling(layout, *dims, output_bytes, 32, device=target_device)
        assert newer.key == key
        assert active_device.index == 0
        target_device = torch.device("npu", 2)
        older = make_mx_bmm_tiling(layout, *dims, output_bytes, 32, device=target_device)
        assert older.key == key
        assert newer.data != older.data
        assert tuple(compile_platform.values()) == ("Ascend310B1", "AiCore", 1)
        assert active_device.index == 0
    finally:
        clear_mx_bmm_tiling_cache()


def test_bmm_tiler_reuses_cann_registration_for_a_new_shape(monkeypatch, compile_platform):
    """Check bmm tiler reuses CANN registration for a new shape."""
    first = (4096, 2560, 3584)
    second = (4094, 2560, 3584)
    tbe_tiling = Mock(return_value={"tiling_key": 0x20914, "tiling_data": _bmm_data(first)})

    def compile_tiling(op, compile_info, compile_hash, inputs, outputs, attrs, result, size, timer, options):
        del attrs, compile_hash, compile_info, size, timer
        assert op == b"QuantBatchMatmulV3"
        assert json.loads(inputs)[0]["shape"] == [4094, 3584]
        assert json.loads(outputs)[0]["shape"] == list(second[:2])
        assert json.loads(options) == {"op_name": "", "deterministic": True, "deterministic_level": 2}
        result.value = json.dumps({"tiling_key": 0x20914, "tiling_data": _bmm_data(second).hex()}).encode()
        return b'{"ret_code": 0}'

    entry = Mock(side_effect=compile_tiling)
    register = Mock(return_value=SimpleNamespace(DoOpTilingForCompile=entry))
    options = {"enable_deterministic_mode": True, "deterministic_level": "2"}
    tbe = SimpleNamespace(
        do_op_tiling=tbe_tiling, _RT_BANK_CACHE="", get_op_context=lambda: None,
        op_context=SimpleNamespace(get_context=lambda: None), OpContext=type("OpContext", (), {}),
        get_current_build_config=options.__getitem__,
    )
    monkeypatch.setitem(sys.modules, "tbe.common.utils.op_tiling", tbe)
    monkeypatch.setattr(_cann_tiling.ctypes, "CDLL", register)
    monkeypatch.setattr(torch.npu, "device", nullcontext)
    try:
        assert make_mx_bmm_tiling("NT", *first, 2, 32, device="npu:0").data == _bmm_data(first)
        assert make_mx_bmm_tiling("NT", *second, 2, 32, device="npu:0").data == _bmm_data(second)
        register.assert_called_once_with("libregister.so")
        tbe_tiling.assert_called_once()
        entry.assert_called_once()
        assert tuple(compile_platform.values()) == ("Ascend310B1", "AiCore", 1)
    finally:
        clear_mx_bmm_tiling_cache()
        # pylint: disable-next=protected-access
        _cann_tiling._compile_tiler.cache_clear()


def test_default_build_config_shortcut_respects_live_cann_context(monkeypatch):
    """Only an empty live config can use the CANN default-value reader."""
    default = Mock(side_effect={"enable_deterministic_mode": False, "deterministic_level": 0}.__getitem__)
    scoped = Mock(side_effect={"enable_deterministic_mode": True, "deterministic_level": 2}.__getitem__)
    context = SimpleNamespace(config={})
    monkeypatch.setattr(_cann_tiling, "_tbe_build_config", lambda: (scoped, default, lambda: context))
    tbe = SimpleNamespace(get_current_build_config=scoped)
    # pylint: disable-next=protected-access
    assert _cann_tiling._deterministic_config(tbe) == (False, 0)
    scoped.assert_not_called()
    context.config = {"tir.deterministic_level": 2}
    # pylint: disable-next=protected-access
    assert _cann_tiling._deterministic_config(tbe) == (True, 2)


def test_bmm_tiler_revisits_dynamic_shapes_and_separates_contexts(monkeypatch, compile_platform):
    """Reuse recurrent shapes and recompute results from a different CANN context."""
    del compile_platform
    tbe = sys.modules["tbe.common.utils.op_tiling"]
    options = {"enable_deterministic_mode": False, "deterministic_level": 0}
    monkeypatch.setattr(tbe, "get_current_build_config", options.__getitem__)
    calls = []

    def provider(device, cubes, inputs, output, attrs):
        del device, cubes, attrs
        shape = (*output["shape"], inputs[0]["shape"][1])
        # pylint: disable-next=protected-access
        calls.append((shape, options["enable_deterministic_mode"], tbe._RT_BANK_CACHE))
        return {"tiling_key": 0x20014, "tiling_data": _bmm_data(shape)}

    monkeypatch.setattr(bmm_mxfp8, "_native_tiling", provider)
    clear_mx_bmm_tiling_cache()
    try:
        def tile(rows):
            return make_mx_bmm_tiling("NT", rows, 2560, 3584, 2, 32, device="npu:0")

        base = tile(4096)
        tail = tile(4094)
        assert tile(4096) is base and tile(4094) is tail and len(calls) == 2
        options["enable_deterministic_mode"] = True
        assert tile(4096) is not base and len(calls) == 3
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/different-opp")
        assert tile(4096) is not base and len(calls) == 4
        monkeypatch.setattr(tbe, "_RT_BANK_CACHE", "tuning-bank")
        assert tile(4096) is not tile(4096) and len(calls) == 6
    finally:
        clear_mx_bmm_tiling_cache()


@pytest.mark.usefixtures("compile_platform")
@pytest.mark.parametrize("typed_key", [0x20014, 0, None])
def test_shared_tiling_prefers_valid_typed_descriptor(monkeypatch, typed_key):
    """Use the typed provider on a miss, with the existing compile provider as fallback."""
    # pylint: disable=protected-access
    dims = (4096, 2560, 3584)
    data = _bmm_data(dims)
    descriptor = None if typed_key is None else {"tiling_key": typed_key, "tiling_data": data}
    typed = Mock(return_value=descriptor)
    compile_tiler = Mock(return_value={"tiling_key": 0x20014, "tiling_data": data})
    monkeypatch.setattr(bmm_mxfp8._cann_typed_tiling, "tile", typed)
    monkeypatch.setattr(bmm_mxfp8, "_native_tiling", compile_tiler)
    clear_mx_bmm_tiling_cache()
    try:
        result = make_mx_bmm_tiling("NT", *dims, 2, 32, device="npu:0")
        assert result.key == 0x20014
        assert make_mx_bmm_tiling("NT", *dims, 2, 32, device="npu:0") is result
        assert typed.call_count == 1
        assert compile_tiler.call_count == (0 if typed_key else 1)

        tbe = sys.modules["tbe.common.utils.op_tiling"]
        monkeypatch.setattr(tbe, "_RT_BANK_CACHE", "tuning-bank")
        assert make_mx_bmm_tiling("NT", *dims, 2, 32, device="npu:0") == result
        assert typed.call_count == 1
        assert compile_tiler.call_count == (1 if typed_key else 2)
    finally:
        clear_mx_bmm_tiling_cache()


@pytest.mark.parametrize("fail", [False, True])
def test_shared_tilings_switch_platform_once_on_cache_miss(monkeypatch, compile_platform, fail):
    """Check shared tilings switch platform once on cache miss."""
    target = ("Ascend950DT_9582", "AiCore", 32)
    previous = tuple(compile_platform.values())
    platform = sys.modules["tbe.common"].platform
    switch = Mock(wraps=platform.set_current_compile_soc_info)
    monkeypatch.setattr(platform, "set_current_compile_soc_info", switch)
    enter_device = Mock(side_effect=nullcontext)
    monkeypatch.setattr(torch.npu, "device", enter_device)
    spec = SimpleNamespace(hidden_size=3584, shared_intermediate_size=1792,
                           partial_weight_grad_dtype="float32", num_cube_cores=32, shared_compute_split=None)
    calls = []

    def cann_tiler(inputs, output, attrs):
        assert tuple(compile_platform.values()) == target
        if fail and calls:
            raise RuntimeError("CANN tiling failed")
        m, n = output["shape"]
        params = {attr["name"]: attr["value"] for attr in attrs}
        if params["transpose_x1"]:
            k = inputs[0]["shape"][0]
        elif params["transpose_x2"]:
            k = inputs[1]["shape"][1]
        else:
            k = inputs[1]["shape"][0]
        key = 0x20011 if params["transpose_x1"] else 0x20014 if params["transpose_x2"] else 0x20010
        calls.append((m, n, k))
        return {"tiling_key": key, "tiling_data": _bmm_data(calls[-1])}

    monkeypatch.setattr(bmm_mxfp8, "quant_batch_matmul_tiling", cann_tiler)
    clear_mx_bmm_tiling_cache()
    try:
        if fail:
            with pytest.raises(ValueError, match=r"Shared expert down.*CANN tiling failed"):
                shared_expert.prepare_shared_tilings(spec, 4094, "npu:0", with_backward=True)
        else:
            cold = shared_expert.prepare_shared_tilings(spec, 4094, "npu:0", with_backward=True)
            assert len(calls) == 6
            assert shared_expert.prepare_shared_tilings(spec, 4094, "npu:0", with_backward=True) == cold
            assert len(calls) == 6
        assert [call.args for call in switch.call_args_list] == [target, previous]
        enter_device.assert_called_once_with("npu:0")
        assert tuple(compile_platform.values()) == previous
    finally:
        clear_mx_bmm_tiling_cache()


@pytest.mark.usefixtures("compile_tiling_only")
@pytest.mark.parametrize("field_format,offset,value,message", [
    ("<I", 56, 8, r"window=8, L0=\(0, 0\)"),
    ("<H", 60, 128, r"window=0, L0=\(128, 0\)"),
    ("<H", 24, 0, r"base=\(0, 256, 128\)"),
])
def test_bmm_rejects_tiling_the_worker_cannot_execute(monkeypatch, field_format, offset, value, message):
    """Check bmm rejects tiling the worker CANNot execute."""
    dims = (4096, 2560, 3584)
    data = bytearray(_bmm_data(dims))
    struct.pack_into(field_format, data, offset, value)
    monkeypatch.setattr(bmm_mxfp8, '_native_tiling', lambda *args: {"tiling_key": 0x20914, "tiling_data": data})
    clear_mx_bmm_tiling_cache()
    try:
        with pytest.raises(ValueError, match=message):
            make_mx_bmm_tiling("NT", *dims, 2, 32, device='cpu')
    finally:
        clear_mx_bmm_tiling_cache()


@pytest.mark.usefixtures("compile_tiling_only")
def test_bmm_tiling_ignores_the_native_block_count(monkeypatch):
    """Keep the Dense descriptor unchanged by the compile provider's block count."""
    dims = (129, 1280, 3584)
    payload = _bmm_data(dims)
    provider = Mock(return_value={"tiling_key": 0x20010, "block_dim": 1, "tiling_data": payload})
    monkeypatch.setattr(bmm_mxfp8, '_native_tiling', provider)
    clear_mx_bmm_tiling_cache()
    try:
        assert make_mx_bmm_tiling('NN', *dims, 2, 32, device='cpu') == MxBmmTiling(0x20010, payload)
    finally:
        clear_mx_bmm_tiling_cache()


def test_shared_inference_skips_unsupported_backward(monkeypatch):
    """Check shared inference skips unsupported backward."""
    spec = MegaMoeSpec(128, 512, 256, 12, 8, None, 1024, 4, None, 0, 32,
                       precision='mxfp8', shared_intermediate_size=128)

    def tiling(layout, m, n, k, output_bytes, cubes, *, device):
        del cubes, device, output_bytes
        if layout == 'TN':
            raise OSError("Unable to load CANN tiling")
        return MxBmmTiling(0x20914, struct.pack("<3I52x", m, n, k))

    monkeypatch.setattr(shared_expert, "make_mx_bmm_tiling", tiling)
    assert shared_expert.prepare_shared_tilings(spec, 129, 'cpu', with_backward=False).backward is None
    with pytest.raises(ValueError, match=r"Shared expert dw2.*Unable to load CANN tiling"):
        shared_expert.prepare_shared_tilings(spec, 129, 'cpu', with_backward=True)


@pytest.mark.parametrize("error", [RuntimeError("tiling failed"), AttributeError("missing DoOpTilingForCompile")])
def test_tbe_platform_restored_on_provider_failure(monkeypatch, compile_platform, error):
    cann_tiler = Mock(side_effect=error)
    monkeypatch.setitem(sys.modules, "tbe.common.utils.op_tiling", SimpleNamespace(do_op_tiling=cann_tiler))
    monkeypatch.setattr(torch.npu, "device", nullcontext)
    with pytest.raises(RuntimeError if isinstance(error, RuntimeError) else ValueError, match=str(error)):
        make_mx_bmm_tiling("NT", 10, 2560, 3584, 2, 32, device=torch.device("npu", 1))
    assert tuple(compile_platform.values()) == ("Ascend310B1", "AiCore", 1)


def _shared_runtime(spec, forward, rows=None):
    rows = spec.local_num_tokens if rows is None else rows
    tilings = shared_expert.prepare_shared_tilings(spec, rows, 'cpu', with_backward=not forward)
    return build_mxfp8_runtime(spec, forward=forward, shared_tilings=tilings)


def _tasks_by_stage(program):
    offset = 0
    stages = {}
    for op in program.graph.topological_sort():
        stages[op.name] = list(program.config.all_tasks[offset:offset + op.task_num])
        offset += op.task_num
    return stages


@pytest.mark.parametrize('single_axis,full,training', [
    (True, False, True), (False, True, True), (False, False, False), (False, False, True),
])
@pytest.mark.usefixtures("dense_tiler")
def test_shared_input_reuse_preserves_fifo_join_and_saved_columns(single_axis, full, training):
    """Check the shared FC1 readiness join and columns retained for backward."""
    spec = MegaMoeSpec(
        512, 512, 256, 8, 2, None, 2048, 2, None, 0, 32,
        precision='mxfp8', architecture=3510, transport_engine='udma', dispatch_mode='pull',
        shared_single_axis=single_axis, shared_intermediate_size=256, ready_depth=8,
        apply_probs_before_fc2=True, fuse_token_permute=True, forward_dispatch_dtype='mxfp8',
        recompute=MegaMoeRecomputeOptions(permute=True, shared="full" if full else "none"),
    )
    tilings = shared_expert.prepare_shared_tilings(spec, 512, 'cpu', with_backward=training)
    runtime = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    stages = _tasks_by_stage(runtime)
    buffers = execution.prepare_shared_forward_buffers(
        torch.empty((512, 512), dtype=torch.bfloat16), spec, 0, retain_backward=training)
    assert ('x_col' in buffers) == (training and not full)
    if training and not single_axis and not full:
        assert 'x_row' in buffers and 'shared_quant_x' in stages
        assert not runtime.row_plan.shared_x_event
        return
    assert 'x_row' not in buffers and 'shared_quant_x' not in stages
    dependency = stages['shared_up'][0].dependent_event
    assert dependency & EVENT_PAIR_FLAG
    pair = runtime.config.all_events[dependency & ~EVENT_PAIR_FLAG]
    assert {pair.first_event, pair.second_event} == {
        runtime.row_plan.shared_x_event, stages['shared_ready'][0].trigger_event}


def test_shared_single_axis_wave_preserves_quant_axes_and_complete_dx(dense_tiler):
    """Check shared single axis wave preserves quant axes and complete dx."""
    del dense_tiler
    rows, hidden, split = 1025, 2304, 512
    spec = MegaMoeSpec(
        rows, hidden, 2560, 64, 6, None, 8192, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, transport_engine='udma', dispatch_mode='push',
        schedule_policy='token_wave', compute_split=256, shared_compute_split=split,
        shared_single_axis=True, shared_intermediate_size=hidden, shared_stage_endpoints=('down', 'dx'),
        prioritize_routed=True, apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        fuse_backward_epilogue=True, forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8',
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True),
    )
    tilings = shared_expert.prepare_shared_tilings(spec, rows, 'cpu', with_backward=True)
    forward = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    assert forward.config.schedule_info['shared_compute_split'] == split
    stages = _tasks_by_stage(forward)
    assert any(queue.get('candidate_ready_depth') == 8
               for queue in explain_schedule(forward.config)['queues'])
    assert len(stages['shared_quant_x_col']) == spec.num_cube_cores
    assert all(t.extra_value_1 == MxQuantAxes.COLUMN and t.task_split_value == 1
               for t in stages['shared_quant_x_col'])
    assert forward.row_plan.shared_tile_rows == split
    assert not any(name.startswith('shared_quant_x_tile_') for name in stages)
    for index in range(3):
        up = stages[f'shared_up_tile_{index}'][0]
        assert up.dependent_event == forward.row_plan.shared_x_event + index
        assert forward.config.all_event_num_triggers[up.dependent_event] == 2 * spec.num_cube_cores - 1
        assert up.inputs[0].base_ptr_offset == index * split * hidden
    backward = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    stages = _tasks_by_stage(backward)
    for join_name, tile_name, consumer in (('shared_swiglu_grad_done', 'shared_swiglu_grad_quant', 'shared_dw1'),
                                          ('shared_dx', 'shared_dx', 'backward_restore_dx')):
        join = stages[join_name]
        event = join[0].trigger_event
        assert backward.config.all_event_num_triggers[event] == 3
        assert {t.dependent_event for t in join} == {
            stages[f'{tile_name}_tile_{index}'][0].trigger_event for index in range(3)}
        dependency = stages[consumer][0].dependent_event
        if consumer == 'shared_dw1':
            assert dependency == event
        else:
            pair = backward.config.all_events[dependency & ~EVENT_PAIR_FLAG]
            assert event in (pair.first_event, pair.second_event)


def _queues_by_stage(program):
    labels = [(op.name, lane) for op in program.graph.topological_sort() for lane in range(op.task_num)]
    labels.append(('terminate', 0))
    for worker in explain_schedule(program.config)['queues']:
        candidates = worker.get('candidate_tasks', []) + worker.get('fifo_candidate_tasks', [])
        yield (worker, [labels[task] for task in worker['tasks']],
               [labels[task] for task in candidates])


@pytest.mark.parametrize("activation,full", [(False, False), (True, False), (True, True)])
def test_shared_single_axis_follows_the_saved_backward_operands(activation, full, dense_tiler):
    """Check shared single axis follows the saved backward operands."""
    del dense_tiler
    spec = MegaMoeSpec(384, 512, 128, 32, 2, 1.0, 768, 8, None, 0, 4,
                       precision='mxfp8', architecture=3510, shared_intermediate_size=128,
                       shared_single_axis=True, ready_depth=8, shared_stage_endpoints=('down', 'dx'),
                       recompute=MegaMoeRecomputeOptions(
                           shared="full" if full else "activation" if activation else "none"))
    tilings = shared_expert.prepare_shared_tilings(spec, 257, 'cpu', with_backward=True)
    forward = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    stages = _tasks_by_stage(forward)
    backward = _tasks_by_stage(build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings))
    assert {t.extra_value_1 for t in stages['shared_quant_x']} == {MxQuantAxes.ROW}
    assert {t.extra_value_1 for t in stages['shared_swiglu_quant']} == {
        MxQuantAxes.ROW if activation else MxQuantAxes.DUAL
    }
    assert ('x_col' in forward.shared_buffer_names) is not full
    assert ('activation_col' in forward.shared_buffer_names) is not activation
    assert {t.extra_value_1 for t in backward['shared_quant_dy'] + backward['shared_swiglu_grad_quant']} == {
        MxQuantAxes.DUAL
    }
    if activation:
        assert {t.extra_value_1 for t in backward['shared_restore_activation']} == {MxQuantAxes.COLUMN}
    if full:
        assert 'shared_quant_x_col' not in stages
        return
    swiglu_event = stages['shared_swiglu_quant'][0].trigger_event
    assert {t.dependent_event for t in stages['shared_down']} == {swiglu_event}
    assert forward.config.all_event_num_triggers[swiglu_event] == len(stages['shared_swiglu_quant'])
    assert 'shared_ready' not in stages
    column = stages['shared_quant_x_col']
    assert {t.extra_value_1 for t in column} == {MxQuantAxes.COLUMN}
    assert {t.dependent_event for t in column} == {swiglu_event}
    for worker, _, candidates in _queues_by_stage(forward):
        if worker['kind'] == 'aiv' and worker['worker'] % 2 == 0:
            assert candidates[-1][0] == 'shared_quant_x_col'

    partial = replace(spec, shared_stage_endpoints=('swiglu_quant', 'dx'))
    forward = build_mxfp8_runtime(partial, forward=True, shared_tilings=tilings)
    for worker, tasks, candidates in _queues_by_stage(forward):
        if worker['kind'] == 'aiv' and worker['worker'] % 2 == 0:
            primary = [task for task in tasks if task not in candidates]
            assert primary[-1][0] == 'shared_quant_x_col'
            assert 'shared_quant_x_col' not in {name for name, _ in candidates}


def _paired_queues(program, baseline):
    """Compare transport once and expose queue order without task ID renumbering."""
    for (worker, tasks, candidates), (old, original, original_candidates) in zip(
        _queues_by_stage(program), _queues_by_stage(baseline), strict=True,
    ):
        kind, lane = worker['kind'], worker['worker']
        assert (kind, lane) == (old['kind'], old['worker'])
        if kind == 'aiv' and lane % 2:
            assert worker['queue_ready_lookahead'] == 0
            assert tasks == original and not candidates
            assert [bytes(program.config.all_tasks[i]) for i in worker['tasks']] == [
                bytes(baseline.config.all_tasks[i]) for i in old['tasks']
            ]
        yield worker, tasks, candidates, original, original_candidates


def _assert_tail_join(spec, program, join, routed_tail, first_tail, previous=()):
    """Check the aggregate credit at the first tail task."""
    cfg = program.config
    head_only = (spec.ready_depth or 0) <= 1
    event = join[0].trigger_event
    assert {task.trigger_event for task in join} == {event}
    assert {task.dependent_event for task in first_tail} == {event}
    if previous:
        assert {task.trigger_event for task in previous} == {event}
    assert cfg.all_event_num_triggers[event] == len(join) + len(previous)

    kind = TaskAiCoreType.TASK_AICORE_CUBE if head_only else TaskAiCoreType.TASK_AICORE_VECTOR
    dependencies = {EVENT_INVALID_ID} if head_only else {task.trigger_event for task in routed_tail}
    if any(op.name == 'routed_cube_done' for op in program.graph.topological_sort()):
        done = program.graph.get_op('routed_cube_done')
        assert {op.name for op in done.predecessors} == {'dx', 'dw1', 'dw2'}
        stages = _tasks_by_stage(program)
        signal_credits = stages[done.name] + stages['dw1'] + stages['dw2']
        assert {task.dependent_event for task in stages[done.name]} == dependencies
        dependencies = {task.trigger_event for task in signal_credits}
        assert len(dependencies) == 1
        assert cfg.all_event_num_triggers[next(iter(dependencies))] == len(signal_credits)
    assert len(join) == (spec.num_cube_cores if head_only else len(dependencies))
    assert {task.task_aicore_type for task in join} == {kind}
    assert {task.dependent_event for task in join} == dependencies


@pytest.mark.parametrize("lookahead,endpoint,split_dw2", [
    (1, None, False), (8, None, False), (8, "dw2", False), (8, "da", False),
    (1, "swiglu_grad_quant", False), (8, "dw1", False), (8, "dx", False), (8, None, True),
])
def test_shared_streamk_backward_overlap_preserves_stage_priority(lookahead, endpoint, split_dw2, dense_tiler):
    """Check shared streamk backward overlap preserves stage priority."""
    del dense_tiler
    spec = MegaMoeSpec(128, 3584, 1280, 8, 2, None, 256, 2, None, 0, 32,
                       precision="mxfp8", architecture=3510, shared_intermediate_size=1280,
                       dispatch_mode="pull", ready_depth=lookahead, shared_stage_endpoints=(None, endpoint))
    tilings = shared_expert.prepare_shared_tilings(spec, 65, "cpu", with_backward=True)
    backward = dict(tilings.backward)
    for stage in ("da", "dx", "dw2") if split_dw2 else ("da", "dx"):
        tiling = backward[stage]
        backward[stage] = replace(tiling, key=tiling.key | 0xB00, native_cubes=32, data=bytes(168))
    program = build_mxfp8_runtime(spec, forward=False, shared_tilings=replace(tilings, backward=backward))
    stages = _tasks_by_stage(program)
    cfg = program.config

    queues = list(_queues_by_stage(program))
    _, cube, cube_candidates = queues[0]
    _, aiv0, vector_candidates = queues[spec.num_cube_cores]

    # Mixed records use one slot for Dense and three for Stream-K. Each reduce
    # must point at its own partial, even with other records interleaved.
    record_slots = 0
    for name, tasks in stages.items():
        task = tasks[0]
        if task.task_type not in (TaskType.TASK_MX_BMM, TaskType.TASK_MX_BMM_PARTIAL, TaskType.TASK_MX_BMM_REDUCE):
            continue
        if task.task_type == TaskType.TASK_MX_BMM_REDUCE:
            assert task.extra_value_0 == stages[name.replace("_reduce", "_partial")][0].extra_value_0
            continue
        assert task.extra_value_0 == record_slots
        key, _, _, _, native_cubes = struct.unpack_from("<Q4I", program.bmm_descriptors, record_slots * 88)
        assert ((key >> 8) & 0xff == 11) == bool(native_cubes)
        record_slots += 3 if native_cubes else 1
    assert len(program.bmm_descriptors) == record_slots * 88

    reductions = (('shared_da_reduce', 0), ('shared_dx_reduce', 0))
    assert all(task in aiv0 and task not in cube for task in reductions)
    for dw, grad, consumer in (("dw2", "da", "shared_swiglu_grad_quant"), ("dw1", "dx", None)):
        partial = stages[f"shared_{grad}_partial"][0]
        reduce = stages[f"shared_{grad}_reduce"][0]
        assert reduce.dependent_event == partial.trigger_event
        assert cfg.all_event_num_triggers[partial.trigger_event] == spec.num_cube_cores
        if consumer:
            assert stages[consumer][0].dependent_event == reduce.trigger_event
        if dw == "dw2" and split_dw2:
            assert partial.dependent_event == stages["shared_dw2_reduce"][0].trigger_event
            continue
        weight_grad = stages[f"shared_{dw}"][0]
        weight_task, partial_task = (f'shared_{dw}', 0), (f'shared_{grad}_partial', 0)
        if endpoint == dw:
            assert partial.dependent_event == weight_grad.trigger_event
            assert weight_task in cube_candidates and partial_task not in cube_candidates
        else:
            assert weight_grad.dependent_event == partial.trigger_event
            assert cube.index(partial_task) < cube.index(weight_task)

    logical_order = [stage.value for stage in SharedBackwardStage]
    candidates = logical_order[:logical_order.index(endpoint) + 1] if endpoint else ()
    for grad in ("da", "dx"):
        assert ((f'shared_{grad}_partial', 0) in cube_candidates) == (grad in candidates)
        assert ((f'shared_{grad}_reduce', 0) in vector_candidates) == (grad in candidates)


@pytest.mark.parametrize('ep, experts, lookahead', [(1, 148, None), (4, 12, 8)])
@pytest.mark.parametrize('forward, clamp_limit', [(True, None), (False, None), (False, 0.5)])
def test_shared_graph_waits_for_routed_math_and_preserves_combine(ep, experts, forward, clamp_limit, lookahead,
                                                                  dense_tiler):
    """Check shared graph waits for routed math and preserves combine."""
    spec = MegaMoeSpec(128, 512, 256, experts, 8, None, 1024, ep, None, 0, 32,
                       dispatch_mode='pull', precision='mxfp8', architecture=3510,
                       shared_intermediate_size=128, partial_weight_grad_dtype='float32',
                       activation_parameters=SwiGLUParameters(clamp_limit=clamp_limit), ready_depth=lookahead)
    program = _shared_runtime(spec, forward, 65)
    routed = build_mxfp8_runtime(replace(spec, shared_intermediate_size=None), forward=forward)
    cfg = program.config
    assert (cfg.event_capacity > MIN_EVENT_CAPACITY) == (ep == 1)
    event_bytes = cfg.event_capacity * 4 + (2 * (ep + 1) * READY_CACHE_LINE_BYTES if ep > 1 else 0)
    owner = workspace.MegaMoeWorkspace(shared=False)
    # pylint: disable-next=protected-access
    allocations = dict(owner._allocation_specs(spec, torch.bfloat16, spec.receive_capacity))
    assert allocations['forward_event_counters'].shape == allocations['backward_event_counters'].shape == (event_bytes,)
    assert program.buffer_count <= 64
    assert program.gmm_descriptors == routed.gmm_descriptors
    assert program.quant_descriptors.startswith(routed.quant_descriptors)
    assert all(bytes(cfg.all_tasks[i]) == bytes(routed.config.all_tasks[i])
               for i in range(routed.config.task_num))
    stages = _tasks_by_stage(program)
    routed_names = [op.name for op in routed.graph.topological_sort()]
    assert list(stages)[:len(routed_names)] == routed_names
    if forward:
        assert dense_tiler == [('NT', 65, 256, 512, 2), ('NT', 65, 512, 128, 2)]
        dense_stages = ('shared_up', 'shared_down')
    else:
        assert dense_tiler[2:] == [('TN', 512, 128, 65, 4), ('NN', 65, 128, 512, 2),
                               ('TN', 256, 512, 65, 4), ('NN', 65, 512, 256, 2)]
        dense_stages = ('shared_dw2', 'shared_da', 'shared_dw1', 'shared_dx')
        for task in stages['shared_swiglu_grad_quant']:
            offset = 64 * task.extra_value_0 + 44
            assert struct.unpack_from('<I', program.quant_descriptors, offset) == (0,)
    for index, name in enumerate(dense_stages):
        tasks = stages[name]
        assert program.graph.get_op(name).op_type is OpType.BMM
        assert len(tasks) == spec.num_cube_cores
        assert all(task.task_type == TaskType.TASK_MX_BMM and task.extra_value_0 == index for task in tasks)
        assert cfg.all_event_num_triggers[tasks[0].trigger_event] == len(tasks)
    assert len(program.bmm_descriptors) == 88 * len(dense_stages)
    last_routed = stages['down' if forward else 'dx']
    join = stages['shared_ready']
    entry_name = 'shared_quant_x' if forward else 'shared_quant_dy'
    entry = stages[entry_name]
    assert join[0].trigger_event >= cfg.completion_event + ATOMIC_ADD_VALUE_LEN
    shared_triggers = (task.trigger_event for name, tasks in stages.items() if name.startswith('shared_')
                       for task in tasks if task.trigger_event != EVENT_INVALID_ID)
    assert max(shared_triggers) + ATOMIC_ADD_VALUE_LEN <= cfg.event_capacity
    head_only = (lookahead or 0) <= 1
    if head_only:
        assert {task.dependent_event for task in entry} == {EVENT_INVALID_ID}
        _assert_tail_join(spec, program, join, last_routed, stages[dense_stages[0]], entry)
    else:
        _assert_tail_join(spec, program, join, last_routed, entry)
    for worker, tasks, candidates, original, original_candidates in _paired_queues(program, routed):
        tail = [task for task in tasks if task[0].startswith('shared_')]
        assert [task for task in tasks if not task[0].startswith('shared_')] == original
        assert candidates == original_candidates
        if head_only and worker['kind'] == 'aic':
            assert tail == [(name, worker['worker']) for name in ('shared_ready', *dense_stages)]
        elif head_only and tail:
            assert len(tail) == 2 and tail[0] == (entry_name, worker['worker'] // 2)


@pytest.mark.parametrize('forward', [True, False])
def test_token_wave_shared_tail_uses_local_routed_completion(forward, dense_tiler):
    """Check token wave shared tail uses local routed completion."""
    del dense_tiler
    spec = MegaMoeSpec(128, 7168, 3072, 56, 6, 128, 0, 8, None, 0, 32,
                       dispatch_mode='pull', precision='mxfp8', architecture=3510,
                       shared_intermediate_size=3072)
    whole = _shared_runtime(spec, forward, 128)
    wave = _shared_runtime(replace(spec, schedule_policy='token_wave', compute_split=256), forward, 128)
    validate_mega_kernel_diagnostic_contract(wave.graph, wave.config, RUNTIME_INPUT_COUNT)
    stages = _tasks_by_stage(wave)
    first_cube = 'shared_up' if forward else 'shared_dw2'
    entry = 'shared_quant_x' if forward else 'shared_quant_dy'
    quant_tasks = stages[entry]
    event = quant_tasks[0].trigger_event
    assert 'shared_ready' not in stages
    assert {task.dependent_event for task in quant_tasks} == {EVENT_INVALID_ID}
    assert {task.trigger_event for task in quant_tasks} == {event}
    assert {task.dependent_event for task in stages[first_cube]} == {event}
    assert wave.config.all_event_num_triggers[event] == len(quant_tasks) == spec.num_cube_cores
    for worker, tasks, candidates, original, original_candidates in _paired_queues(wave, whole):
        assert not candidates and not original_candidates
        if worker['kind'] == 'aic' or worker['worker'] % 2 == 0:
            assert tasks == [task for task in original if task[0].startswith('shared_') and task[0] != 'shared_ready']
            assert tasks[0][0] == (first_cube if worker['kind'] == 'aic' else entry)


@pytest.mark.parametrize('forward, endpoint, lookahead', [
    (True, 'quant_x', 8),
    (True, 'up', None),
    (True, 'down', 8),
    (False, 'da', 1),
    (False, 'da', 8),
    (False, 'dx', None),
])
def test_shared_gap_fill_keeps_data_edges_routed_precedence_and_transport(
    forward, endpoint, lookahead, dense_tiler,
):
    """Check shared gap fill keeps data edges routed precedence and transport."""
    del dense_tiler
    spec = MegaMoeSpec(128, 512, 256, 64, 8, None, 4096, 8, None, 0, 32,
                       dispatch_mode='push', precision='mxfp8', architecture=3510,
                       shared_intermediate_size=128, ready_depth=lookahead)
    stages = (('quant_x', 'up', 'swiglu_quant', 'down') if forward else
              ('quant_dy', 'dw2', 'da', 'swiglu_grad_quant', 'dw1', 'dx'))
    prefix_size = stages.index(endpoint) + 1
    endpoints = (endpoint, None) if forward else (None, endpoint)
    baseline = _shared_runtime(spec, forward)
    program = _shared_runtime(replace(spec, shared_stage_endpoints=endpoints), forward)
    cfg = program.config
    tasks = _tasks_by_stage(program)
    join = tasks.get('shared_ready', [])
    shared = [tasks['shared_' + name] for name in stages]
    head_only = (lookahead or 0) <= 1
    assert {task.dependent_event for task in shared[0]} == {EVENT_INVALID_ID}
    _check_shared_stage_edges(forward, shared, endpoint)
    if prefix_size == len(stages):
        assert not join
    else:
        cube_stages = (1, 3) if forward else (1, 2, 4, 5)
        join_stage = next(index for index in cube_stages if index >= prefix_size) if head_only else prefix_size
        # Decoupled shared_da feeds shared_swiglu_grad_quant directly (skipping dw2).
        join_prev = 2 if (not forward and join_stage == 3) else join_stage - 1
        _assert_tail_join(spec, program, join, tasks[stages[-1]], shared[join_stage], shared[join_prev])
    assert cfg.event_capacity == baseline.config.event_capacity

    _check_gap_fill_queues(program, baseline, stages, prefix_size, head_only, join, lookahead)


def test_shared_weight_gradients_participate_in_existing_route_agreement():
    """A rank with only a shared gradient must still participate in backward."""
    weights = (torch.ones(1), torch.ones(1))
    shared = (torch.ones(1, requires_grad=True), torch.ones(1))
    spec = SimpleNamespace(dispatch_mode='push', auto_tokens=True, route_mode="exact", fuse_route_metadata=False)
    resources = SimpleNamespace(spec=spec, workspace=Mock(), placement=None)
    with patch.object(invocation, 'prepare_topk_route', return_value=object()) as route:
        with invocation.prepare_expert_invocation(
            weights[0], weights[0], weights[0], None, weights, resources, shared_expert_weights=shared,
        ):
            assert route.call_args.kwargs['autograd_mask'] == (1 | 1 << 12)


def _root(shape):
    root = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
    m, n = shape[-2:]
    root.row_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((*shape[:-2], m, n // 64, 2), dtype=torch.uint8)
    root.col_scale = torch.empty((*shape[:-2], m // 64, n, 2), dtype=torch.uint8)
    return root


@pytest.mark.parametrize('rows, scale_rows', [(0, 1), (65, 3)])
def test_shared_forward_and_backward_bind_current_weights_and_actual_rows(rows, scale_rows, monkeypatch, dense_tiler):
    """Check shared forward and backward bind current weights and actual rows."""
    del dense_tiler
    spec = MegaMoeSpec(128, 64, 64, 1, 1, None, 128, 1, None, 0, 32,
                       dispatch_mode='pull', precision='mxfp8', architecture=3510,
                       shared_intermediate_size=128, partial_weight_grad_dtype='float32')
    tilings = shared_expert.prepare_shared_tilings(spec, rows, 'cpu', with_backward=True)
    # pylint: disable-next=protected-access
    forward = backend._device_runtime(build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings), 'cpu', spec)
    # pylint: disable-next=protected-access
    backward = backend._device_runtime(build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings), 'cpu', spec)
    plan = SimpleNamespace(spec=spec, forward=forward, backward=backward)
    buffers_owner = Mock(source_buffer=torch.zeros((rows, 64), dtype=torch.bfloat16),
                     routed_buffer=torch.zeros((rows, 64), dtype=torch.bfloat16))
    resources = SimpleNamespace(spec=spec, workspace=buffers_owner, reuse_shared_buffers=False,
                                plan_for_capacity=Mock(return_value=plan))
    offsets = torch.zeros(1, dtype=torch.long)
    counts = torch.tensor([rows])
    metadata = RouteMetadata(offsets, offsets, offsets, offsets, offsets, offsets, counts,
                             expert_capacity=max(1, rows), plan_tokens=128)
    route = PreparedTopKRoute(buffers_owner.source_buffer, torch.arange(rows, dtype=torch.int32),
                              counts, metadata)
    h = torch.full((rows, 64), 1, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones(rows, 1, requires_grad=True)
    shapes = ((1, 64, 128), (1, 64, 64))
    routed = tuple(_root(shape) for shape in shapes)
    shared = _root((256, 64)), _root((64, 128))
    fresh_col_data = [torch.zeros_like(root.col_data) for root in shared]

    def _launch(buffers, runtime, events, direction='forward', *, indexed_dispatch=False, reduction_span=0):
        del events
        assert not indexed_dispatch and reduction_span == 0
        names = runtime.host.shared_buffer_names
        assert len(buffers) == runtime.host.buffer_count
        binds = dict(zip(names, buffers[-len(names):]))
        assert binds['group'].tolist() == [rows]
        assert binds['bmm'] is runtime.bmm
        axis = 'row' if direction == 'forward' else 'col'
        assert binds['w1'].data_ptr() == getattr(shared[0], f'{axis}_data').data_ptr()
        assert binds['w2_scale'].data_ptr() == getattr(shared[1], f'{axis}_scale').data_ptr()
        if direction == 'forward':
            assert binds['x'].data_ptr() == h.data_ptr()
            assert binds['x_col_scale'].shape == (scale_rows, h.shape[1], 2)
            binds['output'].fill_(5)
            buffers_owner.routed_buffer.fill_(2)
        else:
            assert torch.equal(binds['dy'], torch.full_like(h, 11))
            assert binds['dy_col_scale'].shape == (scale_rows, h.shape[1], 2)
            assert binds['dw1'].dtype == binds['dw2'].dtype == torch.float32
            binds['dx'].fill_(3)
            binds['dw1'].fill_(6)
            binds['dw2'].fill_(7)
            buffers[6].fill_(8)
            buffers[18].fill_(9)
            buffers_owner.routed_buffer.fill_(4)

    runner = execution.MXFP8Execution(resources, shared_tilings=tilings)
    monkeypatch.setattr(runner, '_launch', _launch)
    monkeypatch.setattr(execution.torch_npu, 'npu_moe_token_unpermute',
                        lambda output, mapping, probs: output.clone())
    monkeypatch.setattr(execution.multicore_ops, 'mega_moe_unpermute_grad_out',
                        lambda output, dy, mapping, probs, source, dp: dp.fill_(10))
    monkeypatch.setattr(execution.multicore_ops, 'moe_token_permute_grad',
                        lambda output, mapping, rows, top_k: output.clone())

    layer = SimpleNamespace(hidden_size=64, shared_intermediate_size=128, local_experts=1, intermediate_size=64)
    routed_weights = backend.prepare_weights(layer, routed, h)
    prepared_weights = backend.prepare_shared_weights(layer, shared, h)
    resolve = backend.MXFP8ExpertWeightBinding.resolve

    def resolve_current(binding, phase):
        assert phase != 'forward'
        return resolve(binding, phase)

    monkeypatch.setattr(backend.MXFP8ExpertWeightBinding, 'resolve', resolve_current)
    y = execute_mxfp8_experts(h, route, probs, routed_weights, runner, shared_weights=prepared_weights)
    torch.testing.assert_close(y, torch.full_like(h, 7))
    for root, col_data in zip(shared, fresh_col_data):
        root.row_data = root.row_scale = None
        root.col_data = col_data
    grads = torch.autograd.grad(y, (h, probs, *routed, *shared), grad_outputs=torch.full_like(h, 11))
    for grad, value in zip(grads, (7, 10, 9, 8, 6, 7)):
        torch.testing.assert_close(grad, torch.full_like(grad, value))


def test_shared_expert_public_configuration_and_weight_shapes():
    """Check shared expert public configuration and weight shapes."""
    sizes = {"hidden_size": 64, "intermediate_size": 128, "num_experts": 1, "top_k": 1}
    with pytest.raises(ValueError, match='requires MXFP8'):
        MegaMoeExperts(**sizes, shared_intermediate_size=64)
    with pytest.raises(ValueError, match='positive multiple of 64'):
        MegaMoeExperts(**sizes, precision='mxfp8', shared_intermediate_size=63)
    layer = MegaMoeExperts(**sizes, precision='mxfp8', shared_intermediate_size=256)
    try:
        hidden = torch.empty(1, 64, dtype=torch.bfloat16)
        backend.prepare_shared_weights(layer, (_root((512, 64)), _root((64, 256))), hidden)
        with pytest.raises(ValueError, match='Dense roots'):
            backend.prepare_shared_weights(layer, (_root((64, 512)), _root((64, 256))), hidden)
    finally:
        layer.close()


def _shared_replica_spec(dispatch, experts, *, priority=True, replay=False):
    return MegaMoeSpec(4096, 3584, 1792, experts, 8, None, 65536, 32, None, 0, 32,
                       dispatch_mode=dispatch, dispatch_split=4096, combine_split=4096,
                       partial_weight_grad_dtype='float32', device_replica_planner=True, max_receive_rows=65536,
                       precision='mxfp8', architecture=3510, transport_engine='udma', ready_depth=0,
                       apply_probs_before_fc2=True, shared_intermediate_size=1792, shared_single_axis=True,
                       shared_stage_endpoints=('down', 'dx') if priority else (None, None),
                       recompute=MegaMoeRecomputeOptions(permute=replay, activation=replay, shared='full'))


@pytest.mark.parametrize("phase", ("F", "R", "B"))
@pytest.mark.parametrize("bands,priority", [(True, True), (True, False), (False, True)])
def test_replica_shared_lanes_and_gradient_events(phase, bands, priority, dense_tiler):
    """The local expert neither consumes replica helpers nor publishes a return fence."""
    del dense_tiler
    spec = _shared_replica_spec('push' if bands else 'pull', 320, priority=priority)
    tilings = shared_expert.prepare_shared_tilings(spec, 4096, 'cpu', with_backward=phase != 'F')
    runtime = replica_graph.build_mxfp8_runtime(
        spec, forward=phase != 'B', home_experts=8, guest_bands=bands, stripe=True,
        shared_tilings=tilings, packed_input=phase == 'F' and bands, row_only_input=phase == 'F')
    cfg = runtime.config
    boundary = 43 if phase == 'B' else 34
    assert runtime.buffer_count == boundary + len(runtime.shared_buffer_names)
    assert runtime.bmm_descriptors and serialize_runtime_config(cfg)
    assert len(runtime.gradient_ready_events) == (2 if phase == 'B' else 0)
    fences = {event for projection in runtime.gradient_ready_events for event in projection}
    assert all(cfg.all_event_num_triggers[event] == 32 for event in fences)
    _check_local_lanes(cfg, boundary, fences)


def _check_local_lanes(cfg, boundary, fences):
    """Check exact task ownership and keep transport and replica helpers free."""
    shared = set()
    for tid, task in enumerate(cfg.all_tasks[:cfg.task_num]):
        if task.num_inputs and task.inputs[0].input_position >= boundary:
            shared.add(tid)
            assert task.trigger_event not in fences
    assert len(shared) >= 4 * 32
    for lane, q in enumerate(cfg.worker_queues[32:]):
        if lane % 2 or lane < 8:
            assert shared.isdisjoint(cfg.vector_task_indices[q.begin:q.end])
    queues = explain_schedule(cfg)['queues']
    assert sorted(tid for queue in queues for tid in queue["tasks"]) == list(range(cfg.task_num + 1))


@pytest.mark.parametrize("dispatch,bands,routed", [
    ("push", True, False), ("push", False, False), ("pull", False, False), ("pull", False, True),
])
def test_replica_shared_input_replay(dispatch, bands, routed, dense_tiler):
    """Push restores X in the backward graph. Pull retains a routed-only replay launch."""
    del dense_tiler
    resources = replica_backend.Resources.__new__(replica_backend.Resources)
    spec = _shared_replica_spec(dispatch, 256, replay=True)
    if routed:
        spec = replace(spec, prioritize_routed=True, shared_stage_endpoints=(None, None))
    resources.spec = spec
    resources.workspace = SimpleNamespace(event_experts=320)
    resources._token_capacity = 4096  # pylint: disable=protected-access
    resources._plans = OrderedDict()  # pylint: disable=protected-access
    resources.launch_cache = OrderedDict()
    device = torch.device('cpu')
    tilings = shared_expert.prepare_shared_tilings(spec, 4096, device, with_backward=True)
    with patch.object(replica_backend.shmem, 'debug_state', return_value={'config': {'udma_qp_count': 8}}):
        plan = resources.plan_for_capacity(65536, device, tokens=4096, route_experts=320, row_only_input=True,
                                           packed_input=False, guest_bands=bands, shared_tilings=tilings)
    replay = plan.input_recompute
    host = plan.backward.host
    assert plan.forward.event_capacity == plan.backward.event_capacity
    assert plan.forward.host.shared_buffer_names and host.shared_buffer_names
    if dispatch == 'push':
        assert replay is None and host.replica_replay
        _check_replica_push_replay(host, bands)
        return
    assert not host.replica_replay
    if routed:
        assert host.graph.get_op('shared_ready').predecessors == [host.graph.get_op('dx')]
    assert replay.event_capacity == plan.backward.event_capacity
    assert not replay.host.shared_buffer_names and replay.bmm is None
    assert [op.name for op in replay.host.graph.topological_sort()] == ['dispatch', 'quant_x']
    assert plan.backward.host.graph.get_op('restore_activation').task_num > 0
    runner = replica_execution.MXFP8Execution(resources, SimpleNamespace(placement=None), False, tilings)
    buffers = [torch.empty(0)] * replay.host.buffer_count
    events = torch.zeros(replay.event_capacity * 4, dtype=torch.int32)
    with patch.object(execution, 'launch_mxfp8_experts') as launch:
        runner._launch(buffers, replay, events, capture_phase='backward')  # pylint: disable=protected-access
    assert len(buffers) == 27
    launch.assert_called_once()


def _check_replica_push_replay(host, bands):
    """Verify the task counts and queue order of replica input replay."""
    cfg, ranges = host.config, task_ranges(host.graph)
    assert host.buffer_count == 43 + len(host.shared_buffer_names) + 2
    assert host.buffer_count <= RUNTIME_INPUT_COUNT - 4
    local = 10
    workers = 56 if bands else 64
    dispatch = ranges['restore_input_dispatch']
    quant = ranges['restore_input_quant']
    assert len(dispatch) == len(ranges['dispatch']) == 32 * (local + bands)
    assert len(quant) == local * workers
    if bands:
        for lane, q in enumerate(cfg.worker_queues[:32]):
            queue = cfg.cube_task_indices[q.begin:q.end]
            for slot in range(local):
                weight = ranges['dw1'].start + 32 * slot + lane
                first = ranges['dx'].start + 64 * slot + lane
                i = queue.index(weight)
                if slot < 8:
                    assert queue[i - 2:i] == [first, first + 32]
                else:
                    assert queue[i + 1:i + 3] == [first, first + 32]
    for slot in range(local):
        x = cfg.all_tasks[quant.start + workers * slot]
        assert x.inputs[0].input_position == host.buffer_count - 2
        assert x.extra_value_1 == MxQuantAxes.COLUMN
        assert [o.input_position for o in x.outputs[:x.num_outputs]] == [17, 30]
        assert cfg.all_event_num_triggers[x.dependent_event] == (64 if bands and slot == local - 1 else 32)
        assert cfg.all_event_num_triggers[x.trigger_event] == workers
        dw1 = cfg.all_tasks[ranges['dw1'].start + 32 * slot]
        assert dw1.dependent_event & EVENT_PAIR_FLAG
        pair = cfg.all_events[dw1.dependent_event & ~EVENT_PAIR_FLAG]
        assert pair.first_event == cfg.all_tasks[ranges['dx'].start + (2 if bands else 1) * 32 * slot].dependent_event
        assert pair.second_event == x.trigger_event
        assert dw1.trigger_event == host.gradient_ready_events[1][slot]
    for lane, q in enumerate(cfg.worker_queues[32:]):
        queue = cfg.vector_task_indices[q.begin:q.end]
        if bands and lane in (3, 5, 7, 9):
            assert not queue
        puts = [i for i in queue if i in dispatch]
        assert [i - dispatch.start for i in puts] == [
            i - ranges['dispatch'].start for i in queue if i in ranges['dispatch']]
        for i in puts:
            x = cfg.all_tasks[i]
            assert x.num_outputs == 1 and x.outputs[0].input_position == host.buffer_count - 2
            assert x.inputs[1].input_position == host.buffer_count - 1
            assert not x.extra_value_0


@pytest.mark.parametrize("home", [0, 8])
@pytest.mark.parametrize("priority,replay", [(True, "bf16"), (False, "bf16"), (True, "mxfp8")])
def test_shared_push_fc1_replay_events(home, priority, replay, dense_tiler):
    """The same shared FC1 producers serve indexed Push with and without guests."""
    del dense_tiler
    spec = replace(_shared_replica_spec("push", 32 * (13 if home else 8), priority=priority, replay=True),
                   receive_capacity=40960, forward_dispatch_dtype="mxfp8", input_replay_dtype=replay,
                   indexed_home_experts=home, device_replica_planner=bool(home), device_route_token_bound=4096,
                   fuse_token_permute=True, fuse_token_unpermute=True, fuse_backward_epilogue=True,
                   prioritize_routed=True, ready_depth=4)
    tilings = shared_expert.prepare_shared_tilings(spec, 4096, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    fused = priority and replay == "bf16"
    assert ("w1_restore" in host.shared_buffer_names) == fused
    assert ("x" in host.shared_buffer_names) == fused
    if not fused:
        return
    host = backend.fuse_input_replay(host, spec)
    cfg, tasks = host.config, task_ranges(host.graph)
    assert serialize_runtime_config(cfg)
    expected = {
        "up": ("quant_x",), "restore_activation": ("up",), "da": ("quant_dy",),
        "dw2": ("restore_activation", "quant_dy"), "swiglu_grad_quant": ("da", "up"),
    }
    for stage, sources in expected.items():
        events = tuple(cfg.all_tasks[tasks["shared_" + src].start].trigger_event for src in sources)
        assert len(set(events)) == len(sources)
        for index in tasks["shared_" + stage]:
            dependency = cfg.all_tasks[index].dependent_event
            if len(events) == 1:
                assert dependency == events[0]
            else:
                assert dependency & EVENT_PAIR_FLAG
                pair = cfg.all_events[dependency & ~EVENT_PAIR_FLAG]
                assert (pair.first_event, pair.second_event) == events


@pytest.mark.parametrize("replay_dtype,shared_recompute", [
    ("bf16", "full"),
    ("mxfp8", "activation"),
    ("mxfp8", "full"),
])
def test_shared_backward_dx_chain_promoted_and_decoupled(replay_dtype, shared_recompute, dense_tiler):
    """Critical shared backward stages must bypass FIFO and dw1/dw2 dependencies."""
    del dense_tiler
    spec = replace(
        _shared_replica_spec("push", 32 * 13, priority=True, replay=True),
        receive_capacity=40960, forward_dispatch_dtype="mxfp8", input_replay_dtype=replay_dtype,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared=shared_recompute),
        indexed_home_experts=8, device_replica_planner=True, device_route_token_bound=4096,
        fuse_token_permute=True, fuse_token_unpermute=True, fuse_backward_epilogue=True,
        partial_weight_grad_dtype="float32", early_replay_quant_experts=2,
        prioritize_routed=True, shared_stage_endpoints=("down", "dx"), ready_depth=8,
    )
    tilings = shared_expert.prepare_shared_tilings(spec, 4096, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = backend.fuse_input_replay(host, spec)
    cfg, ranges = host.config, task_ranges(host.graph)
    assert serialize_runtime_config(cfg)

    # shared_dx depends directly on shared_swiglu_grad_quant (never shared_dw1).
    grad_event = cfg.all_tasks[ranges["shared_swiglu_grad_quant"].start].trigger_event
    dx_event = cfg.all_tasks[ranges["shared_dx"].start].trigger_event
    assert cfg.all_tasks[ranges["shared_dx"].start].dependent_event == grad_event
    assert cfg.all_tasks[ranges["shared_dw1"].start].dependent_event == grad_event

    # shared_da depends directly on shared_quant_dy (never shared_dw2 or restore_activation).
    qdy_event = cfg.all_tasks[ranges["shared_quant_dy"].start].trigger_event
    assert cfg.all_tasks[ranges["shared_da"].start].dependent_event == qdy_event

    _check_shared_primary(cfg, ranges, replay_dtype)

    # AIV0 primary starts with critical shared vector ops (never starved behind routed work);
    # deferred replay quant sits in the candidate window.
    aiv0 = spec.num_cube_cores
    v_q = cfg.worker_queues[aiv0]
    v_split, v_fifo = worker_queue_bounds(cfg, aiv0)
    v_primary = list(cfg.vector_task_indices[v_q.begin:v_split])
    expected_vec = (["shared_quant_x"] if replay_dtype == "bf16" else []) + [
        "shared_quant_dy", "shared_swiglu_grad_quant",
    ]
    if shared_recompute != "none":
        expected_vec.append("shared_restore_activation")
    for idx, stage in enumerate(expected_vec):
        assert v_primary[idx] in ranges[stage]
    assert v_q.ready_depth >= 8 + len(expected_vec)
    assert v_fifo == v_q.end

    # backward_restore_dx depends directly on event_pair(combine_done, shared_dx).
    restore = cfg.all_tasks[ranges["backward_restore_dx"].start]
    assert restore.dependent_event & EVENT_PAIR_FLAG
    pair = cfg.all_events[restore.dependent_event & ~EVENT_PAIR_FLAG]
    assert dx_event in (pair.first_event, pair.second_event)

    first_order = _drain_shared_queues(host, ranges, spec.num_cube_cores, aiv0)
    # Verify shared_quant_dy (or shared_quant_x for bf16 replay) executes on AIV0 before routed quant_dy.
    assert first_order[0] in ranges[expected_vec[0]]


def test_shared_push_fc1_replay_storage():
    """New temporaries share the forward weight and preserve the saved activation."""
    x = torch.ones((2, 7, 128), dtype=torch.bfloat16)
    weight = SimpleNamespace(row_data=torch.empty(128, 128), row_scale=torch.empty(128, 2, 2))
    saved = [None, x, None, None, None, None]
    spec = SimpleNamespace(hidden_size=128, shared_intermediate_size=64)
    # pylint: disable-next=protected-access
    extra, rows = execution._prepare_shared_replay(saved, weight, spec, ("w1_restore",))
    assert rows is None
    assert extra["w1_restore"] is weight.row_data and extra["w1_restore_scale"] is weight.row_scale
    assert extra["x"].data_ptr() == x.data_ptr()
    assert extra["x"].shape == (14, 128)
    assert extra["x_row"].shape == saved[1].shape == (14, 128)
    assert extra["x_row_scale"].shape == (14, 2, 2) and saved[2].shape == (2, 128, 2)
    assert saved[5].shape == (14, 128) and saved[5].dtype == x.dtype


def test_shared_push_replay_template_rebinds_fc1(dense_tiler):
    """A token-count change must update the replayed UP tiling as well as the TN and dX tilings."""
    del dense_tiler
    spec = replace(_shared_replica_spec("push", 32 * 13, replay=True),
                   receive_capacity=40960, forward_dispatch_dtype="mxfp8", input_replay_dtype="bf16",
                   indexed_home_experts=8, device_route_token_bound=4096, fuse_route_metadata=True,
                   fuse_token_permute=True, fuse_token_unpermute=True, fuse_backward_epilogue=True,
                   prioritize_routed=True, ready_depth=4)
    first, second = (shared_expert.prepare_shared_tilings(spec, rows, "cpu", with_backward=True)
                     for rows in (4096, 3776))
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=first)
    # pylint: disable-next=protected-access
    template = backend._device_runtime(backend.fuse_input_replay(host, spec), "cpu", spec)
    # pylint: disable-next=protected-access
    rebound = backend._bind_shared_tilings(template, second.matmuls_for(spec, False), second.rows)
    fresh = build_mxfp8_runtime(spec, forward=False, shared_tilings=second)
    assert rebound.runtime is template.runtime
    assert rebound.host.bmm_descriptors != template.host.bmm_descriptors
    assert rebound.host.bmm_descriptors == fresh.bmm_descriptors
    assert "w1_restore" in rebound.host.shared_buffer_names


def _check_shared_stage_edges(forward, shared, endpoint):
    """Check producer edges and the branch that decouples dX from dW1."""
    def _check_edge(source, target):
        assert {t.trigger_event for t in source} == {t.dependent_event for t in target}

    if forward:
        for previous, following in zip(shared, shared[1:]):
            _check_edge(previous, following)
        return
    qdy, dw2, da, grad, dw1, dx = shared
    _check_edge(qdy, da)
    _check_edge(qdy, dw2)
    _check_edge(da, grad)
    _check_edge(grad, dw1)
    _check_edge(grad if endpoint == 'dx' else dw1, dx)


def _check_routed_order(original, candidates, current):
    """Compare the original primary order after removing the shared join marker."""
    primary = [task for task in original if task not in candidates and task[0] != 'shared_ready']
    assert [task for task in current if task[0] != 'shared_ready'] == primary + candidates
    return primary


def _check_gap_fill_queues(program, baseline, stages, prefix_size, head_only, join, lookahead):
    """Check shared queue placement while preserving routed order and lookahead."""
    early_stages = {f'shared_{name}' for name in stages[:prefix_size]}
    for worker, current, candidates, original, original_candidates in _paired_queues(program, baseline):
        expected_early = [task for task in original if task[0] in early_stages]
        assert sorted(candidates) == sorted(original_candidates + expected_early)
        primary = _check_routed_order(original, candidates, current)
        kind, lane = worker['kind'], worker['worker']
        if head_only and join and kind == 'aic':
            marker = ('shared_ready', lane)
            assert current.index(marker) == sum(not name.startswith('shared_') for name, _ in primary)
            assert marker not in candidates
        if kind == 'aic' or lane % 2 == 0:
            assert worker['queue_ready_lookahead'] == (lookahead or 0)


def _check_shared_primary(cfg, ranges, replay_dtype):
    """Verify primary producers and deferred shared gradients on the first cube."""
    cube_q = cfg.worker_queues[0]
    cube_split, cube_fifo = worker_queue_bounds(cfg, 0)
    cube_primary = list(cfg.cube_task_indices[cube_q.begin:cube_split])
    cube_cands = list(cfg.cube_task_indices[cube_split:cube_fifo])
    expected_cube = (["shared_up"] if replay_dtype == "bf16" else []) + ["shared_da", "shared_dx"]
    for idx, stage in enumerate(expected_cube):
        assert cube_primary[idx] in ranges[stage]
    assert cube_q.ready_depth >= 8 + len(expected_cube)
    assert any(tid in ranges["shared_dw2"] for tid in cube_cands)
    assert any(tid in ranges["shared_dw1"] for tid in cube_cands)
    assert cube_fifo == cube_q.end


def _shared_queue_inputs(host, ranges, cubes):
    """Mark external dispatch credits ready and recover all worker regions."""
    cfg = host.config
    fired = [0] * cfg.event_capacity
    # External prologue events ready before ProcessWorkerQueue begins.
    for ev in (0, cfg.ready_event, host.row_plan.replay_ready if hasattr(host, "row_plan") else 0):
        if 0 < ev < cfg.event_capacity:
            fired[ev] = cfg.all_event_num_triggers[ev]
    external_gets = set(ranges.get("dispatch", ())) | set(ranges.get("restore_input_dispatch", ()))
    # In Pull/Push mode remote peers deliver dispatch/replay credits upon completion.
    for tid in external_gets:
        ev = cfg.all_tasks[tid].trigger_event
        if 0 < ev < cfg.event_capacity:
            fired[ev] = cfg.all_event_num_triggers[ev]
    queues = []
    for w, q in enumerate(cfg.worker_queues):
        idx = cfg.cube_task_indices if w < cubes else cfg.vector_task_indices
        sp, fb = worker_queue_bounds(cfg, w)
        queues.append((list(idx[q.begin:sp]), q.ready_depth or 1,
                       list(idx[sp:fb]), cfg.worker_candidate_depths[w] if cfg.worker_candidate_depths else 1,
                       list(idx[fb:q.end])))
    return queues, fired, external_gets


def _take_shared_task(cfg, queue, external_gets, fired):
    """Try the primary, candidate and FIFO regions in device priority order."""
    def _ready(dep, fired):
        if dep in (0, 0xFFFFFFFF):
            return True
        if dep & EVENT_PAIR_FLAG:
            p = cfg.all_events[dep & ~EVENT_PAIR_FLAG]
            return _ready(p.first_event, fired) and _ready(p.second_event, fired)
        return fired[dep] >= cfg.all_event_num_triggers[dep]

    primary, depth, secondary, lookahead, fifo = queue
    for tasks, limit in ((primary, depth), (secondary, lookahead), (fifo, 1)):
        for index, tid in enumerate(tasks[:limit]):
            if tid in external_gets or _ready(cfg.all_tasks[tid].dependent_event, fired):
                return tasks.pop(index)
    return None


def _drain_shared_queues(host, ranges, cubes, aiv0):
    """Simulate queue progress and retain the first two AIV0 tasks."""
    cfg = host.config
    queues, fired, external_gets = _shared_queue_inputs(host, ranges, cubes)
    total = sum(len(a) + len(b) + len(c) for a, _, b, _, c in queues)
    done = 0
    first_order = []
    while done < total:
        progressed = False
        for wi, queue in enumerate(queues):
            picked = _take_shared_task(cfg, queue, external_gets, fired)
            if picked is not None:
                if wi == aiv0 and len(first_order) < 2:
                    first_order.append(picked)
                ev = cfg.all_tasks[picked].trigger_event
                if 0 < ev < cfg.event_capacity:
                    fired[ev] += 1
                done += 1
                progressed = True
        if not progressed:
            break
    assert done == total, f"Shared queue deadlock: {done}/{total}"
    return first_order

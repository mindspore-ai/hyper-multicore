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
"""Check paired FP32 rows and whole-expert replay against the original indexed task images."""
from dataclasses import replace

import pytest

from hyper_multicore import SwiGLUParameters
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import _schedule_forward
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import _home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.replay_gradient import (
    apply_paired_rows, apply_replay_gradient,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import _worker_layout, task_ranges
from hyper_multicore.modules.mega_moe.preset import resolve_preset
from hyper_multicore.scheduler.config import EVENT_PAIR_FLAG
from hyper_multicore.tasks.quantization_mxfp8 import MX_SWIGLU_TASK, MxQuantAxes
from tests.ut.modules.mega_moe.test_indexed_schedule import _ep32_spec


def _spec(rows=8192, width=1792):
    preset = resolve_preset('aiv_bound', indexed=True, whole_expert=True)
    return replace(_ep32_spec(rows), balanced_indexed_push=True, intermediate_size=width,
                   indexed_defaults=preset.indexed_push, backward_schedule=preset.tuning_options.scheduler.backward,
                   early_replay_quant_experts=8,
                   activation_parameters=SwiGLUParameters(fp32=True, clamp_limit=7.5))


def _backward(spec):
    tilings = backend.prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    for transform in (backend.fuse_input_replay, backend.finalize_backward_vector_schedule,
                      backend.apply_single_axis_activation, backend.apply_spread_self_combine,
                      backend.apply_bwd_cube_opts):
        host = transform(host, spec)
    return host


@pytest.mark.parametrize('waves', [2, 4, 8])
def test_paired_rows_preserve_waves_and_shared_tasks(waves):
    """Every selected slot reserves one complete set of row tasks for each configured wave."""
    spec = _spec()
    spec = replace(spec, indexed_defaults=replace(spec.indexed_defaults, fwd_guest_waves=waves))
    tilings = backend.prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    base = replace(spec, indexed_defaults=replace(spec.indexed_defaults, pipeline=False))
    host = _schedule_forward(build_mxfp8_runtime(base, forward=True, shared_tilings=tilings), base)
    result = apply_paired_rows(host, spec)
    cfg = result.config
    assert cfg.schedule_info['mx_fwd_waves'] == waves
    assert cfg.schedule_info['mx_paired_row_tasks'] == waves * spec.local_experts * 2 * spec.num_cube_cores
    assert result.quant_descriptors == host.quant_descriptors
    for tid in range(cfg.task_num):
        before, after = host.config.all_tasks[tid], cfg.all_tasks[tid]
        row = before.task_type == MX_SWIGLU_TASK and (before.extra_value_1 & 255) == MxQuantAxes.ROW
        assert after.extra_value_1 == (before.extra_value_1 | (1 << 25) if row else before.extra_value_1)
        assert before.trigger_event == after.trigger_event
    validate_mega_kernel_diagnostic_contract(result.graph, cfg, result.buffer_count)


@pytest.mark.parametrize('rows,width', [(8192, 1792), (4096, 1024)])
def test_fusion_keeps_both_full_fences(rows, width):
    """Use actual candidate assignments and retain every dP producer even in the alternate views."""
    spec = _spec(rows, width)
    host = _backward(spec)
    result = apply_replay_gradient(host, spec)
    cfg = result.config
    ranges = task_ranges(host.graph)
    cores = spec.num_cube_cores
    assert result.quant_descriptors == host.quant_descriptors
    assert list(cfg.all_event_num_triggers) == list(host.config.all_event_num_triggers)
    slots = cfg.schedule_info['mx_replay_slots']
    assert 0 < len(slots) < spec.local_experts
    for slot in slots:
        da = cfg.all_tasks[ranges['da'][slot * cores]].trigger_event
        for lane in range(2 * cores):
            index = slot * 2 * cores + lane
            src = cfg.all_tasks[ranges['restore_activation'][index]]
            dst = cfg.all_tasks[ranges['swiglu_grad_quant'][index]]
            assert src.extra_value_1 == (MxQuantAxes.COLUMN | (1 << 24))
            assert dst.extra_value_1 == (MxQuantAxes.DUAL | (1 << 24))
            assert src.dependent_event == da
            assert dst.dependent_event & EVENT_PAIR_FLAG
            join = cfg.all_events[dst.dependent_event & ~EVENT_PAIR_FLAG]
            assert (join.first_event, join.second_event) == (da, src.trigger_event)
    validate_mega_kernel_diagnostic_contract(result.graph, cfg, result.buffer_count)
    _assert_views(host, result, spec, ranges, slots)


def _assert_views(host, result, spec, ranges, slots):
    """Verify matching task sets, transfer owners and both upper/lower dP tasks on the math AIV."""
    cores = spec.num_cube_cores
    for retain in (None, False, True):
        views = [h.config if retain is None else _home_queues(h, spec, retain) for h in (host, result)]
        vectors = [_worker_layout(view, cores)[1] for view in views]
        assert sorted(t for q in vectors[0] for t in q) == sorted(t for q in vectors[1] for t in q)
        active = [slot for slot in slots if retain is None or slot < spec.indexed_home_experts
                  or (retain and slot == spec.local_experts - 1)]
        for lane, queue in enumerate(vectors[1]):
            _assert_queue(vectors[0][lane], queue, ranges, active, cores, lane)


def _assert_queue(before, queue, ranges, active, cores, lane):
    for name in ('dispatch', 'restore_input_dispatch', 'combine'):
        assert [i for i in queue if i in ranges[name]] == [i for i in before if i in ranges[name]]
    for slot in active:
        start = slot * 2 * cores + lane // 2
        assert ranges['restore_activation'][start + (lane % 2) * cores] in queue
        if lane % 2 == 0:
            assert ranges['swiglu_grad_quant'][start] in queue
            assert ranges['swiglu_grad_quant'][start + cores] in queue


def test_replay_rejects_mixed_layout_and_unproven_math():
    """A partial slot must never mix origin writes with dP product writes."""
    spec = _spec()
    host = _backward(spec)
    for activation in (SwiGLUParameters(fp32=False), SwiGLUParameters(fp32=True)):
        assert apply_replay_gradient(host, replace(spec, activation_parameters=activation)) is host
    for width in (192, 8320):
        assert apply_replay_gradient(host, replace(spec, intermediate_size=width)) is host
    ranges = task_ranges(host.graph)
    task = host.config.all_tasks[ranges['swiglu_grad_quant'][-1]]
    table = host.quant_descriptors
    position = task.extra_value_0 * 64 + 7
    altered = replace(host, quant_descriptors=table[:position] + b'\0' + table[position + 1:])
    assert apply_replay_gradient(altered, spec) is altered
    task.inputs[1].input_position = 0
    assert apply_replay_gradient(host, spec) is host
    task.inputs[1].input_position = 8
    task.dependent_event = 0
    assert apply_replay_gradient(host, spec) is host
    assert not any(host.config.all_tasks[i].extra_value_1 & (1 << 24) for i in ranges['restore_activation'])

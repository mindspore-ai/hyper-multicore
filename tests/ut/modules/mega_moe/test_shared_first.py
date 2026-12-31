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
"""Check indexed dY source reuse with actual worker queues and the Dense template cache."""
from collections import OrderedDict
from dataclasses import replace
from struct import pack, unpack_from
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import SwiGLUParameters
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8 import backend, shared_expert
from hyper_multicore.modules.mega_moe.backends.mxfp8.execution import _bind_dispatch_dy, _mx_source_views
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import _home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_first import apply_shared_first, shared_first_enabled
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.preset import resolve_preset
from hyper_multicore.modules.mega_moe.spec import BASE_INDEXED
from hyper_multicore.scheduler.config import EVENT_PAIR_FLAG
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.bmm_mxfp8 import make_mx_bmm_tiling
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantAxes
from tests.ut.modules.mega_moe.test_indexed_schedule import _ep32_spec


@pytest.fixture(autouse=True)
def _dense_tilings(monkeypatch):
    """Use the normal Dense keys with Host-only shape headers in place of a device tiler."""
    def _tiling(layout, m, n, k, output_bytes, cubes, *, device):
        empty = make_mx_bmm_tiling(layout, 0, n, k, output_bytes, cubes, device=device)
        return replace(empty, data=pack('<3I52x', m, n, k))

    monkeypatch.setattr(shared_expert, 'make_mx_bmm_tiling', _tiling)


def _spec(ep=32, cores=32, rows=8192, width=1792):
    preset = resolve_preset('aiv_bound', indexed=True, whole_expert=True)
    return replace(
        _ep32_spec(rows), ep_size=ep, num_experts=13 * ep, num_cube_cores=cores, reduction_cores=2 * cores,
        shared_single_axis=True, shared_intermediate_size=width, balanced_indexed_push=ep == cores,
        indexed_defaults=preset.indexed_push, backward_schedule=preset.tuning_options.scheduler.backward,
        early_replay_quant_experts=preset.tuning_options.scheduler.early_replay_quant_experts,
        activation_parameters=SwiGLUParameters(fp32=True, clamp_limit=10.0),
    )


def _tilings(spec, rows):
    return shared_expert.prepare_shared_tilings(spec, rows, 'cpu', with_backward=True)


def _runtime(spec, rows, state=None):
    state = state or SimpleNamespace(_shared_templates=OrderedDict())
    # pylint: disable-next=protected-access
    return backend.Resources._build_phase_runtime(state, spec, 'cpu', _tilings(spec, rows), False, True)


def _check_tiles(host, group, rows, width, axes):
    """Decode native row offsets and prove gap-free, 64-row aligned coverage."""
    intervals = []
    for tid in group:
        task = host.config.all_tasks[tid]
        assert task.extra_value_1 == axes
        start, remainder = divmod(task.inputs[0].base_ptr_offset, width)
        count = task.task_split_value - 1
        assert not remainder and start % 64 == 0 and count > 0
        assert count % 64 == 0 or start + count == rows
        intervals.append((start, start + count))
        fields = unpack_from('<IHBB10I2Q', host.quant_descriptors, task.extra_value_0 * 64)
        assert fields[6:8] == (0, 1)
    cursor = 0
    for begin, end in sorted(intervals):
        assert begin == cursor
        cursor = end
    assert cursor == rows


def _check_deps(host, groups):
    """Confirm activation and dW2 wait for the right inputs in the shared graph."""
    first = {key: host.config.all_tasks[group.start] for key, group in groups.items() if key.startswith('shared_')}
    dy = first['shared_quant_dy']
    assert dy.num_outputs == 2
    da = first['shared_da']
    assert da.dependent_event == host.source_quant_event
    grad = first['shared_swiglu_grad_quant']
    assert grad.dependent_event == da.trigger_event
    restore = first['shared_restore_activation']
    assert restore.dependent_event == EVENT_PAIR_FLAG | restore.trigger_event
    pair = host.config.all_events[restore.trigger_event]
    assert (pair.first_event, pair.second_event) == (dy.trigger_event, grad.trigger_event)
    assert first['shared_dw2'].dependent_event == restore.trigger_event
    assert first['shared_dx'].dependent_event == first['shared_dw1'].dependent_event == grad.trigger_event
    assert host.config.schedule_info['mx_shared_first']
    assert {'dispatch_dy_row', 'dispatch_dy_row_scale'} <= set(host.shared_buffer_names)


@pytest.mark.parametrize('ep,cores,rows,width', [(32, 32, 8192, 1792), (16, 24, 4096, 1024),
                                               (8, 32, 4001, 1536), (8, 24, 2048, 1024)])
def test_dispatch_rows_and_shared_credits(ep, cores, rows, width):
    """Keep all physical tasks, roots, shared restore work and routed descriptor bytes intact."""
    spec = _spec(ep, cores, rows, width)
    with patch.object(backend, 'shared_first_enabled', return_value=False):
        original = _runtime(spec, rows).host
    host = _runtime(spec, rows).host
    validate_mega_kernel_diagnostic_contract(host.graph, host.config, host.buffer_count)
    groups = task_ranges(host.graph)
    assert groups == task_ranges(original.graph)
    assert host.config.runtime_extension == original.config.runtime_extension
    assert bytes(host.config.all_event_num_triggers) == bytes(original.config.all_event_num_triggers)
    assert host.gmm_descriptors == original.gmm_descriptors and host.bmm_descriptors == original.bmm_descriptors
    assert host.buffer_count == original.buffer_count
    _check_deps(host, groups)
    _check_tiles(host, groups['shared_quant_dy'], rows, spec.hidden_size, MxQuantAxes.COLUMN)
    _check_tiles(host, groups['shared_restore_activation'], rows, 2 * width, MxQuantAxes.COLUMN)
    _check_tiles(host, groups['shared_swiglu_grad_quant'], rows, 2 * width, MxQuantAxes.DUAL)


def test_shared_templates_keep_live_rows_separate():
    """Switch between full and partial invocations without mutating an older context."""
    spec = _spec(ep=8, rows=4096)
    state = SimpleNamespace(_shared_templates=OrderedDict())
    full = _runtime(spec, 4096, state)
    before = serialize_runtime_config(full.host.config)
    short = _runtime(spec, 4001, state)
    assert 'dispatch_dy_row' not in short.host.shared_buffer_names
    assert short.runtime is not full.runtime
    again = _runtime(spec, 4096, state)
    assert again.runtime is full.runtime and again.host.quant_descriptors == full.host.quant_descriptors
    assert 'dispatch_dy_row' in again.host.shared_buffer_names
    assert serialize_runtime_config(full.host.config) == before
    legacy = _runtime(replace(spec, indexed_defaults=BASE_INDEXED), 4096)
    assert 'dispatch_dy_row' not in legacy.host.shared_buffer_names


def test_unsupported_shared_modes_and_tilings():
    """Reject alternative contracts before selecting a cached projection."""
    spec = _spec()
    dense = _tilings(spec, spec.local_num_tokens)
    assert shared_first_enabled(spec, dense)
    assert not shared_first_enabled(spec, None)
    for kwargs in ({'shared_single_axis': False}, {'backward_dispatch_dtype': 'bf16'},
                   {'dispatch_mode': 'pull'}, {'indexed_home_experts': 0}, {'compute_split': 512},
                   {'shared_stage_endpoints': ('down', 'da')}):
        assert not shared_first_enabled(replace(spec, **kwargs), dense)
    for mode in ('full', 'none'):
        assert not shared_first_enabled(replace(spec, recompute=replace(spec.recompute, shared=mode)), dense)
    for rows in (0, 63, 1024):
        assert not shared_first_enabled(replace(spec, local_num_tokens=rows), _tilings(spec, rows))
    for variant in (replace(dense.backward['da'], native_cubes=8), replace(dense.backward['da'], data=bytes(64))):
        assert not shared_first_enabled(spec, replace(dense, backward=dict(dense.backward, da=variant)))


def test_alternate_queues_fail_before_changes():
    """A missing credit in the single-guest path must leave the complete graph unchanged."""
    spec = _spec(ep=8, rows=4096)
    with patch.object(backend, 'shared_first_enabled', return_value=False):
        host = _runtime(spec, 4096).host
    home = _home_queues(host, spec)
    single = _home_queues(host, spec, retain_last=True)
    before = serialize_runtime_config(host.config)
    single.all_event_num_triggers[host.source_quant_event] -= 1
    assert apply_shared_first(host, spec, (home, single)) is host
    assert serialize_runtime_config(host.config) == before
    single.all_event_num_triggers[host.source_quant_event] += 1
    event = host.config.all_tasks[task_ranges(host.graph)['shared_restore_activation'].start].trigger_event
    host.config.all_events[event].first_event = host.source_quant_event
    assert apply_shared_first(host, spec, (home, single)) is host


def test_dispatch_dy_is_invocation_local():
    """The alias points to this invocation's source and scale, never to another context."""
    spec = _spec(ep=8, rows=8)
    shared = {'dy': torch.zeros((8, spec.hidden_size), dtype=torch.bfloat16)}
    first, second = (shared.copy() for _ in range(2))
    for current in (first, second):
        storage = torch.empty(shared['dy'].numel() * 33 // 32, dtype=torch.uint8)
        source, scale = _mx_source_views(None, spec, storage)
        _bind_dispatch_dy(current, source, scale)
        assert current['dispatch_dy_row'] is source and current['dispatch_dy_row_scale'] is scale
    assert first['dispatch_dy_row'].data_ptr() != second['dispatch_dy_row'].data_ptr()
    with pytest.raises(ValueError, match='full MX Dispatch'):
        _bind_dispatch_dy(second, source, scale[:-1])

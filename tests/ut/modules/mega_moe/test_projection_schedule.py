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
"""Check whole-K ownership, counter isolation and unchanged row-wave and pre-zero contracts."""
import ctypes
import subprocess
from collections import Counter
from dataclasses import replace

import pytest

from hyper_multicore.modules.mega_moe.backends.mxfp8.forward_waves import expand_forward_slot_waves
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.projection_schedule import (
    apply_projection_schedule, ready_row_base,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN
from hyper_multicore.scheduler.runtime import copy_runtime_config, serialize_runtime_config
from hyper_multicore.tasks.gmm_mxfp8 import (
    MX_GMM_ARGUMENT_LIMIT, MX_GMM_SCHEDULE_SHIFT, MX_GMM_TASK_TYPE, MxGmmDescriptor, MxGmmSchedule,
)
from tests.ut.modules.mega_moe.test_forward_waves import _make_indexed_spec
from tests.ut.modules.mega_moe.test_indexed_schedule import _compile_contract, _ep32_spec


@pytest.fixture(scope="module", name="checker")
def _checker(tmp_path_factory):
    return _compile_contract(tmp_path_factory, "mx_gmm_schedule_test.cpp", "contracts/mx_gmm_schedule.h",
                             "contracts/mx_gmm_descriptor.h", "contracts/mx_row_wave.h")


def test_schedule_encoding():
    """The 128-byte record rejects unknown policies, double use and argument truncation."""
    rec = MxGmmDescriptor()
    assert ctypes.sizeof(rec) == 128
    for arg in (0, -1, MX_GMM_ARGUMENT_LIMIT, True, 1.5):
        with pytest.raises(ValueError):
            rec.set_schedule(MxGmmSchedule.UP_CLAIM, arg)
    for policy in (MxGmmSchedule.DEFAULT, 1):
        with pytest.raises(ValueError):
            rec.set_schedule(policy, 1)
    rec.set_schedule(MxGmmSchedule.NT_FIRST, MX_GMM_ARGUMENT_LIMIT - 1)
    assert rec.schedule_argument == MX_GMM_ARGUMENT_LIMIT - 1
    with pytest.raises(ValueError):
        rec.set_schedule(MxGmmSchedule.NT_SECOND, 2)


def _check_tables(original, scheduled, checker):
    """Round-trip all real host records through the native validator and undo only the new fields."""
    assert serialize_runtime_config(scheduled.config) == serialize_runtime_config(original.config)
    assert "mx_projection" not in original.config.schedule_info
    data = scheduled.gmm_descriptors
    subprocess.run([str(checker)], input=data, check=True, timeout=30)
    restored = bytearray(data)
    size = ctypes.sizeof(MxGmmDescriptor)
    counts = Counter()
    for i in range(0, len(data), size):
        rec = MxGmmDescriptor.from_buffer(restored, i)
        counts[rec.schedule, rec.schedule_argument] += 1
        rec.flags &= (1 << MX_GMM_SCHEDULE_SHIFT) - 1
    assert bytes(restored) == original.gmm_descriptors
    return counts


def _check_range(config, base, count):
    """No counter overlaps a live event or its multiword atomic footprint."""
    assert 0 < base and base + count <= config.event_capacity
    assert not any(config.all_event_num_triggers[max(0, base - ATOMIC_ADD_VALUE_LEN + 1):base + count])
    for pair in config.all_events:
        assert not base <= pair.first_event < base + count
        assert not base <= pair.second_event < base + count


@pytest.mark.parametrize("ep,home,slots,cubes,rows,hidden,width,waves", [
    (32, 8, 13, 32, 8192, 3584, 1792, 2),
    (16, 6, 9, 24, 4096, 1536, 2048, 4),
    (8, 4, 6, 16, 2048, 2048, 512, 2),
])
def test_shared_projections(checker, ep, home, slots, cubes, rows, hidden, width, waves):
    """Use actual shared plans at three EP widths and non-proportional dA and dX dimensions."""
    spec = replace(_ep32_spec(rows), ep_size=ep, num_experts=slots * ep, indexed_home_experts=home,
                   num_cube_cores=cubes, hidden_size=hidden, intermediate_size=width, balanced_indexed_push=True)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    original = expand_forward_slot_waves(host, spec, waves=waves, scope="all")
    scheduled = apply_projection_schedule(original, spec, forward=True, publish=True)
    info = scheduled.config.schedule_info["mx_projection"]
    assert apply_projection_schedule(scheduled, spec, forward=True, publish=True) is scheduled
    counts = _check_tables(original, scheduled, checker)
    n = slots * waves
    base = info["row_base"]
    assert base == ready_row_base(host.row_plan.route_event)
    assert info["columns"] == hidden // 256 and info["tile_m"] == 256
    assert info["row_words"] == (spec.receive_capacity + 255) // 256 + n
    _check_range(original.config, base, info["row_words"])
    _check_range(original.config, info["up_base"], n)
    assert info["up_base"] + n <= base or base + info["row_words"] <= info["up_base"]
    assert counts[MxGmmSchedule.DOWN_PUBLISH, base] == cubes * n
    for i in range(n):
        assert counts[MxGmmSchedule.UP_CLAIM, info["up_base"] + i] == cubes
    original = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    scheduled = apply_projection_schedule(original, spec, forward=False)
    counts = _check_tables(original, scheduled, checker)
    info = scheduled.config.schedule_info["mx_projection"]
    assert info["nt_rows"] and abs(info["dw2_base"] - info["dw1_base"]) >= slots
    assert counts[MxGmmSchedule.NT_FIRST, (hidden + 255) // 256] == slots * cubes
    assert counts[MxGmmSchedule.NT_SECOND, (width + 255) // 256] == slots * cubes
    for key in ("dw2_base", "dw1_base"):
        _check_range(original.config, info[key], slots)
        for i in range(slots):
            assert counts[MxGmmSchedule.TN_CLAIM, info[key] + i] == cubes


def test_independent_projection_fallbacks():
    """A partial wave plan, a blocked row interval and a full counter arena have different fallbacks."""
    spec = _make_indexed_spec(ep=8, home=4, guests=2, cubes=16, tokens=2048)
    host = build_mxfp8_runtime(spec, forward=True, include_shared=False)
    partial = expand_forward_slot_waves(host, spec, waves=2, scope="guest")
    assert apply_projection_schedule(partial, spec, forward=True, publish=True) is partial
    full = expand_forward_slot_waves(host, spec, waves=2, scope="all")
    assert apply_projection_schedule(full, replace(spec, compute_split=1024), forward=True) is full
    cfg = copy_runtime_config(full.config)
    cfg.all_event_num_triggers[ready_row_base(full.row_plan.route_event) - 1] = 1
    blocked = apply_projection_schedule(replace(full, config=cfg), spec, forward=True, publish=True)
    info = blocked.config.schedule_info["mx_projection"]
    assert "row_base" not in info and "up_base" in info
    task = next(t for t in cfg.all_tasks if t.task_type == MX_GMM_TASK_TYPE)
    task.extra_value_0 = len(full.gmm_descriptors) // ctypes.sizeof(MxGmmDescriptor)
    invalid = replace(full, config=cfg)
    assert apply_projection_schedule(invalid, spec, forward=True) is invalid
    backward = build_mxfp8_runtime(spec, forward=False, include_shared=False)
    cfg = backward.config
    for i, threshold in enumerate(cfg.all_event_num_triggers):
        if not threshold:
            cfg.all_event_num_triggers[i] = 1
    scheduled = apply_projection_schedule(backward, spec, forward=False)
    info = scheduled.config.schedule_info["mx_projection"]
    assert info["nt_rows"] and "dw1_base" not in info and "dw2_base" not in info

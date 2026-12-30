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
"""Check the whole-group Down to Combine contract and conservative Push eligibility."""
import subprocess
from dataclasses import replace

import pytest

from hyper_multicore.modules.mega_moe import transport
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import _FORWARD_OPTIONS, _schedule_forward
from hyper_multicore.modules.mega_moe.backends.mxfp8.forward_waves import (
    ROW_COMBINE_FLAG, can_publish_rows, enable_ready_rows, encode_wave_combine_extra, expand_forward_slot_waves,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.projection_schedule import apply_projection_schedule
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.preset import resolve_preset
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.tasks.alltoall import ShmemTransferOptions
from tests.ut.modules.mega_moe.test_indexed_schedule import _compile_contract, _ep32_spec


def test_ready_row_contract(tmp_path_factory):
    """Resolve groups on Cube and drain clipped, disjoint fragments on Vector after all N tiles."""
    exe = _compile_contract(tmp_path_factory, "mx_ready_rows_test.cpp", "contracts/mx_gmm_descriptor.h",
                            "contracts/mx_row_wave.h", "contracts/mx_ready_rows.h")
    subprocess.run([str(exe)], check=True, timeout=30)


def _plan(ep, slots, cubes, waves):
    spec = replace(_ep32_spec(), rank_id=ep - 1, ep_size=ep, num_experts=slots * ep, num_cube_cores=cubes,
                   indexed_home_experts=slots - 3, balanced_indexed_push=ep == cubes)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    return spec, expand_forward_slot_waves(host, spec, waves=waves, scope="all")


@pytest.mark.parametrize("ep,slots,cubes,waves", [(32, 13, 32, 2), (16, 9, 24, 4), (8, 6, 16, 8)])
def test_publish_preserves_fragment_contract(monkeypatch, ep, slots, cubes, waves):
    """Every fragment keeps its original peer, offsets and event, including partial self queues."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_SORT_FWD_COMBINE", "1")
    spec, host = _plan(ep, slots, cubes, waves)
    assert can_publish_rows(host, spec)
    projected = apply_projection_schedule(host, spec, forward=True, publish=True)
    assert "row_base" in projected.config.schedule_info["mx_projection"]
    tagged = enable_ready_rows(projected)
    for tid in task_ranges(host.graph)["combine"]:
        original, actual = host.config.all_tasks[tid], tagged.config.all_tasks[tid]
        assert not original.extra_value_0 & ROW_COMBINE_FLAG
        assert actual.extra_value_0 == original.extra_value_0 | ROW_COMBINE_FLAG
        expected = type(original).from_buffer_copy(bytes(original))
        expected.extra_value_0 |= ROW_COMBINE_FLAG
        assert bytes(actual) == bytes(expected)


def test_publish_disabled_keeps_wave_and_claim(monkeypatch):
    """A non-dual transport, too few cores, wide slot mask or disabled sorting keeps ordinary wave PUTs."""
    spec, host = _plan(16, 9, 24, 2)
    monkeypatch.setenv("HYPER_MULTICORE_MX_SORT_FWD_COMBINE", "1")
    assert not can_publish_rows(host, replace(spec, udma_dual_qp=False))
    assert not can_publish_rows(host, replace(spec, transport_engine="mte"))
    assert not can_publish_rows(host, replace(spec, num_cube_cores=8))
    assert not can_publish_rows(host, replace(spec, num_experts=17 * spec.ep_size))
    monkeypatch.setenv("HYPER_MULTICORE_MX_SORT_FWD_COMBINE", "0")
    assert not can_publish_rows(host, spec)
    projected = apply_projection_schedule(host, spec, forward=True, publish=can_publish_rows(host, spec))
    info = projected.config.schedule_info["mx_projection"]
    assert "up_base" in info and "row_base" not in info
    tagged = enable_ready_rows(projected)
    assert bytes(tagged.config.all_tasks) == bytes(host.config.all_tasks)


@pytest.mark.parametrize("qps,enabled", [(2, True), (8, False), (8, True)])
def test_preset_wave_transport_fallback(monkeypatch, qps, enabled):
    """Bind runtime QPs before projection. Disabling row PUTs must retain all wave dependencies."""
    for option in _FORWARD_OPTIONS:
        monkeypatch.delenv("HYPER_MULTICORE_MX_" + option, raising=False)
    state = {"config": {"data_engine": "mte_udma", "udma_qp_count": qps}}
    monkeypatch.setattr(transport.shmem, "debug_state", lambda: state)
    monkeypatch.setattr(transport, "require_queue_backend", lambda: None)
    defaults = resolve_preset("aiv_bound", indexed=True, whole_expert=True).indexed_push
    spec = replace(_ep32_spec(), indexed_defaults=defaults if enabled else replace(defaults, pipeline=False))
    spec = transport.bind_runtime_transport(spec, dual_qp=None, paired_put=None)
    assert spec.udma_dual_qp == (qps == 8)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = _schedule_forward(build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings), spec)
    cfg = host.config
    projection = cfg.schedule_info.get("mx_projection", {})
    assert cfg.schedule_info["mx_fwd_waves"] == defaults.fwd_guest_waves
    publish = enabled and qps == 8
    assert ("up_base" in projection) == enabled
    assert ("row_base" in projection) == publish
    stage = task_ranges(host.graph)["combine"]
    assert cfg.all_event_num_triggers[host.combine_event] == len(stage)
    for tid in stage:
        task = cfg.all_tasks[tid]
        assert bool(task.extra_value_1 & ShmemTransferOptions.DUAL_QP) == spec.udma_dual_qp
        waves = encode_wave_combine_extra(defaults.fwd_guest_waves, task.dependent_event)
        assert task.extra_value_0 == waves | (ROW_COMBINE_FLAG if publish else 0)


def test_reject_mismatched_fragment(monkeypatch):
    """Check the second fragment of a real transfer, independently of the queue head."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_SORT_FWD_COMBINE", "1")
    spec, host = _plan(16, 9, 24, 2)
    stage = task_ranges(host.graph)["combine"]
    assert len(stage) == 2 * spec.num_experts
    for field in ("offset", "event", "options"):
        cfg = copy_runtime_config(host.config)
        fragment = cfg.all_tasks[stage[1]]
        if field == "offset":
            fragment.inputs[3].base_ptr_offset += 1
        elif field == "event":
            fragment.trigger_event += 1
        else:
            fragment.extra_value_1 = 0
        assert not can_publish_rows(replace(host, config=cfg), spec)

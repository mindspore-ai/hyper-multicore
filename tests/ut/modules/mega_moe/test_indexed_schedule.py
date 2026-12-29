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
"""Exercise indexed queue schedules, restore partitioning and forward-wave dependencies."""
from dataclasses import replace
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hyper_multicore import SwiGLUParameters
from hyper_multicore.experimental import PhaseScheduleOptions, VectorScheduleOptions
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.backend import (
    _BACKWARD_OPTIONS, _FORWARD_OPTIONS, _PLAN_OPTIONS, _queue_environment, _schedule_forward,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_schedule import (
    _move_self_combine,
    apply_bwd_cube_opts,
    apply_early_last_guest,
    apply_fwd_lookahead,
    apply_fwd_swiglu_share,
    apply_reserve_prefetch_helpers,
    apply_single_axis_activation,
    apply_spread_self_combine,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.forward_waves import (
    expand_forward_slot_waves,
    forward_wave_extra_events,
    resolve_forward_wave_config,
    unwaved_forward_slots,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import _home_queues, _queue_image, with_home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import (
    _worker_layout,
    finalize_backward_vector_schedule,
    task_ranges,
)
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import MXPlacementResources
from hyper_multicore.modules.mega_moe.preset import resolve_preset
from hyper_multicore.modules.mega_moe.workspace import _event_counter_bytes
from hyper_multicore.modules.mega_moe.spec import MegaMoeRecomputeOptions, MegaMoeSpec, indexed_flag
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.runtime import RUNTIME_HEADER_BYTES
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantAxes
from tests.common.native_sources import mega_moe_include


def _ep32_spec(tokens=8192):
    return MegaMoeSpec(
        ep_size=32, rank_id=0, local_num_tokens=tokens,
        hidden_size=3584, intermediate_size=1792, num_experts=32 * 13, top_k=8,
        num_cube_cores=32, dispatch_split=4096, combine_split=4096,
        receive_capacity=10 * tokens, max_receive_rows=10 * tokens,
        precision="mxfp8", architecture=3510, dispatch_mode="push",
        ready_depth=8, prioritize_routed=True, apply_probs_before_fc2=True,
        fuse_token_permute=True, fuse_token_unpermute=True,
        fuse_backward_epilogue=True, transport_engine="udma",
        udma_dual_qp=True, pair_peer_puts=True,
        indexed_home_experts=8, device_replica_planner=True,
        fuse_route_metadata=True, route_mode="bounded_device",
        device_route_token_bound=tokens, device_route_receive_factor=1.25,
        initial_capacity_factor=1.0, ep_group=None,
        forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
        input_replay_dtype="mxfp8", partial_weight_grad_dtype="float32",
        reduction_cores=64, shared_intermediate_size=1792,
        shared_stage_endpoints=("down", "dx"),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared="activation"),
    )


def test_preset_forward_workspace_and_overrides(monkeypatch):
    """K2 workspace sizing and queue ownership follow one per-layer preset."""
    for name in (*_PLAN_OPTIONS, "PLANNER_TIGHT_FILL"):
        monkeypatch.delenv("HYPER_MULTICORE_MX_" + name, raising=False)
    defaults = resolve_preset("aiv_bound", indexed=True, whole_expert=True).indexed_push
    base = replace(_ep32_spec(), balanced_indexed_push=True, activation_parameters=SwiGLUParameters(fp32=True))
    spec = replace(base, indexed_defaults=defaults)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = _schedule_forward(build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings), spec)
    cfg = host.config
    assert cfg.schedule_info["mx_fwd_waves"] == 2
    assert cfg.schedule_info["mx_fwd_wave_scope"] == "all"
    _, vectors, _, _ = _worker_layout(cfg, spec.num_cube_cores)
    assert not any(cfg.all_tasks[tid].task_type == TaskType.TASK_MX_SWIGLU_QUANT
                   for queue in vectors[1::2] for tid in queue)
    assert _event_counter_bytes(base) < 4 * cfg.event_capacity <= _event_counter_bytes(spec)
    parent = SimpleNamespace(spec=spec)
    args = {"replica_slots_per_rank": 5, "dedicated_bank": False, "receive_percent": 125,
            "rank_nodes": (0,) * 32, "mte_edges": None}
    assert MXPlacementResources(parent, **args).indexed_tight_fill == 3
    monkeypatch.setenv("HYPER_MULTICORE_MX_PLANNER_TIGHT_FILL", "0")
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", "0")
    assert MXPlacementResources(parent, **args).indexed_tight_fill == 0
    assert _event_counter_bytes(spec) == _event_counter_bytes(base)
    assert resolve_forward_wave_config(defaults)[0] == 0


def test_forward_composition_with_waves_k2():
    """Verify the two-wave task dependencies after all forward queue transforms."""
    spec = _ep32_spec(8192)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    sw_range = task_ranges(host.graph)["swiglu_quant"]
    for tid in sw_range:
        assert host.config.all_tasks[tid].extra_value_1 == MxQuantAxes.ROW
        assert host.config.all_tasks[tid].num_outputs == 2
    host = apply_early_last_guest(host, spec)
    host = apply_spread_self_combine(host, spec)
    with patch.dict("os.environ", {
        "HYPER_MULTICORE_MX_FWD_GUEST_WAVES": "2",
        "HYPER_MULTICORE_MX_FWD_WAVE_SCOPE": "all",
    }):
        waved = expand_forward_slot_waves(host, spec)
    assert waved.config.schedule_info["mx_fwd_waves"] == 2
    # All cloned swiglu_quant tasks keep ROW axis and num_outputs=2.
    for tid in range(waved.config.task_num):
        t = waved.config.all_tasks[tid]
        if tid in sw_range or waved.config.diagnostic_task_aliases.get(tid) in sw_range:
            assert (t.extra_value_1 & 0xFF) == MxQuantAxes.ROW
            assert t.num_outputs == 2
    # Verify slot 12 appears before slot 7 on cube lane 0 Up queue.
    up_range = task_ranges(host.graph)["up"]
    aliases = waved.config.diagnostic_task_aliases
    cubes, vectors, _, _ = _worker_layout(waved.config, 32)
    seen = []
    for tid in cubes[0]:
        orig = aliases.get(tid, tid)
        if orig in up_range:
            s = (waved.config.all_tasks[orig].task_index // 32) % 13
            if s not in seen:
                seen.append(s)
    assert seen == [0, 1, 2, 3, 4, 5, 6, 12, 7, 8, 9, 10, 11]
    # Verify spread moved home slots 0..6 self Combine off vector 1.
    cb_range = task_ranges(host.graph)["combine"]
    parts = len(cb_range) // 416
    moved = {cb_range.start + j * parts for j in range(7)}
    assert moved.isdisjoint(vectors[1])
    # Verify diagnostic contract passes on SINGLE_AXIS_ACT=1 + waves.
    validate_mega_kernel_diagnostic_contract(host.graph, host.config, host.buffer_count)
    validate_mega_kernel_diagnostic_contract(waved.graph, waved.config, waved.buffer_count)


def test_forward_waves_auto_gating():
    """Enable automatic waves only on the supported indexed configurations."""
    with patch.dict("os.environ", {"HYPER_MULTICORE_MX_FWD_GUEST_WAVES": "auto"}):
        assert resolve_forward_wave_config() == (-1, "all")
        assert forward_wave_extra_events(13) > 0
        for rows, expected in ((1024, 0), (4096, 2), (8192, 2)):
            spec = _ep32_spec(rows)
            tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
            host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
            waved = expand_forward_slot_waves(host, spec)
            assert waved.config.schedule_info.get("mx_fwd_waves", 0) == expected


@pytest.mark.parametrize("share,expected_moved", [("1", 6 * 32), ("2", 13 * 32)])
@pytest.mark.parametrize("waves", ["0", "2"])
def test_fwd_swiglu_share_composition(share, expected_moved, waves):
    """Check activation ownership after borrowing communication workers."""
    spec = _ep32_spec(8192)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    host = apply_early_last_guest(host, spec)
    host = apply_spread_self_combine(host, spec)
    with patch.dict("os.environ", {
        "HYPER_MULTICORE_MX_FWD_SWIGLU_SHARE": share,
        "HYPER_MULTICORE_MX_FWD_GUEST_WAVES": waves,
        "HYPER_MULTICORE_MX_FWD_WAVE_SCOPE": "guest",
    }):
        shared = apply_fwd_swiglu_share(host, spec, unwaved_forward_slots(spec))
        expected = min(8 * 32, expected_moved) if waves == "2" else expected_moved
        assert shared.config.schedule_info["mx_fwd_swiglu_moved"] == expected
        waved = expand_forward_slot_waves(shared, spec)
        validate_mega_kernel_diagnostic_contract(waved.graph, waved.config, waved.buffer_count)


def _compile_contract(tmp_path_factory, filename, *headers):
    """Compile the device contract with the host C++ toolchain."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("A C++ compiler is required to check the device contracts")
    source = Path(__file__).with_name(filename)
    output = tmp_path_factory.mktemp("contracts")
    include = mega_moe_include(output, *headers)
    executable = output / "check"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{include}", str(source), "-o", str(executable)], check=True, timeout=30)
    return executable


@pytest.fixture(scope="module", name="restore_checker")
def _restore_checker(tmp_path_factory):
    return _compile_contract(tmp_path_factory, "mx_restore_rows_test.cpp", "contracts/mx_restore_rows.h")


def test_mx_row_wave_slice_partition_and_alignment(tmp_path_factory):
    """Exercise the partition shared by GMM, quantization and Combine."""
    checker = _compile_contract(tmp_path_factory, "mx_row_wave_test.cpp", "contracts/mx_row_wave.h")
    subprocess.run([str(checker)], check=True, timeout=30)


def test_replica_quota_conservation(tmp_path_factory):
    """Check full and short K64 intervals, representability and whole-column fallback."""
    checker = _compile_contract(tmp_path_factory, "mx_replica_quota_test.cpp", "replica_quota.h",
                                "indexed_route_record.h", "contracts/mx_launch_descriptor.h")
    subprocess.run([str(checker)], check=True, timeout=30)


@pytest.mark.parametrize("tokens", [1537, 1570, 3072, 4096, 6145, 8192])
def test_backward_axes_spread_and_even_restore(tokens, restore_checker):
    """Check quantization axes, restore partitions and self-combine placement."""
    spec = _ep32_spec(tokens)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    ra_range = task_ranges(host.graph)["restore_activation"]
    for tid in ra_range:
        assert host.config.all_tasks[tid].extra_value_1 == MxQuantAxes.COLUMN
        assert host.config.all_tasks[tid].num_outputs == 2
    host = apply_spread_self_combine(host, spec)
    out = with_home_queues(host, spec)
    restore = task_ranges(out.graph)["backward_restore_dx"]
    tasks = [out.config.all_tasks[tid] for tid in restore]
    assert all(d.task_type == TaskType.TASK_MX_RESTORE_DX for d in tasks)
    assert sorted(d.task_split_num for d in tasks) == [48] * 32 + [96] * 32
    # Exercise the device helper for every runtime length with the real queue descriptors.
    assert sorted(d.extra_value_1 for d in tasks) == [1] * 32 + [2] * 32
    descriptors = "".join(f"{d.task_index} {d.task_split_num} {d.extra_value_1}\n" for d in tasks)
    subprocess.run([str(restore_checker)], input=f"{tokens}\n{descriptors}", text=True, check=True, timeout=30)


def _decode_queue_image(image, cfg_template):
    off = RUNTIME_HEADER_BYTES + 4 * (cfg_template.event_capacity + 2 * cfg_template.task_capacity)
    layout, table = struct.unpack_from("<II", image, 40)
    assert table == off
    queues = [struct.unpack_from("<6I", image, table + i * 24) for i in range(96)]
    return layout, queues


@pytest.mark.parametrize("mode", ["shared", "early", "all"])
@pytest.mark.parametrize("waves", ["0", "2"])
def test_reserve_prefetch_helpers_forward(mode, waves):
    """Keep prefetch work on the reserved workers for each wave configuration."""
    spec = _ep32_spec(8192)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    host = apply_early_last_guest(host, spec)
    host = apply_spread_self_combine(host, spec)
    assert host.config.worker_queues[0].ready_depth == 16
    with patch.dict("os.environ", {
        "HYPER_MULTICORE_MX_FWD_GUEST_WAVES": waves,
        "HYPER_MULTICORE_MX_FWD_WAVE_SCOPE": "all",
        "HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS": mode,
    }):
        waved = expand_forward_slot_waves(host, spec)
        _, vecs_before, _, _ = _worker_layout(waved.config, 32)
        before_set = set(t for q in vecs_before for t in q)
        reserved = apply_reserve_prefetch_helpers(waved, spec)
        assert reserved.config.schedule_info["mx_reserved_prefetch_helpers"] == mode
        assert reserved.config.schedule_info["mx_reserved_prefetch_moved"] > 0
        _, vecs_after, _, _ = _worker_layout(reserved.config, 32)
        aliases, sw_range, sw_parts = _check_forward_helpers(reserved, mode, vecs_after, spec)
        if mode == "early":
            # Verify slots 2..12 are still present on at least one helper.
            helper_slots = {
                (reserved.config.all_tasks[aliases.get(tid, tid)].task_index // sw_parts) % spec.local_experts
                for i in (0, 2, 4, 6) for tid in vecs_after[i]
                if aliases.get(tid, tid) in sw_range
            }
            assert helper_slots and min(helper_slots) >= 2
        after_set = set(t for q in vecs_after for t in q)
        assert after_set == before_set
        assert sum(len(q) for q in vecs_after) == sum(len(q) for q in vecs_before)
        validate_mega_kernel_diagnostic_contract(reserved.graph, reserved.config, reserved.buffer_count)


@pytest.mark.parametrize("mode", ["shared", "early", "all"])
@pytest.mark.parametrize("tokens", [4096, 8192])
def test_bwd_cube_opts_and_home_views(mode, tokens):
    """Preserve matrix dependencies in the normal and home-only schedules."""
    spec = _ep32_spec(tokens)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = fuse_input_replay(host, spec)
    host = finalize_backward_vector_schedule(host, spec)
    host = apply_single_axis_activation(host, spec)
    host = apply_spread_self_combine(host, spec)
    with patch.dict("os.environ", {
        "HYPER_MULTICORE_MX_BWD_CUBE_DEPTH": "28",
        "HYPER_MULTICORE_MX_BWD_EARLY_GUEST_DW": "1",
        "HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS": mode,
    }):
        opted = apply_bwd_cube_opts(host, spec)
        assert opted.config.worker_queues[0].ready_depth == 28
        rg = task_ranges(opted.graph)
        _check_guest_dw(opted, rg)
        out = with_home_queues(opted, spec)
    _, active_vecs, active_cands, active_fifo = _worker_layout(out.config, 32)
    _check_backward_helpers(out, spec, rg, mode, active_vecs)
    _check_restore_tails(rg, active_vecs, active_cands, active_fifo)
    _check_home_queues(out, opted, spec, mode)
    _, opted_vecs, _, _ = _worker_layout(opted.config, 32)
    assert set(t for q in active_vecs for t in q) == set(t for q in opted_vecs for t in q)
    assert sum(len(q) for q in active_vecs) == sum(len(q) for q in opted_vecs)


@pytest.mark.parametrize("waves,expect_comm", [("2", 0), ("0", 0)])
def test_fwd_lookahead(waves, expect_comm):
    """Check lookahead depth on communication and compute queues."""
    spec = _ep32_spec(8192)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    host = apply_early_last_guest(host, spec)
    host = apply_spread_self_combine(host, spec)
    with patch.dict("os.environ", {
        "HYPER_MULTICORE_MX_FWD_GUEST_WAVES": waves,
        "HYPER_MULTICORE_MX_FWD_WAVE_SCOPE": "all",
        "HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS": "shared",
    }, clear=False):
        waved = expand_forward_slot_waves(host, spec)
        reserved = apply_reserve_prefetch_helpers(waved, spec)
        looked = apply_fwd_lookahead(reserved, spec)
    assert looked.config.worker_queues[0].ready_depth == 64
    assert looked.config.worker_queues[0].poll_interval_us == 2
    assert looked.config.schedule_info["mx_fwd_cube_depth"] == 64
    assert looked.config.schedule_info["mx_fwd_math_depth"] == 64
    assert looked.config.schedule_info["mx_fwd_comm_depth"] == expect_comm
    assert looked.config.schedule_info["mx_queue_poll_us"] == 2
    for lane in range(32):
        assert looked.config.worker_queues[32 + 2 * lane].ready_depth == 64
        assert looked.config.worker_queues[32 + 2 * lane].poll_interval_us == 2
        assert looked.config.worker_queues[32 + 2 * lane + 1].ready_depth == expect_comm
        assert looked.config.worker_queues[32 + 2 * lane + 1].poll_interval_us == 2
    validate_mega_kernel_diagnostic_contract(looked.graph, looked.config, looked.buffer_count)


def test_fwd_lookahead_respects_paired_combine():
    """Preserve paired combine order when scanning ready tasks."""
    spec = _ep32_spec(8192)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    host = apply_single_axis_activation(host, spec)
    host = apply_early_last_guest(host, spec)
    host = apply_spread_self_combine(host, spec)
    cb = task_ranges(host.graph)["combine"]
    with patch.dict("os.environ", {"HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS": "shared"}, clear=False):
        reserved = apply_reserve_prefetch_helpers(host, spec)
        reserved.config.all_tasks[cb[0]].extra_value_1 |= 0x40
        looked = apply_fwd_lookahead(reserved, replace(spec, pair_peer_puts=False))
    assert looked.config.schedule_info["mx_fwd_comm_depth"] == 0
    for lane in range(32):
        assert looked.config.worker_queues[32 + 2 * lane + 1].ready_depth == 0


def test_bwd_queue_opts_and_home_queues():

    """Verify ready depths after the backward queue transformations."""
    spec = replace(
        _ep32_spec(8192),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared="none"),
        backward_dispatch_dtype="mxfp8",
        input_replay_dtype="mxfp8",
        pair_peer_puts=True,
        udma_dual_qp=True,
    )
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = fuse_input_replay(host, spec)
    host = finalize_backward_vector_schedule(host, spec)
    host = apply_single_axis_activation(host, spec)
    host = apply_spread_self_combine(host, spec)
    tuned = apply_bwd_cube_opts(host, spec)
    assert tuned.config.schedule_info["mx_bwd_cube_depth"] == 28
    assert tuned.config.schedule_info["mx_bwd_math_depth"] == 48
    assert tuned.config.schedule_info["mx_bwd_math_cand_depth"] == 28
    assert tuned.config.schedule_info["mx_bwd_comm_depth"] == 32
    assert tuned.config.schedule_info["mx_queue_poll_us"] == 2
    for lane in range(32):
        assert tuned.config.worker_queues[lane].ready_depth == 28
        assert tuned.config.worker_queues[lane].poll_interval_us == 2
        assert tuned.config.worker_queues[32 + 2 * lane].ready_depth == 48
        assert tuned.config.worker_queues[32 + 2 * lane].poll_interval_us == 2
        assert tuned.config.worker_candidate_depths[32 + 2 * lane] == 28
        assert tuned.config.worker_queues[32 + 2 * lane + 1].ready_depth == 32
        assert tuned.config.worker_queues[32 + 2 * lane + 1].poll_interval_us == 2
    validate_mega_kernel_diagnostic_contract(tuned.graph, tuned.config, tuned.buffer_count)

    home_cfg = _home_queues(tuned, spec)
    assert home_cfg is not None
    assert all(q.poll_interval_us == 2 for q in home_cfg.worker_queues)

    # Paired combine disables bwd comm lookahead.
    paired_host = apply_spread_self_combine(apply_single_axis_activation(
        finalize_backward_vector_schedule(fuse_input_replay(
            build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings), spec), spec), spec), spec)
    cb = task_ranges(paired_host.graph)["combine"]
    paired_host.config.all_tasks[cb[0]].extra_value_1 |= 0x40
    paired_tuned = apply_bwd_cube_opts(replace(paired_host), replace(spec, pair_peer_puts=False))
    assert paired_tuned.config.schedule_info["mx_bwd_comm_depth"] == 0
    for lane in range(32):
        assert paired_tuned.config.worker_queues[32 + 2 * lane + 1].ready_depth == 0


def test_sort_fwd_cube_flag():

    """Limit the forward matrix sort flag to compatible placements."""
    parent = SimpleNamespace(spec=_ep32_spec(8192))
    with patch.dict("os.environ", {}, clear=False):
        r = MXPlacementResources(parent, replica_slots_per_rank=5, dedicated_bank=False,
                                 receive_percent=125, rank_nodes=(0,) * 32, mte_edges=None)
        assert r.sort_fwd_cube is True
    with patch.dict("os.environ", {"HYPER_MULTICORE_MX_SORT_FWD_CUBE": "0"}, clear=False):
        r0 = MXPlacementResources(parent, replica_slots_per_rank=5, dedicated_bank=False,
                                  receive_percent=125, rank_nodes=(0,) * 32, mte_edges=None)
        assert r0.sort_fwd_cube is False
    with patch.dict("os.environ", {"HYPER_MULTICORE_MX_SORT_FWD_CUBE": "bad"}, clear=False):
        with pytest.raises(ValueError, match="HYPER_MULTICORE_MX_SORT_FWD_CUBE"):
            MXPlacementResources(parent, replica_slots_per_rank=5, dedicated_bank=False,
                                 receive_percent=125, rank_nodes=(0,) * 32, mte_edges=None)


@pytest.mark.parametrize("waves,scope,rows,shared", [
    ("2", "all", 8192, False), ("2", "all", 4096, False),
    ("auto", "guest", 8192, False), ("auto", "all", 4096, False), ("auto", "all", 1024, True),
    ("0", "all", 8192, True), ("2", "guest", 8192, True),
])
def test_forward_wave_combine_workers_own_no_home_wave_producers(monkeypatch, waves, scope, rows, shared):
    """A blocking Combine may wait for a later Down wave before its ready queue resumes."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", waves)
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_WAVE_SCOPE", scope)
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_SWIGLU_SHARE", "0")
    spec = replace(_ep32_spec(rows), balanced_indexed_push=True,
                   activation_parameters=SwiGLUParameters(fp32=True, clamp_limit=10.0))
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = _schedule_forward(build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings), spec)
    cfg = host.config
    _, vectors, _, _ = _worker_layout(cfg, spec.num_cube_cores)
    moved = sum(cfg.all_tasks[tid].task_type == TaskType.TASK_MX_SWIGLU_QUANT
                for queue in vectors[1::2] for tid in queue)
    assert moved == (64 if shared else 0)
    if not shared:
        assert cfg.schedule_info["mx_fwd_waves"] == 2
        assert cfg.schedule_info["mx_fwd_wave_scope"] == "all"
    validate_mega_kernel_diagnostic_contract(host.graph, cfg, host.buffer_count)


@pytest.mark.parametrize("name,forward,backward", [
    ("SINGLE_AXIS_ACT", True, True), ("EARLY_LAST_GUEST", True, False),
    ("SPREAD_SELF_COMBINE", True, True), ("EVEN_RESTORE", False, True),
    ("FWD_GUEST_WAVES", True, False), ("BWD_CUBE_DEPTH", False, True),
])
def test_queue_cache_keys_distinguish_overrides(monkeypatch, name, forward, backward):
    """Check the outer plan key as well as per-phase template keys."""
    key = "HYPER_MULTICORE_MX_" + name
    monkeypatch.delenv(key, raising=False)
    options = (_PLAN_OPTIONS, _FORWARD_OPTIONS, _BACKWARD_OPTIONS)
    initial = [_queue_environment(names) for names in options]
    monkeypatch.setenv(key, "0")
    changed = [_queue_environment(names) for names in options]
    assert [a != b for a, b in zip(initial, changed)] == [True, forward, backward]
    monkeypatch.delenv(key)
    assert initial == [_queue_environment(names) for names in options]


def _check_forward_helpers(reserved, mode, vecs_after, spec):
    """Keep early or shared work off the prefetch helpers."""
    rg = task_ranges(reserved.graph)
    aliases = getattr(reserved.config, "diagnostic_task_aliases", None) or {}
    shared_set = {t for name, r in rg.items() if name.startswith("shared_") for t in r}
    sw_range = rg["swiglu_quant"]
    sw_parts = len(sw_range) // spec.local_experts
    for i in (0, 2, 4, 6):
        if mode == "all":
            assert vecs_after[i] == []
        else:
            assert vecs_after[i]  # routed work retained on helpers
            for tid in vecs_after[i]:
                orig = aliases.get(tid, tid)
                assert orig not in shared_set
                if mode == "early" and orig in sw_range:
                    slot = (reserved.config.all_tasks[orig].task_index // sw_parts) % spec.local_experts
                    assert slot >= 2
    return aliases, sw_range, sw_parts


def _check_guest_dw(opted, rg):
    """Check the final guest heads both routed gradient queues."""
    cubes, _, cands, _ = _worker_layout(opted.config, 32)
    dw2_set, dw1_set = set(rg["dw2"]), set(rg["dw1"])
    for lane in range(32):
        dw_in_cand = [t for t in cubes[lane] if t in cands and (t in dw2_set or t in dw1_set)]
        slots = [(opted.config.all_tasks[t].task_index // 32) % 13 for t in dw_in_cand]
        assert slots[:2] == [12, 12]
        assert dw_in_cand[0] in dw2_set and dw_in_cand[1] in dw1_set


def _check_backward_helpers(out, spec, rg, mode, active_vecs):
    """Check reserved lanes and the earliest assigned routed slots."""
    shared_set = {t for name, r in rg.items() if name.startswith("shared_") for t in r}
    early_stages = ("quant_dy", "restore_activation", "swiglu_grad_quant", "restore_input_quant")
    early_info = {n: (rg[n], len(rg[n]) // spec.local_experts) for n in early_stages if n in rg}
    for i in (0, 2, 4, 6):
        if mode == "all":
            assert not active_vecs[i]
            continue
        assert active_vecs[i]
        assert shared_set.isdisjoint(active_vecs[i])
        if mode == "early":
            for stage_range, parts in early_info.values():
                slots = [(out.config.all_tasks[tid].task_index // parts) % spec.local_experts
                         for tid in active_vecs[i] if tid in stage_range]
                assert all(slot >= 2 for slot in slots)


def _check_restore_tails(rg, active_vecs, active_cands, active_fifo):
    """Ensure restore tasks remain last in every queue region."""
    tail = set(rg["backward_restore_dx"]) | set(rg["routed_cube_done"])
    for lane in range(4, 32):
        q = active_vecs[2 * lane]
        regions = (
            [t for t in q if t not in active_cands and t not in active_fifo],
            [t for t in q if t in active_cands],
            [t for t in q if t in active_fifo],
        )
        for reg in regions:
            tail_pos = [pos for pos, t in enumerate(reg) if t in tail]
            if tail_pos:
                first_tail = tail_pos[0]
                assert all(t in tail for t in reg[first_tail:])


def _check_home_queues(out, opted, spec, mode):
    """Validate both serialized home-only and single-copy queue images."""
    _, ext = out.config.runtime_extension
    home_bytes = _queue_image(_home_queues(opted, spec))
    assert ext[:len(home_bytes)] == home_bytes
    pad = -len(home_bytes) % 64
    single_bytes = ext[len(home_bytes) + pad:]
    _, home_q = _decode_queue_image(home_bytes, out.config)
    _, single_q = _decode_queue_image(single_bytes, out.config)
    assert any(home_q[32 + i][1] > home_q[32 + i][0] for i in (0, 2, 4, 6))
    if mode == "all":
        assert all(single_q[32 + i][1] == single_q[32 + i][0] for i in (0, 2, 4, 6))
    else:
        # single view preserves routed work on helpers while keeping shared moved off.
        assert any(single_q[32 + i][1] > single_q[32 + i][0] for i in (0, 2, 4, 6))


@pytest.mark.parametrize("ep,cores,home,guests,tokens", [
    (8, 8, 4, 2, 1537), (16, 16, 6, 3, 3072), (16, 32, 4, 3, 6144), (32, 32, 6, 4, 5376),
])
def test_whole_slot_queue_geometry(ep, cores, home, guests, tokens, monkeypatch):
    """Check indexed math queues with varying slot counts and independent EP and core counts."""
    spec = replace(_ep32_spec(tokens), ep_size=ep, num_experts=ep * (home + guests),
                   indexed_home_experts=home, num_cube_cores=cores, reduction_cores=cores * 2,
                   balanced_indexed_push=False, early_replay_quant_experts=min(2, home))
    monkeypatch.setenv("HYPER_MULTICORE_MX_BWD_CUBE_DEPTH", "28")
    monkeypatch.setenv("HYPER_MULTICORE_MX_BWD_EARLY_GUEST_DW", "1")
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_CUBE_DEPTH", "48")
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    fwd = build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings)
    rotated = apply_early_last_guest(fwd, spec)
    tuned = apply_fwd_lookahead(rotated, spec)
    assert tuned.config.schedule_info["mx_fwd_cube_depth"] == 48
    validate_mega_kernel_diagnostic_contract(tuned.graph, tuned.config, tuned.buffer_count)
    bwd = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    bwd = finalize_backward_vector_schedule(fuse_input_replay(bwd, spec), spec)
    out = apply_bwd_cube_opts(bwd, spec)
    assert out.config.schedule_info["mx_bwd_cube_depth"] == 28
    validate_mega_kernel_diagnostic_contract(out.graph, out.config, out.buffer_count)
    cubes, vectors, candidates, fifo = _worker_layout(out.config, cores)
    before, old_vectors, prior_candidates, prior_fifo = _worker_layout(bwd.config, cores)
    assert vectors == old_vectors and candidates == prior_candidates and fifo == prior_fifo
    stages = task_ranges(out.graph)
    dw = set(stages["dw1"]) | set(stages["dw2"])
    for original, queue in zip(before, cubes, strict=True):
        assert sorted(original) == sorted(queue)
        routed = [tid for tid in queue if tid in dw and tid in candidates]
        assert len(routed) == 2 * (home + guests)
        assert [out.config.all_tasks[tid].task_index // cores for tid in routed[:2]] == [home + guests - 1] * 2


def _check_local_runs(queues, local, home, parts, slots):
    """Verify each moved copy follows a remote send of the same slot."""
    for slot in range(home - 1):
        first = local.start + slot * parts
        dst = next(q for q in queues if first in q)
        pos = dst.index(first)
        assert pos >= parts and dst[pos:pos + parts] == list(range(first, first + parts))
        assert dst[pos - parts] not in local and dst[pos - parts] // parts % slots == slot


@pytest.mark.parametrize("peers,cores,home,guests,parts", [(8, 8, 3, 2, 1), (16, 8, 6, 2, 3), (32, 32, 8, 5, 2)])
def test_self_combine_preserves_remote_subsequences(peers, cores, home, guests, parts):
    """Move only complete local copies after remote runs with the same dependencies."""
    rank, slots = peers - 1, home + guests
    spec = SimpleNamespace(ep_size=peers, rank_id=rank, local_experts=slots, indexed_home_experts=home)
    ids = range(peers * slots * parts)
    cfg = SimpleNamespace(all_tasks=[SimpleNamespace(task_index=t, dependent_event=t // parts % slots,
                                                    trigger_event=1) for t in ids])
    queues = [[] for _ in range(2 * cores)]
    for tid in ids:
        peer = tid // (slots * parts)
        queues[2 * ((peer - rank) % cores) + 1].append(tid)
    original = [q.copy() for q in queues]
    local = range(rank * slots * parts, (rank + 1) * slots * parts)
    assert _move_self_combine(cfg, spec, queues, ids, parts)
    assert sorted(t for q in queues for t in q) == list(ids)
    for before, after in zip(original, queues, strict=True):
        assert [t for t in before if t not in local] == [t for t in after if t not in local]
    _check_local_runs(queues, local, home, parts, slots)
    cfg.all_tasks[local.start + parts - 1].trigger_event += 1
    assert not _move_self_combine(cfg, spec, original, ids, parts)


@pytest.mark.parametrize("option", ["EVEN_RESTORE", "SORT_FWD_CUBE", "BWD_EARLY_GUEST_DW"])
def test_indexed_flag_overrides(monkeypatch, option):
    """Placement and queue construction must agree on override values."""
    key = "HYPER_MULTICORE_MX_" + option
    monkeypatch.delenv(key, raising=False)
    assert indexed_flag(option, True)
    monkeypatch.setenv(key, " OFF ")
    assert not indexed_flag(option, True)
    monkeypatch.setenv(key, "1")
    assert indexed_flag(option, False)
    monkeypatch.setenv(key, "invalid")
    with pytest.raises(ValueError, match=key):
        indexed_flag(option, True)


@pytest.mark.parametrize("waves,scope", [(0, "all"), (2, "guest"), (4, "guest"), (8, "guest"), (2, "all")])
def test_communication_workers_never_wait_on_their_own_waves(monkeypatch, waves, scope):
    """A Combine waiting in the kernel must not own a later activation of its slot."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", str(waves))
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_WAVE_SCOPE", scope)
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_SWIGLU_SHARE", "all")
    spec = replace(_ep32_spec(), ep_size=8, num_cube_cores=8, num_experts=8 * 7, indexed_home_experts=4,
                   reduction_cores=16)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = _schedule_forward(build_mxfp8_runtime(spec, forward=True, shared_tilings=tilings), spec)
    cfg = host.config
    stage = task_ranges(host.graph)["swiglu_quant"]
    _, vectors, candidates, _ = _worker_layout(cfg, spec.num_cube_cores)
    aliases = getattr(cfg, "diagnostic_task_aliases", {})
    expected = spec.local_experts if not waves else spec.indexed_home_experts if scope == "guest" else 0
    assert cfg.schedule_info.get("mx_fwd_waves", 0) == waves
    for queue in vectors[1::2]:
        borrowed = [t for t in queue if aliases.get(t, t) in stage]
        assert set(borrowed) <= candidates
        slots = [cfg.all_tasks[t].task_index // (2 * spec.num_cube_cores) for t in borrowed]
        assert sorted(slots) == list(range(expected))
    validate_mega_kernel_diagnostic_contract(host.graph, cfg, host.buffer_count)


def test_mx_transfer_slot_order(tmp_path_factory):
    """Check empty credits, adaptive Dispatch startup and stable Combine ordering."""
    checker = _compile_contract(tmp_path_factory, "mx_slot_order_test.cpp", "contracts/mx_slot_order.h")
    subprocess.run([str(checker)], check=True, timeout=30)


@pytest.mark.parametrize("nodes,near", [
    ((7, 3, 4, 7, 2, 7), {3, 5}),
    ((9, 3, 4, 7, 2, 7), {1, 2, 3}),
    ((), {1, 2, 3}),
])
def test_self_combine_prefers_same_node_puts(nodes, near):
    """Queue local copies behind short on-node PUTs when compatible peers exist."""
    peers, home, slots = 6, 4, 5
    spec = SimpleNamespace(ep_size=peers, rank_id=0, local_experts=slots, indexed_home_experts=home)
    ids = range(peers * slots)
    cfg = SimpleNamespace(all_tasks=[SimpleNamespace(task_index=t, dependent_event=t % slots,
                                                    trigger_event=1) for t in ids])
    queues = [[] for _ in range(2 * peers)]
    for tid in ids:
        queues[2 * (tid // slots) + 1].append(tid)
    assert _move_self_combine(cfg, spec, queues, ids, 1, nodes)
    moved = [i // 2 for i, q in enumerate(queues) for t in q if t < home - 1]
    assert len(moved) == home - 1 and set(moved) == near
    assert sorted(t for q in queues for t in q) == list(ids)


@pytest.mark.parametrize("fp32,shared,moved", [(True, "none", 9), (True, "activation", 11), (False, "none", 6)])
def test_saved_shared_gradient_partitions(fp32, shared, moved):
    """Keep each expert's task set and events unchanged across the EP32 queue permutation."""
    spec = replace(_ep32_spec(), balanced_indexed_push=True, early_replay_quant_experts=8,
                   activation_parameters=SwiGLUParameters(fp32=fp32),
                   recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared=shared),
                   backward_schedule=PhaseScheduleOptions(
                       vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")))
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = fuse_input_replay(host, spec)
    cfg = finalize_backward_vector_schedule(host, spec).config
    assert cfg.schedule_info["vector_tasks_moved"] == moved * 32
    assert bytes(cfg.all_tasks) == bytes(host.config.all_tasks)
    assert bytes(cfg.all_event_num_triggers) == bytes(host.config.all_event_num_triggers)
    before = _worker_layout(host.config, 32)[0]
    after = _worker_layout(cfg, 32)[0]
    assert sorted(sum(before, [])) == sorted(sum(after, []))
    ranges = task_ranges(host.graph)
    for lane, queue in enumerate(after):
        for old, new in zip(before[lane], queue, strict=True):
            if moved == 9 and old in ranges["dx"]:
                assert new == old + 31 - 2 * lane
            elif moved == 9 and old in ranges["dw2"] and (old - ranges["dw2"].start) // 32 % 2 == 0:
                assert new == old + (lane ^ 16) - lane
            else:
                assert new == old


@pytest.mark.parametrize("fp32", [False, True])
def test_split_push_cube_poll_interval(fp32, monkeypatch):
    """Only split Push changes Cube polling, including both serialized guest views."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_QUEUE_POLL_US", "2")
    spec = replace(_ep32_spec(), balanced_indexed_push=True, early_replay_quant_experts=8,
                   activation_parameters=SwiGLUParameters(fp32=fp32),
                   recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared="none"),
                   backward_schedule=PhaseScheduleOptions(
                       vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")))
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    host = finalize_backward_vector_schedule(fuse_input_replay(host, spec), spec)
    host = apply_bwd_cube_opts(host, spec)
    cfg = with_home_queues(host, spec).config
    _, images = cfg.runtime_extension
    size = len(_queue_image(_home_queues(host, spec)))
    views = [[q.poll_interval_us for q in cfg.worker_queues]]
    for image in (images[:size], images[size + (-size % 64):]):
        _, queues = _decode_queue_image(image, cfg)
        views.append([q[-1] for q in queues])
    for polls in views:
        assert polls[:32] == [30 if fp32 else polls[32]] * 32
        assert polls[32:] == [polls[32]] * 64
        assert polls[32] in (2, 10)

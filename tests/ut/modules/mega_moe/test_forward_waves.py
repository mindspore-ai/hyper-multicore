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
"""Unit tests for Wave-3A K-wave forward row pipelining on indexed HotReplica Push."""
from dataclasses import replace
import ctypes

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8.forward_waves import (
    MX_GMM_WAVE_VERSION,
    PAIR_ROLE_MASK,
    WAVE_COMBINE_FLAG,
    encode_mx_gmm_wave_flags,
    encode_wave_combine_extra,
    expand_forward_slot_waves,
    forward_wave_extra_events,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace, _event_counter_bytes, event_workspace_bytes
from hyper_multicore.scheduler.config import EVENT_PAIR_FLAG, TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_DYNAMIC_GROUP, MxGmmDescriptor


def _make_indexed_spec(*, ep=16, home=8, guests=5, cubes=32, tokens=4096):
    local = home + guests
    return MegaMoeSpec(
        ep_size=ep,
        rank_id=0,
        local_num_tokens=tokens,
        hidden_size=3584,
        intermediate_size=1792,
        num_experts=ep * local,
        top_k=8,
        num_cube_cores=cubes,
        dispatch_split=tokens,
        combine_split=tokens,
        receive_capacity=tokens * 4,
        precision="mxfp8",
        architecture=3510,
        dispatch_mode="push",
        ready_depth=4,
        prioritize_routed=True,
        apply_probs_before_fc2=True,
        fuse_token_permute=True,
        fuse_token_unpermute=True,
        transport_engine="udma",
        udma_dual_qp=False,
        pair_peer_puts=False,
        indexed_home_experts=home,
        device_replica_planner=True,
        fuse_route_metadata=True,
        device_route_token_bound=tokens,
        initial_capacity_factor=1.0,
        ep_group=None,
        forward_dispatch_dtype="mxfp8",
        backward_dispatch_dtype="mxfp8",
        partial_weight_grad_dtype="float32",
        fuse_backward_epilogue=True,
    )


def _python_mx_row_wave_slice(rows: int, wave_idx: int, wave_count: int) -> tuple[int, int]:
    """Mirror C++ MxRowWaveSlice exactly."""
    tiles = (rows + 255) // 256
    if wave_count <= 1 or rows // 256 <= ((tiles + wave_count - 1) // wave_count) * (wave_count - 1):
        return (0, rows if wave_idx == 0 else 0)
    unit = wave_count * 256
    step = ((rows + unit - 1) // unit) * 256
    begin = wave_idx * step
    if begin >= rows:
        return (rows, rows)
    end = begin + step
    return (begin, rows if wave_idx + 1 == wave_count or end >= rows else end)


def test_mx_row_wave_slice_partition_and_alignment():
    """Cover the token interval exactly with aligned wave boundaries."""
    for k in (2, 4, 8):
        for rows in (0, 1, 63, 64, 255, 256, 257, 511, 512, 513, 767, 768, 1024, 1500, 4096, 8192, 8193, 17912, 48170):
            slices = [_python_mx_row_wave_slice(rows, w, k) for w in range(k)]
            assert slices[0][0] == 0
            if (k - 1) * ((rows + k * 256 - 1) // (k * 256)) * 256 + 256 > rows:
                assert slices[0] == (0, rows)
                assert all(b == e for b, e in slices[1:])
                continue
            assert slices[-1][1] == rows
            for i in range(k):
                b, e = slices[i]
                assert 0 <= b <= e <= rows
                assert b % 256 == 0 or b == rows
                if i + 1 < k:
                    assert e == slices[i + 1][0]
                    assert e % 256 == 0 or e == rows
    # K=2 matches legacy MxRowWaveCut exactly on full tiles
    for rows in (8193, 10000, 17912, 48170):
        first = ((rows + 511) // 512) * 256
        cut = first if first < rows else rows
        assert _python_mx_row_wave_slice(rows, 0, 2) == (0, cut)
        assert _python_mx_row_wave_slice(rows, 1, 2) == (cut, rows)


def test_wave_flag_encoding():
    """Keep wave counts and event offsets in distinct bit ranges."""
    assert encode_mx_gmm_wave_flags(0, 2) == (1 << 2)
    assert encode_mx_gmm_wave_flags(1, 2) == (2 << 2)
    assert encode_mx_gmm_wave_flags(3, 4) == ((4 << 2) | (4 << 6))
    assert encode_mx_gmm_wave_flags(7, 8) == ((8 << 2) | (8 << 6))
    c = encode_wave_combine_extra(4, 1234)
    assert (c & WAVE_COMBINE_FLAG) != 0
    assert ((c >> 24) & 0xF) == 4
    assert (c & 0xFFFFFF) == 1234


@pytest.mark.parametrize("waves,scope", [(2, "guest"), (4, "guest"), (4, "all")])
def test_expand_forward_slot_waves_graph_and_descriptors(waves, scope):
    """Verify cloned descriptors, worker membership and completion events."""
    spec = _make_indexed_spec(ep=16, home=8, guests=5, cubes=32, tokens=4096)
    base = build_mxfp8_runtime(spec, forward=True, include_shared=False, retain_backward=False)
    expanded = expand_forward_slot_waves(base, spec, waves=waves, scope=scope)
    cfg = expanded.config
    target_slots = [8, 9, 10, 11, 12] if scope == "guest" else list(range(13))
    assert cfg.schedule_info["mx_fwd_waves"] == waves
    assert cfg.schedule_info["mx_fwd_wave_scope"] == scope
    assert cfg.schedule_info["mx_fwd_wave_slots"] == tuple(target_slots)

    sz = ctypes.sizeof(MxGmmDescriptor)
    gmms = [MxGmmDescriptor.from_buffer_copy(expanded.gmm_descriptors, o)
            for o in range(0, len(expanded.gmm_descriptors), sz)]
    ranges = task_ranges(base.graph)
    cubes = spec.num_cube_cores
    swiglu_parts = len(ranges["swiglu_quant"]) // spec.local_experts
    combine_frags = len(ranges["combine"]) // spec.num_experts

    # Check wave tasks and interleaved cube queue ordering for each target slot.
    for s in target_slots:
        down_base = None
        for ctid in ranges["combine"]:
            t = cfg.all_tasks[ctid]
            if (t.task_index // combine_frags) % spec.local_experts == s:
                assert t.extra_value_0 & WAVE_COMBINE_FLAG
                assert ((t.extra_value_0 >> 24) & 0xF) == waves
                ev = t.extra_value_0 & 0xFFFFFF
                assert t.dependent_event == ev
                assert cfg.all_event_num_triggers[ev] == cubes
                down_base = ev if down_base is None else down_base
                assert ev == down_base
        assert down_base is not None
        for w in range(waves):
            assert cfg.all_event_num_triggers[down_base + w] == cubes

    # Every expanded GMM descriptor has version=2 and valid flags.
    wave_gmms = [g for g in gmms if g.version == MX_GMM_WAVE_VERSION]
    assert len(wave_gmms) == len(target_slots) * waves * 2 * cubes
    for g in wave_gmms:
        assert g.flags & MX_GMM_DYNAMIC_GROUP
        wc = (g.flags >> 6) & 0xF
        wi = ((g.flags >> 2) & 0xF) - 1
        assert (wc or 2) == waves
        assert 0 <= wi < waves

    _check_expanded_queues(cfg, cubes, waves, target_slots, swiglu_parts)


def test_expand_forward_slot_waves_clears_pair_role_per_slot():
    """Reset pair roles for each slot split into waves."""
    spec = replace(_make_indexed_spec(ep=16, home=8, guests=5, cubes=32, tokens=4096),
                   udma_dual_qp=True, pair_peer_puts=True)
    base = build_mxfp8_runtime(spec, forward=True, include_shared=False, retain_backward=False)
    expanded = expand_forward_slot_waves(base, spec, waves=4, scope="guest")
    cfg = expanded.config
    ranges = task_ranges(base.graph)
    combine_frags = len(ranges["combine"]) // spec.num_experts
    wave_slots = set(range(8, 13))
    for ctid in ranges["combine"]:
        t = cfg.all_tasks[ctid]
        s = (t.task_index // combine_frags) % spec.local_experts
        if s in wave_slots:
            assert (t.extra_value_1 & PAIR_ROLE_MASK) == 0
            assert t.extra_value_0 & WAVE_COMBINE_FLAG


def _simulate_strict_fifo(cfg, cubes: int, pre_satisfied: set[int]) -> tuple[int, int, str]:
    """Simulate ALL Cube and math Vector queues strictly in FIFO order (ready_depth=0).

    Assumes Dispatch/source/shared inputs are ready (pre_satisfied) and simulates
    every routed Up/SwigluQuant/Down/Combine dependency including Wave Combine's
    internal per-wave Down waits. Returns (done, total, stuck_summary).
    """
    ev_need = {i: cfg.all_event_num_triggers[i] for i in range(cfg.event_capacity)
               if cfg.all_event_num_triggers[i] > 0}
    ev_got: dict[int, int] = {}

    def _ready(ev: int) -> bool:
        if ev == 0xFFFFFFFF or ev in pre_satisfied:
            return True
        if ev & EVENT_PAIR_FLAG:
            pair = cfg.all_events[ev & ~EVENT_PAIR_FLAG]
            return _ready(pair.first_event) and _ready(pair.second_event)
        need = ev_need.get(ev, 0)
        return need == 0 or ev_got.get(ev, 0) >= need

    def _can_start(task):
        if not _ready(task.dependent_event):
            return False
        if task.task_type not in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM):
            return True
        if not task.extra_value_0 & WAVE_COMBINE_FLAG:
            return True
        waves = (task.extra_value_0 >> 24) & 0xF
        base = task.extra_value_0 & 0xFFFFFF
        return all(_ready(base + w) for w in range(1, waves))

    queues: list[tuple[str, list[int]]] = []
    for c in range(cubes):
        q = cfg.worker_queues[c]
        queues.append((f"cube{c}", list(cfg.cube_task_indices[q.begin:q.end:q.stride])))
    for v in range(2 * cubes):
        q = cfg.worker_queues[cubes + v]
        queues.append((f"vec{v}", list(cfg.vector_task_indices[q.begin:q.end:q.stride])))
    cursors = [0] * len(queues)
    total = sum(len(tids) for _, tids in queues)
    done = 0
    while True:
        progressed = False
        for qi, (_, tids) in enumerate(queues):
            while cursors[qi] < len(tids):
                tid = tids[cursors[qi]]
                t = cfg.all_tasks[tid]
                if not _can_start(t):
                    break
                if t.task_type != TaskType.TASK_TERMINATE and t.trigger_event != 0xFFFFFFFF:
                    ev_got[t.trigger_event] = ev_got.get(t.trigger_event, 0) + 1
                cursors[qi] += 1
                done += 1
                progressed = True
        if not progressed:
            break
    stuck = ""
    if done < total:
        stuck = _blocked_workers(cfg, queues, cursors, ev_got, ev_need)
    return done, total, stuck


@pytest.mark.parametrize("ep,home,guests", [(16, 16, 10), (32, 8, 5)])
@pytest.mark.parametrize("waves,scope", [(2, "guest"), (4, "guest"), (4, "all"), (8, "guest"), (8, "all")])
def test_expand_forward_slot_waves_no_fifo_deadlock_and_event_bounds(ep, home, guests, waves, scope, monkeypatch):
    """Ensure a strict FIFO traversal can finish within the event budget."""
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", str(waves))
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_WAVE_SCOPE", scope)
    spec = replace(
        _make_indexed_spec(ep=ep, home=home, guests=guests, cubes=32, tokens=4096),
        shared_intermediate_size=1792,
        udma_dual_qp=True,
        pair_peer_puts=True,
    )
    base = build_mxfp8_runtime(spec, forward=True, include_shared=False, retain_backward=True)
    expanded = expand_forward_slot_waves(base, spec, waves=waves, scope=scope)
    cfg = expanded.config

    # Workspace event counter reservation must cover expanded event_capacity without touching route_bytes.
    ws_events = _event_counter_bytes(spec) // 4
    assert forward_wave_extra_events(spec.local_experts) > 0
    assert cfg.event_capacity <= ws_events, (cfg.event_capacity, ws_events)

    # Pre-satisfy non-routed / external events (dispatch, ready handshake, source quant).
    pre = {0, cfg.ready_event, expanded.source_quant_event}
    for tid in range(cfg.task_num):
        t = cfg.all_tasks[tid]
        if t.task_type == TaskType.TASK_SHMEM_GET_MEM:
            pre.add(t.trigger_event)
        elif t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and t.extra_value_0 & WAVE_COMBINE_FLAG == 0:
            # Dispatch PUTs (dependent on ready/route) are external; Combine PUTs wait for Down.
            if tid in task_ranges(base.graph).get("dispatch", ()):
                pre.add(t.trigger_event)
    # Also pre-satisfy any combine/dispatch peer credit waited by terminate? Combine triggers terminate!
    done, total, stuck = _simulate_strict_fifo(cfg, spec.num_cube_cores, pre)
    assert done == total, f"Deadlock ep={ep} K={waves} scope={scope}: {done}/{total} stuck=[{stuck}]"


@pytest.mark.parametrize("ep,home,guests", [(16, 16, 10), (32, 8, 5)])
@pytest.mark.parametrize("waves,scope", [(2, "guest"), (4, "guest"), (4, "all"), (8, "guest"), (8, "all")])
def test_event_counter_slice_matches_device_check_storage(ep, home, guests, waves, scope, monkeypatch):
    """prepare_event_counters(counter_bytes=runtime.event_capacity * 4) must satisfy CheckStorage exactly."""

    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", str(waves))
    monkeypatch.setenv("HYPER_MULTICORE_MX_FWD_WAVE_SCOPE", scope)
    spec = replace(
        _make_indexed_spec(ep=ep, home=home, guests=guests, cubes=32, tokens=4096),
        shared_intermediate_size=1792,
        udma_dual_qp=True,
        pair_peer_puts=True,
    )
    fwd_base = build_mxfp8_runtime(spec, forward=True, include_shared=False, retain_backward=True)
    fwd_exp = expand_forward_slot_waves(fwd_base, spec, waves=waves, scope=scope)
    bwd = build_mxfp8_runtime(spec, forward=False, include_shared=False, retain_backward=True)

    ws_events = _event_counter_bytes(spec) // 4
    assert fwd_exp.config.event_capacity <= ws_events
    assert bwd.config.event_capacity <= ws_events

    k_line = 16  # 64 B / 4 B
    k_header = 3
    logical_experts = ep * home
    pitch = (logical_experts + k_header + k_line - 1) // k_line * k_line
    lines_per_peer = (logical_experts + k_header + k_line - 1) // k_line + int(ep > 1)
    route_bytes = ep * lines_per_peer * 64
    protocol_bytes = event_workspace_bytes(ep, ws_events)
    ws = MegaMoeWorkspace(
        shared=None,
        forward_event_counters=torch.zeros(protocol_bytes + route_bytes, dtype=torch.uint8),
        backward_event_counters=torch.zeros(protocol_bytes, dtype=torch.uint8),
        event_counter_bytes=ws_events * 4,
        forward_ready_initialized=True,
        backward_ready_initialized=True,
    )
    fwd_view = ws.prepare_event_counters(forward=True, counter_bytes=fwd_exp.config.event_capacity * 4)
    control_words = (3 * ep + 2) * k_line
    expected_fwd_bytes = (fwd_exp.config.event_capacity + control_words + ep * pitch) * 4
    assert fwd_view.numel() == expected_fwd_bytes

    bwd_view = ws.prepare_event_counters(forward=False, counter_bytes=bwd.config.event_capacity * 4)
    expected_bwd_bytes = (bwd.config.event_capacity + (2 * ep + 2) * k_line) * 4
    assert bwd_view.numel() == expected_bwd_bytes


def _check_expanded_queues(cfg, cubes, waves, target_slots, swiglu_parts):
    """Check event bounds and the number of vector partitions in each wave."""
    # Cube queue contains exact interleaved wave tasks and preserves dependencies.
    for lane in range(cubes):
        q = cfg.worker_queues[lane]
        tids = list(cfg.cube_task_indices[q.begin:q.end:q.stride])
        assert len(tids) == len(set(tids))
        for tid in tids:
            t = cfg.all_tasks[tid]
            assert t.trigger_event < cfg.event_capacity
            if t.dependent_event != 0xFFFFFFFF:
                assert t.dependent_event < cfg.event_capacity
    # Vector queue preserves swiglu_quant wave metadata.
    sw_wave_tasks = 0
    for v in range(2 * cubes):
        q = cfg.worker_queues[cubes + v]
        tids = list(cfg.vector_task_indices[q.begin:q.end:q.stride])
        for tid in tids:
            t = cfg.all_tasks[tid]
            wc = (t.extra_value_1 >> 16) & 0xFF
            if wc > 0:
                sw_wave_tasks += 1
                assert wc == waves
                wi = ((t.extra_value_1 >> 8) & 0xFF) - 1
                assert 0 <= wi < waves
    assert sw_wave_tasks == len(target_slots) * waves * swiglu_parts


def _blocked_workers(cfg, queues, cursors, ev_got, ev_need):
    """Describe up to four blocked workers when FIFO simulation stalls."""
    parts = []
    for qi, (name, tids) in enumerate(queues):
        if cursors[qi] < len(tids):
            tid = tids[cursors[qi]]
            t = cfg.all_tasks[tid]
            parts.append(f"{name}:tid={tid},type={int(t.task_type)},dep={t.dependent_event},"
                         f"got={ev_got.get(t.dependent_event, 0)}/{ev_need.get(t.dependent_event, 0)}")
            if len(parts) >= 4:
                break
    stuck = "; ".join(parts)
    return stuck

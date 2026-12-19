# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Test the indexed replica path independently of the size of a particular model."""
import struct
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions
from hyper_multicore.experimental import (
    HotReplicaPlanner, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import _mx_gradient_ready_events, build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.indexed_queues import with_home_queues
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import (
    finalize_backward_vector_schedule, task_ranges,
)
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import _fused_stores, _indexed_records
from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import MXGradientStorage, pack_mx_gradient_return
from hyper_multicore.modules.mega_moe.transport import bind_runtime_transport
from hyper_multicore.modules.mega_moe.module import _check_indexed_scratch
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.runtime import copy_runtime_config, serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import worker_queue_bounds


class _InspectableExperts(MegaMoeExperts):
    """Expose the specification resolved by the public tuning constructor."""

    @property
    def specification(self) -> dict:
        """Return the resource group's final choices, including automatic fusion."""
        return self._resource_group.specification


@pytest.mark.parametrize("fusion", [None, True, False])
@pytest.mark.parametrize("factor,rows,slots", [(None, 5120, 5), (2.0, 8192, 2)])
def test_indexed_replica_keeps_forward_and_backward_fusions(monkeypatch, fusion, factor, rows, slots):
    """Planner selection must not disable indexed transfers or input replay."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    schedule = MegaMoeSchedulerOptions(priority=MegaMoePriorityOptions(routed=True))
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
        device_route_token_bound=2048, expert_placement=HotReplicaPlanner(),
        device_route_receive_factor=factor,
        fuse_route_metadata=fusion, scheduler=schedule)
    with patch('hyper_multicore.modules.mega_moe.module._resolve_ep_size', return_value=8):
        module = _InspectableExperts(
            hidden_size=512, intermediate_size=128, num_experts=48, top_k=2, precision='mxfp8', ep_group=None,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype='float32'),
            tuning_options=tuning, recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True))
    try:
        spec = module.specification
        assert spec['fuse_route_metadata'] == (fusion is not False)
        assert spec['fuse_token_permute'] and spec['fuse_token_unpermute']
        assert spec['fuse_backward_epilogue'] and spec['device_replica_planner']
        assert spec['max_receive_rows'] == rows
        assert spec['replica_slots_per_rank'] == slots
        assert spec['receive_percent'] == (125 if factor is None else 200)
        assert spec['prioritize_routed']
    finally:
        module.close()


@pytest.mark.parametrize("peers,home,slots", [(8, 6, 1), (16, 8, 3), (32, 6, 2), (64, 8, 3)])
def test_indexed_route_private_storage(peers, home, slots):
    """Counts are strided physical rows and must never overwrite the copy map."""
    data, counts, copies = _fused_stores(torch.empty(1), home * peers, peers, slots)
    copies.fill_(-1)
    counts.fill_(9)
    assert counts.shape == (peers, (home + slots) * peers)
    assert counts.stride(0) % 16 == 0
    assert counts.storage_offset() % 16 == 3
    assert copies.data_ptr() == data.data_ptr()
    assert copies.shape == (peers, slots)
    assert (copies == -1).all()


def test_indexed_route_preset_falls_back_outside_scratch_budget(monkeypatch):
    """A preset enabling fusion must not turn a supported large EP into a hard failure."""
    monkeypatch.setenv('HYPER_MULTICORE_SHMEM_DATA_ENGINE', 'mte_udma')
    tuning = MegaMoeTuningOptions(
        dispatch_mode="push", forward_dispatch_dtype="mxfp8", route_mode="bounded_device",
        device_route_token_bound=2048, expert_placement=HotReplicaPlanner())
    with patch('hyper_multicore.modules.mega_moe.module._resolve_ep_size', return_value=128):
        module = _InspectableExperts(
            hidden_size=512, intermediate_size=128, num_experts=1024, top_k=2, precision='mxfp8', ep_group=None,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype='float32'),
            tuning_options=tuning, recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True))
    try:
        assert not module.specification['fuse_route_metadata']
        assert module.specification['device_replica_planner'] and module.specification['fuse_token_permute']
    finally:
        module.close()


def test_indexed_route_scratch_limit():
    """Large planner tables retain device routing outside the fused prologue."""
    spec = {"ep_size": 128, "num_experts": 1024, "replica_slots_per_rank": 4, "fuse_route_metadata": True}
    with pytest.raises(ValueError, match='UB budget'):
        _check_indexed_scratch(spec, True)
    _check_indexed_scratch(spec, None)
    assert not spec['fuse_route_metadata']


@pytest.mark.parametrize("cores", [0, 64])
def test_indexed_route_uses_sorted_records_without_mutating_the_wire(cores):
    """Only the private sort payload clears the replica participation bits."""
    spec = SimpleNamespace(compute_split=None, ep_size=8, rank_id=3, hidden_size=512, max_receive_rows=8192,
                           top_k=2, num_cube_cores=32, max_local_num_tokens=2048, reduction_cores=cores)
    planner = SimpleNamespace(native_inputs=(None, None, 256 * 1024))
    wire = torch.full((8, 67), 42, dtype=torch.int32)
    ids = torch.zeros(256, dtype=torch.int32)
    with patch('hyper_multicore.torch.ops.bounded_indexed_route') as launch:
        launch.return_value = (ids,)
        mapping, records, order = _indexed_records(ids, torch.ones(128, 2), spec, planner, wire)
    assert launch.call_args.kwargs["expert_order"] is bool(cores)
    assert order is (ids if cores else None)
    payload = launch.call_args.args[0]
    assert not payload[:, 2].any()
    assert (wire == 42).all()
    assert mapping.shape == ids.shape and records.numel() == 2 * ids.numel()


@pytest.mark.parametrize("home,topk", [(8, 8), (6, 6)])
@pytest.mark.parametrize("dy", ["bf16", "mxfp8"])
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("slots", [1, 5])
def test_indexed_replica_backward_schedules(home, topk, dy, wave, slots):
    """Resolve every guest TN producer after adding the replay and vector schedules."""
    spec = MegaMoeSpec(
        128, 512, 128, 8 * (home + slots), topk, None, 2048, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=4, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine='udma', udma_dual_qp=False, pair_peer_puts=False, indexed_home_experts=home,
        device_replica_planner=True, fuse_route_metadata=True, device_route_token_bound=128,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype=dy,
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True,
        early_replay_quant_experts=2, backward_schedule=PhaseScheduleOptions(
            vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    if wave:
        spec = replace(spec, early_replay_quant_experts=0, schedule_policy="token_wave", compute_split=256,
                       backward_schedule=None, fuse_route_metadata=False)
    forward = build_mxfp8_runtime(spec, forward=True)
    backward = build_mxfp8_runtime(spec, forward=False)
    if not wave:
        backward = fuse_input_replay(backward, spec)
    backward = finalize_backward_vector_schedule(backward, spec)
    _check_home_queues(backward, spec, wave)
    first = forward.row_plan.route_event
    if wave:
        assert first == 0
    else:
        assert first > 0
        assert all(forward.config.all_event_num_triggers[first + i] == 32 for i in range(7))
    ready = _mx_gradient_ready_events(backward.config, home + slots, 32, indexed=True)
    if not wave:
        _check_weight_join(backward, home + slots, ready)
    for projection in ready:
        assert len(projection) == home + slots
        assert all(backward.config.all_event_num_triggers[event] == 32 for event in projection)


def _check_weight_join(backward, experts, ready):
    """Each dW has its own fence, and its join credit stays behind any deferred X producer."""
    cfg = backward.config
    ranges = task_ranges(backward.graph)
    join = ranges['routed_cube_done']
    weight_credits = join[experts:]
    producers = {cfg.all_tasks[t].dependent_event for t in weight_credits}
    assert len(producers) == len(weight_credits) == 2 * experts
    assert producers == set(ready[0] + ready[1])
    final = cfg.all_tasks[join.start].trigger_event
    assert all(cfg.all_tasks[t].trigger_event == final for t in join)
    assert cfg.all_event_num_triggers[final] == 3 * experts
    visited = set()
    for i in range(cfg.num_workers // 2, len(cfg.worker_queues)):
        begin, end = worker_queue_bounds(cfg, i)
        seen = False
        for tid in cfg.vector_task_indices[begin:end]:
            if tid in weight_credits:
                visited.add(tid)
                seen = True
            elif tid in ranges['restore_input_quant']:
                assert not seen
    assert visited == set(weight_credits)


@pytest.mark.parametrize("queues,dual", [(5, False), (8, True), (16, True), (32, True)])
def test_indexed_replica_qp_partition(queues, dual):
    """The four FP32 readers never use a token queue, including the five-QP case."""
    spec = MegaMoeSpec(128, 512, 128, 48, 2, None, 2048, 8, None, 0, 32,
                       precision='mxfp8', architecture=3510, dispatch_mode='push', transport_engine='udma',
                       fuse_token_permute=True, fuse_token_unpermute=True, forward_dispatch_dtype='mxfp8',
                       device_replica_planner=True)
    with patch('hyper_multicore.modules.mega_moe.transport._runtime_transport', return_value=('udma', queues)), \
            patch('hyper_multicore.modules.mega_moe.transport.require_queue_backend'):
        spec = bind_runtime_transport(spec, dual_qp=None, paired_put=None)
    assert spec.udma_dual_qp is dual and spec.pair_peer_puts is dual
    placement = SimpleNamespace(borrowed_capacity=1, copies=torch.full((8, 1), -1, dtype=torch.int32))
    storage = MXGradientStorage(64, 128, 192, 256, 320, 384, 512)
    blob = pack_mx_gradient_return(placement, 0, 6, (1,) * 7, 1024, storage, 1, queues, indexed=True)
    qps = struct.unpack('<32Q', blob[-256:])
    assert qps == tuple(range(1 + dual, 5 + dual)) * 8
    assert max(qps) < queues


def _check_return_queues(original, active, spec):
    """Only the active local tail may change worker. Every event and descriptor survives."""
    before, after = original.config, active.config
    ranges = task_ranges(original.graph)
    join, restore = ranges['routed_cube_done'], ranges['backward_restore_dx']
    moved = set(join) | set(restore)
    assert bytes(before.all_tasks) == bytes(after.all_tasks)
    assert bytes(before.all_events) == bytes(after.all_events)
    assert bytes(before.all_event_num_triggers) == bytes(after.all_event_num_triggers)
    assert bytes(before.cube_task_indices) == bytes(after.cube_task_indices)
    count = before.task_index_num[1]
    assert sorted(before.vector_task_indices[:count]) == sorted(after.vector_task_indices[:count])
    for lane in range(2 * spec.num_cube_cores):
        worker = spec.num_cube_cores + lane
        left, right = before.worker_queues[worker], after.worker_queues[worker]
        old = before.vector_task_indices[left.begin:left.end]
        new = after.vector_task_indices[right.begin:right.end]
        assert [t for t in old if t not in moved] == [t for t in new if t not in moved]
        if lane in (0, 2, 4, 6) or lane in range(3, 27, 2):
            assert moved.isdisjoint(new)
    ready = _mx_gradient_ready_events(after, spec.local_experts, spec.num_cube_cores, indexed=True)
    _check_weight_join(active, spec.local_experts, ready)


def _check_home_queues(phase, spec, wave):
    """Only the compact view may omit guest slots or lower aggregate event targets."""
    primary = serialize_runtime_config(phase.config)
    runtime = with_home_queues(phase, spec)
    payload = serialize_runtime_config(runtime.config)
    if wave:
        assert payload == primary
        return
    offset, version = struct.unpack_from('<II', payload, 48)
    slots = spec.local_experts - spec.indexed_home_experts
    assert offset == (len(primary) + 63) // 64 * 64
    assert version == (0x4D585101 if slots == 1 else 0x4D585102)
    assert payload[:48] == primary[:48]
    _check_return_queues(phase, runtime, spec)
    cfg = phase.config
    tasks, events = struct.unpack_from('<II', payload, 8)
    view = memoryview(payload)[offset:]
    diagnostic = copy_runtime_config(runtime.config)
    diagnostic.diagnostic_mode = 1
    clone = serialize_runtime_config(diagnostic)
    assert clone[offset:] == view and clone[:20] == payload[:20] and clone[24:offset] == payload[24:offset]
    assert struct.unpack_from('<I', clone, 20)[0] == 1
    assert struct.unpack_from('<I', view, 44)[0] == 64 + 4 * (events + 2 * tasks)
    ranges = task_ranges(phase.graph)
    hit = {cfg.all_tasks[t.start].trigger_event: len(t) // spec.local_experts
           for name, t in ranges.items() if name in ('combine', 'routed_cube_done') and t}
    assert serialize_runtime_config(cfg) == primary
    for keep in range(min(slots, 2)):
        expected = [target - hit.get(i, 0) * (slots - keep) for i, target in enumerate(cfg.all_event_num_triggers)]
        assert list(struct.unpack_from(f'<{events}i', view, 64)) == expected
        _check_home_task_ids(view, ranges, spec, tasks, events, keep)
        layout, table = struct.unpack_from("<II", view, 40)
        end = table + (24 + 4 * (layout - 2)) * 3 * spec.num_cube_cores
        view = view[(end + 63) // 64 * 64:]
    assert not view


def _check_home_task_ids(view, ranges, spec, tasks, events, keep):
    """Check the exact physical slots retained by each serialized view."""
    base = 64 + 4 * (events + 2 * tasks)
    cores = spec.num_cube_cores
    indices = []
    for worker in range(3 * cores):
        begin, end, _, stride = struct.unpack_from('<4I', view, base + 24 * worker)
        assert stride == 1 and begin <= end <= tasks
        address = 64 + 4 * (events + (worker >= cores) * tasks + begin)
        indices.extend(struct.unpack_from(f'<{end - begin}I', view, address))
    assert len(indices) == len(set(indices))
    for name, ids in ranges.items():
        if name == 'backward_restore_dx':
            assert set(ids) <= set(indices)
        elif ids:
            transfer = name in ("dispatch", "restore_input_dispatch", "combine")
            groups = spec.num_experts if transfer else spec.local_experts
            if name == "routed_cube_done":
                groups = len(ids)
            expected = {t for j, t in enumerate(ids) if not spec.indexed_home_experts <=
                        (j // (len(ids) // groups)) % spec.local_experts < spec.local_experts - keep}
            assert set(ids).intersection(indices) == expected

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
"""Input replay coverage, dW1 join, FIFO liveness, and launch ABI contracts."""
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeRecomputeOptions
from hyper_multicore.experimental import (
    CubeScheduleOptions, MegaMoeTuningOptions, PhaseScheduleOptions, VectorScheduleOptions,
)
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import INDEXED_INPUT_REPLAY, RUNTIME_INPUT_COUNT
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, expert_event_layout
from hyper_multicore.modules.mega_moe.route import _compute_route_metadata
from hyper_multicore.modules.mega_moe.workspace import MegaMoeWorkspace, _bound_workspace_allocations
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, EVENT_PAIR_FLAG, ATOMIC_ADD_VALUE_LEN, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import MAX_READY_LOOKAHEAD, SPLIT_QUEUE_LAYOUT, worker_queue_bounds
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import (
    finalize_backward_vector_schedule, task_ranges,
)
from hyper_multicore.modules.mega_moe.transport import TRANSPORT_TASKS


def _transport_order(cfg, tasks):
    """Select the transfer subsequence whose owner and FIFO order must survive."""
    return [tid for tid in tasks if cfg.all_tasks[tid].task_type in TRANSPORT_TASKS]


@pytest.mark.parametrize('ep,local_experts,cores,depth', [
    (2, 16, 4, 1), (3, 5, 8, 4), (8, 8, 32, 16), (32, 8, 32, 8), (64, 6, 32, 8),
])
@pytest.mark.parametrize('mode,dtype', [('pull', 'mxfp8'), ('push', 'mxfp8'), ('push', 'bf16')])
@pytest.mark.parametrize('replay_quant,shared', [(0, False), (2, True)])
def test_vector_sharing_preserves_work_and_events(ep, local_experts, cores, depth, mode, dtype, replay_quant, shared):
    """Move only late partitions and preserve the communication FIFO and task descriptors."""
    spec = MegaMoeSpec(128, 512, 128, ep * local_experts, 2, None, ep * 256, ep, None, 0, cores,
        precision='mxfp8', architecture=3510, dispatch_mode=mode, ready_depth=depth, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine='udma' if cores == 32 else 'mte', udma_dual_qp=cores == 32, pair_peer_puts=cores == 32,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype=dtype,
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True,
        shared_intermediate_size=128 if shared else None,
        shared_stage_endpoints=('down', 'dx') if shared else (None, None),
        early_replay_quant_experts=replay_quant,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared='full' if shared else 'none'))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True) if shared else None
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    before = fuse_input_replay(host, spec)
    serialized = serialize_runtime_config(before.config)
    assert finalize_backward_vector_schedule(before, spec) is before
    selected = replace(spec, backward_schedule=PhaseScheduleOptions(
        vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")))
    after = finalize_backward_vector_schedule(before, selected)
    cfg, old = after.config, before.config
    assert serialize_runtime_config(old) == serialized
    assert bytes(cfg.all_tasks) == bytes(old.all_tasks)
    assert bytes(cfg.all_events) == bytes(old.all_events)
    assert bytes(cfg.all_event_num_triggers) == bytes(old.all_event_num_triggers)
    assert after.quant_descriptors == before.quant_descriptors
    assert after.gmm_descriptors == before.gmm_descriptors
    assert after.buffer_count == before.buffer_count
    assert after.source_quant_event == before.source_quant_event
    gradients = task_ranges(after.graph)['swiglu_grad_quant']
    relocated_by_expert, coverage = Counter(), Counter()
    moved = set()
    math_parts = len(gradients) // local_experts
    stages = task_ranges(after.graph)
    prefix = set(stages["dispatch"]) | set(stages["restore_input_dispatch"])
    experts_to_share = local_experts // 2
    first_expert = local_experts - experts_to_share
    for worker, (a, b) in enumerate(zip(old.worker_queues, cfg.worker_queues)):
        a_ids = old.cube_task_indices if worker < cores else old.vector_task_indices
        b_ids = cfg.cube_task_indices if worker < cores else cfg.vector_task_indices
        left, right = list(a_ids[a.begin:a.end:a.stride]), list(b_ids[b.begin:b.end:b.stride])
        coverage.update(right)
        assert _transport_order(old, left) == _transport_order(cfg, right)
        if worker < cores:
            assert left == right
        else:
            changed = set(left).symmetric_difference(right)
            assert changed.issubset(gradients)
            moved.update(changed)
        if worker >= cores and (worker - cores) % 2:
            split, fifo_begin = worker_queue_bounds(cfg, worker)
            assert list(b_ids[b.begin:split]) == [tid for tid in left if tid in prefix]
            assert b.ready_depth == 1
            deferred = [tid for tid in left if tid in stages['restore_input_quant']]
            assert list(b_ids[split:split + len(deferred)]) == deferred
            borrowed = list(b_ids[split + len(deferred):fifo_begin])
            assert len(borrowed) == experts_to_share
            assert set(borrowed) == set(right) - set(left)
            sibling = old.worker_queues[worker - 1]
            assert set(borrowed).issubset(a_ids[sibling.begin:sibling.end:sibling.stride])
            assert cfg.worker_candidate_depths[worker] == fifo_begin - split
            assert all(tid not in prefix for tid in b_ids[fifo_begin:b.end])
            indices = [cfg.all_tasks[tid].task_index for tid in borrowed]
            assert indices == sorted(indices)
            for index in indices:
                assert index % math_parts >= cores
                relocated_by_expert[index // math_parts] += 1
    assert coverage == Counter(range(cfg.task_num + 1))
    assert len(moved) == experts_to_share * cores
    assert relocated_by_expert == {expert: cores for expert in range(first_expert, local_experts)}
    assert cfg.schedule_info['vector_tasks_moved'] == len(moved)
    validate_mega_kernel_diagnostic_contract(after.graph, cfg, RUNTIME_INPUT_COUNT)
    assert serialize_runtime_config(cfg)
    if mode == 'pull':
        # The single-rank simulator does not model remote Push arrival credits.
        _drain(cfg)


@pytest.mark.parametrize("early", [2, 8])
def test_mx_push_replay_keeps_source_wait_when_sharing_gradients(early):
    """Only the standalone source prelude can supply the nonzero replay dependency."""
    spec = MegaMoeSpec(4096, 3584, 1792, 64, 8, None, 32768, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine='udma', pair_peer_puts=True, udma_dual_qp=True, early_replay_quant_experts=early,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8', input_replay_dtype='mxfp8',
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True),
        backward_schedule=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing='swiglu_grad_quant')))
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    ranges = task_ranges(host.graph)
    event = host.row_plan.replay_ready
    assert event and host.config.all_event_num_triggers[event] == spec.num_cube_cores
    after = finalize_backward_vector_schedule(host, spec)
    assert after.config.schedule_info['vector_tasks_moved'] == 4 * spec.num_cube_cores
    assert bytes(after.config.all_tasks) == bytes(host.config.all_tasks)
    assert bytes(after.config.all_event_num_triggers) == bytes(host.config.all_event_num_triggers)
    assert all(after.config.all_tasks[t].dependent_event == event for t in ranges['restore_input_dispatch'])
    assert all(after.config.all_tasks[t].dependent_event == 0 for t in ranges['dispatch'])
    assert serialize_runtime_config(after.config)
    host.config.all_tasks[ranges['restore_input_dispatch'].start].dependent_event = event + 1
    assert finalize_backward_vector_schedule(host, spec) is host


def test_vector_sharing_leaves_dispatch_with_replay_dependencies_in_place():
    """BF16 Pull input replay cannot overwrite the receive area before QuantDy."""
    spec = MegaMoeSpec(128, 512, 128, 8, 2, None, 1024, 2, None, 0, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8,
        recompute=MegaMoeRecomputeOptions(permute=True), backward_schedule=PhaseScheduleOptions(
            vector=VectorScheduleOptions(comm_aiv_work_sharing='swiglu_grad_quant')))
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    assert finalize_backward_vector_schedule(host, spec) is host
    assert host.config.schedule_info['vector_tasks_moved'] == 0


@pytest.mark.parametrize("local", [1, 108])
def test_vector_sharing_skips_empty_or_oversized_candidate_window(local):
    """One expert has no late group. 108 need 54 gradients plus 212 deferred X tasks."""
    spec = MegaMoeSpec(128, 512, 128, 2 * local, 2, None, 1024, 2, None, 0, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=8,
        apply_probs_before_fc2=True, fuse_token_permute=True, forward_dispatch_dtype='mxfp8',
        backward_dispatch_dtype='bf16', prioritize_routed=True, early_replay_quant_experts=2,
        recompute=MegaMoeRecomputeOptions(permute=True),
        backward_schedule=PhaseScheduleOptions(
            vector=VectorScheduleOptions(comm_aiv_work_sharing='swiglu_grad_quant')))
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    assert finalize_backward_vector_schedule(host, spec) is host
    assert host.config.schedule_info['vector_tasks_moved'] == 0


def _dependencies(cfg, task):
    event = task.dependent_event
    if event == EVENT_INVALID_ID:
        return ()
    if event & EVENT_PAIR_FLAG:
        pair = cfg.all_events[event & ~EVENT_PAIR_FLAG]
        return pair.first_event, pair.second_event
    return (event,)


def _dependencies_ready(cfg, task, counts):
    events = list(_dependencies(cfg, task))
    if task.task_type == TaskType.TASK_MX_WRITE_WEIGHT_GRAD:
        events.extend(range(task.extra_value_0 + 1, task.extra_value_0 + task.extra_value_1))
    return all(event == EVENT_INVALID_ID or counts[event] >= cfg.all_event_num_triggers[event] for event in events)


def _drain(cfg):
    """Conservative FIFO/ready-window simulation; no device execution implied."""
    queues = []
    for worker, queue in enumerate(cfg.worker_queues):
        ids = cfg.cube_task_indices if worker < cfg.num_workers // 2 else cfg.vector_task_indices
        split, fifo_begin = worker_queue_bounds(cfg, worker)
        primary = list(ids[queue.begin:split:queue.stride])
        candidates = list(ids[split:fifo_begin])
        fifo = list(ids[fifo_begin:queue.end])
        candidate_depth = cfg.worker_candidate_depths[worker] if cfg.worker_candidate_depths else 1
        queues.append(((primary, max(1, queue.ready_depth)), (candidates, candidate_depth), (fifo, 1)))
    counts = Counter()
    left = sum(len(pending) for queue in queues for pending, _ in queue)
    while left:
        progress = False
        for queue in queues:
            for pending, window in queue:
                while pending and pending[0] is None:
                    pending.pop(0)
                selected = None
                for tid in pending[:window]:
                    if tid is None:
                        continue
                    if _dependencies_ready(cfg, cfg.all_tasks[tid], counts):
                        selected = tid
                        break
                if selected is None:
                    continue
                pending[pending.index(selected)] = None
                event = cfg.all_tasks[selected].trigger_event
                if event != EVENT_INVALID_ID:
                    counts[event] += 1
                left -= 1
                progress = True
                break
        assert progress, f'{left} tasks cannot become ready'


@pytest.mark.parametrize('forward', [False, True])
@pytest.mark.parametrize('depth', [1, 8])
@pytest.mark.parametrize('order', ['two_expert_pipeline', 'builder_order'])
@pytest.mark.parametrize('role', ['cube', 'vector'])
def test_phase_orders_keep_paired_queues_live(forward, depth, order, role):
    """An inherited role and an independently selected role can both drain."""
    phase = (PhaseScheduleOptions(cube=CubeScheduleOptions(order=order)) if role == 'cube'
             else PhaseScheduleOptions(vector=VectorScheduleOptions(order=order)))
    spec = MegaMoeSpec(256, 512, 128, 8, 2, None, 2048, 2, None, 0, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=depth,
        fuse_backward_epilogue=True, forward_schedule=phase if forward else None,
        backward_schedule=None if forward else phase)
    _drain(build_mxfp8_runtime(spec, forward=forward).config)


@pytest.mark.parametrize('mode,dtype', [('pull', 'bf16'), ('pull', 'mxfp8'), ('push', 'mxfp8')])
@pytest.mark.parametrize('cores,activation', [(4, False), (4, True), (32, True)])
@pytest.mark.parametrize('count', [1, 2, 3, 5])
def test_ep64_early_replay_preserves_work_and_transport(mode, dtype, cores, activation, count):
    """Expose dW1 input earlier without changing math, events or QP ownership."""
    spec = MegaMoeSpec(128, 512, 128, 256, 8, None, 8192, 64, None, 63, cores,
        precision='mxfp8', architecture=3510, dispatch_mode=mode, ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True,
        forward_dispatch_dtype=dtype, backward_dispatch_dtype=dtype,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=activation))
    before = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    selected = replace(spec, early_replay_quant_experts=count)
    after = fuse_input_replay(build_mxfp8_runtime(selected, forward=False), selected)
    old, cfg = before.config, after.config
    assert bytes(cfg.all_tasks) == bytes(old.all_tasks)
    assert bytes(cfg.all_events) == bytes(old.all_events)
    assert bytes(cfg.all_event_num_triggers) == bytes(old.all_event_num_triggers)
    assert after.quant_descriptors == before.quant_descriptors
    ranges = task_ranges(after.graph)
    transport = set().union(*(ranges[name] for name in ('dispatch', 'restore_input_dispatch', 'combine')))
    moved_replay = _moved_replay(cfg, old, cores, mode, ranges)
    for worker, (a, b) in enumerate(zip(old.worker_queues, cfg.worker_queues)):
        a_ids = old.cube_task_indices if worker < cores else old.vector_task_indices
        b_ids = cfg.cube_task_indices if worker < cores else cfg.vector_task_indices
        left, right = list(a_ids[a.begin:a.end:a.stride]), list(b_ids[b.begin:b.end:b.stride])
        if mode == 'pull':
            assert Counter(left) == Counter(right)
        else:
            assert set(left).symmetric_difference(right).issubset(ranges['restore_input_quant'])
        assert [tid for tid in left if tid in transport] == [tid for tid in right if tid in transport]
        if worker < cores:
            assert left == right
            continue
        if (worker - cores) % 2:
            if mode == 'pull':
                assert left == right
            else:
                split, fifo = worker_queue_bounds(cfg, worker)
                expected = moved_replay[worker]
                assert list(b_ids[split:fifo]) == expected
                assert cfg.worker_candidate_depths[worker] == max(1, min(MAX_READY_LOOKAHEAD, len(expected)))
            continue
        _check_replay_order(cfg, worker, right, spec, cores, ranges, count, mode, moved_replay)
    if mode == 'pull':
        # The single-rank simulator does not model remote Push arrival credits.
        _drain(cfg)


def test_push_mxfp8_replay_ready_enables_combine_gaps_and_sharing():
    """MXFP8 input replay keeps replay_ready while sharing deferred X quant and gradients."""
    cores = 32
    spec = MegaMoeSpec(
        4096, 3584, 1792, 32 * 13, 8, None, 40960, 32, None, 0, cores,
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=True, indexed_home_experts=8,
        device_replica_planner=True, fuse_route_metadata=True, device_route_token_bound=4096,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8', input_replay_dtype='mxfp8',
        partial_weight_grad_dtype='float32', fuse_backward_epilogue=True,
        early_replay_quant_experts=2, backward_schedule=PhaseScheduleOptions(
            vector=VectorScheduleOptions(comm_aiv_work_sharing='swiglu_grad_quant')),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    host = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    after = finalize_backward_vector_schedule(host, spec)
    cfg, ranges = after.config, task_ranges(after.graph)
    assert host.row_plan.replay_ready > 0
    assert all(cfg.all_tasks[tid].dependent_event == host.row_plan.replay_ready
               for tid in ranges['restore_input_dispatch'])
    assert cfg.schedule_info['vector_tasks_moved'] == (spec.local_experts // 2) * cores
    replay_quant = ranges['restore_input_quant']
    gradients = ranges['swiglu_grad_quant']
    for worker in range(cores + 1, cfg.num_workers, 2):
        split, fifo = worker_queue_bounds(cfg, worker)
        cand = list(cfg.vector_task_indices[split:fifo])
        deferred = [tid for tid in cand if tid in replay_quant]
        borrowed = [tid for tid in cand if tid in gradients]
        assert len(deferred) == 2 * (spec.local_experts - spec.early_replay_quant_experts)
        assert len(borrowed) == spec.local_experts // 2
        assert cand == deferred + borrowed
        assert cfg.worker_candidate_depths[worker] == len(cand)
        assert any(tid in ranges['combine'] for tid in cfg.vector_task_indices[fifo:cfg.worker_queues[worker].end])


@pytest.mark.parametrize('ep,blocked', [(8, False), (32, False), (8, True)])
def test_bf16_push_replay_preserves_dispatch_priority(ep, blocked):
    """Check BF16 push replay preserves dispatch priority."""
    cores = 32
    spec = MegaMoeSpec(4096, 3584, 1792, ep * 8, 8, None, 32768, ep, None, 0, cores,
        precision='mxfp8', architecture=3510, dispatch_mode='push', ready_depth=8, prioritize_routed=True,
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=True, fuse_token_permute=True,
        forward_dispatch_dtype='mxfp8', early_replay_quant_experts=1,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    backward = build_mxfp8_runtime(spec, forward=False)
    blocked_worker = None
    if blocked:
        dispatch = task_ranges(backward.graph)['dispatch']
        for worker, queue in enumerate(backward.config.worker_queues):
            if worker >= cores and (worker - cores) % 2:
                ids = backward.config.vector_task_indices[queue.begin:queue.end:queue.stride]
                first = next((tid for tid in ids if tid in dispatch), None)
                if first is not None:
                    backward.config.all_tasks[first].dependent_event = backward.config.ready_event
                    blocked_worker = worker
                    break
        assert blocked_worker is not None

    before = fuse_input_replay(backward, replace(spec, early_replay_quant_experts=0)).config
    merged = fuse_input_replay(backward, spec)
    cfg, ranges = merged.config, task_ranges(merged.graph)
    assert bytes(cfg.all_tasks) == bytes(before.all_tasks)
    assert bytes(cfg.all_events) == bytes(before.all_events)
    assert bytes(cfg.all_event_num_triggers) == bytes(before.all_event_num_triggers)
    replay = ranges['restore_input_quant']
    for worker in range(cores + 1, cfg.num_workers, 2):
        queue, old = cfg.worker_queues[worker], before.worker_queues[worker]
        split, fifo = worker_queue_bounds(cfg, worker)
        primary = list(cfg.vector_task_indices[queue.begin:split])
        assert primary == list(before.vector_task_indices[old.begin:old.end:old.stride])
        assert queue.ready_depth == 0
        candidates = list(cfg.vector_task_indices[split:fifo])
        if worker == blocked_worker:
            assert not candidates
        else:
            assert len(candidates) == 2 * (spec.local_experts - 1)
            assert all(tid in replay and cfg.all_tasks[tid].task_index >= 2 * cores for tid in candidates)
            for tid in primary:
                if tid in ranges['dispatch'] or tid in ranges['restore_input_dispatch']:
                    assert cfg.all_tasks[tid].dependent_event == 0
            assert cfg.all_event_num_triggers[0] == 0


@pytest.mark.parametrize('mode', ['pull', 'push'])
def test_mxfp8_dy_dispatch_keeps_replay_and_da_independent(mode):
    """Check MXFP8 dy dispatch keeps replay and da independent."""
    spec = MegaMoeSpec(256, 512, 128, 32, 2, None, 1024, 8, None, 7, 4,
        precision='mxfp8', architecture=3510, dispatch_mode=mode, ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, forward_dispatch_dtype='mxfp8',
        backward_dispatch_dtype='mxfp8', recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    runtime = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    cfg, ranges = runtime.config, task_ranges(runtime.graph)
    stages = {stage: cfg.all_tasks[ranges[stage].start] for stage in (
        'da', 'quant_dy', 'dw2', 'restore_activation', 'restore_input_dispatch',
    )}
    da, quant_dy = stages['da'], stages['quant_dy']
    assert _dependencies(cfg, da) == _dependencies(cfg, quant_dy)
    assert (quant_dy.inputs[0].input_position, quant_dy.inputs[1].input_position) == (20, 21)
    effects = runtime.graph.get_op('dispatch').tensor_effects
    scale, = [effect for effect in effects if effect.operand.param_position == 21]
    assert scale.operand.shape == [spec.receive_capacity, spec.hidden_size // 64, 2]
    assert (scale.writes if mode == 'pull' else scale.remote_writes) == ('received_scale',)
    assert set(_dependencies(cfg, stages['dw2'])) == {
        quant_dy.trigger_event, stages['restore_activation'].trigger_event,
    }
    assert quant_dy.trigger_event not in _dependencies(cfg, stages['restore_input_dispatch'])
    source_ready = runtime.source_quant_event
    assert cfg.all_event_num_triggers[source_ready] == spec.num_cube_cores - int(mode == 'push')
    assert all(task.trigger_event != source_ready for task in cfg.all_tasks[:cfg.task_num])
    if mode == 'pull':
        _drain(cfg)


@pytest.mark.parametrize('mode,wave,dy,full', [
    ('push', False, 'mxfp8', True), ('pull', False, 'bf16', False),
    ('pull', True, 'mxfp8', True), ('push', True, 'bf16', False),
    ('push', False, 'mxfp8', False), ('pull', False, 'mxfp8', True),
])
def test_mx_replay_restores_columns_only_and_keeps_dy_independent(mode, wave, dy, full):
    """Check that replay supplies X columns without serializing dY Dispatch."""
    spec = MegaMoeSpec(256, 512, 128, 256, 8, None, 2048, 64, None, 63, 32,
        precision='mxfp8', architecture=3510, dispatch_mode=mode, ready_depth=8, prioritize_routed=True,
        transport_engine='udma', apply_probs_before_fc2=True, fuse_token_permute=True,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype=dy, input_replay_dtype='mxfp8',
        shared_intermediate_size=128 if full else None, fuse_backward_epilogue=True,
        schedule_policy='token_wave' if wave else 'two_expert_pipeline', compute_split=256 if wave else None,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True, shared="full" if full else "none"))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True) if full else None
    runtime = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    if not wave:
        runtime = fuse_input_replay(runtime, spec)
    cfg, plan = runtime.config, runtime.row_plan
    ranges = task_ranges(runtime.graph)
    transfer = cfg.all_tasks[ranges['restore_input_dispatch'].start]
    quant = cfg.all_tasks[ranges['restore_input_quant'].start]
    assert transfer.extra_value_0 == INDEXED_INPUT_REPLAY
    assert transfer.outputs[0].input_position == plan.replay_slot
    assert [t.input_position for t in quant.inputs[:quant.num_inputs]] == [
        plan.replay_slot, plan.replay_slot + 2, 19, 32]
    assert [t.input_position for t in quant.outputs[:quant.num_outputs]] == [17, 30]
    assert bool(plan.replay_ready) == (mode == 'pull' or not full)
    if plan.replay_ready:
        assert cfg.all_event_num_triggers[plan.replay_ready] == spec.num_cube_cores
        assert plan.replay_ready not in _dependencies(cfg, cfg.all_tasks[ranges['dispatch'].start])
        if mode == 'push' and not wave:
            assert transfer.dependent_event == plan.replay_ready
    validate_mega_kernel_diagnostic_contract(runtime.graph, cfg, RUNTIME_INPUT_COUNT)
    assert serialize_runtime_config(cfg)


@pytest.mark.parametrize('top_k', [1, 2, 8, 64])
def test_pull_keeps_both_packed_scales_live_inside_existing_source(top_k):
    """Check that packed X and dY scales occupy disjoint ranges of the Pull source."""
    spec = MegaMoeSpec(128, 512, 128, 64, top_k, None, 8192, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', fuse_token_permute=True,
        forward_dispatch_dtype='mxfp8', backward_dispatch_dtype='mxfp8', input_replay_dtype='mxfp8',
        recompute=MegaMoeRecomputeOptions(permute=True))
    allocation = dict(_bound_workspace_allocations(spec, torch.bfloat16, 8192))['source_buffer']
    source = torch.zeros(allocation.shape, dtype=torch.bfloat16)
    workspace = MegaMoeWorkspace(shared=False, source_buffer=source)
    x, dy = workspace.replay_scales(spec)
    assert x.numel() == dy.numel() == spec.routed_slots * spec.hidden_size // 32
    x.fill_(1)
    dy.fill_(2)
    assert x.eq(1).all()
    assert not source.view(torch.uint8).flatten()[:128 * 512 * 97 // 32].any()


@pytest.mark.parametrize('depth,prioritize_routed', [(0, False), (8, False), (8, True)])
@pytest.mark.parametrize('ep,rank,activation,weighted,shared', [
    (ep, rank, activation, weighted, shared)
    for ep, rank in ((1, 0), (2, 0), (8, 7), (64, 63))
    for activation, weighted, shared in product((False, True), repeat=3)
])
def test_join_preserves_dx_priority_and_replay_read_completion(ep, rank, activation, weighted, shared, depth,
                                                              prioritize_routed):
    """Check join preserves dx priority and replay read completion."""
    spec = MegaMoeSpec(128, 512, 128, ep * 4, 2, None, ep * 256, ep, None, rank, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=depth,
        prioritize_routed=prioritize_routed,
        apply_probs_before_fc2=weighted, shared_intermediate_size=128 if shared else None,
        shared_stage_endpoints=('down', 'dx') if shared else (None, None),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=activation))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True) if shared else None
    baseline = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(baseline, spec)
    cfg = merged.config
    ranges, old_ranges = task_ranges(merged.graph), task_ranges(baseline.graph)
    validate_mega_kernel_diagnostic_contract(merged.graph, cfg, RUNTIME_INPUT_COUNT)
    assert serialize_runtime_config(cfg)
    assert merged.buffer_count == baseline.buffer_count <= 64
    assert cfg.event_capacity == baseline.config.event_capacity
    _, shared_start = expert_event_layout(spec.num_experts, ep, 'mxfp8', spec.shared_intermediate_size)
    for stage in ('dw2', 'da', 'swiglu_grad_quant') + (() if prioritize_routed else ('combine',)):
        for tid, old in zip(ranges[stage], old_ranges[stage]):
            assert bytes(cfg.all_tasks[tid]) == bytes(baseline.config.all_tasks[old])
    for expert in range(spec.local_experts):
        dx = cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores]
        grad = cfg.all_tasks[ranges['swiglu_grad_quant'].start + expert * 2 * spec.num_cube_cores]
        if prioritize_routed and activation:
            da = cfg.all_tasks[ranges['da'].start + expert * spec.num_cube_cores]
            dw2 = cfg.all_tasks[ranges['dw2'].start + expert * spec.num_cube_cores]
            quant_dy, restored = (cfg.all_tasks[ranges[stage].start + expert * 2 * spec.num_cube_cores]
                                  for stage in ('quant_dy', 'restore_activation'))
            assert _dependencies(cfg, da) == (quant_dy.trigger_event,)
            assert set(_dependencies(cfg, dw2)) == {quant_dy.trigger_event, restored.trigger_event}
            assert _dependencies(cfg, grad) == ((da.trigger_event, restored.trigger_event)
                                                if weighted else (da.trigger_event,))
        assert dx.dependent_event == grad.trigger_event
        assert cfg.all_event_num_triggers[dx.trigger_event] == (1 if prioritize_routed else 3) * spec.num_cube_cores
        assert cfg.all_event_num_triggers[dx.dependent_event] == 2 * spec.num_cube_cores
        for worker in range(2 * spec.num_cube_cores):
            task = cfg.all_tasks[ranges['restore_input_quant'].start + expert * 2 * spec.num_cube_cores + worker]
            if prioritize_routed:
                dw1 = cfg.all_tasks[ranges['dw1'].start + expert * spec.num_cube_cores]
                assert _dependencies(cfg, dw1) == (grad.trigger_event, task.trigger_event)
            else:
                assert task.trigger_event == dx.trigger_event
    # Combine waits only for dX and replay readers, never for the deferred dW1.
    combine_pieces = len(ranges['combine']) // spec.num_experts
    for tid in ranges['combine']:
        task = cfg.all_tasks[tid]
        expert = (task.task_index // combine_pieces) % spec.local_experts
        dx = cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores]
        assert task.outputs[0].input_position == 13
        if prioritize_routed:
            restore = cfg.all_tasks[ranges['restore_input_quant'].start + expert * 2 * spec.num_cube_cores]
            assert _dependencies(cfg, task) == (dx.trigger_event, restore.dependent_event)
        else:
            assert task.dependent_event == dx.trigger_event
    join_name = 'routed_cube_done' if prioritize_routed else 'routed_dx_done'
    join_tasks = [cfg.all_tasks[tid] for tid in ranges[join_name]]
    assert [task.dependent_event for task in join_tasks] == [
        cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores].trigger_event
        for expert in range(spec.local_experts)]
    weights = set(ranges['dw1']).union(ranges['dw2'])
    if prioritize_routed:
        assert all(cfg.all_tasks[tid].trigger_event == join_tasks[0].trigger_event for tid in weights)
        for lane, queue in enumerate(cfg.worker_queues[:spec.num_cube_cores]):
            split = cfg.worker_queue_splits[lane]
            assert weights.isdisjoint(cfg.cube_task_indices[queue.begin:split])
            assert len(weights.intersection(cfg.cube_task_indices[split:queue.end])) == 2 * spec.local_experts
        restore_quant = set(ranges['restore_input_quant'])
        for worker in range(spec.num_cube_cores, len(cfg.worker_queues), 2):
            queue = cfg.worker_queues[worker]
            split = cfg.worker_queue_splits[worker]
            assert restore_quant.isdisjoint(cfg.vector_task_indices[queue.begin:split])
            assert len(restore_quant.intersection(cfg.vector_task_indices[split:queue.end])) == 2 * spec.local_experts
    else:
        assert all(cfg.all_tasks[tid].dependent_event == join_tasks[0].trigger_event for tid in weights)
    transport_stages = ('dispatch', 'restore_input_dispatch', 'combine')
    for worker in range(spec.num_cube_cores + 1, len(cfg.worker_queues), 2):
        queue = cfg.worker_queues[worker]
        if cfg.queue_layout >= SPLIT_QUEUE_LAYOUT:
            assert cfg.worker_queue_splits[worker] == queue.end
        order = [stage for tid in cfg.vector_task_indices[queue.begin:queue.end:queue.stride]
                 for stage, name in enumerate(transport_stages) if tid in ranges[name]]
        assert order == sorted(order)
    for tid in ranges['restore_input_dispatch']:
        task = cfg.all_tasks[tid]
        assert task.task_type == TaskType.TASK_SHMEM_GET_MEM
        assert task.inputs[1].input_position == 13
        assert task.outputs[0].input_position == 0
        expert = (task.task_index // (len(ranges['restore_input_dispatch']) // spec.num_experts)) % spec.local_experts
        dy_done = cfg.all_tasks[ranges['quant_dy'].start + expert * 2 * spec.num_cube_cores].trigger_event
        assert task.dependent_event == dy_done
        assert task.trigger_event > cfg.completion_event + ATOMIC_ADD_VALUE_LEN - 1
        assert task.trigger_event + ATOMIC_ADD_VALUE_LEN <= (shared_start if shared else cfg.event_capacity)
    for queue in cfg.worker_queues[spec.num_cube_cores:]:
        ids = list(cfg.vector_task_indices[queue.begin:queue.end:queue.stride])
        for expert in range(spec.local_experts):
            gradients = [i for i, tid in enumerate(ids) if tid in ranges['swiglu_grad_quant']
                         and cfg.all_tasks[tid].task_index // (2 * spec.num_cube_cores) == expert]
            restore = [i for i, tid in enumerate(ids) if tid in ranges['restore_input_quant']
                       and cfg.all_tasks[tid].task_index // (2 * spec.num_cube_cores) == expert]
            if restore:
                assert gradients and max(gradients) < min(restore)
    _drain(cfg)


@pytest.mark.parametrize("shared,fp32", product((False, True), repeat=2))
@pytest.mark.parametrize("prioritize_routed", [False, True])
def test_input_replay_and_epilogue_follow_shared_buffer_lifetime(shared, fp32, prioritize_routed):
    """Preserve replay reads, Combine writes, and the local token-gradient read."""
    recompute = MegaMoeRecomputeOptions(permute=True, activation=True, shared="full" if shared else "none")
    layer = MegaMoeExperts(
        hidden_size=512, intermediate_size=128, num_experts=32, top_k=2, precision="mxfp8",
        shared_intermediate_size=128 if shared else None, recompute_options=recompute,
        tuning_options=MegaMoeTuningOptions(dispatch_mode="pull"),
    )
    layer.close()
    spec = MegaMoeSpec(128, 512, 128, 32, 2, None, 2048, 8, None, 7, 32,
                       precision="mxfp8", architecture=3510, dispatch_mode="pull",
        ready_depth=8 if prioritize_routed else 1,
                       prioritize_routed=prioritize_routed, apply_probs_before_fc2=True,
        shared_intermediate_size=128 if shared else None,
                       shared_stage_endpoints=("down", "dx") if shared else (None, None),
                       partial_weight_grad_dtype="float32" if fp32 else None,
                       recompute=recompute, fuse_backward_epilogue=True, fuse_token_permute=True)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True) if shared else None
    main_graph = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(main_graph, spec)
    cfg, ranges = merged.config, task_ranges(merged.graph)
    validate_mega_kernel_diagnostic_contract(merged.graph, cfg, RUNTIME_INPUT_COUNT)
    assert merged.buffer_count == main_graph.buffer_count
    assert serialize_runtime_config(cfg)
    combine = cfg.all_tasks[ranges["combine"].start]
    replay = cfg.all_tasks[ranges["restore_input_dispatch"].start]
    # The ordinary launch still reads the aliased source on the same graph.
    assert replay.inputs[1].input_position == combine.outputs[0].input_position
    assert all(cfg.all_tasks[tid].extra_value_0 == INDEXED_INPUT_REPLAY for tid in ranges["restore_input_dispatch"])
    assert all(cfg.all_tasks[tid].extra_value_0 == 0 for tid in ranges["dispatch"])
    for tid in ranges["backward_restore_dx"]:
        task = cfg.all_tasks[tid]
        assert task.inputs[0].input_position == combine.outputs[0].input_position
        assert combine.trigger_event in _dependencies(cfg, task)
    _drain(cfg)


@pytest.mark.parametrize("tokens,top_k,expected_rows", [(4096, 8, 8192), (4096, 1, 8192), (49152, 1, 98304)])
def test_indexed_source_capacity_is_independent_of_input_recomputation(tokens, top_k, expected_rows):
    spec = MegaMoeSpec(tokens, 7168, 2560, 64, top_k, None, 262144, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='pull',
        recompute=MegaMoeRecomputeOptions(permute=True), fuse_token_permute=True)
    before = dict(_bound_workspace_allocations(
        replace(spec, recompute=MegaMoeRecomputeOptions()), torch.bfloat16, 32768))
    after = dict(_bound_workspace_allocations(spec, torch.bfloat16, 32768))
    assert after == before
    assert after["source_buffer"].shape == (expected_rows, 7168)


@pytest.mark.parametrize('ep,split', [(2, 32), (8, 64), (64, 128)])
def test_receive_reuse_with_multiple_transport_pieces_does_not_deadlock(ep, split):
    """Check receive reuse with multiple transport pieces does not deadlock."""
    spec = MegaMoeSpec(256, 512, 128, ep * 4, 2, None, ep * 512, ep, None, ep - 1, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8, prioritize_routed=True,
        dispatch_split=split, apply_probs_before_fc2=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    original = build_mxfp8_runtime(spec, forward=False)
    merged = fuse_input_replay(original, spec)
    cfg, ranges = merged.config, task_ranges(merged.graph)
    for queue in cfg.worker_queues[spec.num_cube_cores:]:
        ids = list(cfg.vector_task_indices[queue.begin:queue.end:queue.stride])
        main = [i for i, tid in enumerate(ids) if tid in ranges['dispatch']]
        replay = [i for i, tid in enumerate(ids) if tid in ranges['restore_input_dispatch']]
        if replay:
            assert main and max(main) < min(replay)
    _drain(cfg)


@pytest.mark.parametrize('endpoint,vector_stages,cube_fifo_stages,producers', [
    ('da', ('shared_quant_dy',), ('shared_da', 'shared_dw2'), ()),
    ('dx', (), ('shared_dw2', 'shared_dw1'), ('shared_da', 'shared_dx')),
])
@pytest.mark.parametrize('replay_quant', [0, 1, 3])
def test_replay_and_shared_producers_preserve_worker_candidate_order(endpoint, vector_stages, cube_fifo_stages,
                                                                    producers, replay_quant):
    """Check replay and shared producers preserve worker candidate order."""
    spec = MegaMoeSpec(128, 512, 128, 2, 2, None, 512, 1, None, 0, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8, prioritize_routed=True,
        shared_intermediate_size=128, shared_stage_endpoints=(None, endpoint), fuse_backward_epilogue=True,
        partial_weight_grad_dtype='float32', fuse_token_permute=True,
        early_replay_quant_experts=replay_quant,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True)
    original = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(original, spec)
    cfg, ranges = merged.config, task_ranges(merged.graph)
    assert all(cfg.all_tasks[tid].extra_value_0 == INDEXED_INPUT_REPLAY for tid in ranges['restore_input_dispatch'])
    worker = spec.num_cube_cores
    split, fifo_begin = worker_queue_bounds(cfg, worker)
    replay = cfg.vector_task_indices[split:fifo_begin]
    shared = cfg.vector_task_indices[fifo_begin:cfg.worker_queues[worker].end]
    if endpoint == 'dx':
        # Critical shared vector stages lead primary so they never starve behind routed work.
        v_q = cfg.worker_queues[worker]
        v_primary = list(cfg.vector_task_indices[v_q.begin:split])
        assert v_primary[0] in ranges['shared_quant_dy']
        assert v_primary[1] in ranges['shared_swiglu_grad_quant']
        assert not shared
    else:
        assert cfg.worker_candidate_depths[worker] == 1
    assert len(replay) == 2 * (max(0, spec.local_experts - replay_quant))
    assert all(tid in ranges['restore_input_quant'] for tid in replay)
    if endpoint != 'dx':
        for tid, stage in zip(shared, vector_stages, strict=True):
            assert tid in ranges[stage]
    cube_primary = _check_replay_cube(cfg, ranges, spec, endpoint, producers, cube_fifo_stages)
    # Decoupled shared dA and dX lead Cube primary ahead of routed work;
    # shared dW2 and dW1 sit in candidates ahead of routed weights (never FIFO).
    if endpoint == 'dx':
        assert all(tid in ranges[stage] for tid, stage in zip(cube_primary[:2], producers, strict=True))
        assert cfg.all_tasks[cube_primary[0]].dependent_event == cfg.all_tasks[v_primary[0]].trigger_event
        assert cfg.all_tasks[cube_primary[1]].dependent_event == cfg.all_tasks[v_primary[1]].trigger_event
        restore = cfg.all_tasks[ranges['backward_restore_dx'].start]
        assert cfg.all_tasks[cube_primary[1]].trigger_event in _dependencies(cfg, restore)
    _drain(cfg)


@pytest.mark.parametrize('experts,early', [(129, 0), (130, 130)])
def test_weight_candidates_beyond_window_can_be_scheduled(experts, early):
    """Check weight candidates beyond window can be scheduled."""
    spec = MegaMoeSpec(128, 512, 128, experts, 2, None, experts * 128, 1, None, 0, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8, prioritize_routed=True,
        early_replay_quant_experts=early, recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    merged = fuse_input_replay(build_mxfp8_runtime(spec, forward=False), spec)
    cfg = merged.config
    if early:
        assert cfg.worker_queues[spec.num_cube_cores].ready_depth == MAX_READY_LOOKAHEAD
    for worker, queue in enumerate(cfg.worker_queues[:spec.num_cube_cores]):
        split = cfg.worker_queue_splits[worker]
        assert queue.end - split == 2 * experts
        assert cfg.worker_candidate_depths[worker] == MAX_READY_LOOKAHEAD
        last = cfg.cube_task_indices[queue.end - 1]
        assert last in task_ranges(merged.graph)['dw1'] or last in task_ranges(merged.graph)['dw2']
    _drain(cfg)


@pytest.mark.parametrize('ep,rank', [(8, i) for i in range(8)] + [(64, 0), (64, 63)])
def test_target_eight_local_expert_queues_complete(ep, rank):
    """Check target eight local expert queues complete."""
    spec = MegaMoeSpec(4096, 7168, 2560, ep * 8, 8, None, ep * 32768, ep, None, rank, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8, prioritize_routed=True,
        dispatch_split=4096, combine_split=4096, apply_probs_before_fc2=True,
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=True,
        route_mode="bounded_device",
        shared_intermediate_size=2560, shared_stage_endpoints=('down', 'dx'),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True)
    original = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(original, spec)
    validate_mega_kernel_diagnostic_contract(merged.graph, merged.config, RUNTIME_INPUT_COUNT)
    _drain(merged.config)


@pytest.mark.parametrize('ep', [2, 8, 64])
def test_replay_reader_and_combine_writer_own_the_same_disjoint_source_regions(ep):
    """Check replay reader and combine writer own the same disjoint source regions."""
    generator = torch.Generator().manual_seed(61203)
    counts = torch.randint(0, 19, (ep, ep * 8), generator=generator, dtype=torch.int32)
    counts[:, ::5] = 0
    intervals = [[] for _ in range(ep)]
    for owner in range(ep):
        spec = MegaMoeSpec(4096, 7168, 2560, ep * 8, 8, None, ep * 32768, ep, None, owner, 32,
                          precision='mxfp8', architecture=3510, dispatch_mode='pull')
        route = _compute_route_metadata(counts[owner], counts, None, spec, ep * 32768)
        assert torch.equal(route.dispatch_src_off, route.combine_target_off)
        assert torch.equal(route.dispatch_size, route.combine_size)
        assert torch.equal(route.dispatch_target_off, route.combine_src_off)
        for source in range(ep):
            for local_expert in range(8):
                index = source * 8 + local_expert
                begin, size = int(route.dispatch_src_off[index]), int(route.dispatch_size[index])
                if size:
                    intervals[source].append((begin, begin + size, owner, local_expert))
    for source, spans in enumerate(intervals):
        cursor = 0
        for begin, end, _, _ in sorted(spans):
            assert begin == cursor, 'A source row has multiple readers/writers or a missing owner'
            cursor = end
        assert cursor == int(counts[source].sum())


@pytest.mark.parametrize("ep", [2, 8, 64])
def test_push_replay_uses_its_own_receive_storage_and_remote_credits(ep):
    """Check push replay uses its own receive storage and remote credits."""
    spec = MegaMoeSpec(384, 512, 128, ep * 4, 2, 1.0, 768, ep, None, ep - 1, 4,
        precision="mxfp8", architecture=3510, dispatch_mode="push", ready_depth=8,
        transport_engine="udma", udma_dual_qp=True, pair_peer_puts=True,
        prioritize_routed=True, apply_probs_before_fc2=True, fuse_token_permute=True,
        forward_dispatch_dtype="mxfp8", fuse_backward_epilogue=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    main = build_mxfp8_runtime(spec, forward=False)
    merged = fuse_input_replay(main, spec)
    cfg, ranges = merged.config, task_ranges(merged.graph)
    validate_mega_kernel_diagnostic_contract(merged.graph, cfg, RUNTIME_INPUT_COUNT)
    replay = [cfg.all_tasks[tid] for tid in ranges["restore_input_dispatch"]]
    assert all(task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL for task in replay)
    assert all(task.outputs[0].input_position == main.buffer_count for task in replay)
    assert all(task.inputs[1].input_position == main.buffer_count + 1 for task in replay)
    assert all(task.dependent_event == 0 and task.extra_value_0 == INDEXED_INPUT_REPLAY for task in replay)
    for event, count in Counter(task.trigger_event for task in replay).items():
        assert count * ep == cfg.all_event_num_triggers[event]
    assert all(cfg.all_tasks[tid].inputs[0].input_position == main.buffer_count
               for tid in ranges["restore_input_quant"])
    buffers = dict(_bound_workspace_allocations(spec, torch.bfloat16, spec.receive_capacity))
    assert buffers["input_replay_buffer"].shape == buffers["expert_buffer"].shape
    for queue in cfg.worker_queues[spec.num_cube_cores:]:
        order = list(cfg.vector_task_indices[queue.begin:queue.end:queue.stride])
        stages = [next((index for index, name in enumerate(("dispatch", "restore_input_dispatch", "combine"))
                        if tid in ranges[name]), 3) for tid in order]
        assert stages == sorted(stages)


def _moved_replay(cfg, old, cores, mode, ranges):
    """Collect replay quants transferred from math AIVs to their communication peers."""
    moved_replay = {}
    if mode == 'push':
        for worker in range(cores, len(cfg.worker_queues), 2):
            a, b = old.worker_queues[worker], cfg.worker_queues[worker]
            left = list(old.vector_task_indices[a.begin:a.end:a.stride])
            right = list(cfg.vector_task_indices[b.begin:b.end:b.stride])
            moved = [tid for tid in left if tid in ranges['restore_input_quant'] and tid not in right]
            moved_replay[worker] = moved
            moved_replay[worker + 1] = moved
    return moved_replay


def _check_replay_order(cfg, worker, right, spec, cores, ranges, count, mode, moved_replay):
    """Check the position of replay after gradients or among deferred candidates."""
    b = cfg.worker_queues[worker]
    split, fifo = worker_queue_bounds(cfg, worker)
    primary, candidates = right[:split-b.begin], right[split-b.begin:fifo-b.begin]
    for expert in range(spec.local_experts):
        offset = expert * 2 * cores
        gradients = ranges['swiglu_grad_quant'][offset:offset + 2 * cores]
        quants = ranges['restore_input_quant'][offset:offset + 2 * cores]
        if expert < count:
            last = max(i for i, tid in enumerate(primary) if tid in gradients)
            assert [i for i, tid in enumerate(primary) if tid in quants] == [last + 1, last + 2]
        elif mode == 'pull':
            assert len(set(quants).intersection(candidates)) == 2
        else:
            assert len(set(quants).intersection(moved_replay[worker])) == 2
    assert b.ready_depth == len(primary)


def _check_replay_cube(cfg, ranges, spec, endpoint, producers, cube_fifo_stages):
    """Keep the shared dX chain ahead of independent routed weights."""
    cube_q = cfg.worker_queues[0]
    cube_split, cube_fifo_begin = worker_queue_bounds(cfg, 0)
    cube_primary = list(cfg.cube_task_indices[cube_q.begin:cube_split])
    weights = list(cfg.cube_task_indices[cube_split:cube_fifo_begin])
    if endpoint == 'dx':
        for idx, producer in enumerate(producers):
            assert cube_primary[idx] in ranges[producer]
        shared_weights = [tid for tid in weights if tid in ranges['shared_dw2'] or tid in ranges['shared_dw1']]
        routed_weights = [tid for tid in weights if tid in ranges['dw1'] or tid in ranges['dw2']]
        assert len(routed_weights) == 2 * spec.local_experts
        assert len(shared_weights) == 2
        assert weights == shared_weights + routed_weights
        assert cube_fifo_begin == cube_q.end
    else:
        assert len(weights) == 2 * spec.local_experts
        assert all(tid in ranges['dw1'] or tid in ranges['dw2'] for tid in weights)
    if endpoint != 'dx':
        shared_cube = cfg.cube_task_indices[cube_fifo_begin:cfg.worker_queues[0].end]
        for tid, stage in zip(shared_cube, cube_fifo_stages, strict=True):
            assert tid in ranges[stage]
    return cube_primary

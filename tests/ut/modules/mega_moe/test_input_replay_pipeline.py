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
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay, _ranges
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import RUNTIME_INPUT_COUNT
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, expert_event_layout
from hyper_multicore.modules.mega_moe.route import _compute_route_metadata
from hyper_multicore.modules.mega_moe.workspace import _bound_workspace_allocations
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, ATOMIC_ADD_VALUE_LEN, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import SPLIT_QUEUE_LAYOUT


def _dependencies_ready(cfg, task, counts):
    events = [task.dependent_event]
    if task.task_type == TaskType.TASK_MX_RESTORE_DX:
        events.append(task.extra_value_0)
    if task.task_type == TaskType.TASK_MX_WRITE_WEIGHT_GRAD:
        events.extend(range(task.extra_value_0 + 1, task.extra_value_0 + task.extra_value_1))
    return all(event == EVENT_INVALID_ID or counts[event] >= cfg.all_event_num_triggers[event] for event in events)


def _drain(cfg):
    """Conservative FIFO/ready-window simulation; no device execution implied."""
    queues = []
    for worker, queue in enumerate(cfg.worker_queues):
        ids = cfg.cube_task_indices if worker < cfg.num_workers // 2 else cfg.vector_task_indices
        primary_end = cfg.worker_queue_splits[worker] if cfg.queue_layout == SPLIT_QUEUE_LAYOUT else queue.end
        primary = list(ids[queue.begin:primary_end:queue.stride])
        candidate = list(ids[primary_end:queue.end:queue.stride])
        queues.append((primary, candidate, max(1, queue.ready_depth)))
    counts = Counter()
    left = sum(len(a) + len(b) for a, b, _ in queues)
    while left:
        progress = False
        for primary, candidates, depth in queues:
            while primary and primary[0] is None:
                primary.pop(0)
            for pending, window in ((primary, depth), (candidates, 1)):
                selected = None
                for tid in pending[:window]:
                    if tid is None:
                        continue
                    if _dependencies_ready(cfg, cfg.all_tasks[tid], counts):
                        selected = tid
                        break
                if selected is None:
                    continue
                if pending is primary:
                    pending[pending.index(selected)] = None
                else:
                    pending.remove(selected)
                event = cfg.all_tasks[selected].trigger_event
                if event != EVENT_INVALID_ID:
                    counts[event] += 1
                left -= 1
                progress = True
                break
        assert progress, f'{left} tasks cannot become ready'


@pytest.mark.parametrize('ep,rank,activation,weighted,shared,depth', [
    (ep, rank, activation, weighted, shared, depth)
    for ep, rank in ((1, 0), (2, 0), (8, 7), (64, 63))
    for activation, weighted, shared, depth in product((False, True), (False, True), (False, True), (0, 8))
])
def test_join_preserves_dx_priority_and_replay_read_completion(ep, rank, activation, weighted, shared, depth):
    spec = MegaMoeSpec(128, 512, 128, ep * 4, 2, None, ep * 256, ep, None, rank, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=depth,
        apply_probs_before_fc2=weighted, shared_intermediate_size=128 if shared else None,
        shared_stage_endpoints=('down', 'dx') if shared else (None, None),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=activation))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True) if shared else None
    baseline = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(baseline, spec)
    cfg = merged.config
    ranges, old_ranges = _ranges(merged.graph), _ranges(baseline.graph)
    validate_mega_kernel_diagnostic_contract(merged.graph, cfg, 68)
    assert serialize_runtime_config(cfg)
    assert merged.buffer_count == baseline.buffer_count <= 64
    assert cfg.event_capacity == baseline.config.event_capacity
    _, shared_start = expert_event_layout(spec.num_experts, ep, 'mxfp8', spec.shared_intermediate_size)
    for stage in ('dw2', 'da', 'swiglu_grad_quant', 'combine'):
        for tid, old in zip(ranges[stage], old_ranges[stage]):
            assert bytes(cfg.all_tasks[tid]) == bytes(baseline.config.all_tasks[old])
    for expert in range(spec.local_experts):
        dx = cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores]
        grad = cfg.all_tasks[ranges['swiglu_grad_quant'].start + expert * 2 * spec.num_cube_cores]
        assert dx.dependent_event == grad.trigger_event
        assert cfg.all_event_num_triggers[dx.trigger_event] == 3 * spec.num_cube_cores
        assert cfg.all_event_num_triggers[dx.dependent_event] == 2 * spec.num_cube_cores
        for worker in range(2 * spec.num_cube_cores):
            task = cfg.all_tasks[ranges['restore_input_quant'].start + expert * 2 * spec.num_cube_cores + worker]
            assert task.trigger_event == dx.trigger_event
    # Combine waits only for dX and replay readers, never for the deferred dW1.
    combine_pieces = len(ranges['combine']) // spec.num_experts
    for tid in ranges['combine']:
        task = cfg.all_tasks[tid]
        expert = (task.task_index // combine_pieces) % spec.local_experts
        dx = cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores]
        assert task.outputs[0].input_position == 13
        assert task.dependent_event == dx.trigger_event
    join_tasks = [cfg.all_tasks[tid] for tid in ranges['routed_dx_done']]
    assert [task.dependent_event for task in join_tasks] == [
        cfg.all_tasks[ranges['dx'].start + expert * spec.num_cube_cores].trigger_event
        for expert in range(spec.local_experts)]
    for stage in ('dw1', 'dw2'):
        assert all(cfg.all_tasks[tid].dependent_event == join_tasks[0].trigger_event for tid in ranges[stage])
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
def test_input_replay_and_epilogue_follow_shared_buffer_lifetime(shared, fp32):
    """Preserve replay reads, Combine writes, and the local token-gradient read."""
    recompute = MegaMoeRecomputeOptions(permute=True, activation=True, shared_full=shared)
    layer = MegaMoeExperts(
        hidden_size=512, intermediate_size=128, num_experts=32, top_k=2, precision="mxfp8",
        shared_intermediate_size=128 if shared else None, recompute_options=recompute,
        tuning_options=MegaMoeTuningOptions(dispatch_mode="pull", fuse_backward_epilogue=True),
    )
    layer.close()
    spec = MegaMoeSpec(128, 512, 128, 32, 2, None, 2048, 8, None, 7, 32,
                       precision="mxfp8", architecture=3510, dispatch_mode="pull", ready_depth=1,
                       apply_probs_before_fc2=True, shared_intermediate_size=128 if shared else None,
                       shared_stage_endpoints=("down", "dx") if shared else (None, None),
                       partial_weight_grad_dtype="float32" if fp32 else None,
                       recompute=recompute, fuse_backward_epilogue=True)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True) if shared else None
    main_graph = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(main_graph, spec)
    cfg, ranges = merged.config, _ranges(merged.graph)
    validate_mega_kernel_diagnostic_contract(merged.graph, cfg, RUNTIME_INPUT_COUNT)
    assert merged.buffer_count == main_graph.buffer_count
    assert serialize_runtime_config(cfg)
    combine = cfg.all_tasks[ranges["combine"].start]
    replay = cfg.all_tasks[ranges["restore_input_dispatch"].start]
    assert replay.inputs[1].input_position == combine.outputs[0].input_position
    for tid in ranges["backward_restore_dx"]:
        task = cfg.all_tasks[tid]
        assert task.inputs[0].input_position == combine.outputs[0].input_position
        assert (task.extra_value_0 if shared else task.dependent_event) == combine.trigger_event
    _drain(cfg)


def test_input_replay_does_not_add_a_symmetric_allocation():
    spec = MegaMoeSpec(4096, 7168, 2560, 64, 8, None, 262144, 8, None, 0, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='pull',
        recompute=MegaMoeRecomputeOptions(permute=True))
    before = dict(_bound_workspace_allocations(
        replace(spec, recompute=MegaMoeRecomputeOptions()), torch.bfloat16, 32768))
    after = dict(_bound_workspace_allocations(spec, torch.bfloat16, 32768))
    assert after == before


@pytest.mark.parametrize('ep,split', [(2, 32), (8, 64), (64, 128)])
def test_receive_reuse_with_multiple_transport_pieces_does_not_deadlock(ep, split):
    spec = MegaMoeSpec(256, 512, 128, ep * 4, 2, None, ep * 512, ep, None, ep - 1, 4,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8,
        dispatch_split=split, apply_probs_before_fc2=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    original = build_mxfp8_runtime(spec, forward=False)
    merged = fuse_input_replay(original, spec)
    cfg, ranges = merged.config, _ranges(merged.graph)
    for worker, queue in enumerate(cfg.worker_queues[spec.num_cube_cores:]):
        ids = list(cfg.vector_task_indices[queue.begin:queue.end:queue.stride])
        main = [i for i, tid in enumerate(ids) if tid in ranges['dispatch']]
        replay = [i for i, tid in enumerate(ids) if tid in ranges['restore_input_dispatch']]
        if replay:
            assert main and max(main) < min(replay)
    _drain(cfg)


@pytest.mark.parametrize('ep,rank', [(8, i) for i in range(8)] + [(64, 0), (64, 63)])
def test_target_eight_local_expert_queues_complete(ep, rank):
    spec = MegaMoeSpec(4096, 7168, 2560, ep * 8, 8, None, ep * 32768, ep, None, rank, 32,
        precision='mxfp8', architecture=3510, dispatch_mode='pull', ready_depth=8,
        dispatch_split=4096, combine_split=4096, apply_probs_before_fc2=True,
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=True,
        device_route_capacity_factor=1.0,
        shared_intermediate_size=2560, shared_stage_endpoints=('down', 'dx'),
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    tilings = prepare_shared_tilings(spec, 0, 'cpu', with_backward=True)
    original = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    merged = fuse_input_replay(original, spec)
    validate_mega_kernel_diagnostic_contract(merged.graph, merged.config, 68)
    _drain(merged.config)


@pytest.mark.parametrize('ep', [2, 8, 64])
def test_replay_reader_and_combine_writer_own_the_same_disjoint_source_regions(ep):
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

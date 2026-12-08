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
"""Check complete real expert DAGs and QP0 ownership without device execution."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.transport import TRANSPORT_TASKS, validate_transport_owners
from hyper_multicore.shmem._ordering import SubmissionOrder
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.recompute import build_input_recompute_runtime
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import EXPLICIT_QUEUE_LAYOUT, PRIORITY_QUEUE_LAYOUT


@pytest.mark.parametrize('ep,mode', [(4, 'push'), (8, 'pull'), (64, 'push')])
def test_qp0_owners_and_complete_bf16_work(ep, mode):
    """Keep BF16 communication on its owner and retain every math task."""
    spec = MegaMoeSpec(local_num_tokens=4096, hidden_size=5120, intermediate_size=1792,
                       num_experts=ep * 6, top_k=8, initial_capacity_factor=1.25,
                       receive_capacity=40960, ep_size=ep, ep_group=None, rank_id=0,
                       num_cube_cores=32, dispatch_mode=mode, dispatch_split=512, combine_split=512,
                       architecture=3510, transport_engine='udma', ready_depth=8)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    for cfg in (forward, backward):
        assert cfg.queue_layout == 2
        vectors = [list(cfg.vector_task_indices[q.begin:q.end]) for q in cfg.worker_queues[32:]]
        validate_transport_owners(cfg, spec, vectors)
        self_workers = set()
        for worker, queue in enumerate(vectors):
            for tid in queue:
                task = cfg.all_tasks[tid]
                if task.task_type in TRANSPORT_TASKS:
                    peer = task.task_index // (task.task_split_num // ep)
                    assert task.dependency_poll_interval_us == 1
                    assert cfg.worker_queues[32 + worker].ready_depth == 0
                    if peer == spec.rank_id:
                        self_workers.add(worker)
        assert len(self_workers) > 1
        assert all(q.ready_depth == 8 for q in cfg.worker_queues[:32])


def test_qp0_submission_order_reuses_completion_event():
    """Keep QP0 submissions ordered with the shared completion event."""
    order = SubmissionOrder()
    first = SimpleNamespace(device="npu:0", stream_id=10, wait_event=Mock())
    same = SimpleNamespace(device="npu:0", stream_id=10, wait_event=Mock())
    second = SimpleNamespace(device="npu:0", stream_id=20, wait_event=Mock())
    other_device = SimpleNamespace(device="npu:1", stream_id=20, wait_event=Mock())
    completion = object()
    order.claim(first)
    with pytest.raises(RuntimeError, match='active submission'):
        order.claim(second)
    order.release(first, completion)
    order.claim(same)
    same.wait_event.assert_not_called()
    order.release(same, completion)
    order.claim(second)
    second.wait_event.assert_called_once_with(completion)
    order.release(second, completion)
    order.claim(other_device)
    other_device.wait_event.assert_called_once_with(completion)
    order.release(other_device, completion)


@pytest.mark.parametrize('ep,mode', [(4, 'push'), (8, 'pull'), (64, 'push'), (64, 'pull')])
@pytest.mark.parametrize('prioritize_routed', [False, True])
def test_mx_graph_coverage_and_shared_protocol(ep, mode, prioritize_routed):
    """Verify MX graph task coverage and transport protocol."""
    spec = MegaMoeSpec(local_num_tokens=4096, hidden_size=5120, intermediate_size=1792,
                       num_experts=ep * 6, top_k=8, initial_capacity_factor=1.25,
                       receive_capacity=40960, ep_size=ep, ep_group=None, rank_id=0,
                       num_cube_cores=32, dispatch_mode=mode, dispatch_split=4096, combine_split=4096,
                       architecture=3510, transport_engine='udma', ready_depth=8, precision='mxfp8',
                       prioritize_routed=prioritize_routed)
    forward = build_mxfp8_runtime(spec, forward=True)
    backward = build_mxfp8_runtime(spec, forward=False)
    assert forward.config.queue_layout == EXPLICIT_QUEUE_LAYOUT
    assert backward.config.queue_layout == (PRIORITY_QUEUE_LAYOUT if prioritize_routed else EXPLICIT_QUEUE_LAYOUT)
    for plan in (forward, backward):
        cfg = plan.config
        assert serialize_runtime_config(cfg)
        assert len(plan.gmm_descriptors) > 0
        vectors = [list(cfg.vector_task_indices[q.begin:q.end]) for q in cfg.worker_queues[spec.num_cube_cores:]]
        validate_transport_owners(cfg, spec, vectors)
        # Persistent ready/completion lanes have the same positions in F/R/B.
        assert cfg.event_capacity == forward.config.event_capacity


@pytest.mark.parametrize('mode, ep, rank, cubes', [
    ('pull', 1, 0, 32), ('pull', 4, 2, 32), ('pull', 64, 32, 32),
    ('push', 1, 0, 32), ('push', 8, 4, 1), ('push', 8, 4, 32), ('push', 64, 32, 32),
])
def test_mx_forward_dispatch_feeds_gmm_and_preserves_bf16_replay(mode, ep, rank, cubes):
    """Check the quantization join, rank-local Dispatch credits, and BF16 replay."""
    spec = MegaMoeSpec(local_num_tokens=512, hidden_size=512, intermediate_size=128,
                       num_experts=4 * ep, top_k=2, initial_capacity_factor=1.25 if mode == 'push' else None,
                       receive_capacity=2048, ep_size=ep, ep_group=None, rank_id=rank,
                       num_cube_cores=cubes, dispatch_mode=mode, architecture=3510, transport_engine='udma',
                       precision='mxfp8', ready_depth=8, apply_probs_before_fc2=True, fuse_token_permute=True,
                       forward_dispatch_dtype='mxfp8')
    plan = build_mxfp8_runtime(spec, forward=True)
    assert 'quant_x' not in {op.name for op in plan.graph.topological_sort()}
    cfg = plan.config
    quant_done = plan.combine_event + 2
    ready_leader = mode == 'push' and ep > 1 and cubes > 1
    assert cfg.all_event_num_triggers[quant_done] == cubes - ready_leader
    if ep > 1:
        assert cfg.ready_event == quant_done + 1
    up = plan.graph.get_op('up')
    dispatch = plan.graph.get_op('dispatch')
    assert up.predecessors == [dispatch]
    first_cube = cfg.all_tasks[cfg.cube_task_indices[0]]
    assert first_cube.dependent_event == spec.rank_id * spec.local_experts + 1
    producers = sum(task.trigger_event == first_cube.dependent_event
                    for task in cfg.all_tasks[:dispatch.task_num])
    # Pull waits for this rank's GET tasks. Push collects a credit from each source rank.
    expected = producers * ep if mode == 'push' else producers
    assert expected > 0 and cfg.all_event_num_triggers[first_cube.dependent_event] == expected
    replay = build_input_recompute_runtime(spec)
    assert replay.graph.get_op('quant_x').outputs[0].param_position == 18
    assert replay.config.event_capacity == cfg.event_capacity


@pytest.mark.parametrize('tokens', [128, 256, 768, 4096])
@pytest.mark.parametrize('mode', ['push', 'pull'])
def test_bf16_communication_tiles_cover_short_and_tail_plans(tokens, mode):
    """Every peer/expert owns completion credits, including a short final tile."""
    spec = MegaMoeSpec(local_num_tokens=tokens, hidden_size=512, intermediate_size=128,
                       num_experts=24, top_k=8, initial_capacity_factor=2 if mode == 'push' else None,
                       receive_capacity=32768, ep_size=4, ep_group=None, rank_id=0,
                       num_cube_cores=32, dispatch_mode=mode, dispatch_split=512, combine_split=512,
                       transport_engine='udma', architecture=3510)
    forward_graph, forward, backward_graph, backward = _build_runtime_artifacts(spec)
    fragments = (tokens + 511) // 512
    for graph, config in ((forward_graph, forward), (backward_graph, backward)):
        for name in ('dispatch', 'combine'):
            assert graph.get_op(name).task_num == 24 * fragments
        vectors = [list(config.vector_task_indices[q.begin:q.end]) for q in config.worker_queues[32:]]
        validate_transport_owners(config, spec, vectors)
        assert serialize_runtime_config(config)

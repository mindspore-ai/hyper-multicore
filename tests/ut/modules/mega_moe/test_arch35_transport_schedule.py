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
from dataclasses import replace
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hyper_multicore import SiTUGLUParameters, SwiGLUParameters
from hyper_multicore.diagnostics.common.graph import operator_stage_name
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.backends.mxfp8 import replica_graph
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_input_pipeline import fuse_replica_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import task_ranges
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantAxes
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TASK_TYPE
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


def _mx_spec(ep, mode, prioritize_routed=False):
    return MegaMoeSpec(local_num_tokens=4096, hidden_size=5120, intermediate_size=1792,
                       num_experts=ep * 6, top_k=8, initial_capacity_factor=1.25,
                       receive_capacity=40960, ep_size=ep, ep_group=None, rank_id=0,
                       num_cube_cores=32, dispatch_mode=mode, dispatch_split=4096, combine_split=4096,
                       architecture=3510, transport_engine='udma', ready_depth=8, precision='mxfp8',
                       prioritize_routed=prioritize_routed)


@pytest.mark.parametrize('ep,mode', [(4, 'push'), (8, 'pull'), (64, 'push'), (64, 'pull')])
@pytest.mark.parametrize('prioritize_routed', [False, True])
def test_mx_graph_coverage_and_shared_protocol(ep, mode, prioritize_routed):
    """Verify MX graph task coverage and transport protocol."""
    spec = _mx_spec(ep, mode, prioritize_routed)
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


def _replica_spec(ep):
    return replace(_mx_spec(ep, "push"), ready_depth=0, partial_weight_grad_dtype="float32", num_experts=ep * 7,
                   device_replica_planner=True, max_receive_rows=65536, receive_capacity=65536)


def _check_gradient_events(runtime, home, local):
    """Every TN lane must trigger the fence for its own projection and destination bank."""
    cfg = runtime.config
    assert len(runtime.gradient_ready_events) == 2
    for events, ports in zip(runtime.gradient_ready_events, ((6, 38), (18, 39))):
        assert len(set(events)) == local
        producers = [task for task in cfg.all_tasks[:cfg.task_num]
                     if task.task_type == MX_GMM_TASK_TYPE and task.outputs[0].input_position in ports]
        assert len(producers) == local * 32
        for task in producers:
            expert = task.task_index // 32
            assert task.outputs[0].input_position == ports[expert >= home]
            assert task.trigger_event == events[expert]
            assert cfg.all_event_num_triggers[task.trigger_event] == 32


@pytest.mark.parametrize("ep,home,slots", [(8, 6, 1), (16, 8, 2), (32, 6, 2), (48, 6, 2), (64, 8, 3)])
@pytest.mark.parametrize("phase", ["F", "R", "B"])
@pytest.mark.parametrize("stripe", [False, True])
def test_replica_fifo_coverage_and_fences(ep, home, slots, phase, stripe):
    """Check unique peer ownership, ordered return credits and complete TN fences."""
    rank, local = ep // 2, home + slots
    spec = replace(_replica_spec(ep), rank_id=rank, num_experts=ep * local, apply_probs_before_fc2=True,
                   hidden_size=3584 if home == 8 else 5120)
    forward = phase != "B"
    runtime = replica_graph.build_mxfp8_runtime(
        spec, forward=forward, home_experts=home, guest_bands=True, stripe=stripe,
        row_only_input=phase == "F", packed_input=phase == "F")
    cfg = runtime.config
    info = cfg.schedule_info
    assert info["mx_direct_workers"] == 28 and info["mx_ready_head_us"] == 5
    assert info["mx_home_prefix"] and info["mx_peer_drain"]
    assert info.get("mx_second_qp") == (5 if stripe else None)
    if forward:
        assert info["mx_early_heads"] == 2 and info["mx_home_output"]
    else:
        assert info["mx_guest_dx_bands"] and info["mx_dx_from_activation"]
        assert info["mx_return_workers"] == (3, 5, 7, 9)
        _check_gradient_events(runtime, home, local)
    queues = explain_schedule(cfg)["queues"]
    assert sorted(tid for queue in queues for tid in queue["tasks"]) == list(range(cfg.task_num + 1))
    for peer, records in _replica_transfers(cfg, queues, spec, phase, stripe).items():
        assert len(records) == local + 1 and len({v[0] for v in records}) == 1
        assert records[-1][1] == ep * local + peer
        assert sorted(v[1] for v in records[:-1]) == list(range(peer * local, peer * local + local))
        assert len({v[2] for v in records}) == 1


def _replica_transfers(cfg, queues, spec, phase, stripe):
    """Check packet flags and record ordered per-peer data and credit events."""
    ep, rank = spec.ep_size, spec.rank_id
    seen = {peer: [] for peer in range(ep) if peer != rank}
    for q in queues:
        for i in q['tasks']:
            t = cfg.all_tasks[i]
            if t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL and t.inputs[3].input_position == 4:
                assert not t.extra_value_0 & (1 << 26)
                assert t.extra_value_1 & 96 == (96 if phase == "F" else 0)
            peer = t.task_index // max(t.task_split_num // ep, 1)
            if t.num_inputs == 4 and t.inputs[3].input_position == (16 if phase == "B" else 15) and peer != rank:
                assert q['kind'] == 'aiv' and q['queue_ready_lookahead'] == 0
                assert t.extra_value_0 & (1 << 26)
                assert t.extra_value_1 & 640 == (640 if stripe else 0)
                seen[peer].append((q['worker'], t.inputs[3].base_ptr_offset, t.trigger_event))
    return seen


@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.parametrize("mode", ["exact", "bounded_device"])
def test_replica_pull_transport(forward, mode):
    """Pull reads the permuted source and publishes local credits, then combines via PUT."""
    spec = replace(_replica_spec(8), dispatch_mode="pull", route_mode=mode, apply_probs_before_fc2=True,
                   max_receive_rows=None if mode == "exact" else 65536)
    runtime = replica_graph.build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=False, stripe=True)
    cfg = runtime.config
    tasks = cfg.all_tasks[:cfg.task_num]
    gets = [t for t in tasks if t.task_type == TaskType.TASK_SHMEM_GET_MEM]
    puts = [t for t in tasks if t.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL]
    assert len(gets) == len(puts) == spec.num_experts
    assert all(t.inputs[3].input_position == 4 and t.num_outputs == 2 and not t.extra_value_1 & 640 for t in gets)
    assert all(t.inputs[3].input_position == (15 if forward else 16) for t in puts)
    if not forward:
        _check_gradient_events(runtime, 6, 7)


@pytest.mark.parametrize("forward", [True, False])
def test_segmented_dispatch_has_no_prefix_dependencies(forward):
    """Split transfers cannot publish a single full-prefix credit."""
    spec = replace(_replica_spec(8), dispatch_split=2048, combine_split=2048)
    run = replica_graph.build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=False, stripe=False)
    assert "mx_guest_bands" not in run.config.schedule_info
    with pytest.raises(ValueError, match="unsplit"):
        replica_graph.build_mxfp8_runtime(spec, forward=forward, home_experts=6, guest_bands=True, stripe=False)


@pytest.mark.parametrize("activation, error", [
    (SwiGLUParameters(clamp_limit=3., clamp_after_silu=True), "clamp only before SiLU"),
    (SiTUGLUParameters(beta=1.e-40), "beta and its reciprocal"),
    (SiTUGLUParameters(beta=4., linear_beta=1.e38), "linear_beta and its reciprocal"),
    (None, "MXFP8 requires SwiGLU or SiTUGLU"),
])
def test_mx_graphs_reject_invalid_activation(activation, error):
    """Direct graph construction must enforce the same bounds on both schedules."""
    routed = replace(_mx_spec(8, "push"), activation_parameters=activation)
    replica = replace(_replica_spec(8), activation_parameters=activation)
    with pytest.raises(ValueError, match=error):
        build_mxfp8_runtime(routed, forward=True)
    with pytest.raises(ValueError, match=error):
        replica_graph.build_mxfp8_runtime(replica, forward=False, home_experts=6, guest_bands=True, stripe=True)


@pytest.mark.parametrize("weighted", [False, True])
def test_replica_situ_descriptors(weighted):
    """Guest and home activations, including replay, carry both bounds without changing row waves."""
    spec = replace(_replica_spec(8), num_experts=80, apply_probs_before_fc2=weighted,
                   activation_parameters=SiTUGLUParameters(beta=4., linear_beta=25.),
                   recompute=MegaMoeRecomputeOptions(activation=True))
    for forward in (False, True):
        runtime = replica_graph.build_mxfp8_runtime(spec, forward=forward, home_experts=8, guest_bands=True,
                                                    stripe=True)
        stage = 'swiglu_quant' if forward else 'swiglu_grad_quant'
        assert operator_stage_name(runtime.graph.get_op(stage)) == ('SiTUGLUQuant' if forward else 'SiTUGLUGradQuant')
        records = list(struct.iter_unpack('<IHH8IfIIfIf', runtime.quant_descriptors))
        assert {r[9] for r in records} == ({143, 145} if forward else {143, 145, 146})
        for r in records:
            activated = r[9] != 143
            assert (r[14], r[16]) == ((4., 25.) if activated else (0., 0.))
            assert bool(r[12]) == (weighted and activated)
            assert r[1] == (6 if activated else 2) + 2 * bool(r[15]) + bool(r[12])


@pytest.mark.parametrize("dispatch,bands", [("push", True), ("push", False), ("pull", False)])
def test_replica_column_replay(dispatch, bands):
    """Replay the same Dispatch fragments and fence whole-expert activation before dProbs and TN."""
    spec = replace(_replica_spec(8), dispatch_mode=dispatch, route_mode="bounded_device",
                   recompute=MegaMoeRecomputeOptions(permute=True, activation=True), num_experts=80)
    common = {"home_experts": 8, "guest_bands": bands, "stripe": True}
    plain = replica_graph.build_mxfp8_runtime(spec, forward=True, **common)
    replay = build_input_recompute_runtime(spec, replica_forward=plain)
    assert replay.buffer_count == 27 and not replay.gradient_ready_events
    assert replay.config.event_capacity == plain.config.event_capacity
    assert set(task_ranges(replay.graph)) == {"dispatch", "quant_x"}
    cfg = replay.config
    dispatch_ids = task_ranges(replay.graph)["dispatch"]
    for tid in dispatch_ids:
        assert bytes(cfg.all_tasks[tid]) == bytes(plain.config.all_tasks[tid])
    for tid in task_ranges(replay.graph)["quant_x"]:
        task = cfg.all_tasks[tid]
        assert task.num_outputs == 2 and task.extra_value_1 == MxQuantAxes.COLUMN
        assert [v.input_position for v in task.outputs[:2]] == [18, 19]
        assert task.trigger_event == cfg.all_tasks[cfg.task_num].dependent_event
    queues = explain_schedule(cfg)["queues"]
    assert sorted(i for q in queues for i in q["tasks"]) == list(range(cfg.task_num + 1))
    assert serialize_runtime_config(cfg)

    backward = replica_graph.build_mxfp8_runtime(replace(spec, apply_probs_before_fc2=True), forward=False, **common)
    _check_gradient_events(backward, 8, 10)
    ranges, cfg = task_ranges(backward.graph), backward.config

    def _stage(name, expert):
        ids = ranges[name]
        width = len(ids) // spec.local_experts
        start = ids.start + expert * width
        return cfg.all_tasks[start:start + width]

    for expert in range(spec.local_experts):
        fence = _stage("quant_dy", expert)[-1].trigger_event
        restored = _stage("restore_activation", expert)
        assert all(t.dependent_event == fence and t.extra_value_1 == MxQuantAxes.COLUMN for t in restored)
        assert all([o.input_position for o in t.outputs[:t.num_outputs]] == [5, 24] for t in restored)
        consumers = _stage("dw2", expert) + _stage("da", expert)
        assert all(t.dependent_event == restored[0].trigger_event for t in consumers)


@pytest.mark.parametrize("ep,split,bands", [(8, 1024, False), (16, 4096, True), (64, 4096, True)])
def test_push_replay_without_shared_experts(ep, split, bands):
    """All fragments of an X column share one credit and retain their physical peer owner."""
    spec = replace(_replica_spec(ep), dispatch_split=split, rank_id=ep // 2, top_k=6,
                   hidden_size=7168, intermediate_size=2304, apply_probs_before_fc2=False,
                   recompute=MegaMoeRecomputeOptions(permute=True))
    original = replica_graph.build_mxfp8_runtime(spec, forward=False, home_experts=6, guest_bands=bands, stripe=True)
    fused = fuse_replica_input_replay(original, spec)
    assert fused.replica_replay and not fused.shared_buffer_names
    assert fused.buffer_count == original.buffer_count + 2 == 43
    assert fused.gradient_ready_events == original.gradient_ready_events
    cfg, stages = fused.config, task_ranges(fused.graph)
    vectors = [list(cfg.vector_task_indices[q.begin:q.end]) for q in cfg.worker_queues[32:]]
    validate_transport_owners(cfg, spec, vectors)
    for queue in vectors:
        dy = [i for i in queue if i in stages["dispatch"]]
        x = [i for i in queue if i in stages["restore_input_dispatch"]]
        combine = [i for i in queue if i in stages["combine"]]
        if dy:
            assert queue[:len(dy) + len(x)] == dy + x
            assert len(x) == len(dy) and not set(x).intersection(combine)
            for first, second in zip(dy, x):
                src, dst = cfg.all_tasks[first], cfg.all_tasks[second]
                assert src.task_index == dst.task_index and src.extra_value_1 == dst.extra_value_1
                assert src.inputs[3].base_ptr_offset == dst.inputs[3].base_ptr_offset
    for slot in range(spec.local_experts):
        quant = stages["restore_input_quant"]
        first = cfg.all_tasks[quant.start + slot * (len(quant) // spec.local_experts)]
        parts = spec.local_num_tokens // split + int(bands and slot == spec.local_experts - 1)
        assert cfg.all_event_num_triggers[first.dependent_event] == parts * ep
    assert serialize_runtime_config(cfg)

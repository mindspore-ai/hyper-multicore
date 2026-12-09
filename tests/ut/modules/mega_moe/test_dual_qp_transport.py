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
"""Real DAG ownership and exact paired-PUT work/credit preservation."""
from collections import Counter
from dataclasses import replace

import pytest

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.backends.mxfp8 import launch
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.task_options import validate_task_options
from hyper_multicore.modules.mega_moe.transport import validate_peer_pairs, validate_transport_owners
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.alltoall import ShmemTransferOptions

PAIR_MASK = ShmemTransferOptions.PAIR_LEADER | ShmemTransferOptions.PAIR_FOLLOWER


def _specification(ep=64, rank=0, mode='pull', tokens=4096, split=4096):
    return MegaMoeSpec(
        local_num_tokens=tokens, hidden_size=7168, intermediate_size=2560,
        num_experts=ep * 8, top_k=8, initial_capacity_factor=None,
        receive_capacity=max(128, tokens * 8), ep_size=ep, ep_group=None, rank_id=rank,
        num_cube_cores=32, architecture=3510, precision='mxfp8', transport_engine='udma',
        dispatch_mode=mode, dispatch_split=split, combine_split=split,
        udma_dual_qp=True, pair_peer_puts=True,
    )


def _vector_queues(cfg):
    return [q['tasks'] for q in explain_schedule(cfg)['queues'] if q['kind'] == 'aiv']


@pytest.mark.parametrize('forward', [True, False])
def test_token_wave_dual_qp_preserves_fragment_ownership(forward):
    paired = replace(_specification(ep=64, tokens=384, split=128), intermediate_size=3072,
                     compute_split=256, schedule_policy='token_wave')
    with pytest.raises(ValueError, match='does not support pair_peer_puts'):
        build_mxfp8_runtime(paired, forward=forward)
    spec = replace(paired, pair_peer_puts=False)
    plan = build_mxfp8_runtime(spec, forward=forward)
    cfg = plan.config
    vectors = _vector_queues(cfg)
    validate_transport_owners(cfg, spec, vectors)
    assert plan.transport_schedule == 'token_wave/QP2'
    for queue in vectors:
        for tid in queue:
            task = cfg.all_tasks[tid]
            if task.task_type in (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL):
                assert task.extra_value_1 & ShmemTransferOptions.DUAL_QP
                assert not task.extra_value_1 & PAIR_MASK


@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_mxfp8_requires_matching_native_abi(monkeypatch, offset):
    expected = launch._MXFP8_ABI_VERSION
    version = expected + offset
    monkeypatch.setattr(launch, 'mxfp8_backend_version', lambda: version)
    if version == expected:
        launch.require_mxfp8_backend()
    else:
        with pytest.raises(RuntimeError, match='adapter ABI mismatch'):
            launch.require_mxfp8_backend()


def _payload_credit_replay(cfg, original, vectors):
    """Replay the paired payloads before each task's original completion credit."""
    covered = Counter()
    credits = Counter()
    ready = set()
    leaders = 0
    for queue in vectors:
        for tid in queue:
            task = cfg.all_tasks[tid]
            if task.task_type not in (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL):
                continue
            validate_task_options(task)
            before = original.all_tasks[tid]
            assert task.dependent_event == before.dependent_event and task.trigger_event == before.trigger_event
            assert bytes(task.inputs) == bytes(before.inputs) and bytes(task.outputs) == bytes(before.outputs)
            if task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
                continue
            role = task.extra_value_1 & PAIR_MASK
            key = (task.dependent_event, task.trigger_event, task.inputs[1].input_position, task.task_index)
            if role != ShmemTransferOptions.PAIR_FOLLOWER:
                covered[key] += 1
                ready.add(key)
                if role == ShmemTransferOptions.PAIR_LEADER:
                    partner = (*key[:-1], task.extra_value_0)
                    covered[partner] += 1
                    ready.add(partner)
                    leaders += 1
            assert key in ready
            credits[key] += 1
    assert covered == credits and set(covered.values()) == {1}
    return leaders


@pytest.mark.parametrize('ep,rank,tokens,split', [
    (4, 1, 129, 128), (64, 0, 4096, 4096), (64, 31, 257, 128), (128, 67, 129, 128),
])
@pytest.mark.parametrize('mode', ['push', 'pull'])
@pytest.mark.parametrize('forward', [True, False])
def test_complete_pair_work_and_original_credits(ep, rank, tokens, split, mode, forward):
    """Empty/tail routes still publish exactly one credit per original task."""
    spec = _specification(ep, rank, mode, tokens, split)
    original = build_mxfp8_runtime(replace(spec, udma_dual_qp=False, pair_peer_puts=False), forward=forward)
    cfg = build_mxfp8_runtime(spec, forward=forward).config
    vectors = _vector_queues(cfg)
    validate_transport_owners(cfg, spec, vectors)
    validate_peer_pairs(cfg, spec, vectors)
    assert cfg.task_num == original.config.task_num
    assert list(cfg.all_event_num_triggers) == list(original.config.all_event_num_triggers)
    task_counts = Counter(t for q in explain_schedule(cfg)['queues'] for t in q['tasks'])
    assert task_counts == Counter(t for q in explain_schedule(original.config)['queues'] for t in q['tasks'])
    leaders = _payload_credit_replay(cfg, original.config, vectors)
    if ep >= 64:
        assert leaders > 0
    else:
        assert leaders == 0  # Unique peer owners have nothing to pair.


@pytest.mark.parametrize('rank', range(64))
def test_ep64_all_rank_ownership(rank):
    """Exercise every rotated peer mapping in the qualified EP64 workload."""
    spec = _specification(rank=rank)
    for forward in (True, False):
        cfg = build_mxfp8_runtime(spec, forward=forward).config
        vectors = _vector_queues(cfg)
        validate_peer_pairs(cfg, spec, vectors)
        pairs = sum((cfg.all_tasks[t].extra_value_1 & PAIR_MASK) == ShmemTransferOptions.PAIR_LEADER
                    for q in vectors for t in q)
        assert pairs == 248


def test_pair_validator_rejects_credit_before_payload():
    """Reversing a leader/follower on its real FIFO must be rejected."""
    spec = _specification()
    cfg = build_mxfp8_runtime(spec, forward=True).config
    vectors = _vector_queues(cfg)
    queue = next(q for q in vectors if any(
        cfg.all_tasks[t].extra_value_1 & PAIR_MASK == ShmemTransferOptions.PAIR_LEADER for t in q))
    leader = next(t for t in queue if cfg.all_tasks[t].extra_value_1 & PAIR_MASK == ShmemTransferOptions.PAIR_LEADER)
    task = cfg.all_tasks[leader]
    follower = next(t for t in queue if cfg.all_tasks[t].task_type == task.task_type
                    and cfg.all_tasks[t].task_index == task.extra_value_0
                    and cfg.all_tasks[t].dependent_event == task.dependent_event)
    first, second = queue.index(leader), queue.index(follower)
    queue[first], queue[second] = queue[second], queue[first]
    with pytest.raises(ValueError, match='FIFO'):
        validate_peer_pairs(cfg, spec, vectors)


@pytest.mark.parametrize('forward', [True, False])
def test_probability_payload_keeps_independent_transfer(forward):
    """Scalar-bearing routes must retain their original scalar completion path."""
    spec = replace(_specification(ep=4, mode='push', tokens=128, split=128),
                   precision='bf16', hidden_size=128, intermediate_size=512, apply_probs_before_fc2=True)
    _, forward_cfg, _, backward_cfg = _build_runtime_artifacts(spec)
    cfg = forward_cfg if forward else backward_cfg
    weighted = [cfg.all_tasks[t] for q in _vector_queues(cfg) for t in q
                if cfg.all_tasks[t].task_type in (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL)
                and cfg.all_tasks[t].extra_value_1 & 12]
    assert weighted
    for task in weighted:
        validate_task_options(task)
        assert task.extra_value_1 & ShmemTransferOptions.DUAL_QP
        assert not task.extra_value_1 & PAIR_MASK


@pytest.mark.parametrize('options,error', [
    (MegaMoeTuningOptions(udma_dual_qp=False, pair_peer_puts=True), ValueError),
    (MegaMoeTuningOptions(udma_dual_qp=1), TypeError),
    (MegaMoeTuningOptions(pair_peer_puts='yes'), TypeError),
])
def test_public_transport_options_are_explicit(options, error):
    """Invalid settings fail before device discovery or SHMEM acquisition."""
    with pytest.raises(error):
        MegaMoeExperts(hidden_size=7168, intermediate_size=2560, num_experts=512, top_k=8, tuning_options=options)

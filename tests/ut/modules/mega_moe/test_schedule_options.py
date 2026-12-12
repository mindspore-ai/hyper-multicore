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
"""Protect explicit schedule selection and normal/profile queue identity."""

# The assertions verify internal ownership and the native ABI.
# pylint: disable=protected-access
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hyper_multicore import MegaMoeExperts, SiTUGLUParameters, SwiGLUParameters
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.schedule import (
    describe_schedule_policy, explain_schedule, list_schedule_policies, validate_schedule_options,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts
from hyper_multicore.modules.mega_moe.backends.bf16 import resources as bf16
from hyper_multicore.scheduler.config import EventType, MOE_ROCE_PROTOCOL, RuntimeConfigC, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.activation import ACTIVATION_TASK_TYPES, ActivationTaskIteration
from hyper_multicore.tasks.alltoall import ShmemTaskPartition


def test_only_implemented_policies_are_available():
    """Expose only the implemented scheduling policies."""
    assert list_schedule_policies() == ('two_expert_pipeline', 'builder_order')
    assert describe_schedule_policy('two_expert_pipeline')['transport_fifo']
    with pytest.raises(ValueError, match='Unknown'):
        validate_schedule_options(MegaMoeSchedulerOptions(policy='half16'))


def test_only_explicit_options_apply(monkeypatch):
    """Check that scheduler choices are explicit and scoped to the instance."""
    monkeypatch.setenv("HYPER_MULTICORE_MEGAMOE_READY_DEPTH", "1")
    assert validate_schedule_options(None).queue_ready_lookahead is None
    options = MegaMoeSchedulerOptions(queue_ready_lookahead=8)
    layer = MegaMoeExperts(hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
                           tuning_options=MegaMoeTuningOptions(scheduler=options))
    try:
        assert layer._resource_group.specification['ready_depth'] == 8
        assert layer._resource_group.specification['schedule_policy'] == 'auto'
        with pytest.raises(AttributeError):
            layer.precision = 'mxfp8'
    finally:
        layer.close()


@pytest.mark.parametrize('value', [True, -1, 2, 64, 256, 1.0, '8'])
def test_unsupported_lookahead_rejected(value):
    """Reject values outside the allowed lookahead set."""
    with pytest.raises(ValueError, match='0, 1 or 8'):
        validate_schedule_options(MegaMoeSchedulerOptions(queue_ready_lookahead=value))


@pytest.mark.parametrize('options', [MegaMoeSchedulerOptions(lowering='compact'),
                                    MegaMoeSchedulerOptions(batch_experts=True),
                                    MegaMoeSchedulerOptions(nominal_schedule=True)])
def test_mx_rejects_unsupported_lowering_at_construction(options):
    """Reject unsupported MX lowering before device binding."""
    with pytest.raises(ValueError, match='dense per-expert lowering'):
        MegaMoeExperts(hidden_size=64, intermediate_size=64, num_experts=4, top_k=2,
                       precision='mxfp8', tuning_options=MegaMoeTuningOptions(scheduler=options))


def test_arch22_rejects_ineffective_explicit_options():
    """Reject scheduler choices without an implementation on arch22."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24)
    with pytest.raises(ValueError, match='Named MegaMoE schedule policies require arch35'):
        _build_runtime_artifacts(replace(spec, schedule_policy='builder_order'))
    with pytest.raises(ValueError, match='compact lowering is unavailable'):
        _build_runtime_artifacts(replace(spec, lowering='compact', dispatch_mode='pull'))


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_arch22_roce_routes_keep_a_single_qp_owner_and_mark_remote_credits(mode):
    """Every PUT, including an empty tile, feeds the original receive dependency."""
    spec = MegaMoeSpec(4096, 5120, 1792, 96, 8, 1.25, 8192, 32, None, 1, 24,
                       dispatch_mode=mode, transport_engine="roce")
    _, forward, _, backward = _build_runtime_artifacts(spec)
    for config in (forward, backward):
        assert config.protocol_version & MOE_ROCE_PROTOCOL
        assert config.ready_event
        assert bool(config.completion_event) == (mode == "pull")
        owners, puts = {}, set()
        vector_ids = config.vector_task_indices[:config.task_index_num[1]]
        terminal, = (config.all_tasks[i].dependent_event for i in vector_ids
                     if config.all_tasks[i].task_type == TaskType.TASK_TERMINATE)
        fragments = [0] * spec.ep_size
        for worker, queue in enumerate(config.worker_queues[spec.num_cube_cores:]):
            for tid in config.vector_task_indices[queue.begin:queue.end]:
                task = config.all_tasks[tid]
                if task.task_type not in (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL):
                    continue
                peer = task.task_index // (task.task_split_num // spec.ep_size)
                if peer != spec.rank_id:
                    assert owners.setdefault(peer, worker) == worker
                if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
                    puts.add(task.trigger_event)
                    if task.trigger_event == terminal:
                        fragments[peer] += 1
                        assert task.extra_value_0 == task.task_split_num // spec.ep_size
                    else:
                        assert mode == "push" and task.extra_value_0 == 0
        assert len(set(fragments)) == 1 and fragments[0] > 1
        assert config.all_event_num_triggers[terminal] >= sum(fragments)
        assert len(owners) == spec.ep_size - 1
        assert puts
        assert puts == {event for event, record in enumerate(config.all_events)
                        if record.event_type == EventType.EVENT_ROCE_CREDIT}
        assert serialize_runtime_config(config)


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("lanes", [4, 24])
def test_mixed_roce_queues_stripe_only_direct_peers(mode, lanes):
    """Only the rank-local, non-contiguous set of mapped peers may share transport work."""
    spec = MegaMoeSpec(4096, 4096, 1408, 48, 8, 1.25, 33280, 8, None, 3, lanes,
                       dispatch_mode=mode, transport_engine="roce", mte_peers=(0, 2, 6),
                       dispatch_split=4096, combine_split=4096)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    for config in (forward, backward):
        owners = [set() for _ in range(spec.ep_size)]
        for worker, queue in enumerate(config.worker_queues[lanes:3 * lanes]):
            for tid in config.vector_task_indices[queue.begin:queue.end:queue.stride]:
                task = config.all_tasks[tid]
                if task.task_type in (TaskType.TASK_SHMEM_GET_MEM, TaskType.TASK_SHMEM_PUT_MEM_SIGNAL):
                    assert worker % 2 == 1
                    owners[task.task_index // (task.task_split_num // spec.ep_size)].add(worker)
        assert all(len(owners[peer]) == 1 for peer in (1, 4, 5, 7))
        if lanes >= spec.ep_size:
            assert all(len(owners[peer]) == 5 for peer in (0, 2, 3, 6))
            assert len(set.union(*owners)) == lanes
        else:
            assert all(len(owners[peer]) == 1 for peer in spec.mte_peers)


@pytest.mark.parametrize("mode", ["push", "pull"])
@pytest.mark.parametrize("activation", [SwiGLUParameters(), SiTUGLUParameters(beta=4)])
def test_roce_auto_compacts_only_large_activation_queues(mode, activation):
    """Keep dense transport and math ownership, with one activation producer per even AIV and expert."""
    spec = MegaMoeSpec(128, 4096, 1408, 48, 8, 1.25, 1280, 8, None, 3, 24, dispatch_mode=mode,
                       activation_parameters=activation, transport_engine="roce", auto_tokens=True,
                       dispatch_split=4096, combine_split=4096, schedule_tokens=4096)
    dense = _build_runtime_artifacts(replace(spec, lowering="dense"))
    auto = _build_runtime_artifacts(spec)

    def queues(config: RuntimeConfigC, persistent: bool) -> list[list[bytes]]:
        """Check activation producers and retain every other descriptor in execution order."""
        remaining, events = [], {}
        for worker, queue in enumerate(config.worker_queues[:3 * spec.num_cube_cores]):
            indices = config.cube_task_indices if worker < spec.num_cube_cores else config.vector_task_indices
            other = []
            for tid in indices[queue.begin:queue.end:queue.stride]:
                task = config.all_tasks[tid]
                if task.task_type in ACTIVATION_TASK_TYPES.values():
                    assert worker >= spec.num_cube_cores and worker % 2 == 0
                    assert bool(task.extra_value_1 & ActivationTaskIteration.PERSISTENT_LANES) == persistent
                    events[task.trigger_event] = events.get(task.trigger_event, 0) + 1
                else:
                    other.append(bytes(task))
            remaining.append(other)
        assert len(events) == spec.local_experts
        for event, count in events.items():
            assert config.all_event_num_triggers[event] == count == (spec.num_cube_cores if persistent else 256)
        return remaining

    for offset in (0, 2):
        assert auto[offset].get_op("activation").task_num == 24 * 6
        assert queues(dense[offset + 1], False) == queues(auto[offset + 1], True)
    small = _build_runtime_artifacts(replace(spec, schedule_tokens=128))
    assert all(not hasattr(graph.get_op("activation"), "compact_lanes") for graph in small[::2])


@pytest.mark.parametrize("compact_pull", [False, True])
def test_arch22_compact_get_descriptors_require_bound_pull_support(compact_pull):
    """Use runtime GET rows only for the qualified A3 Pull schedule."""
    spec = MegaMoeSpec(4096, 5120, 1792, 192, 8, None, 8192, 32, None, 0, 24,
                       dispatch_mode="pull", compact_pull=compact_pull)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    partition = ShmemTaskPartition.RUNTIME_ROWS if compact_pull else ShmemTaskPartition.FIXED_ROWS
    for config in (forward, backward):
        transfers = [task for task in config.all_tasks[:config.task_num]
                     if task.task_type == TaskType.TASK_SHMEM_GET_MEM]
        assert transfers
        assert all((task.extra_value_1 & ShmemTaskPartition.RUNTIME_ROWS) == partition for task in transfers)


def test_bf16_token_bucket_preserves_bound_lowering_options():
    """Keep BF16 lowering options when selecting a token bucket."""
    resources = bf16.BF16Resources.__new__(bf16.BF16Resources)
    resources.spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24,
                                 batch_experts=True, nominal_schedule=True)
    resources._token_capacity = 512
    resources._plans = {}
    with patch.object(bf16, 'build_mega_moe_plan', side_effect=lambda spec, _, **kwargs: SimpleNamespace(spec=spec)):
        plan = resources.plan_for_tokens(384, 'cpu')
        assert plan.spec.batch_experts and plan.spec.nominal_schedule
        assert resources.plan_for_tokens(384, 'cpu') is plan
        fused = resources.plan_for_tokens(384, 'cpu', replica_pipeline=True)
        assert not fused.spec.batch_experts and fused.spec.nominal_schedule
        assert resources.plan_for_tokens(384, 'cpu', replica_pipeline=True) is fused
        assert resources.plan_for_tokens(384, 'cpu') is plan


@pytest.mark.parametrize('lookahead', [None, 0, 8])
def test_arch22_compact_batched_plan_preserves_vector_ready_queues(lookahead):
    """Verify that compact batched plans retain arch22 vector queues."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 24,
                       batch_experts=True, nominal_schedule=True, ready_depth=lookahead)
    _, forward, _, backward = _build_runtime_artifacts(spec)
    for config in (forward, backward):
        assert config.queue_layout == 2
        assert all(q.ready_depth == 0 for q in config.worker_queues[:24])
        assert len(config.worker_queues[24:]) == 48
        assert all(q.ready_depth == (256 if lookahead is None else lookahead)
                   for q in config.worker_queues[24:])
        assert serialize_runtime_config(config)


def test_explain_is_read_only_and_profile_uses_same_queues():
    """Check queue identity in schedule explanation and profiling."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       architecture=3510, transport_engine='udma', ready_depth=8, precision='mxfp8',
                       dispatch_split=512, combine_split=512)
    plan = build_mxfp8_runtime(spec, forward=True)
    cfg = plan.config
    ordinary = explain_schedule(cfg)
    cfg.diagnostic_mode = 1
    profiled = explain_schedule(cfg)
    assert ordinary['queues'] == profiled['queues']
    assert ordinary['tasks'] == profiled['tasks']
    assert ordinary['plan_sha256'] == profiled['plan_sha256']
    assert ordinary['runtime_sha256'] != profiled['runtime_sha256']
    assert json.loads(json.dumps(profiled))['layout'] == 'explicit'
    # Every odd communication-owner queue remains FIFO, even with math ready selection.
    assert all(queue['queue_ready_lookahead'] == 0 for queue in profiled['queues']
               if queue['kind'] == 'aiv' and queue['worker'] % 2)
    alternative = build_mxfp8_runtime(replace(spec, ready_depth=1), forward=True)
    assert ordinary['queues'] != explain_schedule(alternative.config)['queues']


@pytest.mark.parametrize('precision,mode', [('bf16', 'push'), ('bf16', 'pull'),
                                           ('mxfp8', 'push'), ('mxfp8', 'pull')])
def test_builder_order_preserves_task_owners_events_and_transport(precision, mode):
    """Check that builder ordering preserves ownership and dependencies."""
    spec = MegaMoeSpec(512, 512, 128, 24, 8, 1.25, 8192, 4, None, 0, 32,
                       precision=precision, dispatch_mode=mode, architecture=3510, transport_engine='udma',
                       dispatch_split=512, combine_split=512)

    def _configs(selected):
        if precision == 'bf16':
            _, fwd, _, bwd = _build_runtime_artifacts(selected)
            return fwd, bwd
        return tuple(build_mxfp8_runtime(selected, forward=value).config for value in (True, False))

    baseline = _configs(spec)
    candidate = _configs(replace(spec, schedule_policy='builder_order'))
    changed = False
    for left, right in zip(baseline, candidate):
        a, b = explain_schedule(left), explain_schedule(right)
        assert a['tasks'] == b['tasks']
        assert a['event_triggers'] == b['event_triggers']
        assert a['layout'] == b['layout']
        for first, second in zip(a['queues'], b['queues']):
            assert sorted(first['tasks']) == sorted(second['tasks'])
            if first['kind'] == 'aiv' and first['worker'] % 2:
                assert first == second
            changed |= first['tasks'] != second['tasks']
        assert serialize_runtime_config(right)
    assert changed

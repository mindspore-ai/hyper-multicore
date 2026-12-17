# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the packed PrefixSum queues without an NPU."""

import pytest

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, EVENT_PAIR_FLAG, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.mega_kda_plan import build_schedule


@pytest.mark.parametrize("heads", [32, 96])
@pytest.mark.parametrize("direction", ["forward", "gates"])
@pytest.mark.parametrize("rank", [0, 1, 2, 15])
def test_groups(heads, direction, rank):
    cfg = build_schedule(direction, 24, cp=16, rank=rank, replay=True, heads=heads)
    assert serialize_runtime_config(cfg)
    owner = {}
    for kind, indices in enumerate((cfg.cube_task_indices, cfg.vector_task_indices)):
        for idx in indices[:cfg.task_index_num[kind]]:
            task = cfg.all_tasks[idx]
            if task.task_type != TaskType.TASK_KDA_SCAN:
                continue
            lane = task.task_index
            first = task.extra_value_0
            assert first % 48 == lane >> kind
            assert task.extra_value_1 == 1 + int(first + 24 < heads)
            owner.setdefault((kind, lane), []).extend(range(first, min(heads, first + 48), 24))
    assert sorted(h for i in range(24) for h in owner[0, i]) == list(range(heads))
    for i in range(24):
        assert owner[0, i] == owner[1, i * 2] == owner[1, i * 2 + 1]
        assert owner[0, i] == list(range(i, heads, 24))


@pytest.mark.parametrize("heads", [32, 96])
def test_early_prepare(heads):
    cfg = build_schedule("gates", 24, cp=16, rank=3, replay=True, heads=heads)
    assert cfg.atomic_add_values[0] == 1
    writers = {}
    for kind, indices in enumerate((cfg.cube_task_indices, cfg.vector_task_indices)):
        completed = set()
        for idx in indices[:cfg.task_index_num[kind]]:
            task = cfg.all_tasks[idx]
            core = task.task_index >> kind
            if task.task_type == TaskType.TASK_KDA_PREPARE:
                stage = task.extra_value_1
                if heads == 32 and stage == 2 and core < 8:
                    assert task.trigger_event == EVENT_INVALID_ID
                    continue
                pair = task.extra_value_0
                event = task.trigger_event
                assert event == 16 * (1 + pair)
                completed.add(event)
                writers.setdefault(event, []).append(core)
            if task.task_type == TaskType.TASK_KDA_SCAN:
                assert task.dependency_poll_interval_us == 1
                dep = task.dependent_event
                events = [dep]
                if dep & EVENT_PAIR_FLAG:
                    pair = cfg.all_events[dep & ~EVENT_PAIR_FLAG]
                    events = [pair.first_event, pair.second_event]
                assert set(events) <= completed
                assert events == [16 * (1 + (task.extra_value_0 + 24 * i) // 2)
                                  for i in range(task.extra_value_1)]
    assert len(writers) == heads // 2
    for event, cores in writers.items():
        assert cfg.all_event_num_triggers[event] == len(cores)
        assert all(cores.count(core) == 3 for core in cores)
        pair = event // 16 - 1
        for chunks in (1, 2, 3, 16, 17, 32, 33, 64, 65):
            jobs = []
            for core in set(cores):
                if heads == 96:
                    start, stride = 0, 1
                elif 4 <= pair < 12:
                    start, stride = core % 2, 2
                else:
                    start, stride = core // 8, 3
                jobs.extend(range(start, chunks, stride))
            assert sorted(jobs) == list(range(chunks))


@pytest.mark.parametrize("heads,packed,cp,cubes,expected", [
    (32, True, 16, 24, 32), (96, True, 16, 24, 0), (32, False, 16, 24, 0),
    (32, True, 8, 24, 0), (32, True, 16, 20, 0),
])
def test_early_prepare_selection(monkeypatch, heads, packed, cp, cubes, expected):
    from types import SimpleNamespace

    from hyper_multicore.modules.mega_kda import plan
    from hyper_multicore.modules.mega_kda.graph import CP_MODE_PREFIX_SUM

    spec = SimpleNamespace(cp_size=cp, cp_rank=0, cp_mode=CP_MODE_PREFIX_SUM,
                           num_heads=heads, num_cube_cores=cubes)
    monkeypatch.setattr(plan, "schedule_for_layout", lambda *args, **kwargs: kwargs["heads"])
    for gates in (True, False):
        assert plan.forward_schedule(None, spec, gates=gates, packed=packed) == expected

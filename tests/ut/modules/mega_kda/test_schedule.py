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
"""Check paired stripes before any device launch."""
import pytest
import torch

from hyper_multicore.tasks import aimix
from hyper_multicore.tasks import mega_kda_plan as plan
from hyper_multicore.tasks.mega_kda_plan import build_schedule
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config


@pytest.mark.parametrize("cubes", [20, 23, 24])
def test_forward_workers(cubes):
    """Check phase assignments for each Cube and Vector worker."""
    cfg = build_schedule("forward", cubes)
    assert cfg.num_workers == cubes * 2
    assert cfg.task_num == 8 * cubes
    assert serialize_runtime_config(cfg) == serialize_runtime_config(build_schedule("forward", cubes))
    expected = [TaskType.TASK_KDA_PREPARE, TaskType.TASK_KDA_RECURRENCE]
    for i, queue in enumerate([cfg.cube_task_indices, cfg.vector_task_indices]):
        width = cubes * (1 + i)
        for lane in range(width):
            tasks = [cfg.all_tasks[j] for j in queue[lane:cfg.task_index_num[i]:width]]
            assert all(t.task_index == lane and t.task_split_num == width for t in tasks)
            assert all(t.trigger_event == t.dependent_event == EVENT_INVALID_ID for t in tasks)
            assert [t.task_type for t in tasks] == ([TaskType.TASK_KDA_CONV] if i else []) + expected


def test_bad_topology():
    with pytest.raises(ValueError):
        build_schedule("forward", 0)
    with pytest.raises(ValueError):
        build_schedule("forward", 24, 2, 2)


def test_inference_first_schedule_is_safe_for_training():
    """Allow training to reuse schedules and buffers first requested during inference."""
    device = torch.device("cpu", 0)
    with torch.inference_mode():
        schedule = plan.schedule_for_layout(device, "forward", 24, 1, 0, False)
        events, diagnostic = plan.reserved_buffers(device)
    assert all(not t.is_inference() for t in (schedule, events, diagnostic))
    assert schedule is plan.schedule_for_layout(device, "forward", 24, 1, 0, False)


def test_meta_schedule_skips_device_probe(monkeypatch):
    """Construct a meta schedule without consulting physical device limits."""

    def unexpected(*args: object) -> None:
        """Fail on any physical device query."""
        del args
        pytest.fail("meta tried to query device cores")

    monkeypatch.setattr(plan, "device_core_limit", unexpected)
    for direction in ("backward", "decode"):
        cfg, events = plan.launch_buffers(torch.device("meta"), direction)
        assert cfg.is_meta and events.is_meta


@pytest.mark.parametrize("direction", ["forward", "backward", "decode"])
def test_phase_only_rejects_diagnostics(monkeypatch, direction):
    cfg = build_schedule(direction, 24)
    assert cfg.diagnostic_mode == 0
    cfg.diagnostic_mode = 1
    monkeypatch.setattr(aimix, "build_runtime_config", lambda *args, **kwargs: cfg)
    with pytest.raises(ValueError, match="disabled diagnostics"):
        build_schedule(direction, 24)

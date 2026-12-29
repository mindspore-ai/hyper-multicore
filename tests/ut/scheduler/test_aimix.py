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
"""Host-only checks of static AIMIX placement independent of a specific kernel."""
import pytest

from hyper_multicore.scheduler.config import TaskAiCoreType, TaskType
from hyper_multicore.scheduler.graph import OpType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import AIMixTaskSpec, build_aimix_schedule, validate_aimix_schedule


CUBE = TaskAiCoreType.TASK_AICORE_CUBE
VECTOR = TaskAiCoreType.TASK_AICORE_VECTOR


@pytest.mark.parametrize("groups", [1, 23, 24])
def test_worker_pairing_across_partial_and_repeated_phases(groups):
    """Check worker pairing when phases recur with different participants."""
    # Synthetic descriptors only. No existing operator is switched to PHASE_ONLY.
    mixed = AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, groups)
    phases = [
        AIMixTaskSpec(TaskType.TASK_SWI_GLU, groups, VECTOR),
        mixed,
        AIMixTaskSpec(TaskType.TASK_MATMUL, groups, CUBE),
        mixed,
    ]
    cfg = build_aimix_schedule(phases, op_type=OpType.BMM)
    assert cfg.task_index_num[:2] == [3 * groups, 6 * groups]
    assert not any(cfg.task_index_num[2:])
    assert cfg.task_num == 9 * groups
    for g in range(groups):
        assert cfg.cube_task_indices[g:3 * groups:groups] == [base * groups + g for base in (2, 5, 6)]
        for lane in (2 * g, 2 * g + 1):
            indices = cfg.vector_task_indices[lane:6 * groups:2 * groups]
            assert indices == [base * groups + lane for base in (0, 3, 7)]
            assert all(cfg.all_tasks[i].task_index == lane for i in indices)
    other = build_aimix_schedule(phases, op_type=OpType.BMM)
    assert serialize_runtime_config(cfg) == serialize_runtime_config(other)


@pytest.mark.parametrize("groups", [0, -1, True, 1.5])
def test_invalid_group_count(groups):
    with pytest.raises(ValueError):
        AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, groups)


def test_reject_unsupported_tasks_and_topology():
    for task in (TaskType.TASK_TERMINATE, TaskType.TASK_BEGIN_TASK_GRAPH, 101):
        with pytest.raises(ValueError):
            AIMixTaskSpec(task, 1)
    with pytest.raises(ValueError):
        AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, 1, TaskAiCoreType.TASK_AICORE_INVALID)
    with pytest.raises(ValueError):
        build_aimix_schedule([], op_type=OpType.BMM)
    with pytest.raises(ValueError):
        build_aimix_schedule([AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, g) for g in (1, 2)], op_type=OpType.BMM)


@pytest.mark.parametrize("corrupt", [
    lambda c: c.vector_task_indices.__setitem__(0, 3),
    lambda c: c.task_index_num.__setitem__(0, 1),
    lambda c: c.task_index_num.__setitem__(2, 1),
    lambda c: setattr(c, "queue_layout", 1),
    lambda c: setattr(c, "diagnostic_mode", 1),
    lambda c: setattr(c, "ready_event", 1),
    lambda c: setattr(c.all_tasks[0], "task_index", 1),
    lambda c: setattr(c.all_tasks[0], "num_inputs", 1),
    lambda c: setattr(c.all_tasks[0], "trigger_event", 1),
])
def test_reject_corrupt_phase_only_descriptor(corrupt):
    """Reject an invalid phase descriptor before dispatch."""
    phases = [AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, 2)]
    cfg = build_aimix_schedule(phases, op_type=OpType.BMM)
    corrupt(cfg)
    with pytest.raises(ValueError, match="AIMIX"):
        validate_aimix_schedule(cfg, phases)

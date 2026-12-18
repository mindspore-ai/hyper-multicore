# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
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
    phases = [AIMixTaskSpec(TaskType.TASK_ADD_CUSTOM, 2)]
    cfg = build_aimix_schedule(phases, op_type=OpType.BMM)
    corrupt(cfg)
    with pytest.raises(ValueError, match="AIMIX"):
        validate_aimix_schedule(cfg, phases)


def test_mix_group_builder_heterogeneous_overlap_and_3way_convergence():
    from hyper_multicore.tasks.aimix import MixGroupScheduleBuilder
    b = MixGroupScheduleBuilder(num_cube_cores=8)
    ev_mix = b.alloc_event()
    ev_aic = b.alloc_event()
    ev_aiv = b.alloc_event()
    # Half cores (0..3) run MIX FwdPrepare; other half (4..7) run pure AIC FwdFinalize || pure AIV load
    c_mix, v_mix = b.add_mix_task_group([0, 1, 2, 3], TaskType.TASK_KDA_FS_FWD_PREPARE,
                                        trigger_event=ev_mix, tiling_data_offset=64)
    c_fin = b.add_cube_task_group([4, 5, 6, 7], TaskType.TASK_KDA_FS_FWD_FINALIZE,
                                  trigger_event=ev_aic, tiling_data_offset=256)
    v_aiv = b.add_vector_task_group([8, 9, 10, 11, 12, 13, 14, 15], TaskType.TASK_KDA_CONV,
                                    trigger_event=ev_aiv, tiling_data_offset=512)
    # Subsequent MIX stage on all 8 cores waits on ev_mix
    b.add_mix_task_group(list(range(8)), TaskType.TASK_KDA_FS_FWD_H,
                         dependent_event=ev_mix, tiling_data_offset=1024)
    cfg = b.finalize()
    assert len(c_mix) == 4 and len(v_mix) == 8
    assert len(c_fin) == 4 and len(v_aiv) == 8
    assert cfg.all_event_num_triggers[ev_mix] == 4 * 3  # 1 AIC + 2 AIV per core
    assert cfg.all_event_num_triggers[ev_aic] == 4
    assert cfg.all_event_num_triggers[ev_aiv] == 8
    # Serialization succeeds
    raw = serialize_runtime_config(cfg)
    assert len(raw) > 0


def test_validate_mix_pairing_rejects_deadlock_hazards():
    from hyper_multicore.scheduler.worker_queues import install_worker_queues
    from hyper_multicore.tasks.aimix import MixGroupScheduleBuilder

    # 1. Non-zero ready_depth on a MIX core must be rejected
    b = MixGroupScheduleBuilder(num_cube_cores=4)
    b.add_mix_task_group([0, 1], TaskType.TASK_KDA_FS_FWD_PREPARE, tiling_data_offset=64)
    with pytest.raises(ValueError, match="strict FIFO"):
        install_worker_queues(b.cfg, b.cubes, b.vectors, cube_ready_depth=1, vector_ready_depths=[0] * 8)
    with pytest.raises(ValueError, match="strict FIFO"):
        install_worker_queues(b.cfg, b.cubes, b.vectors, cube_ready_depth=0, vector_ready_depths=[0, 1, 0, 0, 0, 0, 0, 0])

    # 2. Candidate out-of-order pool containing a MIX task must be rejected
    mix_tid = b.cubes[0][0]
    with pytest.raises(ValueError, match="out-of-order"):
        install_worker_queues(b.cfg, b.cubes, b.vectors, candidate_tasks={mix_tid})

    # 3. Inverted MIX order between AIC and AIV must be rejected
    b2 = MixGroupScheduleBuilder(num_cube_cores=2)
    b2.add_mix_task_group([0], TaskType.TASK_KDA_FS_FWD_PREPARE, tiling_data_offset=64)
    b2.add_mix_task_group([0], TaskType.TASK_KDA_FS_FWD_H, tiling_data_offset=128)
    b2.vectors[0].reverse()
    with pytest.raises(ValueError, match="pairing mismatch"):
        install_worker_queues(b2.cfg, b2.cubes, b2.vectors)

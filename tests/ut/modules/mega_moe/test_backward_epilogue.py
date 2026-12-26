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
"""Check gradient epilogue dependencies and diagnostic coverage."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8 import execution
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.launch_contract import MAX_GRAPH_BUFFERS, RUNTIME_INPUT_COUNT
from hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert import prepare_shared_tilings
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, SharedBackwardStage
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, EVENT_PAIR_FLAG, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import worker_queue_bounds


def _assert_worker_placement_and_bindings(cfg, buffer_count, output_tasks, parallel_restore):
    schedule = explain_schedule(cfg)
    restore_workers = [queue["worker"] for queue in schedule["queues"] if queue["kind"] == "aiv"
                       and any(cfg.all_tasks[tid].task_type == TaskType.TASK_MX_RESTORE_DX for tid in queue["tasks"])]
    assert restore_workers == list(range(0, cfg.num_workers, 1 if parallel_restore else 2))
    for task in output_tasks:
        assert task.outputs[0].input_position < buffer_count


def _streamk_shared_tilings(spec):
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    backward = dict(tilings.backward)
    stage = SharedBackwardStage.DX
    backward[stage] = replace(backward[stage], native_cubes=spec.num_cube_cores)
    return replace(tilings, backward=backward)


def _assert_output_dependencies(cfg, spec, buffer_count, shared, fp32):
    """Check the events that protect backward output consumption."""
    tasks = cfg.all_tasks[:cfg.task_num]
    combine = next(task for task in tasks if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL)
    restore = [task for task in tasks if task.task_type == TaskType.TASK_MX_RESTORE_DX]
    writes = [task for task in tasks if task.task_type == TaskType.TASK_MX_WRITE_WEIGHT_GRAD]
    expected = spec.num_cube_cores * (2 if fp32 and spec.prioritize_routed else 1)
    assert [task.task_index for task in restore] == list(range(expected))
    assert all(task.task_split_num == expected for task in restore)
    assert len(writes) == (0 if fp32 else cfg.num_workers * (4 if shared else 2))
    for task in restore:
        assert task.extra_value_0 == EVENT_INVALID_ID
        if shared:
            assert task.dependent_event == (EVENT_PAIR_FLAG | combine.trigger_event)
            pair = cfg.all_events[combine.trigger_event]
            assert pair.first_event != pair.second_event == combine.trigger_event
        else:
            assert task.dependent_event == combine.trigger_event
    assert buffer_count <= MAX_GRAPH_BUFFERS
    return restore, writes


@pytest.mark.parametrize("shared", [None, "dense", "streamk"])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("prioritize_routed", [False, True])
def test_backward_epilogue_uses_receive_completion(shared, ep_size, fp32, prioritize_routed):
    """Check backward epilogue uses receive completion."""
    cubes = 32 if ep_size == 8 else 4
    spec = MegaMoeSpec(
        128, 512, 128, ep_size * 4, 2, None, ep_size * 256, ep_size, None, 0, cubes,
        precision="mxfp8", architecture=3510, dispatch_mode="pull",
        ready_depth=8 if prioritize_routed else 1, prioritize_routed=prioritize_routed,
        partial_weight_grad_dtype="float32" if fp32 else None,
        shared_intermediate_size=128 if shared else None,
        shared_stage_endpoints=("down", "dx") if shared else (None, None), fuse_backward_epilogue=True,
    )
    if shared == "streamk":
        tilings = _streamk_shared_tilings(spec)
    else:
        tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True) if shared else None
    plan = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    cfg = plan.config
    restore, writes = _assert_output_dependencies(cfg, spec, plan.buffer_count, shared, fp32)
    _assert_worker_placement_and_bindings(cfg, plan.buffer_count, restore + writes, fp32 and prioritize_routed)
    if shared == "streamk" and not fp32:
        assert plan.buffer_count > 64
    if shared and prioritize_routed:
        _check_shared_dx_schedule(plan, cfg, shared, cubes, fp32)
    if prioritize_routed and not fp32:
        _check_routed_write_join(cfg, writes)
    validate_mega_kernel_diagnostic_contract(plan.graph, cfg, RUNTIME_INPUT_COUNT)
    assert serialize_runtime_config(cfg)


def test_fp32_outputs_use_each_invocations_destinations(monkeypatch):
    """Check FP32 outputs use each invocations destinations."""
    spec = MegaMoeSpec(2, 128, 64, 4, 2, None, 8, 1, None, 0, 4,
                       precision="mxfp8", dispatch_mode="pull", shared_intermediate_size=64,
                       partial_weight_grad_dtype="float32", fuse_backward_epilogue=True)
    tilings = prepare_shared_tilings(spec, 0, "cpu", with_backward=True)
    host = build_mxfp8_runtime(spec, forward=False, shared_tilings=tilings)
    empty = torch.empty(0)
    plan = SimpleNamespace(spec=spec, backward=SimpleNamespace(host=host, gmm=empty, quant=empty, bmm=empty,
                                                               event_capacity=host.config.event_capacity))
    # pylint: disable-next=protected-access
    metadata = execution._ExecutionMetadata(plan, (2, 128), 4, torch.float32)
    workspace = SimpleNamespace(claim=Mock(), release=Mock(), prepare_event_counters=Mock(return_value=empty),
                                routed_buffer=empty, source_buffer=torch.empty((4, 128), dtype=torch.bfloat16))
    runner = execution.MXFP8Execution(SimpleNamespace(workspace=workspace))
    launch = Mock()
    monkeypatch.setattr(runner, "_launch", launch)
    monkeypatch.setattr(execution.multicore_ops, "mega_moe_unpermute_grad_out", Mock())
    hidden = torch.zeros((2, 128), dtype=torch.bfloat16)
    up = torch.empty((8, 128))
    mapping = torch.arange(4, dtype=torch.int32)
    saved = (empty, empty, empty, empty, up, empty, torch.ones((2, 2)), mapping, *(empty,) * 13)
    shapes = ((4, 128, 128), (4, 64, 128), (128, 128), (128, 64))
    roots = tuple(SimpleNamespace(logical_shape=shape, row_data=empty, row_scale=empty,
                                  col_data=empty, col_scale=empty) for shape in shapes)
    shared_slots = tuple(33 + host.shared_buffer_names.index(name) for name in ("dw1", "dw2"))
    destination_shapes = ((4 * 128, 128), *shapes[1:])
    first = tuple(torch.empty(shape, dtype=torch.float32) for shape in destination_shapes)
    second = tuple(torch.empty_like(buffer) for buffer in first)
    for targets in (first, second):
        runner.backward(hidden, saved, metadata, *roots[:2], roots[2:], weight_grad_destinations=targets)
        bindings = launch.call_args.args[0]
        assert len(bindings) == host.buffer_count
        assert [bindings[slot].data_ptr() for slot in (18, 6, *shared_slots)] == [
            destination.data_ptr() for destination in targets
        ]
    with pytest.raises(ValueError, match="require overwrite"):
        runner.backward(hidden, saved, metadata, *roots[:2], roots[2:], weight_grad_destinations=second,
                        accumulate_mask=1)


def _check_shared_dx_schedule(plan, cfg, shared, cubes, fp32):
    """Check dX ordering in primary, candidate and FIFO regions."""
    stages = [op.name for op in plan.graph.topological_sort() for _ in range(op.task_num)]
    shared_dx = "shared_dx_partial" if shared == "streamk" else "shared_dx"
    for lane in range(cubes):
        q = cfg.worker_queues[lane]
        split, fifo_begin = worker_queue_bounds(cfg, lane)
        assert stages[cfg.cube_task_indices[split - 1]] == "dx"
        primary = [stages[tid] for tid in cfg.cube_task_indices[q.begin:split]]
        candidates = [stages[tid] for tid in cfg.cube_task_indices[split:fifo_begin]]
        if fp32 or shared == "streamk":
            if shared == "dense":
                assert shared_dx in primary
                assert "shared_dw2" in candidates and "shared_dw1" in candidates
                assert fifo_begin == q.end
            else:
                first_weight = next(i for i, stage in enumerate(candidates) if stage in ("dw1", "dw2"))
                assert shared_dx in candidates[:first_weight]
        else:
            assert shared_dx not in candidates


def _check_routed_write_join(cfg, writes):
    """Require the receive join before any routed residual write."""
    join = next(task.trigger_event for task in cfg.all_tasks[:cfg.task_num]
                if task.task_type == TaskType.TASK_BEGIN_TASK_GRAPH)
    routed_writes = [task for task in writes if task.inputs[0].input_position in (6, 18)]
    assert len(routed_writes) == 2 * cfg.num_workers
    assert all((task.dependent_event, task.extra_value_0, task.extra_value_1) == (join, join, 1)
               for task in routed_writes)

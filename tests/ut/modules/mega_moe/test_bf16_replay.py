# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Check the physical BF16 replay queues and the invocation-owned activation cache."""
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore import MegaMoeRecomputeOptions
from hyper_multicore.modules.mega_moe.backends.bf16.execution import _save_replay_activations
from hyper_multicore.modules.mega_moe.backends.bf16.plan import _build_runtime_artifacts, _build_task_values
from hyper_multicore.modules.mega_moe.backends.bf16.replay import (
    _build_stage, _task_range, _worker_tasks, replay_images, save_replay_inputs,
)
from hyper_multicore.modules.mega_moe.probability_abi import ProbabilityPlane
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, RuntimeConfigC, TaskType


def _check_activation_queues(projected: RuntimeConfigC, cubes: list) -> None:
    """Activation-only replay has no transfer events or Cube work."""
    assert not cubes and not projected.ready_event and not projected.completion_event
    for task in projected.all_tasks[:projected.task_num]:
        assert task.dependent_event == EVENT_INVALID_ID
        assert task.inputs[0].input_position == 2


@pytest.mark.parametrize("arch,cores,engine", [(2201, 24, "mte"), (3510, 32, "udma")])
@pytest.mark.parametrize("dispatch", ["push", "pull"])
@pytest.mark.parametrize("pre", [False, True])
@pytest.mark.parametrize("split", [128, 512])
def test_stage_replay_preserves_physical_lanes(arch, cores, engine, dispatch, pre, split):
    """Each transfer retains its owner and each arrival gets an independent consumer."""
    spec = MegaMoeSpec(
        local_num_tokens=512, dispatch_split=split, hidden_size=512, intermediate_size=256, num_experts=40, top_k=8,
        initial_capacity_factor=1.0, receive_capacity=4096, ep_size=4, ep_group=None, rank_id=1,
        num_cube_cores=cores, architecture=arch, dispatch_mode=dispatch, apply_probs_before_fc2=pre,
        transport_engine=engine, recompute=MegaMoeRecomputeOptions(permute=True, activation=True))
    graph, config, *_ = _build_runtime_artifacts(
        spec, torch.float32, replica_pipeline=True, reserve_merge_workers=True)
    images = dict(replay_images(spec, graph, config, _build_task_values(spec)))
    assert set(images) == {"dispatch", "activation"}
    original = list(_worker_tasks(config, cores))
    for name in images:
        tasks = _task_range(graph, name)
        projected = _build_stage(spec, graph, config, name)
        queues = list(_worker_tasks(projected, cores))
        assert queues[cores:] == [[i - tasks.start for i in lane if i in tasks] for lane in original[cores:]]
        assert sum(map(len, queues)) == projected.task_num
        cubes = [projected.all_tasks[i] for lane in queues[:cores] for i in lane]
        if name == "dispatch":
            assert len(cubes) == spec.local_experts
            assert all(task.task_type == TaskType.TASK_TERMINATE for task in cubes)
            events = {task.dependent_event for task in cubes}
            assert len(events) == spec.local_experts
            tiles = spec.local_num_tokens // split
            assert len(tasks) == tiles * spec.num_experts
            for event in events:
                assert projected.all_event_num_triggers[event] == tiles * spec.ep_size
                local = sum(config.all_tasks[i].trigger_event == event for i in tasks)
                assert local == (tiles if dispatch == "push" else tiles * spec.ep_size)
            assert bool(projected.completion_event) == (dispatch == "pull")
            assert projected.ready_event == config.ready_event
            assert projected.completion_event == config.completion_event
        else:
            _check_activation_queues(projected, cubes)
            assert config.all_tasks[tasks.start].inputs[0].input_position == 7


@pytest.mark.parametrize("permute", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_activation_replay_retains_only_needed_probability_rows(permute, pre):
    """Received probability rows are needed only when X is not retransmitted."""
    planes = torch.arange(64, dtype=torch.float32).view(4, 16)
    expected = planes[ProbabilityPlane.RECEIVED, :9].clone()
    workspace = SimpleNamespace(probabilities=lambda _: SimpleNamespace(planes=planes))
    spec = SimpleNamespace(apply_probs_before_fc2=pre,
                           recompute=MegaMoeRecomputeOptions(activation=True, permute=permute))
    ctx = SimpleNamespace(plan=SimpleNamespace(spec=spec), workspace=workspace)
    saved = save_replay_inputs(ctx, 9, torch.empty(9, 256))
    planes.zero_()
    if pre and not permute:
        assert torch.equal(saved, expected)
    else:
        assert saved is None
    assert ctx.replay_capacity == 9


@pytest.mark.parametrize("permute,activation", [(True, False), (False, True), (True, True)])
def test_selective_replay_drops_optional_checkpoint_cache(permute, activation):
    """A route replay must not retain tensors which were selected for recomputation."""
    options = MegaMoeRecomputeOptions(permute=permute, activation=activation)
    spec = SimpleNamespace(recompute=options)
    assert _save_replay_activations(None, spec, None, None, None) is None

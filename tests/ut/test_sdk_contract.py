# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Client contracts shared by checkout and installed-product tests."""
from inspect import signature

import pytest

from hyper_multicore import MegaMoeExperts
from hyper_multicore.runtime import PlanWriter, task_binding
from hyper_multicore.scheduler.config import TaskAiCoreType, TaskType


def test_training_entry_points():
    """Protect the existing training call forms without freezing private class layouts."""
    constructor = signature(MegaMoeExperts)
    required = {"hidden_size": 128, "intermediate_size": 256, "num_experts": 8, "top_k": 2}
    constructor.bind(**required)
    defaults = {"ep_group": None, "precision": "bf16", "activation": None, "numerics_options": None,
                "tuning_options": None, "recompute_options": None, "shared_intermediate_size": None,
                "preset": "aiv_bound"}
    constructor.bind(**required, **defaults)
    for name, value in defaults.items():
        assert constructor.parameters[name].default == value
    forward = signature(MegaMoeExperts.forward)
    args = [None] * 4
    assert list(forward.bind(*args, expert_weights=()).arguments) == [
        "self", "hidden_states", "topk_ids", "topk_weights", "expert_weights"]
    forward.bind(*args, expert_weights=(), tokens_per_expert=None, shared_expert_weights=None,
                 weight_grad_buffers=None, routed_up_offload=None)


@pytest.mark.parametrize("entry,tasks", [
    ("HyperMegaMhc", ("MHC_POST", "MHC_NORM_CAST", "MHC_PROJECTION", "MHC_INPUT_MIX", "MHC_MAPPING", "RMS_NORM")),
    ("HyperMegaMhcGrad", ("MHC_GRAD_PREV_A_AND_MAPPING", "RMS_NORM_GRAD", "MHC_GRAD_PREV_A",
                          "MHC_GRAD_PHI_RMS", "MHC_GRAD_PREV_X_AND_POST")),
])
def test_worker_bindings_match_runtime(entry, tasks):
    """One registered lowering per historical task, with unchanged wire values and worker type."""
    cube, vector = TaskAiCoreType.TASK_AICORE_CUBE, TaskAiCoreType.TASK_AICORE_VECTOR
    writer = PlanWriter({cube: 1, vector: 2}, len(tasks), 0)
    for name in tasks:
        task = TaskType["TASK_" + name]
        core = cube if name in ("MHC_PROJECTION", "MHC_GRAD_PHI_RMS") else vector
        binding = task_binding(entry, task.name)
        assert binding == (core, task.value)
        writer.emit(*binding, 1, 16)
    assert len(writer.finalize().spans) == len(tasks)
    with pytest.raises(ValueError, match="Unknown task"):
        task_binding(entry, "TASK_TERMINATE")

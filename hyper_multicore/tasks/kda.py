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
"""Lower a KDA stage into one Cube and two paired Vector tasks per job."""

from dataclasses import dataclass

import numpy as np

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, RuntimeConfigC, TaskAiCoreType, TaskDescC, TaskSplitValue, TaskType
from hyper_multicore.scheduler.graph import OperatorNode
from hyper_multicore.tasks.task_base import FillConfig, fill_task_block


@dataclass(frozen=True)
class KdaTaskSpec(FillConfig):
    """Each job owns both vector lanes and the corresponding Cube scratch."""

    stage: TaskType

    def fill(self, cfg: RuntimeConfigC, op: OperatorNode, tsv: TaskSplitValue) -> None:
        """Emit paired indices in job order for the strided worker scheduler."""
        jobs = op.task_num // 3
        for kind, lanes, indices in (
            (TaskAiCoreType.TASK_AICORE_CUBE, 1, cfg.cube_task_indices),
            (TaskAiCoreType.TASK_AICORE_VECTOR, 2, cfg.vector_task_indices),
        ):
            count = jobs * lanes
            first = cfg.task_num
            template = TaskDescC(
                task_type=self.stage, task_aicore_type=kind, task_split_num=jobs,
                dependent_event=EVENT_INVALID_ID, trigger_event=EVENT_INVALID_ID,
            )
            block = fill_task_block(cfg, first, count, template)
            block["task_index"] = np.arange(count, dtype=np.uint32) // lanes
            queue = kind - 1
            begin = cfg.task_index_num[queue]
            indices[begin:begin + count] = range(first, first + count)
            cfg.task_index_num[queue] += count
            cfg.task_num += count

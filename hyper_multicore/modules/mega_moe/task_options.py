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
"""Task-type decoding for MegaMoE's existing 32-bit task option ABI."""
from enum import IntEnum
from typing import Any

from hyper_multicore.tasks.gmm import GroupedMatmulTaskMode
from hyper_multicore.tasks.alltoall import ShmemTaskPartition, ShmemTransferEngine, ShmemTransferOptions
from hyper_multicore.scheduler.config import ACTIVATION_TASKS, SITU_TASKS, TaskType
from hyper_multicore.tasks.activation import SwiGluClampPosition, ActivationTaskIteration
from .probability_abi import PROBABILITY_POSITION_BACKWARD, PROBABILITY_POSITION_FORWARD, ProbabilityLayout


class MegaMoeActivationWeighting(IntEnum):
    """Activation math, distinct from a transport payload with the same bit."""
    UNWEIGHTED = 0
    BEFORE_FC2 = 4


class MegaMoeTransportPayload(IntEnum):
    """Scalar traffic completing before the original token completion credit."""
    TOKENS = 0
    TOKENS_WITH_PROBABILITIES = 4
    TOKENS_WITH_PROBABILITY_GRADIENTS = 8


_ACTIVATION_MASK = int(ActivationTaskIteration.PERSISTENT_LANES | SwiGluClampPosition.AFTER_SILU
                       | MegaMoeActivationWeighting.BEFORE_FC2)
_TRANSPORT_MASK = int(ShmemTaskPartition.RUNTIME_ROWS | MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES
                      | MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS | ShmemTransferEngine.UDMA
                      | ShmemTransferOptions.DUAL_QP | ShmemTransferOptions.PAIR_LEADER
                      | ShmemTransferOptions.PAIR_FOLLOWER)
_GMM_MODES = frozenset(GroupedMatmulTaskMode)
_ACTIVATION_PORT = {TaskType.TASK_SWI_GLU: PROBABILITY_POSITION_FORWARD,
                    TaskType.TASK_SWI_GLU_GRAD: PROBABILITY_POSITION_BACKWARD,
                    TaskType.TASK_SITU_GLU: PROBABILITY_POSITION_FORWARD,
                    TaskType.TASK_SITU_GLU_GRAD: PROBABILITY_POSITION_BACKWARD}


def activation_weighting(task: Any) -> MegaMoeActivationWeighting:
    """Decode activation options only for activation tasks."""
    if task.task_type not in ACTIVATION_TASKS:
        raise ValueError("activation weighting requires an activation task")
    return MegaMoeActivationWeighting(task.extra_value_1 & 4)


def transport_payload(task: Any) -> MegaMoeTransportPayload:
    """Decode mutually exclusive transport payloads only for transfer tasks."""
    if task.task_type not in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM):
        raise ValueError("transport payload requires a SHMEM task")
    return MegaMoeTransportPayload(task.extra_value_1 & 12)


def _activation_options(task: Any) -> bool:
    """Validate activation task options and return whether routing weights are applied before FC2."""
    if task.task_type in SITU_TASKS:
        if task.extra_value_0 or task.extra_value_1 & SwiGluClampPosition.AFTER_SILU:
            raise ValueError("SiTUGLU cannot carry clipping options")
        expected = 18 if task.task_type == TaskType.TASK_SITU_GLU else 24
        if task.tiling_data_position != expected or task.tiling_data_offset != 0:
            raise ValueError("invalid SiTUGLU tiling location")
    if task.extra_value_1 & ~_ACTIVATION_MASK:
        raise ValueError(f"invalid activation flags {task.extra_value_1:#x}")
    if task.extra_value_1 & SwiGluClampPosition.AFTER_SILU and task.extra_value_0 == 0:
        raise ValueError("clamp position requires a clamp limit")
    return activation_weighting(task) == MegaMoeActivationWeighting.BEFORE_FC2


def _transport_options(task: Any) -> bool:
    """Resolve task transport flags from the bound execution specification."""
    if task.extra_value_1 & ~_TRANSPORT_MASK:
        raise ValueError(f"invalid transport flags {task.extra_value_1:#x}")
    pair_mask = int(ShmemTransferOptions.PAIR_LEADER | ShmemTransferOptions.PAIR_FOLLOWER)
    role = task.extra_value_1 & pair_mask
    dual = bool(task.extra_value_1 & ShmemTransferOptions.DUAL_QP)
    if dual and not task.extra_value_1 & ShmemTransferEngine.UDMA:
        raise ValueError('Dual-QP task requires UDMA')
    payload = transport_payload(task)
    if role:
        if (role == pair_mask or not dual or task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL
                or payload != MegaMoeTransportPayload.TOKENS or task.extra_value_1 & ShmemTaskPartition.RUNTIME_ROWS
                or task.extra_value_0 >= task.task_split_num or task.extra_value_0 == task.task_index):
            raise ValueError('Invalid paired-PUT role, partner or payload')
    if (task.task_type == TaskType.TASK_SHMEM_GET_MEM
            and payload == MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS):
        raise ValueError("GET cannot return probability gradients")
    return payload != MegaMoeTransportPayload.TOKENS


def _validate_operands(task: Any, weighted: bool, inputs: int) -> None:
    if task.num_inputs != inputs or task.num_outputs != (2 if weighted else 1):
        raise ValueError("task operands do not match its token and probability options")
    if not weighted:
        return
    layout = ProbabilityLayout.from_descriptor(task.outputs[1])
    if layout.parameter_position != _ACTIVATION_PORT.get(task.task_type, layout.parameter_position):
        raise ValueError("probability operand uses the wrong forward/backward port")


def validate_task_options(task: Any) -> None:
    """Reject unknown bits, conflicting payloads and missing auxiliary operands."""
    kind = task.task_type
    if kind == TaskType.TASK_GROUPED_MATMUL:
        if task.extra_value_1 not in _GMM_MODES or task.num_inputs != 3 or task.num_outputs != 1:
            raise ValueError("invalid grouped matmul task mode or operands")
    elif kind in ACTIVATION_TASKS:
        forward = _ACTIVATION_PORT[kind] == PROBABILITY_POSITION_FORWARD
        _validate_operands(task, _activation_options(task), 1 if forward else 2)
    elif kind in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM):
        _validate_operands(task, _transport_options(task), 4)

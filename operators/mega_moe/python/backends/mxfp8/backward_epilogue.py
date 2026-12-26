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
"""Lower rank-local MXFP8 gradient output tasks."""
from hyper_multicore.modules.mega_moe.topology import TaskSplitValue
from hyper_multicore.scheduler import (
    ComputeGraph, EVENT_INVALID_ID, OpType, OperatorNode, RuntimeConfigC, SplitSpec, TaskAiCoreType, TaskDescC,
    TaskType, TensorSpec, event_pair,
)
from ...spec import MegaMoeSpec


def append_epilogue_tasks(
    cfg: RuntimeConfigC, values: TaskSplitValue, buffer_count: int, events: dict[str, int],
    shared_events: dict[str, int], shared_slots: dict[str, int], spec: MegaMoeSpec, *,
    restore_workers: int, routed_weight_event: int | None = None,
) -> tuple[range, int, list[OperatorNode]]:
    """Queue output tasks behind the exact producers of their inputs."""
    start = index = values.pre_task_num
    mapping, dx = buffer_count, buffer_count + 1
    mask, targets = dx + 1, dx + 2
    shared_dx = shared_slots.get("dx")
    hidden, width, shared_width = spec.hidden_size, spec.intermediate_size, spec.shared_intermediate_size
    writes = [(18, "dw1", (spec.local_experts, hidden, 2 * width)),
              (6, "dw2", (spec.local_experts, width, hidden))]
    if shared_dx is not None:
        writes.extend(((shared_slots["dw1"], "shared_dw1", (2 * shared_width, hidden)),
                       (shared_slots["dw2"], "shared_dw2", (hidden, shared_width))))
    operators = []

    def _shared_event(name):
        reduction = shared_events.get(name + "_reduce")
        return reduction if reduction is not None else shared_events[name]

    def _append(name, kind, inputs, output, dependency, extra_event, extra_count, split_value, workers):
        nonlocal index
        ports = [*inputs, output]
        op = OperatorNode(name, OpType.BARRIER, inputs, [output], [port.param_position for port in ports],
                          1, SplitSpec(None, lambda _: workers), -1, None)
        op.task_num = workers
        if kind == TaskType.TASK_MX_RESTORE_DX and spec.reduction_cores:
            op.diagnostic_stage_name = "BackwardRestoreDxExpertOrder"
        operators.append(op)
        for lane in range(workers):
            task = TaskDescC()
            task.task_type = kind
            task.task_aicore_type = TaskAiCoreType.TASK_AICORE_VECTOR
            task.task_index, task.task_split_num, task.task_split_value = lane, workers, split_value
            task.dependent_event, task.trigger_event = dependency, EVENT_INVALID_ID
            task.extra_value_0, task.extra_value_1 = extra_event, extra_count
            task.num_inputs, task.num_outputs = len(inputs), 1
            for operand, port in zip(task.inputs, inputs):
                operand.input_position, operand.data_type = port.param_position, port.dtype_size
            task.outputs[0].input_position, task.outputs[0].data_type = output.param_position, output.dtype_size
            cfg.all_tasks[index] = task
            index += 1

    inputs = [TensorSpec("routed_dx", [spec.routed_slots, hidden], 13, dtype_size=2),
              TensorSpec("token_restore_indices", [spec.routed_slots], mapping, dtype_size=4)]
    combine_done = values.all_event_num
    dependency = combine_done
    if shared_dx is not None:
        inputs.append(TensorSpec("shared_dx", [spec.local_num_tokens, hidden], shared_dx, dtype_size=2))
        # The ready window must see both prerequisites before selecting the restore.
        dependency = event_pair(cfg, combine_done, _shared_event("shared_dx"), combine_done)
    output = TensorSpec("token_dx", [spec.local_num_tokens, hidden], dx, dtype_size=2)
    _append("backward_restore_dx", TaskType.TASK_MX_RESTORE_DX, inputs, output,
           dependency, EVENT_INVALID_ID, 1, spec.top_k, restore_workers)

    if spec.partial_weight_grad_dtype == "float32":
        return range(start, index), dx + 1, operators

    for weight_index in reversed(range(len(writes))):
        source, name, shape = writes[weight_index]
        if name.startswith("shared_"):
            producer_event, count = _shared_event(name), 1
        elif routed_weight_event is not None:
            producer_event, count = routed_weight_event, 1
        else:
            producer_event, count = events[name] + 1, spec.local_experts
        inputs = [TensorSpec(name + "_bf16", list(shape), source, dtype_size=2),
                  TensorSpec("grad_accumulation_mask", [1], mask, dtype_size=4)]
        output = TensorSpec(name + "_destination", list(shape), targets + weight_index, dtype_size=4)
        _append("backward_write_" + name, TaskType.TASK_MX_WRITE_WEIGHT_GRAD, inputs, output,
               producer_event, producer_event, count, 1 << weight_index, 2 * spec.num_cube_cores)
    return range(start, index), targets + len(writes), operators


def describe_epilogue(graph: ComputeGraph, operators: list[OperatorNode]) -> None:
    """Register epilogue tasks after the scheduled producer stages."""
    predecessors = [op for op in graph.topological_sort() if not op.successors]
    for op in operators:
        graph.add_op(op)
        for previous in predecessors:
            graph.add_edge(previous, op)
        predecessors = [op]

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
"""Replay only token Dispatch and input quantization on the original route."""
from dataclasses import replace
from copy import copy

from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from ...transport import transport_queues
from ...spec import MegaMoeSpec
from .graph import MXFP8Runtime, build_mxfp8_runtime


def build_input_recompute_runtime(spec: MegaMoeSpec) -> MXFP8Runtime:
    """Preserve peer FIFO, event credits and read-completion handshake from forward.

    Route counts/offsets are immutable invocation inputs. No Router or GMM runs.
    Quant workers collectively publish one completion event after all local experts.
    """
    # Event capacity fixes the physical offset of persistent protocol generations.
    # Suppress shared math without shrinking that allocation-relative layout.
    # Input column quantization does not consume routing probabilities. The main
    # backward Dispatch supplies them before activation replay/weighted gradients.
    # Keep the same workspace/event layout while avoiding a redundant scalar GET/PUT.
    full = build_mxfp8_runtime(replace(spec, apply_probs_before_fc2=False, forward_dispatch_dtype="bf16"),
                              forward=True, include_shared=False)
    cfg = copy_runtime_config(full.config)
    selected = []
    offset = 0
    for op in full.graph.topological_sort():
        if op.name in ('dispatch', 'quant_x'):
            selected.extend(full.config.all_tasks[index] for index in range(offset, offset + op.task_num))
        offset += op.task_num
    completion = 1 + spec.num_experts + 4 * spec.local_experts
    communication, quantization = [], []
    for index, task in enumerate(selected):
        cfg.all_tasks[index] = task
        if task.task_type == 143:
            # Restoration has no row-axis consumer. Two outputs mean column data + scale.
            cfg.all_tasks[index].outputs[0] = task.outputs[2]
            cfg.all_tasks[index].outputs[1] = task.outputs[3]
            cfg.all_tasks[index].num_outputs = 2
            cfg.all_tasks[index].trigger_event = completion
            quantization.append(index)
        else:
            communication.append(index)
    cfg.all_event_num_triggers[completion] = len(quantization)
    end = len(selected)
    cfg.all_tasks[end] = full.config.all_tasks[full.config.task_num]
    cfg.all_tasks[end].dependent_event = completion
    cfg.all_tasks[end].trigger_event = completion + 1
    cfg.all_event_num_triggers[completion + 1] = 1
    cfg.task_num = end
    cfg.task_index_num[0], cfg.task_index_num[1] = 0, end + 1
    for index in range(end + 1):
        cfg.vector_task_indices[index] = index
    # Reconfigure transport from unpaired source descriptors. The full forward
    # lowering may have paired task indices that are no longer valid after pruning.
    for index in communication:
        cfg.all_tasks[index].extra_value_1 &= ~(32 | 64 | 128)
        cfg.all_tasks[index].extra_value_0 = 0
    vectors = transport_queues(cfg, spec, [*communication, end])
    for index in quantization:
        lane = 2 * (cfg.all_tasks[index].task_index % spec.num_cube_cores)
        vectors[lane].append(index)
    cfg = install_worker_queues(cfg, [[] for _ in range(spec.num_cube_cores)], vectors,
                                vector_ready_depths=[spec.ready_depth or 0] * (2 * spec.num_cube_cores))
    graph = ComputeGraph()
    for name in ('dispatch', 'quant_x'):
        op = copy(full.graph.get_op(name))
        op.predecessors, op.successors = [], []
        if name == 'quant_x':
            op.outputs = op.outputs[2:]
            op.param_positions = [x.param_position for x in (*op.inputs, *op.outputs)]
        graph.add_op(op)
    graph.add_edge('dispatch', 'quant_x')
    return replace(full, graph=graph, config=cfg)

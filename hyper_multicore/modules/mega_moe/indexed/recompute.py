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
from copy import copy
from dataclasses import replace

from hyper_multicore.modules.mega_moe.formats import scaled
from hyper_multicore.scheduler.graph import ComputeGraph, TensorSpec
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from hyper_multicore.tasks.quantization_mxfp8 import MX_QUANT_TASK, MxQuantAxes
from hyper_multicore.tasks.utils import make_tensor_desc
from ..probability_abi import MX_PROBABILITY_POSITION_FORWARD
from ..transport import transport_queues
from ..spec import MegaMoeSpec, is_indexed_joint
from ..numerics import SwiGLUParameters
from .graph import MXFP8Runtime, build_mxfp8_runtime
from .vector_schedule import _worker_layout


def _restore_columns(task, completion, scale):
    """Keep the two column outputs and consume the transported row scale when present."""
    task.outputs[0], task.outputs[1] = task.outputs[2], task.outputs[3]
    task.num_outputs = 2
    task.trigger_event = completion
    if scale is not None:
        task.inputs[3] = task.inputs[2]
        task.inputs[2] = task.inputs[1]
        task.inputs[1] = make_tensor_desc(input_position=scale.param_position, data_type=1, shape=scale.shape)
        task.inputs[0].data_type = 1
        task.num_inputs = 4


def _replay_graph(forward, scale):
    """Expose the same column-only contract to diagnostics and queue composition."""
    dispatch = copy(forward.get_op('dispatch'))
    quant = copy(forward.get_op('quant_x'))
    dispatch.predecessors, dispatch.successors = [], []
    quant.predecessors, quant.successors = [], []
    if scale is not None:
        source, received = copy(dispatch.inputs[1]), copy(dispatch.outputs[0])
        source.dtype_size = received.dtype_size = 1
        dispatch.inputs = [dispatch.inputs[0], source, *dispatch.inputs[2:]]
        dispatch.outputs = [received]
        quant.inputs = [received, scale, *quant.inputs[1:]]
        quant.diagnostic_name = 'RequantizeXCol'
    quant.outputs = quant.outputs[2:]
    quant.param_positions = [x.param_position for x in (*quant.inputs, *quant.outputs)]
    graph = ComputeGraph()
    graph.add_op(dispatch).add_op(quant).add_edge('dispatch', 'quant_x')
    return graph


def _replay_queues(cfg, spec, full, end, communication, quantization, replica):
    """Retain replica peer order or reconstruct the ordinary unpaired transfer queues."""
    if replica:
        # Dispatch and quant_x are the forward prefix. Preserve both guest
        # pieces, home split markers and the owner of each peer FIFO.
        _, queues, _, _ = _worker_layout(full.config, spec.num_cube_cores)
        for index in quantization:
            cfg.all_tasks[index].extra_value_1 = MxQuantAxes.COLUMN
        return [[end if tid == full.config.task_num else tid for tid in queue
                 if tid < end or tid == full.config.task_num] for queue in queues]
    # Reconfigure transport from unpaired source descriptors. The full forward
    # lowering may have paired task indices that are no longer valid after pruning.
    for index in communication:
        cfg.all_tasks[index].extra_value_1 &= ~(32 | 64 | 128)
        cfg.all_tasks[index].extra_value_0 = 0
    vectors = transport_queues(cfg, spec, [*communication, end])
    for index in quantization:
        lane = 2 * (cfg.all_tasks[index].task_index % spec.num_cube_cores)
        vectors[lane].append(index)
    return vectors


def build_input_recompute_runtime(spec: MegaMoeSpec, *, replica_forward: MXFP8Runtime | None = None) -> MXFP8Runtime:
    """Preserve peer FIFO, event credits and read-completion handshake from forward.

    Route counts/offsets are immutable invocation inputs. No Router or GMM runs.
    Quant workers collectively publish one completion event after all local experts.
    """
    # Event capacity fixes the physical offset of persistent protocol generations.
    # Suppress shared math without shrinking that allocation-relative layout.
    # Input column quantization does not consume routing probabilities. The main
    # backward Dispatch supplies them before activation replay/weighted gradients.
    # Keep the same workspace/event layout while avoiding a redundant scalar GET/PUT.
    # The X-only replay has no activation and never sends probabilities.
    if is_indexed_joint(spec):
        spec = replace(spec, indexed_joint=False, activation_parameters=SwiGLUParameters())
    full = replica_forward or build_mxfp8_runtime(
        replace(spec, apply_probs_before_fc2=False, forward_dispatch_dtype="bf16"), forward=True, include_shared=False)
    cfg = copy_runtime_config(full.config)
    scale = None
    if scaled(spec.input_replay_dtype):
        # Reuse the unused row-scale output slot for the incoming Dispatch scale.
        slot = full.graph.get_op('quant_x').outputs[1].param_position
        scale = TensorSpec('received_scale', [spec.receive_capacity, spec.hidden_size // 64, 2], slot, dtype_size=1)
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
        if task.task_type == MX_QUANT_TASK:
            _restore_columns(cfg.all_tasks[index], completion, scale)
            quantization.append(index)
        else:
            if scale is not None:
                cfg.all_tasks[index].inputs[1].data_type = cfg.all_tasks[index].outputs[0].data_type = 1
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
    vectors = _replay_queues(cfg, spec, full, end, communication, quantization, replica_forward is not None)
    cfg = install_worker_queues(cfg, [[] for _ in range(spec.num_cube_cores)], vectors,
                                vector_ready_depths=[spec.ready_depth or 0] * (2 * spec.num_cube_cores))
    graph = _replay_graph(full.graph, scale)
    count = MX_PROBABILITY_POSITION_FORWARD if replica_forward is not None else full.buffer_count
    return replace(full, graph=graph, config=cfg, buffer_count=count)

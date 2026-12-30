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
"""Compose forward/backward expert DAGs from standard MX mathematical tasks."""
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import chain
import struct
from typing import Any

from hyper_multicore.modules.mega_moe.numerics import SiTUGLUParameters, validate_mxfp8_activation
from hyper_multicore.scheduler.config import (ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, TaskAiCoreType,
    TaskDescC, TaskSplitValue, TaskType,
    event_pair, init_task_split_value, configure_ready_handshake, validate_runtime_config)
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode, OpType, TensorSpec, SplitSpec, TensorEffect
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.scheduler import revise_task_queue
from hyper_multicore.tasks.alltoall import AllToAllFillConfig, AllToAllType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TASK_TYPE, Mxfp8GmmFillConfig, serialize_mx_gmm_descriptors
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_ACTIVATION_SITU_GLU, MX_ACTIVATION_SITU_GLU_PIECEWISE, MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK,
    Mxfp8QuantFillConfig, serialize_mx_quant_descriptors)
from hyper_multicore.tasks.activation import encode_activation_bound
from hyper_multicore.tasks.swiglu_mxfp8 import Mxfp8SwiGLUFillConfig
from hyper_multicore.tasks.utils import add_dynamic_data, add_terminate, advance_tsv_vector_only
from ..formats import operands, scaled
from ..transport import replay_transfer_flags, transport_schedule
from ..spec import MegaMoeSpec, is_indexed_joint, staged_event_layout
from .backward_epilogue import append_epilogue_tasks, describe_epilogue
from .launch_contract import INDEXED_INPUT_REPLAY, ROUTE_OPERANDS, MxRowPlan, replay_operands
from .probability import probability_positions, declare_mx_probability_transport
from ..probability_abi import MX_REPLICA_POSITION_FORWARD, MX_REPLICA_POSITION_BACKWARD
from ..probability import probability_stride
from .shared_expert import SharedMatmulTilings, add_shared_expert, fill_shared_expert, reuse_source_rows
from .token_wave import (TOKEN_WAVE_GMM_TILE, serialize_token_wave_plan, token_wave_dispatch_table,
                         uses_wave_input_replay)
from ..schedule import TOKEN_WAVE, configure_expert_queues


@dataclass
class _MXTaskValues(TaskSplitValue):
    compute_stages: int = 4
    replay_events: int = 0

    @property
    def all_event_num(self) -> int:
        """Count the dispatch and per-expert compute events."""
        return 1 + self.all_expert_num + self.compute_stages * self.single_rank_expert_num + self.replay_events


def _has_tn_fence(cfg, group, cubes):
    """Each TN completion comes only from this expert and projection."""
    if len(group) != cubes or len(set(group)) != 1 or not 0 < group[0] < len(cfg.all_event_num_triggers):
        return False
    return cfg.all_event_num_triggers[group[0]] == cubes


def _mx_gradient_ready_events(cfg: Any, experts: int, cubes: int, *, indexed=False) -> tuple:
    """Read the full-K producer fences from the actual FP32 TN tasks."""
    guest = 40 if indexed else 38
    projections = {6: 0, guest: 0, 18: 1, guest + 1: 1}
    events = [[[] for _ in range(experts)] for _ in range(2)]
    for task in cfg.all_tasks[:cfg.task_num]:
        if task.task_type != MX_GMM_TASK_TYPE:
            continue
        position = task.outputs[0].input_position
        if position in projections:
            events[projections[position]][task.task_index // cubes].append(task.trigger_event)
    if any(not _has_tn_fence(cfg, group, cubes) for projection in events for group in projection):
        raise ValueError("FP32 return must wait for every TN Cube producer")
    return tuple(tuple(group[0] for group in projection) for projection in events)


@dataclass(frozen=True)
class MXFP8Runtime:
    """Package a generated MX graph and its runtime side records."""
    graph: ComputeGraph
    config: Any
    gmm_descriptors: bytes
    quant_descriptors: bytes
    buffer_count: int
    bmm_descriptors: bytes = b""
    transport_schedule: str = ''
    native_operator: str = 'HyperMegaMoeMxfp8'
    shared_buffer_names: tuple[str, ...] = ()
    shared_scratch_bytes: int = 0
    shared_rows: int | None = None
    wave_descriptor: bytes = b""
    combine_event: int = 0
    source_quant_event: int = 0
    gradient_ready_events: tuple[tuple[int, ...], ...] = ()
    row_plan: MxRowPlan = MxRowPlan()
    replica_replay: bool = False
    save_x_columns: bool = False


def _backward_stages(spec):
    """Include the activation replay credit when reserving backward event slots."""
    return 7 if spec.recompute.activation else 6


def backward_replay_events(spec: MegaMoeSpec) -> tuple[int, int]:
    """Keep the dY row credit after the two handshake lines and all X replay credits."""
    last = 1 + spec.num_experts + _backward_stages(spec) * spec.local_experts
    dispatch_base = last + 3 + 2 * ATOMIC_ADD_VALUE_LEN
    return dispatch_base, dispatch_base + spec.num_experts + spec.local_experts


def bind_source_rows(spec, cfg, event, plan: MxRowPlan, tiles=0):
    """A dedicated Ready leader does not contribute to the source row events."""
    leader = (spec.dispatch_mode == 'push' or plan.route_event) and spec.ep_size > 1 and spec.num_cube_cores > 1
    workers = spec.num_cube_cores * (2 if plan.shared_x_event else 1) - int(leader)
    cfg.all_event_num_triggers[event] = workers
    for offset in range(tiles):
        cfg.all_event_num_triggers[plan.shared_x_event + offset] = workers


def replay_row_plan(spec, cfg, slot, ready):
    # Full shared replay already produced local row data. Only remote Pull still needs packing.
    if spec.recompute.shared == "full" and (spec.dispatch_mode == 'push' or spec.ep_size == 1):
        ready = 0
    else:
        cfg.all_event_num_triggers[ready] = spec.num_cube_cores
    return MxRowPlan(replay_slot=slot, replay_ready=ready)


def _wave_replay_specs(spec, slot):
    """Match the token-major sources and expert-major destinations of _mx_replay_buffers."""
    t, h, capacity = spec.local_num_tokens, spec.hidden_size, spec.receive_capacity
    layout = (
        ('receive', [capacity, h], 1),
        ('source', [t, h], 1),
        ('received_scale', [capacity, h // 64, 2], 1),
        ('source_scale', [t, h // 64, 2], 1),
        ('hidden', [t, h], 2),
        ('mapping', [spec.routed_slots], 4),
        ('packed_scale', [spec.routed_slots, h // 64, 2], 1),
    )
    return {index: TensorSpec('replay_' + name, shape, index, dtype_size=size)
            for index, (name, shape, size) in enumerate(layout[:replay_operands(spec)], slot)}


def declare_received_scale(dispatch, scale, mode):
    received = ('received_scale',)
    effect = TensorEffect(scale, writes=received if mode == 'pull' else (),
                          remote_writes=received if mode == 'push' else (),
                          completion='token_and_scalar')
    dispatch.tensor_effects = (*dispatch.tensor_effects, effect)


def _add_compute(graph: ComputeGraph, name: str, specs: dict[int, TensorSpec],
                 inputs: list[int], outputs: list[int], fill: Any, workers: int,
                 op_type: OpType = OpType.GMM, *, diagnostic_parameter_position=None) -> None:
    graph.add_op(OperatorNode(
        name=name, op_type=op_type, inputs=[specs[index] for index in inputs],
        outputs=[specs[index] for index in outputs], param_positions=inputs + outputs,
        split_value=1, split_spec=SplitSpec(
            split_inputs=None, split_output_dims=[0] * len(outputs),
            task_num_fn=lambda tsv: tsv.single_rank_expert_num * workers,
        ), tiling_position=-1, fill_config=fill, diagnostic_parameter_position=diagnostic_parameter_position,
    ))


def _add_transport(graph: ComputeGraph, specs: dict[int, TensorSpec], *, forward: bool,
                   dispatch_split: int, combine_split: int, quantize_source: bool) -> None:
    """Add dispatch and combine tasks using the shared transport contract."""
    source, target, size, destination = (13, 14, 15, 12) if forward else (14, 15, 16, 13)
    payload = 11 if forward else 12
    _add_transfer(graph, specs, 'dispatch', [1, 2, 3, 4], (16 if forward else 20) if quantize_source else 0,
                  dispatch_split, AllToAllType.DISPATCH)
    _add_transfer(graph, specs, 'combine', [source, payload, target, size], destination,
                  combine_split, AllToAllType.COMBINE)


def _add_transfer(graph, specs, name, inputs, output, split, kind):
    event_group = specs[1].shape[0] if kind == AllToAllType.DISPATCH else 1
    graph.add_op(OperatorNode(
        name=name, op_type=OpType.ALLTOALL, inputs=[specs[index] for index in inputs],
        outputs=[specs[output]], param_positions=inputs + [output], split_value=split,
        split_spec=SplitSpec(split_inputs=None, split_output_dims=[0],
                             task_num_fn=lambda tsv: tsv.all_expert_num * ((tsv.seq_size + split - 1) // split)),
        tiling_position=-1, fill_config=AllToAllFillConfig(moe_type=kind, advance='vector', event_group=event_group),
    ))


def _set_dynamic_mx_buffers(result, spec, forward, replica):
    """Bind transport buffer sizes and the payload roles that use dynamic rows."""
    # Only the transport worker uses dynamic tensor offsets. MX tasks
    # resolve token and packed-scale ranges directly from the live group list.
    result[0].is_dynamic = True
    transport_dtype = spec.forward_dispatch_dtype if forward else spec.backward_dispatch_dtype
    if scaled(transport_dtype):
        result[16 if forward else 20].is_dynamic = True
        result[17 if forward else 21].shape = [spec.receive_capacity, spec.hidden_size // 64, 2]
        result[2].dtype_size = 1
    payload = 11 if forward else 12
    result[payload].is_dynamic, result[payload].tensor_type = True, 1
    if (spec.apply_probs_before_fc2 or is_indexed_joint(spec)) and not replica:
        position, origin = probability_positions(forward)
        result[position].shape, result[position].dtype_size = [4, probability_stride(spec)], 4
        result[origin].shape, result[origin].dtype_size = [spec.routed_slots, spec.intermediate_size], 2


def _routed_buffer_count(spec, forward, replica):
    """Reserve the guest operands between routed and shared tasks."""
    position, _ = probability_positions(forward)
    if replica:
        position = MX_REPLICA_POSITION_FORWARD if forward else MX_REPLICA_POSITION_BACKWARD
    count = position + 2 * (spec.apply_probs_before_fc2 or is_indexed_joint(spec))
    if spec.indexed_home_experts:
        count += (5 + 3 * spec.fuse_route_metadata) if forward else 8
    return count


def _buffer_specs(spec: MegaMoeSpec, forward: bool, *, replica: bool = False) -> dict[int, TensorSpec]:
    """Define logical buffer positions for the selected MX graph direction."""
    h, width, rows, experts = spec.hidden_size, spec.intermediate_size, spec.routed_slots, spec.local_experts
    count = _routed_buffer_count(spec, forward, replica)
    result = {index: TensorSpec(f'buffer_{index}', [rows, h], index, dtype_size=1) for index in range(count)}
    ordinary = ({0: h, 2: h, 7: 2 * width, 11: h, 12: h} if forward
                else {0: h, 2: h, 6: h, 8: width, 9: 2 * width, 12: h, 13: h, 18: 2 * width})
    for index, columns in ordinary.items():
        result[index].shape, result[index].dtype_size = [rows, columns], 2
    if not forward and spec.partial_weight_grad_dtype == "float32":
        for index in (6, 18):
            result[index].dtype_size = 4
    metadata = ([1, 3, 13, 14] if forward else [1, 3, 14, 15])
    sizes = [4, 15] if forward else [4, 16]
    for index in metadata + sizes:
        result[index].shape = [spec.num_experts]
        result[index].dtype_size = 4 if index in sizes else 8
    for index in ([6, 10] if forward else [19]):
        result[index].shape, result[index].dtype_size = [experts], 8
    _set_dynamic_mx_buffers(result, spec, forward, replica)
    return result


def _add_wave_replay(graph, specs, spec, quant):
    """Route X independently unless both Pull payloads share the BF16 receive buffer."""
    h = spec.hidden_size
    quantized = scaled(spec.input_replay_dtype)
    if quantized:
        receive = len(specs)
        source = receive + 1
        specs.update(_wave_replay_specs(spec, receive))
    elif spec.dispatch_mode == 'push':
        receive = len(specs)
        source = receive + 1
        specs[receive] = TensorSpec('replay_receive', [spec.receive_capacity, h], receive, dtype_size=2)
        specs[source] = TensorSpec('replay_source', [spec.local_num_tokens, h], source, dtype_size=2)
    else:
        receive, source = operands(spec).replay_port, 13
    graph.get_op('combine').fill_config.advance = 'vector_only'
    _add_transfer(graph, specs, 'restore_input_dispatch', [1, source, 3, 4], receive,
                  spec.dispatch_split, AllToAllType.DISPATCH)
    inputs = [receive, receive + 2] if quantized else [receive]
    quant('restore_input_quant', MX_QUANT_TASK, h, inputs, [17, 30], first=True)
    if quantized:
        graph.get_op('restore_input_quant').diagnostic_name = 'RequantizeXCol'
        declare_received_scale(graph.get_op('restore_input_dispatch'), specs[receive + 2], spec.dispatch_mode)
    elif receive == 0 and not scaled(spec.backward_dispatch_dtype):
        graph.add_edge('quant_dy', 'restore_input_dispatch')
    graph.add_edge('restore_input_dispatch', 'restore_input_quant')
    graph.add_edge('restore_input_quant', 'dw1')
    return receive if quantized else 0


def _combine_path(predecessors: dict[str, str]) -> tuple[str, ...]:
    """Return the compute stages that produce the routed Combine payload."""
    path = []
    stage = predecessors['combine']
    while stage != 'dispatch':
        path.append(stage)
        stage = predecessors[stage]
    return tuple(reversed(path))


def _fill_dx_join(cfg, values, count, event_bases):
    """Keep per-expert fences live while joining all producers of the shared tail."""
    experts = values.single_rank_expert_num
    stages = ("dx", "dw2", "dw1") if count == 3 * experts else ("dx",)
    if count != len(stages) * experts:
        raise ValueError("Unexpected routed join width")
    # Terminate uses all_event_num + 1 and the ready handshake starts at +3.
    event = values.all_event_num + 2
    begin = values.pre_task_num
    for expert in range(count):
        task = TaskDescC()
        task.task_type = TaskType.TASK_BEGIN_TASK_GRAPH
        task.task_aicore_type = TaskAiCoreType.TASK_AICORE_VECTOR
        task.task_index, task.task_split_num, task.task_split_value = expert, count, 1
        stage, slot = divmod(expert, experts)
        task.dependent_event = event_bases[stages[stage]] + slot + 1
        task.trigger_event = event
        cfg.all_tasks[begin + expert] = task
        cfg.vector_task_indices[values.pre_vector_task_num + expert] = begin + expert
    cfg.all_event_num_triggers[event] = count
    cfg.task_index_num[1] += count
    advance_tsv_vector_only(values, count)
    return event, range(begin, begin + count)


def _declare_forward_experts(quant, gmm, h, width, capacity, quantize_source, save_x_columns):
    """Declare the forward expert path through GMM, activation and Combine."""
    predecessors = {}
    if not quantize_source:
        quant('quant_x', MX_QUANT_TASK, h, [0], [16, 17, 18, 19], first=True)
        predecessors['quant_x'] = 'dispatch'
    elif save_x_columns:
        # FC1 reads the received rows independently. Only backward dW1 needs these columns.
        quant('requantize_x_col', MX_QUANT_TASK, h, [16, 17], [18, 19], first=True)
        predecessors['requantize_x_col'] = 'dispatch'
    gmm('up', 'NN', (capacity, 2 * width, h), [16, 5], 7, (17, 23), first=quantize_source)
    quant('swiglu_quant', MX_SWIGLU_TASK, width, [7], [8, 20, 21, 22])
    gmm('down', 'NN', (capacity, h, width), [8, 9], 11, (20, 24))
    predecessors.update(up='dispatch' if quantize_source else 'quant_x',
                        swiglu_quant='up', down='swiglu_quant', combine='down')
    return predecessors


def _declare_backward_experts(graph, spec, quant, gmm, h, width, capacity, requantize_dy, independent_activation):
    """Declare the dX path and weight gradients, including activation replay dependencies."""
    if requantize_dy:
        quant('quant_dy', MX_QUANT_TASK, h, [20, 21], [22, 23], first=True)
        graph.get_op('quant_dy').diagnostic_name = 'RequantizeDyCol'
    else:
        quant('quant_dy', MX_QUANT_TASK, h, [0], [20, 21, 22, 23], first=True)
    if spec.recompute.activation:
        quant('restore_activation', MX_SWIGLU_TASK, width, [9], [5, 24],
               first=(independent_activation or requantize_dy) and spec.apply_probs_before_fc2)
    gmm('dw2', 'TN', (width, h, capacity), [5, 22], 6, (24, 23))
    gmm('da', 'NT', (capacity, width, h), [20, 7], 8, (21, 25), first=requantize_dy)
    quant('swiglu_grad_quant', MX_SWIGLU_GRAD_TASK, 2 * width, [9, 8], [10, 26, 27, 28])
    gmm('dw1', 'TN', (h, 2 * width, capacity), [17, 27], 18, (30, 28))
    gmm('dx', 'NT', (capacity, h, 2 * width), [10, 11], 12, (26, 29))
    input_ready = 'restore_activation' if spec.recompute.activation else 'quant_dy'
    predecessors = {'quant_dy': 'dispatch', 'dw2': input_ready,
                    'da': 'dispatch' if requantize_dy else 'quant_dy' if independent_activation else input_ready,
                    'swiglu_grad_quant': 'da', 'dw1': 'swiglu_grad_quant',
                    'dx': 'swiglu_grad_quant', 'combine': 'dx'}
    if spec.recompute.activation:
        if not independent_activation or spec.apply_probs_before_fc2:
            predecessors['restore_activation'] = (
                'dispatch' if independent_activation or requantize_dy else 'quant_dy'
            )
    return predecessors


def _describe_routed_tensor_effects(graph, spec, specs, forward, quantize_source):
    """Describe probability access and indexed scale writes for these graph operators."""
    if is_indexed_joint(spec):
        declare_mx_probability_transport(graph, spec, forward=forward, dispatch_only=True)
    if spec.apply_probs_before_fc2:
        declare_mx_probability_transport(graph, spec, forward=forward)
        position, origin = probability_positions(forward)
        for name in (('swiglu_quant',) if forward else
                     (('restore_activation', 'swiglu_grad_quant') if spec.recompute.activation else
                      ('swiglu_grad_quant',))):
            is_gradient = name == 'swiglu_grad_quant'
            graph.get_op(name).tensor_effects = (
                TensorEffect(specs[position], ('received_p',),
                             ('received_dp',) if is_gradient else ()),
                TensorEffect(specs[origin], ('unweighted_activation',) if is_gradient else (),
                             () if is_gradient else ('unweighted_activation',)),
            )
    if quantize_source:
        declare_received_scale(graph.get_op('dispatch'), specs[17 if forward else 21], spec.dispatch_mode)


def _connect_routed_backward(graph, spec, routed_names, forward, wave_rows,
                             independent_activation, requantize_dy, overlap_weights):
    """Attach extra activation dependencies and whole-expert dX completion."""
    if independent_activation:
        routed_names.add('restore_activation')
    if spec.recompute.activation and not forward and (independent_activation or requantize_dy):
        graph.add_edge('quant_dy', 'dw2')
        if spec.apply_probs_before_fc2:
            graph.add_edge('restore_activation', 'swiglu_grad_quant')
    if not forward and wave_rows is None:
        # The indexed return worker needs one full-K fence per projection and
        # expert. A vector credit joins each of them without replacing the fence.
        width = 3 if overlap_weights and spec.indexed_home_experts else 1
        split = SplitSpec(None, task_num_fn=lambda tsv: width * tsv.single_rank_expert_num)
        join_name = 'routed_cube_done' if overlap_weights else 'routed_dx_done'
        join = OperatorNode(join_name, OpType.BARRIER, [], [], [], 1, split, -1, None)
        graph.add_op(join).add_edge('dx', join)
        if overlap_weights:
            for stage in ('dw1', 'dw2'):
                graph.add_edge(stage, join)
        routed_names.add(join.name)


def _bind_indexed_guest(fill, home, forward, name):
    """Keep the preweighted ports fixed. The guest bank precedes any shared or replay operands."""
    if fill.layout == 'TN':
        fill.guest_output = (home, 40 if name == 'dw2' else 41)
        fill.prezeroed_output = True
    else:
        base = 29 if forward else 35
        port = base if name in ('up', 'dx') else base + 2
        fill.guest_weights = (home, port, port + 1, base + 4)


def _joint_situ_params_bits(activation) -> int:
    """Pack SiTUGLU parameters into uint64 (<ff) for indexed joint execution."""
    if isinstance(activation, SiTUGLUParameters):
        # A negative first word selects the piecewise SiTU kernel.
        gate = -activation.beta if activation.piecewise else activation.beta
        lo, hi = struct.unpack("<II", struct.pack("<ff", gate, max(0.0, activation.linear_beta)))
        return lo | (hi << 32)
    return 0


def _populate_routed_graph(graph, spec, specs, gmms, quants, clamp_bits, forward, quantize_source,
                           requantize_dy, wave_replay, overlap_weights, independent_activation, save_x_columns):
    """Build the routed DAG while preserving tensor slots and runtime ordering."""
    wave_rows = spec.compute_split
    h, width, capacity, cubes = spec.hidden_size, spec.intermediate_size, spec.receive_capacity, spec.num_cube_cores
    vectors = 2 * cubes if wave_rows is None else cubes
    glist, gtable, qtable = (6, 25, 26) if forward else (19, 31, 32)

    def _quant(name, kind, columns, inputs, outputs, first=False):
        if kind == MX_QUANT_TASK:
            fill = Mxfp8QuantFillConfig(kind, columns, vectors, first, quants)
        else:
            situ_bits = _joint_situ_params_bits(spec.activation_parameters) if is_indexed_joint(spec) else 0
            piecewise = (not is_indexed_joint(spec)
                         and getattr(spec.activation_parameters, "piecewise", False))
            variant = (MX_ACTIVATION_SITU_GLU if situ_bits
                       else MX_ACTIVATION_SITU_GLU_PIECEWISE if piecewise else False)
            fill = Mxfp8SwiGLUFillConfig(
                kind, columns, vectors, first, quants, clamp_bits,
                dense_swiglu_grad=variant,
                probability_stride=situ_bits,
            )
        if spec.apply_probs_before_fc2 and kind != MX_QUANT_TASK:
            fill.probability_position, fill.origin_position = probability_positions(forward)
            fill.probability_stride = probability_stride(spec)
        _add_compute(graph, name, specs, inputs + [glist, qtable], outputs, fill, vectors,
                     {MX_QUANT_TASK: OpType.QUANTIZE, MX_SWIGLU_TASK: OpType.SWIGLU_QUANT,
                      MX_SWIGLU_GRAD_TASK: OpType.SWIGLU_GRAD_QUANT}[kind])

    def _gmm(name, layout, dims, inputs, output, scales, first=False):
        fill = Mxfp8GmmFillConfig(
            layout, *dims, *scales, cubes, gmms,
            tile=TOKEN_WAVE_GMM_TILE if wave_rows is not None else None, first=first,
            eoi_weights=(spec.architecture == 2201 and not operands(spec).uses_scales
                         and isinstance(spec.activation_parameters, SiTUGLUParameters)
                         and spec.activation_parameters.piecewise
                         and spec.expert_weight_layout == "EOI" and not is_indexed_joint(spec)),
        )
        if spec.indexed_home_experts:
            _bind_indexed_guest(fill, spec.indexed_home_experts, forward, name)
        _add_compute(graph, name, specs, inputs + [glist, gtable], [output], fill, cubes,
                     diagnostic_parameter_position=(fill.diagnostic_parameter_position
                                                    if spec.indexed_home_experts else None))

    if forward:
        predecessors = _declare_forward_experts(_quant, _gmm, h, width, capacity, quantize_source, save_x_columns)
    else:
        predecessors = _declare_backward_experts(
            graph, spec, _quant, _gmm, h, width, capacity, requantize_dy, independent_activation,
        )
    for stage, predecessor in predecessors.items():
        graph.add_edge(predecessor, stage)
    routed_names = {'dispatch', *predecessors}
    replay_slot = 0
    if wave_replay:
        replay_slot = _add_wave_replay(graph, specs, spec, _quant)
        routed_names.update(('restore_input_dispatch', 'restore_input_quant'))
    _connect_routed_backward(
        graph, spec, routed_names, forward, wave_rows, independent_activation, requantize_dy, overlap_weights,
    )
    return predecessors, routed_names, replay_slot


def _fill_routed_graph(cfg, values, spec, routed_ops, independent_activation):
    """Lower the routed task graph, joining independent credits before their consumers."""
    task_starts = {}
    event_bases = {}
    dx_join, dx_join_tasks = EVENT_INVALID_ID, range(0)
    combine_vector_begin = 0
    for op in routed_ops:
        task_starts[op.name] = values.pre_task_num
        if op.name == 'combine':
            combine_vector_begin = values.pre_vector_task_num
        if op.op_type == OpType.BARRIER:
            dx_join, dx_join_tasks = _fill_dx_join(cfg, values, op.task_num, event_bases)
            continue
        if op.predecessors:
            values.pre_pre_event_num = event_bases[op.predecessors[0].name]
        event_bases[op.name] = values.pre_event_num
        op.fill_config.fill(cfg, op, values)
        if independent_activation and op.name == 'restore_activation' and not op.predecessors:
            for tid in range(task_starts[op.name], values.pre_task_num):
                cfg.all_tasks[tid].dependent_event = EVENT_INVALID_ID
        if len(op.predecessors) == 2:
            workers = op.task_num // spec.local_experts
            second_base = event_bases[op.predecessors[1].name] + 1
            for expert in range(spec.local_experts):
                start = task_starts[op.name] + expert * workers
                task = cfg.all_tasks[start]
                ready = event_pair(cfg, task.trigger_event, task.dependent_event, second_base + expert)
                for tid in range(start, start + workers):
                    cfg.all_tasks[tid].dependent_event = ready
    return task_starts, event_bases, dx_join, dx_join_tasks, combine_vector_begin


def _pace_joint_weight_gradients(cfg, spec, stages, starts):
    """Keep TN workers within a short expert window after the routed dX join."""
    if not (is_indexed_joint(spec) and spec.indexed_home_experts and spec.separate_replay_receive
            and not spec.prioritize_routed and spec.compute_split is None):
        return
    # Every expert has one completion event per projection with all Cube
    # workers as producers. The first expert retains the dX dependency.
    # Later experts wait on the same projection, preserving the full-K fence
    # used by replica returns without an extra event or device launch.
    distance = spec.num_cube_cores
    for stage in stages:
        begin = starts[stage]
        end = begin + spec.local_experts * spec.num_cube_cores
        for index in range(begin + distance, end):
            cfg.all_tasks[index].dependent_event = cfg.all_tasks[index - distance].trigger_event


def _bind_routed_weight_credits(graph, cfg, task_starts, weight_stages, dx_join, dx_join_tasks, overlap_weights,
                                indexed):
    """Gate the shared tail after dX and any early routed weight gradients."""
    weight_candidates = set()
    if dx_join_tasks:
        for stage in weight_stages:
            start = task_starts[stage]
            tasks = range(start, start + graph.get_op(stage).task_num)
            if overlap_weights:
                weight_candidates.update(tasks)
                if indexed:
                    continue
                # Keep the shared tail behind all routed Cube work.
                for task_id in tasks:
                    cfg.all_tasks[task_id].trigger_event = dx_join
                cfg.all_event_num_triggers[dx_join] += len(tasks)
            else:
                for task_id in tasks:
                    cfg.all_tasks[task_id].dependent_event = dx_join
    return weight_candidates


def _fill_shared_graph(cfg, values, spec, shared_ops, predecessors, event_bases, head_only,
                       shared_candidate_ops, shared_event_start, forward, overlap_weights, dx_join, shared_x_event):
    """Lower the shared experts next to the routed completion boundary."""
    shared_tasks = range(0)
    shared_candidates: set[int] = set()
    terminate_values = values
    shared_events = {}
    if shared_ops:
        # Combine consumes per-expert events. With lookahead, the backward
        # Cube join also aggregates dX and both weight-gradient completions.
        ready = next((op for op in shared_ops if op.name == 'shared_ready'), None) if forward else None
        routed_stage = ready.predecessors[0].name if ready is not None else predecessors['combine']
        output_event_base = event_bases[routed_stage]
        routed_events = ((dx_join,) if overlap_weights else
                         range(output_event_base + 1, output_event_base + spec.local_experts + 1))
        shared_tasks, vector_count, shared_candidates, shared_events = fill_shared_expert(
            cfg, values, shared_ops, routed_events, shared_event_start,
            head_only=head_only, candidate_ops=shared_candidate_ops, shared_x_event=shared_x_event,
        )
        terminate_values = replace(values, pre_task_num=shared_tasks.stop, pre_vector_task_num=vector_count)
    return shared_tasks, shared_candidates, shared_events, terminate_values


def _source_quant_event(spec, values, forward, wave_replay):
    """Whole-expert backward reserves +2 for the dX join even without X replay."""
    if forward or wave_replay:
        return values.all_event_num + 2
    if spec.recompute.permute:
        return 0  # The input replay pass binds the credit after composing both graphs.
    return backward_replay_events(spec)[1]


def _finalize_mx_tasks(cfg, values, terminate_values, combine, graph, spec, task_starts, glist,
                       combine_vector_begin, vector_epilogue, wave_replay, wave_push, quantize_source,
                       forward, task_count, row_plan, row_events):
    """Finalize descriptor indices and initialization credits before physical queue placement."""
    cubes = spec.num_cube_cores
    if wave_replay:
        # Wave drains the actual Combine transfers even when Combine is filled
        # before the replay operators in the builder's topological order.
        terminate_values = replace(terminate_values, pre_pre_event_num=values.all_event_num - 1,
                                   pre_event_num=values.all_event_num)
    add_terminate(cfg, terminate_values, combine.task_num)
    dispatch_count = graph.get_op('dispatch').task_num
    revise_task_queue(cfg, values, dispatch_count, combine_vector_begin - dispatch_count, combine.task_num)
    if vector_epilogue:
        start = cfg.task_index_num[1]
        cfg.vector_task_indices[start:start + len(vector_epilogue)] = list(vector_epilogue)
        cfg.task_index_num[1] += len(vector_epilogue)
    add_dynamic_data(cfg, values, glist)
    replay_gets = range(0)
    if wave_replay:
        start = task_starts['restore_input_dispatch']
        replay_gets = range(start, start + graph.get_op('restore_input_dispatch').task_num)
        event = cfg.all_tasks[start].trigger_event
        if not wave_push:
            cfg.all_event_num_triggers[event:event + spec.local_experts] = [cubes] * spec.local_experts
    cfg.task_num = task_count
    cfg.atomic_add_values[0] = 1
    configure_ready_handshake(cfg, values)
    source_quant_event = _source_quant_event(spec, values, forward, wave_replay) if quantize_source else 0
    if source_quant_event:
        bind_source_rows(spec, cfg, source_quant_event, row_plan, row_events)
    validate_runtime_config(cfg, values, cubes)
    return replay_gets, source_quant_event


def _set_wave_finish_credits(cfg, graph, spec, task_starts, weight_stages, forward, epilogue, cubes):
    """Adapt the Wave completion credits to FIX drains and expert weight gradients."""
    # Each vector worker drains its paired Cube's FIX ring before completing.
    if cfg.completion_event:
        cfg.all_event_num_triggers[cfg.completion_event] = 2 * cubes
    if not spec.indexed_home_experts and not forward and (not epilogue or spec.partial_weight_grad_dtype == "float32"):
        for stage in weight_stages:
            begin = task_starts[stage]
            for tid in range(begin, begin + graph.get_op(stage).task_num):
                cfg.all_tasks[tid].trigger_event = EVENT_INVALID_ID


def _bind_wave_transfer_credits(cfg, spec, task_starts, replay_gets, forward, wave_push, wave_replay,
                                requantize_dy, cubes):
    """Adapt replay transfer flags and expert-ready thresholds."""
    if requantize_dy or (not forward and spec.apply_probs_before_fc2 and spec.recompute.activation):
        # Column requantization and weighted activation replay consume the complete expert.
        stage = 'quant_dy' if requantize_dy else 'restore_activation'
        event = cfg.all_tasks[task_starts[stage]].dependent_event
        triggers = 1 if wave_push else cubes
        cfg.all_event_num_triggers[event:event + spec.local_experts] = [triggers] * spec.local_experts
    if wave_replay:
        for offset, replay_id in enumerate(replay_gets):
            dispatch_flags = cfg.all_tasks[task_starts['dispatch'] + offset].extra_value_1
            cfg.all_tasks[replay_id].extra_value_1 |= replay_transfer_flags(dispatch_flags)
            if spec.fuse_token_permute:
                cfg.all_tasks[replay_id].extra_value_0 = INDEXED_INPUT_REPLAY


def _encode_graph_wave(cfg, graph, spec, task_starts, weight_stages, combine_path, replay_gets,
                       forward, epilogue, shared_tiles, wave_push, wave_replay, requantize_dy, quantize_source):
    """Bind Wave descriptor slots and adapt event counts to the selected transfer plan."""
    wave_rows, capacity, cubes = spec.compute_split, spec.receive_capacity, spec.num_cube_cores
    _set_wave_finish_credits(cfg, graph, spec, task_starts, weight_stages, forward, epilogue, cubes)
    dispatch = graph.get_op('dispatch')
    dispatch_fragments = dispatch.task_num // spec.num_experts
    dispatch_routes, dispatch_table = token_wave_dispatch_table(cfg, spec, task_starts['dispatch'],
                                                                dispatch_fragments)
    _bind_wave_transfer_credits(
        cfg, spec, task_starts, replay_gets, forward, wave_push, wave_replay, requantize_dy, cubes,
    )
    wave_descriptor = serialize_token_wave_plan(
        receive_capacity=capacity, local_experts=spec.local_experts, compute_split=wave_rows,
        stage_tasks=((task_starts['quant_dy'],) if requantize_dy else ()) +
                    ((task_starts.get('requantize_x_col', 0xFFFFFFFF),) if forward and quantize_source else ()) +
                    tuple(task_starts[stage] for stage in (*combine_path, *weight_stages)),
        dispatch_task=task_starts['dispatch'], dispatch_split=dispatch.split_value,
        dispatch_size_slot=dispatch.param_positions[3], dispatch_fragments=dispatch_fragments,
        dispatch_routes=dispatch_routes, dispatch_table=dispatch_table,
        restore_activation_task=task_starts.get('restore_activation', 0xFFFFFFFF),
        restore_input_dispatch=task_starts.get('restore_input_dispatch', 0xFFFFFFFF),
        restore_input_quant=task_starts.get('restore_input_quant', 0xFFFFFFFF),
    )
    cfg.schedule_info.update(policy=spec.schedule_policy, compute_split=wave_rows,
                             wave_descriptor_sha256=sha256(wave_descriptor).hexdigest(),
                             template_stages=cfg.schedule_info.pop('stages'))
    if shared_tiles:
        cfg.schedule_info['shared_compute_split'] = spec.shared_compute_split
    if wave_push:
        cfg.schedule_info['push_dispatch_tasks'] = (task_starts['dispatch'], dispatch.task_num)
    return wave_descriptor


def _validate_wave_mode(spec):
    """Require an explicit row size for Wave and a compatible communication schedule."""
    wave_rows = spec.compute_split
    if (wave_rows is not None) != (spec.schedule_policy == TOKEN_WAVE):
        raise ValueError('MXFP8 compute_split must be set exactly for token_wave')
    if wave_rows is not None and spec.pair_peer_puts:
        raise ValueError('token_wave does not support pair_peer_puts')


def _configure_routed_execution(spec, forward, wave_rows, retain_backward):
    """Select payload quantization, Wave replay and the routed event capacity."""
    activation_parameters = spec.activation_parameters
    if is_indexed_joint(spec) or (
        not operands(spec).uses_scales and getattr(activation_parameters, "piecewise", False)
    ):
        clamp_bits = 0
    else:
        validate_mxfp8_activation(activation_parameters)
        clamp_bits = encode_activation_bound(activation_parameters.clamp_limit, name="clamp_limit")
    transport_dtype = spec.forward_dispatch_dtype if forward else spec.backward_dispatch_dtype
    quantize_source = scaled(transport_dtype)
    requantize_dy = not forward and quantize_source
    wave_replay = not forward and uses_wave_input_replay(spec)
    wave_push = wave_rows is not None and spec.dispatch_mode == "push"
    save_x_columns = forward and quantize_source and retain_backward and not spec.recompute.permute
    if forward:
        compute_stages = 3 if quantize_source and not save_x_columns else 4
    else:
        compute_stages = _backward_stages(spec)
    values = _MXTaskValues(tp=1, ep=spec.ep_size, seq_size=spec.local_num_tokens,
                           all_expert_num=spec.num_experts, top_k=spec.top_k,
                           compute_stages=compute_stages,
                           replay_events=spec.num_experts + spec.local_experts if wave_replay else 0,
                           dispatch_mode=spec.dispatch_mode)
    return clamp_bits, quantize_source, requantize_dy, wave_replay, wave_push, values, save_x_columns


def _shared_row_layout(spec, has_shared_expert, shared_tilings, forward):
    """Reserve one source-row event per shared tile, or one for the whole input."""
    if not has_shared_expert:
        return False, 0, 0
    shared_tiles = bool(shared_tilings.forward_tiles if forward else shared_tilings.backward_tiles)
    if not forward or not reuse_source_rows(spec, shared_tilings.backward is not None):
        return shared_tiles, 0, 0
    tile_rows = spec.shared_compute_split if shared_tiles else 0
    row_events = (shared_tilings.rows + tile_rows - 1) // tile_rows if tile_rows else 1
    return shared_tiles, tile_rows, row_events


def _allocate_mx_graph(graph, spec, values, routed_names, predecessors, restore_workers,
                       has_shared_expert, shared_tilings, forward):
    """Allocate the task graph and the event ranges required by both routed and shared math."""
    cubes = spec.num_cube_cores
    ops = graph.topological_sort()
    routed_ops = [op for op in ops if op.name in routed_names]
    shared_ops = [op for op in ops if op.name not in routed_names]
    combine_path = _combine_path(predecessors)
    weight_stages = tuple(op.name for op in routed_ops if op.op_type == OpType.GMM and op.name not in combine_path)
    cube_path = tuple(stage for stage in combine_path if graph.get_op(stage).op_type == OpType.GMM)
    task_count = sum(op.task_num for op in ops)
    if restore_workers:
        task_count += restore_workers
        if spec.partial_weight_grad_dtype != "float32":
            task_count += 2 * cubes * (4 if has_shared_expert else 2)
    shared_tiles, tile_rows, row_events = _shared_row_layout(spec, has_shared_expert, shared_tilings, forward)
    event_capacity, shared_event_start = staged_event_layout(
        spec, shared_events=len(shared_ops) + 1 + row_events if shared_tiles else 0,
    )
    cfg = allocate_runtime_config(task_count + 1, event_capacity, spec.local_experts, num_workers=2 * cubes)
    init_task_split_value(values)
    values.rank_id = spec.rank_id
    return (cfg, routed_ops, shared_ops, combine_path, weight_stages, cube_path, shared_tiles,
            shared_event_start, task_count, tile_rows, row_events)


def _describe_forward_unpermute(graph, spec, specs, forward, buffer_count):
    """Describe the kernel epilogue that restores output token order."""
    if forward and spec.fuse_token_unpermute:
        # Ordered indices precede the route operands. The original mapping stays next to the output.
        route_slots = ROUTE_OPERANDS if spec.fuse_route_metadata else 0
        index_slot = buffer_count if spec.reduction_cores else buffer_count + route_slots
        buffer_count += route_slots + int(bool(spec.reduction_cores))
        mapping = TensorSpec('token_restore_indices', [spec.routed_slots], index_slot, dtype_size=4)
        output = TensorSpec('token_output', [spec.local_num_tokens, spec.hidden_size], buffer_count + 1, dtype_size=2)
        graph.add_op(OperatorNode(
            'token_unpermute', OpType.REDUCE, [specs[12], mapping], [output], [12, index_slot, buffer_count + 1],
            1, SplitSpec(None, lambda _: 0), -1, None,
        ))
        graph.add_edge('combine', 'token_unpermute')
        buffer_count += 2
    return buffer_count


def _fill_mx_graph_epilogue(cfg, terminate_values, specs, shared_buffers, event_bases, shared_events,
                            spec, restore_workers, dx_join, overlap_weights):
    """Bind gradient-output stages before finalizing the task queues."""
    vector_epilogue, epilogue_ops = (), ()
    buffer_count = len(specs) + len(shared_buffers)
    if restore_workers:
        shared_slots = {name: len(specs) + i for i, name in enumerate(shared_buffers)}
        vector_epilogue, buffer_count, epilogue_ops = append_epilogue_tasks(
            cfg, terminate_values, buffer_count, event_bases, shared_events, shared_slots, spec,
            restore_workers=restore_workers, routed_weight_event=dx_join if overlap_weights else None,
        )
        terminate_values = replace(terminate_values, pre_task_num=vector_epilogue.stop)
    return vector_epilogue, buffer_count, epilogue_ops, terminate_values


def _lower_mx_graph_queues(cfg, graph, spec, forward, cube_path, weight_stages, dx_join_tasks, shared_tasks,
                          shared_candidates, weight_candidates, shared_events, parallel_restore,
                          vector_epilogue, replay_gets, shared_tiles):
    """Place routed and shared tasks on physical workers after binding output dependencies."""
    # Give the fused token restore a chance to overlap direct FP32 weight gradients.
    shared_restore_event = EVENT_INVALID_ID
    if parallel_restore:
        shared_restore_event = shared_events.get('shared_dx', EVENT_INVALID_ID)
    cfg = configure_expert_queues(cfg, graph, spec, forward=forward, cube_path=cube_path,
                                  deferred_cubes=weight_stages, tail_tasks=chain(dx_join_tasks, shared_tasks),
                                  shared_candidates=shared_candidates, weight_candidates=weight_candidates,
                                  shared_output_event=shared_restore_event,
                                  vector_epilogue=vector_epilogue, wave_transfers=replay_gets,
                                  shared_ready_depth=8 if shared_tiles else 1)
    return cfg


def _row_plan(spec, cfg, values, forward, replay_slot, shared_event_start, tile_rows, row_events):
    """The events after Ready and completion serve forward routing or backward replay."""
    first = values.all_event_num + 3 + 2 * ATOMIC_ADD_VALUE_LEN
    if replay_slot:
        return replay_row_plan(spec, cfg, replay_slot, first)
    plan = MxRowPlan(shared_event_start, tile_rows) if row_events else MxRowPlan()
    if forward and spec.fuse_route_metadata:
        # Pull publishes source records and packed scales before the remote reads.
        # Replica planning joins four times and fetches non-contiguous spans directly.
        remote_pull = spec.dispatch_mode == 'pull' and spec.ep_size > 1
        joins = (9 if remote_pull else 7) if spec.indexed_home_experts else (7 if remote_pull else 4)
        cfg.all_event_num_triggers[first:first + joins] = [spec.num_cube_cores] * joins
        return replace(plan, route_event=first, route_bound=spec.device_route_token_bound or 0)
    return plan


def _restore_worker_count(spec, epilogue, overlap_weights):
    """Direct FP32 dW frees both Vector lanes for independent rows of dX."""
    if not epilogue:
        return 0
    parallel = overlap_weights and spec.partial_weight_grad_dtype == "float32"
    return spec.num_cube_cores * (2 if parallel else 1)


def _compact_transport(graph, spec):
    """Bound persistent transfer lanes while preserving ordinary whole-expert task dependencies."""
    if not (spec.architecture == 2201 and spec.precision == "bf16" and spec.dispatch_mode == "push"
            and spec.transport_engine == "mte" and spec.fuse_token_permute and spec.compute_split is None
            and not spec.recompute.permute and not spec.prioritize_routed
            and spec.shared_intermediate_size is None):
        raise ValueError("Compact indexed transport requires A3 whole-expert BF16 Push MTE")
    lanes = (2 * spec.num_cube_cores + spec.ep_size - 1) // spec.ep_size
    for name in ("dispatch", "combine"):
        op = graph.get_op(name)
        tiles = (spec.local_num_tokens + op.split_value - 1) // op.split_value
        op.compact_lanes = min(lanes, max(1, tiles))
        op.split_spec.task_num_fn = lambda tsv, width=op.compact_lanes: tsv.all_expert_num * width


def build_mxfp8_runtime(
    spec: MegaMoeSpec, *, forward: bool, shared_tilings: SharedMatmulTilings | None = None,
    include_shared: bool = True, retain_backward: bool = True, compact_transport: bool = False,
) -> MXFP8Runtime:
    """Wire per-expert dependencies; preserve adopted math, transport and task boundaries."""
    _validate_wave_mode(spec)
    wave_rows = spec.compute_split
    epilogue = spec.fuse_backward_epilogue and not forward
    clamp_bits, quantize_source, requantize_dy, wave_replay, wave_push, values, save_x_columns = (
        _configure_routed_execution(spec, forward, wave_rows, retain_backward)
    )
    has_shared_expert = include_shared and spec.shared_intermediate_size is not None
    overlap_weights = not forward and wave_rows is None and spec.prioritize_routed
    independent_activation = not forward and spec.recompute.activation and (overlap_weights or wave_rows is not None)
    head_only = (spec.ready_depth or 0) <= 1
    # Keep routed descriptors before shared descriptors when both branches are ready.
    graph = ComputeGraph(prefer_insertion_order=has_shared_expert or wave_replay)
    specs, gmms, quants = _buffer_specs(spec, forward), [], []
    _add_transport(graph, specs, forward=forward, dispatch_split=spec.dispatch_split,
                   combine_split=spec.combine_split, quantize_source=quantize_source)
    predecessors, routed_names, replay_slot = _populate_routed_graph(
        graph, spec, specs, gmms, quants, clamp_bits, forward, quantize_source,
        requantize_dy, wave_replay, overlap_weights, independent_activation, save_x_columns,
    )
    glist, qtable = (6, 26) if forward else (19, 32)
    _describe_routed_tensor_effects(graph, spec, specs, forward, quantize_source)
    shared_buffers, bmms, shared_scratch_bytes = (), [], 0
    shared_candidate_ops = frozenset()
    if has_shared_expert:
        shared_buffers, shared_candidate_ops, shared_scratch_bytes = add_shared_expert(
            graph, spec, forward, specs, specs[qtable], bmms, quants, clamp_bits, shared_tilings,
            head_only=head_only,
        )
    restore_workers = _restore_worker_count(spec, epilogue, overlap_weights)
    if compact_transport:
        _compact_transport(graph, spec)
    graph.propagate_splits(values)
    (cfg, routed_ops, shared_ops, combine_path, weight_stages, cube_path, shared_tiles,
     shared_event_start, task_count, tile_rows, row_events) = _allocate_mx_graph(
        graph, spec, values, routed_names, predecessors, restore_workers, has_shared_expert, shared_tilings, forward,
    )
    task_starts, event_bases, dx_join, dx_join_tasks, combine_vector_begin = _fill_routed_graph(
        cfg, values, spec, routed_ops, independent_activation,
    )
    combine = graph.get_op('combine')
    weight_candidates = _bind_routed_weight_credits(
        graph, cfg, task_starts, weight_stages, dx_join, dx_join_tasks, overlap_weights, spec.indexed_home_experts,
    )
    if dx_join_tasks:
        _pace_joint_weight_gradients(cfg, spec, weight_stages, task_starts)
    row_plan = _row_plan(spec, cfg, values, forward, replay_slot, shared_event_start, tile_rows, row_events)
    shared_event_start += row_events
    shared_tasks, shared_candidates, shared_events, terminate_values = _fill_shared_graph(
        cfg, values, spec, shared_ops, predecessors, event_bases, head_only, shared_candidate_ops,
        shared_event_start, forward, overlap_weights, dx_join, row_plan.shared_x_event,
    )
    vector_epilogue, buffer_count, epilogue_ops, terminate_values = _fill_mx_graph_epilogue(
        cfg, terminate_values, specs, shared_buffers, event_bases, shared_events,
        spec, restore_workers, dx_join, overlap_weights,
    )
    replay_gets, source_quant_event = _finalize_mx_tasks(
        cfg, values, terminate_values, combine, graph, spec, task_starts, glist, combine_vector_begin,
        vector_epilogue, wave_replay, wave_push, quantize_source, forward, task_count, row_plan, row_events,
    )
    cfg = _lower_mx_graph_queues(
        cfg, graph, spec, forward, cube_path, weight_stages, dx_join_tasks, shared_tasks, shared_candidates,
        weight_candidates, shared_events, restore_workers > spec.num_cube_cores,
        vector_epilogue, replay_gets, shared_tiles,
    )
    wave_descriptor = b""
    if wave_rows is not None:
        wave_descriptor = _encode_graph_wave(
            cfg, graph, spec, task_starts, weight_stages, combine_path, replay_gets,
            forward, epilogue, shared_tiles, wave_push, wave_replay, requantize_dy, quantize_source,
        )
    if epilogue:
        describe_epilogue(graph, epilogue_ops)
    buffer_count = _describe_forward_unpermute(graph, spec, specs, forward, buffer_count)
    native_operator = 'HyperMegaMoeMxfp8' if forward else 'HyperMegaMoeMxfp8Grad'
    return MXFP8Runtime(graph, cfg, serialize_mx_gmm_descriptors(gmms),
                        serialize_mx_quant_descriptors(quants), buffer_count,
                        b"".join(bmms), transport_schedule(spec), native_operator, shared_buffers,
                        shared_scratch_bytes, shared_tilings.rows if has_shared_expert and forward else None,
                        wave_descriptor=wave_descriptor, combine_event=values.all_event_num if forward else 0,
                        source_quant_event=source_quant_event, row_plan=row_plan, save_x_columns=save_x_columns)

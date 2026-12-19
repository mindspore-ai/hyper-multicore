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
from dataclasses import replace
from typing import Any
from hyper_multicore.modules.mega_moe.numerics import validate_mxfp8_activation
from hyper_multicore.scheduler.config import init_task_split_value, configure_ready_handshake, validate_runtime_config
from hyper_multicore.scheduler.graph import ComputeGraph, OpType
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.scheduler import revise_task_queue
from hyper_multicore.scheduler.worker_queues import WAIT_HEAD
from hyper_multicore.tasks.gmm_mxfp8 import (MX_GMM_LAYOUTS, MX_GMM_TASK_TYPE,
                                            Mxfp8GmmFillConfig, serialize_mx_gmm_descriptors)
from hyper_multicore.tasks.quantization_mxfp8 import (MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK,
                                                      MxQuantAxes,
                                                      Mxfp8QuantFillConfig, MxReplicaQuantDescriptor,
                                                      serialize_mx_quant_descriptors)
from hyper_multicore.tasks.activation import encode_activation_bound
from hyper_multicore.tasks.utils import add_dynamic_data, add_terminate
from .graph import (MXFP8Runtime, _add_compute, _add_transport, _buffer_specs, _MXTaskValues,
                    _declare_forward_experts, _declare_backward_experts)
from .shared_expert import SharedMatmulTilings, add_shared_expert, fill_shared_expert
from .row_waves import (add_dispatch_tails, bind_guest_bands, expand_row_waves, group_combine_credits,
                        order_dispatch_tails, stripe_local_bands)
from ...spec import MegaMoeSpec, expert_event_layout
from ...probability import probability_stride
from .probability import declare_mx_probability_transport
from ...schedule import REPLICA_HELPERS, TWO_EXPERT_PIPELINE, _configure_mx_replica_queues

_PACKED_DISPATCH_ROW_OFFSETS = 1 << 5
_PACKED_DISPATCH_EMPTY_CREDITS = 1 << 6
_STRIPED_PUT = 1 << 7
_RESERVE_REPLICA_QPS = 1 << 9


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


def _validate_transport(spec, guest_bands, packed_input):
    """Check the physical transport before constructing queues."""
    if (spec.architecture != 3510 or spec.transport_engine != 'udma'
            or not spec.device_replica_planner or (spec.route_mode != "exact" and spec.max_receive_rows is None)
            or spec.partial_weight_grad_dtype != 'float32'):
        raise ValueError("MX replicas require Ascend950 UDMA with FP32 TN outputs")
    if spec.dispatch_mode == "pull" and (guest_bands or packed_input):
        raise ValueError("Replica Pull requires whole-expert BF16 transfers")
    if guest_bands and (spec.ready_depth or spec.dispatch_split < spec.local_num_tokens or
                        spec.schedule_policy not in ('auto', TWO_EXPERT_PIPELINE)):
        raise ValueError("Ordered guest bands require unsplit FIFO Dispatch")


class _ReplicaSchedule:
    """Per-graph queue choices shared by sizing, task expansion and dependency binding."""

    def __init__(self, spec, forward, home_experts, guest_bands, packed_input, stripe):
        self.spec, self.forward = spec, forward
        self.guest_bands, self.stripe = guest_bands, stripe
        self.cubes = spec.num_cube_cores
        self.vectors = self.cubes - REPLICA_HELPERS if guest_bands else 2 * self.cubes
        self.activation_first = not forward and spec.schedule_policy in ('auto', TWO_EXPERT_PIPELINE)
        self.independent_dx = self.activation_first and not spec.ready_depth
        self.backward_bands = not forward and guest_bands
        self.home_output = forward and guest_bands and spec.combine_split >= spec.local_num_tokens
        self.early_heads = 2 if forward and guest_bands and home_experts >= 2 else 0
        self.packet_flags = (_PACKED_DISPATCH_ROW_OFFSETS | _PACKED_DISPATCH_EMPTY_CREDITS) if packed_input else 0
        # A source sends at most local_num_tokens rows per expert, including the extra guest band.
        self.rows = 128 * max(1, (spec.local_num_tokens + 1023) // 1024)
        self.stripes = (spec.local_num_tokens + self.rows - 1) // self.rows if guest_bands else 1

    def bind_transport(self, cfg, op, values, start):
        """Bind the wire flags and append split tasks after each rectangular peer table."""
        dispatch = op.name == 'dispatch'
        flags = self.packet_flags if dispatch else 0
        if self.stripe and (not dispatch or self.spec.dispatch_mode == 'push'):
            flags |= _STRIPED_PUT | _RESERVE_REPLICA_QPS
        if flags:
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].extra_value_1 |= flags
        if self.guest_bands:
            bind_guest_bands(cfg, op, values, home_output=self.home_output)
        if dispatch and self.early_heads:
            add_dispatch_tails(cfg, op, values, self.early_heads)
        if not dispatch and self.stripes > 1:
            stripe_local_bands(cfg, op, values, self.rows, self.stripes)

    def bind_activation(self, cfg, op, start, dy_fences):
        """Fence the column consumers on both waves and the row consumers on their own wave."""
        for offset in range(op.task_num):
            index = offset // self.cubes
            if self.backward_bands and self.spec.recompute.activation and op.name == 'da':
                index //= 2
            elif self.backward_bands and not self.spec.recompute.activation and op.name == 'dw2':
                index = 2 * index + 1
            cfg.all_tasks[start + offset].dependent_event = dy_fences[index]

    def bind_dx(self, cfg, op, start, dw1_start):
        """Keep TN before dX on each Cube while only gradient return waits for every producer."""
        cubes = self.cubes
        for offset in range(op.task_num):
            dx = cfg.all_tasks[start + offset]
            expert = offset // (cubes * (1 + self.backward_bands))
            dw1 = cfg.all_tasks[dw1_start + expert * cubes + offset % cubes]
            if not dw1_start or dx.dependent_event != dw1.trigger_event:
                raise ValueError('Independent dX requires a matching TN producer per expert')
            dx.dependent_event = dw1.dependent_event

    def fill_routed(self, cfg, values, ops, waves, quants, gmms):
        """Expand routed tasks in topological order and defer the shared tail."""
        vectors = self.vectors
        dy_fences = []
        dw1_start = 0
        combine_vector_start = 0
        shared_ops = []
        for op in ops:
            if op.name.startswith('shared_'):
                shared_ops.append(op)
                continue
            start = values.pre_task_num
            if op.name == 'combine':
                combine_vector_start = values.pre_vector_task_num
            op.fill_config.fill(cfg, op, values)
            if op.name in waves:
                if isinstance(op.fill_config, Mxfp8GmmFillConfig):
                    # Both tasks in a row pair use the same home or guest projection.
                    op.fill_config.diagnostic_waves = 2
                stage = waves[op.name]
                expand_row_waves(cfg, op, values, stage, quants if stage in (-1, 1) else gmms,
                                 backward=self.backward_bands, home_output=self.home_output)
            if op.name in ('dispatch', 'combine'):
                self.bind_transport(cfg, op, values, start)
            if self.activation_first:
                if op.name in ('quant_dy', 'restore_activation'):
                    if op.name == 'restore_activation' and self.backward_bands:
                        # Each replay reads the complete probability plane for one expert.
                        for offset in range(op.task_num):
                            cfg.all_tasks[start + offset].dependent_event = dy_fences[2 * (offset // vectors) + 1]
                    dy_fences = [cfg.all_tasks[i].trigger_event for i in range(start, values.pre_task_num, vectors)]
                elif op.name in ('da', 'dw2'):
                    self.bind_activation(cfg, op, start, dy_fences)
                elif op.name == 'dw1':
                    dw1_start = start
                elif op.name == 'dx' and self.independent_dx:
                    self.bind_dx(cfg, op, start, dw1_start)
        return combine_vector_start, shared_ops

    def configure(self, cfg, graph, shared_tasks, shared_candidates):
        """Assign the worker queues and record the active transport and admission policy."""
        spec, guest_bands, stripes = self.spec, self.guest_bands, self.stripes
        peer_drain = (guest_bands and spec.combine_split >= spec.local_num_tokens and spec.apply_probs_before_fc2
                      and spec.local_num_tokens * max(4, 2 * spec.hidden_size) <= (1 << 28))
        cfg = _configure_mx_replica_queues(
            cfg, graph, spec, forward=self.forward, activation_first=self.activation_first,
            guest_bands=guest_bands, local_stripes=stripes > 1,
            shared_tasks=shared_tasks, shared_candidates=shared_candidates)
        if self.stripe:
            cfg.schedule_info.update(mx_put='stripe', mx_second_qp=5)
        if peer_drain:
            group_combine_credits(cfg, spec, forward=self.forward)
        if stripes > 1:
            cfg.schedule_info['mx_local_stripes'] = {'combine': stripes}
        options = {"mx_guest_bands": guest_bands, "mx_home_prefix": guest_bands,
                   "mx_early_heads": self.early_heads, "mx_home_output": self.home_output,
                   "mx_guest_dx_bands": self.backward_bands, "mx_dx_from_activation": self.independent_dx}
        cfg.schedule_info.update((key, value) for key, value in options.items() if value)
        if not spec.ready_depth:
            if not cfg.ready_event or any(q.ready_depth for q in cfg.worker_queues):
                raise ValueError('MX admission interval requires FIFO queues')
            for index, queue in enumerate(cfg.worker_queues):
                # A blocked tail can depend on a local candidate. Rescan these
                # queues, keeping head-only admission on the routed path.
                if not shared_candidates or cfg.worker_queue_splits[index] == queue.end:
                    queue.wait_mode = WAIT_HEAD
                queue.poll_interval_us = 5
            cfg.schedule_info['mx_ready_head_us'] = 5
        return cfg


def _declare_routed(graph, specs, schedule, home_experts, row_only_input, clamp_bits, gmms, quants):
    """Bind the home and guest projection ports and declare the math dependencies."""
    spec, forward = schedule.spec, schedule.forward
    probability_port = len(specs) - 2 if spec.apply_probs_before_fc2 else 0
    stride = probability_stride(spec) if probability_port else 0
    h, width, capacity, cubes = spec.hidden_size, spec.intermediate_size, spec.receive_capacity, spec.num_cube_cores
    vectors = schedule.vectors
    glist, gtable, qtable = (6, 25, 26) if forward else (19, 31, 32)
    types = {MX_QUANT_TASK: OpType.QUANTIZE, MX_SWIGLU_TASK: OpType.SWIGLU_QUANT,
             MX_SWIGLU_GRAD_TASK: OpType.SWIGLU_GRAD_QUANT}

    def _quant(name, kind, columns, inputs, outputs, first=False):
        if row_only_input and first:
            outputs = outputs[:2]
        fill = Mxfp8QuantFillConfig(kind, columns, vectors, first, quants, descriptor=MxReplicaQuantDescriptor)
        if name == 'restore_activation':
            fill.axes = MxQuantAxes.COLUMN
        if kind != MX_QUANT_TASK:
            fill.clamp_limit_bits = clamp_bits
            fill.probability_position, fill.probability_stride = probability_port, stride
        _add_compute(graph, name, specs, inputs + [glist, qtable], outputs, fill, vectors, types[kind])

    def _gmm(name, layout, dims, inputs, output, scales, first=False):
        weights = destination = None
        if layout == 'TN':
            destination = (home_experts, 38 if name == 'dw2' else 39)
        else:
            base = 27 if forward else 33
            port = base if name in ('up', 'dx') else base + 2
            weights = (home_experts, port, port + 1, base + 4)
        fill = Mxfp8GmmFillConfig(layout, *dims, *scales, cubes, gmms, first=first, guest_weights=weights,
                                  guest_output=destination, prezeroed_output=layout == 'TN')
        _add_compute(graph, name, specs, inputs + [glist, gtable], [output], fill, cubes,
                     diagnostic_parameter_position=fill.diagnostic_parameter_position)

    if forward:
        predecessors = _declare_forward_experts(
            _quant, _gmm, h, width, capacity, quantize_source=False, save_x_columns=False)
    else:
        predecessors = _declare_backward_experts(
            graph, spec, _quant, _gmm, h, width, capacity, requantize_dy=False, independent_activation=False)
        # Each Cube submits its TN before dX. Only the activation-first queue can start dA early.
        if not schedule.activation_first:
            predecessors['da'] = 'dw2'
        predecessors['dx'] = 'dw1'
    for name, predecessor in predecessors.items():
        graph.add_edge(predecessor, name)
    return glist, qtable, probability_port


def _lower_tasks(graph, schedule, values, glist, gmms, quants, candidates):
    """Size the task tables, fill each group and finalize the shared completion counters."""
    spec, forward = schedule.spec, schedule.forward
    cubes, guest_bands = schedule.cubes, schedule.guest_bands
    stripes, early_heads = schedule.stripes, schedule.early_heads
    path = ('quant_x', 'up', 'swiglu_quant', 'down') if forward else ('quant_dy', 'da', 'swiglu_grad_quant', 'dx')
    waves = dict(zip(path, range(-1, 3))) if guest_bands else {}
    ops = graph.topological_sort()
    tasks = 1 + sum(op.task_num * (2 if op.name in waves else 1) for op in ops)
    if guest_bands:
        tasks += 2 * spec.ep_size + early_heads * (spec.ep_size - 1) + (spec.local_experts + 1) * (stripes - 1)
    event_capacity, shared_start = expert_event_layout(
        spec.num_experts, spec.ep_size, 'mxfp8', spec.shared_intermediate_size)
    cfg = allocate_runtime_config(tasks, event_capacity, spec.local_experts, num_workers=2 * cubes)
    init_task_split_value(values)
    values.rank_id = spec.rank_id
    dispatch_vectors = graph.get_op('dispatch').task_num
    combine_vector_start, shared_ops = schedule.fill_routed(cfg, values, ops, waves, quants, gmms)
    combine = graph.get_op('combine')
    shared_tasks = range(0)
    shared_candidates = ()
    if shared_ops:
        # The head-only join is a per-Cube FIFO fence. Never use a routed
        # gradient-ready event as the completion counter of a local Dense task.
        shared_tasks, vector_count, shared_candidates, _ = fill_shared_expert(
            cfg, values, shared_ops, (), shared_start, head_only=True, candidate_ops=candidates)
        values = replace(values, pre_task_num=shared_tasks.stop, pre_vector_task_num=vector_count)
    add_terminate(cfg, values, combine.task_num)
    # RATR reorders only the original rectangular peer table. Appended
    # guest pieces have already been ordered by bind_guest_bands.
    base_combine = spec.num_experts if guest_bands else combine.task_num
    revise_task_queue(cfg, values, dispatch_vectors, combine_vector_start - dispatch_vectors, base_combine)
    if early_heads:
        order_dispatch_tails(cfg, spec, early_heads)
    add_dynamic_data(cfg, values, glist)
    cfg.task_num = sum(op.task_num for op in ops)
    cfg.atomic_add_values[0] = 1
    configure_ready_handshake(cfg, values)
    validate_runtime_config(cfg, values, cubes)
    return schedule.configure(cfg, graph, shared_tasks, shared_candidates)


def _rotate_cubes(gmms, hidden):
    """Vary the physical holder of logical lane zero without changing any worker queue."""
    for record in gmms:
        if record.layout != MX_GMM_LAYOUTS['TN']:
            expert = record.group_list_offset // 8
            second = (record.flags >> 2) == 2
            shift = (2 * expert + int(record.n == hidden) + 4 * second) * record.cube_count // 8
            record.cube_index = (record.cube_index - shift) % record.cube_count


def build_mxfp8_runtime(spec: MegaMoeSpec, *, forward: bool, home_experts: int, guest_bands: bool,
                       stripe: bool, row_only_input: bool = False, packed_input: bool = False,
                       shared_tilings: SharedMatmulTilings | None = None, include_shared: bool = True) -> MXFP8Runtime:
    """Lower the replica schedule. Pull and segmented Push use whole experts."""
    _validate_transport(spec, guest_bands, packed_input)
    schedule = _ReplicaSchedule(spec, forward, home_experts, guest_bands, packed_input, stripe)
    activation_parameters = spec.activation_parameters
    validate_mxfp8_activation(activation_parameters)
    clamp_bits = encode_activation_bound(activation_parameters.clamp_limit, name="clamp_limit")
    if not 0 < home_experts < spec.local_experts:
        raise ValueError("An MX replica graph requires an original home bank and guest slots")
    if row_only_input and not forward:
        raise ValueError("Row-only input quantization requires an MX forward graph")
    if packed_input and not row_only_input:
        raise ValueError("Packed native input requires a row-only MX Push forward graph")
    values = _MXTaskValues(tp=1, ep=spec.ep_size, seq_size=spec.local_num_tokens,
                           all_expert_num=spec.num_experts, top_k=spec.top_k,
                           compute_stages=4 if forward else 6 + spec.recompute.activation,
                           dispatch_mode=spec.dispatch_mode)
    specs = _buffer_specs(spec, forward, replica=True)
    if packed_input:
        specs[0].dtype_size = specs[2].dtype_size = 1
    shared = include_shared and spec.shared_intermediate_size is not None
    if shared != (shared_tilings is not None) or (shared and not forward and shared_tilings.backward is None):
        raise ValueError("Replica shared matmuls require matching local tilings")
    graph = ComputeGraph(prefer_insertion_order=shared)
    gmms, quants, bmms = [], [], []
    _add_transport(graph, specs, forward=forward, dispatch_split=spec.dispatch_split,
                   combine_split=spec.combine_split, quantize_source=False)
    glist, qtable, probability_port = _declare_routed(
        graph, specs, schedule, home_experts, row_only_input, clamp_bits, gmms, quants)
    shared_buffers, candidates, scratch_bytes = (), (), 0
    if shared:
        # Replica queues gate the shared tail on dX even when ordinary Pull would use routed_cube_done.
        shared_spec = replace(spec, prioritize_routed=False)
        shared_buffers, candidates, scratch_bytes = add_shared_expert(
            graph, shared_spec, forward, specs, specs[qtable], bmms, quants, clamp_bits, shared_tilings, head_only=True)
    graph.propagate_splits(values)
    if probability_port:
        # The replica operand is attached to the already split token tasks.
        declare_mx_probability_transport(graph, spec, forward=forward, position=probability_port)
    cfg = _lower_tasks(graph, schedule, values, glist, gmms, quants, candidates)
    _rotate_cubes(gmms, spec.hidden_size)
    cfg.schedule_info['mx_rotate_cubes'] = True
    gradient_ready = _mx_gradient_ready_events(cfg, spec.local_experts, schedule.cubes) if not forward else ()
    native_operator = 'HyperMegaMoeMxfp8' if forward else 'HyperMegaMoeMxfp8Grad'
    return MXFP8Runtime(
        graph, cfg, serialize_mx_gmm_descriptors(gmms), serialize_mx_quant_descriptors(quants),
        buffer_count=len(specs) + len(shared_buffers), bmm_descriptors=b"".join(bmms),
        transport_schedule=f'{spec.schedule_policy}/QP1', native_operator=native_operator,
        gradient_ready_events=gradient_ready, shared_buffer_names=shared_buffers,
        shared_scratch_bytes=scratch_bytes, shared_rows=shared_tilings.rows if shared and forward else None,
    )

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
"""MoE scheduling policies; task mathematics, transport and runtime remain separate."""
import argparse
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
from itertools import chain
import json
from pathlib import Path
from types import MappingProxyType

from hyper_multicore.experimental import (
    CubeScheduleOptions, MegaMoePriorityOptions, MegaMoeSchedulerOptions, PhaseScheduleOptions,
    VectorScheduleOptions,
)
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, EVENT_PAIR_FLAG, TaskAiCoreType, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.worker_queues import (
    EXPLICIT_QUEUE_LAYOUTS, MAX_READY_LOOKAHEAD, install_worker_queues, worker_queue_bounds,
)
from .preset import BASE_PRESET
from .spec import SharedBackwardStage, SharedForwardStage
from .transport import TRANSPORT_TASKS, transport_queues

REPLICA_HELPERS = 4
MX_GRADIENT_CUBE_CORES = 32
TWO_EXPERT_PIPELINE = 'two_expert_pipeline'
BUILDER_ORDER = 'builder_order'
TOKEN_WAVE = 'token_wave'
_SHARED_EXPERT_STAGES = {
    'forward': frozenset(stage.value for stage in SharedForwardStage),
    'backward': frozenset(stage.value for stage in SharedBackwardStage),
}


def _validate_phase_options(options, direction, *, default_sharing="default"):
    """Normalize a phase override and reject choices outside whole-expert scheduling."""
    if options is None:
        if default_sharing == "default":
            return None
        options = PhaseScheduleOptions()
    if not isinstance(options, PhaseScheduleOptions):
        raise TypeError(f"scheduler.{direction} must be PhaseScheduleOptions")
    if not isinstance(options.cube, CubeScheduleOptions) or not isinstance(options.vector, VectorScheduleOptions):
        raise TypeError(f"scheduler.{direction} requires CubeScheduleOptions and VectorScheduleOptions")
    for role in (options.cube, options.vector):
        if role.order not in (None, TWO_EXPERT_PIPELINE, BUILDER_ORDER):
            raise ValueError(f"scheduler.{direction} order must be two_expert_pipeline or builder_order")
    sharing = options.vector.comm_aiv_work_sharing
    if sharing is None:
        sharing = default_sharing
    if sharing not in ("default", "swiglu_grad_quant"):
        raise ValueError(
            f"scheduler.{direction}.vector.comm_aiv_work_sharing must be default or swiglu_grad_quant"
        )
    if direction == "forward" and sharing != "default":
        raise ValueError("Vector swiglu_grad_quant currently requires a backward plan")
    if sharing == "default" and options.cube.order is None and options.vector.order is None:
        return None
    return replace(options, vector=replace(options.vector, comm_aiv_work_sharing=sharing))


def _resolve_replay(options, defaults, enabled):
    """Explicit early columns can enable routed priority outside the default ready window."""
    count = options.early_replay_quant_experts
    whole_expert = options.policy != TOKEN_WAVE
    routed = enabled and (not whole_expert or options.queue_ready_lookahead == 8 or bool(count))
    if count is None:
        count = defaults.early_replay_quant_experts if routed and whole_expert else 0
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError('early_replay_quant_experts must be a non-negative integer')
    if count and not (routed and whole_expert):
        raise ValueError('Positive early_replay_quant_experts requires whole-expert MXFP8 input replay '
                         'and routed priority')
    return routed, count


def _resolve_priority(options, defaults, *, shared, replay):
    """Resolve routed replay and shared prefixes, preserving explicit zero and empty overrides."""
    priority = options.priority
    if not isinstance(priority, MegaMoePriorityOptions):
        raise TypeError('scheduler.priority must be MegaMoePriorityOptions')
    enabled = defaults.priority.routed if priority.routed is None else priority.routed
    if not isinstance(enabled, bool):
        raise TypeError('scheduler.priority.routed must be a boolean')
    routed, count = _resolve_replay(options, defaults, enabled and replay)
    stages = defaults.priority.shared if shared and priority.shared is None else priority.shared
    return replace(options, priority=replace(priority, shared=stages, routed=routed),
                   early_replay_quant_experts=count)


def _resolve_lookahead(options, defaults):
    """Validate user windows even when Token Wave controls its own ready queues."""
    value = defaults.queue_ready_lookahead if options.queue_ready_lookahead is None else options.queue_ready_lookahead
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_READY_LOOKAHEAD:
        raise ValueError(f"MegaMoE queue ready lookahead must be an integer in [1, {MAX_READY_LOOKAHEAD}]")
    return defaults.queue_ready_lookahead if options.policy == TOKEN_WAVE else value


def validate_schedule_options(
    options: MegaMoeSchedulerOptions | None, *,
    defaults: MegaMoeSchedulerOptions = BASE_PRESET.tuning_options.scheduler,
    shared: bool = False, replay: bool = False,
) -> MegaMoeSchedulerOptions:
    """Validate explicit options before binding a device-specific profile."""
    if options is not None and not isinstance(options, MegaMoeSchedulerOptions):
        raise TypeError('scheduler must be MegaMoeSchedulerOptions or None')
    options = options or MegaMoeSchedulerOptions()
    if options.policy is not None:
        describe_schedule_policy(options.policy)
    value = _resolve_lookahead(options, defaults)
    if options.lowering not in ('auto', 'dense', 'compact'):
        raise ValueError('MegaMoE lowering must be auto, dense or compact')
    for name, flag in (('batch_experts', options.batch_experts), ('nominal_schedule', options.nominal_schedule)):
        if flag is not None and not isinstance(flag, bool):
            raise TypeError(f'{name} must be bool or None')
    options = replace(
        options, queue_ready_lookahead=value,
        forward=_validate_phase_options(options.forward, "forward"),
        backward=_validate_phase_options(
            options.backward, "backward", default_sharing=defaults.backward.vector.comm_aiv_work_sharing,
        ),
    )
    if options.policy == TOKEN_WAVE and (options.forward is not None or options.backward is not None):
        raise ValueError("Token Wave requires its joint Cube/Vector schedule without phase overrides")
    return _resolve_priority(options, defaults, shared=shared, replay=replay)


def resolve_compute_split(tuning, scheduler, precision):
    """Resolve the row granularity before the execution configuration is shared."""
    split = tuning.compute_split
    if scheduler.policy != TOKEN_WAVE:
        if split is not None:
            raise ValueError('compute_split requires MegaMoE policy="token_wave"')
        return None
    if precision != 'mxfp8' or (tuning.dispatch_mode == 'push' and tuning.forward_dispatch_dtype != 'mxfp8'):
        raise ValueError('token_wave requires MXFP8 Pull or indexed MXFP8 Push')
    if scheduler.lowering != 'auto':
        raise ValueError('token_wave requires lowering="auto"')
    if split is None:
        return 256
    # pylint: disable-next=unidiomatic-typecheck
    if type(split) is not int or split not in (256, 512):
        raise ValueError('token_wave compute_split must be 256 or 512')
    return split


def resolve_shared_stage_endpoints(
    options: MegaMoeSchedulerOptions, *, has_shared_expert: bool,
) -> tuple[str | None, str | None]:
    """Validate and snapshot the forward and backward endpoints."""
    priority = options.priority.shared
    if priority is None:
        return None, None
    if not isinstance(priority, Mapping):
        raise TypeError("scheduler.priority.shared must map 'forward' or 'backward' to a shared expert stage")
    if priority and not has_shared_expert:
        raise ValueError("scheduler.priority.shared requires an enabled MXFP8 shared expert")
    endpoints = {}
    for direction, endpoint in priority.items():
        if not isinstance(direction, str) or direction not in _SHARED_EXPERT_STAGES:
            raise ValueError(f"Unknown scheduler.priority.shared direction {direction!r}. Use 'forward' or 'backward'.")
        stages = _SHARED_EXPERT_STAGES[direction]
        if not isinstance(endpoint, str) or endpoint not in stages:
            raise ValueError(
                f"Invalid scheduler.priority.shared {direction} stage {endpoint!r}. Expected one of {sorted(stages)}."
            )
        endpoints[direction] = endpoint
    return endpoints.get('forward'), endpoints.get('backward')


@dataclass(frozen=True)
class ExpertStages:
    """Bind logical math roles to existing task ranges, without changing the DAG."""
    ranges: dict
    front_cubes: tuple
    tail_cubes: tuple
    deferred_cubes: tuple
    vectors: tuple
    cores: int
    experts: int
    builder_cubes: tuple
    builder_vectors: tuple

    def tasks(self, role, expert, lane):
        """Return the tasks for an expert stage and worker."""
        begin, count = self.ranges[role]
        if count % self.experts:
            raise ValueError(f'Stage {role} does not partition over local experts')
        width = count // self.experts
        return range(begin + expert * width + lane, begin + (expert + 1) * width, self.cores)


def _project_expert_tasks(indices, roles, ranges, cores, experts):
    """Project builder task indices onto their expert math lanes."""
    queues = [[] for _ in range(cores)]
    for tid in indices:
        for role in roles:
            begin, count = ranges[role]
            if begin <= tid < begin + count:
                width = count // experts
                queues[(tid - begin) % width % cores].append(int(tid))
                break
    return tuple(tuple(queue) for queue in queues)


def _expert_stage_aliases(graph, spec, forward):
    """Map mathematical roles to the operators that implement them."""
    # These are mathematical roles, not descriptor ports or physical worker IDs.
    if spec.precision == 'bf16':
        activation = graph.get_op('activation')
        aliases = {'up': 'up_proj', 'down': 'down_proj', 'dw_down': 'w2_grad', 'da': 'act_grad',
                   'dx': 'gate_grad', 'dw_up': 'w1_grad',
                   'activation': activation.name, 'activation_grad': activation.name}
    else:
        aliases = {'activation': 'swiglu_quant', 'dw_down': 'dw2', 'dw_up': 'dw1',
                   'quant_input': 'quant_x' if forward else 'quant_dy', 'activation_grad': 'swiglu_grad_quant'}
    return aliases


def _expert_stages(graph, spec, forward, cfg, cube_path=(), deferred_cubes=(), *,
                   backward_cubes=('dw_down', 'da', 'dx', 'dw_up')):
    """Identify which expert and math stage own each scheduled task."""
    aliases = _expert_stage_aliases(graph, spec, forward)
    cubes = ('up', 'down') if forward else backward_cubes
    front = 1 if forward else 2
    tail = len(cubes)
    if cube_path:
        cube_roles = {aliases.get(role, role): role for role in cubes}
        cubes = tuple(cube_roles[op] for op in (*cube_path, *deferred_cubes))
        front, tail = 1, len(cube_path)
    vectors = ('activation',) if forward else ('activation_grad',)
    if spec.precision == 'mxfp8' and (not forward or spec.forward_dispatch_dtype == 'bf16'):
        restore = ('restore_activation',) if not forward and spec.recompute.activation else ()
        vectors = ('quant_input', *restore, *vectors)
    offsets, offset = {}, 0
    for op in graph.topological_sort():
        offsets[op.name] = (offset, op.task_num)
        offset += op.task_num
    if 'restore_input_quant' in offsets:
        vectors += ('restore_input_quant',)
    ranges = {role: offsets[aliases.get(role, role)] for role in (*cubes, *vectors)}
    if 'requantize_x_col' in offsets:
        ranges['requantize_x_col'] = offsets['requantize_x_col']
    cube_indices = cfg.cube_task_indices[:cfg.task_index_num[0]]
    if cube_path:
        # The routed plan supplies the stage order; tasks within each stage keep their builder order.
        cube_ranges = (ranges[role] for role in cubes)
        cube_indices = chain.from_iterable(range(begin, begin + count) for begin, count in cube_ranges)
    return ExpertStages(MappingProxyType(ranges), cubes[:front], cubes[front:tail], cubes[tail:], vectors,
                        spec.num_cube_cores, spec.local_experts,
                        _project_expert_tasks(cube_indices, cubes, ranges, spec.num_cube_cores, spec.local_experts),
                        _project_expert_tasks(cfg.vector_task_indices[:cfg.task_index_num[1]], vectors, ranges,
                                              spec.num_cube_cores, spec.local_experts))


def _two_expert_cube_queues(stages, precision, forward):
    """Order routed Cube work and release the penultimate Combine early when applicable."""
    advance_tail = forward and precision == 'mxfp8' and stages.experts > 2
    return _interleave_cube_queues(stages, advance_tail=advance_tail)


def _interleave_cube_queues(stages, *, advance_tail):
    """Alternate the current expert's front with its predecessor's tail."""
    cubes = [[] for _ in range(stages.cores)]
    cube_order = []
    for expert in range(stages.experts + 1):
        front = [(role, expert) for role in stages.front_cubes] if expert < stages.experts else []
        tail = [(role, expert - 1) for role in stages.tail_cubes] if expert else []
        if advance_tail and expert == stages.experts - 1:
            # Release the penultimate Combine while the last expert computes.
            cube_order.extend(tail + front)
        else:
            cube_order.extend(front + tail)
    for lane in range(stages.cores):
        for role, expert in cube_order:
            cubes[lane].extend(stages.tasks(role, expert, lane))
        for role in stages.deferred_cubes:
            for expert in range(stages.experts):
                cubes[lane].extend(stages.tasks(role, expert, lane))
    return cubes


def _two_expert_vector_queues(stages):
    """Prepare the next expert before running the current expert's activation stage."""
    vectors = [[] for _ in range(2 * stages.cores)]
    preparation = stages.vectors[:-1]
    for lane in range(stages.cores):
        for role in preparation:
            vectors[2 * lane].extend(stages.tasks(role, 0, lane))
        for expert in range(stages.experts):
            if expert + 1 < stages.experts:
                for role in preparation:
                    vectors[2 * lane].extend(stages.tasks(role, expert + 1, lane))
            vectors[2 * lane].extend(stages.tasks(stages.vectors[-1], expert, lane))
    return vectors


def _builder_vector_queues(stages):
    """Place builder-order Vector computation on its original workers."""
    vectors = [[] for _ in range(2 * stages.cores)]
    for lane, queue in enumerate(stages.builder_vectors):
        vectors[2 * lane] = list(queue)
    return vectors


_WHOLE_EXPERT_POLICIES = (TWO_EXPERT_PIPELINE, BUILDER_ORDER)


def list_schedule_policies():
    """List the supported explicit scheduling policies."""
    return (*_WHOLE_EXPERT_POLICIES, TOKEN_WAVE)


def describe_schedule_policy(name):
    """Describe the requested scheduling policy."""
    if name == TOKEN_WAVE:
        return {'name': name, 'precision': ['mxfp8'], 'phases': ['forward', 'backward'],
                'queue_ready_lookahead': None, 'transport_fifo': True, 'architecture': 'arch35'}
    if name not in _WHOLE_EXPERT_POLICIES:
        raise ValueError(f'Unknown MegaMoE schedule policy {name!r}; available: {list_schedule_policies()}')
    return {'name': name, 'precision': ['bf16', 'mxfp8'], 'phases': ['forward', 'backward'],
            'queue_ready_lookahead': list(range(1, MAX_READY_LOOKAHEAD + 1)), 'transport_fifo': True,
            'architecture': 'arch35'}


def _shared_cube_producers(cfg, shared_candidates, output_event):
    """Keep eligible shared producers of Vector work reachable before routed dW drains."""
    def dependencies(task):
        event = task.dependent_event
        if event == EVENT_INVALID_ID:
            return ()
        if event & EVENT_PAIR_FLAG:
            pair = cfg.all_events[event & ~EVENT_PAIR_FLAG]
            return pair.first_event, pair.second_event
        return (event,)

    producers = {}
    for tid in shared_candidates:
        event = cfg.all_tasks[tid].trigger_event
        if event != EVENT_INVALID_ID:
            producers.setdefault(event, []).append(tid)
    pending = [event for tid in shared_candidates
               if cfg.all_tasks[tid].task_aicore_type == TaskAiCoreType.TASK_AICORE_VECTOR
               for event in dependencies(cfg.all_tasks[tid])]
    if output_event != EVENT_INVALID_ID:
        pending.append(output_event)
    visited, cubes = set(), set()
    while pending:
        event = pending.pop()
        if event in visited:
            continue
        visited.add(event)
        for tid in producers.get(event, ()):
            task = cfg.all_tasks[tid]
            if task.task_aicore_type == TaskAiCoreType.TASK_AICORE_CUBE:
                cubes.add(tid)
            pending.extend(dependencies(task))
    return cubes


def _defer_input_columns(stages, vectors, fifo):
    """Use idle AIV0 slots after ready routed and shared work, never the transport lanes."""
    if 'requantize_x_col' not in stages.ranges:
        return
    for lane in range(stages.cores):
        for expert in range(stages.experts):
            tasks = stages.tasks('requantize_x_col', expert, lane)
            vectors[2 * lane].extend(tasks)
            fifo.update(tasks)


def _shared_restore_activation_tasks(graph):
    """Locate shared activation-restore task IDs without hardcoding offsets."""
    offset = 0
    for op in graph.topological_sort():
        if op.name == 'shared_restore_activation':
            return range(offset, offset + op.task_num)
        offset += op.task_num
    return range(0)


def _expert_math_queues(stages, spec, forward, wave_transfers, cube_order, vector_order):
    """Leave routed descriptors as templates only when token waves own execution."""
    templates = ()
    if spec.schedule_policy == TOKEN_WAVE:
        # Wave workers use routed math descriptors as templates. Their physical
        # math queues contain only the tasks appended after routed execution.
        cubes = [[] for _ in range(stages.cores)]
        math = ()
        templates = set(chain.from_iterable((*stages.builder_cubes, *stages.builder_vectors)))
        templates.update(wave_transfers)
    else:
        cubes = (_two_expert_cube_queues(stages, spec.precision, forward) if cube_order == TWO_EXPERT_PIPELINE
                 else [list(queue) for queue in stages.builder_cubes])
        math = (_two_expert_vector_queues(stages) if vector_order == TWO_EXPERT_PIPELINE
                else _builder_vector_queues(stages))
    return cubes, math, templates


@dataclass(frozen=True)
class _SharedPriorities:
    """Shared producers, deferred weight candidates and primary-queue promotion."""

    producers: set
    vectors: set
    weights: set
    promote: bool
    window: set
    fifo: set


def _shared_priorities(cfg, spec, shared_candidates, weight_candidates, shared_output_event, shared_ready_depth):
    """Keep dX producers visible while routed dW is still in flight."""
    producers = _shared_cube_producers(cfg, shared_candidates, shared_output_event) if weight_candidates else set()
    shared_vectors = set()
    shared_weight_cubes = set()
    promote_shared_primary = False
    if producers and shared_output_event != EVENT_INVALID_ID and shared_ready_depth == 1:
        # Promote shared vector producers and shared weight cubes out of FIFO so
        # neither stalls behind routed work or RoutedCubeDone.
        shared_vectors = {tid for tid in shared_candidates
                          if cfg.all_tasks[tid].task_aicore_type == TaskAiCoreType.TASK_AICORE_VECTOR}
        shared_weight_cubes = {tid for tid in shared_candidates
                               if cfg.all_tasks[tid].task_aicore_type == TaskAiCoreType.TASK_AICORE_CUBE} - producers
        promote_shared_primary = (spec.ready_depth or 0) > 1
    window_candidates = set(weight_candidates) | shared_weight_cubes | (
        set() if promote_shared_primary else producers | shared_vectors)
    if shared_ready_depth > 1:
        window_candidates.update(shared_candidates)
    fifo = set(shared_candidates) - window_candidates - (
        producers | shared_vectors if promote_shared_primary else set())
    return _SharedPriorities(producers, shared_vectors, shared_weight_cubes, promote_shared_primary,
                             window_candidates, fifo)


def _defer_weight_queues(cfg, cubes, weight_candidates):
    """Order independent dW candidates by expert before shared candidates are inserted."""
    if weight_candidates:
        for queue in cubes:
            weights = [tid for tid in queue if tid in weight_candidates]
            queue[:] = [tid for tid in queue if tid not in weight_candidates]
            queue.extend(sorted(weights, key=lambda tid: cfg.all_tasks[tid].task_index))


def _append_tails(cfg, spec, cubes, vectors, tail_tasks, vector_epilogue):
    """Place restores and epilogues on the same lanes that own their row partitions."""
    for task_id in tail_tasks:
        task = cfg.all_tasks[task_id]
        lane = task.task_index % spec.num_cube_cores
        on_cube = task.task_aicore_type == TaskAiCoreType.TASK_AICORE_CUBE
        queue = cubes[lane] if on_cube else vectors[2 * lane]
        queue.append(task_id)
    for task_id in vector_epilogue:
        task = cfg.all_tasks[task_id]
        # Half-width restores use only AIV0. Full-width epilogues use both AIVs.
        stride = len(vectors) // task.task_split_num
        vectors[stride * task.task_index].append(task_id)


def _order_shared_cubes(cubes, plan, weight_candidates):
    """Run dX producers first, followed by ordinary work and both dW groups."""
    if not plan.producers:
        return
    if not plan.promote:
        for queue in cubes:
            queue.sort(key=lambda tid: tid not in plan.producers)
        return

    def _priority(tid):
        if tid in plan.producers:
            return 0
        if tid in plan.weights:
            return 2
        if tid in weight_candidates:
            return 3
        return 1

    for queue in cubes:
        queue.sort(key=_priority)


def _order_shared_vectors(graph, vectors, plan):
    """Keep shared activation restore behind the shared dX dependencies."""
    if not plan.vectors:
        return
    shared_restore = set(_shared_restore_activation_tasks(graph))
    for queue in vectors:
        if plan.promote:
            queue.sort(key=lambda tid: 2 if tid not in plan.vectors else int(tid in shared_restore))
        elif not (shared_restore & plan.vectors).isdisjoint(queue):
            queue.sort(key=lambda tid: tid in shared_restore)


def _primary_depths(depth, cubes, vectors, plan):
    """Make room in primary lookahead for promoted shared work on math lanes."""
    if not plan.promote:
        return depth, [depth if i % 2 == 0 else 0 for i in range(len(vectors))]
    extra = max(sum(tid in plan.producers for tid in q) for q in cubes)
    vector_depths = [min(MAX_READY_LOOKAHEAD, depth + sum(tid in plan.vectors for tid in queue))
                     if i % 2 == 0 else 0 for i, queue in enumerate(vectors)]
    return min(MAX_READY_LOOKAHEAD, depth + extra), vector_depths


def _candidate_depths(cubes, vectors, plan, shared_ready_depth):
    """Limit the candidate region by its actual length on each engine."""
    if shared_ready_depth > 1:
        return [shared_ready_depth] * (len(cubes) + len(vectors))
    cube = 1
    if plan.window:
        cube = min(MAX_READY_LOOKAHEAD, max(sum(t in plan.window for t in q) for q in cubes))
    vector = [1] * len(vectors)
    if not plan.promote:
        vector = [max(1, min(MAX_READY_LOOKAHEAD, sum(t in plan.vectors for t in q))) for q in vectors]
    return [cube] * len(cubes) + vector


def configure_expert_queues(cfg, graph, spec, *, forward, cube_path=(), deferred_cubes=(), tail_tasks=(),
                          shared_candidates=(), weight_candidates=(), shared_output_event=EVENT_INVALID_ID,
                          vector_epilogue=(), wave_transfers=(), shared_ready_depth=1, bf16_replica_helpers=False):
    """Compile a policy over fixed QP0 owners and serialize the existing queue ABI."""
    if spec.schedule_policy == 'auto':
        spec = replace(spec, schedule_policy=TWO_EXPERT_PIPELINE)
    stages = _expert_stages(graph, spec, forward, cfg, cube_path, deferred_cubes)
    describe_schedule_policy(spec.schedule_policy)
    phase = spec.forward_schedule if forward else spec.backward_schedule
    cube_order = (phase.cube.order if phase is not None else None) or spec.schedule_policy
    vector_order = (phase.vector.order if phase is not None else None) or spec.schedule_policy
    cubes, math, templates = _expert_math_queues(stages, spec, forward, wave_transfers, cube_order, vector_order)
    plan = _shared_priorities(cfg, spec, shared_candidates, weight_candidates, shared_output_event, shared_ready_depth)
    _defer_weight_queues(cfg, cubes, weight_candidates)
    communication = [tid for tid in cfg.vector_task_indices[:cfg.task_index_num[1]]
                     if tid not in wave_transfers
                     and cfg.all_tasks[tid].task_type in (*TRANSPORT_TASKS, TaskType.TASK_TERMINATE)]
    if bf16_replica_helpers:
        _reserve_replica_workers(math, mx=False)
    vectors = transport_queues(cfg, spec, communication)
    for queue, compute in zip(vectors, math):
        queue.extend(compute)
    _append_tails(cfg, spec, cubes, vectors, tail_tasks, vector_epilogue)
    _order_shared_cubes(cubes, plan, weight_candidates)
    _order_shared_vectors(graph, vectors, plan)
    cube_depth, vector_depths = _primary_depths(spec.ready_depth or 0, cubes, vectors, plan)
    candidate_depths = _candidate_depths(cubes, vectors, plan, shared_ready_depth)
    _defer_input_columns(stages, vectors, plan.fifo)
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cube_depth,
        vector_ready_depths=vector_depths,
        candidate_tasks=plan.window, candidate_depths=candidate_depths,
        fifo_candidates=plan.fifo, template_tasks=templates,
    )
    result.schedule_info = {'policy': spec.schedule_policy, 'precision': spec.precision,
                            'phase': 'forward' if forward else 'backward',
                            'ep_size': spec.ep_size, 'ep_rank': spec.rank_id,
                            'stages': dict(stages.ranges)}
    if phase is not None:
        result.schedule_info.update(
            cube_order=cube_order, vector_order=vector_order,
            comm_aiv_work_sharing=phase.vector.comm_aiv_work_sharing, vector_tasks_moved=0,
        )
    return result


def _paired_waves(stages, roles, lane):
    """Issue the next producer before consuming the preceding half-expert."""
    producers, consumers = [], []
    for expert in range(stages.experts):
        starts, ends = (stages.tasks(role, expert, lane) for role in roles)
        if len(starts) != 2 or len(ends) != 2:
            raise ValueError("Each MX row wave requires a complete producer and consumer pair")
        producers.extend(starts)
        consumers.extend(ends)
    middle = [task for pair in zip(producers[1:], consumers[:-1]) for task in pair]
    return [producers[0], *middle, consumers[-1]]


def _reserve_replica_workers(vectors, *, mx):
    """Redistribute work after freeing even AIVs, keeping the MX producer windows in order."""
    lanes = vectors[::2]
    active = len(lanes) - REPLICA_HELPERS
    if active <= 0:
        raise ValueError("Replica helpers require additional math workers")
    if mx:
        if len(lanes) != MX_GRADIENT_CUBE_CORES or len({len(queue) for queue in lanes}) != 1:
            raise ValueError(f"MX gradient helpers require {MX_GRADIENT_CUBE_CORES} equal logical math queues")
        work = list(chain.from_iterable(zip(*lanes)))
    else:
        work = sorted(chain.from_iterable(lanes))
    for lane in range(len(lanes)):
        vectors[2 * lane] = [] if lane < REPLICA_HELPERS else work[lane - REPLICA_HELPERS::active]


def _replica_math_queues(stages, policy, forward, guest_bands):
    """Keep the replica's front-first order and reserve its vector helpers."""
    if guest_bands:
        roles = stages.front_cubes + stages.tail_cubes
        cubes = ([_paired_waves(stages, roles, lane) for lane in range(stages.cores)]
                 if forward else _interleave_cube_queues(stages, advance_tail=False))
        # Only the even AIVs after the weight helpers execute paired waves.
        math = replace(stages, cores=stages.cores - REPLICA_HELPERS)
        vectors = [[] for _ in range(2 * stages.cores)]
        if 'restore_activation' in math.vectors:
            # Both dY waves publish their probabilities before whole-expert replay.
            # Replay also writes the unweighted activation consumed by both grad waves.
            vectors[2 * REPLICA_HELPERS::2] = _two_expert_vector_queues(math)[::2]
        else:
            vectors[2 * REPLICA_HELPERS::2] = [_paired_waves(math, math.vectors, i) for i in range(math.cores)]
        return cubes, vectors
    if policy == BUILDER_ORDER:
        cubes = [list(queue) for queue in stages.builder_cubes]
        math = _builder_vector_queues(stages)
    else:
        cubes = _interleave_cube_queues(stages, advance_tail=False)
        math = _two_expert_vector_queues(stages)
    _reserve_replica_workers(math, mx=True)
    return cubes, math


def _replica_transport_tasks(cfg, local_stripes):
    """Keep extra local stripes adjacent to the first piece on each peer FIFO."""
    communication = [tid for tid in cfg.vector_task_indices[:cfg.task_index_num[1]]
                     if cfg.all_tasks[tid].task_type in (*TRANSPORT_TASKS, TaskType.TASK_TERMINATE)]
    if local_stripes:
        pieces = {}
        for tid in communication:
            task = cfg.all_tasks[tid]
            sizes = task.inputs[3]
            pieces.setdefault((task.task_type, sizes.input_position, sizes.base_ptr_offset), []).append(tid)
        communication = [tid for parts in pieces.values() for tid in parts]
    return communication


def _place_replica_shared_tasks(cfg, shared_tasks, cubes, math):
    """Place each logical Dense task on a math queue of the same core type."""
    for tid in shared_tasks:
        task = cfg.all_tasks[tid]
        if task.task_aicore_type == TaskAiCoreType.TASK_AICORE_CUBE:
            cubes[task.task_index % len(cubes)].append(tid)
        else:
            lane = REPLICA_HELPERS + task.task_index % (len(cubes) - REPLICA_HELPERS)
            math[2 * lane].append(tid)


def _configure_mx_replica_queues(cfg, graph, spec, *, forward, activation_first, guest_bands, local_stripes,
                                 shared_tasks=(), shared_candidates=()):
    """Compile a policy over fixed QP0 owners and serialize the existing queue ABI."""
    # Bits 5..7 carry packed offsets, empty credits and stripes on this wire.
    if spec.udma_dual_qp or spec.pair_peer_puts:
        raise ValueError("Replica transport cannot use ordinary dual or paired puts")
    if spec.schedule_policy == 'auto':
        spec = replace(spec, schedule_policy=TWO_EXPERT_PIPELINE)
    # Keep both weight gradients ahead of dX, regardless of which producer starts first.
    order = ('da', 'dw_down', 'dw_up', 'dx') if activation_first else ('dw_down', 'da', 'dw_up', 'dx')
    stages = _expert_stages(graph, spec, forward, cfg, backward_cubes=order)
    if stages.cores != MX_GRADIENT_CUBE_CORES or spec.schedule_policy not in (TWO_EXPERT_PIPELINE, BUILDER_ORDER):
        raise ValueError("Unsupported MX replica scheduler geometry")
    cubes, math = _replica_math_queues(stages, spec.schedule_policy, forward, guest_bands)
    communication = _replica_transport_tasks(cfg, local_stripes)
    # MxGradientWorker assigns team 1 to odd workers 3,5,7,9. Leaving
    # those queues empty lets them enter the return protocol immediately.
    # Worker 1 must remain eligible for the terminate task.
    reserved = tuple(range(3, 3 + 2 * REPLICA_HELPERS, 2)) if guest_bands and not forward else ()
    vectors = transport_queues(cfg, spec, communication, local_stripes=local_stripes, reserved=reserved)
    _place_replica_shared_tasks(cfg, shared_tasks, cubes, math)
    # The A5 MX replica graph uses UDMA. Transport keeps its QP0 polling interval.
    for tid in chain.from_iterable((*cubes, *math)):
        cfg.all_tasks[tid].dependency_poll_interval_us = 5
    for queue, compute in zip(vectors, math):
        queue.extend(compute)
    depth = spec.ready_depth or 0
    result = install_worker_queues(cfg, cubes, vectors, cube_ready_depth=depth,
                                   vector_ready_depths=[depth, 0] * stages.cores, fifo_candidates=shared_candidates)
    result.schedule_info = {'policy': spec.schedule_policy, 'precision': spec.precision,
                            'phase': 'forward' if forward else 'backward',
                            'ep_size': spec.ep_size, 'ep_rank': spec.rank_id,
                            'stages': dict(stages.ranges)}
    if guest_bands:
        result.schedule_info.update(mx_direct_workers=stages.cores - REPLICA_HELPERS, mx_vector_waves=True)
    if reserved:
        result.schedule_info['mx_return_workers'] = reserved
    return result


def _describe_worker_queues(cfg, token_wave):
    """List the explicit tasks assigned to each worker and its candidate queues."""
    cubes = cfg.num_workers // 2
    queues = []
    for worker, queue in enumerate(cfg.worker_queues):
        if token_wave and queue.begin == queue.end and (worker < cubes or (worker - cubes) % 2 == 0):
            continue
        indices = cfg.cube_task_indices if worker < cubes else cfg.vector_task_indices
        tasks = [int(tid) for tid in indices[queue.begin:queue.end:queue.stride]]
        entry = {'kind': 'aic' if worker < cubes else 'aiv',
                 'worker': worker if worker < cubes else worker - cubes,
                 'queue_ready_lookahead': queue.ready_depth, 'tasks': tasks}
        split, fifo_begin = worker_queue_bounds(cfg, worker)
        if split < fifo_begin:
            entry['candidate_tasks'] = tasks[split - queue.begin:fifo_begin - queue.begin]
            entry['candidate_ready_depth'] = cfg.worker_candidate_depths[worker] if cfg.worker_candidate_depths else 1
        if fifo_begin < queue.end:
            entry['fifo_candidate_tasks'] = tasks[fifo_begin - queue.begin:]
        queues.append(entry)
    return queues


def explain_schedule(cfg):
    """Export static execution queues and identify any device-scheduled math templates."""
    if cfg.queue_layout not in EXPLICIT_QUEUE_LAYOUTS:
        return {'layout': 'implicit'}
    schedule = getattr(cfg, 'schedule_info', {})
    token_wave = schedule.get('policy') == TOKEN_WAVE
    dispatch, dispatch_count = schedule.get('push_dispatch_tasks', (0, 0))
    queues = _describe_worker_queues(cfg, token_wave)
    tasks = {}
    for tid in (tid for queue in queues for tid in queue['tasks']):
        task = cfg.all_tasks[tid]
        entry = {'type': int(task.task_type), 'dependent_event': int(task.dependent_event),
                 'trigger_event': int(task.trigger_event)}
        if task.dependent_event != EVENT_INVALID_ID and task.dependent_event & EVENT_PAIR_FLAG:
            pair = cfg.all_events[entry.pop('dependent_event') & ~EVENT_PAIR_FLAG]
            entry['dependent_events'] = [pair.first_event, pair.second_event]
        if token_wave and task.task_type == TaskType.TASK_SHMEM_GET_MEM:
            entry = {'type': int(task.task_type), 'completion': 'tile_rows'}
        elif token_wave and task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
            if dispatch <= tid < dispatch + dispatch_count:
                entry = {'type': int(task.task_type), 'completion': 'remote_tile_rows'}
            else:
                entry.pop('dependent_event')
                entry['readiness'] = 'last_gmm_tiles'
        tasks[tid] = entry
    result = {'layout': 'explicit', 'schedule': schedule, 'queues': queues, 'tasks': tasks,
            'event_triggers': list(cfg.all_event_num_triggers[:cfg.event_capacity])}
    result['plan_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    result['runtime_sha256'] = hashlib.sha256(serialize_runtime_config(cfg)).hexdigest()
    return result


def main():
    """Inspect or compare the scheduling policies from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('list', 'describe', 'compare'))
    parser.add_argument('items', nargs='*')
    args = parser.parse_args()
    if args.action == 'list':
        result = [describe_schedule_policy(name) for name in list_schedule_policies()]
    elif args.action == 'describe' and len(args.items) == 1:
        result = describe_schedule_policy(args.items[0])
    elif args.action == 'compare' and len(args.items) == 2:
        a, b = (json.loads(Path(path).read_text(encoding="utf-8")) for path in args.items)
        result = {key: {'left': a.get(key), 'right': b.get(key)}
                  for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
    else:
        parser.error('describe requires one policy; compare requires two exported JSON paths')
        return
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

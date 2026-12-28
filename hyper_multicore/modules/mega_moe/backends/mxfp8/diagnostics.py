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
"""MX task profiling bindings; tensor dumps require a separate physical-view contract."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Any, Callable, Sequence

from hyper_multicore.diagnostics.api import prepare_mega_kernel_diagnostics
from hyper_multicore.diagnostics.common.graph import operator_stage_name
from hyper_multicore.diagnostics.common.session import _get_active_session
from .launch_contract import MAX_GRAPH_BUFFERS, RUNTIME_INPUT_COUNT
from .profile_plan import schedule_capture
from .token_wave import read_token_wave_packets, token_wave_profile_records, uses_wave_input_replay

_SCOPE = ContextVar('mx_profile_scope', default=None)


@contextmanager
def mx_profile_scope(*, layer: str, phase: str = 'forward') -> Iterator[None]:
    """Optional caller labels; no model identity or filtering inside the component."""
    if not isinstance(layer, str) or not layer or phase not in ('forward', 'recompute', 'backward'):
        raise ValueError('MX profile scope requires a layer and forward/recompute/backward phase')
    token = _SCOPE.set({'layer': layer, 'phase': phase})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def current_mx_profile_scope() -> dict[str, str] | None:
    """Return the current layer and phase used for profiling."""
    return _SCOPE.get()


@dataclass(frozen=True)
class MxProfileOwnerContext:
    """Retain the expert topology for task attribution."""
    spec: Any


def resolve_mx_profile_owner(operator: Any, task: Any, context: MxProfileOwnerContext) -> int | None:
    """Map the profiled native task to its global expert."""
    if operator.name.startswith(("shared_", "backward_")):
        return None
    spec = context.spec
    base = spec.rank_id * spec.local_experts
    if operator.name in ('dispatch', 'combine', 'restore_input_dispatch'):
        tasks_per_expert, remainder = divmod(task.task_split_num, spec.num_experts)
        if remainder or not tasks_per_expert:
            raise ValueError('MX transport profiling requires a whole task count per global expert.')
        expert = task.task_index // tasks_per_expert
        if not 0 <= expert < spec.num_experts:
            raise ValueError('MX transport profiling expert index is out of range.')
        if operator.name != 'combine' and spec.dispatch_mode == 'push':
            return expert
        return base + expert % spec.local_experts
    workers, remainder = divmod(operator.task_num, spec.local_experts)
    if remainder or not workers:
        raise ValueError('MX compute profiling requires a whole worker count per local expert.')
    expert = task.task_index // workers
    if not 0 <= expert < spec.local_experts:
        raise ValueError('MX compute profiling expert index is out of range.')
    return base + expert


def mx_profile_bindings(buffers: Sequence[Any], runtime: Any, events: Any) -> list[Any]:
    """Expand the logical operand list for the profiler."""
    if not 1 <= len(buffers) <= MAX_GRAPH_BUFFERS:
        raise ValueError(f'MX profiling requires 1..{MAX_GRAPH_BUFFERS} business buffers.')
    # This is the expanded device input_list, not the compact Torch TensorList ABI.
    return list(buffers) + [None] * (MAX_GRAPH_BUFFERS - len(buffers)) + [runtime, events, None, None]


def mx_profile_capture_enabled() -> bool:
    """Select profiling and reject unsupported diagnostic modes."""
    session = _get_active_session()
    if session is None or not session.should_prepare_call():
        return False
    if _get_active_session('profiler') is not session:
        raise RuntimeError('MX tensor dumps are unsupported; only the task profiler has a physical ABI contract.')
    return True


_DISPATCH_INDEX_PREFETCH = 0x1000C
WAVE_SUBMIT_DESC = 0x10020
WAVE_FIX_DESC = 0x10021
EXPERT_COMPLETE_DESC = 0x10022
TILE_BLOCK_DESC = 0x10023
EXPERT_TASK_COMPLETE_DESC = 0x10024
TILE_QUANT_DESC = 0x10025
TILE_READY_WAIT_DESC = 0x10026
TILE_TRIGGER_DESC = 0x10027
TILE_FIX_TRIGGER_DESC = 0x10028
TILE_COLUMN_BLOCK_DESC = 0x10029


def prepare_mx_diagnostics(host: Any, spec: Any, device: Any) -> Any:
    """Create the profiler binding for this native graph."""
    floors = (token_wave_profile_records(host.wave_descriptor, spec.local_experts, host.config, host.gmm_descriptors)
              if host.wave_descriptor else None)
    if floors and host.shared_buffer_names:
        def max_tasks(queues: Sequence[Any]) -> int:
            """Count the longest worker queue for the profiler record budget."""
            return max(len(range(queue.begin, queue.end, queue.stride)) for queue in queues)

        cubes = spec.num_cube_cores
        queues = host.config.worker_queues
        aic, aiv = max_tasks(queues[:cubes]), max_tasks(queues[cubes::2])
        early = spec.shared_stage_endpoints[0 if host.config.schedule_info['phase'] == 'forward' else 1] is not None
        for name, records in (('wave', 1), ('task', 3 + early)):
            cube_floor, vector_floor = floors[name]
            floors[name] = (cube_floor + records * aic, vector_floor + records * aiv)
    if host.native_operator == 'HyperMegaMoeMxfp8':
        # Each worker emits at most one record per additional forward stage.
        extra = (int(spec.fuse_token_permute) + int(spec.fuse_token_unpermute)
                 + int(spec.forward_dispatch_dtype == "mxfp8") + 5 * int(spec.fuse_route_metadata))
    else:
        # The BF16 fast path also records the leader's rendezvous.
        extra = int(bool(host.row_plan.replay_ready)) + int(spec.fuse_token_permute)
    if extra and floors:
        floors = {name: (aic, aiv + extra) for name, (aic, aiv) in floors.items()}
    elif extra:
        queues = host.config.worker_queues[spec.num_cube_cores:]
        vector_records = max((4 * len(range(q.begin, q.end, q.stride)) for q in queues), default=0)
        floors = {'task': (0, vector_records + extra)}
    return prepare_mega_kernel_diagnostics(
        host.graph, host.config, kernel_name=host.native_operator, parameter_count=RUNTIME_INPUT_COUNT, device=device,
        rank=spec.rank_id, owner_label='Expert', owner_resolver=resolve_mx_profile_owner,
        owner_context=MxProfileOwnerContext(spec), execution_mode='event_driven',
        vector_worker_stride=1,
        profile_record_floors=floors,
        profile_stage_names={_DISPATCH_INDEX_PREFETCH: 'Dispatch_IndexPrefetch',
                             0x1000D: 'TokenUnpermute', 0x1000E: 'QuantXRow',
                             0x1000F: 'ReadyHandshake', 0x10010: 'WaitForDispatchReady',
                             0x10011: 'WaitForQuantXRow', 0x10012: 'QuantDyRow',
                             0x10013: 'WaitForQuantDyRow',
                             0x10014: 'PrepareReplayX', 0x10015: 'RouteHistogram',
                             0x10016: 'PublishRouteCountsAndPack', 0x10017: 'WaitForRouteCounts',
                             0x10018: 'RouteMetadata', 0x10019: 'JoinRouteCounts',
                             0x1001A: 'TokenUnpermuteExpertOrder'},
        profile_separate_spans=frozenset({_DISPATCH_INDEX_PREFETCH}),
        format_profile_record=_format_wave_profile_record if host.wave_descriptor else None,
    )


_WAVE_CONTROL_DESCRIPTORS = (WAVE_SUBMIT_DESC, WAVE_FIX_DESC, EXPERT_COMPLETE_DESC, TILE_FIX_TRIGGER_DESC)


def _format_wave_control_record(event, detailed, stage, index):
    """Decode Wave completion and publication records."""
    args = event["args"]
    desc = args["desc_id"]
    owner = args.pop("owner_id", 0xFFFFFFFF)
    task_id = args.pop("task_id")
    args.pop("stage_task_index")
    args.pop("task_number")
    if desc == WAVE_SUBMIT_DESC:
        args.update(wave_id=index, group_count=owner, end_kind="submit")
        event["name"] = f"{stage}_wave{index}" if detailed else f"{stage} wave"
    elif desc == WAVE_FIX_DESC:
        args.update(tile_id=index, end_kind="fix_observed")
        event["name"] = f"{stage}_FIX_task{index + 1}_tile_{index}" if detailed else f"{stage} FIX"
    elif desc == TILE_FIX_TRIGGER_DESC:
        args.update(desc_id=0x10007, tile_id=index, end_kind="publish")
        event["name"] = f"{stage}_TriggerEvent" + (f"_task{index + 1}" if detailed else "")
    else:
        args.update(schedule_index=index, task_template_id=task_id, end_kind="complete")
        event["name"] = stage


def _wave_task_name(stage, index, owner, detailed, owner_label):
    """Format a stable display name while leaving task identity in its own fields."""
    if not detailed:
        return stage
    prefix = "" if owner is None else f"{owner_label}{owner}_"
    return f"{prefix}{stage}_task{index + 1}"


def _format_wave_profile_record(event, detailed, owner_label, resolve_task):
    """Interpret only the Wave component's descriptor IDs in a decoded record."""
    args = event["args"]
    desc = args["desc_id"]
    stage = args.get("task_stage", "Compute")
    index = args["stage_task_index"]
    if desc in _WAVE_CONTROL_DESCRIPTORS:
        _format_wave_control_record(event, detailed, stage, index)
        return

    tile_descriptors = (TILE_BLOCK_DESC, TILE_COLUMN_BLOCK_DESC, TILE_QUANT_DESC,
                        TILE_READY_WAIT_DESC, TILE_TRIGGER_DESC)
    if desc not in tile_descriptors and desc != EXPERT_TASK_COMPLETE_DESC:
        return
    task = None if resolve_task is None else resolve_task(args["task_id"])
    if desc == EXPERT_TASK_COMPLETE_DESC:
        args["end_kind"] = "complete"
        if task is not None:
            index = task.task_index
    else:
        if desc in (TILE_BLOCK_DESC, TILE_COLUMN_BLOCK_DESC):
            index, args["m_block_in_tile"] = divmod(index, 2)
        args["tile_id"] = index
    if task is not None:
        args.update(stage_task_index=task.task_index, task_number=task.task_index + 1, desc_id=task.profile_desc_id)
    else:
        args.update(stage_task_index=index, task_number=index + 1)
    if desc == TILE_COLUMN_BLOCK_DESC:
        args["n_block"] = args.pop("owner_id", 0xFFFFFFFF)
        if task is not None and task.profile_owner_id != 0xFFFFFFFF:
            args["owner_id"] = task.profile_owner_id
    if desc == TILE_READY_WAIT_DESC:
        stage, args["desc_id"] = "ReadyQueueWait", 0x10008
    elif desc == TILE_TRIGGER_DESC:
        stage, args["desc_id"] = f"{stage}_TriggerEvent", 0x10007
    event["name"] = _wave_task_name(stage, index, args.get("owner_id"), detailed, owner_label)


def _transfer_profile_tiles(args, transport, spec, expert_starts):
    """Resolve the same expert-local intersection as the transfer worker."""
    offsets, sizes, split, mode = transport
    fragments = (spec.local_num_tokens + split - 1) // split
    route, slot = divmod(args['stage_task_index'], fragments)
    if mode == 'push' and route // spec.local_experts != spec.rank_id:
        return ()
    rows = min(split, sizes[route] // spec.hidden_size - slot * split)
    if rows <= 0:
        return ()
    row_start, tile_start = expert_starts[route % spec.local_experts]
    offset = offsets[route] // spec.hidden_size + slot * split - row_start
    first = tile_start + offset // spec.compute_split
    last = tile_start + (offset + rows - 1) // spec.compute_split
    return tuple(range(first, last + 1))


def _wave_trace_membership(packets, wave_stages):
    """Index packet membership for both wave and tile events."""
    names = {}
    tiles_by_wave = {}
    waves_by_tile = {}
    experts_by_schedule = {}
    for wave_id, (stage, members) in enumerate(packets):
        if stage < 2:
            name = wave_stages[stage]
            names[wave_id] = f'{name}_wave{wave_id}'
            tiles_by_wave[wave_id] = members
            for tile in members:
                waves_by_tile[name, tile] = wave_id
        else:
            experts_by_schedule[wave_id] = members[0]
    return names, tiles_by_wave, waves_by_tile, experts_by_schedule


def _append_wave_tile_labels(event, args, tiles, detailed):
    """Append the observed tile membership to the trace event."""
    if tiles:
        args['tile_ids'] = list(tiles)
        if len(tiles) == 1:
            args['tile_id'] = tiles[0]
        if detailed:
            event['name'] += ''.join(f'_tile_{tile}' for tile in tiles)


def _annotate_token_wave_trace(trace, *, spec, quant_stages, wave_stages, packets, row_ends, transport,
                               resolve_task_index):
    """Add exact Wave membership and row-tile labels to a completed invocation."""
    events = [event for event in trace['traceEvents'] if event['ph'] == 'X']
    if not events:
        return
    detailed = trace['megaKernelCycleTrace']['detailedTaskNames']
    names, tiles_by_wave, waves_by_tile, experts_by_schedule = _wave_trace_membership(packets, wave_stages)

    tile_counts = [(end - start + spec.compute_split - 1) // spec.compute_split
                   for start, end in zip(row_ends, row_ends[1:])]
    expert_starts = tuple(zip(row_ends, accumulate(tile_counts, initial=0)))
    for event in events:
        args = event['args']
        stage = args.get('task_stage')
        tiles = ()
        if args.get('end_kind') == 'fix_observed':
            tile = args['tile_id']
            wave = waves_by_tile.get((stage, tile))
            base = names[wave] if wave is not None else stage
            if wave is not None:
                args['wave_id'] = wave
            if detailed:
                event['name'] = f'{base}_FIX_task{tile + 1}'
            tiles = (tile,)
        elif 'wave_id' in args:
            wave = args['wave_id']
            if detailed:
                event['name'] = names[wave]
            tiles = tiles_by_wave[wave]
        elif 'schedule_index' in args:
            local_expert = experts_by_schedule[args.pop('schedule_index')]
            expert = spec.rank_id * spec.local_experts + local_expert
            index = local_expert * spec.num_cube_cores + args['block_id']
            args.update(task_id=args.pop('task_template_id') + index, owner_id=expert,
                        stage_task_index=index, task_number=index + 1)
            if detailed:
                event['name'] = f'Expert{expert}_{stage}_task{index + 1}'
        elif 'tile_id' in args:
            tiles = (args['tile_id'],)
            if detailed and args.get('n_block', -1) >= spec.num_cube_cores:
                event['name'] += f"_n_{args['n_block']}"
        elif stage in quant_stages:
            tiles = (args['stage_task_index'],)
            index = resolve_task_index(args['task_id'])
            args.update(stage_task_index=index, task_number=index + 1)
        elif stage in transport:
            tiles = _transfer_profile_tiles(args, transport[stage], spec, expert_starts)
        _append_wave_tile_labels(event, args, tiles, detailed)


def _capture_token_wave_annotation(granularity, *, spec, quant_stages, wave_stages, descriptor, scratch,
                                   group_list, routes, resolve_task_index, replay_dispatch=None):
    """Snapshot only per-invocation metadata and release Device tensors at the drain."""
    packets = read_token_wave_packets(scratch, descriptor, spec.local_experts) if granularity == 'wave' else ()
    transport = {stage: (offsets.cpu().tolist(), sizes.cpu().tolist(), split, mode)
                 for stage, (offsets, sizes, split, mode) in routes.items()}
    if replay_dispatch is not None:
        replay, dispatch = replay_dispatch
        transport[replay] = transport[dispatch]
    return partial(_annotate_token_wave_trace, spec=spec, quant_stages=quant_stages, wave_stages=wave_stages,
                   packets=packets, row_ends=[0, *group_list.cpu().tolist()], transport=transport,
                   resolve_task_index=resolve_task_index)


def _token_wave_annotation_capture(buffers, host, spec, direction):
    """Bind read-only route operands and stage labels from the launch graph."""
    graph = host.graph
    quant, activation, first, last = (('quant_x', 'swiglu_quant', 'up', 'down') if direction == 'forward'
                                      else ('quant_dy', 'swiglu_grad_quant', 'da', 'dx'))
    quantized_forward = direction == 'forward' and spec.forward_dispatch_dtype == 'mxfp8'
    quant_ops = (activation,) if quantized_forward else (quant, activation)
    quant_stages = tuple(operator_stage_name(graph.get_op(op)) for op in quant_ops)
    wave_stages = tuple(operator_stage_name(graph.get_op(op)) for op in (first, last))
    transport = {}
    # A Pull reads its local destination. A Combine writes from its local source.
    for role, offset_slot in (('dispatch', 0), ('combine', 2)):
        op = graph.get_op(role)
        positions = op.param_positions
        mode = spec.dispatch_mode if role == 'dispatch' else 'combine'
        transport[operator_stage_name(op)] = (
            buffers[positions[offset_slot]], buffers[positions[3]], op.split_value, mode)
    replay_dispatch = None
    if direction == 'backward' and uses_wave_input_replay(spec):
        replay_dispatch = tuple(operator_stage_name(graph.get_op(role))
                                for role in ('restore_input_dispatch', 'dispatch'))
    return partial(_capture_token_wave_annotation, spec=spec, quant_stages=quant_stages, wave_stages=wave_stages,
                   descriptor=host.wave_descriptor, scratch=buffers[-1],
                   group_list=buffers[graph.get_op(first).param_positions[2]], routes=transport,
                   replay_dispatch=replay_dispatch,
                   resolve_task_index=lambda task_id: int(host.config.all_tasks[task_id].task_index))


def profile_mx_launch(buffers: Sequence[Any], runtime: Any, events: Any,
                      direction: str, prepare: Callable, launch: Callable, *, scope: dict | None = None,
                      binding=None) -> None:
    """Submit the graph through the shared diagnostic lifecycle."""
    parameters = mx_profile_bindings(buffers, runtime.runtime, events)
    if runtime.wave is not None:
        capture = _token_wave_annotation_capture(buffers, runtime.host, runtime.spec, direction)
    else:
        phase = scope.get('phase', direction) if scope else direction
        capture = schedule_capture(buffers, runtime.host, runtime.spec, phase, binding=binding)
    with runtime.diagnostics.launch(
            parameters, direction=direction, event_counters=events, tags=scope,
            capture_trace_annotation=capture) as call:
        # Use master's diagnostic lifecycle; normal launches bypass it entirely.
        descriptor = prepare(buffers, call.runtime_config_tensor, call.event_counters, runtime.spec)
        launch(buffers, call.runtime_config_tensor, call.event_counters, call.diagnostic_buffer, descriptor)

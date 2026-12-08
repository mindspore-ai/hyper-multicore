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
from typing import Any, Callable, Sequence

from hyper_multicore.diagnostics.api import prepare_mega_kernel_diagnostics
from hyper_multicore.diagnostics.common.session import _get_active_session

from .launch_contract import MAX_GRAPH_BUFFERS, RUNTIME_INPUT_COUNT
from .token_wave import token_wave_profile_records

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
        if operator.name == 'dispatch' and spec.dispatch_mode == 'push':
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


def token_wave_track(core_type: int, block_id: int) -> tuple[str, int]:
    """Place Cube lanes before the two Vector workers paired with each Cube."""
    if core_type == 1:
        return f"AIC/{block_id}", block_id
    return f"AIV{block_id % 2}/{block_id // 2}", (1 + block_id % 2) * 32 + block_id // 2


_DISPATCH_INDEX_PREFETCH = 0x1000C


def prepare_mx_diagnostics(host: Any, spec: Any, device: Any) -> Any:
    """Create the profiler binding for this native graph."""
    floors = None
    if host.wave_descriptor:
        floors = token_wave_profile_records(host.wave_descriptor, spec.local_experts)
    if ((spec.fuse_token_permute or spec.fuse_token_unpermute)
            and host.native_operator == 'HyperMegaMoeMxfp8' and not host.wave_descriptor):
        cfg = host.config
        queues = [range(q.begin, q.end, q.stride) for q in cfg.worker_queues[spec.num_cube_cores:]]
        # Reserve records for the worker prologue, prefetch and Unpermute.
        vector_records = max((4 * len(queue) for queue in queues), default=0)
        vector_records += (int(spec.fuse_token_permute) + int(spec.fuse_token_unpermute)
                           + int(spec.forward_dispatch_dtype == "mxfp8"))
        floors = {'task': (0, vector_records)}
    return prepare_mega_kernel_diagnostics(
        host.graph, host.config, kernel_name=host.native_operator, parameter_count=RUNTIME_INPUT_COUNT, device=device,
        rank=spec.rank_id, owner_label='Expert', owner_resolver=resolve_mx_profile_owner,
        owner_context=MxProfileOwnerContext(spec), execution_mode='event_driven',
        vector_worker_stride=1,
        profile_record_floors=floors,
        profile_track=token_wave_track if host.wave_descriptor else None,
        profile_stage_names={_DISPATCH_INDEX_PREFETCH: 'Dispatch_IndexPrefetch',
                             0x1000D: 'TokenUnpermute', 0x1000E: 'QuantXRow',
                             0x1000F: 'ReadyHandshake', 0x10010: 'WaitForDispatchReady',
                             0x10011: 'WaitForQuantXRow', 0x10012: 'QuantDyRow',
                             0x10013: 'WaitForQuantDyRow'},
        profile_separate_spans=frozenset({_DISPATCH_INDEX_PREFETCH}),
    )


def profile_mx_launch(
    buffers: Sequence[Any], runtime: Any, events: Any, spec: Any, direction: str,
    prepare: Callable, launch: Callable, *, scope: dict[str, str] | None = None,
) -> None:
    """Submit the graph through the shared diagnostic lifecycle."""
    parameters = mx_profile_bindings(buffers, runtime.runtime, events)
    with runtime.diagnostics.launch(
            parameters, direction=direction, event_counters=events, tags=scope) as call:
        # Use master's diagnostic lifecycle; normal launches bypass it entirely.
        descriptor = prepare(buffers, call.runtime_config_tensor, call.event_counters, spec)
        launch(buffers, call.runtime_config_tensor, call.event_counters, call.diagnostic_buffer, descriptor)

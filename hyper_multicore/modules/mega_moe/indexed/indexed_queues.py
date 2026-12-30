# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Project backward worklists from the shared indexed graph and task descriptors."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.runtime import RUNTIME_HEADER_BYTES, copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues, serialize_worker_queues
from ..capabilities import require_indexed_features
from ..hot_replica.mx_gradient import GRADIENT_HELPERS, GRADIENT_TEAMS
from ..preset import BASE_PRESET
from ..transport import validate_peer_pairs, validate_transport_owners
from ..execution import task_ranges
from .vector_schedule import _worker_layout

if TYPE_CHECKING:
    from ..spec import MegaMoeSpec
    from .graph import MXFP8Runtime

_HOME_QUEUES = 0x4D585101
_TRANSFER = {'dispatch', 'restore_input_dispatch', 'combine'}
_LOCAL = {'quant_dy', 'restore_activation', 'swiglu_grad_quant',
          'da', 'dx', 'dw1', 'dw2', 'restore_input_quant'}
_JOIN = {'combine', 'routed_cube_done'}


def _guest_tasks(ranges, spec, retain_last=False):
    """Keep the original physical strides for all transfer, math and join descriptors."""
    width, home = spec.local_experts, spec.indexed_home_experts
    result = set()
    for name, tasks in ranges.items():
        if not tasks or name.startswith('shared_') or name == 'backward_restore_dx':
            continue
        if name in _LOCAL:
            groups = width
        elif name in _TRANSFER:
            groups = spec.num_experts
        elif name == 'routed_cube_done':
            groups = len(tasks)
        else:
            return None
        parts, remainder = divmod(len(tasks), groups)
        if remainder or groups % width:
            return None
        result.update(t for i, t in enumerate(tasks) if home <= i // parts % width < width - retain_last)
    return result


def _move_tail(source, target, restore, joins, candidates, fifo):
    """Keep every producer ahead of the restore which can depend on shared dX."""
    owned = [t for t in source if t in restore]
    other = [t for t in target if t in restore]
    if len(owned) != 1 or len(other) != 1:
        return False
    task, partner = owned[0], other[0]
    if any((task in group) != (partner in group) for group in (candidates, fifo)):
        return False
    source.remove(task)
    target.insert(target.index(partner) + 1, task)
    for credit in [t for t in source if t in joins]:
        source.remove(credit)
        # install_worker_queues partitions each list by priority, stably.
        if credit in candidates:
            target.append(credit)
        else:
            target.insert(target.index(partner), credit)
    return True


def _release_readers(vectors, ranges, candidates, fifo):
    """Let the workers in MxGradientWorker start their return as soon as possible."""
    restore = ranges.get('backward_restore_dx', ())
    joins = ranges.get('routed_cube_done', ())
    extra = GRADIENT_HELPERS * (GRADIENT_TEAMS - 1)
    if len(restore) != len(vectors) or len(vectors) < 4 * (extra + 1) or not fifo.isdisjoint(joins):
        return False
    # The first team uses even AIVs. The additional teams skip the odd Ready leader.
    for start, count in ((0, GRADIENT_HELPERS), (3, extra)):
        for index in range(start, start + 2 * count, 2):
            target = index + 2 * (count + start % 2)
            if not _move_tail(vectors[index], vectors[target], restore, joins, candidates, fifo):
                return False
    return True


def _replay_cube_order(host, spec):
    """Keep the Cube lanes on the same expert projection while reusing dY."""
    phase = spec.backward_schedule
    if (not spec.recompute.permute or spec.recompute.activation or spec.shared_intermediate_size is not None
            or spec.schedule_policy != 'auto' or (phase and phase.cube.order is not None)
            or spec.ready_depth != BASE_PRESET.tuning_options.scheduler.queue_ready_lookahead
            or not require_indexed_features(spec).mapped):
        return ()
    ranges = task_ranges(host.graph)
    if 'restore_input_dispatch' not in ranges:
        return ()
    cores = spec.num_cube_cores
    down, activation, dx, up = (ranges[op][::cores] for op in ('dw2', 'da', 'dx', 'dw1'))
    # Pull can return the preceding expert's dX as the next dY pair finishes.
    # Push keeps all pairs together. Both leave dW1 behind input replay.
    order = []
    pending_dx = iter(dx)
    for i, (weight, grad) in enumerate(zip(down, activation)):
        order.extend((weight, grad))
        if i and spec.dispatch_mode == 'pull':
            order.append(next(pending_dx))
    order.extend(pending_dx)
    order.extend(up)
    return order


def _project_queues(host, spec, skip, *, release=False, order=()):
    """Project local worklists without changing the owner of any transport task."""
    cfg, cores = host.config, spec.num_cube_cores
    ranges = task_ranges(host.graph)
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    if release and not _release_readers(vectors, ranges, candidates, fifo):
        return None
    if order:
        cubes = [[base + lane for base in order] for lane in range(cores)]
        candidates.difference_update(*cubes)
    for queue in cubes + vectors:
        queue[:] = [t for t in queue if t not in skip]
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=1 if order else cfg.worker_queues[0].ready_depth,
        vector_ready_depths=[q.ready_depth for q in cfg.worker_queues[cores:]],
        candidate_tasks=candidates - skip, fifo_candidates=fifo - skip,
        candidate_depths=cfg.worker_candidate_depths, template_tasks=skip,
    )
    if release:
        validate_transport_owners(result, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(result, spec, vectors)
    # All other dependencies are per-slot, including remote Dispatch credits.
    for name in _JOIN.intersection(ranges):
        for task in skip.intersection(ranges[name]):
            result.all_event_num_triggers[cfg.all_tasks[task].trigger_event] -= 1
    return result


def _home_queues(host: MXFP8Runtime, spec: MegaMoeSpec, retain_last=False):
    """Elide unused guest slots without changing the physical slot stride."""
    skip = _guest_tasks(task_ranges(host.graph), spec, retain_last)
    return _project_queues(host, spec, skip) if skip else None


def _queue_image(home):
    # Only triggers and worklists differ. The normal header still controls diagnostics.
    home.worker_queue_offset = RUNTIME_HEADER_BYTES + 4 * (home.event_capacity + 2 * home.task_capacity)
    return b"".join((memoryview(home).cast("B")[:RUNTIME_HEADER_BYTES], bytes(home.all_event_num_triggers),
                     bytes(home.cube_task_indices), bytes(home.vector_task_indices), serialize_worker_queues(home)))


def with_home_queues(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Attach an alternate queue view. Both paths share all descriptors and event pairs."""
    if not (spec.indexed_home_experts and spec.fuse_route_metadata and spec.compute_split is None
            and spec.prioritize_routed and hasattr(host.config, 'worker_queues')):
        return host
    # Project both shorter views from the same full order and TN fences.
    order = _replay_cube_order(host, spec)
    if order:
        host = replace(host, config=_project_queues(host, spec, set(), order=order))
    home = _home_queues(host, spec)
    if home is None:
        return host
    image = _queue_image(home)
    # Empty calls have no readers. Keep their original dX parallelism.
    active = None if order else _project_queues(host, spec, set(), release=True)
    if active is not None:
        host = replace(host, config=active)
    version = _HOME_QUEUES
    # A narrow match only assigns the last physical slot. A capacity repair
    # can fill any of them and must continue to use the unmodified queues.
    if spec.local_experts > spec.indexed_home_experts + 1:
        single = _home_queues(host, spec, retain_last=True)
        if single is not None:
            image += bytes(-len(image) % 64) + _queue_image(single)
            version += 1
    cfg = copy_runtime_config(host.config)
    cfg.runtime_extension = version, image
    return replace(host, config=cfg)

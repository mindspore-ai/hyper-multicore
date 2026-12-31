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
"""Project backward worklists from the same indexed Push graph and task descriptors."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.tasks.alltoall import ShmemTransferEngine, ShmemTransferOptions
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.scheduler.runtime import RUNTIME_HEADER_BYTES, copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues, serialize_worker_queues
from ...hot_replica.mx_gradient import GRADIENT_HELPERS, GRADIENT_TEAMS
from ...spec import indexed_flag
from ...transport import PAIR_ROLE_MASK, validate_peer_pairs, validate_transport_owners
from .indexed_schedule import apply_reserve_prefetch_helpers
from .shared_first import apply_shared_first
from .vector_schedule import _worker_layout, task_ranges

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime

_HOME_QUEUES = 0x4D585101
_TRANSFER = {'dispatch', 'restore_input_dispatch', 'combine'}
_LOCAL = {'quant_dy', 'restore_activation', 'swiglu_grad_quant',
          'da', 'dx', 'dw1', 'dw2', 'restore_input_quant'}
_JOIN = {'combine', 'routed_cube_done'}


def _balanced_push_transport(spec, qps):
    """Check the topology and transport used by the paired Push queues."""
    # One rank-relative odd lane per peer. Leave at least as many even
    # lanes for math and RestoreDx as there are weight-prefetch helpers.
    return (
        spec.architecture == 3510 and spec.num_cube_cores == spec.ep_size and not spec.ep_size % 2
        and spec.num_cube_cores >= 2 * GRADIENT_HELPERS
        and spec.local_experts > 0 and spec.top_k > 0 and spec.device_replica_planner
        and not spec.indexed_moonep
        and spec.transport_engine == 'udma' and qps == 8 and all((spec.udma_dual_qp, spec.pair_peer_puts))
        and spec.dispatch_mode == 'push' and spec.fuse_route_metadata and spec.fuse_token_permute
        and spec.forward_dispatch_dtype == spec.backward_dispatch_dtype == spec.input_replay_dtype == 'mxfp8'
    )


def use_balanced_indexed_push(spec: MegaMoeSpec, qps: int) -> bool:
    """Validate peer pairs and gradient reader capacity before expanding physical guest slots."""
    phase = spec.backward_schedule
    return (
        _balanced_push_transport(spec, qps)
        and spec.compute_split is None and spec.recompute.permute and spec.recompute.activation
        and spec.prioritize_routed and (spec.ready_depth or 0) > 1 and spec.fuse_backward_epilogue
        and spec.reduction_cores == 2 * spec.num_cube_cores and spec.partial_weight_grad_dtype == 'float32'
        and spec.forward_schedule is None and phase is not None and phase.cube.order is None
        and phase.vector.order is None and phase.vector.comm_aiv_work_sharing == 'swiglu_grad_quant'
    )


def _gradient_readers(workers):
    """Mirror MxGradientWorker and the maximum team count in MxGradientTargets::Assign."""
    even = range(0, 2 * GRADIENT_HELPERS, 2)
    # Odd lane 1 owns termination. Smaller devices admit only one additional team.
    extra = GRADIENT_HELPERS * (GRADIENT_TEAMS - 1)
    if workers < 2 + 2 * extra:
        extra = GRADIENT_HELPERS if workers >= 2 + 2 * GRADIENT_HELPERS else 0
    return (*even, *range(3, 3 + 2 * extra, 2))


def restore_worker_count(spec: MegaMoeSpec) -> int:
    """Give each AIV outside the gradient return teams one token partition."""
    reserved = len(_gradient_readers(2 * spec.num_cube_cores)) if spec.balanced_indexed_push else 0
    return 2 * spec.num_cube_cores - reserved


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


def _move_reader_joins(vectors, readers, joins):
    """Append the readers' Cube credits to non-reader queues of the same parity."""
    # Preserve the existing queues, appending joins before any newly
    # transferred restore. Wrap when several readers share a destination.
    for parity in (0, 1):
        lanes = [i for i in readers if i % 2 == parity]
        targets = [i for i in range(parity, len(vectors), 2) if i not in readers]
        # Defer the termination lane and the first free odd partner.
        targets = targets[2:] + targets[:2] if parity else targets
        for j, source in enumerate(lanes):
            dst = vectors[targets[j % len(targets)]]
            for credit in [t for t in vectors[source] if t in joins]:
                vectors[source].remove(credit)
                dst.append(credit)


def _restore_layout(vectors, readers, restore, joins, fifo):
    """Pair each occupied reader with a vacant non-reader lane."""
    owners = {i: t for i, q in enumerate(vectors) for t in q if t in restore}
    free = [i for i in range(len(vectors)) if i not in readers and i not in owners]
    sources = [i for i in readers if i in owners]
    if (len(free) != len(sources) or len(owners) != len(restore)
            or not fifo.isdisjoint(joins) or set(owners.values()) != set(restore)):
        raise ValueError("Unexpected indexed dX reader layout")
    return owners, sources, sorted(free, key=lambda i: i % 2)


def _spread_restore(vectors, restore, joins, candidates, fifo):
    """Reserve reader lanes while retaining one local dX partition per other lane."""
    readers = _gradient_readers(len(vectors))
    owners, sources, targets = _restore_layout(vectors, readers, restore, joins, fifo)
    _move_reader_joins(vectors, readers, joins)
    # Preserve each destination's queue class, including on small devices
    # where every original owner of that parity may itself be a reader.
    classes = {i % 2: (t in candidates, t in fifo) for i, t in owners.items()}
    for source, target in zip(sources, targets, strict=True):
        task = owners[source]
        vectors[source].remove(task)
        # A half-width epilogue has no odd owner to copy. Follow the
        # destination Combine FIFO after any borrowed gradient work.
        tail = classes.get(target % 2, (False, not fifo.isdisjoint(vectors[target])))
        for group, enabled in zip((candidates, fifo), tail):
            if enabled:
                group.add(task)
            else:
                group.discard(task)
        vectors[target].append(task)

    return True


def _release_readers(vectors, ranges, candidates, fifo, balanced):
    """Let the workers in MxGradientWorker start their return as soon as possible."""
    restore = ranges.get('backward_restore_dx', ())
    joins = ranges.get('routed_cube_done', ())
    extra = GRADIENT_HELPERS * (GRADIENT_TEAMS - 1)
    if balanced:
        return _spread_restore(vectors, restore, joins, candidates, fifo)
    if len(restore) != len(vectors) or len(vectors) < 4 * (extra + 1) or not fifo.isdisjoint(joins):
        return False
    # The first team uses even AIVs. The additional teams skip the odd Ready leader.
    for start, count in ((0, GRADIENT_HELPERS), (3, extra)):
        for index in range(start, start + 2 * count, 2):
            target = index + 2 * (count + start % 2)
            if not _move_tail(vectors[index], vectors[target], restore, joins, candidates, fifo):
                return False
    return True


def _rebalance_restore(cfg, groups, restore, n, top_k):
    """Repartition restore rows on a private copy and check exact coverage."""
    # PartitionRestoreRows repeats this split with the actual launch rows.
    width, extra = divmod(n, len(groups))
    cursor = 0
    for position, tasks in enumerate(groups):
        first = position * width + min(position, extra)
        chunk, tail = divmod(width + int(position < extra), len(tasks))
        for j, tid in enumerate(tasks):
            desc = cfg.all_tasks[tid]
            if (desc.task_type != TaskType.TASK_MX_RESTORE_DX or desc.task_split_value != top_k
                    or desc.extra_value_1 != 1 or len(groups) * len(tasks) >= 1 << 32
                    or desc.task_split_num != len(restore) or desc.task_index != tid - restore.start):
                return False
            desc.task_index = position * len(tasks) + j
            desc.task_split_num = len(groups) * len(tasks)
            # RestoreTokenGradient first divides the runtime rows among active lanes.
            desc.extra_value_1 = len(tasks)
            begin = first + j * chunk + min(j, tail)
            end = begin + chunk + int(j < tail)
            if cursor != begin or end < begin or end > n:
                return False
            cursor = end
    return cursor == n


def _even_restore_tasks(result, ranges, spec, vectors):
    """Equalize backward dX restoration across the active AIVs after _release_readers."""
    if not indexed_flag("EVEN_RESTORE", True):
        return result
    n = spec.local_num_tokens
    restore = ranges.get("backward_restore_dx", ())
    if n < 0 or not restore or restore.step != 1 or len(restore) != spec.reduction_cores:
        return result
    groups = [ids for queue in vectors if (ids := [tid for tid in queue if tid in restore])]
    if len(groups) in (0, len(restore)) or sorted(t for g in groups for t in g) != list(restore):
        return result
    # Give a longer lane slice to paired descriptors when its base length is odd.
    groups.sort(key=len, reverse=bool((n // len(groups)) % 2))
    cfg = copy_runtime_config(result)
    return cfg if _rebalance_restore(cfg, groups, restore, n, spec.top_k) else result


def _project_queues(host, spec, skip, *, release=False):
    """Reassign only local epilogues and credits. Ownership of transport tasks is fixed."""
    cfg, cores = host.config, spec.num_cube_cores
    ranges = task_ranges(host.graph)
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    if release and not _release_readers(vectors, ranges, candidates, fifo, spec.balanced_indexed_push):
        return None
    for queue in cubes + vectors:
        queue[:] = [t for t in queue if t not in skip]
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=[q.ready_depth for q in cfg.worker_queues[cores:]],
        candidate_tasks=candidates - skip, fifo_candidates=fifo - skip,
        candidate_depths=cfg.worker_candidate_depths, template_tasks=skip,
        poll_interval_us=cfg.worker_queues[0].poll_interval_us,
    )
    if release:
        validate_transport_owners(result, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(result, spec, vectors)
    # All other dependencies are per-slot, including remote Dispatch credits.
    for name in _JOIN.intersection(ranges):
        for task in skip.intersection(ranges[name]):
            result.all_event_num_triggers[cfg.all_tasks[task].trigger_event] -= 1
    if release:
        result = _even_restore_tasks(result, ranges, spec, vectors)
    return result


def _home_queues(host: MXFP8Runtime, spec: MegaMoeSpec, retain_last=False):
    """Elide unused guest slots without changing the physical slot stride."""
    skip = _guest_tasks(task_ranges(host.graph), spec, retain_last)
    return _project_queues(host, spec, skip) if skip else None


def _split_push(cfg, spec, ranges):
    """Swap matching peer halves for even dY slots and odd replay slots.

    Each task keeps its original descriptor, credit and queue position within
    the slot. The second writer uses QPs 6/7, distinct from the ordinary
    owner (0/1) and the four replica return lanes (2..5).
    """
    indices = cfg.vector_task_indices
    ep = spec.ep_size
    dual = ShmemTransferEngine.UDMA | ShmemTransferOptions.DUAL_QP
    mask = dual | PAIR_ROLE_MASK
    for parity, name in enumerate(('dispatch', 'restore_input_dispatch')):
        positions = {}
        for lane, queue in enumerate(cfg.worker_queues[spec.num_cube_cores:]):
            for pos in range(queue.begin, queue.end, queue.stride):
                tid = indices[pos]
                if tid not in ranges[name]:
                    continue
                task = cfg.all_tasks[tid]
                fragments, remainder = divmod(task.task_split_num, spec.num_experts)
                if not fragments or remainder or task.extra_value_1 & mask != dual:
                    raise ValueError("Split Push requires an unpaired dual-QP expert grid")
                peer, slot = divmod(task.task_index, fragments * spec.local_experts)
                if lane != 2 * ((peer - spec.rank_id) % ep) + 1 or peer >= ep:
                    raise ValueError("Split Push requires rank-relative peer ownership")
                if (slot // fragments) % 2 == parity:
                    positions[peer, slot] = pos
        for (peer, slot), pos in positions.items():
            other = positions.get(((peer + ep // 2) % ep, slot))
            if other is None:
                raise ValueError("Split Push requires identical slot coverage across peers")
            if peer < ep // 2:
                indices[pos], indices[other] = indices[other], indices[pos]
    # Apply the split-Push Cube interval after queue projection. Keep the AIV cadence.
    for queue in cfg.worker_queues[:spec.num_cube_cores]:
        queue.poll_interval_us = 30


def _queue_image(home):
    # Only triggers and worklists differ. The normal header still controls diagnostics.
    home.worker_queue_offset = RUNTIME_HEADER_BYTES + 4 * (home.event_capacity + 2 * home.task_capacity)
    return b"".join((memoryview(home).cast("B")[:RUNTIME_HEADER_BYTES], bytes(home.all_event_num_triggers),
                     bytes(home.cube_task_indices), bytes(home.vector_task_indices), serialize_worker_queues(home)))


def _indexed_home_view(host, spec):
    """Return the guest-free schedule only for whole-expert indexed Push."""
    if not (spec.indexed_home_experts and spec.fuse_route_metadata and spec.compute_split is None
            and spec.dispatch_mode == 'push' and spec.prioritize_routed and hasattr(host.config, 'worker_queues')):
        return None
    return _home_queues(host, spec)


def with_home_queues(host: MXFP8Runtime, spec: MegaMoeSpec, *, shared_first: bool = False) -> MXFP8Runtime:
    """Attach an alternate queue view. Both paths share all descriptors and event pairs."""
    home = _indexed_home_view(host, spec)
    if home is None:
        return host
    split_push = spec.balanced_indexed_push and spec.activation_parameters.fp32
    ranges = task_ranges(host.graph)
    if split_push:
        _split_push(home, spec, ranges)
    image = _queue_image(home)
    # Empty calls have no readers but share the same dX descriptors.
    active = _project_queues(host, spec, set(), release=True)
    if active is not None:
        host = replace(host, config=active)
        host = apply_reserve_prefetch_helpers(host, spec)
    version = _HOME_QUEUES
    single = None
    # A narrow match only assigns the last physical slot. A capacity repair
    # can fill any of them and must continue to use the unmodified queues.
    if spec.local_experts > spec.indexed_home_experts + 1:
        single = _home_queues(host, spec, retain_last=True)
        if single is not None:
            if split_push:
                _split_push(single, spec, ranges)
            image += bytes(-len(image) % 64) + _queue_image(single)
            version += 1
    cfg = copy_runtime_config(host.config)
    if split_push:
        _split_push(cfg, spec, ranges)
    cfg.runtime_extension = version, image
    result = replace(host, config=cfg)
    if not shared_first:
        return result
    views = (home,) if single is None else (home, single)
    return apply_shared_first(result, spec, views)

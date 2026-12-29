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
"""Indexed HotReplica queue policies and activation quantization axes."""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import RuntimeConfigC, TaskType
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.scheduler.worker_queues import MAX_READY_LOOKAHEAD, install_worker_queues
from hyper_multicore.tasks.quantization_mxfp8 import MX_SWIGLU_TASK, MxQuantAxes
from ...hot_replica.mx_prefetch import MX_WEIGHT_HELPERS
from ...spec import BASE_INDEXED, IndexedPushDefaults, indexed_flag
from ...transport import PAIR_ROLE_MASK, TRANSPORT_TASKS, validate_peer_pairs, validate_transport_owners
from .vector_schedule import _borrow_partitions, _worker_layout, task_ranges, transport_prefix_ready

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime


def _whole_slot_queues(spec, cfg):
    """Independent math queues need two vector lanes per Cube and an indexed guest range."""
    return (spec.architecture == 3510 and spec.device_replica_planner and not spec.indexed_moonep
            and 0 < spec.indexed_home_experts < spec.local_experts
            and spec.compute_split is None and spec.dispatch_mode == "push" and spec.fuse_route_metadata
            and len(cfg.worker_queues) == 3 * spec.num_cube_cores)


def _has_fixed_queues(cfg):
    return bool(getattr(cfg, "template_task_ids", ()) or getattr(cfg, "runtime_extension", ()))


def _recomputes_activation(spec):
    return (spec.architecture == 3510 and spec.dispatch_mode == "push" and spec.fuse_route_metadata
            and spec.compute_split is None and spec.apply_probs_before_fc2
            and spec.recompute.activation and spec.forward_dispatch_dtype == "mxfp8")


def _matches_activation(cfg, stage, forward):
    """Verify the packed activation layout before dropping an unused quantization axis."""
    expected_in = [7, 6, 26] if forward else [9, 19, 32]
    expected_out = [8, 20, 21, 22] if forward else [5, 24]
    for offset, tid in enumerate(stage):
        task = cfg.all_tasks[tid]
        if (task.task_type != MX_SWIGLU_TASK or task.task_index != offset
                or task.extra_value_1 != MxQuantAxes.DUAL
                or [task.inputs[i].input_position for i in range(task.num_inputs)] != expected_in
                or [task.outputs[i].input_position for i in range(task.num_outputs)] != expected_out):
            return False
    return True


def apply_single_axis_activation(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Use ROW-only SwiGLU quant in Forward and COLUMN-only in Backward replay."""
    if not indexed_flag("SINGLE_AXIS_ACT", True):
        return host
    if not _recomputes_activation(spec):
        return host
    ranges = task_ranges(host.graph)
    forward = "swiglu_quant" in ranges
    if forward == ("restore_activation" in ranges):
        return host
    stage = ranges["swiglu_quant" if forward else "restore_activation"]
    cfg = copy_runtime_config(host.config)
    if getattr(cfg, "template_task_ids", ()):
        return host
    if forward:
        # Confirm no task consumes the dropped column output slots (21, 22).
        if any(t.inputs[j].input_position in (21, 22)
               for t in cfg.all_tasks[:cfg.task_num] for j in range(t.num_inputs)):
            return host
    if not _matches_activation(cfg, stage, forward):
        return host
    axis = MxQuantAxes.ROW if forward else MxQuantAxes.COLUMN
    for tid in stage:
        task = cfg.all_tasks[tid]
        task.extra_value_1 = axis
        task.num_outputs = 2
    if forward:
        node = host.graph.get_op("swiglu_quant")
        node.outputs = node.outputs[:2]
        node.param_positions = [t.param_position for t in node.inputs + node.outputs]
    return replace(host, config=cfg)


def _rotation_widths(cfg, spec, ranges, compute, transfers):
    """Check that arithmetic and transport descriptors are indexed in slot order."""
    widths = dict(compute)
    for name in transfers:
        parts, rem = divmod(len(ranges.get(name, ())), spec.num_experts)
        if rem or not parts:
            return {}
        widths[name] = parts
    for name, width in compute.items():
        if len(ranges.get(name, ())) != width * spec.local_experts:
            return {}
    for name in widths:
        if any(cfg.all_tasks[tid].task_index != i for i, tid in enumerate(ranges[name])):
            return {}
    return widths


def _complete_slot_order(spec, stage, tasks, width, repeats):
    """Require every slot and consecutive fragments from one peer for transfers."""
    slots = [((tid - stage.start) // width) % spec.local_experts for tid in tasks]
    if slots != [slot for slot in range(spec.local_experts) for _ in range(repeats)]:
        return False
    # An entire peer must move together, including every fragment in send order.
    if len(stage) == spec.num_experts * width and spec.ep_size > 1:
        start = tasks[0]
        if (start - stage.start) % (width * spec.local_experts) or tasks != list(range(start, start + len(tasks))):
            return False
    return True


def _rotate_slots(spec, queue, stage, width, repeats, *, region=None, allow_empty=False):
    """Move the final guest just before the last home slot, preserving fragment order."""
    positions = [i for i, tid in enumerate(queue) if tid in stage and (region is None or tid in region)]
    if allow_empty and not positions:
        return True
    tasks = [queue[i] for i in positions]
    if not _complete_slot_order(spec, stage, tasks, width, repeats):
        return False
    cut = (spec.indexed_home_experts - 1) * repeats
    rotated = tasks[:cut] + tasks[-repeats:] + tasks[cut:-repeats]
    for i, tid in zip(positions, rotated, strict=True):
        queue[i] = tid
    return True


def _rotate_forward_lanes(spec, cfg, queues, vectors, groups, ranges):
    """Rotate all three compute stages and both transfers as one schedule."""
    for lane, queue in enumerate(queues):
        math, comm = vectors[2 * lane:2 * lane + 2]
        stages = ((queue, "up", 1), (queue, "down", 1), (math, "swiglu_quant", 2),
                  (comm, "dispatch", groups["dispatch"]), (comm, "combine", groups["combine"]))
        for worker, stage, count in stages:
            if not _rotate_slots(spec, worker, ranges[stage], groups[stage], count):
                return False
        dispatch = ranges["dispatch"]
        prefix = [t for t in comm if t in dispatch]
        if comm[:len(prefix)] != prefix or not transport_prefix_ready(cfg, prefix, dispatch, ()):
            return False
    return True


def apply_early_last_guest(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Order the last guest just before the last home slot on a verified whole-slot queue."""
    if not indexed_flag("EARLY_LAST_GUEST", True):
        return host
    if not _whole_slot_queues(spec, host.config) or spec.forward_dispatch_dtype != "mxfp8":
        return host
    cfg = host.config
    if _has_fixed_queues(cfg):
        return host
    cubes = spec.num_cube_cores
    cube_queues, vector_queues, candidates, fifo = _worker_layout(cfg, cubes)
    rg = task_ranges(host.graph)
    groups = _rotation_widths(cfg, spec, rg, {"up": cubes, "swiglu_quant": 2 * cubes, "down": cubes},
                              ("dispatch", "combine"))
    if not groups or any(not (candidates | fifo).isdisjoint(rg[k]) for k in groups):
        return host
    if not _rotate_forward_lanes(spec, cfg, cube_queues, vector_queues, groups, rg):
        return host
    depths = [q.ready_depth for q in cfg.worker_queues]
    if len(set(depths[:cubes])) != 1 or any(v != 0 for v in depths[cubes + 1::2]):
        return host
    depth = spec.indexed_defaults.fwd_cube_depth
    cube_depth = _queue_depth("FWD_CUBE_DEPTH", 16 if depth is None else depth, minimum=1, empty=depths[0])
    result = install_worker_queues(
        cfg, cube_queues, vector_queues, cube_ready_depth=cube_depth,
        vector_ready_depths=depths[cubes:], candidate_tasks=candidates,
        candidate_depths=cfg.worker_candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(result, spec, vector_queues)
    if spec.pair_peer_puts:
        validate_peer_pairs(result, spec, vector_queues)
    return replace(host, config=result)


def _matching_events(cfg, tasks, start):
    signal = cfg.all_tasks[tasks[0]].trigger_event
    wait = cfg.all_tasks[tasks[0]].dependent_event
    return all(cfg.all_tasks[t].dependent_event == wait and cfg.all_tasks[t].trigger_event == signal
               and cfg.all_tasks[t].task_index == t - start for t in tasks)


def _combine_owners(vector_queues, ids):
    """Map every Combine task to exactly one owner before changing queues."""
    owners = {t: i for i, q in enumerate(vector_queues) for t in q if t in ids}
    if len(owners) != len(ids) or sum(t in ids for q in vector_queues for t in q) != len(ids):
        return None

    return owners


def _same_node_peers(nodes, rank, peers):
    """Return ranks on the same host, without assuming contiguous rank IDs."""
    if not nodes:
        return set()
    if len(nodes) != peers:
        raise ValueError("Expected one placement node per EP rank")
    return {peer for peer, label in enumerate(nodes) if label == nodes[rank]}


def _move_self_combine(cfg, spec, vector_queues, ids, parts, nodes=()):
    """Place whole self-copy runs after compatible remote sends. Never move a PUT."""
    slots, home, rank = spec.local_experts, spec.indexed_home_experts, spec.rank_id
    owners = _combine_owners(vector_queues, ids)
    if owners is None:
        return False

    def _run(peer, slot):
        """Find the contiguous fragments for a single peer and slot."""
        first = ids.start + (slots * peer + slot) * parts
        tasks = list(range(first, first + parts))
        lane = owners[first]
        q = vector_queues[lane]
        pos = q.index(first)
        return (lane, tasks) if lane % 2 and q[pos:pos + parts] == tasks else (None, [])

    # A local copy waits for the preceding PUT. Prefer on-node transfers
    # before balancing queue lengths, retaining every remote subsequence.
    nearby = _same_node_peers(nodes, rank, spec.ep_size)
    loads = [len(q) for q in vector_queues]
    if home < 2:
        return False
    for j in range(home - 1):
        source, local = _run(rank, j)
        if source is None:
            return False
        choices = []
        for peer in range(spec.ep_size):
            if peer == rank:
                continue
            lane, remote = _run(peer, j)
            if lane is None or lane == source or not _matching_events(cfg, local + remote, ids.start):
                continue
            choices.append((peer not in nearby, loads[lane], lane, remote[-1]))
        if not choices:
            return False
        _, _, lane, last = min(choices)
        src, dst = vector_queues[source], vector_queues[lane]
        start, end = src.index(local[0]), dst.index(last) + 1
        del src[start:start + parts]
        dst[end:end] = local
        loads[source] -= parts
        loads[lane] += parts
    return True


def apply_spread_self_combine(
    host: MXFP8Runtime, spec: MegaMoeSpec, nodes: tuple[int, ...] = (),
) -> MXFP8Runtime:
    """Spread local home copies by proven readiness and actual queue ownership."""
    if not indexed_flag("SPREAD_SELF_COMBINE", True):
        return host
    if not _whole_slot_queues(spec, host.config):
        return host
    if not all((spec.transport_engine == "udma", spec.pair_peer_puts, spec.udma_dual_qp)):
        return host
    cfg = host.config
    rg = task_ranges(host.graph)
    ids = rg.get("combine")
    if not ids:
        return host
    cores = spec.num_cube_cores
    parts, rem = divmod(len(ids), spec.ep_size * spec.local_experts)
    if rem or parts <= 0 or ids.step != 1:
        return host
    cube_queues, vector_queues, candidates, fifo = _worker_layout(cfg, cores)
    backward = "backward_restore_dx" in rg
    if candidates.intersection(ids) or fifo.intersection(ids) != (set(ids) if backward else set()):
        return host

    if not _move_self_combine(cfg, spec, vector_queues, ids, parts, nodes):
        return host
    depths = [q.ready_depth for q in cfg.worker_queues]
    if len(set(depths[:cores])) != 1:
        return host
    out = install_worker_queues(
        cfg, cube_queues, vector_queues, cube_ready_depth=depths[0],
        vector_ready_depths=depths[cores:], candidate_tasks=candidates,
        candidate_depths=cfg.worker_candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(out, spec, vector_queues)
    validate_peer_pairs(out, spec, vector_queues)
    return replace(host, config=out)


def _swiglu_share_count(raw, experts):
    """Resolve the requested tail before checking wave dependencies."""
    if raw in ("2", "all"):
        count = experts
    elif raw in ("1", "true", "yes", "on", "late"):
        count = experts // 2
    else:
        count = int(raw)
        if not 1 <= count <= experts:
            raise ValueError(
                f"HYPER_MULTICORE_MX_FWD_SWIGLU_SHARE must be 0, 1, 2, 'all', or 1..{experts}; got {raw!r}"
            )
    return count


def _borrow_late_partitions(cfg, pair, ranges, late, cores):
    math, comm = pair
    if any(cfg.all_tasks[t].task_type in TRANSPORT_TASKS for t in math):
        return []
    if any(t in ranges["swiglu_quant"] for t in comm):
        return []
    return sorted((t for t in math if t in late and cfg.all_tasks[t].task_index % (2 * cores) >= cores),
                  key=lambda t: cfg.all_tasks[t].task_index)


@dataclass
class _ShareQueues:
    """Paired vector queues with candidate ownership and per-region lookahead."""
    vectors: list[list[int]]
    candidates: set[int]
    fifo: set[int]
    depths: list[int]
    candidate_depths: list[int]

    def transfer(self, cfg: RuntimeConfigC, source: int, dispatch: range, borrowed: list[int]) -> bool:
        """Keep dispatch first and move only independent math to its peer."""
        target = source + 1
        math, comm = self.vectors[source:source + 2]
        prefix = [t for t in comm if t in dispatch]
        if comm[:len(prefix)] != prefix or not self.fifo.isdisjoint(prefix):
            return False
        if not transport_prefix_ready(cfg, prefix, dispatch, ()):
            return False
        deferred = sum(t in self.candidates for t in comm[len(prefix):])
        self.vectors[source], self.vectors[target], primary = _borrow_partitions(
            math, comm, len(prefix), borrowed, self.candidates, self.fifo)
        self.depths[source] = max(1, min(self.depths[source], primary))
        self.depths[target] = 1
        # Borrowed partitions are never cloned into waves.
        index = len(self.vectors) // 2 + target
        lookahead = max(self.candidate_depths[index], len(borrowed) + deferred)
        self.candidate_depths[index] = min(MAX_READY_LOOKAHEAD, lookahead)
        return True


def apply_fwd_swiglu_share(host: MXFP8Runtime, spec: MegaMoeSpec, unwaved_slots: int) -> MXFP8Runtime:
    """Borrow upper Forward SwigluQuant partitions onto paired odd comm AIVs (env-gated)."""
    default = spec.indexed_defaults.fwd_swiglu_share
    raw = os.environ.get("HYPER_MULTICORE_MX_FWD_SWIGLU_SHARE", str(default)).strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return host
    if not _whole_slot_queues(spec, host.config) or spec.forward_dispatch_dtype != "mxfp8":
        return host
    cfg = host.config
    if _has_fixed_queues(cfg):
        return host
    rg = task_ranges(host.graph)
    if not {"dispatch", "swiglu_quant", "combine"}.issubset(rg):
        return host
    swiglu = rg["swiglu_quant"]
    cores = spec.num_cube_cores
    partitions = 2 * cores
    if len(swiglu) != partitions * spec.local_experts:
        return host
    count = min(unwaved_slots, _swiglu_share_count(raw, spec.local_experts))
    if count <= 0:
        return host
    cubes, vectors, candidates, fifo = _worker_layout(cfg, cores)
    if not all((len(vectors) == 2 * cores, (candidates | fifo).isdisjoint(swiglu))):
        return host
    dispatch = rg["dispatch"]
    late = swiglu[(unwaved_slots - count) * partitions:unwaved_slots * partitions]
    depths = [q.ready_depth for q in cfg.worker_queues[cores:]]
    candidate_depths = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    queues = _ShareQueues(vectors, candidates, fifo, depths, candidate_depths)
    for source in range(0, len(vectors), 2):
        borrowed = _borrow_late_partitions(cfg, vectors[source:source + 2], rg, late, cores)
        if len(borrowed) != count or not queues.transfer(cfg, source, dispatch, borrowed):
            return host
    out = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=depths, candidate_tasks=candidates,
        candidate_depths=candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(out, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(out, spec, vectors)
    out.schedule_info = {**cfg.schedule_info, "mx_fwd_swiglu_moved": count * cores}
    return replace(host, config=out)


def _split_regions(queue: list[int], candidates: set[int], fifo: set[int]) -> list[list[int]]:
    """Split a worker queue into [primary, candidate, fifo] lists preserving relative order."""
    primary, cand, fifo_part = [], [], []
    for tid in queue:
        if tid in candidates:
            cand.append(tid)
        elif tid in fifo:
            fifo_part.append(tid)
        else:
            primary.append(tid)
    return [primary, cand, fifo_part]


def _resolve_reserve_helpers_mode(default: str) -> str | None:
    raw = os.environ.get("HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS", default).strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    if raw in ("shared", "early"):
        return raw
    if raw in ("all", "1", "true", "yes", "on"):
        return "all"
    raise ValueError(
        f"HYPER_MULTICORE_MX_RESERVE_PREFETCH_HELPERS must be 0, shared, early, or all/1; got {raw!r}"
    )


def _early_task_widths(rg, experts):
    early_stages = ("swiglu_quant", "quant_dy", "restore_activation", "swiglu_grad_quant", "restore_input_quant")
    return {
        name: (rg[name], len(rg[name]) // experts)
        for name in early_stages
        if name in rg and experts > 0 and len(rg[name]) % experts == 0
    }


def _prefetch_move_candidates(cfg, spec: MegaMoeSpec, rg: dict[str, range], mode: str,
                              helper_tasks: set[int]) -> set[int]:
    """Select work that can leave the weight-prefetch helpers."""
    if mode == "all":
        return set(helper_tasks)
    aliases = getattr(cfg, "diagnostic_task_aliases", None) or {}
    shared_set = {tid for name, r in rg.items() if name.startswith("shared_") for tid in r}
    early_info = _early_task_widths(rg, spec.local_experts)
    selected: set[int] = set()
    for tid in helper_tasks:
        orig = aliases.get(tid, tid)
        if orig in shared_set:
            selected.add(tid)
            continue
        if mode == "early":
            for stage_range, parts in early_info.values():
                if orig in stage_range:
                    slot = (cfg.all_tasks[orig].task_index // parts) % spec.local_experts
                    # The diagnostic "early" mode reserves the first two
                    # home slots only, even when a rank has a single home.
                    if slot < min(2, spec.indexed_home_experts):
                        selected.add(tid)
                    break
    return selected


def _insert_before_tail(original, pending, tail_tasks):
    limit = next((pos for pos, task in enumerate(original) if task in tail_tasks), len(original))
    result = []
    for pos, task in enumerate(original[:limit]):
        result.append(task)
        result.extend(pending.pop(pos, ()))
    for index in sorted(pending):
        result.extend(pending[index])
    result.extend(original[limit:])
    return result


def _redistribute_region(regions, region, selected, tail_tasks):
    """Spread helper work across other math lanes without crossing queue boundaries."""
    pending = [{} for _ in regions]
    moved = 0
    for lane in range(MX_WEIGHT_HELPERS):
        queue = regions[lane][region]
        for idx, task in enumerate(queue):
            if task in selected:
                target = MX_WEIGHT_HELPERS + (idx * MX_WEIGHT_HELPERS + lane) % (len(regions) - MX_WEIGHT_HELPERS)
                # For fixed idx, each source has a distinct destination.
                pending[target][idx] = (task,)
                moved += 1
        regions[lane][region] = [t for t in queue if t not in selected]
    for target in range(MX_WEIGHT_HELPERS, len(regions)):
        if pending[target]:
            queue = regions[target][region]
            regions[target][region] = _insert_before_tail(queue, pending[target], tail_tasks)
    return moved


def _helper_depths(cfg, vectors, regions, candidates, fifo):
    """Retain lookahead after moving tasks out of the helper lanes."""
    depths = [q.ready_depth for q in cfg.worker_queues[len(regions):]]
    lookahead = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    for lane, (primary, deferred, _) in enumerate(regions):
        index = 2 * lane
        if lane < MX_WEIGHT_HELPERS:
            if not primary:
                depths[index] = 0
            if not deferred:
                lookahead[len(regions) + index] = 1
            continue
        old_primary, old_deferred, _ = _split_regions(vectors[index], candidates, fifo)
        if depths[index] > 0:
            depths[index] = min(MAX_READY_LOOKAHEAD, depths[index] + len(primary) - len(old_primary))
        added = len(deferred) - len(old_deferred)
        if added > 0:
            lookahead[len(regions) + index] = min(MAX_READY_LOOKAHEAD, lookahead[len(regions) + index] + added)
    return depths, lookahead


def _has_prefetch_helpers(spec):
    return (spec.architecture == 3510 and spec.num_cube_cores >= 2 * MX_WEIGHT_HELPERS and spec.indexed_home_experts
            and spec.dispatch_mode == "push" and spec.compute_split is None and spec.fuse_route_metadata)


def apply_reserve_prefetch_helpers(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Move selected work off weight helpers so weight prefetch never stalls consumers."""
    mode = _resolve_reserve_helpers_mode(spec.indexed_defaults.reserve_prefetch_helpers)
    if mode is None:
        return host
    if not _has_prefetch_helpers(spec):
        return host
    cfg = host.config
    if _has_fixed_queues(cfg):
        return host
    cubes, vectors, candidates, fifo = _worker_layout(cfg, spec.num_cube_cores)
    if len(vectors) != 2 * spec.num_cube_cores:
        return host
    helper_indices = range(0, 2 * MX_WEIGHT_HELPERS, 2)
    helper_tasks = {t for i in helper_indices for t in vectors[i]}
    rg = task_ranges(host.graph)
    selected = _prefetch_move_candidates(cfg, spec, rg, mode, helper_tasks)
    if not selected:
        return host
    forbidden = (*TRANSPORT_TASKS, TaskType.TASK_TERMINATE)
    if any(cfg.all_tasks[t].task_type in forbidden for t in selected):
        return host

    tail_tasks = set(rg.get("backward_restore_dx", ())) | set(rg.get("routed_cube_done", ()))
    even_regions = [_split_regions(vectors[2 * lane], candidates, fifo) for lane in range(spec.num_cube_cores)]
    moved_count = sum(_redistribute_region(even_regions, r, selected, tail_tasks) for r in range(3))
    if not moved_count:
        return host
    vector_depths, candidate_depths = _helper_depths(cfg, vectors, even_regions, candidates, fifo)
    for lane, (primary, deferred, ordered) in enumerate(even_regions):
        vectors[2 * lane] = primary + deferred + ordered

    out = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=vector_depths, candidate_tasks=candidates,
        candidate_depths=candidate_depths, fifo_candidates=fifo,
    )
    validate_transport_owners(out, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(out, spec, vectors)
    out.schedule_info = {
        **cfg.schedule_info,
        "mx_reserved_prefetch_helpers": mode,
        "mx_reserved_prefetch_moved": moved_count,
    }
    return replace(host, config=out)


def _rotate_replay_queues(spec, cfg, rg, math, comm, candidates, fifo):
    """Preserve both dispatch prefixes and the replay dependency."""
    if "restore_input_quant" in rg:
        stage = rg["restore_input_quant"]
        width = 2 * spec.num_cube_cores
        primary = set(math) - candidates - fifo
        if not _rotate_slots(spec, math, stage, width, 1, region=primary, allow_empty=True):
            return False
        if not _rotate_slots(spec, comm, stage, width, 1, region=candidates, allow_empty=True):
            return False
    dispatch, replay = rg["dispatch"], rg["restore_input_dispatch"]
    prefix = [t for t in comm if t in dispatch or t in replay]
    if comm[:len(prefix)] != prefix:
        return False
    deps = {cfg.all_tasks[t].dependent_event for t in prefix if t in replay}
    ready = next(iter(deps)) if len(deps) == 1 else 0
    return transport_prefix_ready(cfg, prefix, dispatch, replay, replay_ready=ready)


def _rotate_bwd_early_last_guest(cfg, spec: MegaMoeSpec, rg: dict[str, range],
                                 cubes: list[list[int]], vectors: list[list[int]],
                                 candidates: set[int], fifo: set[int]) -> bool:
    """Rotate the final guest across backward non-dW stages when all queues match."""
    cores = spec.num_cube_cores
    core_groups = {"da": cores, "dx": cores, "quant_dy": cores,
                   "restore_activation": cores, "swiglu_grad_quant": 2 * cores}
    transfers = ("dispatch", "restore_input_dispatch", "combine")
    if "restore_input_quant" in rg:
        core_groups["restore_input_quant"] = 2 * cores
    groups = _rotation_widths(cfg, spec, rg, core_groups, transfers)
    if not groups:
        return False
    new_cubes = [list(q) for q in cubes]
    new_vectors = [list(q) for q in vectors]
    for lane in range(spec.num_cube_cores):
        math, comm = new_vectors[2 * lane:2 * lane + 2]
        work = [(new_cubes[lane], "da", 1), (new_cubes[lane], "dx", 1),
                (math, "quant_dy", 1), (math, "restore_activation", 1), (math, "swiglu_grad_quant", 2)]
        work.extend((comm, name, groups[name]) for name in transfers)
        for queue, name, repeat in work:
            if not _rotate_slots(spec, queue, rg[name], groups[name], repeat, allow_empty=True):
                return False
        if not _rotate_replay_queues(spec, cfg, rg, math, comm, candidates, fifo):
            return False
    cubes[:] = new_cubes
    vectors[:] = new_vectors
    return True


def _resolve_queue_poll_us(default: int) -> int:
    raw = os.environ.get("HYPER_MULTICORE_MX_QUEUE_POLL_US", str(default)).strip()
    poll_us = int(raw) if raw else 2
    if not 1 <= poll_us <= 100:
        raise ValueError(f"HYPER_MULTICORE_MX_QUEUE_POLL_US must be in 1..100; got {raw!r}")
    return poll_us


def _queue_depth(name, default, *, minimum=0, empty=0):
    key = "HYPER_MULTICORE_MX_" + name
    raw = os.environ.get(key, str(default)).strip()
    depth = int(raw) if raw else empty
    if not minimum <= depth <= MAX_READY_LOOKAHEAD:
        raise ValueError(f"{key} must be in {minimum}..{MAX_READY_LOOKAHEAD}, got {raw!r}")
    return depth


class _BackwardOptions:
    """Resolved depths and guest priorities for backward queue construction."""
    def __init__(self, defaults: IndexedPushDefaults = BASE_INDEXED) -> None:
        """Read and validate overrides before installing any backward queues."""
        self.cube = _queue_depth("BWD_CUBE_DEPTH", defaults.bwd_cube_depth)
        self.math = _queue_depth("BWD_MATH_DEPTH", defaults.bwd_math_depth)
        self.candidate = _queue_depth("BWD_MATH_CAND_DEPTH", defaults.bwd_math_cand_depth)
        self.comm = _queue_depth("BWD_COMM_DEPTH", defaults.bwd_comm_depth)
        self.poll = _resolve_queue_poll_us(defaults.queue_poll_us)
        self.early_dw = indexed_flag("BWD_EARLY_GUEST_DW", defaults.bwd_early_guest_dw)
        self.rotate = indexed_flag("BWD_EARLY_LAST_GUEST", False)

    def enabled(self) -> bool:
        """Return whether any queue policy overrides the initial layout."""
        return any((self.cube, self.math, self.candidate, self.comm, self.poll != 10, self.early_dw, self.rotate))


def _prioritize_guest_dw(cfg, rg, cubes, candidates, fifo, spec):
    """Keep shared gradients first and start the last guest before other routed gradients."""
    width = spec.num_cube_cores
    expected = width * spec.local_experts
    if any(len(rg[k]) != expected for k in ("dw1", "dw2")):
        return False
    dw = set(rg["dw2"]) | set(rg["dw1"])
    shared = set(rg.get("shared_dw2", ())) | set(rg.get("shared_dw1", ()))

    def _priority(tid):
        if tid in shared:
            return 0
        if tid not in dw:
            return 3
        return 1 if cfg.all_tasks[tid].task_index // width == spec.local_experts - 1 else 2

    changed = False
    for lane, queue in enumerate(cubes):
        primary, deferred, ordered = _split_regions(queue, candidates, fifo)
        prioritized = sorted(deferred, key=_priority)
        if prioritized != deferred:
            cubes[lane] = primary + prioritized + ordered
            changed = True
    return changed


def _depths_changed(cfg, candidates, vector_depths, cand_depths):
    old = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    return (vector_depths != [q.ready_depth for q in cfg.worker_queues[-len(vector_depths):]]
            or (bool(candidates) and cand_depths != old))


def _backward_depths(options, cfg, rg, vectors, regions, depths, lookahead):
    """Apply lookahead only to populated math queues and independent transport queues."""
    transfers = ("dispatch", "restore_input_dispatch", "combine")
    paired = any((cfg.all_tasks[t].extra_value_1 & PAIR_ROLE_MASK) != 0 for s in transfers for t in rg.get(s, ()))
    math = candidate = comm = 0
    for index in range(0, len(vectors), 2):
        primary, deferred, _ = _split_regions(vectors[index], *regions)
        if options.math and primary:
            depths[index] = math = options.math
        if options.candidate and deferred:
            lookahead[len(vectors) // 2 + index] = candidate = options.candidate
        if options.comm and not paired:
            depths[index + 1] = comm = options.comm
    return math, candidate, comm


def apply_bwd_cube_opts(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Tune Backward Cube/Math/Comm lookahead, poll interval, and prioritize the final guest gradients."""
    options = _BackwardOptions(spec.indexed_defaults)
    if not options.enabled() or not _whole_slot_queues(spec, host.config) or _has_fixed_queues(host.config):
        return host
    cfg = host.config
    cubes, vectors, candidates, fifo = _worker_layout(cfg, spec.num_cube_cores)
    rg = task_ranges(host.graph)
    changed = options.rotate and _rotate_bwd_early_last_guest(cfg, spec, rg, cubes, vectors, candidates, fifo)
    if options.early_dw and {"dw2", "dw1"}.issubset(rg):
        changed = _prioritize_guest_dw(cfg, rg, cubes, candidates, fifo, spec) or changed
    cube_depth = options.cube or cfg.worker_queues[0].ready_depth
    vector_depths = [q.ready_depth for q in cfg.worker_queues[spec.num_cube_cores:]]
    cand_depths = list(cfg.worker_candidate_depths) or [1] * len(cfg.worker_queues)
    first = cfg.worker_queues[0]
    depth_or_poll_changed = cube_depth != first.ready_depth or options.poll != first.poll_interval_us
    applied = _backward_depths(options, cfg, rg, vectors, (candidates, fifo), vector_depths, cand_depths)
    if not any((changed, depth_or_poll_changed, _depths_changed(cfg, candidates, vector_depths, cand_depths))):
        return host
    poll_us = options.poll
    applied_math, applied_math_cand, applied_comm = applied
    out = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cube_depth,
        vector_ready_depths=vector_depths, candidate_tasks=candidates,
        candidate_depths=cand_depths if candidates else (), fifo_candidates=fifo,
        poll_interval_us=poll_us,
    )
    validate_transport_owners(out, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(out, spec, vectors)
    out.schedule_info = {
        **cfg.schedule_info,
        "mx_bwd_cube_depth": cube_depth,
        "mx_bwd_early_guest_dw": options.early_dw,
        "mx_bwd_math_depth": applied_math,
        "mx_bwd_math_cand_depth": applied_math_cand,
        "mx_bwd_comm_depth": applied_comm,
        "mx_queue_poll_us": poll_us,
    }
    return replace(host, config=out)


def apply_fwd_lookahead(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Apply full-slot Forward lookahead depths for Cubes, math AIVs, and unpaired comm AIVs."""
    if not _whole_slot_queues(spec, host.config) or spec.forward_dispatch_dtype != "mxfp8":
        return host
    cfg = host.config
    if _has_fixed_queues(cfg):
        return host
    rg = task_ranges(host.graph)
    if not {"up", "swiglu_quant", "combine"}.issubset(rg):
        return host
    defaults = spec.indexed_defaults
    depth = defaults.fwd_cube_depth
    cube_depth = _queue_depth("FWD_CUBE_DEPTH", 64 if depth is None else depth, minimum=1, empty=64)
    math_depth = _queue_depth("FWD_MATH_DEPTH", defaults.fwd_math_depth, minimum=1, empty=64)
    comm_depth = _queue_depth("FWD_COMM_DEPTH", defaults.fwd_comm_depth)
    cubes, vectors, candidates, fifo = _worker_layout(cfg, spec.num_cube_cores)
    has_paired_combine = any((cfg.all_tasks[t].extra_value_1 & PAIR_ROLE_MASK) != 0 for t in rg["combine"])
    vector_depths = [q.ready_depth for q in cfg.worker_queues[spec.num_cube_cores:]]
    applied_comm = 0
    for lane in range(spec.num_cube_cores):
        math_idx = 2 * lane
        primary_count = sum(t not in candidates and t not in fifo for t in vectors[math_idx])
        if primary_count > 0:
            vector_depths[math_idx] = min(MAX_READY_LOOKAHEAD, math_depth)
        else:
            vector_depths[math_idx] = 0
        comm_idx = 2 * lane + 1
        if not has_paired_combine and comm_depth > 0:
            vector_depths[comm_idx] = min(MAX_READY_LOOKAHEAD, comm_depth)
            applied_comm = vector_depths[comm_idx]
    poll_us = _resolve_queue_poll_us(defaults.queue_poll_us)
    out = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cube_depth,
        vector_ready_depths=vector_depths, candidate_tasks=candidates,
        candidate_depths=cfg.worker_candidate_depths, fifo_candidates=fifo,
        poll_interval_us=poll_us,
    )
    validate_transport_owners(out, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(out, spec, vectors)
    out.schedule_info = {
        **cfg.schedule_info,
        "mx_fwd_cube_depth": cube_depth,
        "mx_fwd_math_depth": math_depth,
        "mx_fwd_comm_depth": applied_comm,
        "mx_queue_poll_us": poll_us,
    }
    return replace(host, config=out)

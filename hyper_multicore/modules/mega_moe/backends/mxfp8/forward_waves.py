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
"""Expand indexed-Push forward slots into K pipelined 256-row-aligned waves."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
import os
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN,
    EVENT_PAIR_FLAG,
    RuntimeConfigC,
    TaskDescC,
    TaskType,
    align_event_capacity,
)
from hyper_multicore.scheduler.runtime import RUNTIME_HEADER_BYTES, allocate_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from hyper_multicore.tasks.gmm_mxfp8 import (
    MX_GMM_DYNAMIC_GROUP, MX_GMM_TILES, MxGmmDescriptor, resolve_mx_gmm_tile,
)
from hyper_multicore.tasks.alltoall import ShmemTransferEngine, ShmemTransferOptions
from ...spec import BASE_INDEXED, IndexedPushDefaults, indexed_flag
from ...transport import PAIR_ROLE_MASK, validate_transport_owners
from .vector_schedule import _worker_layout, task_ranges

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime

MX_GMM_WAVE_VERSION = 2
MX_GMM_WAVE_INDEX_SHIFT = 2
MX_GMM_WAVE_COUNT_SHIFT = 6
MX_GMM_WAVE_MAX = 8
WAVE_COMBINE_FLAG = 1 << 31
ROW_COMBINE_FLAG = 1 << 30
MAX_EVENT_ID_24 = (1 << 24) - 1


def encode_mx_gmm_wave_flags(wave_idx: int, wave_count: int) -> int:
    """Encode wave index and wave count into MxGmmDescriptor.flags bits [9:2]."""
    if not 2 <= wave_count <= MX_GMM_WAVE_MAX or not 0 <= wave_idx < wave_count:
        raise ValueError(f"Invalid GMM wave {wave_idx}/{wave_count}")
    if wave_count == 2:
        return (wave_idx + 1) << MX_GMM_WAVE_INDEX_SHIFT
    return ((wave_idx + 1) << MX_GMM_WAVE_INDEX_SHIFT) | (wave_count << MX_GMM_WAVE_COUNT_SHIFT)


def encode_wave_combine_extra(wave_count: int, down_wave_base: int) -> int:
    """Encode wave count and contiguous Down wave base event in Combine.extra_value_0."""
    if not 2 <= wave_count <= MX_GMM_WAVE_MAX or not 0 < down_wave_base <= MAX_EVENT_ID_24:
        raise ValueError(f"Invalid wave combine encoding: waves={wave_count}, base={down_wave_base}")
    return WAVE_COMBINE_FLAG | (wave_count << 24) | down_wave_base


def resolve_forward_wave_config(defaults: IndexedPushDefaults = BASE_INDEXED) -> tuple[int, str]:
    """Use the same preset and optional overrides for queue ownership and workspace sizing."""
    raw = os.environ.get("HYPER_MULTICORE_MX_FWD_GUEST_WAVES", str(defaults.fwd_guest_waves)).strip().lower()
    if raw == "auto":
        return -1, "all"
    waves = int(raw) if raw else 0
    if waves not in (0, 2, 4, 8):
        raise ValueError(f"HYPER_MULTICORE_MX_FWD_GUEST_WAVES must be 0, 2, 4, 8, or 'auto'; got {raw!r}")
    scope = os.environ.get("HYPER_MULTICORE_MX_FWD_WAVE_SCOPE", defaults.fwd_wave_scope).strip().lower()
    if scope not in ("guest", "all"):
        raise ValueError(f"HYPER_MULTICORE_MX_FWD_WAVE_SCOPE must be 'guest' or 'all'; got {scope!r}")
    return waves, scope


def _target_slots(spec: MegaMoeSpec, scope: str) -> list[int]:
    if scope == "all":
        return list(range(spec.local_experts))
    home = spec.indexed_home_experts
    if not home or home >= spec.local_experts:
        return []
    return list(range(home, spec.local_experts))


def _max_used_event(cfg, host: MXFP8Runtime) -> int:
    """Find the highest event index referenced anywhere in the runtime config."""
    high = max(cfg.ready_event, cfg.completion_event, host.combine_event, host.source_quant_event)
    for task in cfg.all_tasks[:cfg.task_num]:
        if task.trigger_event != 0xFFFFFFFF and task.trigger_event > high:
            high = task.trigger_event
        dep = task.dependent_event
        if dep != 0xFFFFFFFF:
            if dep & EVENT_PAIR_FLAG:
                pair_idx = dep & ~EVENT_PAIR_FLAG
                pair = cfg.all_events[pair_idx]
                high = max(high, pair.first_event, pair.second_event)
            elif dep > high:
                high = dep
    for idx in range(len(cfg.all_event_num_triggers) - 1, -1, -1):
        if cfg.all_event_num_triggers[idx] != 0:
            high = max(high, idx)
            break
    return high


def _assert_events_unshared(cfg, replaced_events: set[int], combine_set: set[int],
                            up_set: set[int], swiglu_set: set[int], down_set: set[int]) -> None:
    """Ensure no task outside the expanded slot subgraph depends on replaced events."""
    owned = up_set | swiglu_set | down_set | combine_set
    for tid in range(cfg.task_num):
        if tid in owned:
            continue
        dep = cfg.all_tasks[tid].dependent_event
        if dep == 0xFFFFFFFF:
            continue
        if dep & EVENT_PAIR_FLAG:
            pair = cfg.all_events[dep & ~EVENT_PAIR_FLAG]
            if pair.first_event in replaced_events or pair.second_event in replaced_events:
                raise ValueError(f"Task {tid} pair-depends on wave-replaced event")
        elif dep in replaced_events:
            raise ValueError(f"Task {tid} depends on wave-replaced event {dep}")


def _copy_gmm_table(gmm_bytes: bytes) -> list[MxGmmDescriptor]:
    sz = ctypes.sizeof(MxGmmDescriptor)
    if len(gmm_bytes) % sz != 0:
        raise ValueError("Corrupt GMM descriptor table")
    return [MxGmmDescriptor.from_buffer_copy(gmm_bytes, off) for off in range(0, len(gmm_bytes), sz)]


def _expand_cube_queue(queue: list[int], up_by_slot: dict[int, list[int]], down_by_slot: dict[int, list[int]],
                       up_old: dict[int, int], down_old: dict[int, int]) -> list[int]:
    """Keep up(s,0) at up(s) and interleave remaining up/down waves at down(s)."""
    out: list[int] = []
    for tid in queue:
        if tid in up_old:
            s = up_old[tid]
            out.append(up_by_slot[s][0])
        elif tid in down_old:
            s = down_old[tid]
            ups = up_by_slot[s]
            downs = down_by_slot[s]
            k = len(ups)
            for w in range(1, k):
                out.append(ups[w])
                out.append(downs[w - 1])
            out.append(downs[k - 1])
        else:
            out.append(tid)
    return out


def forward_wave_extra_events(local_experts: int, *, waves: int | None = None) -> int:
    """Return extra forward event slots required by K-wave slot expansion (0 when disabled)."""
    if waves is None:
        waves, _ = resolve_forward_wave_config()
    if waves == -1:
        waves = 2
    if waves == 0 or local_experts <= 0:
        return 0
    return 3 * waves * local_experts + 3 * ATOMIC_ADD_VALUE_LEN


def _expand_vector_queue(queue: list[int], swiglu_by_slot: dict[int, list[list[int]]],
                         swiglu_old: dict[int, tuple[int, int]]) -> list[int]:
    """Emit SwigluQuant tasks wave-major per slot so FIFO vector queues never deadlock.

    If a vector queue holds multiple parts (e.g. part0 and part1) of the same slot,
    expanding each part independently would put part0/w1..wK ahead of part1/w0,
    creating a circular dependency with Cube Down(w0) waiting for all parts of w0.
    """
    parts_by_slot: dict[int, list[int]] = {}
    for tid in queue:
        if tid in swiglu_old:
            s, part = swiglu_old[tid]
            parts_by_slot.setdefault(s, []).append(part)
    emitted_slots: set[int] = set()
    out: list[int] = []
    for tid in queue:
        if tid in swiglu_old:
            s, _ = swiglu_old[tid]
            if s in emitted_slots:
                continue
            emitted_slots.add(s)
            slot_parts = parts_by_slot[s]
            waves = len(swiglu_by_slot[s][slot_parts[0]])
            for w in range(waves):
                for part in slot_parts:
                    out.append(swiglu_by_slot[s][part][w])
        else:
            out.append(tid)
    return out


@dataclass
class _SlotTasks:
    """Original task IDs grouped by slot and stage before wave expansion."""

    up: dict[int, list[int]]
    swiglu: dict[int, list[int]]
    down: dict[int, list[int]]
    combine: dict[int, list[int]]


def _slot_tasks(host, spec, slots):
    """Identify the rectangular slot layout required by the device descriptors."""
    old_cfg = host.config
    cubes = spec.num_cube_cores
    ranges = task_ranges(host.graph)
    if not {'up', 'swiglu_quant', 'down', 'combine'}.issubset(ranges):
        return None
    up_range, swiglu_range, down_range, combine_range = (
        ranges['up'], ranges['swiglu_quant'], ranges['down'], ranges['combine'],
    )
    local = spec.local_experts
    if len(up_range) != local * cubes or len(down_range) != local * cubes:
        return None
    swiglu_parts = len(swiglu_range) // local
    if swiglu_parts * local != len(swiglu_range) or swiglu_parts % cubes != 0:
        return None
    combine_frags = len(combine_range) // spec.num_experts
    if combine_frags * spec.num_experts != len(combine_range) or combine_frags == 0:
        return None

    # Identify original tasks for each target slot.
    up_tasks_orig = {s: list(up_range[s * cubes:(s + 1) * cubes]) for s in slots}
    down_tasks_orig = {s: list(down_range[s * cubes:(s + 1) * cubes]) for s in slots}
    swiglu_tasks_orig = {s: list(swiglu_range[s * swiglu_parts:(s + 1) * swiglu_parts]) for s in slots}
    combine_tasks_orig = {
        s: [tid for tid in combine_range
            if (old_cfg.all_tasks[tid].task_index // combine_frags) % local == s]
        for s in slots
    }

    return _SlotTasks(up_tasks_orig, swiglu_tasks_orig, down_tasks_orig, combine_tasks_orig)


def _validate_slot_events(old_cfg, tasks, slots):
    """Only replace events whose full producer and consumer sets are known."""
    replaced_events = set()
    for s in slots:
        replaced_events.add(old_cfg.all_tasks[tasks.up[s][0]].trigger_event)
        replaced_events.add(old_cfg.all_tasks[tasks.swiglu[s][0]].trigger_event)
        replaced_events.add(old_cfg.all_tasks[tasks.down[s][0]].trigger_event)
    _assert_events_unshared(
        old_cfg, replaced_events,
        {t for ts in tasks.combine.values() for t in ts},
        {t for ts in tasks.up.values() for t in ts},
        {t for ts in tasks.swiglu.values() for t in ts},
        {t for ts in tasks.down.values() for t in ts},
    )


def _wave_events(host, slots, waves):
    """Reserve contiguous events beyond the runtime and atomic-add ranges."""
    old_cfg = host.config
    # Allocate contiguous wave events strictly above all existing events.
    ev_cursor = _max_used_event(old_cfg, host) + ATOMIC_ADD_VALUE_LEN + 1
    up_evs: dict[int, list[int]] = {}
    swiglu_evs: dict[int, list[int]] = {}
    down_evs: dict[int, list[int]] = {}
    for s in slots:
        up_evs[s] = list(range(ev_cursor, ev_cursor + waves))
        ev_cursor += waves
        swiglu_evs[s] = list(range(ev_cursor, ev_cursor + waves))
        ev_cursor += waves
        down_evs[s] = list(range(ev_cursor, ev_cursor + waves))
        ev_cursor += waves
    new_event_cap = max(old_cfg.event_capacity, align_event_capacity(ev_cursor + ATOMIC_ADD_VALUE_LEN))
    if down_evs[slots[-1]][0] > MAX_EVENT_ID_24:
        raise ValueError("Wave Down event ID exceeds 24-bit Combine encoding")

    return up_evs, swiglu_evs, down_evs, new_event_cap


def _resize_for_waves(old_cfg, extra_tasks, new_event_cap, cubes, local):
    """Preserve the runtime wire image and reserve space for cloned descriptors."""
    needed = max(old_cfg.task_capacity, old_cfg.task_num + 1 + extra_tasks)
    new_task_cap = (needed + 15) & ~15
    new_cfg = allocate_runtime_config(new_task_cap, new_event_cap, local, num_workers=2 * cubes)
    # Copy header, events, event trigger counts, tasks, dynamic_data, atomic_add_values.
    ctypes.memmove(ctypes.addressof(new_cfg), ctypes.addressof(old_cfg), RUNTIME_HEADER_BYTES)
    new_cfg.task_capacity = new_task_cap
    new_cfg.event_capacity = new_event_cap
    for i, value in enumerate(old_cfg.all_event_num_triggers):
        new_cfg.all_event_num_triggers[i] = value
    for i, value in enumerate(old_cfg.all_events):
        new_cfg.all_events[i] = value
    for i in range(old_cfg.task_num):
        new_cfg.all_tasks[i] = old_cfg.all_tasks[i]
    # Preserve terminate task (at old_cfg.task_num) and copy dynamic_data/atomic values.
    term_tid = old_cfg.task_num
    if term_tid < len(old_cfg.all_tasks):
        new_cfg.all_tasks[term_tid] = old_cfg.all_tasks[term_tid]
    new_cfg.dynamic_data = old_cfg.dynamic_data
    for i, value in enumerate(old_cfg.atomic_add_values):
        new_cfg.atomic_add_values[i] = value
    # Copy existing cube/vector index arrays.
    for i in range(4):
        new_cfg.task_index_num[i] = old_cfg.task_index_num[i]
    for i in range(old_cfg.task_index_num[0]):
        new_cfg.cube_task_indices[i] = old_cfg.cube_task_indices[i]
    for i in range(old_cfg.task_index_num[1]):
        new_cfg.vector_task_indices[i] = old_cfg.vector_task_indices[i]

    return new_cfg


@dataclass
class _WaveBuilder:
    """Allocate task IDs once and preserve diagnostics and queue membership for every clone."""

    cfg: RuntimeConfigC
    gmms: list[MxGmmDescriptor]
    candidates: set[int]
    fifo: set[int]
    aliases: dict[int, int]
    next_tid: int

    def _clone(self, original, wave, *, vector=False):
        """Keep the original task for wave zero and append the remaining wave tasks."""
        if wave == 0:
            return original
        tid = self.next_tid
        self.next_tid += 1
        indices = self.cfg.vector_task_indices if vector else self.cfg.cube_task_indices
        engine = int(vector)
        indices[self.cfg.task_index_num[engine]] = tid
        self.cfg.task_index_num[engine] += 1
        self.aliases[tid] = original
        if original in self.candidates:
            self.candidates.add(tid)
        if original in self.fifo:
            self.fifo.add(tid)
        return tid

    def gmm(self, original: int, triggers: list[int], dependencies: list[int] | None = None) -> list[int]:
        """Share the original input dependency for Up and use per-wave SwiGLU events for Down."""
        base = TaskDescC.from_buffer_copy(self.cfg.all_tasks[original])
        descriptor = self.gmms[base.extra_value_0]
        wave_tasks = []
        for wave, trigger in enumerate(triggers):
            tid = self._clone(original, wave)
            desc = MxGmmDescriptor.from_buffer_copy(descriptor)
            desc.version = MX_GMM_WAVE_VERSION
            desc.flags = MX_GMM_DYNAMIC_GROUP | encode_mx_gmm_wave_flags(wave, len(triggers))
            task = TaskDescC.from_buffer_copy(base)
            task.extra_value_0 = len(self.gmms)
            self.gmms.append(desc)
            if dependencies is not None:
                task.dependent_event = dependencies[wave]
            task.trigger_event = trigger
            self.cfg.all_tasks[tid] = task
            wave_tasks.append(tid)
        return wave_tasks

    def activation(self, original: int, dependencies: list[int], triggers: list[int]) -> list[int]:
        """Carry the quantization axis across row waves."""
        base = TaskDescC.from_buffer_copy(self.cfg.all_tasks[original])
        axes = base.extra_value_1 & 0xFF
        wave_tasks = []
        for wave, trigger in enumerate(triggers):
            tid = self._clone(original, wave, vector=True)
            task = TaskDescC.from_buffer_copy(base)
            task.extra_value_1 = axes | ((wave + 1) << 8) | (len(triggers) << 16)
            task.dependent_event = dependencies[wave]
            task.trigger_event = trigger
            self.cfg.all_tasks[tid] = task
            wave_tasks.append(tid)
        return wave_tasks

    def combine(self, tasks: list[int], events: list[int]) -> None:
        """Wait for Down0 in the scheduler and later Down waves inside the transport task."""
        encoded = encode_wave_combine_extra(len(events), events[0])
        for tid in tasks:
            task = self.cfg.all_tasks[tid]
            task.dependent_event = events[0]
            task.extra_value_0 = encoded
            # Paired PUTs always refer to the same slot and fragment. Preserve UDMA and dual QP.
            task.extra_value_1 &= ~PAIR_ROLE_MASK


def _expand_queues(builder, tasks, events, queues, slots):
    """Expand Up, Down and SwiGLU in deterministic slot and lane order."""
    old_cubes, old_vectors = queues
    up_evs, swiglu_evs, down_evs = events
    up_old, down_old, swiglu_old = {}, {}, {}
    cube_up_slots = [{} for _ in old_cubes]
    cube_down_slots = [{} for _ in old_cubes]
    swiglu_by_slot = {}
    for slot in slots:
        for lane, tid in enumerate(tasks.up[slot]):
            up_old[tid] = slot
            cube_up_slots[lane][slot] = builder.gmm(tid, up_evs[slot])
        for lane, tid in enumerate(tasks.down[slot]):
            down_old[tid] = slot
            cube_down_slots[lane][slot] = builder.gmm(tid, down_evs[slot], swiglu_evs[slot])
        swiglu_by_slot[slot] = []
        for index, tid in enumerate(tasks.swiglu[slot]):
            swiglu_old[tid] = (slot, index)
            swiglu_by_slot[slot].append(builder.activation(tid, up_evs[slot], swiglu_evs[slot]))
        for stage, task_ids in zip(events, (tasks.up, tasks.swiglu, tasks.down)):
            for event in stage[slot]:
                builder.cfg.all_event_num_triggers[event] = len(task_ids[slot])
        builder.combine(tasks.combine[slot], down_evs[slot])
    builder.cfg.task_num = builder.next_tid
    cubes = len(old_cubes)
    new_cubes = [
        _expand_cube_queue(old_cubes[lane], cube_up_slots[lane], cube_down_slots[lane], up_old, down_old)
        for lane in range(cubes)
    ]
    new_vectors = [
        _expand_vector_queue(q, swiglu_by_slot, swiglu_old)
        for q in old_vectors
    ]
    return new_cubes, new_vectors


def _check_wave_dependencies(installed, new_event_cap):
    """Reject out-of-range dependencies before serializing the expanded graph."""
    for tid in range(installed.task_num):
        if installed.all_tasks[tid].task_type == TaskType.TASK_TERMINATE:
            continue
        dep = installed.all_tasks[tid].dependent_event
        if dep != 0xFFFFFFFF and not (dep & EVENT_PAIR_FLAG) and dep >= new_event_cap:
            raise ValueError(f"Task {tid} dependent_event {dep} out of range {new_event_cap}")


def auto_wave_eligible(spec: MegaMoeSpec) -> bool:
    """Require two full aligned row bands with enough output tiles for the Cubes."""
    home = spec.indexed_home_experts or spec.local_experts
    tile_m, tile_n, _, _ = MX_GMM_TILES[resolve_mx_gmm_tile()]
    # The narrower of Up and Down determines the number of independent N tiles.
    width = min(2 * spec.intermediate_size, spec.hidden_size)
    columns = (width + tile_n - 1) // tile_n
    if home <= 0 or columns <= 0 or spec.num_cube_cores <= 0:
        return False
    bands = (spec.num_cube_cores + columns - 1) // columns
    return spec.local_num_tokens * spec.top_k >= 2 * home * bands * tile_m


def unwaved_forward_slots(spec: MegaMoeSpec) -> int:
    """Return the leading slots whose Combine does not wait inside the kernel."""
    waves, scope = resolve_forward_wave_config(spec.indexed_defaults)
    enabled = auto_wave_eligible(spec) if waves == -1 else waves > 1
    if not enabled or not spec.indexed_home_experts or spec.compute_split is not None:
        return spec.local_experts
    return 0 if scope == "all" else spec.indexed_home_experts


def expand_forward_slot_waves(
    host: MXFP8Runtime, spec: MegaMoeSpec, *, waves: int | None = None, scope: str | None = None,
) -> MXFP8Runtime:
    """Expand selected indexed-Push forward slots into K pipelined row waves.

    Zero ABI changes to MxLaunchDescriptor, MxGmmDescriptor (128 B), or
    MxQuantDescriptor (64 B). Keeps Dispatch unchanged and uses a single
    Combine task per (peer, slot, fragment) with per-wave Down waits.
    """
    if waves is None or scope is None:
        env_waves, env_scope = resolve_forward_wave_config(spec.indexed_defaults)
        waves = env_waves if waves is None else waves
        scope = env_scope if scope is None else scope
    if waves == -1:
        waves = 2 if auto_wave_eligible(spec) else 0
        scope = "all"
    if not all((waves, spec.indexed_home_experts, spec.compute_split is None)):
        return host
    slots = _target_slots(spec, scope)
    if not slots:
        return host

    tasks = _slot_tasks(host, spec, slots)
    if tasks is None:
        return host
    old_cfg = host.config
    cubes = spec.num_cube_cores
    _validate_slot_events(old_cfg, tasks, slots)
    up, swiglu, down, new_event_cap = _wave_events(host, slots, waves)
    parts = len(tasks.swiglu[slots[0]])
    extra = len(slots) * (waves - 1) * (2 * cubes + parts)
    new_cfg = _resize_for_waves(old_cfg, extra, new_event_cap, cubes, spec.local_experts)
    gmms = _copy_gmm_table(host.gmm_descriptors)
    old_cubes, old_vectors, candidates, fifo = _worker_layout(old_cfg, cubes)
    diagnostic_aliases = dict(getattr(old_cfg, "diagnostic_task_aliases", ()))
    builder = _WaveBuilder(new_cfg, gmms, candidates, fifo, diagnostic_aliases, old_cfg.task_num + 1)
    new_cubes, new_vectors = _expand_queues(builder, tasks, (up, swiglu, down), (old_cubes, old_vectors), slots)
    if builder.next_tid != old_cfg.task_num + 1 + extra:
        raise ValueError("Expanded forward wave task count does not match the reserved runtime")
    installed = install_worker_queues(
        new_cfg, new_cubes, new_vectors,
        cube_ready_depth=old_cfg.worker_queues[0].ready_depth,
        vector_ready_depths=[q.ready_depth for q in old_cfg.worker_queues[cubes:]],
        candidate_tasks=candidates, fifo_candidates=fifo,
        candidate_depths=old_cfg.worker_candidate_depths,
    )
    installed.schedule_info = {
        **old_cfg.schedule_info,
        "mx_fwd_waves": waves,
        "mx_fwd_wave_scope": scope,
        "mx_fwd_wave_slots": tuple(slots),
    }
    if diagnostic_aliases:
        installed.diagnostic_task_aliases = diagnostic_aliases
    _check_wave_dependencies(installed, new_event_cap)
    gmm_bytes = b"".join(bytes(d) for d in gmms)
    return replace(host, config=installed, gmm_descriptors=gmm_bytes)


def _row_transfer(task, index, parts, event, waves):
    """A whole interval must be equivalent to all its fixed-row BF16 fragments."""
    if (task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL or task.num_inputs != 4 or task.num_outputs != 1
            or task.task_index != index or not task.task_split_value or task.trigger_event != event
            or task.extra_value_1 != ShmemTransferEngine.UDMA | ShmemTransferOptions.DUAL_QP):
        return False
    if (not task.dependent_event or task.extra_value_0 != encode_wave_combine_extra(waves, task.dependent_event)
            or task.outputs[0].input_position != 12 or task.outputs[0].data_type != 2):
        return False
    edge = index // parts
    return [(p.input_position, p.base_ptr_offset, p.data_type) for p in task.inputs[:4]] == [
        (13, edge, 8), (11, 0, 2), (14, edge, 8), (15, edge, 4)]


def can_publish_rows(host: MXFP8Runtime, spec: MegaMoeSpec) -> bool:
    """Prove queue and payload ownership before assigning row counters to Down."""
    cfg = host.config
    waves = cfg.schedule_info.get('mx_fwd_waves')
    # The worker uses a 16-bit occupied-slot mask. Other layouts keep wave PUTs.
    if (not waves or not spec.udma_dual_qp or spec.transport_engine != "udma"
            or not 1 < spec.ep_size <= spec.num_cube_cores or spec.local_experts > 16
            or not indexed_flag("SORT_FWD_COMBINE", spec.indexed_defaults.sort_fwd_combine)):
        return False
    stage = task_ranges(host.graph)['combine']
    parts, remainder = divmod(len(stage), spec.num_experts)
    if not parts or remainder or not host.combine_event:
        return False
    _, vectors, candidates, fifo = _worker_layout(cfg, spec.num_cube_cores)
    if candidates.intersection(stage) or fifo.intersection(stage):
        return False
    validate_transport_owners(cfg, spec, vectors)
    return all(cfg.all_tasks[tid].task_split_num == len(stage)
               and _row_transfer(cfg.all_tasks[tid], i, parts, host.combine_event, waves)
               for i, tid in enumerate(stage))


def enable_ready_rows(host: MXFP8Runtime) -> MXFP8Runtime:
    """Tag only the all-wave plan whose Down workers publish complete row groups."""
    cfg = host.config
    if "row_base" not in cfg.schedule_info.get("mx_projection", {}):
        return host
    # The projection pass owns a fresh config. Keep the original Down event
    # and fragment descriptors usable by the ordinary queue on a device fallback.
    for tid in task_ranges(host.graph)["combine"]:
        task = cfg.all_tasks[tid]
        if not task.extra_value_0 & WAVE_COMBINE_FLAG:
            raise ValueError("Row publication requires per-wave Combine dependencies")
        task.extra_value_0 |= ROW_COMBINE_FLAG
    return host

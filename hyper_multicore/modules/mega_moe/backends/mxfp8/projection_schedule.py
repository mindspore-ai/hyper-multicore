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
"""Assign whole output tiles within each indexed projection, preserving the task graph."""
from __future__ import annotations

import ctypes
from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import ATOMIC_ADD_VALUE_LEN
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.tasks.gmm_mxfp8 import (
    MX_GMM_ARGUMENT_LIMIT, MX_GMM_DYNAMIC_GROUP, MX_GMM_LAYOUTS, MX_GMM_MAGIC, MX_GMM_OUTPUT_BF16, MX_GMM_OUTPUT_FP32,
    MX_GMM_PREZEROED_OUTPUT, MX_GMM_TASK_TYPE, MX_GMM_VERSION, MxGmmDescriptor, MxGmmSchedule,
)
from .forward_waves import MX_GMM_WAVE_VERSION, encode_mx_gmm_wave_flags
from .indexed_schedule import _whole_slot_queues
from .vector_schedule import task_ranges

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime


def ready_row_base(route_event: int) -> int:
    """First 32-word boundary beyond the seven route barriers and the atomic write footprint."""
    return (route_event + 7 + ATOMIC_ADD_VALUE_LEN + 31) // 32 * 32


def _counter_pool(host: MXFP8Runtime) -> bytearray:
    """Only use the reset prefix. Reserve even zero-add neighbors of multiword atomic events."""
    cfg, plan = host.config, host.row_plan
    used = {cfg.ready_event, cfg.completion_event, host.combine_event, host.source_quant_event,
            host.shared_output_event, plan.replay_ready, plan.shared_x_event}
    used.update(range(plan.route_event, plan.route_event + 7))
    used.update(i for i, count in enumerate(cfg.all_event_num_triggers) if count)
    for pair in cfg.all_events:
        used.update((pair.first_event, pair.second_event))
    for task in cfg.all_tasks[:cfg.task_num + 1]:
        used.update((task.trigger_event, task.dependent_event))
    words = bytearray(min(cfg.event_capacity, MX_GMM_ARGUMENT_LIMIT))
    for event in used:
        for index in range(event, min(event + ATOMIC_ADD_VALUE_LEN, len(words))):
            words[index] = 1
    return words


def _reserve(pool: bytearray, size: int, start: int | None = None) -> int:
    if not 0 < size <= len(pool):
        return 0
    if start is None:
        start = pool.find(bytes(size), 1)
    if start <= 0 or start + size > len(pool) or any(pool[start:start + size]):
        return 0
    pool[start:start + size] = b'\1' * size
    return start


def _wave(record: MxGmmDescriptor, waves: int) -> int:
    """The host expansion may clone tasks, but each wave owns a distinct side record."""
    if waves == 1:
        return 0
    return ((record.flags >> 2) & 15) - 1


def _worker(cfg, task, table, spec):
    """Require one descriptor per Cube in a complete slot, with the original completion threshold."""
    size, cubes = ctypes.sizeof(MxGmmDescriptor), spec.num_cube_cores
    if not 0 <= task.extra_value_0 < len(table) // size or not 0 < task.trigger_event < cfg.event_capacity:
        return None
    rec = MxGmmDescriptor.from_buffer(table, task.extra_value_0 * size)
    if (rec.magic != MX_GMM_MAGIC or rec.size != size or rec.group_list_offset % 8 or not rec.base_n
            or rec.cube_count != cubes or rec.cube_index >= cubes or task.task_split_num != spec.local_experts * cubes
            or task.task_index != rec.group_list_offset // 8 * cubes + rec.cube_index
            or cfg.all_event_num_triggers[task.trigger_event] != cubes):
        return None
    return rec


def _records(host, spec, table, names, waves):
    """Recover the actual projection workers, including clones outside the logical stage range."""
    cfg = host.config
    ranges = task_ranges(host.graph)
    cubes = spec.num_cube_cores
    slots = spec.local_experts
    count = slots * cubes
    records = {name: [] for name in names}
    ports = {cfg.all_tasks[i].outputs[0].input_position: name for name in names for i in ranges[name]}
    for task in cfg.all_tasks[:cfg.task_num]:
        if task.task_type != MX_GMM_TASK_TYPE:
            continue
        name = ports.get(task.outputs[0].input_position)
        if not name:
            continue
        record = _worker(cfg, task, table, spec)
        if not record or not 0 <= (wave := _wave(record, waves)) < waves:
            return {}
        records[name].append((record.group_list_offset // 8 * waves + wave, record))
    for stage in records.values():
        lanes = {key * cubes + record.cube_index for key, record in stage}
        if len(stage) != count * waves or lanes != set(range(count * waves)):
            return {}
    return records


def _geometry(stage, layout, waves=1):
    """Only enable a policy when the whole stage uses one compatible tiling."""
    _, first = stage[0]
    dims = first.m, first.n, first.k, first.base_m, first.base_n
    expected = MX_GMM_DYNAMIC_GROUP | (MX_GMM_PREZEROED_OUTPUT if layout == 'TN' else 0)
    output = MX_GMM_OUTPUT_FP32 if layout == 'TN' else MX_GMM_OUTPUT_BF16
    version = MX_GMM_VERSION if waves == 1 else MX_GMM_WAVE_VERSION
    for key, rec in stage:
        flags = expected if waves == 1 else expected | encode_mx_gmm_wave_flags(key % waves, waves)
        if (rec.version != version or rec.flags != flags or rec.layout != MX_GMM_LAYOUTS[layout]
                or rec.output_dtype != output or (rec.m, rec.n, rec.k, rec.base_m, rec.base_n) != dims):
            return None
    return first


def _claim(stage, policy, count, pool, info, key):
    if base := _reserve(pool, count):
        for index, rec in stage:
            rec.set_schedule(policy, base + index)
        info[key] = base


def _forward(stages, waves, pool, info, route_event):
    """The consumer can derive only one row interval. Reserve it before the movable Up tickets."""
    count = info['slots'] * waves
    down = _geometry(stages['down'], 'NN', waves)
    if route_event and down and down.base_m == down.base_n == 256 and down.n % down.base_n == 0:
        size = (down.m + down.base_m - 1) // down.base_m + count
        base = _reserve(pool, size, ready_row_base(route_event))
        if base:
            for _, rec in stages['down']:
                rec.set_schedule(MxGmmSchedule.DOWN_PUBLISH, base)
            info.update(row_base=base, row_words=size, tile_m=down.base_m, columns=down.n // down.base_n)
    if _geometry(stages['up'], 'NN', waves):
        _claim(stages['up'], MxGmmSchedule.UP_CLAIM, count, pool, info, 'up_base')


def _backward(stages, pool, info):
    """Balance the paired N projections independently of the two full-K weight gradients."""
    da, dx = (_geometry(stages[name], 'NT') for name in ('da', 'dx'))
    if da and dx and da.base_m == dx.base_m:
        a = (da.n + da.base_n - 1) // da.base_n
        x = (dx.n + dx.base_n - 1) // dx.base_n
        if max(a, x) < MX_GMM_ARGUMENT_LIMIT:
            for _, rec in stages['da']:
                rec.set_schedule(MxGmmSchedule.NT_FIRST, x)
            for _, rec in stages['dx']:
                rec.set_schedule(MxGmmSchedule.NT_SECOND, a)
            info['nt_rows'] = True
    for name in ('dw2', 'dw1'):
        if _geometry(stages[name], 'TN'):
            _claim(stages[name], MxGmmSchedule.TN_CLAIM, info['slots'], pool, info, name + '_base')


def apply_projection_schedule(host: MXFP8Runtime, spec: MegaMoeSpec, *, forward: bool,
                              publish: bool = False) -> MXFP8Runtime:
    """After queue placement, use independent counters without growing the event allocation."""
    cfg = host.config
    state = cfg.schedule_info
    dtype = spec.forward_dispatch_dtype if forward else spec.backward_dispatch_dtype
    if not _whole_slot_queues(spec, cfg) or dtype != 'mxfp8' or host.wave_descriptor or 'mx_projection' in state:
        return host
    waves = state.get('mx_fwd_waves', 0) if forward else 1
    if forward and (waves < 2 or state.get('mx_fwd_wave_slots') != tuple(range(spec.local_experts))):
        return host
    table = bytearray(host.gmm_descriptors)
    names = ('up', 'down') if forward else ('da', 'dx', 'dw2', 'dw1')
    stages = _records(host, spec, table, names, waves)
    if not stages:
        return host
    pool = _counter_pool(host)
    info = {'slots': spec.local_experts, 'waves': waves}
    if forward:
        _forward(stages, waves, pool, info, host.row_plan.route_event if publish else 0)
    else:
        _backward(stages, pool, info)
    if len(info) == 2:
        return host
    new_cfg = copy_runtime_config(cfg)
    new_cfg.schedule_info = {**state, 'mx_projection': info}
    return replace(host, config=new_cfg, gmm_descriptors=bytes(table))

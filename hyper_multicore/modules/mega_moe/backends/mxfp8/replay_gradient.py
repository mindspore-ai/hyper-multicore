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
"""Share routed activation replay with dZ and the unweighted dP products."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from hyper_multicore.scheduler.config import EVENT_PAIR_FLAG
from hyper_multicore.scheduler.runtime import copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues
from hyper_multicore.tasks.activation import encode_activation_bound
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_SWIGLU_GRAD_TASK, MX_SWIGLU_TASK, MxQuantAxes, MxQuantDescriptor,
)
from ...probability import probability_stride
from ...transport import validate_peer_pairs, validate_transport_owners
from .indexed_schedule import _has_fixed_queues, _recomputes_activation, _whole_slot_queues
from .probability import probability_positions
from .vector_schedule import _worker_layout, task_ranges

if TYPE_CHECKING:
    from ...spec import MegaMoeSpec
    from .graph import MXFP8Runtime


# TaskDesc.extra_value_1 leaves the low 24 bits to axes and row waves.
_REPLAY_GRADIENT = 1 << 24
_PAIRED_ROWS = 1 << 25
# Two FP32 vectors per complete column tile. Keep a full dP row in the original UB queue.
_TILE_COLUMNS = 128
_TILE_ELEMENTS = 64 * _TILE_COLUMNS


def _eligible(host, spec):
    params = spec.activation_parameters
    return (spec.balanced_indexed_push and _recomputes_activation(spec)
            and params.fp32 and params.clamp_limit and not params.clamp_after_silu
            and 0 < spec.intermediate_size <= _TILE_ELEMENTS and spec.intermediate_size % _TILE_COLUMNS == 0
            and _whole_slot_queues(spec, host.config) and not _has_fixed_queues(host.config))


def _ports(task, inputs, outputs):
    """Match the routed operand ABI, excluding subranges and shared operands."""
    def _matches(args, count, positions):
        return count == len(positions) and all(
            args[i].input_position == p and args[i].base_ptr_offset == 0 for i, p in enumerate(positions))

    return (task.task_split_value == 1 and _matches(task.inputs, task.num_inputs, inputs)
            and _matches(task.outputs, task.num_outputs, outputs))


def _descriptor(spec, forward, gradient=False):
    p, origin = probability_positions(forward)
    return MxQuantDescriptor(
        columns=spec.intermediate_size * (2 if gradient else 1), expert_index=0,
        worker_count=2 * spec.num_cube_cores, task_type=MX_SWIGLU_GRAD_TASK if gradient else MX_SWIGLU_TASK,
        clamp_limit_bits=encode_activation_bound(spec.activation_parameters.clamp_limit, name="clamp_limit"),
        probability_position=p, origin_position=origin, probability_stride=probability_stride(spec))


def _matches_record(data, task, descriptor):
    expert, worker = divmod(task.task_index, descriptor.worker_count)
    expected = replace(descriptor, expert_index=expert, worker_index=worker).serialize(fp32_swiglu=True)
    offset = len(expected) * task.extra_value_0
    return data[offset:offset + len(expected)] == expected


def apply_paired_rows(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Tag routed FP32 row producers, including copies appended by wave expansion."""
    if not _eligible(host, spec):
        return host
    expected = _descriptor(spec, True)
    tasks = host.config.all_tasks
    tagged = []
    for tid in range(host.config.task_num):
        task = tasks[tid]
        if task.task_type != MX_SWIGLU_TASK or task.extra_value_1 & 0xff != MxQuantAxes.ROW:
            continue
        if (_ports(task, (7, 6, 26), (8, 20))
                and _matches_record(host.quant_descriptors, task, expected)):
            tagged.append(tid)
    if not tagged:
        return host
    cfg = copy_runtime_config(host.config)
    for tid in tagged:
        cfg.all_tasks[tid].extra_value_1 |= _PAIRED_ROWS
    cfg.schedule_info = dict(cfg.schedule_info, mx_paired_row_tasks=len(tagged))
    return replace(host, config=cfg)


def _paired_activation(host, spec, ranges, slot):
    """Check both full groups against the generated quant tables and the gradient ABI."""
    act, grad = _descriptor(spec, False), _descriptor(spec, False, True)
    tasks = host.config.all_tasks
    for index in range(slot * act.worker_count, (slot + 1) * act.worker_count):
        src = tasks[ranges['restore_activation'][index]]
        dst = tasks[ranges['swiglu_grad_quant'][index]]
        if ((src.task_type, src.task_index, src.extra_value_1) != (act.task_type, index, MxQuantAxes.COLUMN)
                or (dst.task_type, dst.task_index, dst.extra_value_1) != (grad.task_type, index, MxQuantAxes.DUAL)
                or not _ports(src, (9, 19, 32), (5, 24))
                or not _ports(dst, (9, 8, 19, 32), (10, 26, 27, 28))
                or not _matches_record(host.quant_descriptors, src, act)
                or not _matches_record(host.quant_descriptors, dst, grad)):
            return False
    return True


def _full_fence(cfg, ids, dependency):
    """Every producer must wait on the same input and contribute one credit."""
    tasks = cfg.all_tasks
    event = tasks[ids[0]].trigger_event
    if cfg.all_event_num_triggers[event] != len(ids):
        return None
    if any((tasks[i].dependent_event, tasks[i].trigger_event) != (dependency, event) for i in ids):
        return None
    return event


def _fuse_slot(cfg, ranges, slot, cores):
    """The dA fence inherits Dispatch. Keep the dA+replay join for the full-row dP reduction."""
    da = ranges['da'][slot * cores:(slot + 1) * cores]
    replay = ranges['restore_activation'][slot * 2 * cores:(slot + 1) * 2 * cores]
    grad = ranges['swiglu_grad_quant'][slot * 2 * cores:(slot + 1) * 2 * cores]
    dispatch = cfg.all_tasks[da[0]].dependent_event
    ready = _full_fence(cfg, da, dispatch)
    produced = _full_fence(cfg, replay, dispatch)
    join = cfg.all_tasks[grad[0]].dependent_event
    if not ready or not produced or not join & EVENT_PAIR_FLAG or not _full_fence(cfg, grad, join):
        return False
    pair = cfg.all_events[join & ~EVENT_PAIR_FLAG]
    if (pair.first_event, pair.second_event) != (ready, produced):
        return False
    for src, dst in zip(replay, grad):
        cfg.all_tasks[src].dependent_event = ready
        cfg.all_tasks[src].extra_value_1 |= _REPLAY_GRADIENT
        cfg.all_tasks[dst].extra_value_1 |= _REPLAY_GRADIENT
    return True


def _place_replay(math, comm, ranges, candidates, fifo, slots, cores, lane):
    """Exchange one upper dP partition for its producer without moving transfers or FIFO work."""
    replay, grad = ranges['restore_activation'], ranges['swiglu_grad_quant']
    moved = []
    for slot in slots:
        index = slot * 2 * cores + lane
        upper, lower_dp, upper_dp = replay[index + cores], grad[index], grad[index + cores]
        if (upper_dp not in candidates or upper_dp not in comm or upper not in math or lower_dp not in math
                or {upper, lower_dp} & (candidates | fifo)):
            return False
        comm[comm.index(upper_dp)] = upper
        math.remove(upper)
        math.insert(math.index(lower_dp) + 1, upper_dp)
        candidates.remove(upper_dp)
        candidates.add(upper)
        moved.append(upper)
    # Only deferred X columns can yield priority. The Dispatch prefix and Combine FIFO stay in place.
    positions = [i for i, tid in enumerate(comm) if tid in candidates]
    delayed = [comm[i] for i in positions if comm[i] not in moved]
    if any(tid not in ranges.get('restore_input_quant', ()) for tid in delayed):
        return False
    for i, tid in zip(positions, moved + delayed):
        comm[i] = tid
    return True


def _borrowed_slots(ranges, candidates, spec):
    """Use only experts already loaned to the paired communication AIV by the scheduler."""
    cores = spec.num_cube_cores
    for name, workers in (('da', cores), ('restore_activation', 2 * cores), ('swiglu_grad_quant', 2 * cores)):
        if len(ranges.get(name, ())) != workers * spec.local_experts:
            return ()
    grad = ranges['swiglu_grad_quant']
    return tuple(slot for slot in range(spec.local_experts) if grad[slot * 2 * cores + cores] in candidates)


def apply_replay_gradient(host: MXFP8Runtime, spec: MegaMoeSpec) -> MXFP8Runtime:
    """Fuse complete weighted replay groups while preserving the original task IDs and event counts."""
    if not _eligible(host, spec) or spec.backward_dispatch_dtype != 'mxfp8':
        return host
    cores = spec.num_cube_cores
    ranges = task_ranges(host.graph)
    cubes, vectors, candidates, fifo = _worker_layout(host.config, cores)
    slots = _borrowed_slots(ranges, candidates, spec)
    if not slots or not all(_paired_activation(host, spec, ranges, slot) for slot in slots):
        return host
    for lane in range(cores):
        if not _place_replay(*vectors[2 * lane:2 * lane + 2], ranges, candidates, fifo, slots, cores, lane):
            return host
    cfg = copy_runtime_config(host.config)
    if not all(_fuse_slot(cfg, ranges, slot, cores) for slot in slots):
        return host
    result = install_worker_queues(
        cfg, cubes, vectors, cube_ready_depth=cfg.worker_queues[0].ready_depth,
        vector_ready_depths=[q.ready_depth for q in cfg.worker_queues[cores:]],
        candidate_tasks=candidates, candidate_depths=list(cfg.worker_candidate_depths), fifo_candidates=fifo,
        poll_interval_us=cfg.worker_queues[0].poll_interval_us)
    validate_transport_owners(result, spec, vectors)
    if spec.pair_peer_puts:
        validate_peer_pairs(result, spec, vectors)
    result.schedule_info = dict(cfg.schedule_info, mx_replay_slots=slots)
    return replace(host, config=result)

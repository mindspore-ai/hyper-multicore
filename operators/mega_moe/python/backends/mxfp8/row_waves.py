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
"""Split independent M rows while preserving the physical expert and full TN fences."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
from dataclasses import replace

from hyper_multicore.scheduler import ATOMIC_ADD_VALUE_LEN, TaskDescC, TaskType
from hyper_multicore.tasks.utils import advance_tsv_cube_only, advance_tsv_vector_only

if TYPE_CHECKING:
    from hyper_multicore.scheduler import RuntimeConfigC
    from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec


def _pair(records, index, vector):
    """Give both halves explicit record versions. Older workers reject both versions."""
    record = records[index]
    if vector:
        first, second = (replace(record, row_wave=i) for i in (1, 2))
    else:
        first = type(record).from_buffer_copy(record)
        second = type(record).from_buffer_copy(record)
        for wave, item in enumerate((first, second), 1):
            item.version = 2
            item.flags |= wave << 2
    records[index] = first
    records.append(second)
    return len(records) - 1


def _band_events(cfg, values, home_output):
    """Follow both handshake lines with three wave fences, two guest credits and the home credits."""
    local = values.single_rank_expert_num
    waves = values.all_event_num + 3 + 2 * ATOMIC_ADD_VALUE_LEN
    guest = waves + 3 * local
    output = guest + 2 + local - 1
    if output + (local - 1 if home_output else 0) + ATOMIC_ADD_VALUE_LEN > cfg.event_capacity:
        raise ValueError("Guest bands exceed the event workspace")
    return waves, guest, output


def _bind_wave_events(expert, experts, stage, second, guest, backward, extra, home_output, first, output):
    # FIFO makes the last dY trigger cover both ranges. Both dX ranges retain the TN fence.
    """Bind completion and dependency events for one expert wave."""
    last = expert == experts - 1
    if stage == -1:
        second.dependent_event = guest if last else guest + 2 + expert
    elif stage != 2 or not backward:
        second.dependent_event = extra + ((stage - 1) % 3) * experts + expert
    if stage == 2 and (last or home_output):
        # Remote Combine may start on the first half. Self-copy still waits for the second.
        first.trigger_event = guest + 1 if last else output + expert
    elif stage < (1 if backward else 2):
        second.trigger_event = extra + (stage % 3) * experts + expert


def expand_row_waves(
    cfg: RuntimeConfigC, op: Any, values: Any, stage: str, records: Any, *, backward: bool, home_output: bool,
) -> None:
    """Use separate per-half projection and activation events. Join on the last projection."""
    vector = stage in (-1, 1)
    experts = values.single_rank_expert_num
    count = op.task_num
    width = count // experts
    base = values.pre_task_num - count
    extra, guest, output = _band_events(cfg, values, home_output)
    # Expand backwards in place so no unread descriptor can be overwritten.
    for i in reversed(range(count)):
        expert, worker = divmod(i, width)
        first = TaskDescC.from_buffer_copy(cfg.all_tasks[base + i])
        second = TaskDescC.from_buffer_copy(first)
        first.task_index = 2 * width * expert + worker
        second.task_index = first.task_index + width
        first.task_split_num = second.task_split_num = 2 * count
        second.extra_value_0 = _pair(records, first.extra_value_0, vector)
        _bind_wave_events(expert, experts, stage, second, guest, backward, extra, home_output, first, output)
        cfg.all_event_num_triggers[first.trigger_event] = width
        triggers = 2 * width if first.trigger_event == second.trigger_event else width
        cfg.all_event_num_triggers[second.trigger_event] = triggers
        cfg.all_tasks[base + first.task_index] = first
        cfg.all_tasks[base + second.task_index] = second
    indices = cfg.vector_task_indices if vector else cfg.cube_task_indices
    offset = cfg.task_index_num[int(vector)]
    indices[offset:offset + count] = range(base + count, base + 2 * count)
    cfg.task_index_num[int(vector)] += count
    advance = advance_tsv_vector_only if vector else advance_tsv_cube_only
    advance(values, count)
    op.task_num = 2 * count
    for output in op.outputs:
        output.split_num = op.task_num


def bind_guest_bands(cfg: RuntimeConfigC, op: Any, values: Any, *, home_output: bool) -> None:
    """Route two guest pieces with distinct rendezvous and the original QP0 owner."""
    local, peers = values.single_rank_expert_num, values.ep
    _, extra, output_events = _band_events(cfg, values, home_output)
    start = values.pre_task_num - op.task_num
    if op.task_num != values.all_expert_num:
        raise ValueError("Guest bands require one original fragment per slot and peer")
    for peer in range(peers):
        if op.name == 'dispatch':
            for j in range(local - 1):
                # The first put keeps the original event. The same QP owner
                # completes the second part without an extra queue entry.
                cfg.all_tasks[start + peer * local + j].extra_value_0 = (1 << 30) | (extra + 2 + j)
                cfg.all_event_num_triggers[extra + 2 + j] = peers
        if home_output and op.name == 'combine' and peer != values.rank_id:
            for j in range(local - 1):
                task = cfg.all_tasks[start + peer * local + j]
                # QP0 ownership and the remote completion credit are unchanged.
                task.extra_value_0 = (1 << 29) | task.dependent_event
                task.dependent_event = output_events + j
        first = cfg.all_tasks[start + (peer + 1) * local - 1]
        second = TaskDescC.from_buffer_copy(first)
        for j in (0, 2, 3):
            second.inputs[j].base_ptr_offset = op.task_num + peer
        if op.name == 'dispatch':
            second.trigger_event = extra
            cfg.all_event_num_triggers[extra] = peers
        else:
            first.dependent_event = extra + 1
        # Keep peer and slot identity, with additional tasks in rank-relative RATR order.
        cfg.all_tasks[values.pre_task_num + peer] = second
        cfg.vector_task_indices[values.pre_vector_task_num + peer] = (
            values.pre_task_num + (peer + values.rank_id) % peers)
    cfg.task_index_num[1] += peers
    advance_tsv_vector_only(values, peers)
    op.task_num += peers


def add_dispatch_tails(cfg: RuntimeConfigC, op: Any, values: Any, width: int) -> None:
    """Split early home slots on remote peers only, keeping both halves on the same FIFO."""
    peers, local = values.ep, values.single_rank_expert_num
    start = values.pre_task_num - op.task_num
    for slot in range(width):
        for lane in range(peers - 1):
            peer = (values.rank_id + lane + 1) % peers
            extra = slot * (peers - 1) + lane
            head = cfg.all_tasks[start + peer * local + slot]
            tail = values.pre_task_num + extra
            # The original event and high half of the credit word belong to
            # different pieces. Neither task may recreate the other's credit.
            cfg.all_tasks[tail] = head
            head.extra_value_0 |= 1 << 28
            cfg.all_tasks[tail].extra_value_0 |= 1 << 27
            cfg.vector_task_indices[values.pre_vector_task_num + extra] = tail
    count = width * (peers - 1)
    cfg.task_index_num[1] += count
    advance_tsv_vector_only(values, count)
    op.task_num += count


def order_dispatch_tails(cfg: RuntimeConfigC, spec: MegaMoeSpec, width: int) -> None:
    """RATR already placed the early heads first. Insert their tails before later slots."""
    peers = spec.ep_size
    pos = width * peers
    tail = spec.num_experts + peers
    end = tail + width * (peers - 1)
    ids = cfg.vector_task_indices
    ids[pos:end] = ids[tail:end] + ids[pos:tail]


def stripe_local_bands(cfg: RuntimeConfigC, op: Any, values: Any, rows: int, stripes: int) -> None:
    """Partition each local transfer, including the appended guest band, in whole rows."""
    local, rank = values.single_rank_expert_num, values.rank_id
    base = values.pre_task_num - op.task_num
    indices = [rank * local + i for i in range(local)] + [values.all_expert_num + rank]
    added = 0
    for index in indices:
        task = cfg.all_tasks[base + index]
        # task_index identifies the virtual peer/slot grid, whereas inputs
        # identify the original offset record (distinct for the second band).
        task.task_split_num *= stripes
        task.task_index *= stripes
        task.task_split_value = rows
        for part in range(1, stripes):
            tid = values.pre_task_num + added
            cfg.all_tasks[tid] = task
            cfg.all_tasks[tid].task_index += part
            cfg.vector_task_indices[values.pre_vector_task_num + added] = tid
            added += 1
    advance_tsv_vector_only(values, added)
    cfg.task_index_num[1] += added
    op.task_num += added


def _validate_remote_slot(task, lane, peers, local, peer, slot):
    idx = task.inputs[3].base_ptr_offset
    if (lane.ready_depth or task.task_split_num != peers * local or not 0 <= peer < peers or
            not (idx == task.task_index or (slot == local - 1 and idx == peers * local + peer))):
        raise ValueError("Peer drain needs an unsplit FIFO per remote rank")
    return idx


def _remote_combine_slot(task, size_port, spec, lane, schedule):
    """Identify the remote slot that must drain before the final guest credit."""
    peers, local = spec.ep_size, spec.local_experts
    mask = (1 << 7) | (1 << 9)
    expected = mask if schedule.get('mx_put') == 'stripe' else 0
    if (task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL or task.num_inputs != 4
            or task.inputs[3].input_position != size_port):
        return None
    # Local striping multiplies both dimensions of the virtual grid.
    # Only remote slots use the original, one-fragment descriptor.
    if task.task_split_num % spec.ep_size or task.task_split_num == 0:
        raise ValueError("Malformed Combine peer grid")
    peer, slot = divmod(task.task_index, task.task_split_num // peers)
    if peer == spec.rank_id:
        return None
    idx = _validate_remote_slot(task, lane, peers, local, peer, slot)
    if task.extra_value_1 & mask != expected:
        raise ValueError("All deferred Combine messages must drain the same queues")
    return peer, local if idx >= peers * local else slot


def _mark_combine_groups(moves, local, cfg):
    for group in moves.values():
        if (len({v[0] for v in group}) != 1 or sorted(v[2] for v in group) != list(range(local + 1))
                or group[-1][2] != local):
            raise ValueError("One sender must issue every slot before the final guest band")
        for _, tid, _, _ in group:
            cfg.all_tasks[tid].extra_value_0 |= 1 << 26


def group_combine_credits(cfg: RuntimeConfigC, spec: MegaMoeSpec, *, forward: bool) -> None:
    """One remote termination ADD after the last put on each sender."""
    peers, local = spec.ep_size, spec.local_experts
    moves = {p: [] for p in range(peers) if p != spec.rank_id}
    size_port = 15 if forward else 16
    for worker in range(cfg.num_workers // 2, len(cfg.worker_queues)):
        lane = cfg.worker_queues[worker]
        for tid in cfg.vector_task_indices[lane.begin:lane.end:lane.stride]:
            task = cfg.all_tasks[tid]
            move = _remote_combine_slot(task, size_port, spec, lane, cfg.schedule_info)
            if move is not None:
                peer, slot = move
                moves[peer].append((worker, tid, slot, task.trigger_event))

    events = {v[3] for group in moves.values() for v in group}
    if len(events) != 1 or cfg.all_event_num_triggers[next(iter(events))] < (local + 1) * peers:
        raise ValueError("Combine puts must signal one termination event")
    _mark_combine_groups(moves, local, cfg)
    cfg.schedule_info['mx_peer_drain'] = True

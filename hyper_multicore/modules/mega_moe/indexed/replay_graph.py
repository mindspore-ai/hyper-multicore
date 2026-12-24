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
"""Stage ranges and descriptor relocation for input replay in indexed graphs."""
from hyper_multicore.scheduler.graph import ComputeGraph
from hyper_multicore.scheduler.runtime import allocate_runtime_config


def task_ranges(graph: ComputeGraph) -> dict[str, range]:
    """Index logical stages in the order in which the task builder emitted them."""
    offset, ranges = 0, {}
    for op in graph.topological_sort():
        ranges[op.name] = range(offset, offset + op.task_num)
        offset += op.task_num
    return ranges


def extend_backward_config(old, spec, back_ranges, ranges):
    """Remap the lowered tasks and retain the original termination and handshake events."""
    main_ids = {before: after for name, ids in back_ranges.items() for before, after in zip(ids, ranges[name])}
    end = sum(map(len, ranges.values()))
    # Compact BF16 counts the final fence in task_num. Staged graphs keep it
    # immediately past the task count. Preserve each caller's convention.
    terminal = sum(map(len, back_ranges.values()))
    main_ids[terminal] = end
    cfg = allocate_runtime_config(end + 1, old.event_capacity, spec.local_experts, old.num_workers)
    for name in ('ready_event', 'completion_event', 'protocol_version'):
        setattr(cfg, name, getattr(old, name))
    cfg.task_num = end + (old.task_num - terminal)
    cfg.dynamic_data = old.dynamic_data
    cfg.all_event_num_triggers[:] = old.all_event_num_triggers[:]
    cfg.all_events[:] = old.all_events[:]
    cfg.atomic_add_values[:] = old.atomic_add_values[:]
    for before, after in main_ids.items():
        cfg.all_tasks[after] = old.all_tasks[before]

    return cfg, main_ids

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
"""Derive row-credit bounds from the emitted graph instead of a fixed layout.

The old experiment patch encoded EP size, local experts, task ids and event
numbers.  This module only changes credits when the graph itself proves the
same one-event-per-logical-expert contract.  Unknown layouts are left alone.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def graph_task_ranges(graph: Any) -> dict[str, range]:
    """Return task ranges in the graph builder's emitted order."""
    offset = 0
    result: dict[str, range] = {}
    for op in graph.topological_sort():
        result[op.name] = range(offset, offset + op.task_num)
        offset += op.task_num
    return result


def _event_groups(cfg: Any, tids: Iterable[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for tid in tids:
        event = int(cfg.all_tasks[tid].trigger_event)
        if 0 <= event < int(cfg.event_capacity):
            groups[event].append(int(tid))
        else:
            return {}
    return dict(groups)


def _is_uniform(groups: dict[int, list[int]]) -> bool:
    widths = {len(tasks) for tasks in groups.values()}
    return bool(widths) and len(widths) == 1 and next(iter(widths)) > 0


def _set_if_original(cfg: Any, event: int, expected: int, value: int) -> bool:
    current = int(cfg.all_event_num_triggers[event])
    if current != expected:
        # A non-matching value means another pass already owns the event.
        return False
    cfg.all_event_num_triggers[event] = int(value)
    return True


def _transport_groups(cfg: Any, tasks: range, logical_experts: int) -> dict[int, list[int]] | None:
    groups = _event_groups(cfg, tasks)
    if len(groups) != logical_experts or not _is_uniform(groups):
        return None
    # Every event must describe one logical expert.  A task index is the only
    # stable identity available across graph builders, so validate its range.
    for tids in groups.values():
        if any(int(cfg.all_tasks[tid].task_index) < 0 for tid in tids):
            return None
    return groups


def apply_adaptive_row_credits(cfg: Any, graph: Any, spec: Any, *, forward: bool) -> bool:
    """Raise transport completion credits using the actual graph geometry.

    This is deliberately conservative.  It handles indexed MXFP8 Push graphs
    with a bounded device route.  Pull, exact routing, unbounded routes and
    graphs with a non-uniform event layout are unchanged.
    """
    if not (getattr(spec, "indexed_home_experts", False)
            and getattr(spec, "dispatch_mode", None) == "push"
            and getattr(spec, "forward_dispatch_dtype", None) == "mxfp8"):
        return False
    bound = int(getattr(spec, "device_route_token_bound", 0) or 0)
    cores = int(getattr(spec, "num_cube_cores", 0) or 0)
    experts = int(getattr(spec, "num_experts", 0) or 0)
    top_k = int(getattr(spec, "top_k", 0) or 0)
    if min(bound, cores, experts, top_k) <= 0:
        return False

    ranges = graph_task_ranges(graph)
    dispatch = ranges.get("dispatch")
    if dispatch is None:
        return False
    dispatch_groups = _transport_groups(cfg, dispatch, experts)
    if dispatch_groups is None:
        return False

    changed = False
    dispatch_credit = bound * cores
    for event, tids in dispatch_groups.items():
        changed |= _set_if_original(cfg, event, len(tids), dispatch_credit)

    # Backward replay has a second indexed dispatch stage with the same
    # physical contract.  It is discovered by name, never by a fixed offset.
    if not forward:
        replay = ranges.get("restore_input_dispatch")
        if replay is not None:
            replay_groups = _transport_groups(cfg, replay, experts)
            if replay_groups is not None:
                for event, tids in replay_groups.items():
                    changed |= _set_if_original(cfg, event, len(tids), dispatch_credit)

    combine = ranges.get("combine")
    if combine is None:
        return changed
    combine_groups = _event_groups(cfg, combine)
    if len(combine_groups) != 1 or not _is_uniform(combine_groups):
        return changed
    event, tids = next(iter(combine_groups.items()))
    changed |= _set_if_original(cfg, event, len(tids), bound * top_k)
    return changed

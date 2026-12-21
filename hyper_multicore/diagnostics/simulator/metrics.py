# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Measurements shared by replay and offline schedule comparisons."""
from collections import defaultdict
from statistics import mean

from .worker import worker_lane


def union(intervals: list) -> list:
    """Merge overlapping or adjacent half-open intervals."""
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Negative interval")
        if end == start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersection(left: list, right: list) -> list:
    """Return the overlap of two interval sets without double-counting workers."""
    a, b = union(left), union(right)
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def difference(left: list, right: list) -> list:
    """Subtract coverage of right from left."""
    spans = union(left)
    cuts = iter(intersection(spans, right))
    cut = next(cuts, None)
    result = []
    for start, end in spans:
        while cut and cut[0] < end:
            if cut[0] > start:
                result.append((start, cut[0]))
            start = cut[1]
            cut = next(cuts, None)
        if start < end:
            result.append((start, end))
    return result


def resources(spans: dict, owners: dict, elapsed: float) -> dict:
    """Aggregate service time by physical resource group."""
    groups = defaultdict(lambda: defaultdict(float))
    last = defaultdict(float)
    for tid, (start, duration) in spans.items():
        group, core = worker_lane(owners[tid])
        groups[group][core] += duration
        last[group] = max(last[group], start + duration)
    return {group: {"workers": len(times), "busiest_us": max(times.values()),
                    "mean_active_us": mean(times.values()), "last_us": last[group],
                    "service_fraction": sum(times.values()) / (len(times) * elapsed)}
            for group, times in groups.items()}


def stage_ends(tasks: dict, spans: dict) -> dict:
    """Finish times on the rank-local clock."""
    ends = defaultdict(float)
    for index, (start, duration) in spans.items():
        name = tasks[index]["stage"]
        ends[name] = max(ends[name], start + duration)
    return dict(ends)


def internal_gaps(tasks: dict, spans: dict, owners: dict) -> dict:
    """Average time between tasks per physical worker, excluding startup and tail."""
    lanes = defaultdict(list)
    for index, (start, duration) in spans.items():
        if tasks[index]["stage"] != "terminate":
            lanes[owners[index]].append((start, start + duration))
    totals = defaultdict(list)
    for owner, stamps in lanes.items():
        group, _ = worker_lane(owner)
        stamps.sort()
        totals[group].append(sum(max(0, b[0] - a[1]) for a, b in zip(stamps, stamps[1:])))
    return {name: mean(times) for name, times in totals.items()}

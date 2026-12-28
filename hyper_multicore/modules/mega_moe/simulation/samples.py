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
"""Pair comparable MegaMoE samples by invocation."""
from collections import defaultdict


INVOCATION = ("printed_step", "layer", "microbatch_index", "phase", "chunk", "occurrence")


def window_key(labels: dict) -> tuple:
    """Pair ordinal calls inside a labeled window, never by process-local invocation ID."""
    return tuple(labels.get(k) for k in INVOCATION)


def scope(plan: dict) -> dict:
    """Identify models that may share a comparison."""
    keys = ("target", "cores", "source_bound", "receive_capacity", "geometry", "transfer_split")
    order = ("policy", "cube_order", "vector_order")
    return {**{k: plan.get(k) for k in keys}, **{k: plan["schedule"].get(k) for k in order}}


def paired(rows: list) -> list:
    """Aggregate only within an invocation. All windows must cover the same ranks."""
    groups = defaultdict(dict)
    for row in rows:
        key = window_key(row)
        if row["rank"] in groups[key]:
            raise ValueError("Duplicate rank within a sample window")
        groups[key][row["rank"]] = row
    ranks = next(iter(groups.values())).keys()
    if any(group.keys() != ranks for group in groups.values()):
        raise ValueError("Rank coverage differs across sample windows")
    return [list(group.values()) for group in groups.values()]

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
"""Check cyclic relabeling of task, event and physical transfer identities."""
from ..engine import TaskPlan


def remap(queue: dict, mapping: dict) -> dict:
    """Keep primary, candidate and FIFO boundaries in the same worker coordinates."""
    result = dict(queue)
    for key in ("tasks", "candidate_tasks", "fifo_candidate_tasks"):
        if key in queue:
            result[key] = [mapping.get(t, t) for t in queue[key]]
    return result


def same_queues(queues: list, original: list, mapping: dict) -> bool:
    """Compare complete queue descriptors after relabeling."""
    return all(remap(q, mapping) == ref for q, ref in zip(queues, original, strict=True))


def equivalent(peer: TaskPlan, source: TaskPlan, mapping: dict, remapped_signals: set | frozenset) -> bool:
    """Compare dependencies after relabeling incoming counters to the sampled rank."""
    events = {}
    for tid, original in mapping.items():
        if peer.credits.get(tid) != source.credits.get(original):
            return False
        if original in remapped_signals:
            events[peer.signals[tid]] = source.signals[original]
    limits = peer.thresholds
    for tid, deps in peer.deps.items():
        mapped = mapping.get(tid, tid)
        if tuple(events.get(e, e) for e in deps) != source.deps[mapped]:
            return False
        if any(limits[e] != source.thresholds[events.get(e, e)] for e in deps):
            return False
        signal = peer.signals.get(tid)
        if events.get(signal, signal) != source.signals.get(mapped):
            return False
    return True


def check_payloads(peer: dict, source: dict, mapping: dict, shift: int, ep: int) -> None:
    """Verify peer rotation, payload sizes and grouping for every physical transfer."""
    for tid, original in mapping.items():
        expected = [((dst + shift) % ep, size) for dst, size in source[original]]
        if peer[tid] != expected:
            raise ValueError("Physical transfer grouping is not rotationally symmetric")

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
"""Observed transfer service and empirical endpoint concurrency on the group clock."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class Transfers:
    """Measured spans and physical (peer, bytes) pairs per issuer, independent of event ownership."""

    spans: dict
    payloads: dict[int, list[tuple[int, int]]]
    stages: dict[int, str]
    node: str | None = None
    reads: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Response:
    """Empirical duration between two measured load levels. Never extrapolate."""

    low: float
    high: float
    low_us: float
    high_us: float

    def cost(self, load: float) -> float:
        """Interpolate only inside the measured range."""
        weight = min(1, max(0, (load - self.low) / (self.high - self.low)))
        return self.low_us + weight * (self.high_us - self.low_us)


def _response(points):
    """Fit when each half has at least four observations and cost rises with concurrency."""
    if len(points) < 8:
        return None
    points.sort()
    half = len(points) // 2
    low, fast = map(median, zip(*points[:half]))
    high, slow = map(median, zip(*points[-half:]))
    if high > low and slow > fast > 0:
        return Response(low, high, fast, slow)
    return None


def _loads(intervals):
    """Time-average active transfers over each span, taking the busier endpoint."""
    loads = defaultdict(float)
    for changes in intervals.values():
        total = active = last = 0
        starts = {}
        for stamp, delta, key in sorted(changes):
            total += active * (stamp - last)
            last = stamp
            active += delta
            if delta > 0:
                starts[key] = stamp, total
            else:
                start, before = starts.pop(key)
                loads[key] = max(loads[key], (total - before) / (stamp - start))
    return loads


class Traffic:
    """Calibrate with observed transfers, keeping all candidate times out of the fit."""

    def __init__(self, group: list[Transfers], entries: list) -> None:
        """Group remote payloads by issuing worker and physical peer."""
        self.entries = entries
        self.samples = group
        self.issued = [defaultdict(list) for _ in group]
        self.flows = {}
        self.classes = {}
        nodes = [m.node for m in group]
        for rank, model in enumerate(group):
            for tid, payloads in model.payloads.items():
                flows = tuple((peer, size) for peer, size in payloads if size and peer != rank)
                if not flows:
                    continue
                key = rank, tid
                self.flows[key] = flows
                stage = model.stages[tid]
                self.issued[rank][stage].append((tid, sum(size for _, size in flows)))
                if nodes[rank] and all(nodes[peer] for peer, _ in flows):
                    shape = tuple((nodes[rank] == nodes[peer], size) for peer, size in flows)
                    self.classes[key] = stage, tid in model.reads, shape
        self.curves = {}
        self.reference = {}

    def loads(self, timelines: list) -> dict:
        """A paired PUT occupies one worker but contributes to both peers."""
        intervals = defaultdict(list)
        for key, flows in self.flows.items():
            rank, tid = key
            start, duration = timelines[rank].spans[tid]
            if not duration:
                continue
            start += self.entries[rank]
            span = [(start, 1, key), (start + duration, -1, key)]
            local, remote = ("rx", "tx") if tid in self.samples[rank].reads else ("tx", "rx")
            intervals[local, rank].extend(span)
            for peer, _ in flows:
                intervals[remote, peer].extend(span)
        return _loads(intervals)

    def calibrate(self, baseline: list) -> None:
        """Fit within one window, stage, topology and exact payload shape."""
        points = defaultdict(list)
        for key, load in self.loads(self.samples).items():
            rank, tid = key
            if key in self.classes:
                points[self.classes[key]].append((load, self.samples[rank].spans[tid][1]))
        self.curves = {k: curve for k, rows in points.items() if (curve := _response(rows))}
        if self.curves:
            self.reference = self.loads(baseline)

    def adjustments(self, runs: list) -> dict:
        """Correct only the change in concurrency relative to the unmodified replay."""
        if not self.curves:
            return {}
        changes = {}
        for key, load in self.loads(runs).items():
            curve = self.curves.get(self.classes.get(key))
            if curve and key in self.reference:
                ratio = curve.cost(load) / curve.cost(self.reference[key])
                if abs(ratio - 1) > 1e-9:
                    changes[key] = ratio
        return changes

    def summary(self, rank: int, spans: dict, changes: dict) -> dict:
        """Remote payload per active interval, not physical line rate."""
        result = {}
        for stage, transfers in self.issued[rank].items():
            result[stage] = {
                **_summary(transfers, self.samples[rank].spans, spans),
                "calibrated_tasks": sum(self.classes.get((rank, tid)) in self.curves for tid, _ in transfers),
                "adjusted_tasks": sum((rank, tid) in changes for tid, _ in transfers),
            }
        return result


def local_transport(rank: int, sample: Transfers, spans: dict) -> dict:
    """Report bytes issued from the sampled rank without inferring any peer's throughput."""
    issued = defaultdict(list)
    for tid, flows in sample.payloads.items():
        size = sum(size for peer, size in flows if peer != rank)
        if size:
            issued[sample.stages[tid]].append((tid, size))
    return {stage: _summary(transfers, sample.spans, spans) for stage, transfers in issued.items()}


def _summary(transfers, measured, simulated):
    return {"tasks": len(transfers), "bytes": sum(n for _, n in transfers),
            "measured": _rates(transfers, measured), "simulated": _rates(transfers, simulated)}


def _rates(transfers, spans):
    """Count overlapping workers once in time, keeping the bytes of each transfer."""
    active = end = total = 0
    for start, duration in sorted(spans[tid] for tid, _ in transfers):
        active += max(0, start + duration - max(start, end))
        end = max(end, start + duration)
        total += duration
    size = sum(n for _, n in transfers)
    return {"first_us": min(spans[tid][0] for tid, _ in transfers), "last_us": end,
            "active_us": active, "effective_GBps": size / (1000 * active) if active else None,
            "mean_concurrency": total / active if active else None}

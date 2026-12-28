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
"""Joint replay of one complete EP group per captured invocation."""
from collections import defaultdict

from hyper_multicore.diagnostics.simulator.communication.group import ReplayGroup
from .samples import window_key


def _check_routes(group):
    """A source's sends to each expert must match the corresponding receiver's rows."""
    routes = [model.sample.workload for model in group]
    if not any(routes):
        return
    if "replica" in (routes[0] or {}):
        reference = routes[0]["replica"]
        fields = ("copies", "counts_by_source", "rank_nodes", "mte_edges", "receive_percent", "queue_view")
        for rank, route in enumerate(routes):
            if not route or any(route.get("replica", {}).get(k) != reference[k] for k in fields):
                raise ValueError(f"Inconsistent replica placement at EP rank {rank}")
    experts = group[0].sample.plan["target"]["num_experts"]
    local = experts // len(group)
    for route in routes:
        if not route or any(len(route.get(key, ())) != experts for key in ("dispatch_rows", "combine_rows")):
            raise ValueError("Incomplete EP route annotations")
    if group[0].sample.plan["target"].get("dispatch_mode") == "pull":
        # GET and the return PUT both index local receive rows by source peer.
        if any(r["dispatch_rows"] != r["combine_rows"] for r in routes):
            raise ValueError("Pull Dispatch and Combine must describe the same received rows")
        return
    for src, sender in enumerate(routes):
        for dst, receiver in enumerate(routes):
            sent = sender["dispatch_rows"][dst * local:(dst + 1) * local]
            received = receiver["combine_rows"][src * local:(src + 1) * local]
            if sent != received:
                raise ValueError(f"Inconsistent route rows from EP rank {src} to {dst}")


def _handshake(sample):
    return [(start, duration) for _, name, start, duration in sample.fixed if name == "ReadyHandshake"]


def _entries(group):
    """Use the recorded rendezvous as a clock anchor, if present on every rank."""
    handshakes = [_handshake(model.sample) for model in group]
    if any(handshakes) and not all(handshakes):
        raise ValueError("Missing ReadyHandshake on part of the EP group")
    gates = [max((t + d for t, d in spans), default=0) for spans in handshakes]
    last = max(gates)
    return [last - t for t in gates], "ready_handshake" if any(handshakes) else "equal_start"


def ep_windows(models: list) -> list:
    """Partition all inputs into complete, rank-ordered invocations."""
    ep = models[0].sample.plan["target"]["ep_size"]
    windows = defaultdict(dict)
    for index, model in enumerate(models):
        sample = model.sample
        window = windows[window_key(sample.labels)]
        rank = sample.plan["schedule"]["ep_rank"]
        if rank in window:
            raise ValueError("Duplicate EP rank in joint replay")
        window[rank] = index
    groups = []
    members = None
    for window in windows.values():
        if window.keys() != set(range(ep)):
            raise ValueError("Joint replay requires a complete EP group per invocation")
        indices = [window[r] for r in range(ep)]
        labels = [models[i].sample.labels for i in indices]
        ranks = [row["rank"] for row in labels]
        if len(set(ranks)) != ep or (members is not None and ranks != members):
            raise ValueError("Global ranks must identify the same ordered EP group")
        if any(row.get("ep_members", ranks) != ranks for row in labels):
            raise ValueError("EP members do not match the capture manifest")
        members = ranks
        groups.append(EpWindow(models, indices))
    return groups


class EpWindow:
    """A single observation with a fixed route, clock and calibration across candidates."""

    def __init__(self, models: list, indices: list) -> None:
        """Validate the captured group before evaluating candidates."""
        self.indices = indices
        self.group = [models[i] for i in indices]
        _check_routes(self.group)
        entries, self.clock = _entries(self.group)
        self.replay = ReplayGroup([m.plan for m in self.group], [m.transfers for m in self.group], entries,
                                  aligned=self.clock == "ready_handshake")

    def run(self, layouts: list, baseline: bool) -> list:
        """Resolve the MegaMoE epilogue separately for fixed and adjusted service."""
        initial, timelines, changes = self.replay.run(layouts, baseline=baseline)
        results = []
        for rank, model in enumerate(self.group):
            result = model.result(timelines[rank])
            result.transport = self.replay.traffic.summary(rank, result.spans, changes)
            result.fixed_service_us = result.end_us if not changes else model.result(initial[rank]).end_us
            result.clock = self.clock
            results.append(result)
        return results

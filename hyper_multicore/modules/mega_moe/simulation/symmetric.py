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
"""Replay one sampled rank under cyclic relabeling of the EP group."""
from collections import defaultdict
from dataclasses import replace

from hyper_multicore.diagnostics.simulator.analysis import path_summary
from hyper_multicore.diagnostics.simulator.communication.symmetry import check_payloads, equivalent, remap, same_queues
from .profile import Sample
from .ep import EpWindow
from .geometry import native_plan
from .presets import QueueBuilder, candidate_builder, check_capture, replay_spec
from .replay import Replay, Simulator
from .transport import transfer_peers, transport_order


def _rotate(values, shift):
    return values[-shift:] + values[:-shift]


def _routes(sample):
    """A cyclic traffic matrix fixes every row and column once one row is known."""
    target = sample.plan["target"]
    ep, experts = target["ep_size"], target["num_experts"]
    source = sample.plan["schedule"]["ep_rank"]
    route = sample.workload or {}
    sent, received = route.get("dispatch_rows", []), route.get("combine_rows", [])
    if len(sent) != experts or len(received) != experts:
        raise ValueError("Symmetric EP requires captured route rows")
    local = experts // ep
    if target["dispatch_mode"] == "push":
        for peer in range(ep):
            sender = (2 * source - peer) % ep
            if sent[peer * local:(peer + 1) * local] != received[sender * local:(sender + 1) * local]:
                raise ValueError("Dispatch and Combine rows do not describe a cyclic EP group")
    for rank in range(ep):
        shift = (rank - source) * local
        yield dict(route, node=None, dispatch_rows=_rotate(sent, shift), combine_rows=_rotate(received, shift))


def _rotations(sample):
    """Move the peer coordinate only. Preserve local expert, tile and compute task IDs."""
    ep = sample.plan["target"]["ep_size"]
    source = sample.plan["schedule"]["ep_rank"]
    stages = defaultdict(dict)
    for tid in transfer_peers(sample):
        task = sample.tasks[tid]
        stages[task["stage"]][task["index"]] = tid
    if not stages or stages.keys() != sample.plan.get("transfers", {}).keys():
        raise ValueError("Symmetric EP needs transfer geometry for each communication stage")
    for rank in range(ep):
        mapping = {}
        for ids in stages.values():
            offset = (rank - source) * (len(ids) // ep)
            mapping.update((tid, ids[(idx - offset) % len(ids)]) for idx, tid in ids.items())
        yield mapping


class SymmetricLayout:
    """Share native rank layouts across windows with identical plan and geometry."""

    def __init__(self, sample: Sample) -> None:
        """Verify the observed layout before binding the unsampled ranks."""
        plan = sample.plan
        spec = replay_spec(plan, {})
        self.phase = sample.labels["phase"]
        self.rows = (sample.workload or {}).get("shared_rows") or plan.get("shared_rows") or plan["source_bound"]
        self.rank = spec.rank_id
        self.maps = list(_rotations(sample))
        self.plans = [native_plan(replace(spec, rank_id=r), self.phase, self.rows)
                      for r in range(spec.ep_size)]
        original = self.plans[self.rank]
        check_capture(plan, original)
        self.rotates = all(same_queues(p["queues"], original["queues"], m)
                           for p, m in zip(self.plans, self.maps))

    def queues(self, changes: dict, *, project: bool = False, queue_builder: QueueBuilder | None = None) -> list:
        """Project unchanged transfer order or rebuild the candidate on every rank."""
        if not changes:
            return [p["queues"] for p in self.plans]
        build = candidate_builder(self.plans[self.rank], changes, self.rows, queue_builder)
        # External placements can be rank-dependent even if the sampled rank did not change.
        if queue_builder is not None:
            return [build(plan) for plan in self.plans]
        local = build(self.plans[self.rank])
        if project and self.rotates:
            mapping = self.maps[self.rank]
            before = self.plans[self.rank]["queues"]
            if transport_order(local, mapping) == transport_order(before, mapping):
                # The candidate preserves the physical transfer order on every lane.
                # Only peer IDs rotate. Compute tasks and ready windows are shared.
                projected = []
                for ids in self.maps:
                    inverse = {t: i for i, t in ids.items()}
                    projected.append([remap(q, inverse) for q in local])
                return projected
        return [local if r == self.rank else build(plan) for r, plan in enumerate(self.plans)]


class SymmetricWindow:
    """One measured service template, with no synthetic node identities or fitted rates."""

    def __init__(self, model: Simulator, layout: SymmetricLayout, full: bool) -> None:
        """Bind measured service by relative peer and validate the receiving events."""
        self.layout = layout
        self.model = model
        self.fold = not full and layout.rotates
        group = self._group()
        # Typical multi-step inputs only need the verified layout after this check.
        self.window = None if self.fold else group

    def _group(self):
        """Materialize peers for graph verification and non-foldable candidate queues."""
        layout, model = self.layout, self.model
        group = []
        sample = model.sample
        dispatch = model.transfers.reads or set(model.inferred_signals)
        for rank, (plan, mapping, route) in enumerate(zip(layout.plans, layout.maps, _routes(sample), strict=True)):
            spans = {t: sample.spans[mapping.get(t, t)] for t in plan["tasks"]}
            virtual = replace(sample, plan=plan, tasks=plan["tasks"], spans=spans, workload=route)
            peer = Simulator(virtual, joint_ep=True)
            check_payloads(peer.transfers.payloads, model.transfers.payloads, mapping,
                           rank - layout.rank, len(layout.plans))
            self.fold = self.fold and equivalent(peer.plan, model.plan, mapping, dispatch)
            group.append(peer)
        return EpWindow(group, list(range(len(group))))

    def run(self, queues: list, *, trace: bool = False) -> Replay:
        """Fold verified rotations, otherwise propagate credits on the full EP clock."""
        local = queues[self.layout.rank]
        if self.fold and all(same_queues(q, local, m) for q, m in zip(queues, self.layout.maps)):
            result = self.model.run_queues(local)
            result.clock = "symmetric_folded"
            result.ep_ends_us = [result.end_us] * len(queues)
        else:
            if self.window is None:
                self.window = self._group()
            runs = self.window.run(queues, baseline=False)
            result = replace(runs[self.layout.rank], clock="symmetric_full",
                             ep_ends_us=[run.end_us for run in runs],
                             ep_queue_path=path_summary(dict(enumerate(runs))))
            if trace:
                result.ep_trace = (self.window.group, runs)
        return result


class SymmetricBatch:
    """Reuse each rank layout across all captured windows of the same shape."""

    def __init__(self, models: list[Simulator], full: bool) -> None:
        """Keep plan reuse within one call, independent of observed timings."""
        layouts = {}
        self.windows = []
        for model in models:
            sample = model.sample
            key = (sample.plan.get("plan_sha256", id(sample.plan)), (sample.workload or {}).get("shared_rows"))
            if key not in layouts:
                layouts[key] = SymmetricLayout(sample)
            self.windows.append(SymmetricWindow(model, layouts[key], full))

    def run(self, changes: dict, *, trace: bool,
            queue_builder: QueueBuilder | None = None) -> tuple[list, list[Replay]]:
        """Return sampled-rank queues and timelines, plus modeled peer finishes."""
        cache = {}
        local, runs = [], []
        for window in self.windows:
            layout = window.layout
            key = layout, window.fold
            if key not in cache:
                cache[key] = layout.queues(changes, project=window.fold, queue_builder=queue_builder)
            queues = cache[key]
            local.append(queues[layout.rank])
            runs.append(window.run(queues, trace=trace and not runs))
        return local, runs

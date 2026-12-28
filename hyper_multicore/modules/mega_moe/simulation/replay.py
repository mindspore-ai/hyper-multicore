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
"""Bind MegaMoE profiling and external kernel boundaries to an explicit task graph."""
from collections import Counter
from dataclasses import dataclass, field

from hyper_multicore.diagnostics.simulator.communication.traffic import local_transport
from hyper_multicore.diagnostics.simulator.engine import TaskPlan, Timeline, execute
from hyper_multicore.diagnostics.simulator.worker import worker, worker_times
from .profile import INVALID, Sample, dependencies
from .transport import DISPATCH, balanced_dispatch, bind_transfers, transfer_peers


@dataclass
class Replay(Timeline):
    """One simulated timeline with the last queue or event predecessor for each task."""

    end_us: float
    cube_us: float
    combine_us: float
    fixed: list | None = None
    combine_ready_us: float = 0.0
    fixed_service_us: float | None = None
    ep_ends_us: list[float] = field(default_factory=list)
    ep_trace: tuple | None = None
    ep_queue_path: dict | None = None
    clock: str = "local"
    transport: dict = field(default_factory=dict)
    inferred_signals: dict = field(default_factory=dict)


def _dispatch_estimates(sample):
    """A busy consumer only bounds arrival from above.

    When two tasks run back-to-back, the scheduler already saw the event at
    its preceding poll. Allow one local issue interval before the previous
    completion. Preserve observed starts across waits and on first use.
    """
    estimates = {}
    for queue in sample.plan["queues"]:
        issue = sample.gaps.get(worker(queue), 0)
        sequence = sorted(queue["tasks"], key=lambda i: sample.spans[i][0])
        for last, tid in zip(sequence, sequence[1:]):
            end = sum(sample.spans[last])
            if sample.spans[tid][0] - end <= 2 * issue:
                estimates[tid] = max(0, end - issue)
    return estimates


def _prologue_time(sample, event, stages):
    """Resolve queue-external credits, including snapshots from before prologue metadata."""
    declared = sample.plan.get("prologue_events", {})
    name = next((stage for stage, number in declared.items() if number == event), None)
    if "prologue_events" not in sample.plan and len(stages) == 1:
        name = {"shared_up": "QuantXRow", "restore_input_dispatch": "PrepareReplayX"}.get(next(iter(stages)))
    if name is None:
        raise ValueError(f"Missing producer for event {event}")
    records = [(lane, start + duration) for lane, op, start, duration in sample.fixed if op == name]
    count = sample.plan["event_triggers"][event]
    if len(records) != count or len({lane for lane, _ in records}) != count or not count:
        raise ValueError(f"Expected {count} distinct {name} producers for event {event}")
    return max(end for _, end in records)


def _combine_delay(sample, consumers):
    """Preserve the observed send-to-consumer residual only on local replay."""
    combine = [i for i, t in sample.tasks.items() if t["stage"] == "combine"]
    delays = {}
    if combine:
        event = sample.tasks[combine[0]]["trigger_event"]
        if event in consumers:
            last = max(sum(sample.spans[i]) for i in combine)
            delays[event] = max(0, min(sample.spans[i][0] for i in consumers[event]) - last)
    return delays


def _boundaries(sample, plan, fixed_dispatch, symmetric):
    """Use observed first consumers only for fixed Dispatch arrivals.

    Both symmetric and measured groups derive Combine readiness from credits.
    """
    remote = {plan.signals[i] for i in plan.remote}
    producers = Counter()
    for tid, event in plan.signals.items():
        producers[event] += plan.credits.get(tid, 1)
    estimates = _dispatch_estimates(sample) if fixed_dispatch else {}
    fixed = {}
    for event, tids in plan.consumers.items():
        if event in fixed_dispatch:
            fixed[event] = min(estimates.get(i, sample.spans[i][0]) for i in tids)
        elif event in remote:
            continue  # Incoming credits are checked against the whole EP group.
        elif not producers[event]:
            fixed[event] = _prologue_time(sample, event, {sample.tasks[i]["stage"] for i in tids})
        elif producers[event] != plan.thresholds[event]:
            raise ValueError(f"Unsupported event {event} producer count")
    delays = {} if remote or symmetric else _combine_delay(sample, plan.consumers)
    return fixed, delays


def _task_plan(sample, inferred, remote, counts, *, external_dispatch, symmetric):
    """Convert profiler sentinels and external producers to an executable event graph."""
    signals = {i: t["trigger_event"] for i, t in sample.tasks.items() if t["trigger_event"] != INVALID}
    signals.update(inferred)
    ready, gaps, idle = worker_times(sample.plan["queues"], sample.ready, sample.gaps, sample.idle_entries or {})
    plan = TaskPlan(durations={i: s[1] for i, s in sample.spans.items()},
                    deps={i: dependencies(t) for i, t in sample.tasks.items()},
                    thresholds=sample.plan["event_triggers"], signals=signals,
                    ready=ready, gaps=gaps, remote=remote, credits=counts, idle=idle)
    fixed = set()
    if external_dispatch:
        fixed = {t["trigger_event"] for t in sample.tasks.values() if t["stage"] in DISPATCH}
    plan.fixed, plan.delays = _boundaries(sample, plan, fixed, symmetric)
    plan.signals = {i: e for i, e in signals.items() if i in plan.remote or
                    (e in plan.consumers and e not in plan.fixed)}
    return plan


class Simulator:
    """Simulate one non-preemptive worker per queue. Reuse calibration across proposals."""

    def __init__(self, sample: Sample, *, joint_ep: bool = False, balanced: bool = False,
                 symmetric: bool = False) -> None:
        """Bind measured service times to the event graph."""
        self.sample = sample
        self.rank = sample.plan["schedule"].get("ep_rank", sample.labels["rank"])
        balanced = balanced or symmetric
        target = sample.plan["target"]
        push = target.get("dispatch_mode", "push") == "push"
        if balanced and (joint_ep or not target.get("fuse_token_permute")):
            raise ValueError("Balanced replay requires a single indexed rank")
        peers = transfer_peers(sample) if joint_ep or balanced or not push else {}
        self.inferred_signals = balanced_dispatch(sample, peers) if balanced and push else {}
        self.transfers, counts, remote = bind_transfers(sample, peers, joint_ep=joint_ep)
        self.plan = _task_plan(sample, self.inferred_signals, remote, counts,
                               external_dispatch=push and not peers, symmetric=symmetric)
        self.suffix = max(0, sample.measured_us - max(sum(s) for s in sample.spans.values()))
        self.combine_event = next((t["trigger_event"] for t in sample.tasks.values() if t["stage"] == "combine"), None)

    def run(self, *, poll_us: float = 10) -> Replay:
        """Dispatch on completion and wake idle workers when their events become visible."""
        return self.run_queues(self.sample.plan["queues"], poll_us=poll_us)

    def run_queues(self, queues: list, *, poll_us: float = 10) -> Replay:
        """Replay the exact queues used for the structural diff."""
        if self.plan.remote:
            raise ValueError("Joint replay requires the complete EP group")
        result = self.result(execute([self.plan], [queues], [0.0], poll_us=poll_us)[0])
        if self.transfers.payloads:
            result.transport = local_transport(self.rank, self.transfers, result.spans)
        return result

    def _epilogue(self, timeline, ends, combine_ready):
        """Unpermute waits for incoming Combine and its own vector lane."""
        end = max(ends.values())
        if "queue_view" in self.sample.plan:
            # Queue completion cannot determine the cost of replica-gradient return.
            return end, [span for span in self.sample.fixed if not span[1].startswith("TokenUnpermute")]
        if not any(name.startswith("TokenUnpermute") for _, name, _, _ in self.sample.fixed):
            return end + self.suffix, self.sample.fixed
        last = {timeline.owners[i]: finish for i, finish in ends.items()}
        fixed = []
        for lane, name, start, duration in self.sample.fixed:
            if name.startswith("TokenUnpermute"):
                start = max(combine_ready, last.get(lane, 0)) + self.sample.gaps.get(lane, 0)
                end = max(end, start + duration)
            fixed.append((lane, name, start, duration))
        return end, fixed

    def result(self, timeline: Timeline) -> Replay:
        """Attach kernel-specific completion boundaries after queue execution."""
        ends = {i: sum(s) for i, s in timeline.spans.items()}
        cube = max(t for i, t in ends.items() if timeline.owners[i][0] == "aic")
        combine = max((t for i, t in ends.items() if self.sample.tasks[i]["stage"] == "combine"), default=0)
        ready = timeline.releases.get(self.combine_event, (0.0, None))[0]
        end, fixed = self._epilogue(timeline, ends, ready)
        return Replay(**vars(timeline), end_us=end, cube_us=cube, combine_us=combine, fixed=fixed,
                      inferred_signals=self.inferred_signals, combine_ready_us=ready)

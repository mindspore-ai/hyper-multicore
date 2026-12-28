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
"""Queue selection, event credits and endpoint sharing without a component graph."""
from types import SimpleNamespace

import pytest

from hyper_multicore.diagnostics.simulator.analysis import (
    analyze_group, critical_path, path_summary, task_delays, wait_totals,
)
from hyper_multicore.diagnostics.simulator.communication.group import ReplayGroup
from hyper_multicore.diagnostics.simulator.communication.traffic import Traffic, Transfers
from hyper_multicore.diagnostics.simulator.engine import TaskPlan, execute
from hyper_multicore.diagnostics.simulator.metrics import difference, intersection, union
from hyper_multicore.diagnostics.simulator.partition import tile_lineage
from hyper_multicore.diagnostics.simulator.worker import windows, worker_lane


def test_interval_algebra():
    """Simultaneous tasks on different workers cover a single interval."""
    spans = [(8, 10), (1, 4), (2, 5), (5, 6)]
    assert union(spans) == [(1, 6), (8, 10)]
    assert intersection(spans, [(3, 9)]) == [(3, 6), (8, 9)]
    assert difference(spans, [(3, 9)]) == [(1, 3), (9, 10)]


def test_worker_lanes():
    """The two vector workers of a core share its index on distinct tracks."""
    assert worker_lane(("aic", 3)) == ("Cube", 3)
    assert worker_lane(("aiv", 6)) == ("AIV0", 3)
    assert worker_lane(("aiv", 7)) == ("AIV1", 3)


def test_worker_windows():
    """Match the blocked FIFO and circular window cases in vector_ready_queue_test.cpp."""
    first, secondary, fifo = windows({"tasks": list(range(6)), "queue_ready_lookahead": 8,
                                      "candidate_tasks": [1, 2, 3], "candidate_ready_depth": 1,
                                      "fifo_candidate_tasks": [4, 5]})
    pending = {i: int(i in (0, 4)) for i in range(6)}
    sequence = []
    for _ in range(7):
        for queue in (first, secondary, fifo):
            task = queue.select(pending)
            if task is not None:
                sequence.append(task)
                break
        else:
            pending[0] = pending[4] = 0
    assert sequence == [1, 2, 3, 0, 4, 5]

    primary, _, _ = windows({"tasks": list(range(300)), "queue_ready_lookahead": 256})
    pending = {i: int(i == 0) for i in range(300)}
    assert [primary.select(pending) for _ in range(255)] == list(range(1, 256))
    assert primary.select(pending) is None
    pending[0] = 0
    assert primary.select(pending) == 0
    assert primary.select(pending) == 256


def test_concurrent_receives():
    """Equal transfers to one peer, with isolated and concurrent intervals measured on both sources."""
    group = []
    for rank in range(3):
        spans = {0: (rank * 10, 5), 1: (20 + rank * 10, 5), 2: (40, 8), 3: (50, 8)}
        group.append(Transfers(spans, {i: [(2, 100)] for i in spans}, {i: "combine" for i in spans}, str(rank)))
    traffic = Traffic(group, [0, 0, 0])
    control = group
    traffic.calibrate(control)
    assert not traffic.adjustments(control)
    candidate = [SimpleNamespace(spans=dict(s.spans)) for s in control]
    candidate[1].spans.update({0: (0, 5), 3: (60, 8)})
    assert traffic.adjustments(candidate) == {(0, 0): 8 / 5, (1, 0): 8 / 5, (0, 3): 5 / 8, (1, 3): 5 / 8}


def test_mixed_local_and_remote_credits():
    """Completion counts need no operator names, transfer payload or matched task IDs."""
    lane = ("worker", 0)
    sender = TaskPlan({17: 20}, {17: ()}, [], {17: 1}, {lane: 0}, remote={17: 1}, credits={17: 2})
    receiver = TaskPlan({3: 4, 5: 1}, {3: (), 5: (1,)}, [0, 3], {3: 1}, {lane: 0})
    queues = [[{"kind": "worker", "worker": 0, "tasks": tasks, "queue_ready_lookahead": 0}]
              for tasks in ([17], [3, 5])]
    transfers = [Transfers({}, {}, {}) for _ in queues]
    group = ReplayGroup([sender, receiver], transfers, [2, 0], aligned=False)
    _, results, changes = group.run(queues, baseline=True)
    assert not changes
    assert results[1].releases[1] == (22, (0, 17))
    assert results[1].spans[5] == (24, 1)
    assert results[1].remote_parent[5] == (0, 17)
    group_runs = dict(enumerate(results))
    assert path_summary(group_runs) == {"rank": 1, "task": 5, "end_us": 25, "tasks": 2,
                                        "remote_edges": 1, "service_us": 21}
    analysis = analyze_group(group_runs)
    assert critical_path(group_runs) == [(0, 17), (1, 5)]
    assert analysis["waits"] == [{"rank": 1, "worker": lane, "task": 5, "event": 1, "kind": "remote",
                                   "producer": (0, 17), "start_us": 4, "release_us": 22, "end_us": 24,
                                   "dependency_us": 18, "rescan_us": 2}]
    assert wait_totals(1, results[1]) == {"local": 0, "remote": 18, "fixed": 0, "rescan": 2}
    receiver.thresholds[1] = 4
    with pytest.raises(ValueError, match="receives 3 of 4"):
        ReplayGroup([sender, receiver], transfers, [2, 0], aligned=False)


def test_get_and_put_share_the_source_endpoint():
    """A GET issued by rank 1 and a PUT issued by rank 0 both transmit from rank 0."""
    samples = [Transfers({0: (0, 5)}, {0: [(2, 10)]}, {0: "send"}),
               Transfers({0: (0, 5)}, {0: [(0, 10)]}, {0: "read"}, reads=frozenset({0})),
               Transfers({}, {}, {})]
    assert Traffic(samples, [0, 0, 0]).loads(samples) == {(0, 0): 2, (1, 0): 2}


def test_waiting_consumers_share_the_last_credit():
    """Two overlapping waits contribute distinct worker time but one wall-clock interval."""
    plan = TaskPlan({0: 12, 1: 2, 2: 1}, {0: (), 1: (2, 1), 2: (1,)}, [0, 1, 1], {0: 1},
                    {("aic", i): t for i, t in enumerate([0, 1, 5])}, fixed={2: 9})
    queues = [{"kind": "aic", "worker": i, "tasks": [i], "queue_ready_lookahead": 1} for i in range(3)]
    run, = execute([plan], [queues], [4], poll_us=0)
    analysis = analyze_group({7: run})
    assert critical_path({7: run}) == [(7, 0), (7, 1)]
    assert analysis["producer_impacts"] == [{"producer": (7, 0), "on_path": True, "tasks": 2,
                                              "workers": 2, "worker_us": 18, "union_us": 11}]
    assert all(w["release_us"] == 16 and w["event"] == 1 for w in analysis["waits"])


def test_window_blocking_and_busy_time_are_disjoint():
    """A hole does not expose slot 2. Independent candidate work can still run during the wait."""
    lane = ("aiv", 0)
    plan = TaskPlan({0: 3, 1: 4, 2: 2, 3: 1}, {0: (1,), 1: (), 2: (), 3: (2,)}, [0, 1, 1], {},
                    {lane: 0}, gaps={lane: 1}, fixed={1: 10, 2: 2})
    queues = [{"kind": "aiv", "worker": 0, "tasks": [0, 1, 2, 3], "queue_ready_lookahead": 2,
               "candidate_tasks": [3]}]
    run, = execute([plan], [queues], [2], poll_us=0)
    assert list(run.spans) == [1, 3, 0, 2]
    delays = task_delays(run, plan.ready, plan.gaps)
    assert delays[2]["window_open_us"] == 16 and delays[2]["outside_window_us"] == 14
    assert delays[3]["release_us"] == 4 and delays[3]["ready_busy_us"] == 2
    assert delays[3]["other_ready_us"] == 1
    assert wait_totals(0, run)["fixed"] == 3
    assert critical_path({0: run}) == [(0, 0), (0, 2)]
    assert not analyze_group({0: run})["producer_impacts"]


def test_tile_lineage_nondivisible_partitions():
    """A crossing tile draws rows from two sources. Duplicates or missing tiles fail."""
    source = {0: ("work", 0), 3: ("work", 1)}
    target = {8: ("work", 0), 9: ("work", 1), 10: ("work", 2)}
    assert tile_lineage(11, source, 6, target, 4) == {
        8: [{"task": 0, "rows": 4}],
        9: [{"task": 0, "rows": 2}, {"task": 3, "rows": 2}],
        10: [{"task": 3, "rows": 3}],
    }
    for invalid in ({0: ("work", 0)}, {0: ("work", 0), 1: ("work", 0)}, {0: ("b", 0), 1: ("b", 1)}):
        with pytest.raises(ValueError):
            tile_lineage(11, invalid, 6, target, 4)


def test_residual_delay_changes_the_last_sender_without_blocking_issue():
    """Two ranks send to one event. Issuance order and arrival order differ."""
    lane = ("aiv", 0)
    plans = [TaskPlan({0: duration, 1: 2}, {0: (), 1: ()}, [], {0: 1}, {lane: 0}, remote={0: 2})
             for duration in (2, 6)]
    plans.append(TaskPlan({0: 3}, {0: (1,)}, [0, 2], {}, {lane: 0}))
    queues = [[{"kind": "aiv", "worker": 0, "tasks": list(p.deps), "queue_ready_lookahead": 1}] for p in plans]
    delayed = execute(plans, queues, [0, 0, 0], poll_us=0, transit_us={(0, 0): 9})
    assert delayed[0].spans[1] == (2, 2)
    assert delayed[2].remote_parent[0] == (0, 0)
    assert delayed[2].spans[0] == (11, 3)
    assert execute(plans, queues, [0, 0, 0], poll_us=0)[2].spans[0] == (6, 3)
    for invalid in ({(0, 0): -1}, {(0, 1): 2}, {(0, 0): float("nan")}):
        with pytest.raises(ValueError, match="remote signal"):
            execute(plans, queues, [0, 0, 0], transit_us=invalid)

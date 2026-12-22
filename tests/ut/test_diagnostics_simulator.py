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

from hyper_multicore.diagnostics.simulator.communication.group import ReplayGroup
from hyper_multicore.diagnostics.simulator.communication.traffic import Traffic, Transfers
from hyper_multicore.diagnostics.simulator.engine import TaskPlan
from hyper_multicore.diagnostics.simulator.metrics import difference, intersection, union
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
    receiver.thresholds[1] = 4
    with pytest.raises(ValueError, match="receives 3 of 4"):
        ReplayGroup([sender, receiver], transfers, [2, 0], aligned=False)


def test_get_and_put_share_the_source_endpoint():
    """A GET issued by rank 1 and a PUT issued by rank 0 both transmit from rank 0."""
    samples = [Transfers({0: (0, 5)}, {0: [(2, 10)]}, {0: "send"}),
               Transfers({0: (0, 5)}, {0: [(0, 10)]}, {0: "read"}, reads=frozenset({0})),
               Transfers({}, {}, {})]
    assert Traffic(samples, [0, 0, 0]).loads(samples) == {(0, 0): 2, (1, 0): 2}

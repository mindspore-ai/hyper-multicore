# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Tests for held-out EP evaluation, independent of device availability."""
from types import SimpleNamespace

import pytest

from hyper_multicore.diagnostics.simulator.communication.group import ReplayGroup
from hyper_multicore.diagnostics.simulator.communication.traffic import Transfers
from hyper_multicore.diagnostics.simulator.engine import TaskPlan, execute
from hyper_multicore.diagnostics.simulator.probes import LinkScenario, Probes, exposure
from hyper_multicore.diagnostics.simulator.screening import assess
from hyper_multicore.modules.mega_moe.simulation import validation


def test_local_transfer_overlap_and_polling():
    """Overlapping remote sends count once, with no changes to fixed replay."""
    spans = {0: (1, 5), 1: (2, 5), 2: (0, 10), 3: (6, 4)}
    transfers = Transfers(spans, {0: [(1, 1)], 1: [(1, 2)]}, {0: "put", 1: "put"})
    assert exposure([transfers], [transfers]) == {(0, 2): 0.6, (0, 3): 0.25}
    plan = TaskPlan({0: 3, 1: 4}, {0: (), 1: (0,)}, [1], {0: 0}, {("aic", 0): 0, ("aiv", 0): 0})
    queues = [[{"kind": k, "worker": 0, "tasks": [i], "queue_ready_lookahead": 1}
               for i, k in enumerate(("aic", "aiv"))]]
    with pytest.raises(ValueError, match="Missing polling"):
        execute([plan], queues, [0], poll_us={"aic": 1})
    run, = execute([plan], queues, [0], poll_us={"aic": 1, "aiv": 5})
    assert run.spans[1] == (5, 4)
    group = ReplayGroup([plan], [Transfers({}, {}, {})], [0], aligned=False)
    report = Probes(group, queues).run(queues)
    assert report["finish_us"] == {"fixed": 14, "poll_0": 7, "poll_20": 24,
                                  "traffic": 14, "overlap_minus": 14, "overlap_plus": 14}


def test_freeze_isolates_policy_cache(monkeypatch):
    """The same input can have several distinct layouts, even with equal durations."""
    model = SimpleNamespace(sample=SimpleNamespace(plan={"queues": [0]}))
    group = SimpleNamespace(group=[model], replay=None)
    monkeypatch.setattr(validation, "_groups", lambda *_: [group])
    monkeypatch.setattr(validation, "_observation", lambda _: {})
    monkeypatch.setattr(validation, "Probes", lambda *_, **kwargs: SimpleNamespace(run=lambda q: {"cost": len(q)}))

    def _build(_, fields, builder, cache):
        assert builder is None
        return cache.setdefault("same_plan", fields["order"])

    monkeypatch.setattr(validation, "_candidate_plans", _build)
    results = validation.freeze(None, "backward", {"one": {"order": [1]}, "two": {"order": [2]}})
    queues = {p["queues"] for p in results["windows"][0]["predictions"].values()}
    assert len(queues) == 3


def test_held_out_pairs(monkeypatch):
    """Pair using logical window labels, with strict shape, routing and layout checks."""
    base = {"window": [1, 6], "graph": "g", "clock": "ready_handshake", "queues": "base", "measured_us": 20}
    baseline = {"queues": "base", "finish_us": {"fixed": 21}}
    proposal = {"queues": "q", "finish_us": {"fixed": 19}}
    frozen = {"phase": "backward", "policies": {"p": {}},
              "windows": [dict(base, predictions={"baseline": baseline, "p": proposal})]}
    repeat, candidate = dict(base, measured_us=21), dict(base, measured_us=17, queues="q")
    monkeypatch.setattr(validation, "_groups", lambda capture, _: [capture])
    monkeypatch.setattr(validation, "_observation", lambda capture: capture)
    row, = validation.compare(frozen, repeat, candidate, "p")
    assert row["outside_repeat_gap"] and row["observed_delta_us"] == -3 and row["delta_us"]["fixed"] == -2
    for key, value in (("graph", "bad"), ("queues", "bad"), ("clock", "bad"), ("window", [2, 6])):
        with pytest.raises(ValueError):
            validation.compare(frozen, repeat, {**candidate, key: value}, "p")


def test_link_probe_preserves_control_and_handles_a_local_window():
    """Apply the payload ceiling once. Only remote arrivals see residual latency."""
    lane = ("aiv", 0)
    plans = [TaskPlan({0: 2}, {0: ()}, [], {0: 1}, {lane: 0}, remote={0: 1}),
             TaskPlan({0: 1}, {0: (1,)}, [0, 1], {}, {lane: 0})]
    transfers = [Transfers({0: (0, 2)}, {0: [(1, 12000), (0, 8000)]}, {0: "put"}),
                 Transfers({0: (5, 1)}, {0: [(1, 0)]}, {0: "put"})]
    group = ReplayGroup(plans, transfers, [0, 0], aligned=False)
    queues = [[{"kind": "aiv", "worker": 0, "tasks": [0], "queue_ready_lookahead": 1}]] * 2
    result = Probes(group, queues, link=LinkScenario(latency_us=9, gb_per_s=1)).run(queues)
    assert result["finish_us"]["fixed"] == 11
    assert result["finish_us"]["link"] == 31
    assert plans[0].durations == {0: 2}
    local = ReplayGroup([TaskPlan({0: 1}, {0: ()}, [], {}, {lane: 0})], transfers[1:], [0], aligned=False)
    assert Probes(local, queues[:1], link=LinkScenario(gb_per_s=1)).run(queues[:1])["finish_us"]["link"] == 1


def test_screening_pairs_scenarios_collapses_aliases_and_preserves_ambiguity():
    """Only compare like-for-like costs and group tied layouts without chaining."""
    rows = []
    for i in (0, 1, 2):
        base = {"fixed": 100 + i, "link": 130 + i}
        if i:
            base["entry"] = 125
        item = {"baseline": {"queues": "q", "finish_us": base}}
        for k, v in [("x", 8), ("alias", 8), ("y", 7), ("z", 6)]:
            costs = {name: cost - (v if name == "fixed" else -3) for name, cost in base.items()}
            item[k] = {"queues": str(v), "finish_us": costs}
        rows.append({"queues": "q", "predictions": item})
    a, b, c = assess(rows, resolution_us=1)["layouts"]
    assert a["names"] == ["x", "alias"] and [a["tier"], b["tier"], c["tier"]] == [1, 1, 2]
    assert a["faster"] == a["slower"] == 1 and a["incomplete_scenarios"] == ["entry"]
    assert a["speedup_range"][0] < 0 < a["speedup_range"][1]
    assert a["critical_path_changes"] is None
    rows[0]["predictions"]["alias"]["finish_us"]["fixed"] += 1
    with pytest.raises(ValueError, match="same queue"):
        assess(rows, resolution_us=1)
    rows[0]["predictions"]["alias"]["finish_us"]["fixed"] -= 1
    rows[0]["predictions"]["x"]["queues"] = "distinct"
    del rows[0]["predictions"]["x"]["finish_us"]["link"]
    with pytest.raises(ValueError, match="coverage"):
        assess(rows, resolution_us=1)

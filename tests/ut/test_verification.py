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
"""Cover device reservation and comparisons without hardware or a distributed runtime."""

import os
from types import SimpleNamespace

import pytest

from tests.common import compare_outcomes, npu_run


def test_device_inventory_excludes_unhealthy_ambiguous_and_busy():
    """Only a healthy card with an explicit no-process marker can be acquired."""
    report = """
| 5 | Device | OK | 65 |
| 1 | Device | OK | 70 |
| 2 | Device | OK | 70 |
| 3 | Device | Alarm | 70 |
| 4 | Device | OK | 70 |
| 2 | 780 | process | 200 |
| No running processes found in NPU 1 |
| No running processes found in NPU 2 |
| No running processes found in NPU 3 |
| No running processes found in NPU 5 |
"""
    assert npu_run.idle_cards(report) == [1, 5]


def test_reservation_rolls_back_partial_sets(tmp_path):
    """Do not leave a card locked while waiting for a larger allocation."""
    first = npu_run.reserve([1], 1, tmp_path)
    second = {}
    try:
        assert not npu_run.reserve([0, 1], 2, tmp_path)
        second = npu_run.reserve([0], 1, tmp_path)
        assert set(second) == {0}
    finally:
        for fd in (*first.values(), *second.values()):
            os.close(fd)


@pytest.mark.parametrize("inventory,expected", [([], 124), (None, 125)])
def test_device_wait_has_bounded_polling(monkeypatch, tmp_path, inventory, expected):
    """An unavailable query must not look like a successful no-card observation."""
    clock = SimpleNamespace(now=0)
    polls = []

    def _advance(seconds):
        clock.now += seconds

    def _query(deadline):
        assert deadline == 300
        polls.append(clock.now)
        return inventory

    monkeypatch.setattr(npu_run, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=_advance))
    monkeypatch.setattr(npu_run, "query", _query)
    monkeypatch.setattr(npu_run, "log", lambda message: None)
    assert npu_run.dispatch(1, ["unused"], None, tmp_path) == expected
    assert polls == list(range(0, 300, 2))
    assert clock.now == 300


def test_device_assignment_rechecks_the_allowed_set(monkeypatch, tmp_path):
    """Re-check after locking and honor the caller's physical device allowlist."""
    queries = iter(([1, 2, 3], [1, 2], [1, 2, 3], [1, 2, 3]))
    monkeypatch.setattr(npu_run, "query", lambda deadline: next(queries))
    monkeypatch.setattr(npu_run.time, "sleep", lambda _: None)

    def _launch(executable, command, env):
        assert executable == "run" and command == ["run", "job"]
        assert env[npu_run.VISIBLE] == "2,3"
        raise SystemExit(17)

    monkeypatch.setattr(npu_run.os, "execvpe", _launch)
    with pytest.raises(SystemExit) as error:
        npu_run.dispatch(2, ["run", "job"], {2, 3}, tmp_path)
    assert error.value.code == 17


def test_result_comparison_preserves_failures_and_missing_nodes(tmp_path):
    """A repeated failure needs inspection. Losing a node or changing state is visible."""
    frozen = tmp_path / "nodes.tsv"
    frozen.write_text("node\tstatus\ntests/a.py::case[1.2]\tfailure\ntests/a.py::old\tpassed\n", encoding="utf-8")
    report = tmp_path / "run.xml"
    report.write_text('<testsuite><testcase classname="tests.a" name="case[1.2]"><failure/></testcase>'
                      '<testcase classname="tests.a" name="new"/></testsuite>', encoding="utf-8")
    before = compare_outcomes.outcomes([frozen])
    after = compare_outcomes.outcomes([report])
    results = list(compare_outcomes.compare(before, after))
    assert [row[-1] for row in results] == ["review", "added", "missing"]
    assert list(compare_outcomes.compare(before, dict(before, **{"tests.a::old": "skipped"})))[-1][-1] == "changed"
    with pytest.raises(ValueError, match="single final result"):
        compare_outcomes.outcomes([report, report])
    report.write_text("<testsuite/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty"):
        compare_outcomes.outcomes([report])
    report.write_text('<testsuite><testcase time="0"><error/></testcase></testsuite>', encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete JUnit"):
        compare_outcomes.outcomes([report])

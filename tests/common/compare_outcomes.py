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
"""Compare the final outcome for each frozen pytest node across two builds."""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
import csv
from pathlib import Path
import xml.etree.ElementTree as ET


def _junit(path):
    for case in ET.parse(path).iter("testcase"):
        if not case.get("classname") or not case.get("name"):
            raise ValueError(f"Incomplete JUnit case in {path}, check for an interrupted run")
        status = next((tag for tag in ("failure", "error", "skipped") if case.find(tag) is not None), "passed")
        yield case.attrib["classname"] + "::" + case.attrib["name"], status


def _frozen(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            module, name = row["node"].split(".py::", 1)
            yield module.replace("/", ".") + "::" + name, row["status"]


def outcomes(paths: Iterable[Path]) -> dict[str, str]:
    """Accept a frozen nodes.tsv or a set of disjoint final JUnit files."""
    result = {}
    for path in paths:
        rows = _frozen(path) if path.suffix == ".tsv" else _junit(path)
        for node, status in rows:
            if node in result:
                raise ValueError(f"Choose a single final result for {node}")
            if status not in {"passed", "failure", "error", "skipped"}:
                raise ValueError(f"Unexpected status for {node}: {status}")
            result[node] = status
    if not result:
        raise ValueError("Empty result set")
    return result


def compare(before: Mapping[str, str], after: Mapping[str, str]) -> Iterator[tuple[str, str, str, str]]:
    """Keep historical failures visible, including improvements and new tests."""
    for node in sorted(before.keys() | after.keys()):
        old = before.get(node, "missing")
        current = after.get(node, "missing")
        if old == current:
            status = "matched" if old == "passed" else "review"
        elif old == "missing":
            status = "added"
        elif current == "missing":
            status = "missing"
        else:
            status = "changed"
        yield node, old, current, status


def main() -> int:
    """Exit nonzero for missing nodes, outcome drift or new non-passing cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(compare(outcomes(args.baseline), outcomes(args.candidate)))
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["node", "baseline", "candidate", "comparison"])
        writer.writerows(rows)
    print("comparison", dict(Counter(row[-1] for row in rows)))
    print("candidate", dict(Counter(row[2] for row in rows)))
    return int(any(status in {"missing", "changed"} or status == "added" and value != "passed"
                   for _, _, value, status in rows))


if __name__ == "__main__":
    raise SystemExit(main())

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
"""Read component-owned legacy wire constants shared by Python and C++."""

from collections.abc import Iterable
import json
from pathlib import Path
import re


_EXTENSIONS = None


def extension_files(kind: str) -> tuple[Path, ...]:
    """Read the extensions bound by the selected component plan."""
    return tuple(Path(__file__).with_name(name) for name in _EXTENSIONS[kind])


def records(paths: Iterable[Path]) -> dict:
    """Reject conflicting global legacy ids. New program-local ids are independent."""
    groups = {"TASK": {}, "DYNAMIC": {}, "OP": {}}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("//"):
                continue
            entry = re.fullmatch(r'HMC_(TASK|DYNAMIC|OP)\(([A-Z][A-Z0-9_]*), (\d+|"\w+")\)', line)
            if not entry:
                raise ValueError(f"Invalid component id in {path}: {line}")
            kind, name, raw = entry.groups()
            if (kind == "OP") == raw.isdigit():
                raise ValueError(f"Invalid component id type in {path}: {line}")
            value = raw.strip('"') if kind == "OP" else int(raw)
            if name in groups[kind] or value in groups[kind].values():
                raise ValueError(f"Duplicate component id in {path}: {line}")
            groups[kind][name] = value
    return groups


def legacy_enum(base: type, name: str, kind: str, common: dict, *, trailing: dict | None = None) -> type:
    """Recreate the historical enum including only installed component definitions."""
    tables = [records([path])[kind] for path in extension_files("wire")]
    extra = {}
    for table in sorted((item for item in tables if item), key=lambda item: min(item.values())):
        if extra.keys() & table.keys() or set(extra.values()) & set(table.values()):
            raise ValueError(f"Duplicate component id for {name}")
        extra.update(table)
    trailing = trailing or {}
    all_common = {**common, **trailing}
    if all_common.keys() & extra.keys() or set(all_common.values()) & set(extra.values()):
        raise ValueError(f"Component id conflicts with {name}")
    values = {**common, **extra, **trailing}
    if kind == "TASK":
        # Merge into the common numeric ranges while retaining each private table's declaration order.
        values = dict(sorted(values.items(), key=lambda item: sum(v <= item[1] for v in common.values())))
    module = "hyper_multicore.scheduler." + ("graph" if kind == "OP" else "config")
    return base(name, values, module=module)


def task_labels(task_type: type) -> dict[int, str]:
    """Load display labels by symbolic name from the selected legacy components."""
    labels = {}
    for path in extension_files("labels"):
        for name, label in json.loads(path.read_text(encoding="utf-8")).items():
            number = int(task_type[name])
            if number in labels or not isinstance(label, str) or not label:
                raise ValueError(f"Invalid or duplicate task label: {name}")
            labels[number] = label
    return labels


def task_index(programs: Iterable[dict]) -> dict:
    """Freeze worker, opcode, completion and availability together, keyed by entry."""
    cores = {"cube": 1, "vector": 2}
    index = {}
    for program in programs:
        entry = program["host_entry"]
        targets = tuple(program["targets"])
        tasks = {}
        for task in program.get("tasks", ()):
            resources = {task["core"]: 1} if "core" in task else task["resources"]
            if len(resources) != 1 or not set(resources).issubset(cores) or list(resources.values()) != [1]:
                raise ValueError("Expected a single cube or vector worker")
            if task["name"] in tasks or task["local_id"] in {value[1] for value in tasks.values()}:
                raise ValueError(f"Duplicate task for {entry}")
            tasks[task["name"]] = (cores[next(iter(resources))], task["local_id"], task["completion"])
        if entry in index:
            raise ValueError(f"Duplicate program entry: {entry}")
        index[entry] = targets, tasks
    return index

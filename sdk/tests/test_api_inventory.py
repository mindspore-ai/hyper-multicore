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
"""Compare the documented SDK contract with the actual selectable interfaces."""
import ast
from dataclasses import fields
from importlib import import_module
from itertools import product
from pathlib import Path
import json
import re
import runpy

import hmc_sdk
from hmc_sdk.build.context import CommunicationTarget, NativeBuildContext


_SDK = Path(__file__).resolve().parents[1]
_DOCUMENT = (_SDK / "docs/API.md").read_text(encoding="utf-8")
_API = json.loads((_SDK / "docs/api.json").read_text(encoding="utf-8"))
_CAPABILITIES = ("module", "parameter_precision", "typed_tiling", "shmem")


def _names(cell):
    return set(re.findall(r"`([\w.]+)`", cell))


def test_component_api_inventory(monkeypatch):
    """Each capability combination must have exactly the documented static imports."""
    monkeypatch.syspath_prepend(str(_SDK / "_build"))
    boundary = import_module("_hyper_multicore_bootstrap").load_module("boundary")
    entries = _API["runtime"]
    assert set(entries) == {"base", *_CAPABILITIES}
    for flags in product((False, True), repeat=len(_CAPABILITIES)):
        enabled = {name for name, flag in zip(_CAPABILITIES, flags) if flag}
        selected = {"symbols": ["example_op"], "capabilities": enabled - {"shmem"}}
        expected = {"torch.ops": {"example_op"}}
        for condition in {"base", *enabled}:
            for module, names in entries[condition].items():
                key = module.removeprefix("hyper_multicore").lstrip(".")
                expected.setdefault(key, set()).update(names)
        assert boundary.runtime_surface(selected, "shmem" in enabled) == expected, enabled


def test_development_api_inventory():
    """Check offline imports and the complete version-one build context."""
    rows = _API["development"]
    assert set(rows["hmc_sdk"]) == set(hmc_sdk.__all__)
    for module, names in rows.items():
        loaded = import_module(module)
        for name in names:
            assert hasattr(loaded, name), (module, name)
    for context in (CommunicationTarget, NativeBuildContext):
        members = {field.name for field in fields(context)}
        if context is NativeBuildContext:
            members.add("api_version")
        assert set(_API["build"][context.__name__]) == members


def test_product_entry_points():
    """Product integration has its own role. Its exports never grant component access."""
    public = _API["product"]
    product_module = runpy.run_path(str(_SDK / "product.py"))
    assert set(public["sdk.product"]) == set(product_module["__all__"])
    assert all(callable(product_module[key]) for key in public["sdk.product"])
    assert set(public["commands"]) == {"build", "dependencies"}
    assert all(f"python sdk/product.py {command}" in _DOCUMENT for command in public["commands"])


def test_native_api_inventory():
    """A header addition or retirement requires a deliberate contract change."""
    root = _SDK / "include"
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert set(_API["headers"]) == actual
    assert set(re.findall(r"`<(hmc_sdk/[^>]+)>`", _DOCUMENT)) == actual


def test_documented_python_inventory():
    """Ignore table widths and extra description columns, keep all symbols under the right condition."""
    expected = {("基础" if condition == "base" else condition, module): set(names)
                for condition, modules in _API["runtime"].items() for module, names in modules.items()}
    expected.update({("", module): set(names)
                     for stage in ("build", "development") for module, names in _API[stage].items()})
    expected["", "sdk.product"] = set(_API["product"]["sdk.product"])
    found = {}
    for line in _DOCUMENT.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not _names(cells[-1]):
            continue
        for index, cell in enumerate(cells[:-1]):
            module = cell.strip("`")
            if module.startswith("hyper_multicore") and index:
                key = cells[0], module
            elif ("", module) in expected:
                key = "", module
            else:
                continue
            found.setdefault(key, set()).update(_names(cells[-1]))
            break
    assert found == expected


def test_primitive_defines_are_independent_of_component_stages():
    """Adapted primitives may consume only the SDK's documented compile-time switches."""
    source = "\n".join(p.read_text() for p in (_SDK / "third_party/patches/compute").glob("*.patch"))
    switches = set(re.findall(r"\bHMC_SDK_\w+", source))
    assert switches == set(_API["primitive_defines"]) == set(re.findall(r"`(HMC_SDK_\w+)`", _DOCUMENT))
    assert not re.search(r"\bHMC_MX_INDEXED_|\bHYPER_MULTICORE_MX_LOGICAL_VECTOR", source)


def test_application_and_factory_contracts():
    """The application surface and typed factory index must point to actual exports."""
    exported = {f"{module}.{name}" for stage in _API["runtime"].values()
                for module, names in stage.items() for name in names}
    return_only = _API["return_only"]
    results = {value.removesuffix("[]") for value in _API["returns"].values()}
    exported_types = {symbol.rsplit(".", 1)[-1] for symbol in exported}
    assert set(_API["returns"]) <= exported
    assert results <= set(_API["members"])
    assert results - exported_types == set(return_only)
    for name, access in return_only.items():
        assert access == ("record" if _API["members"][name] else "presence")
    for module, names in _API["application"].items():
        assert module in _DOCUMENT
        assert all(f"`{name}`" in _DOCUMENT for name in names)


def test_factory_record_fields():
    """Check returned tuple fields against their definitions without loading native dependencies."""
    records = {
        "TransportCapabilities": "runtime/python/shmem/_transport.py",
        "WorkerTasks": "src/hmc_sdk/core/queues.py",
        "TaskBinding": "runtime/python/runtime.py",
    }
    for name, path in records.items():
        tree = ast.parse((_SDK / path).read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
        actual = {field.target.id for field in cls.body if isinstance(field, ast.AnnAssign)}
        assert actual == set(_API["members"][name])


def test_sdk_source_directories_have_owners():
    """Include source containers as well as leaves, independent of Git or a parent checkout."""
    actual = {"."}
    for path in _SDK.rglob("*"):
        relative = path.relative_to(_SDK)
        if relative.parts[0] in {"build", "dist"} or not path.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info")
               for part in relative.parts[:-1]):
            continue
        actual.update(parent.as_posix() for parent in relative.parents)
    guide = (_SDK / "docs/RSI.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| [^|\n]+ \| [^|\n]+ \|$", guide, re.M)
    assert len(rows) == len(set(rows))
    assert set(rows) == actual


def test_object_and_header_operations_are_documented():
    """A public type, native header, or new use of a typed member needs an explicit contract."""
    document = (_SDK / "docs/MEMBERS.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| ([^|\n]+) \|$", document, re.M)
    members = {name: _names(cell) for name, cell in rows if not name.endswith((".h", ".hpp"))}
    headers = {"hmc_sdk/" + name: _names(cell) for name, cell in rows if name.endswith((".h", ".hpp"))}
    assert members == {key: set(names) for key, names in _API["members"].items()}
    assert set(headers) == set(_API["headers"])
    for name, public in headers.items():
        source = (_SDK / "include" / name).read_text(encoding="utf-8")
        assert public and public <= set(re.findall(r"\b\w+\b", source)), name
    types = {**_API["build"], **_API["members"]}
    for key, result in _API["member_types"].items():
        owner, member = key.removesuffix("()").split(".")
        assert member in types[owner]
        assert result.removesuffix("[]") in types
    for names in _API["members"].values():
        assert all(name.isidentifier() and not name.startswith("_") for name in names)


def test_worker_extension_points_are_explicit():
    """CRTP clients extend behavior through methods without accessing the scheduler's state."""
    headers = _SDK / "include/hmc_sdk/runtime"
    document = (_SDK / "docs/MEMBERS.md").read_text(encoding="utf-8")
    for header in ("program_worker.h", "aiv_pipeline_worker.h"):
        source = (headers / header).read_text(encoding="utf-8")
        public, private = source.split("\n private:", maxsplit=1)
        assert "friend " not in source
        assert "uint32_t worker_id_" in private
        assert not re.search(r"^ (?:public|protected):", private, re.M)
        for method in re.findall(r"__aicore__ [^\n(]*?\b(\w+)\(", public):
            if method != "holdsCycleProfileRecords":
                assert f"`{method}`" in document, method

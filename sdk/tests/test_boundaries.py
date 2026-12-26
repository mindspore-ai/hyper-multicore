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
"""Check source boundaries in an exported SDK with no surrounding checkout."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parents[1] / "src/hmc_sdk"


def _imports(source):
    package = ".".join(source.relative_to(ROOT.parent).parts[:-1])
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield resolve_name("." * node.level + (node.module or ""), package)


def test_sdk_dependencies_are_one_way():
    """Core and contracts stand alone. Only the build layer assembles both."""
    layers = {
        "cli": {"build"},
        "core": {"core"},
        "contract": {"contract"},
        "packaging": {"packaging", "contract"},
        "providers": {"providers", "core", "contract"},
        "build": {"build", "contract", "core"},
        "__init__.py": {"build", "contract"},
    }
    for path in ROOT.rglob("*.py"):
        owner = path.relative_to(ROOT).parts[0]
        for name in _imports(path):
            top, _, module = name.partition(".")
            if top == "hmc_sdk":
                assert module.split(".")[0] in layers[owner], (path, name)
            elif top not in sys.stdlib_module_names:
                allowed = {("contract", "tomllib"), ("contract", "tomli"), ("build", "wheel")}
                assert (owner, top) in allowed, (path, name)


def test_device_headers_are_self_contained():
    """Device headers may include adjacent SDK headers and the compiler API."""
    for path in (ROOT.parents[1] / "include").rglob("*.h*"):
        system = re.findall(r'^\s*#include\s*<([^>]+)>', path.read_text(encoding="utf-8"), re.MULTILINE)
        for name in system:
            if path.parent.name == "torch":
                assert name == "mutex", (path, name)
            elif name == "shmem.h":
                assert path.relative_to(ROOT.parents[1] / "include/hmc_sdk").parts[0] == "comm"
            else:
                assert name in {"cstddef", "cstdint", "cstring"}, (path, name)
        for name in re.findall(r'^\s*#include\s*"([^"]+)"', path.read_text(encoding="utf-8"), re.MULTILINE):
            if path.parent.name == "torch":
                assert name == "op_plugin/include/npu_cpp_extension.h", (path, name)
                continue
            if name == "kernel_operator.h":
                continue
            header = (path.parent / name).resolve()
            assert header.is_relative_to(ROOT.parents[1] / "include") and header.is_file(), (path, name)


def test_native_assets_do_not_reference_an_operator_checkout():
    """The native toolchain can consume selected projects, never a fixed business checkout."""
    sdk = ROOT.parents[1]
    for name in ("_build", "runtime", "tools", "cmake", "primitives", "third_party"):
        assert (sdk / name).is_dir()
        for path in (sdk / name).rglob("*"):
            if path.suffix not in {".py", ".sh", ".bash", ".json", ".cmake", ".txt"}:
                continue
            source = path.read_text(encoding="utf-8")
            assert not re.search(r"(?:products/|operators/mega_|hyper_multicore.modules.mega_)", source), path


def test_no_component_dispatch_in_native_or_runtime_code():
    """Cover packaging, CMake, Host, Device and shell entry points as well as SDK Python."""
    sdk = ROOT.parents[1]
    forbidden = re.compile(r"mega_?(?:moe|gate|mhc)|hot_?replica|dsv3|TASK_(?:MHC|GATE)_"
                           r"|Mhc(?:Post|Grad|Input|Mapping|Projection)|HP_EXPERT", re.I)
    for path in sdk.rglob("*"):
        if path.relative_to(sdk).parts[0] in {"build", "dist", "tests"} or "__pycache__" in path.parts:
            continue
        if path.suffix not in {".h", ".hpp", ".cpp", ".asc", ".py", ".in", ".bash", ".sh", ".cmake",
                               ".txt", ".json", ".patch", ".toml"}:
            continue
        source = path.read_text(encoding="utf-8")
        # Upstream Sinkhorn patches extend MhcPostKernel, not a component entry point.
        if path.suffix == ".patch":
            source = re.sub(r"MhcPost(?=Kernel|Backward)", "Post", source)
        assert not forbidden.search(source), path

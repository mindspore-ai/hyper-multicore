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
"""Check dependency direction without importing NPU modules."""
import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "hyper_multicore"


def imports(path: Path) -> Iterator[str]:
    """Yield absolute module paths for both import syntaxes."""
    package = ".".join(path.relative_to(ROOT).parent.parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{item.name}" for item in node.names)


def test_ops_do_not_depend_on_mega_kda_module():
    forbidden = "hyper_multicore.modules.mega_kda"
    for name in imports(PACKAGE / "torch" / "ops.py"):
        assert name != forbidden and not name.startswith(forbidden + "."), name


def test_validation_and_sizes_are_independent_of_runtime():
    for filename in ("check.py", "workspace.py"):
        path = PACKAGE / "modules" / "mega_kda" / filename
        for name in imports(path):
            if name.startswith("hyper_multicore."):
                assert name.startswith("hyper_multicore.modules.mega_kda.graph."), name
            assert not name.startswith(("torch_npu", "torch.npu", "torch.distributed")), name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("npu", "distributed"), ast.unparse(node)


def test_backward_headers_stay_phase_sized():
    kernel = PACKAGE / "ops" / "hyper_mega_kda_grad" / "op_kernel"
    entry = kernel / "kda_bwd_fast.h"
    assert entry.is_file()
    for path in kernel.rglob("*.h"):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 900, f"{path.name} has {len(lines)} lines, split it by phase"
    assert "__aicore__" not in entry.read_text(encoding="utf-8")

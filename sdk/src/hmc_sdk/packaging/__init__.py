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
"""Produce the same lazy entry points and static types for all native distributions."""

from pathlib import Path
import shutil


def write_exports(root: Path, template: Path, scopes: dict) -> None:
    """Check import slots, then materialize the declared public and experimental exports."""
    for scope, exports in scopes.items():
        if scope == "experimental" and not exports:
            continue
        target = root if scope == "public" else root / "experimental"
        target.mkdir(exist_ok=True)
        collision = {p.stem for p in target.iterdir() if p.is_dir() or p.suffix == ".py"} & exports.keys()
        if collision:
            raise ValueError(f"Duplicate public export: {sorted(collision)}")
        prefix = "." if scope == "public" else ".."
        lookup = {name: (prefix + module, symbol) for name, (module, symbol) in sorted(exports.items())}
        for name in ("__init__.py", "__init__.pyi", "_exports.py"):
            if (target / name).exists():
                raise ValueError(f"Reserved runtime path: {target / name}")
        shutil.copyfile(template, target / "__init__.py")
        (target / "_exports.py").write_text(f"EXPORTS = {lookup!r}\n", encoding="utf-8")
        stub = "".join(f"from {module} import {symbol} as {name}\n"
                       for name, (module, symbol) in lookup.items())
        (target / "__init__.pyi").write_text(stub, encoding="utf-8")

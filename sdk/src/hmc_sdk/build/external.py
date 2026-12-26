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
"""Build trusted external local components from a pinned SDK snapshot."""

from __future__ import annotations

from typing import Sequence
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ..contract.component import load_component
from . import include_dir
from .resolve import resolve


def digest(path: Path) -> str:
    """Hash a regular file in bounded chunks."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _sdk_identity():
    root = include_dir().parent
    files = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.suffix in {".py", ".h", ".hpp"}}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _module(component):
    """One Python facade and a colocated, privately built shared library per component."""
    if (component.sources.host != ("build.py",) or len(component.sources.python) != 1
            or component.sources.patches or component.sources.torch or component.runtime_files):
        raise ValueError(f"{component.key} needs the local build.py + one Python module contract")
    path = Path(component.sources.python[0])
    if path.parent != Path(".") or path.suffix != ".py" or not path.stem.isidentifier() or path.stem == "__init__":
        raise ValueError(f"Invalid Python facade for {component.key}")
    if any(program.protocol != "local" for program in component.programs):
        raise ValueError(f"{component.key} requires an external communication provider")
    return path.stem


def prepare(roots: Sequence[Path], target: str, toolchain: str) -> dict:
    """Resolve without importing or executing component sources."""
    components = [load_component(root) for root in roots]
    modules = [_module(item) for item in components]
    if len(modules) != len(set(modules)):
        raise ValueError("Duplicate Python facade")
    plan = resolve(components, [target], toolchain=toolchain)
    return {"sdk": _sdk_identity(), "plan": json.loads(plan.to_json())}


def build(roots: Sequence[Path], document: dict, workdir: Path, toolchain: str) -> None:
    """Execute only explicitly supplied build scripts after rechecking the plan."""
    roots = tuple(path.resolve() for path in roots)
    workdir = workdir.resolve()
    if any(workdir.is_relative_to(path) for path in (*roots, include_dir().parent)):
        raise ValueError("Build outside the component and SDK directories")
    target, = document["plan"]["targets"]
    if prepare(roots, target["target"], toolchain) != document:
        raise ValueError("SDK, toolchain or component changed since planning")
    workdir.mkdir(parents=True, exist_ok=False)
    payload = workdir / "payload"
    for root in roots:
        component = load_component(root)
        module = _module(component)
        output = workdir / "objects" / module
        output.mkdir(parents=True)
        subprocess.run([sys.executable, "-I", "-B", str(root / "build.py"), "--target", target["target"],
                        "--output", str(output)], cwd=output, check=True)
        library = output / f"lib{component.name}.so"
        if not library.is_file() or library.is_symlink():
            raise ValueError(f"Missing regular output {library.name}")
        destination = payload / module
        destination.mkdir(parents=True)
        shutil.copyfile(root / component.sources.python[0], destination / "__init__.py")
        shutil.copyfile(library, destination / library.name)
    if prepare(roots, target["target"], toolchain) != document:
        raise ValueError("Source or SDK changed while building")
    identity = {"target": target["target"], "plan": document["plan"]["fingerprint"], "sdk": document["sdk"],
                "files": inventory(payload)}
    (workdir / "product.json").write_text(json.dumps(identity, sort_keys=True, indent=2), encoding="utf-8")


def inventory(payload: Path) -> dict[str, str]:
    """Allow only loadable modules and their native libraries in the release tree."""
    files = {}
    for path in sorted(payload.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink in staged payload: {path}")
        if path.is_dir():
            continue
        if (path.parent.parent != payload or not path.parent.name.isidentifier()
                or (path.name != "__init__.py" and path.suffix != ".so")):
            raise ValueError(f"Unexpected runtime file: {path}")
        files[path.relative_to(payload).as_posix()] = digest(path)
    if not files:
        raise ValueError("Empty runtime payload")
    return files

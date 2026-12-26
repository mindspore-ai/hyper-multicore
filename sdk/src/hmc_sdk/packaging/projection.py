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
"""Keep source-to-runtime provenance local to the planning process."""

from __future__ import annotations

from typing import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import shutil


_origins = ContextVar("source_origins", default=None)


@contextmanager
def capture_sources(work: Path) -> Iterator[None]:
    """Only the Host developer command requests this temporary, non-publishable map."""
    origins = {}
    token = _origins.set(origins)
    try:
        yield
        component = work / "component"
        sources = {p.relative_to(component).as_posix(): str(src) for p, src in origins.items()
                   if p.is_relative_to(component) and p.read_bytes() == src.read_bytes()}
        (work / "sources.json").write_text(json.dumps(sources, sort_keys=True), encoding="utf-8")
    finally:
        _origins.reset(token)


def copy_input(root: Path, name: str, source: Path, *, origin: Path) -> None:
    """Reject out-of-tree inputs and ambiguous ownership of a staged file."""
    target = root / name
    if (not target.resolve().is_relative_to(root.resolve()) or ".." in Path(name).parts
            or not source.resolve().is_relative_to(origin.resolve())):
        raise ValueError(f"Invalid component input: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        raise ValueError(f"Symlink in component: {name}")
    if source.is_dir():
        target.mkdir(exist_ok=True)
        for item in source.iterdir():
            if item.name != "__pycache__":
                copy_input(root, str(Path(name) / item.name), item, origin=origin)
    elif not target.exists():
        shutil.copyfile(source, target)
        origins = _origins.get()
        if origins is not None and target.suffix == ".py":
            origins[target] = origins.get(source, source)
    elif target.read_bytes() != source.read_bytes():
        raise ValueError(f"Conflicting component file: {name}")


def _copy_package_root(source_path, name, reserved, copy, root, path):
    source = source_path(name, ".", deployment=True)
    if source.is_symlink() or not (source / "__init__.py").is_file():
        raise ValueError(f"Missing package initializer for {name}")
    for child in sorted(source.iterdir()):
        if child.name not in reserved and child.name != "__pycache__":
            copy(root, f"{path}/{child.name}", child, origin=source)


def project_python(
    root: Path, name: str, deployment: set[str], prefix: str, *, source_path: Callable, copy: Callable,
) -> None:
    """Mount a flat Python source tree under a declared import prefix, preserving sibling resources."""
    if not prefix:
        for path in sorted(deployment):
            copy(root, path, source_path(name, path, deployment=True))
        return
    if not isinstance(prefix, str) or not all(part.isidentifier() for part in prefix.split("/")):
        raise ValueError(f"Invalid Python root for {name}")
    mounted = {path for path in deployment if Path(path).is_relative_to(prefix)}
    if not mounted:
        raise ValueError(f"Unused Python root for {name}: {prefix}")
    reserved = {Path(path).parts[0] for path in deployment - mounted}
    for path in sorted(deployment):
        if path not in mounted:
            copy(root, path, source_path(name, path, deployment=True))
            continue
        relative = Path(path).relative_to(prefix)
        if relative.parts:
            if relative.parts[0] in reserved:
                raise ValueError(f"Conflicting Python root for {name}: {path}")
            copy(root, path, source_path(name, str(relative), deployment=True))
            continue
        _copy_package_root(source_path, name, reserved, copy, root, path)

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
"""Read component manifests without importing or executing component code."""

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from hmc_sdk.contract._fields import fields, identifier, names, sequence, text, unique
from hmc_sdk.contract.program import ProgramSpec, parse_program

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


SDK_API_VERSION = "1"


@dataclass(frozen=True)
class Export:
    """One Python name owned by the component."""

    public_name: str
    module: str
    symbol: str
    scope: str = "public"


@dataclass(frozen=True)
class Sources:
    """Paths are relative to the component. Include and patch order matters."""

    host: tuple[str, ...]
    device: tuple[str, ...]
    python: tuple[str, ...]
    torch: tuple[str, ...]
    include_dirs: tuple[str, ...]
    patches: tuple[str, ...]
    headers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComponentSpec:
    """Validated snapshot with content hashes, independent of checkout location."""

    namespace: str
    name: str
    version: str
    sdk_api: str
    targets: tuple[str, ...]
    requires: tuple[str, ...]
    sources: Sources
    programs: tuple[ProgramSpec, ...]
    exports: tuple[Export, ...]
    runtime_files: tuple[str, ...]
    file_hashes: tuple[tuple[str, str], ...]
    build_inputs: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """Product-local component identity, independent of version."""
        return f"{self.namespace}.{self.name}"


def _export(data):
    fields(data, ("public_name", "module", "symbol"), ("scope",))
    scope = data.get("scope", "public")
    if scope not in ("public", "experimental"):
        raise ValueError(f"Unknown export scope: {scope!r}")
    return Export(identifier(data["public_name"], "public_name"),
                  identifier(data["module"], "module", dotted=True), identifier(data["symbol"], "symbol"), scope)


def _source_paths(data):
    fields(data, (), ("host", "device", "python", "torch", "include_dirs", "patches", "headers"))
    return Sources(names(data, "host"), names(data, "device"), names(data, "python"), names(data, "torch"),
                   names(data, "include_dirs"), names(data, "patches"), names(data, "headers"))


def _checked_path(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.as_posix() != name:
        raise ValueError(f"expected a relative component path: {name!r}")
    candidate = root / path
    if not candidate.resolve().is_relative_to(root):
        raise ValueError(f"escaped component path: {name}")
    return candidate


def _snapshot(root, sources, programs, runtime_files):
    """Capture all declared regular files once, including local headers."""
    files = set()
    for name in sources.include_dirs + sources.python:
        path = _checked_path(root, name)
        if path.is_dir():
            for child in path.rglob("*"):
                relative = child.relative_to(root)
                if "__pycache__" in relative.parts:
                    continue
                if child.is_symlink():
                    raise ValueError(f"symlink in source directory: {relative}")
                if child.is_file():
                    files.add(relative.as_posix())
        elif name in sources.include_dirs:
            raise ValueError(f"missing include directory: {name}")
        else:
            files.add(name)
    files.update(sources.host + sources.device + sources.torch + sources.patches + sources.headers + runtime_files)
    for program in programs:
        files.update(program.host_sources + program.device_sources)
    hashes = []
    for name in sorted(files):
        path = _checked_path(root, name)
        if not path.is_file():
            raise ValueError(f"missing component file: {name}")
        hashes.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
    return tuple(hashes)


def _component(root, data):
    """Bind the component declarations to the checked filesystem snapshot."""
    fields(data, ("namespace", "name", "version", "sdk_api", "targets", "sources", "programs"),
           ("requires", "exports", "runtime_files", "native"))
    if data["sdk_api"] != SDK_API_VERSION:
        raise ValueError(f"unsupported sdk_api: {data['sdk_api']!r}")
    targets = tuple(sorted(names(data, "targets")))
    programs = tuple(parse_program(item, targets) for item in sequence(data["programs"], "programs"))
    if not targets or not programs:
        raise ValueError("targets and programs must be nonempty")
    unique((item.entry for item in programs), "entry")
    exports = tuple(_export(item) for item in sequence(data.get("exports", []), "exports"))
    unique((item.public_name for item in exports), "export")
    sources = _source_paths(data["sources"])
    for program in programs:
        if not (sources.host or program.host_sources) or not (sources.device or program.device_sources):
            raise ValueError(f"{program.entry} requires host and device sources")
    runtime_files = tuple(sorted(names(data, "runtime_files")))
    return ComponentSpec(identifier(data["namespace"], "namespace", dotted=True), identifier(data["name"], "name"),
                         text(data["version"], "version"), data["sdk_api"], targets,
                         tuple(sorted(names(data, "requires"))), sources,
                         tuple(sorted(programs, key=lambda item: item.entry)),
                         tuple(sorted(exports, key=lambda item: item.public_name)), runtime_files,
                         _snapshot(root, sources, programs, runtime_files))


def load_component(root: str | Path) -> ComponentSpec:
    """Read component.toml and validate its complete local source snapshot."""
    directory = Path(root).resolve()
    manifest = _checked_path(directory, "component.toml")
    try:
        with manifest.open("rb") as stream:
            return _component(directory, tomllib.load(stream))
    except ValueError as error:
        raise ValueError(f"{manifest}: {error}") from error


def read_manifest(path: Path) -> dict:
    """Read a TOML declaration without importing any operator code."""
    with path.open("rb") as stream:
        return tomllib.load(stream)

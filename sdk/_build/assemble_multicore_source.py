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
"""Materialize only the selected providers and run component-owned source assembly."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

if __package__:
    from . import prepare_dependencies as deps
    from .products import Product
else:
    import prepare_dependencies as deps
    from products import Product


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATALOG = json.loads((_REPO_ROOT / "sdk/third_party/manifests/providers.json").read_text(encoding="utf-8"))


def provider_pins(names: Iterable[str]) -> dict:
    """Resolve exact revisions and patch subsets without fetching sibling providers."""
    locks = deps.load_dependency_locks()
    pins = {}
    pending = set(names)
    while pending:
        name = min(pending)
        pending.remove(name)
        if name not in _CATALOG:
            raise ValueError(f"Unknown native provider: {name}")
        entry = _CATALOG[name]
        key, _, revision = entry["lock"].partition(".")
        pin = deps.dependency_revisions(locks[key])[revision or "default"]
        if "patches" in entry:
            prefixes = tuple(entry["patches"])
            patches = [p for p in pin.get("patches", ()) if Path(p["path"]).name.startswith(prefixes)]
            pin = {**pin, "patches": patches}
        pins[name] = {**pin, "spec": entry}
        pending.update(set(entry.get("overlay", ())) - pins.keys())
    return pins


def prepare_sources(pins: dict, cache: Path) -> None:
    """Fetch once, before parallel target builds. Communication has a separate SDK handoff."""
    for pin in pins.values():
        if pin["spec"]["paths"]:
            deps.prepare_revision(pin, cache / pin["spec"]["lock"].split(".")[0] / "src")


def materialize(name: str, pins: dict, cache: Path, output: Path, arch: str) -> None:
    """Stage a verified provider under its stable include path."""
    pin = pins[name]
    spec = pin["spec"]
    if not spec["paths"]:
        shutil.copytree(_REPO_ROOT / "sdk/include/hmc_sdk/comm", output / name)
        return
    source = cache / spec["lock"].split(".")[0] / "src"
    deps.verify_git_dependency(pin, source, dependency_name=spec["lock"])
    target = output / "providers" / name
    _export_git_tree(source, target, pin["commit"], tuple(spec["paths"]))
    for overlay in spec.get("overlay", ()):
        for path in pins[overlay]["spec"]["paths"]:
            shutil.copytree(output / "providers" / overlay / path, target / path)
    _apply_locked_adapters(target, pin, architecture=arch)


def assemble(directory: Path, work: Path, arch: str, cache: Path) -> Path:
    """Isolate each target, including provider patches, from the component source tree."""
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    target = next(item for item in plan["targets"] if item["target"] == arch)
    pins = provider_pins(p["name"] for p in target["providers"])
    _validate_new_work_dir(work, (directory / "component", cache))
    source = work / "source"
    source.mkdir()
    for item in target["providers"]:
        materialize(item["name"], pins, cache, source, arch)
    for pin in pins.values():
        _require_files(source, pin["spec"].get("required_files", ()))
    for component in plan["components"]:
        _native_unit(source, component, arch, directory, pins)
    return source


def _require_files(root, files):
    missing = [path for path in files if not _child(root, path).is_file()]
    if missing:
        raise ValueError(f"Incomplete operator source closure: {missing}")


def _native_unit(source, component, arch, directory, pins):
    """Host and Device consume the same isolated projection, including provider mounts."""
    name = component["name"]
    inputs = directory / "owners" / name
    unit = source / "units" / name
    runtime = set(component["runtime_files"])
    for key, _ in component["file_hashes"]:
        if key not in runtime and key.startswith("ops/"):
            _install_asset(inputs / key, unit / Path(key).relative_to("ops"))
    for program in component["programs"]:
        if program["tasks"]:
            entry, = program["device_sources"]
            header = Path(entry).with_name(program["host_entry"] + "_dispatch.h")
            _install_asset(inputs / header, unit / header.relative_to("ops"))
    owner = Product((name,))
    recipe = owner.recipes[name]
    _localize_wire(unit / "hmc_sdk/runtime", recipe, inputs)
    mount_assets(unit, arch, pins, owner, providers=source)
    _require_files(unit, recipe.get("required_sources", ()))
    if "shmem" in owner.requirements((arch,)):
        _install_asset(source / "shmem", unit / "hmc_sdk/comm")


def _localize_wire(runtime, recipe, inputs):
    """Only the Host registry merges legacy constants from multiple components."""
    wire = recipe.get("extensions", {}).get("wire")
    parse = runpy.run_path(str(_REPO_ROOT / "sdk/runtime/python/_wire.py"))["records"]
    records = parse([inputs / wire] if wire else [])
    # Only the SDK-owned header in the selected unit can supply these enum values.
    # Searching for an optional header would let unrelated include roots inject IDs.
    header = runtime / "task_ids.h"
    text = header.read_text(encoding="utf-8")
    for kind in ("TASK", "DYNAMIC"):
        marker = f"  // HMC_LOCAL_{kind}_IDS"
        if text.count(marker) != 1:
            raise ValueError(f"Missing or repeated registration marker: {kind}")
        values = "\n".join(f"  {key} = {value}," for key, value in records[kind].items())
        text = text.replace(marker, values)
    header.write_text(text, encoding="utf-8")


def _asset(pins, key):
    """Resolve a named exported resource without publishing its upstream layout."""
    name, _, symbol = key.partition(".")
    try:
        pin = pins[name]
        return name, pin, pin["spec"]["exports"][symbol]
    except KeyError as exc:
        raise ValueError(f"Unavailable provider asset: {key}") from exc


def _child(root, relative):
    """Keep a mount inside the selected build or component directory."""
    path = root / relative
    if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts or path == root:
        raise ValueError(f"Invalid mount: {relative}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Mount outside component: {relative}")
    return path


def _local_asset(source, owner, relative, mounted, workspace):
    """Copy only files projected by this owner, plus its earlier provider mounts."""
    origin = _child(source, relative)
    native = _REPO_ROOT / "operators" / owner / "native"
    target = _child(workspace, relative)
    local = _child(native, relative)
    for path in local.rglob("*") if local.is_dir() else [local]:
        key = path.relative_to(native)
        projected = source / key
        if not path.is_file() or not projected.is_file():
            continue
        output = workspace / key
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(projected, output)
    for path in mounted:
        if path.is_relative_to(origin):
            _install_asset(path, workspace / path.relative_to(source))
    if not target.exists():
        raise ValueError(f"Missing local asset for {owner}: {relative}")
    return target


def _install_asset(origin, destination):
    if destination.exists() or destination.is_relative_to(origin):
        raise ValueError(f"Conflicting asset destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if origin.is_dir():
        shutil.copytree(origin, destination)
    else:
        shutil.copy2(origin, destination)


def _mount_asset(source, name, mount, pins, arch, mounted, providers):
    """Apply a single declared asset and its optional patch to private copies."""
    key = mount["asset"]
    with tempfile.TemporaryDirectory() as workspace:
        if key == "runtime":
            origin = source / "hmc_sdk/runtime"
        elif key.startswith("local:"):
            origin = _local_asset(source, name, key[6:], mounted, Path(workspace))
        else:
            provider, _, relative = _asset(pins, key)
            origin = providers / "providers" / provider / relative
        for path in mount["into"]:
            destination = _child(source, path)
            _install_asset(origin, destination)
            mounted.append(destination)
            if "patch" in mount and arch in mount.get("patch_targets", [arch]):
                patch = _child(_REPO_ROOT / "operators" / name, mount["patch"])
                if _sha256(patch) != mount["sha256"]:
                    raise ValueError(f"Component patch hash mismatch: {patch}")
                _run_git_apply(destination, patch, check_only=True)
                _run_git_apply(destination, patch, check_only=False)


def mount_assets(source: Path, arch: str, pins: dict, product: Product, *, providers: Path | None = None) -> None:
    """Each component sees its own local inputs and its own ordered mounts."""
    for name, recipe in product.recipes.items():
        mounted = []
        for mount in recipe.get("mounts", ()):
            if arch in mount.get("targets", [arch]):
                _mount_asset(source, name, mount, pins, arch, mounted, providers or source)


def export_headers(pins: dict, cache: Path, asset: str, target: Path, *, arch: str) -> None:
    """Export the same locked provider result on builds and vendor cache hits."""
    name, _, path = _asset(pins, asset)
    with tempfile.TemporaryDirectory() as directory:
        tree = Path(directory)
        prepared = set()

        def _prepare(provider):
            if provider not in prepared:
                for dependency in pins[provider]["spec"].get("overlay", ()):
                    _prepare(dependency)
                materialize(provider, pins, cache, tree, arch)
                prepared.add(provider)

        _prepare(name)
        _install_asset(tree / "providers" / name / path, target)


def main() -> int:
    """Prepare shared dependencies once or assemble a private target tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    directory = Path(os.environ["HP_COMPONENT_SOURCE"]).parent
    cache = _REPO_ROOT / "build/native/deps"
    if args.prepare:
        plan = json.loads((directory / "plan.json").read_text())
        prepare_sources(provider_pins(p["name"] for t in plan["targets"] for p in t["providers"]), cache)
    else:
        assemble(directory, args.work_dir.resolve(), args.architecture, cache)
    return 0


def _validate_new_work_dir(work_dir: Path, inputs: tuple[Path, ...]) -> None:
    """Reject broad, existing, or source-overlapping output paths."""
    protected = {Path("/").resolve(), _REPO_ROOT.resolve(), _REPO_ROOT.parent.resolve(), *inputs}
    if work_dir in protected or any(work_dir == path.parent for path in inputs):
        raise ValueError(f"Refusing unsafe multicore work directory: {work_dir}")
    if work_dir.exists():
        raise ValueError(f"Multicore work directory must not already exist: {work_dir}")
    work_dir.mkdir(parents=True)


def _export_git_tree(
    source_root: Path,
    destination_root: Path,
    commit: str,
    relative_paths: tuple[str, ...],
) -> None:
    """Export selected committed files from one verified dependency revision."""
    if destination_root.exists():
        raise ValueError(f"Git export destination already exists: {destination_root}")
    destination_root.mkdir(parents=True)
    command = ["git", "archive", "--format=tar", commit, *relative_paths]
    with tempfile.TemporaryFile() as archive_file:
        result = subprocess.run(
            command,
            cwd=source_root,
            check=False,
            stdout=archive_file,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise ValueError(
                f"Failed to export locked dependency {source_root} at {commit}: {result.stderr.strip()}"
            )
        archive_file.seek(0)
        with tarfile.open(fileobj=archive_file, mode="r:") as source:
            _validate_tar_members(source.getmembers())
            source.extractall(destination_root)


def _apply_locked_adapters(
    source_root: Path, dependency_lock: dict[str, Any], *, architecture: str | None = None,
) -> None:
    """Verify and apply fusion adapters only to the isolated source copy."""
    for adapter in dependency_lock.get("patches", []):
        if adapter.get("architectures") and architecture not in adapter["architectures"]:
            continue
        adapter_path = (_REPO_ROOT / adapter["path"]).resolve()
        actual_hash = _sha256(adapter_path)
        if actual_hash != adapter["sha256"]:
            raise ValueError(
                f"Adapter hash mismatch for {adapter_path}: expected={adapter['sha256']}, actual={actual_hash}"
            )
        allow_zero_context = adapter.get("allow_zero_context", False)
        _run_git_apply(source_root, adapter_path, check_only=True, allow_zero_context=allow_zero_context)
        _run_git_apply(source_root, adapter_path, check_only=False, allow_zero_context=allow_zero_context)
        _run_git_apply(
            source_root,
            adapter_path,
            check_only=True,
            reverse=True,
            allow_zero_context=allow_zero_context,
        )


def _run_git_apply(
    source_root: Path,
    adapter_path: Path,
    check_only: bool,
    reverse: bool = False,
    allow_zero_context: bool = False,
) -> None:
    """Run Git's patch parser against one isolated source copy."""
    command = ["git", "apply", "--ignore-space-change"]
    if allow_zero_context:
        command.append("--unidiff-zero")
    if reverse:
        command.append("--reverse")
    if check_only:
        command.append("--check")
    command.append(str(adapter_path))
    environment = os.environ.copy()
    environment["GIT_CEILING_DIRECTORIES"] = str(source_root.parent)
    result = subprocess.run(
        command,
        cwd=source_root,
        env=environment,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        phase = "reverse check" if reverse else "check" if check_only else "apply"
        raise ValueError(f"Adapter {phase} failed for {adapter_path}: {result.stdout.strip()}")


def _validate_archive_names(names: Any) -> None:
    """Reject absolute or parent-traversing archive members."""
    for name in names:
        member = Path(name)
        if member.is_absolute() or ".." in member.parts:
            raise ValueError(f"Unsafe path in Git archive: {name}")


def _validate_tar_members(members: list[tarfile.TarInfo]) -> None:
    """Allow only safe regular files and directories before archive extraction."""
    _validate_archive_names(member.name for member in members)
    for member in members:
        if member.issym() or member.islnk():
            raise ValueError(
                f"Archive links are not allowed in native build inputs: {member.name} -> {member.linkname}"
            )
        if not member.isfile() and not member.isdir():
            raise ValueError(
                f"Archive special files are not allowed in native build inputs: {member.name}"
            )


def _sha256(path: Path) -> str:
    """Return the SHA256 digest for one fusion adapter."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        sys.stderr.write(f"[HP-MULTICORE-SOURCE-ERROR] {error}\n")
        raise SystemExit(1) from error

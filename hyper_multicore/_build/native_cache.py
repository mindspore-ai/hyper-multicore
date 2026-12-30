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
"""Opt-in, per-user snapshots of fully validated local-framework native payloads."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from . import artifacts, vendor_cache
from .artifacts import _shmem_cpp_test_sources
from .build_publication import publish_payload
from .build_utils import atomic_json
from .command_runner import message


_PACKAGE_FIELDS = ("build_commit", "source_sha256", "build_fingerprint")
_ENVIRONMENT = (*vendor_cache.ENVIRONMENT, "HYPER_MULTICORE_FRAMEWORK_CXX",
                "LD_PRELOAD", "ASCEND_TOOLKIT_HOME", "CMAKE_CXX_FLAGS", "ASCEND_CUSTOM_OPP_PATH")


def _runtime_file(path: Path) -> bool:
    if path.parts[0] != "hyper_multicore" or path.suffix not in (".py", ".yaml", ".yml"):
        return False
    return path.parts[1] in {"modules", "scheduler", "tasks", "diagnostics", "torch"} and path.name != "build.py"


def native_sources(root: Path) -> dict:
    """Keep input paths relative. Python modules and presets are packaged fresh on every hit."""
    files = {}
    for name in ("hyper_multicore", "scripts"):
        for file in vendor_cache.source_files(root / name):
            path = file.relative_to(root)
            if "__pycache__" in path.parts:
                continue
            if _runtime_file(path):
                continue
            files[str(path)] = vendor_cache.sha256(file)
    for file in _shmem_cpp_test_sources(root):
        files[str(file.relative_to(root))] = vendor_cache.sha256(file)
    files["build.sh"] = vendor_cache.sha256(root / "build.sh")
    return files


def cache_key(root: Path, identity: dict, profile: str) -> str | None:
    """Match native sources, locked dependencies, compilers, CANN and the active framework ABI."""
    env = {name: os.environ.get(name, "") for name in _ENVIRONMENT}
    try:
        vendor_cache.check_toolchain(env)
        files = native_sources(root)
    except ValueError as error:
        message(f"Native snapshot unavailable: {error}", "WARN")
        return None
    tools = vendor_cache.tool_inputs(env)
    if env["HYPER_MULTICORE_FRAMEWORK_CXX"]:
        tools["adapter"] = vendor_cache.tool_inputs(dict(env, CXX=env["HYPER_MULTICORE_FRAMEWORK_CXX"]))
    inputs = {
        "schema": 1, "operator_profile": profile, "files": files,
        "framework": {k: v for k, v in identity.items() if k not in _PACKAGE_FIELDS},
        "python": [str(Path(sys.executable).resolve()), sys.version],
        "tools": tools, "environment": env,
    }
    return vendor_cache.fingerprint(inputs)


def private_directory(path: Path) -> Path:
    """Only the requesting user may write or consume executable cache data."""
    if not path.is_absolute() or ".." in path.parts or path.resolve() != path:
        raise ValueError("--native-cache requires an absolute directory without symlinks or '..'")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = path.stat()
    if status.st_uid != os.getuid() or status.st_mode & 0o077:
        raise ValueError("--native-cache requires a private directory owned by the current user (0700)")
    return path


def restore(slot: Path, payload: Path, identity: dict, profile: str) -> dict | None:
    """Copy into private staging, verify all files, and preserve native compilation provenance."""
    if not slot.exists():
        return None
    src = slot / "payload"
    try:
        if slot.is_symlink() or (slot / "record.json").is_symlink():
            raise ValueError("redirected cache entry")
        record = json.loads((slot / "record.json").read_text(encoding="utf-8"))
        if record["key"] != slot.name or record["files"] != vendor_cache.tree_files(src):
            raise ValueError("native snapshot membership or digest mismatch")
        with tempfile.TemporaryDirectory(dir=payload.parent) as work:
            candidate = Path(work) / "payload"
            shutil.copytree(src, candidate, symlinks=True)
            if record["files"] != vendor_cache.tree_files(candidate):
                raise ValueError("native snapshot changed during copy")
            info = json.loads((candidate / "build_info.json").read_text(encoding="utf-8"))
            packaging = (*_PACKAGE_FIELDS, "schema_version", "artifact_version")
            if info["operator_profile"] != profile or info["build_mode"] != "current" or any(
                    info.get(k) != v for k, v in identity.items() if k not in packaging):
                raise ValueError("native snapshot does not match requested target")
            artifacts.validate_payload(candidate, info)
            info["native_cache"] = {"key": slot.name, "origin": {k: info[k] for k in _PACKAGE_FIELDS}}
            info.update({k: identity[k] for k in _PACKAGE_FIELDS})
            atomic_json(candidate / "build_info.json", info)
            candidate.rename(payload)
        return info
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError) as error:
        message(f"Rejected native snapshot: {error}. Rebuilding.", "WARN")
        return None


def publish(slot: Path, payload: Path) -> None:
    """Publish by atomic exchange so concurrent builds never merge files."""
    with tempfile.TemporaryDirectory(dir=slot.parent) as work:
        staged = Path(work) / "entry"
        shutil.copytree(payload, staged / "payload", symlinks=True)
        files = vendor_cache.tree_files(staged / "payload")
        if files != vendor_cache.tree_files(payload):
            raise ValueError("Native payload changed during publication")
        atomic_json(staged / "record.json", {"key": slot.name, "files": files})
        if slot.exists():
            _check_slot(slot)
        publish_payload(staged, slot)


def _check_slot(slot: Path) -> None:
    """Never replace an unrelated directory, even when the caller asked for a clean build."""
    record = slot / "record.json"
    if slot.is_symlink() or record.is_symlink() or {p.name for p in slot.iterdir()} != {"payload", "record.json"}:
        raise ValueError(f"Refusing to replace unrelated native cache contents: {slot}")
    saved = json.loads(record.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("key") != slot.name or not isinstance(saved.get("files"), dict):
        raise ValueError(f"Missing native snapshot identity: {slot}")
    if set(vendor_cache.tree_files(slot / "payload")).difference(saved["files"]):
        raise ValueError(f"Native snapshot contains unknown files: {slot}")

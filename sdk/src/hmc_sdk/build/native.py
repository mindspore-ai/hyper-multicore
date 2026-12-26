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
"""Build trusted, standalone CANN/Torch projects from the installed SDK."""

from argparse import Namespace
from collections.abc import Iterable
from pathlib import Path
import os
import runpy
import shutil
import stat
import subprocess
import sys

from hmc_sdk.contract.component import read_manifest


def _roots():
    """Locate either a wheel installation or an unpacked SDK source tree."""
    core = Path(__file__).resolve().parents[1]
    assets = core.parent / "hmc_sdk_native"
    if not assets.is_dir():
        assets = core.parents[1]
        if not (assets / "_build/build_native.py").is_file() or core != assets / "src/hmc_sdk":
            raise FileNotFoundError("Native toolchain missing from SDK installation")
    return core, assets


def _editable_copy(source, destination):
    """Only change permissions on new private copies, including templates from read-only wheels."""
    shutil.copytree(source, destination, ignore=_ignore)
    _make_editable(destination)


def _make_editable(destination):
    """Keep read-only input permissions out of build and cleanup workspaces."""
    for path in (destination, *destination.rglob("*")):
        mode = path.stat().st_mode
        if not mode & stat.S_IWUSR:
            path.chmod(mode | stat.S_IWUSR)


def initialize(destination: Path, *, shmem: bool = False) -> None:
    """Copy a complete editable project without downloading or importing a framework."""
    _, assets = _roots()
    _editable_copy(assets / "templates/vector_double", destination)
    if shmem:
        file = destination / "component.toml"
        text = file.read_text(encoding="utf-8")
        file.write_text(text.replace("requires = []", 'requires = ["shmem"]'), encoding="utf-8")


def _components(projects):
    """Validate short names and project roots before creating the work tree."""
    components = {}
    for path in projects:
        project = path.resolve(strict=True)
        manifest = read_manifest(project / "component.toml")
        name = manifest["name"]
        if not name.isidentifier() or not name.isascii() or name in components:
            raise ValueError(f"Invalid or duplicate component name: {name}")
        if ("native" in manifest) == (project / "product.toml").is_file():
            raise ValueError(f"Declare exactly one of [native] and product.toml in {project}")
        components[name] = project
    if not components:
        raise ValueError("At least one component is required")
    return components


def _ignore(folder, entries):
    ignored = {".git", "__pycache__", ".pytest_cache", "dist", ".venv"}
    for name in set(entries) - ignored:
        path = Path(folder) / name
        if path.is_symlink():
            raise ValueError(f"Symlink in SDK input: {path}")
    return ignored | ({"templates", "examples", "tests"} if Path(folder).name == "hmc_sdk_native" else set())


def stage(projects: Iterable[Path], workdir: Path) -> list[str]:
    """Make one private, self-contained build tree. Never overwrite the caller's files."""
    core, assets = _roots()
    projects = _components(projects)
    root = workdir.resolve()
    if any(root.is_relative_to(source) for source in (*projects.values(), core, assets)):
        raise ValueError("Work directory must be outside the SDK and input components")
    root.mkdir(parents=True, exist_ok=False)
    sdk = root / "sdk"
    if assets == core.parents[1]:
        # Source and wheel use exactly the same asset inventory.
        runpy.run_path(str(assets / "_assets.py"))["copy_assets"](assets, sdk)
        _make_editable(sdk)
    else:
        _editable_copy(assets, sdk)
    _editable_copy(core, sdk / "src/hmc_sdk")
    for name, path in projects.items():
        _editable_copy(path, root / "operators" / name)
    for name in ("LICENSE", "Third_Party_Open_Source_Software_Notice", "README.md"):
        shutil.copyfile(sdk / name, root / name)
    shutil.copyfile(sdk / "tools/requirements.txt", root / "requirements.txt")
    for name in ("setup.py", "build.sh", "MANIFEST.in"):
        shutil.copyfile(sdk / "tools" / name, root / name)
    return sorted(projects)


def build_native(args: Namespace) -> None:
    """Use the repository's planner, dependency locks, compilers and wheel checks."""
    root = args.workdir.resolve()
    names = stage(args.component, root)
    if args.deps:
        deps = args.deps.resolve(strict=True)
        if root.is_relative_to(deps) or deps.is_relative_to(root):
            raise ValueError("Dependency cache and work directory must be separate")
        shutil.copytree(deps, root / "build/native/deps", symlinks=True)
    command = [sys.executable, str(root / "sdk/_build/build_native.py"), "--ops", ",".join(names),
               "--soc-list", args.soc_list, "--tests", "off"]
    if args.jobs is not None:
        command.extend(["--jobs", str(args.jobs)])
    if args.all:
        command.append("--all")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("HP_BUILD_PRODUCT_FILE", None)
    env.pop("HP_BUILD_RELEASE_FILE", None)
    env["HP_BUILD_FRAMEWORK_LOCK"] = str(root / "sdk/tools/frameworks.lock.json")
    subprocess.run(command, cwd=root, env=env, check=True)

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
"""Source SDK v1 entry points for a product integrator, never for component hooks."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

__all__ = ["prepare_python", "check_sources", "validate_runtime", "distribution", "release_inputs", "inspect_release"]
_SDK = Path(__file__).resolve().parent
_ROOT = _SDK.parent


def _load(name):
    """Keep compiler imports private and out of the caller's module search path."""
    key = "_hyper_multicore_bootstrap"
    path = _SDK / "_build" / (key + ".py")
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    if Path(sys.modules[key].__file__).resolve() != path:
        raise RuntimeError("Cannot mix different source SDK installations")
    return sys.modules[key].load_module(name)


@contextmanager
def _catalog(path):
    """Scope product selection to this invocation."""
    previous = os.environ.get("HP_BUILD_PRODUCT_FILE")
    os.environ["HP_BUILD_PRODUCT_FILE"] = str(path.resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HP_BUILD_PRODUCT_FILE", None)
        else:
            os.environ["HP_BUILD_PRODUCT_FILE"] = previous


def prepare_python(target: Path, catalog: Path, *, ops: str | None = None, link: bool = False) -> None:
    """Assemble an empty development tree with the same resolver as native builds."""
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError("Choose an empty directory")
    controller = _load("build_controller")
    selected = _load("selected")
    with _catalog(catalog), tempfile.TemporaryDirectory() as temp:
        args = controller.parse_arguments(["--ops", ops] if ops is not None else [])
        args.link_sources = link
        work = Path(temp)
        run = controller.BuildContext(_ROOT, work)
        plan, _ = selected.prepare_plan(args, run, work, [], dict(os.environ))
        selected.stage_python(plan, work, target / "hyper_multicore", link_sources=link)


def _projects(components, failures):
    """Apply the same boundary as the standalone compiler, including component-owned patches."""
    sdk = _SDK
    sys.path[:0] = [str(sdk), str(sdk / "src")]
    try:
        planner = runpy.run_path(str(sdk / "plan.py"))
    finally:
        del sys.path[:2]
    patches = 0
    for name in components:
        path = _ROOT / "operators" / name / "component.toml"
        declaration = planner["_declaration"](name)
        recipe = planner["_product"](name)
        try:
            with tempfile.TemporaryDirectory() as work:
                planner["_project"](Path(work), [name], declaration["targets"])
        except ValueError as error:
            failures.append(str(error))
        for mount in recipe.get("mounts", ()):
            if "patch" in mount:
                patches += 1
                patch = path.parent / mount["patch"]
                if not patch.is_file() or hashlib.sha256(patch.read_bytes()).hexdigest() != mount["sha256"]:
                    failures.append(f"Component patch missing or changed: {patch}")
    return patches


def _patches(failures):
    """Verify every locked dependency patch and return the number checked."""
    dependency_helpers = _load("prepare_dependencies")
    dependencies = dependency_helpers.load_dependency_locks()
    patches = 0
    for dependency in dependencies.values():
        for revision in dependency_helpers.dependency_revisions(dependency).values():
            for patch in revision.get("patches", []):
                patches += 1
                path = _ROOT / patch["path"]
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != patch["sha256"]:
                    failures.append(f"Locked patch missing or changed: {path}")
    return patches


def check_sources(components: list[str]) -> int:
    """Resolve each component independently and verify all locked patches."""
    failures = []
    for name in components:
        if not name.isascii() or not name.isidentifier():
            raise ValueError(f"Invalid component name: {name}")
    count = _patches(failures) + _projects(components, failures)
    if failures:
        raise ValueError("\n".join(failures))
    return count


def _inventory(root: Path) -> dict[str, Path]:
    """Reject redirected runtime files before creating an archive."""
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Redirected runtime entry: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = path
    return files


def validate_runtime(root: Path, catalog: Path) -> dict[str, tuple[Path, str]]:
    """Validate a stage and return relative names, plain files and their expected hashes for streaming."""
    info_file = root / "build_info.json"
    if root.is_symlink() or info_file.is_symlink():
        raise ValueError("Use an independent output and a real runtime directory")
    identity = info_file.read_bytes()
    info = json.loads(identity)
    if not info.get("complete_package") or not info.get("payload_sha256"):
        raise ValueError("A complete assembled native package is required")
    expected = {**info["payload_sha256"], "build_info.json": hashlib.sha256(identity).hexdigest()}
    files = _inventory(root)
    if files.keys() != expected.keys():
        raise ValueError(f"Unexpected runtime file set: {sorted(files.keys() ^ expected.keys())}")
    _validate_metadata(files, expected, info, catalog)
    return {name: (path, expected[name]) for name, path in files.items()}


def _validate_metadata(files, expected, info, catalog):
    """Check deployment identity against both the adapter and the trusted product declaration."""
    # The full adapter format has no component list. Its inventory is owned
    # by the release catalog, while external selections bind their own list.
    adapter_path = "adapters/manifest.json"
    if adapter_path not in files:
        raise ValueError("Missing adapter manifest for deployment identity")
    data = files[adapter_path].read_bytes()
    if hashlib.sha256(data).hexdigest() != expected[adapter_path]:
        raise ValueError("Changed adapter manifest for deployment identity")
    adapter = json.loads(data)
    if adapter.get("schema_version") == 2 and "components" not in adapter and "components" not in info:
        with catalog.open("rb") as stream:
            components = tomllib.load(stream)["components"]
    elif adapter.get("schema_version") == 3 and adapter.get("components") == info.get("components"):
        components = adapter.get("components")
    else:
        raise ValueError("Inconsistent adapter and deployment identity")
    version = json.loads((_SDK / "docs/api.json").read_bytes())["version"]
    product = {"components": components, "sdk_api": str(version)}
    if "product" in adapter and adapter["product"] != product:
        raise ValueError("Adapter identity differs from the deployment contract")
    _load("native_manifest").validate_deployment_metadata(info, expected=product)


def release_inputs(root: Path, commit: str, matrix_path: str) -> tuple[dict, list[tuple[str, str]]]:
    """Read the selected sources as data, using the trusted build helpers from master."""
    catalog = _load("products").select(None)
    guard = _load("build_publication").SourceGuard(root, catalog.components)
    identity, _ = guard.frozen
    if identity["build_commit"] != commit:
        raise ValueError("The selected checkout does not match the resolved commit")
    matrix = (root / matrix_path).read_bytes()
    if matrix != (root / "sdk/tools/frameworks.lock.json").read_bytes():
        raise ValueError("SDK framework snapshot differs from the release matrix")
    lock = json.loads(matrix)
    dependencies = (root / "sdk/third_party/manifests/dependencies.lock.json").read_bytes()
    guard.check_source()
    expected = {
        **identity,
        "framework_lock_sha256": hashlib.sha256(matrix).hexdigest(),
        "dependency_lock_sha256": hashlib.sha256(dependencies).hexdigest(),
        "reference_cann": lock["reference_cann"],
    }
    targets = sorted((t["torch_version"], t["pta_build_version"]) for t in lock["targets"])
    return expected, targets


def inspect_release(wheel: Path) -> tuple[dict, bool]:
    """Return the verified build metadata and whether its platform tag is publishable."""
    api = _load("pypi_wheel")
    tag, build = api.inspect_wheel(wheel)
    return build, tag.platform == f"{api.PLATFORM}_{build['host_arch']}"


def distribution() -> None:
    """Invoke the SDK's source and binary distribution backend."""
    runpy.run_path(str(_SDK / "_build/distribution.py"), run_name="__main__")


def _main() -> None:
    actions = {"build": "build_controller", "dependencies": "prepare_dependencies"}
    if len(sys.argv) < 2 or sys.argv[1] not in actions:
        raise SystemExit("usage: python sdk/product.py {build,dependencies} [options]")
    action = sys.argv.pop(1)
    raise SystemExit(_load(actions[action]).main())


if __name__ == "__main__":
    _main()

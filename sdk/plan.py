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
"""Compose repository products without importing the training package."""

import hashlib
import json
import keyword
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from runtime.python._wire import records
from _build.boundary import dispatcher_schemas, validate_project
from _build.products import bind_runtime, recipe as _product, requirements
from _build.soc_selection import ARCHITECTURES
from hmc_sdk.build.dispatch import native_dispatch_header
from hmc_sdk.packaging import write_exports
from hmc_sdk.packaging.projection import capture_sources, copy_input, project_python
from hmc_sdk import FrameworkVariant, Provider, load_component, resolve

HERE = Path(__file__).resolve().parent
OPERATORS = HERE.parent / "operators"
SDK = HERE / "src/hmc_sdk"
PYTHON = HERE / "runtime/python"


def _declaration(name):
    with (OPERATORS / name / "component.toml").open("rb") as stream:
        return tomllib.load(stream)


def _source(name, path, *, deployment):
    """Resolve the declaration's role before interpreting its logical path."""
    relative = Path(path)
    component = OPERATORS / name
    if deployment:
        base = component / "python"
    elif relative.parts[:1] == ("ops",):
        base = component / "native"
        relative = relative.relative_to("ops")
    elif relative.parts[:2] == ("torch", "csrc"):
        base = component
    else:
        raise ValueError(f"Invalid native input: {name}/{path}")
    local = base / relative
    if (".." in relative.parts or relative.is_absolute() or not local.is_relative_to(base)
            or not local.resolve().is_relative_to(base.resolve()) or not local.exists()):
        raise ValueError(f"Unknown local component input: {name}/{path}")
    return local


_copy = partial(copy_input, origin=HERE.parent)


def _project_tasks(root):
    """Merge common task writers with local lowering implementations."""
    _copy(root, "tasks", PYTHON / "tasks")
    for path in (SDK / "providers/compute").glob("*.py"):
        if path.name != "__init__.py":
            _copy(root, "tasks/" + path.name, path)


_NATIVE_MODULES = ("__init__.py", "__init__.pyi", "_exports.py", "_core_spec.py", "_loader.py",
                   "_native_manifest.py", "_wire.py",
                   "diagnostics", "scheduler", "torch/__init__.py", "torch/_registration.py",
                   "torch/ops.py", "torch/_checks.py")
_FEATURES = {
    "parameter_precision": ("modules/__init__.py", "modules/_precision.py"),
    "module": ("modules/__init__.py", "modules/module.py", "_automatic.py", "_collective.py"),
    "typed_tiling": ("tasks",),
}


def _modules(product):
    yield from _NATIVE_MODULES
    for capability in product.get("capabilities", ()):
        if capability not in _FEATURES:
            raise ValueError(f"Unknown runtime capability: {capability}")
        yield from _FEATURES[capability]


def _sdk_inputs(root, product):
    """Supply public capabilities centrally. No fallback from local paths into SDK sources."""
    for path in _modules(product):
        if path == "tasks":
            _project_tasks(root)
        elif path not in {"__init__.py", "__init__.pyi", "_exports.py", "torch/ops.py", "torch/_checks.py"}:
            _copy(root, path, PYTHON / path)
    _copy(root, "torch/hmc_sdk/torch", HERE / "include/hmc_sdk/torch")
    _copy(root, "ops/hmc_sdk/runtime", HERE / "include/hmc_sdk/runtime")
    _copy(root, "ops/hmc_sdk/local_tiles.h", HERE / "include/hmc_sdk/local_tiles.h")
    _copy(root, "scheduler/_core", SDK / "core")


def _inputs(work, name, manifest, product):
    """Freeze the component's own declaration before composing shared runtime files."""
    root = work / "owners" / name
    sources = manifest["sources"]
    deployment = set(sources.get("python", ())) | set(manifest.get("runtime_files", ()))
    native = {path for field, paths in sources.items() if field != "python" for path in paths}
    for program in manifest["programs"]:
        native.update(program.get("host_sources", ()))
        native.update(program.get("device_sources", ()))
    for path in sorted(native):
        _copy(root, path, _source(name, path, deployment=False))
    for path in sorted(deployment):
        if any(Path(path).is_relative_to(key) or Path(key).is_relative_to(path) for key in native):
            raise ValueError(f"Overlapping native and deployment inputs: {name}/{path}")
    project_python(root, name, deployment, product.get("python_root"), source_path=_source, copy=_copy)
    _copy(root, "component.toml", OPERATORS / name / "component.toml")
    component = load_component(root)
    if component.name != name:
        raise ValueError(f"Component name mismatch: {component.name} vs {name}")
    return replace(component, runtime_files=tuple(sorted(_deployment_files(component))))


def _reserved_python():
    """Reserve SDK import names even when their feature is absent from this composition."""
    files = set(_NATIVE_MODULES).union(*_FEATURES.values())
    files.update({"runtime.py", "shmem"})
    for directory in (PYTHON / "tasks", SDK / "providers/compute"):
        files.update("tasks/" + path.name for path in directory.glob("*.py"))
    return {Path(name).with_suffix("") for name in files if not name.endswith("__init__.py") and name != "tasks"}


def _claim_python(packages, component):
    """A package and a file with the same import name occupy the same slot."""
    reserved = _reserved_python()
    for key in component.runtime_files:
        path = Path(key)
        if path.suffix.lower() in {".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib"}:
            raise ValueError(f"Executable runtime resource: {key}")
        if path.suffix != ".py":
            continue
        module = path.parent if path.name == "__init__.py" else path.with_suffix("")
        if (module.as_posix() in {".", "torch", "modules", "tasks"} or key in {"ops.py", "experimental.py",
                "experimental/__init__.py", "experimental/_exports.py"}
                or reserved.intersection((module, *module.parents))):
            raise ValueError(f"Reserved runtime path: {key}")
        if module in packages:
            raise ValueError(f"Duplicate Python module: {module}")
        packages[module] = (component.name, path.name == "__init__.py")
    for module, (owner, _) in packages.items():
        if any(parent in packages and packages[parent] != (owner, True) for parent in module.parents):
            raise ValueError(f"Conflicting Python package ownership: {module}")


def _publish_inputs(work, component, product):
    """Publish declared runtime inputs. Compiler headers stay in the private native unit."""
    owner = work / "owners" / component.name
    root = work / "component"
    for key in component.runtime_files:
        _copy(root, key, owner / key, origin=owner)
    _sdk_inputs(owner, product)
    _sdk_inputs(root, product)


def _claim(owners, names, component, kind):
    for name in names:
        if not name.isidentifier() or keyword.iskeyword(name) or name in owners:
            raise ValueError(f"Invalid or duplicate {kind} {name}: {component}, {owners.get(name)}")
        owners[name] = component


def _claim_resources(component, resources):
    """Reserve each runtime path before any copied file can shadow it."""
    for key in component.runtime_files:
        if key in resources or key.startswith(("recipes/", "adapters/", "lib/", "host/")) or key in {
                "component.toml", "__init__.py", "build_info.json", "torch/ops.py", "torch/_checks.py"}:
            raise ValueError(f"Conflicting runtime file: {key}")
        resources[key] = component.name


def _bind_extensions(root, names):
    """Embed only explicitly owned registrations into the packaged runtime."""
    extensions = {"wire": [], "labels": [], "validator": []}
    for name in names:
        manifest = _declaration(name)
        for kind, filename in _product(name).get("extensions", {}).items():
            allowed = manifest["sources"]["python"] if kind == "validator" else manifest.get("runtime_files", ())
            if (kind not in extensions or filename not in allowed or Path(filename).name != filename
                    or filename in extensions[kind] or not (root / filename).is_file()):
                raise ValueError(f"Invalid {kind} registration for {name}: {filename}")
            extensions[kind].append(filename)
    template = root / "_wire.py"
    text = template.read_text(encoding="utf-8")
    template.write_text(text.replace("_EXTENSIONS = None", f"_EXTENSIONS = {extensions!r}"), encoding="utf-8")
    return [root / name for name in sorted(extensions["wire"])]


def _check_wire_ids(definitions):
    """Reject conflicts with reserved task numbers before isolating component headers."""
    if definitions:
        constants = records(definitions)
        base = (HERE / "include/hmc_sdk/runtime/task_ids.h").read_text(encoding="utf-8")
        for key, value in re.findall(r"\b((?:TASK|DYNAMIC)_\w+)\s*=\s*(\d+)", base):
            group = constants[key.partition("_")[0]]
            if key in group or int(value) in group.values():
                raise ValueError(f"Component conflicts with reserved id: {key}")


def _check_mounts(product, manifest, targets):
    """Only providers selected by this component on this target can supply assets."""
    for mount in product.get("mounts", ()):
        asset = mount["asset"]
        if asset == "runtime" or asset.startswith("local:"):
            continue
        for target in set(targets).intersection(mount.get("targets", targets)):
            if asset.partition(".")[0] not in requirements(manifest, (target,)):
                raise ValueError(f"Undeclared provider asset {asset} on {target}")


def _project(work, names, targets=tuple(ARCHITECTURES)):
    """Assemble shared Python bindings once, then fingerprint every component."""
    root = work / "component"
    root.mkdir()
    _copy(root, "runtime.py", PYTHON / "runtime.py")
    exports = {"public": {}, "experimental": {}}
    schemas = []
    bindings = ["from ._registration import _load_native"]
    checks = []
    symbols = {"_load_native": "runtime"}
    registrations = {}
    variants = dict.fromkeys(("id", "torch_release", "pta_release", "torch_cxx11_abi", "torch_so", "shmem_so"),
                             "adapter")
    resources = {}
    reserved = {"MegaKernelDiagnostics", "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
                "runtime", "scheduler", "shmem", "tasks", "diagnostics", "modules", "torch", "ops", "experimental",
                "_exports", "EXPORTS", "__all__", "__getattr__", "import_module", "Any"}
    components = []
    packages = {}
    comm = set()
    runtime_exports = set()
    for name in names:
        manifest = _declaration(name)
        product = _product(name)
        component = _inputs(work, name, manifest, product)
        owner = work / "owners" / name
        native_ops = dispatcher_schemas(owner, component.sources.torch)
        runtime_exports.update(validate_project(OPERATORS / name, owner, component, manifest, product, targets,
                                                native_ops))
        _check_mounts(product, manifest, targets)
        _claim_resources(component, resources)
        _claim(symbols, product["symbols"], name, "wrapper symbol")
        _claim(registrations, product["schemas"], name, "schema")
        _claim(registrations, sorted(native_ops.difference(product["schemas"])), name, "schema")
        _claim(variants, product.get("variant_keys", ()), name, "adapter key")
        if not product["wrapper"].isidentifier() or keyword.iskeyword(product["wrapper"]):
            raise ValueError(f"Invalid wrapper for {name}")
        components.append(component)
        _claim_python(packages, component)
        _publish_inputs(work, component, product)
        if "shmem" in requirements(manifest, targets):
            comm.add(name)
            _copy(root, "shmem/ccsrc", HERE / "primitives/communication/ccsrc")
            _copy(root, "shmem/ccsrc", HERE / "include/hmc_sdk/comm")
            for source in sorted((PYTHON / "shmem").glob("*.py")):
                _copy(root, "shmem/" + source.name, source)
            _copy(root, "shmem/_comm", SDK / "providers/comm")
            for source in ("_automatic.py", "_collective.py", "_device.py"):
                _copy(root, source, PYTHON / source)
        bindings.append(f"from .{product['wrapper']} import ({', '.join(product['symbols'])})")
        if "adapter_check" in product:
            checks.append(Path(product["adapter_check"]).name)
        for item in manifest["exports"]:
            public = item["public_name"]
            if (any(public in table for table in exports.values()) or public in reserved
                    or public.startswith("__") or keyword.iskeyword(public)):
                raise ValueError(f"Duplicate public export: {item['public_name']}")
            exports[item.get("scope", "public")][public] = (item["module"], item["symbol"])
        schemas.extend(product["schemas"])
    _write_bindings(root, exports, schemas, bindings, checks)
    _check_wire_ids(_bind_extensions(root, names))
    return _snapshots(root, components, comm), runtime_exports


def _write_bindings(root, exports, schemas, bindings, checks):
    """Protect actual module names as well as the fixed SDK surface."""
    write_exports(root, HERE / "exports.py.in", exports)
    template = (HERE / "checks.py.in").read_text(encoding="utf-8")
    (root / "torch/_checks.py").write_text(template.replace("SCHEMAS = None", f"SCHEMAS = {schemas!r}"),
                                          encoding="utf-8")
    source = "\n".join(bindings) + "\n"
    compile(source, "torch/ops.py", "exec")
    (root / "torch/ops.py").write_text(source, encoding="utf-8")
    for check in checks:
        with (root / "torch/_checks.py").open("a", encoding="utf-8") as stream:
            stream.write('    import runpy, pathlib\n')
            stream.write(f'    checks = pathlib.Path(__file__).with_name("{check}")\n')
            stream.write('    runpy.run_path(str(checks))["check_adapter"]()\n')


def _runtime_modules(root, communication, product):
    """Include only runtime modules implied by the selected binding and providers."""
    yield root / "runtime.py"
    for name in ("__init__.py", "__init__.pyi", "_exports.py"):
        path = root / "experimental" / name
        if path.is_file():
            yield path
    for key in _modules(product):
        source = root / key
        if source.is_dir():
            yield from source.rglob("*.py")
        else:
            yield source
    if communication:
        yield from (root / "shmem").rglob("*.py")
        for filename in ("_automatic.py", "_collective.py", "_device.py"):
            yield root / filename


def _deployment_files(component):
    """Only explicit resources and declared Python source trees contribute runtime files."""
    runtime = set(component.runtime_files)
    for name, _ in component.file_hashes:
        path = Path(name)
        if path.suffix in {".py", ".yaml"} and any(path.is_relative_to(key) for key in component.sources.python):
            runtime.add(name)
    return runtime


def _snapshots(root, inputs_by_owner, comm):
    """Include build-only hooks in the fingerprint without shipping them to users."""
    components = []
    for component in inputs_by_owner:
        name = component.name
        hashes = dict(component.file_hashes)
        runtime = set(component.runtime_files)
        owner = root.parent / "owners" / name
        for path in _runtime_modules(root, name in comm, _product(name)):
            key = path.relative_to(root).as_posix()
            if key.startswith("tasks/") and not (owner / key).is_file():
                continue
            runtime.add(key)
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        recipe = OPERATORS / name / "product.toml"
        if not recipe.exists():
            recipe = OPERATORS / name / "component.toml"
        recipe_path = f"recipes/{name}/{recipe.name}"
        _copy(root, recipe_path, recipe)
        hashes[recipe_path] = hashlib.sha256(recipe.read_bytes()).hexdigest()
        inputs = [recipe_path]
        shared = [root / "torch/hmc_sdk/torch/cached_op_api.h"]
        shared.extend((root / "ops/hmc_sdk").rglob("*"))
        if name in comm:
            shared.extend((root / "shmem/ccsrc").rglob("*"))
        for path in shared:
            if path.is_file():
                key = path.relative_to(root).as_posix()
                hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                inputs.append(key)
        options = _product(name)
        extras = list(options.get("build_inputs", ()))
        extras.extend(item["patch"] for item in options.get("mounts", ()) if "patch" in item)
        if "build_hook" in options:
            extras.append(options["build_hook"])
        for hook in extras:
            source = OPERATORS / name / hook
            local = source.resolve().is_relative_to((OPERATORS / name).resolve())
            if not local or source.suffix not in {".py", ".patch"}:
                raise ValueError(f"Invalid build input: {hook}")
            staged = f"recipes/{name}/{hook}"
            _copy(root, staged, source)
            hashes[staged] = hashlib.sha256(source.read_bytes()).hexdigest()
            inputs.append(staged)
        components.append(replace(component, runtime_files=tuple(sorted(runtime)),
                                  build_inputs=tuple(sorted(inputs)),
                                  file_hashes=tuple(sorted(hashes.items()))))
    return components


def _host_inputs(plan, component):
    """Classify host translation units and contribute the locked provider."""

    host = [Path(name).relative_to("ops") for key, name in plan.host_sources if key == component.key]
    api = [path for path in host if path.parent.name == "op_api"]
    product = _product(component.name)
    api.extend(map(Path, product.get("api_sources", ())))
    headers = [path.with_suffix(".h") for path in api if path.name.startswith("aclnn_")]
    host_dirs = sorted({path.parent.parent for path in headers})
    providers = list(map(Path, product.get("proto_dirs", ())))
    extra = list(map(Path, product.get("tiling_dirs", ())))
    tiling = [p for p in host if p.name.endswith("_tiling.cpp")]
    tiling.extend(map(Path, product.get("tiling_sources", ())))
    return {
        "HP_API_DIRS": [path / "op_api" for path in host_dirs],
        "HP_PROTO_DIRS": host_dirs + providers,
        "HP_TILING_DIRS": host_dirs + providers + extra,
        "OP_SCHEMA_SOURCES": [p for p in host if p.name.endswith(("_def.cpp", "_infershape.cpp"))],
        "OP_TILING_SOURCES": tiling,
        "ACLNN_SOURCES": api,
        "HP_ACLNN_HEADERS": headers,
    }


def _target_options(plan, lines):
    """Emit independent kernel and provider choices for each CANN invocation."""
    inventory = {program["host_entry"] for component in plan.components
                 for program in _declaration(component.name)["programs"]}
    for target in plan.targets:
        soc = ARCHITECTURES[target.target]["compile_soc"]
        enabled = [p.host_entry for c in plan.components for p in c.programs if target.target in p.targets]
        excluded = sorted(inventory.difference(enabled))
        comm = any(item.name == "shmem" for item in target.providers)
        owners = [c.name for c in plan.components if "shmem" in requirements(_declaration(c.name), (target.target,))]
        lines.extend([f'if(ASCEND_COMPUTE_UNIT STREQUAL "{soc}")',
                      "  set(HP_COMM_OWNERS " + " ".join(owners) + ")",
                      "  set(HP_KERNEL_TYPES " + " ".join(enabled) + ")",
                      "  set(HP_EXCLUDED_TYPES " + " ".join(excluded) + ")",
                      "  set(HP_WITH_COMM " + ("ON" if comm else "OFF") + ")", "endif()"])


def _compile_inputs(plan, item, lines, api_headers):
    """Only a component's own snapshot can contribute compile paths or extensions."""
    name = item.name
    lines.append(f"list(APPEND HP_COMPONENTS {name})")
    owner = "${CMAKE_CURRENT_LIST_DIR}/owners/" + name
    unit = "${HP_MULTICORE_SOURCE_ROOT}/units/" + name
    lines.append(f'set(HP_UNIT_{name} "{unit}")')
    lines.append(f'set(HP_COMPONENT_DIR_{name} "{owner}")')
    host = _host_inputs(plan, item)
    # CANN installs API headers into a flat directory shared by all Torch targets.
    for header in host["HP_ACLNN_HEADERS"]:
        origin = (name, header)
        if api_headers.setdefault(header.name, origin) != origin:
            raise ValueError(f"Conflicting ACLNN header {header.name}: {api_headers[header.name]} and {origin}")
    for key, paths in host.items():
        values = " ".join(f'"{unit}/{_native_path(path)}"' for path in paths)
        lines.append(f"set({key}_{name} {values})")
        if key in {"OP_SCHEMA_SOURCES", "OP_TILING_SOURCES", "ACLNN_SOURCES", "HP_ACLNN_HEADERS"}:
            lines.append(f"list(APPEND {key} ${{{key}_{name}}})")
    torch = " ".join(f'"{owner}/{_native_path(Path(path))}"' for path in item.sources.torch)
    lines.append(f"set(HP_TORCH_SOURCES_{name} {torch})")
    extension = _product(name).get("torch_extension")
    if extension is not None:
        if extension not in dict(item.file_hashes) or not extension.startswith(("ops/", "torch/csrc/")):
            raise ValueError(f"Invalid Torch extension: {extension}")
        lines.append(f'set(HP_TORCH_EXTENSION_{name} "{owner}/{_native_path(Path(extension))}")')


def _native_path(path):
    if ".." in path.parts or path.is_absolute() or not re.fullmatch(r"[A-Za-z0-9_./+-]+", str(path)):
        raise ValueError(f"Invalid native input path: {path}")
    return path


def _generate(plan, root):
    """Translate the validated closure into CANN and Torch source lists."""
    lines = []
    _target_options(plan, lines)
    api_headers = {}
    for item in plan.components:
        for path in _product(item.name).get("device_includes", ()):
            if not re.fullmatch(r"[A-Za-z0-9_./+-]+", path) or Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"Invalid device include: {path}")
            lines.append(f"list(APPEND HP_INCLUDES_{item.name} {path})")
        for program in item.programs:
            lines.append(f"set(HP_OWNER_{program.host_entry} {item.name})")
        _compile_inputs(plan, item, lines, api_headers)
        for program in item.programs:
            _kernel_inputs(root.parent / "owners" / item.name, program, lines)
    (root.parent / "selected.cmake").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _kernel_inputs(root, program, lines):
    source, = program.device_sources
    kernel = Path(source).relative_to("ops")
    if program.tasks:
        header = root / "ops" / kernel.parent / f"{program.host_entry}_dispatch.h"
        with header.open("x", encoding="utf-8") as output:
            output.write(native_dispatch_header(program))
    lines.append(f"set(HP_KERNEL_DIR_{program.host_entry} {kernel.parent})")
    lines.append(f"set(HP_KERNEL_FILE_{program.host_entry} {kernel.name})")


def main() -> None:
    """Resolve before fetching providers or running a compiler."""
    work = Path(sys.argv[1])
    request = json.loads(sys.argv[2])
    with capture_sources(work) if request.get("link_sources") else nullcontext():
        _resolve(work, request)


def _resolve(work, request):
    """Materialize a checked plan. Source origins are never part of its identity."""
    root = work / "component"
    components, runtime_exports = _project(work, request["components"], request["targets"])
    providers = []
    for name, pin in request["pins"].items():
        identity = json.dumps(pin, sort_keys=True).encode()
        providers.append(Provider(name, pin["commit"], hashlib.sha256(identity).hexdigest(),
                                  tuple(pin.get("architectures", ARCHITECTURES)),
                                  tuple(pin.get("spec", {}).get("overlay", ()))))
    variants = [FrameworkVariant(**item) for item in request["variants"]]
    plan = resolve(components, request["targets"], lock=providers, variants=variants,
                   toolchain=request["toolchain"])
    targets = {target.target for target in plan.targets}
    programs = [dict(asdict(program), targets=sorted(targets.intersection(program.targets)))
                for item in plan.components for program in item.programs]
    bind_runtime(root, programs, runtime_exports)
    digest = hashlib.sha256((root / "runtime.py").read_bytes()).hexdigest()
    bound = []
    for item in plan.components:
        hashes = dict(item.file_hashes, **{"runtime.py": digest})
        bound.append(replace(item, file_hashes=tuple(sorted(hashes.items()))))
    plan = replace(plan, components=tuple(bound))
    _generate(plan, root)
    (work / "plan.json").write_text(plan.to_json(), encoding="utf-8")


if __name__ == "__main__":
    main()

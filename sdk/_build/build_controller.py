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
"""Build shared resources and package framework variants with selected SHMEM backends."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from queue import Queue, Empty
import re
import json
import os
from pathlib import Path
import platform
import shutil
import shlex
import signal
import sys
import tempfile
import threading
import time
from functools import partial

from . import artifacts as HELPERS, framework_environments as FRAMEWORK
from . import vendor_cache as VENDOR
from . import command_runner as CONSOLE, build_workspace as WORKSPACE
from ._bootstrap import load_module
from .products import Product, build_inputs, distribution_policy, full_product, select, selection
from .command_runner import message
from .build_utils import atomic_json as write_json, measured, version_label
from .build_state import BuildContext, BuildResult, PreparedFramework
from .artifacts import _payload_hashes, _source_identity
from .soc_selection import ARCHITECTURES, DEFAULT_SOC_LIST, read_device_ub_bytes, resolve_soc_selection
from .build_publication import SourceGuard, publish_wheel, publish_payload, validate_elf, validate_wheel

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "build/native"

MANIFEST = load_module("native_manifest")


def probe_identity(
    python: Path, socs: str, run: BuildContext, *,
    source: dict | None = None, expected: dict[str, str] | None = None,
) -> dict:
    """Collect framework identity and installed versions in the target process."""
    code = (
        "import json,os,sys; from pathlib import Path; "
        "output=os.fdopen(os.dup(1),'w'); os.dup2(2,1); "
        "sys.path.insert(0,str(Path(sys.argv[1]).parent)); "
        "from _hyper_multicore_bootstrap import load_module; h=load_module('artifacts'); timings={}; "
        "expected=json.loads(sys.argv[5])\n"
        "if expected:\n"
        "    load_module('framework_environments').verify_python_identity(json.loads(sys.argv[6]))\n"
        "info=h.build_identity(Path(sys.argv[2]),sys.argv[3],source=json.loads(sys.argv[4]),"
        "timings=timings,expected_versions=expected)\n"
        "if expected:\n"
        "    import torch_npu\n"
        "print(json.dumps({'identity':info,'timings':timings,'packages':h.installed_packages()}),"
        "file=output,flush=True)"
    )
    result = run.commands(
        [
            str(python),
            "-c",
            code,
            str(ROOT / "sdk/_build/artifacts.py"),
            str(ROOT),
            socs,
            json.dumps(source),
            json.dumps(expected or {}),
            json.dumps(FRAMEWORK.python_identity() if expected else None),
        ],
        label=f"probe-{python.parent.parent.name}",
        env=FRAMEWORK.build_environment(python, isolated=run.isolated),
        capture=True,
    )
    data = json.loads(result)
    run.frameworks[str(python)] = PreparedFramework(python, data["identity"], data["packages"])
    run.events[-1]["identity_timings"] = data["timings"]
    write_json(run.directory / "stages.json", run.events)
    identity = data["identity"]
    identity["torch_release"] = MANIFEST.release(identity["torch_version"])
    identity["pta_release"] = MANIFEST.release(identity["pta_version"])
    return identity


def adapter_environment(python: Path, *, isolated: bool = False) -> dict[str, str]:
    """Allow newer framework compilers without changing the CANN vendor toolchain."""
    env = FRAMEWORK.build_environment(python, isolated=isolated)
    if "HYPER_MULTICORE_FRAMEWORK_CXX" in env:
        env["CXX"] = env["HYPER_MULTICORE_FRAMEWORK_CXX"]
    return env


def _export_shared_asset(export, asset, destination, candidates):
    """Keep two-argument exports valid when every target supplies the same file or tree."""
    if destination.exists():
        raise ValueError(f"Conflicting asset destination: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        reference = None
        for arch in candidates:
            path = Path(temporary) / arch
            export(asset, path, arch=arch)
            files = [path] if path.is_file() else path.rglob("*")
            digest = {item.relative_to(path): MANIFEST.file_sha256(item) for item in files if item.is_file()}
            if reference is not None and reference != digest:
                raise ValueError(f"Specify backend for target-dependent export: {asset}")
            reference = digest
        (Path(temporary) / candidates[0]).rename(destination)


def _hook_context(owner, python, args, run, common, sdks, env, *, export=None, variant=None,
                  standard=None, host_arch=None):
    """Keep private workspace conventions and compiler environments inside the SDK."""
    api = load_module("context")
    workspace = common.parent / "extensions" / owner
    workspace.mkdir(parents=True, exist_ok=True)
    component = Product((owner,))
    targets = []
    environments = {}
    for backend, sdk in component.communication_targets(sdks).items():
        selected = shmem_environment(env, common, sdk)
        environments[backend] = selected
        root = Path(selected["SHMEM_SOURCE_DIR"])
        includes = (ROOT / "sdk/include", root / "include", root / "include/device",
                    root / "src", root / "src/device")
        libraries = ("hyper_multicore_shmem", "hyper_multicore_shmem_utils")
        adapter = workspace / "adapters" / variant / backend if variant else None
        targets.append(api.CommunicationTarget(backend, int(sdk["npu_arch"]), includes, root / "lib",
                                               libraries, workspace / "device" / backend, adapter))

    def _run_python(arguments, *, label, target=None):
        selected = environments[target.backend] if target else env
        run.commands([str(python), *map(str, arguments)], label=label, env=selected)

    def _check_library(path, *, target=None, dependencies=()):
        selected = dict(environments[target.backend] if target else env)
        if dependencies:
            selected["LD_LIBRARY_PATH"] = os.pathsep.join([*map(str, dependencies),
                                                           selected.get("LD_LIBRARY_PATH", "")])
        validate_elf(path, host_arch or platform.machine(), run.commands, selected)

    def _export_headers(asset, destination, *, backend=None):
        candidates = [arch for arch in args.architectures
                      if asset.partition(".")[0] in component.requirements((arch,))]
        if not candidates or (backend is not None and backend not in candidates):
            raise ValueError(f"Undeclared provider export for {owner}: {asset} on {backend}")
        if not destination.resolve().is_relative_to(workspace.resolve()):
            raise ValueError(f"Header export outside component workspace: {destination}")
        if backend is None and len(candidates) > 1:
            destination.parent.mkdir(parents=True, exist_ok=True)
            _export_shared_asset(export, asset, destination, candidates)
        else:
            export(asset, destination, arch=backend or candidates[0])

    return api.NativeBuildContext(tuple(args.soc_list.split(",")), workspace, tuple(targets), workspace / "host",
                                  _run_python, _check_library, MANIFEST.ArtifactLayout,
                                  _export_headers if export else None, variant, standard)


def _publish_outputs(owner: str, source: Path, destination: Path) -> None:
    """Publish only additive contributions, retaining the private tree for later hooks."""
    if source.is_symlink() or destination.is_symlink():
        raise ValueError(f"Invalid output root for {owner}: {source} -> {destination}")
    for path in sorted(source.rglob("*")):
        target = destination / path.relative_to(source)
        if path.is_symlink() or target.is_symlink():
            raise ValueError(f"Invalid output link for {owner}: {target}")
        if path.is_dir() and target.is_dir():
            continue
        if target.exists():
            raise ValueError(f"Conflicting build output for {owner}: {target}")
        if path.is_dir():
            target.mkdir(parents=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def torch_definitions(python: Path, args: argparse.Namespace, run: BuildContext, common: Path,
                      sdks: dict[str, dict], env: dict[str, str]) -> list[str]:
    """Pass each hook's CMake values through an owner-qualified cache namespace."""
    flags = []
    for owner, callback in (getattr(args, "product", None) or full_product()).hooks("torch_definitions"):
        keys = set()
        for option in callback(_hook_context(owner, python, args, run, common, sdks, env)):
            match = re.fullmatch(r"-D([A-Za-z_]\w*)(?::(BOOL|STRING|PATH|FILEPATH))?=(.*)", option)
            if (not match or match[1] in keys or match[1].startswith(("hmc_", "before_"))
                    or match[1] in {"HP_TORCH_TARGET", "HP_COMPONENT_DIR", "owner", "extension", "scoped_properties"}):
                raise ValueError(f"Invalid or duplicate Torch definition for {owner}: {option}")
            keys.add(match[1])
            flags.append(f"-DHMC.{owner}.{option[2:]}")
    return flags


def build_framework(python: Path, identity: dict, common: Path, sdks: dict[str, dict],
                    args: argparse.Namespace, run: BuildContext) -> tuple[Path, dict]:
    """Build one shared Torch adapter and the selected SHMEM bindings in one workspace."""
    directory = NATIVE / "variants" / WORKSPACE.framework_slot(identity)
    WORKSPACE.reset_workspace(directory, ROOT)
    identifier = ("pt" + version_label(identity["torch_version"]).removesuffix(".cpu")
                  + "-pta" + version_label(identity["pta_version"]) + "-" + identity["build_fingerprint"][:12])
    paths = {"torch_so": f"adapters/{identifier}/libhyper_multicore_torch.so",
             "shmem_so": {name: f"adapters/{identifier}/shmem/{name}/hyper_multicore_shmem_torch.so"
                           for name in sdks}}
    payload = directory / "payload"
    payload.mkdir()
    env = adapter_environment(python, isolated=run.isolated)
    definitions = [f"-DHP_MULTICORE_VENDOR_ROOT={common / 'lib/vendors/hyper_multicore_nn'}"]
    product = getattr(args, "product", None) or full_product()
    definitions.extend(torch_definitions(python, args, run, common, sdks, env))
    definitions.append(f"-DHP_SELECTED_SOURCES={common.parent / 'selected.cmake'}")
    compile_adapter(python, directory / "torch", payload, "torch", definitions, args, run, env, identifier)
    validate_elf(payload / "libhyper_multicore_torch.so", identity["host_arch"], run.commands, env)
    load_module("selected").check_adapter(python, run, common, payload, env, identifier)
    for backend, sdk in sdks.items():
        selected_env = shmem_environment(env, common, sdk)
        output = payload / "shmem" / backend
        compile_adapter(python, directory / "shmem" / backend, output, "shmem",
                        [f"-DSHMEM_OPS_LIB={common / sdk['shmem_root'] / 'libhyper_multicore_shmem_ops.so'}",
                         f"-DHP_SHMEM_SOC_TYPE={sdk['sdk_soc_type']}"],
                        args, run, selected_env, identifier + "-" + backend)
        for owner, adapter in product.hooks("adapter"):
            standard = (directory / "torch/torch_cxx_standard.txt").read_text().strip()
            context = _hook_context(owner, python, args, run, common, {backend: sdk}, env, variant=identifier,
                                    standard=standard, host_arch=identity["host_arch"])
            if not context.targets:
                continue
            with run.commands.scope(owner):
                additions = adapter(context)
            if ((paths.keys() | identity.keys()) & additions.keys()
                    or not additions.keys() <= set(Product((owner,)).variant_keys)):
                raise ValueError("Duplicate or undeclared adapter artifact")
            _publish_outputs(owner, context.targets[0].adapter_output, output)
            paths.update(additions)
        with run.commands.scope("Load"):
            load_backend(python, payload, common, sdk, backend, run, selected_env, identifier)
        validate_elf(output / "hyper_multicore_shmem_torch.so", identity["host_arch"], run.commands, selected_env)
    record = {**identity, **paths, "id": identifier,
              "native_build_identity": {k: identity[k] for k in ("build_commit", "source_sha256", "build_fingerprint")}}
    write_json(directory / "identity.json", record)
    run.commands.add_event({"stage": "adapter", "pta_version": identity["pta_version"],
                           "architectures": list(args.architectures), "compiled": True, "compiler_jobs": args.jobs})
    return payload, record


def shmem_environment(env: dict[str, str], common: Path, sdk: dict) -> dict[str, str]:
    """Use one backend's exact SDK for compilation and ELF dependency checks."""
    selected = env.copy()
    root = common / sdk["shmem_root"]
    selected.update(SHMEM_HOME_PATH=sdk["install_root"], SHMEM_SOURCE_DIR=str(Path(sdk["install_root"]) / "shmem"))
    selected["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(root), str(root / "shmem"), selected.get("LD_LIBRARY_PATH", "")])
    return selected


def compile_adapter(python: Path, work: Path, output: Path, kind: str, extra: list[str],
                    args: argparse.Namespace, run: BuildContext, env: dict[str, str], identifier: str) -> None:
    """Compile, test and install one real framework adapter."""
    source = "sdk/primitives/communication/ccsrc" if kind == "shmem" else "sdk/runtime/host/torch"
    with run.commands.scope(kind.title()):
        run.commands(["cmake", "-S", str(ROOT / source), "-B", str(work),
                      "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                      f"-DPython3_EXECUTABLE={python}", f"-DCMAKE_INSTALL_PREFIX={output}", *extra],
                     label=f"configure-{identifier}-{kind}", env=env)
        run.commands(["cmake", "--build", str(work), "--parallel", str(args.jobs), "--verbose"],
                     label=f"compile-{identifier}-{kind}", env=env)
        if kind == "shmem":
            run.commands(["ctest", "--test-dir", str(work), "--output-on-failure"],
                         label=f"ctest-{identifier}", env=env)
        run.commands(["cmake", "--install", str(work)], label=f"install-adapter-{identifier}-{kind}", env=env)


def load_backend(python: Path, payload: Path, common: Path, sdk: dict, backend: str,
                 run: BuildContext, env: dict[str, str], identifier: str) -> None:
    """Validate each dependency chain in a separate process without device initialization."""
    code = (
        "import ctypes,importlib.util,sys,torch,torch_npu; "
        "handles=[ctypes.CDLL(path,mode=ctypes.RTLD_LOCAL) for path in sys.argv[1:4]]; "
        "torch.ops.load_library(sys.argv[4]); "
        "spec=importlib.util.spec_from_file_location('hyper_multicore_shmem_torch',sys.argv[5]); "
        "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
        "assert module._debug_state()['backend_soc_type']==sys.argv[6], 'SHMEM backend mismatch'\n"
    )
    root = common / sdk["shmem_root"]
    run.commands([str(python), "-c", code, *[str(root / path) for path in MANIFEST.SHMEM_DEPENDENCIES],
                  str(payload / "libhyper_multicore_torch.so"),
                  str(payload / "shmem" / backend / "hyper_multicore_shmem_torch.so"), sdk["sdk_soc_type"]],
                 label=f"load-{identifier}-{backend}", env=env)


def validate_toolchain() -> None:
    """Reject unavailable common build inputs before preparing any framework environment."""
    cann = os.environ.get("ASCEND_HOME_PATH", "")
    if not cann or not Path(cann).is_dir():
        raise ValueError("ASCEND_HOME_PATH must identify a toolkit directory; "
                         "source the CANN set_env.sh before building")
    identity = HELPERS.cann_identity(Path(cann))
    message(f"CANN: {identity['cann_version']}; toolkit {identity['cann_root']}")
    required = ("cmake", "ctest", "gcc", "g++", "make", "git", "bisheng", "asc_opc", "readelf", "ldd", "ld")
    missing = [name for name in required if shutil.which(name) is None]
    if missing:
        raise ValueError(f"Missing native build tools: {missing}")


def build(args: argparse.Namespace, publication: WORKSPACE.BuildOutputs) -> Path:
    """Publish only unchanged source builds; maintenance cannot undo a commit."""
    run = BuildContext(ROOT, NATIVE)
    transaction = SourceGuard(ROOT, args.product.components)
    result = _build(args, run, transaction)
    transaction.check_source()
    publication.committed = True
    finish_maintenance(args, run, result)
    return result.payload


def check_sources(args: argparse.Namespace, run: BuildContext) -> None:
    """Preflight selected inputs before installing frameworks. Full releases also run repository checks."""
    if args.product.wheel_label:
        with tempfile.TemporaryDirectory() as directory:
            load_module("selected").prepare_plan(args, run, Path(directory), [], dict(os.environ))
        return
    preflight = build_inputs().get("preflight")
    if not preflight:
        raise ValueError("Full product checks require a declared preflight")
    checks = run.root / preflight
    if not checks.is_file():
        raise FileNotFoundError(f"Build source checks are missing: {checks}; use a complete source checkout")
    run.commands([sys.executable, str(checks)], label="build-source-checks")


def _build(args, run: BuildContext, transaction: SourceGuard) -> BuildResult:
    """Compile shared resources and each framework variant from fresh workspaces."""
    started = time.monotonic()
    if args.tests:
        with measured(run.events, "build-source-checks"):
            check_sources(args, run)
    validate_toolchain()
    run_id = run.run_id
    with measured(run.events, "framework-preparation"):
        _, pythons, identities = prepare_frameworks(args, run)
    with measured(run.events, "common-compilation"):
        common, sdk = build_common(args, run, Path(sys.executable).absolute(), identities)
    transaction.check_source()
    with measured(run.events, "adapter-phase"):
        outputs, records = build_adapters(args, run, pythons, identities, common, sdk, transaction)
    with measured(run.events, "payload-assembly-validation"):
        payload, info = assemble_payload(args, run_id, identities, outputs, records, common, sdk)
    info["vendor_sources"] = [{k: r[k] for k in ("soc", "origin", "reused")} for r in run.vendor_requests]
    write_json(run.directory / "build-details.json", info)
    info = HELPERS.deployment_metadata(info, args.product)
    HELPERS.validate_payload(payload, info)
    write_json(payload / "build_info.json", info)
    wheel = None if args.native_only else package_wheel(pythons[0], run, payload, info, transaction)
    transaction.check_source()
    if wheel is not None:
        destination = ROOT / "dist" / wheel.name
        publish_wheel(wheel, destination)
        message(f"Wheel: {destination}")
        message(f"SHA256: {MANIFEST.file_sha256(destination)}")
    selected = publish_build_payload(payload, run_id, transaction)
    transaction.check_source()
    message(f"Published payload: {selected}; PTA adapters: {', '.join(r['pta_version'] for r in records)}")
    return BuildResult(selected, pythons, len(records), started)


def finish_maintenance(args: argparse.Namespace, run: BuildContext, result: BuildResult) -> None:
    """The artifact transaction committed; reclamation can no longer invalidate its result."""
    pythons, frameworks, started = result.pythons, result.frameworks, result.started
    maintenance_started = time.monotonic()
    try:
        VENDOR.publish(ROOT, run.vendor_requests)
        run.events.extend({"stage": "vendor-cache-publication", "soc": r["soc"],
                           "elapsed_seconds": r["publish_seconds"]}
                          for r in run.vendor_requests if "publish_seconds" in r)
        if args.all:
            removed = FRAMEWORK.prune_environments(NATIVE, pythons)
            run.events.append({"stage": "prune-framework-environments", "removed": removed})
        WORKSPACE.clear_temporary_outputs(NATIVE)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        detail = str(error) or type(error).__name__
        run.events.append({"stage": "build-maintenance", "status": "warning", "error": detail})
        message(f"Build committed; maintenance stopped: {detail}. The new artifact is valid and retained.", "WARN")
    run.events.append({"stage": "maintenance", "elapsed_seconds": time.monotonic() - maintenance_started})
    try:
        write_json(run.directory / "stages.json", run.events)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        message(f"Build committed; unable to finish maintenance records: {error}", "WARN")
    build_progress_summary(args, run, frameworks, time.monotonic() - started)


def prepare_frameworks(args: argparse.Namespace, run: BuildContext) -> tuple[list[dict], list[Path], list[dict]]:
    """Only matrix mode selects exact pairs; local builds use the caller's environment."""
    run.isolated = args.all
    config = Path(os.environ["HP_BUILD_FRAMEWORK_LOCK"]) if args.all else None
    targets = FRAMEWORK.load_targets(config, package_wheel=not args.native_only,
                                     repair=not args.product.wheel_label) if args.all else []
    base = Path(sys.executable).absolute()
    mode = f"full framework matrix: {len(targets)} targets" if args.all else "locally installed framework"
    message(f"Building {mode}; Python cp{sys.version_info.major}{sys.version_info.minor}, "
            f"{platform.machine()}, SoC {args.soc_list}, jobs {args.jobs}")
    source = _source_identity(ROOT, args.product.components)
    if args.all:
        reference = json.loads(config.read_text(encoding="utf-8")).get("reference_cann")
        report_cann_reference(reference, HELPERS.cann_identity(Path(os.environ["ASCEND_HOME_PATH"]))["cann_version"])
        pythons, identities = prepare_matrix_environments(targets, run, base, args.soc_list, source)
        for python, identity in zip(pythons, identities):
            identity["reference_cann"] = reference
            environment = json.loads((python.parent.parent / "ready.json").read_text())
            identity["framework_environment"] = {
                "request": environment["request"],
                "installed_packages": run.frameworks[str(python)].packages,
                "installation": environment.get("installation"),
            }
    else:
        report_local_framework(base)
        pythons = [base]
        identities = [probe_identity(base, args.soc_list, run, source=source)]
    return targets, pythons, identities


def report_cann_reference(reference: str | None, actual: str) -> None:
    """The matrix reference is informational, never an environment admission gate."""
    if reference:
        message(f"CANN reference: {reference}; actual: {actual}")
        if actual != reference:
            message("CANN differs from the matrix reference or is unknown; "
                    "continuing with the installed toolkit", "WARN")
    else:
        message(f"CANN actual: {actual}")


def report_local_framework(python: Path) -> None:
    """Show installed framework facts before capability probes, without importing them."""
    message("Using locally installed framework; no environment creation or installation")
    message(f"  {'Python':<14}: {python}")
    for label, name in (("Torch", "torch"), ("torch_npu", "torch_npu")):
        package = MANIFEST.framework_package(name)
        message(f"  {label:<14}: {package['version']}")
        message(f"  {label + ' path':<14}: {package['root']}")


def prepare_matrix_environments(
    targets: list[dict], run: BuildContext, base: Path, socs: str, source: dict,
) -> tuple[list[Path], list[dict]]:
    """Prepare and verify each target once, including its actual installed package versions."""
    message(f"Framework environment storage: {FRAMEWORK.environment_directory(NATIVE)}")
    pythons, identities = [], []

    def collect(python: Path, expected: dict[str, str]) -> list[dict]:
        """Collect the probed identity and report installed packages for one interpreter."""
        identities.append(probe_identity(python, socs, run, source=source, expected=expected))
        return run.frameworks[str(python)].packages

    for index, target in enumerate(targets, 1):
        message(
            f"Environment {index}/{len(targets)}: Torch {target['torch_version']}, PTA {target['pta_build_version']}"
        )
        pythons.append(FRAMEWORK.prepare_environment(target, NATIVE, run.commands, base, identity_probe=collect))
    return pythons, identities


def build_progress_summary(args: argparse.Namespace, run: BuildContext, frameworks: int, elapsed: float) -> None:
    """Report actual work instead of cross-build cache decisions."""
    message(f"Build succeeded in {elapsed:.1f}s; built common resources and {frameworks} framework variants")
    if run.vendor_requests:
        reused = sum(r["reused"] for r in run.vendor_requests)
        message(f"Vendor snapshots: reused {reused}, compiled {len(run.vendor_requests) - reused}; SDK/ops rebuilt")
    if args.all:
        created = sum(event.get("stage", "").startswith("venv-") for event in run.events)
        message(f"Framework environments: created {created}, reused {frameworks - created}")
    message(f"Build log: {run.directory / 'build.log'}")


def _communication_backends(directory: Path, architectures: dict) -> dict:
    """Reject a mismatched SDK handoff before compiling any vendor kernels."""
    handoff = json.loads((directory / "sdk.json").read_text())
    sdks = handoff["architectures"]
    if set(sdks) != set(architectures):
        raise ValueError("SHMEM SDK backends do not match the requested SoCs")
    for name, socs in architectures.items():
        sdk = sdks[name]
        if sdk["sdk_soc_type"] != ARCHITECTURES[name]["sdk_soc_type"] or sdk["soc_list"] != socs:
            raise ValueError(f"SHMEM SDK backend {name} does not match {socs}")
        sdk.update(**ARCHITECTURES[name], shmem_root=f"shmem/lib/{name}",
                   kernel_root=f"lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/kernel/{name}")
    return sdks


def build_common(args: argparse.Namespace, run: BuildContext, python: Path,
                 identities: list[dict]) -> tuple[Path, dict[str, dict]]:
    """Use caller CANN tools for SDK/ops and cached vendor resources in either mode."""
    directory = NATIVE / "common" / WORKSPACE.safe_component(platform.machine())
    WORKSPACE.reset_workspace(directory, ROOT)
    common = directory / "payload"
    env = FRAMEWORK.cann_tool_environment(python, isolated=False)
    product = getattr(args, "product", None) or full_product()
    selected = load_module("selected")
    plan, pins = selected.prepare_plan(args, run, directory, identities, env)
    comm = {item["target"]: args.architectures[item["target"]] for item in plan["targets"]
            if any(provider["name"] == "shmem" for provider in item["providers"])}
    forbidden = [name for recipe in product.recipes.values() for name in recipe.get("forbidden_identities", ())]
    env.update(HP_COMPONENT_SOURCE=str(directory / "component"), HP_PRODUCT_COMPONENTS=",".join(product.components),
               HP_FORBIDDEN_IDENTITIES="|".join(forbidden),
               HP_REQUIRED_APIS=" ".join(plan["host_entries"]),
               HP_SELECTED_SOURCES=str(directory / "selected.cmake"), HP_PRODUCT_PLAN=plan["fingerprint"])
    for arch in args.architectures:
        env["HP_KERNELS_" + arch] = " ".join(sorted(product.kernels_for(arch)))
    run.commands([str(python), str(ROOT / "sdk/_build/assemble_multicore_source.py"), "--prepare"],
                 label="prepare-providers", env=env)
    message(f"Common CANN tools: Python {python}; using caller environment")
    env.update(PYTHON_BIN=str(python), HP_NATIVE_STAGE="common", HP_COMPONENT_ROOT=str(common),
               HP_NATIVE_WORK_ROOT=str(directory / "work"), HP_SHMEM_WORK_ROOT=str(NATIVE / "sdk" / platform.machine()),
               HP_SHMEM_HANDOFF=str(directory / "sdk.json"))
    env["HP_COMM_SOCS"] = ",".join(soc for values in comm.values() for soc in values)
    sdks = _compile_vendors(args, run, directory, env, comm)
    if "arch35" in args.architectures and product.uses("typed_tiling"):
        tiler = common / "lib/libhyper_multicore_qbmm_tiling.so"
        run.commands(["bash", str(ROOT / "sdk/tools/build_qbmm_tiling.sh"), str(tiler)],
                     label="compile-qbmm-host-tiler", env=env)
        validate_elf(tiler, platform.machine(), run.commands, env)
    export = partial(selected.assembly.export_headers, pins, NATIVE / "deps")
    for owner, artifacts in product.hooks("common_artifacts"):
        context = _hook_context(owner, python, args, run, common, sdks, env, export=export)
        artifacts(context)
        for target in context.targets:
            _publish_outputs(owner, target.device_output, common / sdks[target.backend]["shmem_root"])
    selected.stage_python(plan, directory, common)
    run.events.append({"stage": "common", "compiled": True, "socs": args.soc_list})
    return common, sdks


def _compile_vendors(args, run, directory, env, comm):
    """Use one vendor pipeline, with an optional communication SDK on each target."""
    origin = _source_identity(ROOT, args.product.components)
    env.update(HP_VENDOR_CACHE_ROOT=str(NATIVE), HP_VENDOR_ORIGIN=json.dumps(origin))
    if getattr(args, "clean", False):
        env["HP_VENDOR_CACHE_CLEAN"] = "1"
    else:
        env.pop("HP_VENDOR_CACHE_CLEAN", None)
    command = ["bash", str(ROOT / "sdk/build.sh"), "--stage-only",
               "--soc-list", args.soc_list]
    prepared = json.loads(run.commands(command + ["--phase", "prepare", "--jobs", str(args.jobs)],
                                       label="common-prepare", env=env, capture=True))
    sdks = _communication_backends(directory, comm) if comm else {}
    env["HP_VENDOR_HOST_IDENTITY"] = prepared["host_input_identity"]
    build_vendors(command, prepared["pending"], args.jobs, run, env)
    run.commands(command + ["--phase", "merge"], label="common-merge", env=env)
    run.vendor_requests = [json.loads(p.read_text())
                           for p in sorted((directory / "work").glob("vendor-request-*.json"))]
    for request in run.vendor_requests:
        run.events.append({"stage": "vendor", **{k: request[k] for k in
                          ("soc", "reused", "lookup_seconds", "compile_seconds") if k in request}})
    return sdks


def build_shared_host(python: Path, host_arch: str, args: argparse.Namespace, run: BuildContext, common: Path) -> None:
    """Build each selected host contribution once per wheel."""
    for owner, callback in (getattr(args, "product", None) or full_product()).hooks("shared_host"):
        env = adapter_environment(python, isolated=run.isolated)
        context = _hook_context(owner, python, args, run, common, {}, env, host_arch=host_arch)
        callback(context)
        _publish_outputs(owner, context.host_output, common / "host")


def compiler_budgets(count: int, jobs: int) -> list[int]:
    """Use serial, two-slot or all-target scheduling without exceeding the compile budget."""
    workers = count if jobs >= 2 * count else (2 if jobs >= 4 else 1)
    workers = min(workers, count)
    quotient, remainder = divmod(jobs, workers)
    return [quotient + (slot < remainder) for slot in range(workers)]


def build_vendors(command: list[str], pending: list[str], jobs: int,
                  run: BuildContext, env: dict[str, str]) -> None:
    """Compile cache misses within one job budget; merge only after every task succeeds."""
    if not pending:
        return
    budgets = compiler_budgets(len(pending), jobs)
    run.commands.add_event({"stage": "vendor-schedule", "architectures": pending,
                            "worker_jobs": budgets, "total_jobs": jobs})

    def compile_slot(architectures: list[str], budget: int) -> None:
        """Execute assigned architectures with an independent environment and fixed quota."""
        for arch in architectures:
            with run.commands.scope(f"{arch} / Vendor"):
                run.commands(command + ["--phase", "vendor", "--arch", arch, "--jobs", str(budget)],
                             label=f"vendor-{arch}", env=env.copy())

    if len(budgets) == 1:
        compile_slot(pending, budgets[0])
        return
    pool = ThreadPoolExecutor(max_workers=len(budgets), thread_name_prefix="native-vendor")
    try:
        futures = [pool.submit(compile_slot, pending[slot::len(budgets)], budget)
                   for slot, budget in enumerate(budgets)]
        for future in as_completed(futures):
            future.result()
    except BaseException as error:
        run.commands.cancel(error)
        raise run.commands.failure or error
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def build_adapter(
    index: int, count: int, python: Path, identity: dict, jobs: int,
    args: argparse.Namespace, run: BuildContext, common: Path,
    sdk: dict[str, dict], transaction: SourceGuard,
) -> tuple[Path, dict]:
    """Build one framework variant with private arguments and thread-local diagnostic labels."""
    selected = copy(args)
    selected.jobs = jobs
    started, wall_started = time.monotonic(), time.time()
    error = None
    try:
        with run.commands.scope(f"PTA {identity['pta_version']}"):
            message(f"Adapter {index + 1}/{count}: Torch {identity['torch_version']}, "
                    f"PTA {identity['pta_version']}; compiler jobs {jobs}")
            transaction.check_source()
            try:
                return build_framework(python, identity, common, sdk, selected, run)
            except CONSOLE.CommandCancelled:
                raise
            except RuntimeError as cause:
                raise RuntimeError(framework_failure(identity, args, python, cause)) from cause
    except BaseException as caught:
        error = caught
        raise
    finally:
        run.commands.add_event({"stage": f"adapter-compilation-{identity['pta_version']}",
                                "elapsed_seconds": time.monotonic() - started,
                                "started_at": wall_started, "ended_at": time.time(),
                                "status": CONSOLE.command_status(0, error), "compiler_jobs": jobs})


def parallel_adapters(
    args: argparse.Namespace, run: BuildContext, pythons: list[Path],
    identities: list[dict], common: Path, sdk: dict[str, dict],
    transaction: SourceGuard, budgets: list[int],
) -> list[tuple[Path, dict]]:
    """Bind quotas to fixed workers so out-of-order completion cannot oversubscribe jobs."""
    targets = Queue()
    for index, (python, identity) in enumerate(zip(pythons, identities)):
        targets.put((index, python, identity))
    results = [None] * len(identities)
    progress = threading.Lock()
    completed = 0

    def slot(jobs: int) -> None:
        """Compile queued adapters with this worker's fixed compiler job budget."""
        nonlocal completed
        while not run.commands.cancelled.is_set():
            try:
                index, python, identity = targets.get_nowait()
            except Empty:
                return
            try:
                result = build_adapter(index, len(identities), python, identity, jobs,
                                       args, run, common, sdk, transaction)
                with progress:
                    results[index] = result
                    completed += 1
                    message(f"Adapters completed {completed}/{len(identities)}; PTA {identity['pta_version']}")
            except BaseException as error:
                run.commands.cancel(error)
                raise
            finally:
                targets.task_done()

    pool = ThreadPoolExecutor(max_workers=len(budgets), thread_name_prefix="native-adapter")
    try:
        futures = [pool.submit(slot, jobs) for jobs in budgets]
        for future in as_completed(futures):
            future.result()
    except BaseException as caught:
        run.commands.cancel(caught)
        raise run.commands.failure or caught
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def build_adapters(
    args: argparse.Namespace, run: BuildContext, pythons: list[Path],
    identities: list[dict], common: Path, sdk: dict[str, dict], transaction: SourceGuard,
) -> tuple[list[Path], list[dict]]:
    """Compile framework variants within the shared job budget and preserve matrix order."""
    build_shared_host(pythons[0], identities[0]["host_arch"], args, run, common)
    count = len(identities)
    budgets = compiler_budgets(count, args.jobs) if args.all else [args.jobs]
    message(f"Adapter schedule: {len(budgets)} concurrent framework variants; "
            f"compiler jobs per slot {', '.join(map(str, budgets))}; total budget {args.jobs}")
    run.commands.add_event({"stage": "adapter-schedule", "workers": len(budgets),
                            "worker_jobs": budgets, "total_jobs": args.jobs, "targets": count})
    if len(budgets) == 1:
        results = [build_adapter(index, count, python, identity, args.jobs, args, run, common, sdk, transaction)
                   for index, (python, identity) in enumerate(zip(pythons, identities))]
    else:
        results = parallel_adapters(args, run, pythons, identities, common, sdk, transaction, budgets)
    outputs, records = zip(*results)
    return list(outputs), list(records)


def _adapter_manifest(args, identity, records, backends):
    """Keep the legacy communication inventory intact for the full product."""
    manifest = {
        "schema_version": 2,
        "architectures": backends,
        "python_abi": identity["python_abi"],
        "host_arch": identity["host_arch"],
        "variants": [
            {k: record[k] for k in
             ("id", "torch_release", "pta_release", "torch_cxx11_abi", "torch_so", "shmem_so",
              *(getattr(args, "product", None) or full_product()).variant_keys) if k in record}
            for record in records
        ],
        "validated_runtime_pairs": [],
        "known_runtime_issues": [],
    }
    if (getattr(args, "product", None) or full_product()).wheel_label:
        manifest.pop("architectures")
        manifest.update(schema_version=3, components=list(args.product.components), targets=args.architectures,
                        providers={"comm": backends}, requires_comm=bool(backends),
                        comm_targets=sorted(backends))
    return manifest


def _backend_inventory(args, architectures):
    """Merge opt-in component capabilities without overriding an existing provider."""
    backends = {
        name: {k: sdk[k] for k in ("shmem_root", "kernel_root", "npu_arch", "sdk_soc_type", "soc_list")}
        for name, sdk in architectures.items()
    }
    for owner, callback in (getattr(args, "product", None) or full_product()).hooks("capabilities"):
        for name, backend in Product((owner,)).communication_targets(backends).items():
            features = callback(name, backend["soc_list"])
            if not features:
                continue
            current = backend.setdefault("capabilities", {})
            if current.keys() & features.keys():
                raise ValueError("Conflicting backend capabilities")
            current.update(features)
    return backends


def assemble_payload(
    args: argparse.Namespace, run_id: str, identities: list[dict], outputs: list[Path],
    records: list[dict], common: Path, architectures: dict[str, dict],
) -> tuple[Path, dict]:
    """Assemble and validate one selected payload without changing runtime registration policy."""
    staging = NATIVE / "staging" / run_id
    payload = staging / "hyper_multicore"
    shutil.copytree(common, payload)
    for output, record in zip(outputs, records):
        shutil.copytree(output, payload / "adapters" / record["id"])
    backends = _backend_inventory(args, architectures)
    manifest = _adapter_manifest(args, identities[0], records, backends)
    manifest["product"] = args.product.identity
    write_json(payload / "adapters/manifest.json", manifest)
    info = {
        **identities[0],
        "schema_version": 3,
        "architectures": {name: {**sdk, **backends[name]} for name, sdk in architectures.items()},
        "device_ub_bytes": read_device_ub_bytes(Path(identities[0]["cann_root"]), identities[0]["host_arch"]),
        "build_mode": "all" if args.all else "current",
        "variants": records,
        "artifact_version": (
            HELPERS.COMPONENT_VERSION if args.all else HELPERS.artifact_version(identities[0]["pta_version"])
        ),
        "requested_target_ids": [v["id"] for v in records],
        "reference_cann": identities[0].get("reference_cann"),
        "framework_lock_sha256": (
            MANIFEST.file_sha256(Path(os.environ["HP_BUILD_FRAMEWORK_LOCK"])) if args.all else None
        ),
    }
    info["complete_package"] = True
    if "components" in manifest:
        info.update({k: manifest[k] for k in ("components", "targets", "providers", "requires_comm")})
        info["artifact_version"] = args.product.version(info["artifact_version"])
    info["plan_fingerprint"] = json.loads((common.parent / "plan.json").read_text(encoding="utf-8"))["fingerprint"]
    info["python_requires_dist"] = args.product.python_dependencies
    info["native_sha256"] = {p.relative_to(payload).as_posix(): MANIFEST.file_sha256(p) for p in payload.rglob("*.so")}
    info["payload_sha256"] = _payload_hashes(payload)
    return payload, info


def package_wheel(python: Path, run: BuildContext, payload: Path, info: dict, transaction: SourceGuard) -> Path:
    """Validate the complete wheel and source state before atomically publishing its path."""
    env = FRAMEWORK.build_environment(python, isolated=run.isolated)
    env["HYPER_MULTICORE_NATIVE_OUTPUT_ROOT"] = str(payload)
    wheel_dir = payload.parent / "wheel"
    run.commands(
        [
            str(python),
            str(ROOT / "sdk/_build/distribution.py"),
            "-q",
            "build",
            "--build-base",
            str(payload.parent / "wheel-build"),
            "bdist_wheel",
            "--bdist-dir",
            str(payload.parent / "bdist"),
            "--dist-dir",
            str(wheel_dir),
        ],
        label="package-wheel",
        env=env,
    )
    # Selected distributions carry a local version and stay outside the public release pipeline.
    if info["build_mode"] == "all" and not info.get("components") and distribution_policy().repair_full_wheel:
        native = single_wheel(wheel_dir)
        wheel_dir = payload.parent / "manylinux"
        run.commands(
            [str(python), str(ROOT / "sdk/_build/pypi_wheel.py"), str(native), str(wheel_dir)],
            label="repair-wheel",
            env=env,
        )
        native.unlink()
    wheel = single_wheel(wheel_dir)
    with measured(run.events, "wheel-integrity-validation"):
        validate_wheel(wheel, payload, info)
    transaction.check_source()
    return wheel


def single_wheel(directory: Path) -> Path:
    """Select the one file produced by a build step in its private staging directory."""
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one wheel in {directory}")
    return wheels[0]


def publish_build_payload(payload: Path, run_id: str, transaction: SourceGuard) -> Path:
    """Expose a complete selected payload after the final source check."""
    selected = NATIVE.parent / "stage/hyper_multicore"
    if selected.parent.is_symlink() or selected.is_symlink():
        raise ValueError(f"Refusing redirected package stage: {selected}")
    selected.parent.mkdir(parents=True, exist_ok=True)
    candidate = selected.with_name(f".payload-{run_id}")
    shutil.copytree(payload, candidate)
    transaction.check_source()
    publish_payload(candidate, selected)
    return selected


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve source-check defaults without importing frameworks or reading the matrix."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--all", action="store_true",
                        help="Build every configured framework target; adapter concurrency follows --jobs")
    parser.add_argument("--ops", type=selection, metavar="NAME[,NAME...]",
                        help="Comma-separated training components")
    parser.add_argument("--soc-list", default=DEFAULT_SOC_LIST)
    parser.add_argument("--jobs", "--job", type=int, default=os.cpu_count(),
                        help="Compiler job budget, shared by concurrent adapters")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--tests", choices=("on", "off"),
                        help="Run lightweight build source checks (default: on with --all, otherwise off)")
    parser.add_argument("--native-only", action="store_true", help="Publish a complete package in build/stage only")
    args = parser.parse_args(argv)
    args.product = select(args.ops)
    args.tests = args.all if args.tests is None else args.tests == "on"
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        socs, args.architectures = resolve_soc_selection(args.soc_list)
    except ValueError as error:
        parser.error(str(error))
    args.soc_list = ",".join(socs)
    if platform.system() != "Linux":
        parser.error("Native builds require Linux/CANN/PTA")
    return args


def main() -> None:
    """Expose default local-framework builds and the explicit complete release matrix."""
    args = parse_arguments()
    load_module("context")  # Hooks may import the public types at module scope.
    try:
        HELPERS.validate_build_python()
    except ValueError as error:
        message(str(error), "ERROR")
        raise SystemExit(1) from None
    NATIVE.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    acquired = False
    publication = WORKSPACE.BuildOutputs(ROOT / "dist", NATIVE.parent / "stage/hyper_multicore")
    try:
        with WORKSPACE.build_lock(NATIVE, "all" if args.all else "current"):
            acquired = True
            run_locked_build(args, publication=publication)
    except KeyboardInterrupt:
        if publication.committed:
            message("Build committed; final lock maintenance cancelled. The new artifact is retained.", "WARN")
            return
        notice = (
            "Build cancelled before commit; dist contains no installable output"
            if acquired
            else "Cancelled while waiting for the build lock; the active build and its outputs are untouched"
        )
        message(notice, "WARN")
        raise SystemExit(130) from None
    except OSError as error:
        if publication.committed:
            message(f"Build committed; final lock maintenance failed: {error}. The new artifact is retained.", "WARN")
            return
        message(f"Build lock or output preparation failed: {error}", "ERROR")
        raise SystemExit(1) from None


def run_locked_build(args: argparse.Namespace, publication: WORKSPACE.BuildOutputs | None = None) -> None:
    """Only a locked real attempt owns output cleanup and its diagnostic transcript."""
    publication = publication or WORKSPACE.BuildOutputs(ROOT / "dist", NATIVE.parent / "stage/hyper_multicore")
    with publication:
        directory = WORKSPACE.prepare_logs(NATIVE)
        with CONSOLE.capture_log(directory / "build.log"):
            message(f"Build log: {directory / 'build.log'}")
            try:
                build(args, publication)
            except BaseException as error:
                if publication.committed:
                    message(f"Build committed; maintenance stopped: {error}. The new artifact is retained.", "WARN")
                    return
                level = "WARN" if isinstance(error, KeyboardInterrupt) else "ERROR"
                message(
                    f"Build failed before commit: {error}; dist and formal payload are cleared. "
                    f"Build log: {directory / 'build.log'}",
                    level,
                )
                if isinstance(error, KeyboardInterrupt):
                    raise
                raise SystemExit(1) from error


def framework_failure(identity: dict, args: argparse.Namespace, python: Path, error: RuntimeError) -> str:
    """Keep the real compiler diagnostic and an actionable C++20 retry command."""
    compiler = os.environ.get("HYPER_MULTICORE_FRAMEWORK_CXX", os.environ.get("CXX", "c++"))
    detail = (f"Framework build/load failed: Torch={identity['torch_version']}, PTA={identity['pta_version']}"
              f"; Python={python}; compiler={compiler}\n{error}")
    if re.search(r"C\+\+20.*(?:required|support)|cxx_std_20|(?:gnu|c)\+\+20.*(?:invalid|unrecognized)",
                 str(error), re.IGNORECASE):
        component = getattr(args, "ops", None)
        command = ["bash", "build.sh", *(["--all"] if args.all else []),
                   *(["--ops", component] if component else []),
                   "--soc-list", args.soc_list, "--jobs", str(args.jobs),
                   "--tests", "on" if args.tests else "off"]
        detail += (
            "\nThis Torch requires final C++20 (__cplusplus >= 202002L). Select a compiler compatible with its headers."
            "\nRetry from the source root, replacing the compiler path:"
            f"\n  HYPER_MULTICORE_FRAMEWORK_CXX=/path/to/compatible/g++ {shlex.join(command)}"
            "\nThe override affects framework adapters only; keep the CANN vendor/SDK/ops toolchain unchanged.")
    return detail

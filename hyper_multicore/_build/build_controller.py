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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from functools import partial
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
import threading
import time
from . import artifacts as HELPERS, framework_environments as FRAMEWORK
from . import native_cache, vendor_cache as VENDOR
from . import command_runner as CONSOLE, build_workspace as WORKSPACE
from ._bootstrap import load_module
from .command_runner import message
from .build_utils import atomic_json as write_json, measured, version_label
from .build_state import BuildContext, BuildResult, PreparedFramework
from .artifacts import _payload_hashes, _source_identity
from .soc_selection import (
    ARCHITECTURES, DEFAULT_SOC_LIST, operator_bases, read_device_ub_bytes,
    resolve_operator_profile, resolve_soc_selection,
)
from .build_publication import SourceGuard, publish_wheel, publish_payload, validate_elf, validate_wheel

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "build/native"
HOT_REPLICA_BUILD_SCRIPT = "hyper_multicore/modules/mega_moe/hot_replica/build.py"

MANIFEST = load_module("native_manifest")


def run_tasks(run: BuildContext, tasks: list[Callable], workers: int) -> list:
    """Run independent build steps, cancelling peers on failure and returning results in input order."""
    if workers == 1 or len(tasks) < 2:
        return [task() for task in tasks]
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="native")
    try:
        futures = [pool.submit(task) for task in tasks]
        for future in as_completed(futures):
            future.result()
        return [future.result() for future in futures]
    except BaseException as error:
        run.commands.cancel(error)
        raise run.commands.failure or error
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def probe_identity(
    python: Path, socs: str, run: BuildContext, *,
    source: dict | None = None, expected: dict[str, str] | None = None, python_abi: dict | None = None,
) -> PreparedFramework:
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
    label = f"probe-{python.parent.parent.name}"
    result = run.commands(
        [
            str(python),
            "-c",
            code,
            str(ROOT / "hyper_multicore/_build/artifacts.py"),
            str(ROOT),
            socs,
            json.dumps(source),
            json.dumps(expected or {}),
            json.dumps((python_abi or FRAMEWORK.python_identity()) if expected else None),
        ],
        label=label,
        env=FRAMEWORK.build_environment(python, isolated=run.isolated),
        capture=True,
    )
    data = json.loads(result)
    run.commands.add_event({"stage": "framework-identity", "probe": label, "identity_timings": data["timings"]})
    identity = data["identity"]
    identity["torch_release"] = MANIFEST.release(identity["torch_version"])
    identity["pta_release"] = MANIFEST.release(identity["pta_version"])
    return PreparedFramework(python, identity, data["packages"])


def adapter_environment(python: Path, *, isolated: bool = False) -> dict[str, str]:
    """Allow newer framework compilers without changing the CANN vendor toolchain."""
    env = FRAMEWORK.build_environment(python, isolated=isolated)
    if "HYPER_MULTICORE_FRAMEWORK_CXX" in env:
        env["CXX"] = env["HYPER_MULTICORE_FRAMEWORK_CXX"]
    return env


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
    architectures = sorted({str(sdk["npu_arch"]) for sdk in sdks.values()})
    definitions = [
        f"-DHP_OPERATORS={';'.join(args.operators)}",
        f"-DHP_ROUTE_SORT_HEADERS={common.parent / 'route-sort-headers'}",
        f"-DHP_MULTICORE_VENDOR_ROOT={common / 'lib/vendors/hyper_multicore_nn'}",
        f"-DHP_MULTICORE_NPU_ARCHS={';'.join(architectures)}",
    ]
    compile_adapter(python, directory / "torch", payload, "torch", definitions, args, run, env, identifier)
    validate_elf(payload / "libhyper_multicore_torch.so", identity["host_arch"], run.commands, env)

    def build_backend(backend: str, budget: int) -> dict:
        """Keep CMake, CTest, loader processes and linker search paths local to this backend."""
        sdk = sdks[backend]
        selected = copy(args)
        selected.jobs = budget
        selected_env = shmem_environment(env, common, sdk)
        output = payload / "shmem" / backend
        compile_adapter(python, directory / "shmem" / backend, output, "shmem",
                        [f"-DSHMEM_OPS_LIB={common / sdk['shmem_root'] / 'libhyper_multicore_shmem_ops.so'}",
                         f"-DHP_SHMEM_SOC_TYPE={sdk['sdk_soc_type']}"],
                        selected, run, selected_env, identifier + "-" + backend)
        extra_paths = {}
        planner = None
        replica_target = MANIFEST.HOT_REPLICA_BF16_TARGETS.get(backend)
        if replica_target is not None and backend in replica_backends(args):
            with run.commands.scope("HotReplica"):
                replica_output = output / "hot_replica"
                device_root = common / f"shmem/lib/{backend}/hot_replica"
                standard = (directory / "torch/torch_cxx_standard.txt").read_text().strip()
                run.commands(
                    [str(python), str(ROOT / HOT_REPLICA_BUILD_SCRIPT), "--phase", "adapter",
                     "--device-root", str(device_root),
                     "--sdk-root", str(Path(sdk["install_root"]) / "shmem"), "--cxx-standard", standard,
                     "--output-dir", str(replica_output)],
                    label=f"compile-{identifier}-hot_replica-{backend}", env=selected_env)
                link_env = {**selected_env, "LD_LIBRARY_PATH": os.pathsep.join(
                    [str(replica_output), str(device_root),
                     selected_env.get("LD_LIBRARY_PATH", "")])}
                validate_elf(replica_output / "_hot_replica_shared_bridge.so", identity["host_arch"],
                             run.commands, link_env)
                planner = common / MANIFEST.HOT_REPLICA_HOST_PLANNER
                extra_paths[replica_target[1]] = MANIFEST.hot_replica_bf16_paths(identifier, backend)
        with run.commands.scope("Load"):
            load_backend(python, payload, common, sdk, backend, run, selected_env, identifier, planner)
        validate_elf(output / "hyper_multicore_shmem_torch.so", identity["host_arch"], run.commands, selected_env)
        return extra_paths

    def backend_slot(backends: list[str], budget: int) -> dict:
        """Build only the backends assigned to this compiler budget."""
        built = {}
        for name in backends:
            with run.commands.scope(f"{identifier} / {name}"):
                built.update(build_backend(name, budget))
        return built

    budgets = compiler_budgets(len(sdks), args.jobs)
    tasks = [partial(backend_slot, list(sdks)[slot::len(budgets)], jobs) for slot, jobs in enumerate(budgets)]
    for additions in run_tasks(run, tasks, len(budgets)):
        paths.update(additions)
    record = {**identity, **paths, "id": identifier,
              "native_build_identity": {k: identity[k] for k in ("build_commit", "source_sha256", "build_fingerprint")}}
    write_json(directory / "identity.json", record)
    run.commands.add_event({"stage": "adapter", "pta_version": identity["pta_version"],
                           "architectures": list(sdks), "compiled": True, "compiler_jobs": args.jobs})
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
    source = "hyper_multicore/shmem/ccsrc" if kind == "shmem" else "hyper_multicore/torch"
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
                 run: BuildContext, env: dict[str, str], identifier: str, planner: Path | None) -> None:
    """Validate each dependency chain in a separate process without device initialization."""
    code = (
        "import ctypes,importlib.util,sys,torch,torch_npu; "
        "handles=[ctypes.CDLL(path,mode=ctypes.RTLD_LOCAL) for path in sys.argv[1:4]]; "
        "torch.ops.load_library(sys.argv[4]); "
        "spec=importlib.util.spec_from_file_location('hyper_multicore_shmem_torch',sys.argv[5]); "
        "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
        "assert module._debug_state()['backend_soc_type']==sys.argv[6], 'SHMEM backend mismatch'\n"
        "if sys.argv[7]:\n"
        "    sys.path.insert(0, sys.argv[8])\n"
        "    from pathlib import Path\n"
        "    from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import load_replica_planner\n"
        "    load_replica_planner(Path(sys.argv[7]))\n"
    )
    root = common / sdk["shmem_root"]
    run.commands([str(python), "-c", code, *[str(root / path) for path in MANIFEST.SHMEM_DEPENDENCIES],
                  str(payload / "libhyper_multicore_torch.so"),
                  str(payload / "shmem" / backend / "hyper_multicore_shmem_torch.so"), sdk["sdk_soc_type"],
                  str(planner) if planner is not None else "", str(ROOT)],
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
    transaction = SourceGuard(ROOT)
    result = _build(args, run, transaction)
    transaction.check_source()
    publication.committed = True
    finish_maintenance(args, run, result)
    return result.payload


def _build(args, run: BuildContext, transaction: SourceGuard) -> BuildResult:
    """Compile shared resources and each framework variant from fresh workspaces."""
    started = time.monotonic()
    if args.tests:
        checks = ROOT / "tests/ut/build/check_build.py"
        if not checks.is_file():
            raise FileNotFoundError(f"Build source checks are missing: {checks}; use a complete source checkout")
        with measured(run.events, "build-source-checks"):
            run.commands([sys.executable, str(checks)], label="build-source-checks")
    validate_toolchain()
    run_id = run.run_id
    pythons, payload, info, records = prepare_native(args, run, transaction)
    transaction.check_source()
    wheel = None if args.native_only else package_wheel(pythons[0], run, payload, info, transaction)
    transaction.check_source()
    if wheel is not None:
        output_dir = ROOT / "dist"
        if info.get("operator_profile", "full") != "full":
            output_dir = output_dir / "selected"
            output_dir.mkdir()
        destination = output_dir / wheel.name
        publish_wheel(wheel, destination)
        message(f"Wheel: {destination}")
        message(f"SHA256: {MANIFEST.file_sha256(destination)}")
    selected = publish_build_payload(payload, run_id, transaction)
    transaction.check_source()
    message(f"Published payload: {selected}; PTA adapters: {', '.join(r['pta_version'] for r in records)}")
    return BuildResult(selected, pythons, len(records), started)


def operator_profile(args: argparse.Namespace) -> str:
    """Use the same operator selection at compilation, reuse and packaging."""
    return args.operator_profile


def replica_backends(args: argparse.Namespace) -> list[str]:
    """MXFP8 also uses the arch35 HotReplica bridge to probe MTE peers."""
    socs = args.soc_list.split(",")
    return [name for name, (soc, _) in MANIFEST.HOT_REPLICA_BF16_TARGETS.items()
            if soc in socs and ("hyper_mega_moe" in args.operators
                                or (name == "arch35" and "hyper_mega_moe_mxfp8" in args.operators))]


def restore_native(
    args: argparse.Namespace, run: BuildContext, python: Path, identity: dict,
) -> tuple[Path, dict] | None:
    """Local-framework builds may reuse binaries, never the Python package or wheel."""
    if not getattr(args, "native_cache", None):
        return None
    profile = operator_profile(args)
    cache = native_cache.private_directory(args.native_cache)
    key = native_cache.cache_key(ROOT, identity, profile)
    if key is None:
        return None
    run.cache_slot = cache / key
    payload = NATIVE / "staging" / run.run_id / "hyper_multicore"
    payload.parent.mkdir(parents=True, exist_ok=True)
    with measured(run.events, "native-cache-lookup"):
        info = None if args.clean else native_cache.restore(run.cache_slot, payload, identity, profile)
    run.cache_hit = info is not None
    message(f"Native snapshot {run.cache_slot.name[:16]}: {'hit' if run.cache_hit else 'miss'}")
    if not run.cache_hit:
        return None
    adapter, = info["variants"]
    for name, sdk in info["architectures"].items():
        env = shmem_environment(adapter_environment(python), payload, sdk)
        planner = payload / MANIFEST.HOT_REPLICA_HOST_PLANNER
        load_backend(python, payload / "adapters" / adapter["id"], payload, sdk, name, run, env,
                     adapter["id"], planner if planner.is_file() else None)
    return payload, info


def prepare_native(args: argparse.Namespace, run: BuildContext, transaction: SourceGuard) -> tuple:
    """Overlap independent CANN and matrix work. Local builds must check the snapshot first."""
    def frameworks() -> tuple:
        """Resolve verified Python environments in matrix order."""
        with measured(run.events, "framework-preparation"):
            return prepare_frameworks(args, run)

    def resources() -> tuple:
        """Use the caller interpreter, independently of the target frameworks."""
        with measured(run.events, "common-compilation"):
            return build_common(args, run, Path(sys.executable).absolute())

    if args.all:
        (_, pythons, identities), (common, sdk) = run_tasks(run, [frameworks, resources], min(args.jobs, 2))
    else:
        _, pythons, identities = frameworks()
        restored = restore_native(args, run, pythons[0], identities[0])
        if restored is not None:
            payload, info = restored
            return pythons, payload, info, info["variants"]
        common, sdk = resources()
    transaction.check_source()
    with measured(run.events, "adapter-phase"):
        outputs, records = build_adapters(args, run, pythons, identities, common, sdk, transaction)
    with measured(run.events, "payload-assembly-validation"):
        payload, info = assemble_payload(args, run.run_id, identities, outputs, records, common, sdk)
    if run.vendor_requests:
        info["vendor_sources"] = [{k: r[k] for k in ("soc", "origin", "reused")} for r in run.vendor_requests]
        write_json(payload / "build_info.json", info)
    return pythons, payload, info, records


def finish_maintenance(args: argparse.Namespace, run: BuildContext, result: BuildResult) -> None:
    """The artifact transaction committed; reclamation can no longer invalidate its result."""
    pythons, frameworks, started = result.pythons, result.frameworks, result.started
    maintenance_started = time.monotonic()
    try:
        if run.cache_slot and not run.cache_hit:
            native_cache.publish(run.cache_slot, result.payload)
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
    config = ROOT / "hyper_multicore/_build/frameworks.lock.json"
    targets = FRAMEWORK.load_targets(config, package_wheel=not args.native_only) if args.all else []
    base = Path(sys.executable).absolute()
    mode = f"full framework matrix: {len(targets)} targets" if args.all else "locally installed framework"
    message(f"Building {mode}; Python cp{sys.version_info.major}{sys.version_info.minor}, "
            f"{platform.machine()}, SoC {args.soc_list}, jobs {args.jobs}")
    source = _source_identity(ROOT)
    if args.all:
        reference = json.loads(config.read_text()).get("reference_cann")
        report_cann_reference(reference, HELPERS.cann_identity(Path(os.environ["ASCEND_HOME_PATH"]))["cann_version"])
        prepared = prepare_matrix_environments(targets, run, base, args, source)
        pythons = [item.python for item in prepared]
        identities = [item.identity for item in prepared]
        for item in prepared:
            item.identity["reference_cann"] = reference
            environment = json.loads((item.python.parent.parent / "ready.json").read_text())
            item.identity["framework_environment"] = {
                "request": environment["request"],
                "installed_packages": item.packages,
                "installation": environment.get("installation"),
            }
    else:
        report_local_framework(base)
        pythons = [base]
        identities = [probe_identity(base, args.soc_list, run, source=source).identity]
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
    targets: list[dict], run: BuildContext, base: Path, args: argparse.Namespace, source: dict,
) -> list[PreparedFramework]:
    """Bound concurrent downloads and framework imports in distinct target directories."""
    # CPython can expose a partially initialized sysconfig on concurrent first reads.
    python_abi = FRAMEWORK.python_identity()
    workers = min(len(targets), max(1, args.jobs // 4), 3)
    message(f"Framework environment storage: {FRAMEWORK.environment_directory(NATIVE)}; workers {workers}")

    def prepare(index: int, target: dict) -> PreparedFramework:
        """Bind one environment to its own verification result."""
        def collect(python: Path, expected: dict[str, str]) -> list:
            """Return installed packages to the environment verifier."""
            nonlocal result
            result = probe_identity(python, args.soc_list, run, source=source, expected=expected, python_abi=python_abi)
            return result.packages

        result = None
        message(f"Environment {index}/{len(targets)}: Torch {target['torch_version']}, "
                f"PTA {target['pta_build_version']}")
        FRAMEWORK.prepare_environment(target, NATIVE, run.commands, base, identity_probe=collect, python_abi=python_abi)
        return result

    tasks = [partial(prepare, index, target) for index, target in enumerate(targets, 1)]
    return run_tasks(run, tasks, workers)


def build_progress_summary(args: argparse.Namespace, run: BuildContext, frameworks: int, elapsed: float) -> None:
    """Report actual work instead of cross-build cache decisions."""
    action = "reused" if run.cache_hit else "built"
    message(f"Build succeeded in {elapsed:.1f}s; {action} common resources and {frameworks} framework variants")
    if run.vendor_requests:
        reused = sum(r["reused"] for r in run.vendor_requests)
        message(f"Vendor snapshots: reused {reused}, compiled {len(run.vendor_requests) - reused}; SDK/ops rebuilt")
    if args.all:
        created = sum(event.get("stage", "").startswith("venv-") for event in run.events)
        message(f"Framework environments: created {created}, reused {frameworks - created}")
    message(f"Build log: {run.directory / 'build.log'}")


def read_sdk_handoff(path: Path, architectures: dict) -> dict:
    """Validate the SDKs against the requested SoCs before starting any device tasks."""
    sdks = json.loads(path.read_text())["architectures"]
    if set(sdks) != set(architectures):
        raise ValueError("SHMEM SDK backends do not match the requested SoCs")
    for name, socs in architectures.items():
        sdk = sdks[name]
        if sdk["sdk_soc_type"] != ARCHITECTURES[name]["sdk_soc_type"] or sdk["soc_list"] != socs:
            raise ValueError(f"SHMEM SDK backend {name} does not match {socs}")
        sdk.update(**ARCHITECTURES[name], shmem_root=f"shmem/lib/{name}",
                   kernel_root=f"lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/kernel/{name}")
    return sdks


def build_common(args: argparse.Namespace, run: BuildContext, python: Path) -> tuple[Path, dict[str, dict]]:
    """Use caller CANN tools for SDK/ops and cached vendor resources in either mode."""
    directory = NATIVE / "common" / WORKSPACE.safe_component(platform.machine())
    WORKSPACE.reset_workspace(directory, ROOT)
    common = directory / "payload"
    env = FRAMEWORK.cann_tool_environment(python, isolated=False)
    message(f"Common CANN tools: Python {python}; using caller environment")
    env.update(PYTHON_BIN=str(python), HP_NATIVE_STAGE="common", HP_COMPONENT_ROOT=str(common),
               HP_NATIVE_WORK_ROOT=str(directory / "work"), HP_SHMEM_WORK_ROOT=str(NATIVE / "sdk" / platform.machine()),
               HP_SHMEM_HANDOFF=str(directory / "sdk.json"))
    origin = _source_identity(ROOT)
    if getattr(args, "native_cache", None):
        env["HP_LOCKED_SOURCE_CACHE"] = str(args.native_cache / "deps")
    else:
        env.pop("HP_LOCKED_SOURCE_CACHE", None)
    env["HP_OPERATORS"] = ",".join(args.operators)
    env.update(HP_VENDOR_CACHE_ROOT=str(NATIVE), HP_VENDOR_ORIGIN=json.dumps(origin))
    if getattr(args, "clean", False):
        env["HP_VENDOR_CACHE_CLEAN"] = "1"
    else:
        env.pop("HP_VENDOR_CACHE_CLEAN", None)
    command = ["bash", str(ROOT / "hyper_multicore/build.sh"), "--stage-only",
               "--soc-list", args.soc_list]
    prepared = json.loads(run.commands(command + ["--phase", "prepare", "--jobs", str(args.jobs)],
                                       label="common-prepare", env=env, capture=True))
    sdks = read_sdk_handoff(directory / "sdk.json", args.architectures)
    env.update(HP_OPS_NN_SOURCE=prepared["ops_nn_source"],
               HP_OPS_TRANSFORMER_SOURCE=prepared["ops_transformer_source"],
               HP_OPS_TENSOR_SOURCE=prepared.get("ops_tensor_source", ""),
               HP_VENDOR_HOST_IDENTITY=prepared["host_input_identity"])

    def vendor_payload(jobs: int) -> None:
        """Finish all vendor writes and validation before merging staged replica kernels."""
        build_vendors(command, prepared["pending"], jobs, run, env)
        finish_vendor_payload(command, sdks, common, run, env, python)

    replicas = replica_backends(args)
    if args.all and args.jobs >= 8 and prepared["pending"] and replicas:
        # The merge scans the entire payload. Keep independent outputs outside it until the scan finishes.
        staged = {name: directory / "work" / "replica" / name for name in replicas}
        run_tasks(run, [partial(vendor_payload, args.jobs - 1),
                        partial(build_replica_devices, staged, sdks, common, env, run, python)], 2)
        for name, output in staged.items():
            output.rename(common / sdks[name]["shmem_root"] / "hot_replica")
    else:
        vendor_payload(args.jobs)
        outputs = {name: common / sdks[name]["shmem_root"] / "hot_replica" for name in replicas}
        build_replica_devices(outputs, sdks, common, env, run, python)
    run.commands.add_event({"stage": "common", "compiled": True, "socs": args.soc_list})
    return common, sdks


def finish_vendor_payload(command: list[str], sdks: dict, common: Path, run: BuildContext,
                          env: dict, python: Path) -> None:
    """Merge validated vendor outputs and record the selected snapshots."""
    directory = common.parent
    operators = env["HP_OPERATORS"].split(",")
    if "arch35" in sdks and any(name.startswith("hyper_mega_moe") for name in operators):
        run.commands([str(python), str(ROOT / "hyper_multicore/_build/assemble_multicore_source.py"),
                      "--route-sort-headers", "--ops-transformer-source", env["HP_OPS_TRANSFORMER_SOURCE"],
                      "--work-dir", str(directory / "route-sort-headers")], label="route-sort-headers", env=env)
    run.commands(command + ["--phase", "merge"], label="common-merge", env=env)
    if "arch35" in sdks and "hyper_mega_moe_mxfp8" in operators:
        tiler = common / HELPERS.TYPED_MXFP8_TILER_LIBRARY
        run.commands(["bash", str(ROOT / "scripts/build_qbmm_tiling.sh"), str(tiler)],
                     label="compile-mxfp8-host-tiler", env=env)
        validate_elf(tiler, platform.machine(), run.commands, env)
    run.vendor_requests = [json.loads(p.read_text())
                           for p in sorted((directory / "work").glob("vendor-request-*.json"))]
    for request in run.vendor_requests:
        run.commands.add_event({"stage": "vendor", **{k: request[k] for k in
                          ("soc", "reused", "lookup_seconds", "compile_seconds") if k in request}})


def build_replica_devices(outputs: dict[str, Path], sdks: dict, common: Path, env: dict,
                          run: BuildContext, python: Path) -> None:
    """Compile one device at a time using the SDK handoff, independently of the vendor sources."""
    for backend, replica_output in outputs.items():
        sdk = sdks[backend]
        replica_env = shmem_environment(env, common, sdk)
        run.commands([str(python), str(ROOT / HOT_REPLICA_BUILD_SCRIPT), "--phase", "common",
                      "--npu-arch", str(sdk["npu_arch"]),
                      "--sdk-root", str(Path(sdk["install_root"]) / "shmem"),
                      "--output-dir", str(replica_output)],
                     label=f"compile-hot_replica-device-{backend}", env=replica_env)
        validate_elf(replica_output / "libhmc_hot_replica_kernels.so", platform.machine(), run.commands, replica_env)


def build_shared_host_planner(
    python: Path, host_arch: str, args: argparse.Namespace, run: BuildContext, common: Path,
) -> None:
    """Build the Python ABI extension once for the entire wheel."""
    if not replica_backends(args):
        return
    planner = common / MANIFEST.HOT_REPLICA_HOST_PLANNER
    env = adapter_environment(python, isolated=run.isolated)
    run.commands([str(python), str(ROOT / HOT_REPLICA_BUILD_SCRIPT),
                  "--phase", "planner", "--output-dir", str(planner.parent)],
                 label="compile-shared-hot_replica-planner", env=env)
    validate_elf(planner, host_arch, run.commands, env)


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

    tasks = [partial(compile_slot, pending[slot::len(budgets)], budget) for slot, budget in enumerate(budgets)]
    run_tasks(run, tasks, len(budgets))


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

    run_tasks(run, [partial(slot, jobs) for jobs in budgets], len(budgets))
    return results


def build_adapters(
    args: argparse.Namespace, run: BuildContext, pythons: list[Path],
    identities: list[dict], common: Path, sdk: dict[str, dict], transaction: SourceGuard,
) -> tuple[list[Path], list[dict]]:
    """Compile framework variants within the shared job budget and preserve matrix order."""
    build_shared_host_planner(pythons[0], identities[0]["host_arch"], args, run, common)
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
    backends = {
        name: {k: sdk[k] for k in ("shmem_root", "kernel_root", "npu_arch", "sdk_soc_type", "soc_list")}
        for name, sdk in architectures.items()
    }
    if "arch22" in replica_backends(args):
        backends["arch22"]["capabilities"] = {"bf16_replica_partials": True, "bf16_pull_runtime_rows": True}
    manifest = {
        "schema_version": 2,
        "architectures": backends,
        "python_abi": identities[0]["python_abi"],
        "host_arch": identities[0]["host_arch"],
        "variants": [
            {k: record[k] for k in
             ("id", "torch_release", "pta_release", "torch_cxx11_abi", "torch_so", "shmem_so",
              *(key for _, key in MANIFEST.HOT_REPLICA_BF16_TARGETS.values())) if k in record}
            for record in records
        ],
        "validated_runtime_pairs": [],
        "known_runtime_issues": [],
    }
    write_json(payload / "adapters/manifest.json", manifest)
    info = {
        **identities[0],
        "schema_version": 3,
        "architectures": {name: {**sdk, **backends[name]} for name, sdk in architectures.items()},
        "device_ub_bytes": read_device_ub_bytes(Path(identities[0]["cann_root"]), identities[0]["host_arch"]),
        "build_mode": "all" if args.all else "current",
        "operator_profile": operator_profile(args),
        "operators": list(args.operators),
        "variants": records,
        "artifact_version": (
            HELPERS.COMPONENT_VERSION if args.all
            else HELPERS.artifact_version(identities[0]["pta_version"], operator_profile(args), args.soc_list)
        ),
        "requested_target_ids": [v["id"] for v in records],
        "reference_cann": identities[0].get("reference_cann"),
        "framework_lock_sha256": (
            MANIFEST.file_sha256(ROOT / "hyper_multicore/_build/frameworks.lock.json") if args.all else None
        ),
    }
    info["native_sha256"] = {p.relative_to(payload).as_posix(): MANIFEST.file_sha256(p) for p in payload.rglob("*.so")}
    info["payload_sha256"] = _payload_hashes(payload)
    HELPERS.validate_payload(payload, info)
    write_json(payload / "build_info.json", info)
    return payload, info


def package_wheel(python: Path, run: BuildContext, payload: Path, info: dict, transaction: SourceGuard) -> Path:
    """Validate the complete wheel and source state before atomically publishing its path."""
    env = FRAMEWORK.build_environment(python, isolated=run.isolated)
    env["HYPER_MULTICORE_NATIVE_OUTPUT_ROOT"] = str(payload)
    wheel_dir = payload.parent / "wheel"
    run.commands(
        [
            str(python),
            "setup.py",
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
    if info["build_mode"] == "all":
        native = single_wheel(wheel_dir)
        wheel_dir = payload.parent / "manylinux"
        run.commands(
            [str(python), str(ROOT / "hyper_multicore/_build/pypi_wheel.py"), str(native), str(wheel_dir)],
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
    selected = NATIVE / "payload/hyper_multicore"
    selected.parent.mkdir(parents=True, exist_ok=True)
    candidate = selected.with_name(f".payload-{run_id}")
    shutil.copytree(payload, candidate)
    transaction.check_source()
    publish_payload(candidate, selected)
    return selected


def _resolve_selection(args: argparse.Namespace) -> None:
    """Normalize SoCs before resolving the compatibility alias and selected operator set."""
    if args.all and (args.native_cache or args.a5_megamoe or args.ops is not None):
        raise ValueError("--all cannot be combined with --native-cache, --ops or --a5-megamoe")
    if args.soc_list is None:
        args.soc_list = "ascend950" if args.a5_megamoe else DEFAULT_SOC_LIST
    socs, args.architectures = resolve_soc_selection(args.soc_list)
    if args.a5_megamoe and (args.ops is not None or socs != ["ascend950"]):
        raise ValueError("--a5-megamoe requires ascend950 and cannot be combined with --ops")
    args.soc_list = ",".join(socs)
    args.operator_profile = resolve_operator_profile(socs, "megamoe" if args.a5_megamoe else args.ops)
    args.operators = operator_bases(args.operator_profile)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve source-check defaults without importing frameworks or reading the matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="Build every configured framework target; adapter concurrency follows --jobs")
    parser.add_argument("--soc-list")
    parser.add_argument("--ops", help="Comma-separated megamoe, megamoe-bf16, megamoe-mxfp8, megamhc or megagate")
    parser.add_argument("--a5-megamoe", action="store_true",
                        help="Build only MegaMoE operators for ascend950 with the installed framework")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(),
                        help="Compiler job budget, shared by concurrent adapters")
    parser.add_argument("--native-cache", type=Path,
                        help="Private absolute directory for shared native snapshots (installed framework only)")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--tests", choices=("on", "off"),
                        help="Run lightweight build source checks (default: on with --all, otherwise off)")
    parser.add_argument("--native-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.tests = args.all if args.tests is None else args.tests == "on"
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        _resolve_selection(args)
        if args.native_cache:
            native_cache.private_directory(args.native_cache)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if platform.system() != "Linux":
        parser.error("Native builds require Linux/CANN/PTA")
    return args


def main() -> None:
    """Expose default local-framework builds and the explicit complete release matrix."""
    args = parse_arguments()
    try:
        HELPERS.validate_build_python()
    except ValueError as error:
        message(str(error), "ERROR")
        raise SystemExit(1) from None
    NATIVE.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    acquired = False
    publication = WORKSPACE.BuildOutputs(ROOT / "dist", NATIVE / "payload/hyper_multicore")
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
    publication = publication or WORKSPACE.BuildOutputs(ROOT / "dist", NATIVE / "payload/hyper_multicore")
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
        command = ["bash", "build.sh", *(["--all"] if args.all else []),
                   "--soc-list", args.soc_list, "--jobs", str(args.jobs),
                   "--tests", "on" if args.tests else "off"]
        if args.a5_megamoe:
            command.append("--a5-megamoe")
        elif args.ops:
            command.extend(["--ops", args.ops])
        if args.native_cache:
            command.extend(["--native-cache", str(args.native_cache)])
        detail += (
            "\nThis Torch requires final C++20 (__cplusplus >= 202002L). Select a compiler compatible with its headers."
            "\nRetry from the source root, replacing the compiler path:"
            f"\n  HYPER_MULTICORE_FRAMEWORK_CXX=/path/to/compatible/g++ {shlex.join(command)}"
            "\nThe override affects framework adapters only; keep the CANN vendor/SDK/ops toolchain unchanged.")
    return detail

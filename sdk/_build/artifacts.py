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
"""Build-time artifact identity and payload validation; no runtime package import."""

from __future__ import annotations
import argparse
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import time
from contextlib import contextmanager
from collections.abc import Iterator
from types import ModuleType
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from packaging.utils import canonicalize_name
from ._bootstrap import load_module
from .products import OPERATORS, Product, build_inputs, from_metadata, full_product, release_metadata
from .build_utils import version_label
from .soc_selection import DEFAULT_SOC_LIST, SOC_ARCHITECTURES, SUPPORTED_SOCS

COMPONENT_VERSION, PYTHON_REQUIRES = release_metadata()
_MANIFEST = load_module("native_manifest")
REQUIRED_LIBRARIES = (
    "lib/vendors/hyper_multicore_nn/op_api/lib/libcust_opapi.so",
)


def artifact_version(pta_version: str) -> str:
    """Return the component version tagged with the actual PTA distribution version.

    Args:
        pta_version: Full installed torch-npu version, preserving post releases.

    Returns:
        Component version with a safe local label; the original PTA version remains in metadata.
    """
    return str(Version(f"{COMPONENT_VERSION}+pt.{version_label(pta_version)}"))


def torch_op_plugin_version(torch_root: Path) -> str:
    """Read the compiled Torch interface version independently of its distribution label."""
    header = torch_root / "include/torch/csrc/api/include/torch/version.h"
    contents = header.read_text()
    if re.search(r"^#include <torch/headeronly/version.h>", contents, re.MULTILINE):
        header = torch_root / "include/torch/headeronly/version.h"
        contents = header.read_text()
    numbers = []
    for component in ("MAJOR", "MINOR"):
        values = re.findall(rf"^#define TORCH_VERSION_{component} ([0-9]+)", contents, re.MULTILINE)
        if len(values) != 1:
            raise RuntimeError(f"Missing or ambiguous Torch {component} definition in {header}")
        numbers.append(values[0])
    return f"V{numbers[0]}R{numbers[1]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_files(root: Path, components: tuple[str, ...] | None = None) -> Iterator[Path]:
    """Share the selected operator roots between provenance and publication guards."""
    selected = full_product().components if components is None else components
    operators = [f"operators/{name}" for name in selected]
    declared = build_inputs()
    for name in declared.get("source_files", ()):
        path = root / name
        if path.is_file():
            yield path
    for directory in ("sdk", *declared.get("source_dirs", ()), *operators):
        for path in sorted((root / directory).rglob("*")):
            parts = path.relative_to(root).parts
            if parts[:2] in {("sdk", "build"), ("sdk", "dist")}:
                continue
            if any(part in {"__pycache__", ".pytest_cache", ".git"} or part.endswith(".egg-info")
                   for part in parts):
                continue
            if path.is_file():
                yield path


def checkout_commit(root: Path) -> str | None:
    """Read the checkout revision without inheriting an enclosing repository."""
    if not (root / ".git").exists():
        return None
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=False, capture_output=True)
    return result.stdout.decode().strip() if result.returncode == 0 else None


def _source_identity(root: Path, components: tuple[str, ...] | None = None) -> dict:
    """Hash build inputs and record the checkout commit."""
    # Component-declared inputs can be extensionless or use private suffixes.
    # Use the publication guard's complete inventory, including SDK assets.
    inputs = {path.relative_to(root).as_posix(): _sha256(path) for path in source_files(root, components)}
    return {
        "build_commit": checkout_commit(root),
        "source_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    }


@contextmanager
def identity_phase(timings: dict[str, float], name: str) -> Iterator[None]:
    """Diagnostic timings never enter artifact fingerprints."""
    started = time.monotonic()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + time.monotonic() - started


def verify_package_versions(expected: dict, timings: dict) -> None:
    """Check recorded matrix packages without imposing local release requirements."""
    with identity_phase(timings, "package_versions"):
        actual = {name: metadata.version(name) for name in expected}
        if actual != expected:
            raise RuntimeError(f"Framework environment changed: {actual!r} != {expected!r}")


def validate_build_python() -> None:
    """Reject unsupported interpreters before preparing native dependencies."""
    version = ".".join(map(str, sys.version_info[:2]))
    if version not in SpecifierSet(PYTHON_REQUIRES):
        raise ValueError(f"Native builds require Python {PYTHON_REQUIRES}; found {version}")


def build_identity(root: Path, soc_list: str, *, source: dict | None = None, timings: dict[str, float] | None = None,
                   expected_versions: dict | None = None) -> dict:
    """Record the installed framework and actual build inputs without cache certification."""
    timings = {} if timings is None else timings
    validate_build_python()
    verify_package_versions(expected_versions or {}, timings)
    pta = _MANIFEST.framework_package("torch_npu")
    with identity_phase(timings, "framework_import"):
        torch = import_module("torch")
    with identity_phase(timings, "source_identity"):
        source = _source_identity(root) if source is None else source
    info = identity_metadata(root, soc_list, torch, str(getattr(torch, "__version__", "unknown")),
                             pta["version"], source)
    info["framework_locations"] = {"torch": str(Path(torch.__file__).resolve().parent), "torch_npu": pta["root"]}
    info["build_fingerprint"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info


def cann_identity(cann_root: Path) -> dict:
    """Record local toolkit facts without requiring a particular version or version file."""
    cann_version = cann_root / "opp/version.info"
    contents = cann_version.read_text() if cann_version.is_file() else ""
    versions = [line.partition("=")[2].strip() for line in contents.splitlines()
                if line.partition("=")[0].strip() == "Version"]
    return {
        "cann_root": str(cann_root.resolve()),
        "cann_version": ", ".join(versions) or "unknown",
        "cann_version_info": contents,
        "cann_version_sha256": _sha256(cann_version) if cann_version.is_file() else None,
    }


def identity_metadata(root: Path, soc_list: str, torch: ModuleType, torch_version: str,
                      pta_version: str, source: dict) -> dict:
    """Describe the caller's framework, CANN and selected SoCs without probing devices."""
    return {
        "schema_version": 1,
        "component_version": COMPONENT_VERSION,
        "artifact_version": artifact_version(pta_version),
        "pta_version": pta_version,
        "torch_version": torch_version,
        "op_plugin_version": torch_op_plugin_version(Path(torch.__file__).resolve().parent),
        "torch_commit": getattr(torch.version, "git_version", None),
        "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
        "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
        "host_arch": platform.machine(),
        "soc_list": soc_list.split(","),
        **cann_identity(Path(os.environ["ASCEND_HOME_PATH"])),
        "dependency_lock_sha256": _sha256(root / "sdk/third_party/manifests/dependencies.lock.json"),
        **source,
    }


def deployment_metadata(info: dict, product: Product) -> dict:
    """Keep tool paths, resolver reports and captured environments in local build logs only."""
    def portable(record: dict) -> dict:
        """Keep only the portable part of a framework identity."""
        local = {"framework_locations", "framework_environment", "cann_root", "cann_version_info"}
        return {key: value for key, value in record.items() if key not in local}

    result = portable(info)
    result["product"] = product.identity
    result["variants"] = [portable(record) for record in info["variants"]]
    result["architectures"] = {
        name: {key: value for key, value in backend.items() if key != "install_root"}
        for name, backend in info["architectures"].items()
    }
    result["vendor_sources"] = [
        {"soc": vendor["soc"], "reused": vendor["reused"],
         "origin": {key: vendor["origin"][key] for key in ("build_commit", "source_sha256")}}
        for vendor in info.get("vendor_sources", ())
    ]
    _MANIFEST.validate_deployment_metadata(result)
    return result


def _payload_hashes(root: Path) -> dict[str, str]:
    """Hash every packaged resource except the identity manifest itself."""
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / "build_info.json"
    }


def _kernel_references(value):
    """Read CANN binary and per-operator index references, including nested binInfo."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"binPath", "jsonPath", "jsonFilePath"}:
                if not isinstance(item, str) or not item:
                    raise RuntimeError(f"Invalid kernel index reference: {key}={item!r}")
                yield item
            else:
                yield from _kernel_references(item)
    elif isinstance(value, list):
        for item in value:
            yield from _kernel_references(item)


def _kernel_index_resources(kernel_root: Path, index: Path, device_arch: str) -> list[Path]:
    """Require every indexed kernel variant and its metadata/object pair."""
    if not index.is_file():
        raise RuntimeError(f"Missing native payload resource: {index}")
    try:
        contents = json.loads(index.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise RuntimeError(f"Invalid kernel index: {index}") from error
    references = list(_kernel_references(contents))
    if not references:
        raise RuntimeError(f"Missing kernel index references: {index}")
    required = []
    for relative in references:
        path = kernel_root / relative
        if Path(relative).parts[0] != device_arch or not path.resolve().is_relative_to(kernel_root.resolve()):
            raise RuntimeError(f"Kernel index reference outside payload: {relative}")
        required.append(path)
        if path.suffix == ".json":
            required.append(path.with_suffix(".o"))
    return required


def _validate_vendor_resources(root: Path, soc_list: list[str], host_arch: str,
                               operators=None) -> None:
    """Apply the vendor build's required runtime-resource checks at packaging time."""
    if (
        not isinstance(soc_list, list)
        or not soc_list
        or any(soc not in SUPPORTED_SOCS for soc in soc_list)
    ):
        raise RuntimeError(f"Missing or unsupported payload SoC list: {soc_list}")
    if host_arch not in {"aarch64", "x86_64"}:
        raise RuntimeError(f"Missing or unsupported payload Host architecture: {host_arch}")
    vendor = root / "lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe"
    host_libraries = [
        vendor / "op_tiling/liboptiling.so",
        vendor / f"op_tiling/lib/linux/{host_arch}/libcust_opmaster_rt2.0.so",
        root / f"lib/vendors/hyper_multicore_nn/op_proto/lib/linux/{host_arch}/libcust_opsproto_rt2.0.so",
    ]
    for soc in soc_list:
        indexes = [vendor / f"kernel/config/{soc}/binary_info_config.json"]
        required = [*host_libraries, vendor / f"config/{soc}/aic-{soc}-ops-info.json", *indexes]
        inventory = (operators or full_product()).kernels_for(SOC_ARCHITECTURES[soc])
        for operator in inventory:
            index = vendor / f"kernel/config/{soc}/{operator}.json"
            required.append(index)
            indexes.append(index)
            for suffix in (".o", ".json"):
                matches = sorted((vendor / f"kernel/{SOC_ARCHITECTURES[soc]}/{operator}").glob(f"*{suffix}"))
                if not matches:
                    raise RuntimeError(f"Missing native payload resource: {soc}/{operator}/*{suffix}")
                required.extend(matches)
        for index in indexes:
            required.extend(_kernel_index_resources(vendor / "kernel", index, SOC_ARCHITECTURES[soc]))
        for path in required:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty native payload resource: {path.relative_to(root)}")


def _validate_product(root: Path, info: dict) -> None:
    """Keep full product requirements independent of the standalone kernel inventory."""
    product = from_metadata(info)
    if "python_requires_dist" in info and info["python_requires_dist"] != product.python_dependencies:
        raise RuntimeError("Runtime requirements differ from the component plan")
    _validate_vendor_resources(root, info.get("soc_list"), info.get("host_arch"), product)
    if product.wheel_label:
        if not (root / "__init__.py").is_file():
            raise RuntimeError("Invalid standalone package layout")
        if "shmem" not in product.requirements(info.get("targets", {})) and (root / "shmem").exists():
            raise RuntimeError("Invalid standalone package layout")
        for recipe in product.recipes.values():
            for name in recipe.get("required_files", ()):
                if not (root / name).is_file():
                    raise RuntimeError(f"Missing selected component file: {name}")
        _validate_selected_indexes(root, info, product)


def _validate_selected_indexes(root: Path, info: dict, product) -> None:
    """Compare per-target operator and communication indexes with the selected plan."""
    expected = {}
    for soc in info["soc_list"]:
        expected.setdefault(SOC_ARCHITECTURES[soc], []).append(soc)
        config = root / "lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/kernel/config" / soc
        actual = {p.stem for p in config.glob("*.json")} - {"binary_info_config"}
        required = product.kernels_for(SOC_ARCHITECTURES[soc])
        if actual != required:
            raise RuntimeError(f"Unexpected selected operator indexes: {soc}/{sorted(actual)}")
    communication = {arch for arch in expected if "shmem" in product.requirements([arch])}
    if set(info.get("providers", {}).get("comm", {})) != communication:
        raise RuntimeError("Communication backends differ from the component plan")
    if info.get("targets") != expected:
        raise RuntimeError("Invalid standalone package layout")


def _validate_tiling(root: Path, info: dict) -> None:
    """Require the Host tiler for selected targets that consume it."""
    if "ascend950" in info["soc_list"] and from_metadata(info).uses("typed_tiling"):
        tiler = root / "lib/libhyper_multicore_qbmm_tiling.so"
        if not tiler.is_file() or not tiler.stat().st_size:
            raise RuntimeError(f"Missing native payload file: {tiler}")


def validate_extensions(root: Path, info: dict, manifest: dict) -> None:
    """Validate using the trusted project declarations, never files from the payload."""
    records = {record["id"]: record for record in info["variants"]}
    for name, recipe in from_metadata(info).recipes.items():
        filename = recipe.get("extensions", {}).get("validator")
        if not filename:
            continue
        if Path(filename).name != filename or not filename.endswith(".py"):
            raise ValueError(f"Invalid validator for {name}")
        extension = runpy.run_path(str(OPERATORS / name / "python" / filename))
        for variant in manifest["variants"]:
            record = records[variant["id"]]
            for key in extension["VARIANT_KEYS"]:
                if variant.get(key) != record.get(key):
                    raise ValueError(f"Adapter provenance mismatch: {key}")
            extension["validate"](root, variant, info["architectures"],
                                  _MANIFEST.resource_path, _MANIFEST.ArtifactLayout)


def validate_payload(root: Path, info: dict) -> None:
    """Require the complete native payload and its recorded file hashes.

    Args:
        root: Prepared hyper_multicore payload directory.
        info: Its generated build_info object.

    Raises:
        RuntimeError: If identity, required files or native checksums are invalid.
    """
    for relative in (*REQUIRED_LIBRARIES, "lib/set_env.bash"):
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing native payload file: {relative}")
    if (root / "lib/framework").exists() or (root / "shmem/lib/framework").exists():
        raise RuntimeError("Expected only the shared Torch adapter in each variant; stale framework layout")
    if info.get("complete_package"):
        for name in ("__init__.py", "__init__.pyi", "_exports.py", "diagnostics/__init__.py",
                     "diagnostics/profiler/__init__.py", "diagnostics/dumper/__init__.py", "torch/ops.py"):
            if not (root / name).is_file():
                raise RuntimeError(f"Missing runtime module: {name}")
        if (root / "ops").exists():
            raise RuntimeError("Compiler inputs must not be shipped as a public ops namespace")
    _validate_product(root, info)
    _validate_tiling(root, info)
    try:
        manifest = _MANIFEST.read_manifest(root)
        _MANIFEST.check_integrity(root, info, manifest)
        validate_extensions(root, info, manifest)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(str(error)) from error
    _validate_variant_layout(info, manifest)
    _validate_payload_hashes(root, info)


def _validate_variant_layout(info: dict, manifest: dict) -> None:
    """Require the distribution version and variant count for the requested build mode."""
    expected_version = (
        COMPONENT_VERSION if info.get("build_mode") == "all" else artifact_version(info["variants"][0]["pta_version"])
    )
    expected_version = from_metadata(info).version(expected_version)
    if info["artifact_version"] != expected_version:
        raise RuntimeError("Payload version does not match its framework matrix")
    if info.get("build_mode") not in ("current", "all"):
        raise RuntimeError("Unknown payload build mode")
    if info["build_mode"] == "current" and len(manifest["variants"]) != 1:
        raise RuntimeError("Current-environment payload must contain one framework variant")


def _validate_payload_hashes(root: Path, info: dict):
    """Verify the complete file set and contents independently of layout validation."""
    recorded = info.get("payload_sha256")
    if not isinstance(recorded, dict) or not recorded:
        raise RuntimeError("Missing complete payload checksum manifest: payload_sha256")
    actual = _payload_hashes(root)
    missing = sorted(recorded.keys() - actual.keys())
    unrecorded = sorted(actual.keys() - recorded.keys())
    if missing or unrecorded:
        raise RuntimeError(f"Payload file set mismatch: missing={missing}, unrecorded={unrecorded}")
    for relative, digest in actual.items():
        if recorded[relative] != digest:
            raise RuntimeError(f"Changed payload resource: {relative}")


def main() -> None:
    """Prepare identity before compilation, finalize its resources, or validate a payload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--soc-list", default=DEFAULT_SOC_LIST)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--finalize", type=Path, metavar="IDENTITY_JSON")
    action.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        selected = full_product()
        if not selected.components:
            parser.error("--prepare requires an explicit product catalog")
        root = Path(__file__).resolve().parents[2]
        info = build_identity(root, args.soc_list, source=_source_identity(root, selected.components))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(info["build_fingerprint"])
    elif args.finalize:
        info = json.loads(args.finalize.read_text(encoding="utf-8"))
        info["native_sha256"] = {p.relative_to(args.output).as_posix(): _sha256(p) for p in args.output.rglob("*.so")}
        info["payload_sha256"] = _payload_hashes(args.output)
        info = deployment_metadata(info, from_metadata(info))
        validate_payload(args.output, info)
        (args.output / "build_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    else:
        validate_payload(args.output, json.loads((args.output / "build_info.json").read_text(encoding="utf-8")))


def installed_packages() -> list[dict[str, str]]:
    """Observe actual distributions for provenance, without enforcing a dependency lock."""
    return sorted([{"name": canonicalize_name(d.metadata["Name"]), "version": d.version}
                   for d in metadata.distributions() if d.metadata["Name"]], key=lambda p: (p["name"], p["version"]))


if __name__ == "__main__":
    main()

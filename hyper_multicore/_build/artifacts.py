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
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from urllib.parse import urljoin
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from packaging.utils import canonicalize_name
from ._bootstrap import load_module
from .build_utils import version_label
from .soc_selection import (
    DEFAULT_SOC_LIST, SOC_ARCHITECTURES, SUPPORTED_SOCS, operator_bases, resolve_operator_profile,
)

COMPONENT_VERSION = "0.5.0"
PYTHON_REQUIRES = ">=3.10"
_MANIFEST = load_module("native_manifest")
TYPED_MXFP8_TILER_LIBRARY = "lib/libhyper_multicore_qbmm_tiling.so"
REQUIRED_LIBRARIES = (
    "lib/vendors/hyper_multicore_nn/op_api/lib/libcust_opapi.so",
)


def artifact_version(pta_version: str, profile: str = "full", socs: str = "") -> str:
    """Keep reduced wheels out of stable public version pins even if indexes are combined."""
    framework = version_label(pta_version)
    if profile == "full":
        return str(Version(f"{COMPONENT_VERSION}+pt.{framework}"))
    suffix = "a5.megamoe" if profile == "a5-megamoe" else version_label(
        f"{socs}.{profile}".replace(",", "."))
    return str(Version(f"{COMPONENT_VERSION}.dev0+pt.{framework}.{suffix}"))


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


def _shmem_cpp_test_sources(root: Path) -> list[Path]:
    """Return SHMEM C++ test sources in a stable order."""
    return sorted(path for path in (root / "tests/ut/shmem/cpp").glob("*.cpp") if path.is_file())


def _checkout_commit(root: Path) -> str | None:
    """Read the checkout revision without inheriting an enclosing repository."""
    if not (root / ".git").exists():
        return None
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=False, capture_output=True)
    return result.stdout.decode().strip() if result.returncode == 0 else None


def package_readme(root: Path, build_commit: str | None) -> str:
    """Point PyPI readers at the source revision used to build this distribution."""
    revision = build_commit or _checkout_commit(root) or f"v{COMPONENT_VERSION}"
    repo = "mindspore-ai/hyper-multicore"
    files = f"https://github.com/{repo}/blob/{revision}/"
    images = f"https://raw.githubusercontent.com/{repo}/{revision}/"

    def link(match: re.Match) -> str:
        """Use raw image bytes and browsable source pages for other destinations."""
        prefix, target = match.groups()
        base = images if prefix.startswith(("!", "src")) else files
        # PyPI prefixes fragment links but leaves explicit HTML anchor IDs unchanged.
        if target.startswith("#"):
            target = "README.md" + target
        return prefix + urljoin(base, target)

    text = (root / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(^```[^\n]*\n.*?^```[ \t]*$)", text, flags=re.MULTILINE | re.DOTALL)
    destinations = re.compile(r'(!?\[[^\]\n]*\]\(|\b(?:href|src|srcset)=")([^\s)"]+)')
    for index in range(0, len(parts), 2):
        parts[index] = destinations.sub(link, parts[index])
    return "".join(parts)


def _source_identity(root: Path) -> dict:
    """Hash build inputs and record the checkout commit."""
    inputs = {}
    for directory in ("hyper_multicore", "scripts"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and (
                path.name == "hyper_multicore_build_info"
                or path.suffix
                in {".py", ".asc", ".cpp", ".cc", ".h", ".hpp", ".sh", ".bash",
                    ".patch", ".json", ".yaml", ".yml", ".ini", ".cmake", ".txt"}
            ):
                if any(part in {"lib", "__pycache__"} for part in path.relative_to(root).parts):
                    continue
                inputs[path.relative_to(root).as_posix()] = _sha256(path)
    for name in ("setup.py", "MANIFEST.in", "build.sh", "requirements.txt"):
        inputs[name] = _sha256(root / name)
    for path in _shmem_cpp_test_sources(root):
        inputs[path.relative_to(root).as_posix()] = _sha256(path)
    return {
        "build_commit": _checkout_commit(root),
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


def build_identity(root: Path, soc_list: str, *, source: dict | None = None,
                   timings: dict[str, float] | None = None, expected_versions: dict | None = None) -> dict:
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
    """Collect source and toolchain metadata for one native build."""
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
        "dependency_lock_sha256": _sha256(root / "hyper_multicore/_build/dependencies.lock.json"),
        **source,
    }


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


def _profile_operators(profile: str, socs: list[str]) -> tuple[str, ...]:
    """Validate the recorded profile with the same rules as the command line."""
    try:
        if profile != "full":
            selection = "megamoe" if profile == "a5-megamoe" else profile
            if not isinstance(selection, str) or resolve_operator_profile(socs, selection) != profile:
                raise ValueError("Noncanonical operator selection")
        return operator_bases(profile)
    except ValueError as error:
        raise RuntimeError(f"Invalid operator profile {profile} for {socs}") from error


def _soc_resources(vendor: Path, soc: str, bases: tuple[str, ...]) -> list[Path]:
    """Require the exact set of selected device kernel pairs and their referenced metadata."""
    operators = [base + suffix for base in bases if soc == "ascend950" or base != "hyper_mega_moe_mxfp8"
                 for suffix in ("", "_grad")]
    kernel = vendor / "kernel" / SOC_ARCHITECTURES[soc]
    extra = {path.parent.name for path in kernel.glob("*/*.o")} - set(operators)
    if extra:
        raise RuntimeError(f"Unexpected native kernels for {soc}: {sorted(extra)}")
    indexes = [vendor / f"kernel/config/{soc}/binary_info_config.json"]
    required = [vendor / f"config/{soc}/aic-{soc}-ops-info.json", *indexes]
    for operator in operators:
        index = vendor / f"kernel/config/{soc}/{operator}.json"
        required.append(index)
        indexes.append(index)
        for suffix in (".o", ".json"):
            matches = sorted((kernel / operator).glob(f"*{suffix}"))
            if not matches:
                raise RuntimeError(f"Missing native payload resource: {soc}/{operator}/*{suffix}")
            required.extend(matches)
    for index in indexes:
        required.extend(_kernel_index_resources(vendor / "kernel", index, SOC_ARCHITECTURES[soc]))
    return required


def _validate_vendor_resources(root: Path, soc_list: list[str], host_arch: str, profile: str = "full") -> None:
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
    bases = _profile_operators(profile, soc_list)
    for soc in soc_list:
        required = [*host_libraries, *_soc_resources(vendor, soc, bases)]
        for path in required:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty native payload resource: {path.relative_to(root)}")


def _validate_operator_payload(root: Path, info: dict) -> str:
    """Validate the recorded operator set against the packaged device and host resources."""
    profile = info.get("operator_profile", "full")
    _validate_vendor_resources(root, info.get("soc_list"), info.get("host_arch"), profile)
    operators = list(operator_bases(profile))
    if info.get("operators", operators if profile == "full" else None) != operators:
        raise RuntimeError("Payload operators disagree with the build profile")
    if info.get("build_mode") == "all" and profile != "full":
        raise RuntimeError("A release matrix must include all operators")
    if "ascend950" in info["soc_list"] and "hyper_mega_moe_mxfp8" in operators:
        tiler = root / TYPED_MXFP8_TILER_LIBRARY
        if not tiler.is_file() or not tiler.stat().st_size:
            raise RuntimeError(f"Missing native payload file: {TYPED_MXFP8_TILER_LIBRARY}")
    return profile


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
    profile = _validate_operator_payload(root, info)
    try:
        manifest = _MANIFEST.read_manifest(root)
        _MANIFEST.check_integrity(root, info, manifest)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(str(error)) from error
    expected_version = (
        COMPONENT_VERSION if info.get("build_mode") == "all"
        else artifact_version(info["variants"][0]["pta_version"], profile, ",".join(info["soc_list"]))
    )
    if info["artifact_version"] != expected_version:
        raise RuntimeError("Payload version does not match its framework matrix")
    if info.get("build_mode") not in ("current", "all"):
        raise RuntimeError("Unknown payload build mode")
    if info["build_mode"] == "current" and len(manifest["variants"]) != 1:
        raise RuntimeError("Current-environment payload must contain one framework variant")
    _validate_payload_hashes(root, info)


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
        info = build_identity(Path(__file__).resolve().parents[2], args.soc_list)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(info["build_fingerprint"])
    elif args.finalize:
        info = json.loads(args.finalize.read_text(encoding="utf-8"))
        info["native_sha256"] = {p.relative_to(args.output).as_posix(): _sha256(p) for p in args.output.rglob("*.so")}
        info["payload_sha256"] = _payload_hashes(args.output)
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

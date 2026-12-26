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
"""Standard-library contracts for native adapter selection and payload integrity."""

from __future__ import annotations

import ast
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import runpy

SHMEM_DEPENDENCIES = (
    "shmem/libhyper_multicore_shmem_utils.so",
    "shmem/libhyper_multicore_shmem.so",
    "libhyper_multicore_shmem_ops.so",
)
SHMEM_RESOURCES = (*SHMEM_DEPENDENCIES,
                   "shmem/aclshmem_bootstrap_uid.so", "shmem/aclshmem_bootstrap_config_store.so")
NATIVE_PAYLOAD_DIRS = ("lib", "shmem/lib", "adapters", "host")


def _capabilities():
    """Use package-owned validators only, never code from an input manifest or payload path."""
    if __package__ != "hyper_multicore":
        return ()
    from hyper_multicore._wire import extension_files  # pylint: disable=import-outside-toplevel
    return tuple(runpy.run_path(str(path)) for path in extension_files("validator"))


class ArtifactLayout:
    """Resolve logical artifact names against the current package ABI."""

    @staticmethod
    def host(name: str) -> str:
        """Return a framework-independent host resource."""
        return f"host/{name}"

    @staticmethod
    def device(backend: str, name: str) -> str:
        """Return a device resource for one communication provider."""
        return f"shmem/lib/{backend}/{name}"

    @staticmethod
    def adapter(identifier: str, backend: str, name: str) -> str:
        """Return a target resource for one framework variant."""
        return f"adapters/{identifier}/shmem/{backend}/{name}"


_CAPABILITIES = _capabilities()
_VARIANT_KEYS = tuple(key for extension in _CAPABILITIES for key in extension["VARIANT_KEYS"])


def framework_package(package: str) -> dict:
    """Describe the package selected by Python, including source trees without dist-info."""
    spec = util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"Missing {package} package")
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    version = source_package_version(root)
    if version == "unknown":
        try:
            distribution = metadata.distribution(package.replace("_", "-"))
            if Path(distribution.locate_file(package)).resolve() == root:
                version = distribution.version
        except metadata.PackageNotFoundError:
            pass
    return {"version": version, "root": str(root)}


def source_package_version(root: Path) -> str:
    """Read literal version declarations without importing a backend or executing source."""
    version = "unknown"
    for filename in ("version.py", "__init__.py"):
        path = root / filename
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeError):
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    version = node.value.value
    return version


def release(version: str) -> str:
    """Extract a numeric branch, or retain an opaque label without version admission rules."""
    match = re.match(r"[vV]?(\d+\.\d+\.\d+)", version)
    return match[1] if match else version


def file_sha256(path: Path) -> str:
    """Hash a file without reading its entire contents into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resource_path(root: Path, relative: str) -> Path:
    """Resolve an owned relative path, rejecting traversal and escaped symlinks."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid payload path: {relative!r}")
    path = Path(relative)
    if path.is_absolute() or any(part in (".", "..") for part in relative.split("/")):
        raise ValueError(f"Unsafe payload path: {relative!r}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Escaped payload path: {relative!r}")
    return resolved


def variant_selection_key(variant: dict) -> tuple[str, tuple[str, str, bool]]:
    """Validate the unique adapter ID and stable branch/ABI selector."""
    identifier = variant.get("id")
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+", identifier):
        raise ValueError(f"Invalid adapter ID: {identifier!r}")
    if not isinstance(variant.get("torch_cxx11_abi"), bool):
        raise ValueError("Adapter C++ ABI must be boolean")
    key = (variant.get("torch_release"), variant.get("pta_release"), variant["torch_cxx11_abi"])
    if not all(isinstance(v, str) and release(v) == v for v in key[:2]):
        raise ValueError("Adapter selection requires branch or opaque framework labels")
    return identifier, key


def validate_adapter_paths(root: Path, variant: dict, backends: dict) -> None:
    """Require the shared Torch adapter and one binding for each packaged backend."""
    expected_torch = f"adapters/{variant['id']}/libhyper_multicore_torch.so"
    expected_shmem = {name: f"adapters/{variant['id']}/shmem/{name}/hyper_multicore_shmem_torch.so"
                      for name in backends}
    if variant.get("torch_so") != expected_torch or variant.get("shmem_so") != expected_shmem:
        raise ValueError(f"Invalid adapter paths for {variant['id']}")
    for expected in (expected_torch, *expected_shmem.values()):
        path = resource_path(root, expected)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing adapter resource: {expected}")

    for extension in _CAPABILITIES:
        extension["validate"](root, variant, backends, resource_path, ArtifactLayout)


def validate_architecture(root: Path, name: str, backend: dict) -> None:
    """Validate one backend's canonical paths, architecture and SoC membership."""
    if not re.fullmatch(r"arch[0-9]+", name) or backend.get("shmem_root") != f"shmem/lib/{name}":
        raise ValueError(f"Invalid SHMEM backend root: {name}")
    kernel_root = f"lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/kernel/{name}"
    if backend.get("kernel_root") != kernel_root or not isinstance(backend.get("sdk_soc_type"), str):
        raise ValueError(f"Invalid architecture resources: {name}")
    arch = backend.get("npu_arch")
    selected = backend.get("soc_list")
    if not isinstance(arch, int) or isinstance(arch, bool) or arch <= 0:
        raise ValueError(f"Invalid SHMEM architecture: {name}")
    if not isinstance(selected, list) or not selected or any(not isinstance(s, str) for s in selected):
        raise ValueError(f"Missing SHMEM backend SoCs: {name}")
    for relative in SHMEM_RESOURCES:
        path = resource_path(root, f"{backend['shmem_root']}/{relative}")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing SHMEM resource: {path}")


def validate_architectures(root: Path, backends: dict) -> None:
    """Validate SDK resources and reject overlapping backend identities."""
    if not isinstance(backends, dict) or not backends:
        raise ValueError("Missing SHMEM backends")
    for name, backend in backends.items():
        validate_architecture(root, name, backend)
        capabilities = backend.get("capabilities", {})
        if not isinstance(capabilities, dict) or any(not isinstance(flag, bool) for flag in capabilities.values()):
            raise ValueError(f"Invalid native capabilities: {name}")
    arches = [backend["npu_arch"] for backend in backends.values()]
    socs = [soc for backend in backends.values() for soc in backend["soc_list"]]
    if len(set(arches)) != len(arches) or len(set(socs)) != len(socs):
        raise ValueError("Duplicate SHMEM backend architecture or SoC")


def _validate_comm_targets(root, manifest, targets, backends):
    """Check the communication subset independently of local-only architectures."""
    if bool(backends) is not manifest.get("requires_comm", bool(backends)):
        raise ValueError("Communication providers disagree with selected components")
    expected = manifest.get("comm_targets", sorted(targets) if backends else [])
    if sorted(backends) != expected or not set(backends) <= targets.keys():
        raise ValueError("Communication target inventory mismatch")
    if backends:
        validate_architectures(root, backends)
        if any(backend["soc_list"] != targets[arch] for arch, backend in backends.items()):
            raise ValueError("Communication providers disagree with device targets")


def _selected_targets(root: Path, manifest: dict) -> None:
    """Check local kernels independently of communication provider availability."""
    targets = manifest.get("targets")
    components = manifest.get("components")
    if (not isinstance(components, list) or not components
            or not all(isinstance(name, str) and name.isidentifier() for name in components)
            or sorted(set(components)) != components):
        raise ValueError("Expected unique, sorted product components")
    providers = manifest.get("providers")
    if ("architectures" in manifest or not isinstance(providers, dict) or set(providers) != {"comm"}
            or not isinstance(targets, dict) or not targets or not isinstance(providers["comm"], dict)):
        raise ValueError("Invalid standalone adapter manifest")
    backends = providers["comm"]
    _validate_comm_targets(root, manifest, targets, backends)
    kernel = root / "lib/vendors/hyper_multicore_nn/op_impl/ai_core/tbe/kernel"
    _check_kernel_indexes(kernel, targets)


def _check_kernel_indexes(kernel: Path, targets: dict) -> None:
    """Check the local architecture and SoC indexes before adapter selection."""
    selected = set()
    for arch, socs in targets.items():
        if (not re.fullmatch(r"arch[0-9]+", arch) or not (kernel / arch).is_dir()
                or not isinstance(socs, list) or not socs):
            raise ValueError(f"Invalid local kernel target: {arch}")
        for soc in socs:
            if (not isinstance(soc, str) or not re.fullmatch(r"[a-z0-9_]+", soc) or soc in selected
                    or not (kernel / "config" / soc / "binary_info_config.json").is_file()):
                raise ValueError(f"Invalid local kernel SoC: {soc}")
            selected.add(soc)


def read_manifest(root: Path) -> dict:
    """Read and validate framework and backend resources before loading any SO."""
    manifest = json.loads((root / "adapters/manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") == 3:
        _selected_targets(root, manifest)
        backends = manifest["providers"]["comm"]
    elif manifest.get("schema_version") == 2 and "components" not in manifest:
        backends = manifest.get("architectures")
        validate_architectures(root, backends)
    else:
        raise ValueError("Unsupported native adapter manifest schema")
    if not manifest.get("python_abi") or not manifest.get("host_arch"):
        raise ValueError("Missing manifest Python ABI or host architecture")
    variants = manifest.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("Adapter manifest must contain at least one variant")
    ids, keys = set(), set()
    for variant in variants:
        identifier, key = variant_selection_key(variant)
        if identifier in ids or key in keys:
            raise ValueError("Duplicate adapter ID or ambiguous selection key")
        ids.add(identifier)
        keys.add(key)
        validate_adapter_paths(root, variant, backends)
    return manifest


def select_variant(manifest: dict, actual: dict) -> dict:
    """Select by branch and ABI; external CANN and post versions are diagnostic only."""
    for key in ("python_abi", "host_arch"):
        if actual[key] != manifest[key]:
            raise ValueError(f"Native {key} mismatch: built={manifest[key]}, actual={actual[key]}")
    key = (release(actual["torch_version"]), release(actual["pta_version"]), actual["torch_cxx11_abi"])
    matches = [v for v in manifest["variants"]
               if (v["torch_release"], v["pta_release"], v["torch_cxx11_abi"]) == key]
    if len(matches) != 1:
        available = [(v["torch_release"], v["pta_release"], v["torch_cxx11_abi"]) for v in manifest["variants"]]
        raise ValueError(f"Expected one adapter for {key}; found {len(matches)}; available={available}")
    return matches[0]


def select_shmem_backend(manifest: dict, npu_arch: int) -> tuple[str, dict]:
    """Match a device architecture to exactly one packaged SHMEM backend."""
    backends = manifest.get("providers", {}).get("comm", manifest.get("architectures", {}))
    matches = [(name, entry) for name, entry in backends.items()
               if entry["npu_arch"] == npu_arch]
    if len(matches) != 1:
        raise ValueError(f"No packaged SHMEM backend for npu_arch={npu_arch}; "
                         f"available={list(backends)}")
    return matches[0]


def validate_build_records(info: dict, manifest: dict) -> list[dict]:
    """Match platform and requested adapter IDs to actual build provenance."""
    if info.get("schema_version") != 3:
        raise ValueError("Native payload requires schema 3; rebuild with bash build.sh")
    if any(info.get(k) != manifest[k] for k in ("python_abi", "host_arch")):
        raise ValueError("Build identity and manifest platform disagree")
    validate_backend_provenance(info, manifest)
    records = info.get("variants")
    if not isinstance(records, list):
        raise ValueError("Missing adapter build identities")
    if sorted(v["id"] for v in records) != sorted(v["id"] for v in manifest["variants"]):
        raise ValueError("Build identity and adapter manifest disagree")
    if sorted(info.get("requested_target_ids", [])) != sorted(v["id"] for v in records):
        raise ValueError("Missing requested adapter targets")
    return records


def validate_backend_provenance(info: dict, manifest: dict) -> None:
    """Match the selected SoCs and SDK identities to the runtime index."""
    backends = manifest.get("providers", {}).get("comm", manifest.get("architectures", {}))
    built = info.get("architectures", {})
    if set(built) != set(backends) or any(
            any(built[name].get(key) != value for key, value in entry.items()) for name, entry in backends.items()):
        raise ValueError("Build identity and SHMEM backends disagree")
    socs = [soc for entry in backends.values() for soc in entry["soc_list"]]
    if manifest.get("components") != info.get("components"):
        raise ValueError("Build identity and selected components disagree")
    if manifest.get("schema_version") == 3:
        if manifest["targets"] != info.get("targets") or manifest["providers"] != info.get("providers"):
            raise ValueError("Build identity and local targets or providers disagree")
        socs = [soc for group in manifest["targets"].values() for soc in group]
    if sorted(socs) != sorted(info.get("soc_list", [])):
        raise ValueError("Build identity and backend SoCs disagree")


def validate_variant_provenance(record: dict, variant: dict) -> None:
    """Match each adapter selector and library path to its actual framework build."""
    if (release(record["torch_version"]) != variant["torch_release"]
            or release(record["pta_version"]) != variant["pta_release"]):
        raise ValueError(f"Adapter branch disagrees with actual build: {variant['id']}")
    paths = ("torch_release", "pta_release", "torch_cxx11_abi", "torch_so", "shmem_so",
             *_VARIANT_KEYS)
    if any(record.get(key) != variant.get(key) for key in paths):
        raise ValueError(f"Adapter provenance mismatch: {variant['id']}")


def bound_modules(info: dict) -> tuple[str, ...]:
    """Full wheels bind the selected program table. Older payloads use their source template."""
    return ("runtime.py",) if "runtime.py" in info.get("payload_sha256", {}) else ()


def payload_members(root: Path, info: dict) -> tuple[dict[str, str], set[str]]:
    """Require an exact native-resource set, including files not selected for loading."""
    recorded = info.get("payload_sha256")
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError("Missing complete payload checksum manifest: payload_sha256")
    actual = {p.relative_to(root).as_posix() for prefix in NATIVE_PAYLOAD_DIRS
              for p in (root / prefix).rglob("*") if p.is_file()}
    actual.update(name for name in bound_modules(info) if (root / name).is_file())
    if info.get("components") or info.get("complete_package"):
        # A wheel owns its entire package, including component-defined resources.
        actual.update(p.relative_to(root).as_posix() for p in root.rglob("*")
                      if p.is_file() and p != root / "build_info.json"
                      and "__pycache__" not in p.relative_to(root).parts)
    if actual != set(recorded):
        raise ValueError(f"Payload file set mismatch: missing={sorted(set(recorded)-actual)}, "
                         f"unrecorded={sorted(actual-set(recorded))}")
    return recorded, actual


def validate_resource_hashes(root: Path, info: dict, recorded: dict[str, str], actual: set[str]) -> None:
    """Check every recorded resource and require separate native-library digests."""
    for relative, digest in recorded.items():
        if file_sha256(resource_path(root, relative)) != digest:
            raise ValueError(f"Changed payload resource: {relative}")
    for relative in actual:
        if relative.endswith(".so") and info.get("native_sha256", {}).get(relative) != recorded[relative]:
            raise ValueError(f"Missing native checksum: {relative}")


def validate_deployment_metadata(info: dict, *, expected: dict | None = None) -> None:
    """Require logical product identity and reject local paths in deployment records."""
    product = info.get("product")
    if not isinstance(product, dict) or not isinstance(product.get("sdk_api"), str) or not product["sdk_api"]:
        raise ValueError("Missing product SDK API version. Rebuild the runtime stage.")
    if expected is not None and product != expected:
        raise ValueError("Deployment identity differs from selected components or SDK API")
    components = product.get("components")
    if (not isinstance(components, list) or not components
            or not all(isinstance(name, str) and name.isidentifier() for name in components)
            or len(set(components)) != len(components) or components != info.get("components", components)):
        raise ValueError("Invalid deployment component identity")

    def check(value: object) -> None:
        """Inspect nested keys and values for local paths."""
        if isinstance(value, dict):
            for key, item in value.items():
                check(key)
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str) and value.startswith(("/", "file:")):
            raise ValueError("Build-machine paths must not appear in deployment metadata")

    check(info)


def check_integrity(root: Path, info: dict, manifest: dict) -> None:
    """Validate native membership, framework provenance and all recorded resource hashes."""
    # New adapters bind the product inside the hashed inventory. Older
    # adapters have no binding and retain their original validation rules.
    if "product" in manifest or "product" in info:
        validate_deployment_metadata(info, expected=manifest.get("product"))
    records = validate_build_records(info, manifest)
    for variant in manifest["variants"]:
        record = next(v for v in records if v["id"] == variant["id"])
        validate_variant_provenance(record, variant)
    recorded, actual = payload_members(root, info)
    validate_resource_hashes(root, info, recorded, actual)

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
"""Finish the multi-framework wheel in the build workspace before publication to dist/."""

from __future__ import annotations

import argparse
import json
from email.parser import BytesParser
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from zipfile import ZipFile

from _hyper_multicore_bootstrap import load_module
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag
from packaging.utils import parse_wheel_filename


PUBLICATION = load_module("build_publication")
PRODUCTS = load_module("products")
MANIFEST = load_module("native_manifest")
ARTIFACTS = load_module("artifacts")
ROOT = Path(__file__).resolve().parents[2]
PLATFORM = "manylinux_2_34"
# Torch and CANN are supplied by the runtime. The loader selects the bundled SHMEM
# libraries by SoC, so auditwheel must not move them or rewrite their consumers.
RUNTIME_LIBRARIES = (
    "libc10.so", "libtorch.so", "libtorch_cpu.so", "libtorch_npu.so", "libtorch_python.so",
    "libascend_dump.so", "libascendcl.so", "libc_sec.so", "liberror_manager.so", "libexe_graph.so",
    "libgraph_base.so", "libhcomm.so", "libmetadef.so", "libmmpa.so", "libnnopbase.so",
    "libopapi_math.so", "libopapi_nn.so", "libopp_registry.so", "libops_base.so", "libplatform.so",
    "libprofapi.so", "libregister.so", "libruntime.so", "libunified_dlog.so",
)


def package_readme(root: Path, build_commit: str | None) -> str:
    """Pin the product description to the payload revision, preserving standalone project text."""
    path = PRODUCTS.build_inputs().get("description", "sdk/README.md")
    readme = (root / path).read_text(encoding="utf-8")
    if not PRODUCTS.distribution_policy().repository:
        return readme
    revision = build_commit or ARTIFACTS.checkout_commit(root) or f"v{ARTIFACTS.COMPONENT_VERSION}"
    return package_description(readme, revision, root)


def package_description(readme: str, revision: str, root: Path) -> str:
    """Resolve README links for PyPI without modifying the source document.

    Args:
        readme: Description from the original wheel.
        revision: Full source commit recorded by the native build.
        root: Repository root for resolving directory links.

    Returns:
        Markdown with repository links and direct image URLs.
    """
    repo = PRODUCTS.distribution_policy().repository
    if not repo:
        raise ValueError("Publishing a README requires a release repository")
    description = PRODUCTS.build_inputs().get("description", "sdk/README.md")
    # A reference definition can point to either a document or a raw image.
    image_labels = {
        (label or alt).casefold()
        for alt, label in re.findall(r"!\[([^\]\n]*)\](?!\()(?:\[([^\]\n]*)\])?", readme)
    }

    def absolute_url(target: str, *, image: bool) -> str:
        """Map repository paths to GitHub pages or raw images, leaving external URLs intact."""
        # PyPI prefixes fragment links but leaves explicit HTML anchor IDs unchanged.
        if target.startswith("#"):
            target = description + target
        parsed = urlsplit(target)
        if parsed.scheme or not parsed.path or target.startswith("/"):
            return target
        relative = target.removeprefix("./")
        if image:
            return f"https://raw.githubusercontent.com/{repo}/{revision}/{relative}"
        view = "tree" if (root / parsed.path).is_dir() else "blob"
        return f"https://github.com/{repo}/{view}/{revision}/{relative}"

    def resolve(match: re.Match[str]) -> str:
        """Rewrite a matched link or image while preserving code examples and srcset descriptors."""
        if match["srcset"]:
            # Preserve the descriptors and spacing between image candidates.
            return match["srcset"] + re.sub(
                r"(^\s*|,\s*)(\S+?)(?=,\s|\s|$)",
                lambda item: item[1] + absolute_url(item[2], image=True),
                match["candidates"],
            )
        if not match["target"]:
            return match.group()
        prefix = match["prefix"]
        label = match["label"]
        image = label.casefold() in image_labels if label else prefix.startswith(("!", "src"))
        return prefix + absolute_url(match["target"], image=image)

    # Match code first so examples are copied verbatim.
    links = (
        r"^ {0,3}(?P<fence>```|~~~)[\s\S]*?^ {0,3}(?P=fence)[ \t]*$|`[^`\n]*`"
        r"""|(?P<srcset>\bsrcset\s*=\s*["'])(?P<candidates>[^"']*)"""
        r"""|(?P<prefix>!\[[^\]\n]*\]\(|\]\(|\b(?:href|src)\s*=\s*["']"""
        r"|^ {0,3}\[(?P<label>[^\]\n]+)\]:[ \t]+)"
        r"""(?P<target>[^"'\s)]+)"""
    )
    return re.sub(links, resolve, readme, flags=re.MULTILINE)


def validate_platform(tag: Tag, requires_python: str, build: dict) -> None:
    """Check both the interpreter contract and the actual target recorded by the build."""
    lock = Path(__file__).resolve().parents[1] / "third_party/manifests/dependencies.lock.json"
    baseline = json.loads(lock.read_text(encoding="utf-8"))["release_baseline"]
    abi, arch = build["python_abi"], build["host_arch"]
    if arch not in baseline["host_arches"] or abi not in baseline["python_abis"]:
        raise ValueError(f"Unsupported release target: {abi}, {arch}")
    if tag.abi != abi or tag.interpreter != abi or not requires_python or (
            f"{abi[2]}.{abi[3:]}" not in SpecifierSet(requires_python)):
        raise ValueError(f"Interpreter and build ABI disagree: {tag}, {abi}, {requires_python}")
    if tag.platform not in (f"linux_{arch}", f"{PLATFORM}_{arch}"):
        raise ValueError(f"Platform and build architecture disagree: {tag}, {arch}")


def validate_build(build: dict, version: str) -> None:
    """Require the full release matrix and one source identity across its adapters."""
    if (build["build_mode"] != "all" or build.get("components")
            or build["artifact_version"] != version or build["component_version"] != version):
        raise ValueError("Select a public multi-framework wheel built with bash build.sh --all")
    if build["build_commit"] is not None and not re.fullmatch(r"[0-9a-f]{40}", build["build_commit"]):
        raise ValueError("Invalid build commit")
    for record in build["variants"]:
        if any(record[key] != build[key] for key in ("build_commit", "python_abi", "host_arch", "source_sha256")):
            raise ValueError(f"Adapter identity mismatch: {record['id']}")


def validate_payload(archive: ZipFile, names: list[str], build: dict) -> None:
    """Reuse the loader's resource and adapter checks without importing code from the wheel."""
    prefixes = tuple(f"hyper_multicore/{folder}/" for folder in MANIFEST.NATIVE_PAYLOAD_DIRS)
    machine = {"aarch64": 183, "x86_64": 62}[build["host_arch"]]
    with tempfile.TemporaryDirectory() as directory:
        members = PUBLICATION.wheel_members(names, build)
        for name in names:
            if name.endswith(".so") and not name.startswith(prefixes):
                raise ValueError(f"Untracked native library: {name}")
        for member in members:
            archive.extract(member, directory)
        root = Path(directory) / "hyper_multicore"
        manifest = MANIFEST.read_manifest(root)
        MANIFEST.check_integrity(root, build, manifest)
        ARTIFACTS.validate_extensions(root, build, manifest)
        for path in root.rglob("*.so"):
            with path.open("rb") as library:
                data = library.read(20)
            if data[:4] != b"\x7fELF" or int.from_bytes(data[18:20], "little") != machine:
                raise ValueError(f"Native library architecture mismatch: {path.name}")


def check_description(data: bytes, commit: str) -> None:
    """Reject unprocessed relative links in a candidate, even if its platform tag is valid."""
    description = data.decode("utf-8").split("\n\n", 1)[1]
    if not description.strip() or description != package_description(description, commit, ROOT):
        raise ValueError("Unresolved README links in the multi-framework wheel")


def inspect_wheel(wheel: Path) -> tuple[Tag, dict]:
    """Validate the wheel without importing or executing any code from it."""
    project, version, number, tags = parse_wheel_filename(wheel.name)
    policy = PRODUCTS.distribution_policy()
    if project != policy.name or version.local or number or len(tags) != 1:
        raise ValueError(f"Expected a single-platform public HyperMulticore wheel: {wheel.name}")
    tag = next(iter(tags))
    info_dir = f"{policy.wheel_name}-{version}.dist-info"
    with ZipFile(wheel) as archive:
        names, record, metadata = PUBLICATION.wheel_identity_members(archive)
        if record != f"{info_dir}/RECORD" or metadata != f"{info_dir}/METADATA":
            raise ValueError(f"Distribution files disagree with {wheel.name}")
        PUBLICATION.validate_wheel_record(archive, record, names)
        build = json.loads(archive.read("hyper_multicore/build_info.json"))
        validate_build(build, str(version))
        PUBLICATION.validate_wheel_metadata(archive, metadata, build)
        headers = BytesParser().parsebytes(archive.read(f"{info_dir}/WHEEL"))
        if headers.get_all("Tag") != [str(tag)]:
            raise ValueError(f"Filename and WHEEL tags disagree: {wheel.name}")
        meta = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
        validate_platform(tag, meta["Requires-Python"], build)
        validate_payload(archive, names, build)
        if tag.platform.startswith(PLATFORM):
            check_description(archive.read(metadata), build["build_commit"] or "master")
    return tag, build


def write_candidate(source: Path, repaired: Path, destination: Path, build: dict) -> None:
    """Pin links in the embedded description and preserve all non-metadata files exactly."""
    from wheel.wheelfile import WheelFile  # pylint: disable=import-outside-toplevel

    info = f"{PRODUCTS.distribution_policy().wheel_name}-{build['artifact_version']}.dist-info"
    with ZipFile(source) as original, ZipFile(repaired) as fixed, WheelFile(destination, "w") as result:
        members = [item for item in fixed.infolist() if not item.is_dir()]
        if set(original.namelist()) != {item.filename for item in members}:
            raise ValueError("auditwheel changed the file set; review external runtime dependencies")
        for member in members:
            name = member.filename
            if name == f"{info}/RECORD":
                continue  # WheelFile regenerates RECORD from the final bytes.
            data = fixed.read(member)
            if name != f"{info}/WHEEL" and data != original.read(name):
                raise ValueError(f"auditwheel modified a packaged file: {name}")
            if name == f"{info}/METADATA":
                fields, description = data.decode("utf-8").split("\n\n", 1)
                pinned = package_description(description, build["build_commit"] or "master", ROOT)
                data = (fields + "\n\n" + pinned).encode("utf-8")
            result.writestr(member, data)


def prepare_wheel(source: Path, output: Path) -> Path:
    """Repair one staged wheel, keeping native resources and their loader paths intact."""
    tag, build = inspect_wheel(source)
    if tag.platform != f"linux_{build['host_arch']}":
        raise ValueError(f"Expected a native Linux wheel: {source.name}")
    destination = output / source.name.replace("-linux_", f"-{PLATFORM}_")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        repaired = Path(temp)
        bundled = sorted({Path(path).name for path in build["native_sha256"] if path.endswith(".so")})
        excludes = [arg for name in (*RUNTIME_LIBRARIES, *bundled) for arg in ("--exclude", name)]
        # Infer the policy from the wheel, even when the host and target architectures differ.
        subprocess.run([sys.executable, "-m", "auditwheel", "repair", "--plat", "auto", "--only-plat",
                        *excludes, "--wheel-dir", str(repaired), str(source)], check=True)
        fixed = repaired / destination.name
        if not fixed.is_file():
            raise ValueError(f"Expected {destination.name}; check the build toolchain and glibc baseline")
        write_candidate(source, fixed, destination, build)
        inspect_wheel(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare_wheel(args.wheel, args.output)

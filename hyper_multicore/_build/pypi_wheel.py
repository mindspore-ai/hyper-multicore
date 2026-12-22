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
"""Prepare a separate PyPI candidate from one completed, multi-framework Linux wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from email.parser import BytesParser
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlsplit
from zipfile import ZipFile

from packaging.specifiers import SpecifierSet
from packaging.tags import Tag
from packaging.utils import parse_wheel_filename

from _hyper_multicore_bootstrap import load_module

PUBLICATION = load_module("build_publication")
MANIFEST = load_module("native_manifest")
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
BUNDLED_LIBRARIES = (
    "libhyper_multicore_shmem.so", "libhyper_multicore_shmem_utils.so",
    "libhyper_multicore_shmem_ops.so", "libhmc_hot_replica_kernels.so",
)


def package_description(readme: str, revision: str, root: Path) -> str:
    """Resolve README links for PyPI without modifying the source document.

    Args:
        readme: Description from the original wheel.
        revision: Full source commit recorded by the native build.
        root: Repository root for resolving directory links.

    Returns:
        Markdown with repository links and direct image URLs.
    """
    repo = "mindspore-ai/hyper-multicore"
    # A reference definition can point to either a document or a raw image.
    image_labels = {
        (label or alt).casefold()
        for alt, label in re.findall(r"!\[([^\]\n]*)\](?!\()(?:\[([^\]\n]*)\])?", readme)
    }

    def absolute_url(target: str, *, image: bool) -> str:
        """Map repository paths to GitHub pages or raw images, keeping external URLs and fragments intact."""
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
    lock = Path(__file__).with_name("dependencies.lock.json")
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
    if build["build_mode"] != "all" or build["artifact_version"] != version or build["component_version"] != version:
        raise ValueError("Select a public multi-framework wheel built with bash build.sh --all")
    if not re.fullmatch(r"[0-9a-f]{40}", build.get("build_commit") or ""):
        raise ValueError("A full build commit is required")
    for record in build["variants"]:
        if any(record[key] != build[key] for key in ("build_commit", "python_abi", "host_arch", "source_sha256")):
            raise ValueError(f"Adapter identity mismatch: {record['id']}")


def validate_payload(archive: ZipFile, names: list[str], build: dict) -> None:
    """Reuse the loader's resource and adapter checks without importing code from the wheel."""
    prefixes = tuple(f"hyper_multicore/{folder}/" for folder in MANIFEST.NATIVE_PAYLOAD_DIRS)
    machine = {"aarch64": 183, "x86_64": 62}[build["host_arch"]]
    with tempfile.TemporaryDirectory() as directory:
        for name in names:
            if name.startswith(prefixes):
                archive.extract(name, directory)
            elif name.endswith(".so"):
                raise ValueError(f"Untracked native library: {name}")
        root = Path(directory) / "hyper_multicore"
        MANIFEST.check_integrity(root, build, MANIFEST.read_manifest(root))
        for path in root.rglob("*.so"):
            with path.open("rb") as library:
                data = library.read(20)
            if data[:4] != b"\x7fELF" or int.from_bytes(data[18:20], "little") != machine:
                raise ValueError(f"Native library architecture mismatch: {path.name}")


def check_description(data: bytes, commit: str) -> None:
    """Reject unprocessed relative links in a candidate, even if its platform tag is valid."""
    description = data.decode("utf-8").split("\n\n", 1)[1]
    if not description.strip() or description != package_description(description, commit, ROOT):
        raise ValueError("Prepare the wheel with --pypi to resolve README links before publishing")


def inspect_wheel(wheel: Path) -> tuple[Tag, dict]:
    """Validate the wheel without importing or executing any code from it."""
    project, version, number, tags = parse_wheel_filename(wheel.name)
    if project != "hyper-multicore" or version.local or number or len(tags) != 1:
        raise ValueError(f"Expected a single-platform public HyperMulticore wheel: {wheel.name}")
    tag = next(iter(tags))
    info_dir = f"hyper_multicore-{version}.dist-info"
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
            check_description(archive.read(metadata), build["build_commit"])
    return tag, build


def write_candidate(source: Path, repaired: Path, destination: Path, build: dict) -> None:
    """Pin links in the embedded description and preserve all non-metadata files exactly."""
    from wheel.wheelfile import WheelFile  # pylint: disable=import-outside-toplevel

    info = f"hyper_multicore-{build['artifact_version']}.dist-info"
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
                pinned = package_description(description, build["build_commit"], ROOT)
                data = (fields + "\n\n" + pinned).encode("utf-8")
            result.writestr(member, data)


def publish_pair(candidate: Path, destination: Path) -> None:
    """Create the wheel last. Atomic hard links cannot overwrite a concurrent build."""
    checksum = destination.with_suffix(".whl.sha256")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    staged = candidate.with_suffix(".whl.sha256")
    staged.write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    os.link(staged, checksum)
    try:
        os.link(candidate, destination)
    except OSError:
        checksum.unlink()
        raise


def prepare_wheel(source: Path, output: Path) -> Path:
    """Check an existing --all wheel and stage a candidate and checksum outside dist/."""
    tag, build = inspect_wheel(source)
    if tag.platform != f"linux_{build['host_arch']}":
        raise ValueError(f"Expected an original Linux wheel: {source.name}")
    directory = output / build["build_commit"] / "unified" / build["host_arch"]
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source.name.replace("-linux_", f"-{PLATFORM}_")
    checksum = destination.with_suffix(".whl.sha256")
    if destination.exists() or checksum.exists():
        raise FileExistsError(f"Move the previous candidate and checksum before preparing {destination}")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        repaired = staging / "repaired"
        excludes = [arg for name in RUNTIME_LIBRARIES + BUNDLED_LIBRARIES for arg in ("--exclude", name)]
        # Let auditwheel infer the policy from the wheel, including on a different host architecture.
        subprocess.run(["auditwheel", "repair", "--plat", "auto", "--only-plat", *excludes,
                        "--wheel-dir", str(repaired), str(source)], check=True)
        fixed = repaired / destination.name
        if not fixed.is_file():
            raise ValueError(f"Expected {destination.name}; check the build toolchain and glibc baseline")
        candidate = staging / destination.name
        write_candidate(source, fixed, candidate, build)
        inspect_wheel(candidate)
        subprocess.run(["twine", "check", "--strict", str(candidate)], check=True)
        publish_pair(candidate, destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="bash build.sh --pypi", description=__doc__)
    parser.add_argument("wheel", type=Path, help="Original Linux wheel produced by bash build.sh --all")
    print(prepare_wheel(parser.parse_args().wheel, ROOT / "build" / "pypi"))

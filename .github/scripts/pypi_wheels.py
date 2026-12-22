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
"""Inspect selected build artifacts and verify the published PyPI release."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from packaging.utils import parse_wheel_filename
from packaging.version import Version

from _hyper_multicore_bootstrap import load_module
from pypi_wheel import PLATFORM, inspect_wheel

PROJECT = "hyper-multicore"
REPOSITORY = f"mindspore-ai/{PROJECT}"
BUILD_ROOT = f"https://repo.mindspore.cn/mindspore-ai/{PROJECT}/version/"
PYPI_ORIGIN = "https://pypi.org"
DIST = Path("dist")
SOURCE = Path("release-source")


def _get(url: str, *, headers: dict | None = None, stream: bool = False) -> requests.Response:
    # Never forward requests to a different origin or silently follow a moving alias.
    response = requests.get(url, headers=headers, timeout=60, allow_redirects=False, stream=stream)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError(f"Unexpected HTTP {response.status_code} from {url}")
    return response


def _download(url: str, destination: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with _get(url, stream=True) as response, destination.open("xb") as output:
        for chunk in response.iter_content(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {destination.name}")


def _check_build(source: str, version: str, directory: str) -> str:
    """Resolve a lightweight or annotated release tag without checking out its code."""
    if source == f"v{version}":
        ref = f"refs/tags/{source}"
    elif re.fullmatch(r"[0-9a-f]{40}", source):
        ref = source
    else:
        raise ValueError(f"Select a full 40-character commit or the tag v{version}")
    build = r"\d{6}/\d{8}/[a-zA-Z0-9._-]+_([0-9a-f]{40})(?:_newest)?/unified"
    match = re.fullmatch(re.escape(BUILD_ROOT) + build, directory)
    if not match:
        raise ValueError(f"Expected a commit-specific {BUILD_ROOT} build ending in /unified/")
    url = f"https://api.github.com/repos/{REPOSITORY}/commits/{ref}"
    headers = {"Authorization": f"Bearer {os.environ['GH_TOKEN']}"}
    commit = _get(url, headers=headers).json()["sha"]
    if commit != match[1] or (source == ref and commit != source):
        raise ValueError("Build directory does not match the selected commit or release tag")
    return commit


def _release_inputs(root: Path, commit: str) -> tuple[dict, list[tuple[str, str]]]:
    """Read the selected sources as data, using the trusted build helpers from master."""
    guard = load_module("build_publication").SourceGuard(root)
    identity, _ = guard.frozen
    if identity["build_commit"] != commit:
        raise ValueError("The selected checkout does not match the resolved commit")
    config = root / "hyper_multicore/_build"
    matrix = (config / "frameworks.lock.json").read_bytes()
    lock = json.loads(matrix)
    dependencies = (config / "dependencies.lock.json").read_bytes()
    guard.check_source()
    expected = {
        **identity,
        "framework_lock_sha256": hashlib.sha256(matrix).hexdigest(),
        "dependency_lock_sha256": hashlib.sha256(dependencies).hexdigest(),
        "reference_cann": lock["reference_cann"],
    }
    targets = sorted((t["torch_version"], t["pta_build_version"]) for t in lock["targets"])
    return expected, targets


def _check_release(build: dict, version: str, identity: dict, targets: list) -> None:
    """Reject mixed source trees or incomplete framework matrices, even under one Git SHA."""
    if build["artifact_version"] != version or not identity.items() <= build.items():
        raise ValueError("Version, source or build lock mismatch")
    actual = sorted((v["torch_version"], v["pta_version"]) for v in build["variants"])
    if actual != targets:
        raise ValueError("The adapter set differs from the selected framework matrix")


def _select(directory: str, name: str) -> tuple[str, Path]:
    """Fetch one named wheel and its build checksum without listing the directory."""
    match = re.fullmatch(r"[A-Za-z0-9_.+-]+_(aarch64|x86_64)\.whl", name)
    if not match or not name.startswith(PROJECT.replace("-", "_") + "-"):
        raise ValueError("Select exact wheel filenames from this project, without paths or wildcards")
    url = f"{directory}/{match[1]}/{name}"
    checksum, recorded = _get(url + ".sha256").text.split()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum) or recorded != name:
        raise ValueError(f"Invalid build checksum for {name}")
    wheel = DIST / name
    _download(url, wheel, checksum)
    return checksum, wheel


def _summary(manifest: dict, blocked: list, issues: list, build: dict) -> None:
    """Show every approved name and digest on the run page before the environment gate."""
    commit = build["build_commit"]
    mode = "Publication request" if os.environ["DRY_RUN"] == "false" else "Preview only"
    version = os.environ["VERSION"]
    directory = os.environ["BUILD_URL"].rstrip("/")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print(f"## {PROJECT} {version} · {mode}", file=summary)
        source = f"https://github.com/{REPOSITORY}/commit/{commit}"
        print(f"\n[Source {commit}]({source}) · [Build]({directory}/)", file=summary)
        print(f"\nSource digest `{build['source_sha256']}`", file=summary)
        print(f"\nSoCs `{', '.join(build['soc_list'])}` · CANN `{build['cann_version']}` "
              f"(reference `{build['reference_cann']}`) · {len(build['variants'])} framework pairs", file=summary)
        print(f"\n{len(manifest)} selected wheels\n\nWheel | SHA-256 | Platform\n---|---|---", file=summary)
        for name, digest in manifest.items():
            print(f"`{name}` | `{digest}` | {'Blocked' if name in blocked else 'OK'}", file=summary)
        for issue in issues:
            print(f"\n**Blocked** — {issue}", file=summary)


def _publication_issues(version: str, blocked: list, build: dict) -> list[str]:
    """Show release blockers in previews and fail closed when requesting approval."""
    index = requests.get(f"{PYPI_ORIGIN}/pypi/{PROJECT}/{version}/json", timeout=30, allow_redirects=False)
    if index.status_code not in (200, 404):
        raise ValueError(f"Unexpected PyPI response {index.status_code}")
    issues = []
    if index.status_code == 200:
        issues.append("This version already exists on PyPI. Inspect the release before proceeding.")
    if blocked:
        issues.append("Only matching CPython manylinux wheels can be uploaded. No files were retagged.")
    if build["cann_version"] != build["reference_cann"]:
        issues.append("Release builds require the reference CANN version from frameworks.lock.json.")
    return issues


def _prepare() -> None:
    """Preview the explicit selection. Only an eligible publish request can stage it."""
    version = os.environ["VERSION"]
    source = os.environ["SOURCE_REF"]
    directory = os.environ["BUILD_URL"].rstrip("/")
    names = os.environ["WHEELS"].replace(",", " ").split()
    if not names or len(set(names)) != len(names):
        raise ValueError("Select one or more distinct wheel filenames")
    release = Version(version)
    if str(release) != version or release.local:
        raise ValueError("Use a canonical public version")
    commit = _check_build(source, version, directory)
    identity, targets = _release_inputs(SOURCE, commit)
    DIST.mkdir()
    manifest = {}
    first = {}
    blocked = []
    for name in sorted(names):
        manifest[name], wheel = _select(directory, name)
        tag, build = inspect_wheel(wheel)
        _check_release(build, version, identity, targets)
        if not first:
            first = build
        elif any(build[key] != first[key] for key in ("soc_list", "cann_version")):
            raise ValueError("The selection mixes different SoC or CANN builds")
        if tag.platform != f"{PLATFORM}_{build['host_arch']}":
            blocked.append(name)
    subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, sorted(DIST.iterdir()))], check=True)
    issues = _publication_issues(version, blocked, first)
    _summary(manifest, blocked, issues, first)
    if os.environ["DRY_RUN"] == "false":
        if issues:
            raise ValueError(" ".join(issues))
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            print(f"manifest={json.dumps(manifest)}", file=output)


def _published_json(url: str, file_count: int = 0) -> dict:
    """Wait for PyPI's read endpoints to reflect a new upload and its attestations."""
    for _ in range(5):
        try:
            record = _get(url).json()
            if not file_count or len(record["urls"]) >= file_count:
                return record
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
        time.sleep(10)
    return _get(url).json()


def _verify_signature(wheel: Path, version: str) -> None:
    provenance = _published_json(f"{PYPI_ORIGIN}/integrity/{PROJECT}/{version}/{wheel.name}/provenance")
    expected = {"kind": "GitHub", "repository": REPOSITORY, "workflow": "publish-pypi.yml", "environment": "pypi"}
    bundles = provenance["attestation_bundles"]
    if not bundles or any(not b["attestations"] or not expected.items() <= b["publisher"].items() for b in bundles):
        raise ValueError(f"Missing proof or unexpected publisher for {wheel.name}")
    proof = wheel.with_suffix(".provenance.json")
    proof.write_text(json.dumps(provenance), encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "pypi_attestations", "verify", "pypi",
        "--repository", f"https://github.com/{REPOSITORY}", "--provenance-file", str(proof), str(wheel),
    ], check=True)


def _verify() -> None:
    """Compare the public release to the approved bytes and check each wheel without importing it."""
    version = os.environ["VERSION"]
    expected = json.loads(os.environ["MANIFEST"])
    release = _published_json(f"{PYPI_ORIGIN}/pypi/{PROJECT}/{version}/json", len(expected))
    files = {entry["filename"]: entry for entry in release["urls"]}
    if not expected or files.keys() != expected.keys():
        raise ValueError("PyPI file list differs from the approved list")
    DIST.mkdir()
    for name, digest in expected.items():
        entry = files[name]
        if entry["yanked"] or entry["digests"]["sha256"] != digest:
            raise ValueError(f"Unexpected PyPI record for {name}")
        url = urlsplit(entry["url"])
        if url.scheme != "https" or url.netloc != "files.pythonhosted.org" or not url.path:
            raise ValueError(f"Unexpected download location for {name}")
        wheel = DIST / name
        _download(entry["url"], wheel, digest)
        _verify_signature(wheel, version)
        tag = min(parse_wheel_filename(name)[3], key=str)
        with tempfile.TemporaryDirectory() as target:
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--no-compile",
                "--target", target, "--platform", tag.platform, "--abi", tag.abi,
                "--implementation", "cp", "--python-version", tag.interpreter[2:], str(wheel),
            ], check=True)
    print(f"Verified all {len(files)} files, signatures and offline target installs")


if __name__ == "__main__":
    {"prepare": _prepare, "verify": _verify}[sys.argv[1]]()

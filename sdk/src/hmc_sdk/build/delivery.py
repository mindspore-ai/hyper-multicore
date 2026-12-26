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
"""Package Python facades with local Linux shared libraries, without a runtime SDK dependency."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import re
import struct
from tempfile import TemporaryDirectory

from .external import inventory


def _check_library(header: bytes) -> None:
    """Match the ELF class, byte order, file type and machine to the wheel platform."""
    machine = {"aarch64": 183, "x86_64": 62}.get(platform.machine())
    if (len(header) < 64 or header[:6] != b"\x7fELF\x02\x01"
            or struct.unpack_from("<HH", header, 16) != (3, machine)):
        raise ValueError("Expected a shared library for the current Linux host")


def _tag():
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise ValueError("Only native Linux shared libraries are supported")
    return f"py3-none-linux_{platform.machine()}"


def package(workdir: Path, output: Path, name: str, version: str) -> Path:
    """Produce a platform wheel for a Python facade using a C ABI."""
    from wheel.wheelfile import WheelFile  # pylint: disable=import-outside-toplevel

    if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) or not re.fullmatch(r"[0-9]+(\.[0-9]+){1,2}", version):
        raise ValueError("Expected a distribution identifier and a numeric release")
    identity = (workdir / "product.json").read_text(encoding="utf-8")
    payload = workdir / "payload"
    files = inventory(payload)
    if files != json.loads(identity)["files"]:
        raise ValueError("Staged payload changed after build")
    tag = _tag()
    info = f"{name}-{version}.dist-info"
    output.mkdir(parents=True, exist_ok=True)
    result = output / f"{name}-{version}-{tag}.whl"
    if result.exists():
        raise FileExistsError(f"Use a fresh destination for each release and target: {result}")
    with TemporaryDirectory(dir=output) as staging:
        path = Path(staging) / result.name
        with WheelFile(str(path), "w") as archive:
            for entry in files:
                archive.write(str(payload / entry), entry)
            archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                             "Requires-Python: >=3.10\n")
            archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nGenerator: hmc-sdk\n"
                             f"Root-Is-Purelib: false\nTag: {tag}\n")
            archive.writestr(f"{info}/product.json", identity)
        verify(path)
        path.replace(result)
    return result


def _verify_module_layout(identity):
    modules = {name.split("/")[0] for name in identity["files"]}
    for module in modules:
        entries = [name for name in identity["files"] if name.startswith(module + "/")]
        if len(entries) != 2 or f"{module}/__init__.py" not in entries:
            raise ValueError("Each module requires a facade and one library")


def _verify_wheel_files(names, archive, metadata, identity):
    for path in names:
        data = archive.read(path)
        if path in metadata:
            continue
        if (not re.fullmatch(r"[a-zA-Z_]\w*/(__init__\.py|lib\w+\.so)", path)
                or hashlib.sha256(data).hexdigest() != identity["files"][path]):
            raise ValueError(f"Unexpected or changed file: {path}")
        if path.endswith(".so"):
            _check_library(data)


def verify(product: Path, target: str | None = None) -> dict:
    """Verify RECORD hashes and exact deployment contents without importing user code."""
    from wheel.wheelfile import WheelFile  # pylint: disable=import-outside-toplevel

    with WheelFile(str(product)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or not product.name.endswith(f"-{_tag()}.whl"):
            raise ValueError("Duplicate member or incompatible wheel platform")
        info, = [path.split("/")[0] for path in names if path.endswith(".dist-info/product.json")]
        identity = json.loads(archive.read(f"{info}/product.json"))
        if target is not None and identity["target"] != target:
            raise ValueError("Wheel target differs from the requested device")
        metadata = {f"{info}/{name}" for name in ("WHEEL", "METADATA", "RECORD", "product.json")}
        if set(names) != set(identity["files"]) | metadata or not identity["files"]:
            raise ValueError("Unexpected wheel contents")
        _verify_module_layout(identity)
        _verify_wheel_files(names, archive, metadata, identity)
    return identity

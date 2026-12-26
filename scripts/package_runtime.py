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
"""Export a relocatable, checksum-verified runtime from one complete native stage."""

import argparse
import hashlib
import io
import runpy
from pathlib import Path
import tarfile
import tempfile


def package(stage: Path, output: Path) -> None:
    """Publish only recorded runtime files and notices. Reject stale, missing or redirected resources."""
    project = Path(__file__).resolve().parents[1]
    root = stage / "hyper_multicore"
    if output.resolve().is_relative_to(stage.resolve()):
        raise ValueError("Use an independent output and a real runtime directory")
    validate = runpy.run_path(str(project / "sdk/product.py"))["validate_runtime"]
    resources = validate(root, project / "packaging/product.toml")
    sources = {f"runtime/hyper_multicore/{name}": value for name, value in resources.items()}
    for name in ("LICENSE", "Third_Party_Open_Source_Software_Notice"):
        sources[name] = (project / name, None)
    sources["README.md"] = (project / "docs/runtime.md", None)
    _publish(sources, output)


def _publish(sources: dict[str, tuple[Path, str | None]], output: Path) -> None:
    """Check each file while packing and replace the destination only on success."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        candidate = Path(work) / "runtime.tar.gz"
        checks = []
        with tarfile.open(candidate, "w:gz") as archive:
            for name, (path, digest) in sorted(sources.items()):
                if any(char in name for char in ("\n", "\r", "\\")):
                    raise ValueError(f"Unsupported archive name: {name!r}")
                data = path.read_bytes()
                actual = hashlib.sha256(data).hexdigest()
                if digest is not None and actual != digest:
                    raise ValueError(f"Changed runtime resource: {name}")
                entry = tarfile.TarInfo(name)
                entry.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
                checks.append(f"{actual}  {name}\n")
            manifest = "".join(checks).encode()
            entry = tarfile.TarInfo("SHA256SUMS")
            entry.size = len(manifest)
            archive.addfile(entry, io.BytesIO(manifest))
        candidate.replace(output)


def main() -> None:
    """Accept a stage directory from a local or standalone build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination .tar.gz outside the stage")
    parser.add_argument("--stage", type=Path, default=Path("build/stage"))
    args = parser.parse_args()
    package(args.stage, args.output)


if __name__ == "__main__":
    main()

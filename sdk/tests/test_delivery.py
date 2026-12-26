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
"""Exercise the standalone delivery contract without CANN or hardware."""

import json
from pathlib import Path
import shutil
import zipfile

import pytest

from hmc_sdk.build.delivery import package, verify
from hmc_sdk.build.external import build, prepare


def _component(tmp_path, name):
    """Make an editable local C ABI project with a distinct identity."""
    root = shutil.copytree(Path(__file__).parents[1] / "examples/scale", tmp_path / name)
    # The SDK may have been exported read-only. Mutate only this temporary fixture.
    for path in (root, root / "component.toml", root / "build.py"):
        path.chmod(path.stat().st_mode | 0o200)
    source = root / "component.toml"
    source.write_text(source.read_text().replace("scale", name).replace("Scale", name.title()))
    (root / "scale.asc").rename(root / f"{name}.asc")
    (root / "acme_scale.py").rename(root / f"acme_{name}.py")
    (root / "build.py").write_text(f'''import pathlib, subprocess
subprocess.run(["c++", "-x", "c++", "-shared", "-fPIC", "-", "-o", "lib{name}.so"],
               input=b"extern \\"C\\" int Test() {{ return 101; }}", check=True)
''')
    return root


def test_stale_source_rejected_before_execution(tmp_path):
    """Changing the component or build SDK invalidates the plan."""
    root = _component(tmp_path, "example")
    document = prepare([root], "arch35", "test")
    with pytest.raises(ValueError, match="outside"):
        build([root], document, root / "bad", "test")
    (root / "build.py").write_text("raise RuntimeError('must not run')")
    with pytest.raises(ValueError, match="changed"):
        build([root], document, tmp_path / "work", "test")
    assert not (tmp_path / "work").exists()


def test_combine_and_verify(tmp_path):
    """Two independent components can reuse an opcode without sharing object paths."""
    pytest.importorskip("wheel.wheelfile")
    if not shutil.which("c++"):
        pytest.skip("C++ compiler required for the ELF test")
    roots = [_component(tmp_path, name) for name in ("first", "second")]
    plan = prepare(roots, "arch35", "test")
    assert plan == prepare(roots[::-1], "arch35", "test")
    work = tmp_path / "work"
    build(roots, plan, work, "test")
    path = package(work, tmp_path, "example", "1.0")
    assert verify(path, "arch35") == json.loads((work / "product.json").read_text())
    with pytest.raises(ValueError, match="target"):
        verify(path, "arch22")
    with pytest.raises(FileExistsError):
        package(work, tmp_path, "example", "1.0")
    (work / "payload/acme_first/libfirst.so").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        package(work, tmp_path, "example", "1.1")
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("leftover.o", b"unrelated")
    with pytest.raises(ValueError, match="contents"):
        verify(path)

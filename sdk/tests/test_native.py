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
"""Exercise the exported native frontend without framework imports or a CANN installation."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from hmc_sdk.build.native import initialize, stage
from hmc_sdk.providers.comm.options import ShmemTransferEngine, set_transfer_engine
from hmc_sdk.providers.compute.tiling import clear, get_tiling, register_tiling, tiling_scope


def _plan(root, dest, comm=False):
    dest.mkdir()
    request = {"components": ["vector_double"], "targets": ["arch22", "arch35"],
               "pins": {"shmem": {"commit": "test"}} if comm else {},
               "variants": [], "toolchain": "host-test"}
    subprocess.run([sys.executable, str(root / "sdk/plan.py"), str(dest), json.dumps(request)],
                   cwd=dest, env={**os.environ, "PYTHONPATH": str(root / "sdk/src")}, check=True)
    return json.loads((dest / "plan.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("comm", [False, True])
def test_user_component_closure(tmp_path, comm):
    """Each workspace has one user project and the staged SDK, even with SHMEM enabled."""
    project = tmp_path / "my-source"
    initialize(project, shmem=comm)
    root = tmp_path / "clean"
    assert stage([project], root) == ["vector_double"]
    assert not (root / "products").exists() and not (root / "hyper_multicore").exists()
    assert {p.name for p in (root / "operators").iterdir()} == {"vector_double"}
    plan = _plan(root, tmp_path / "out", comm)
    assert plan["host_entries"] == ["SdkVectorDouble"]
    component, = plan["components"]
    hashes = dict(component["file_hashes"])
    assert "torch/hmc_sdk/torch/cached_op_api.h" in hashes
    assert "recipes/vector_double/component.toml" in hashes
    for filename in ("shmem/__init__.py", "shmem/_lifecycle.py", "shmem/_comm/options.py", "_automatic.py"):
        assert (filename in hashes) is comm
    assert not any("mega_moe" in name for name in hashes)
    for name, digest in hashes.items():
        private = name.startswith(("ops/", "torch/csrc/"))
        root = tmp_path / "out" / ("owners/vector_double" if private else "component")
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


def test_native_headers_and_recipe_change_identity(tmp_path):
    """An explicit header need not live underneath include_dirs."""
    project = tmp_path / "source"
    initialize(project)
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace("[sources]", '[sources]\nheaders = ["ops/params.h"]'))
    (project / "native/params.h").write_text("// v1")
    root = tmp_path / "clean"
    stage([project], root)
    path = root / "operators/vector_double"
    before = _plan(root, tmp_path / "before")
    (path / "native/params.h").write_text("// v2")
    changed = _plan(root, tmp_path / "changed")
    recipe = path / "component.toml"
    recipe.write_text(recipe.read_text().replace("[native]", '[native]\nrequired_files = ["torch/vector_double.py"]'))
    after = _plan(root, tmp_path / "after")
    assert len({p["fingerprint"] for p in (before, changed, after)}) == 3


def test_no_overwrite_or_implicit_project_discovery(tmp_path):
    """The caller chooses a fresh destination and each component explicitly."""
    project = tmp_path / "project"
    initialize(project)
    with pytest.raises(FileExistsError):
        initialize(project)
    with pytest.raises(ValueError, match="duplicate"):
        stage([project, project], tmp_path / "twice")
    with pytest.raises(ValueError, match="outside"):
        stage([project], project / "nested")
    with pytest.raises(FileExistsError):
        stage([project], tmp_path)
    (project / "other").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Symlink"):
        stage([project], tmp_path / "linked")


def test_scoped_tiling_and_transfer_fields():
    """A new task table cannot overwrite its caller's tiling position or transport roles."""
    with tiling_scope() as outer:
        register_tiling(17, b"outer")
        with tiling_scope():
            with pytest.raises(KeyError):
                get_tiling(17)
            register_tiling(17, b"inner")
            assert get_tiling(17) == b"inner"
            clear()
        assert outer.get(17) == get_tiling(17) == b"outer"

    class Descriptor:
        extra_value_1 = 34

    task = Descriptor()
    set_transfer_engine(task, "udma")
    assert task.extra_value_1 == 34 | int(ShmemTransferEngine.UDMA)
    set_transfer_engine(task, "mte")
    assert task.extra_value_1 == 34


def test_native_translation_units_and_runtime_resources(tmp_path):
    """Individual translation units and non-Python runtime data are real inputs."""
    project = tmp_path / "project"
    initialize(project)
    manifest = project / "component.toml"
    text = manifest.read_text().replace('["ops/sdk_vector_double"]', '[]')
    manifest.write_text(text.replace("requires = []", 'requires = []\nruntime_files = ["params.json"]'))
    (project / "python/params.json").write_bytes(b'{"factor":2}')
    root = tmp_path / "clean"
    stage([project], root)
    output = tmp_path / "out"
    item, = _plan(root, output)["components"]
    inputs = dict(item["file_hashes"])
    assert "ops/sdk_vector_double/op_kernel/sdk_vector_double.cpp" in inputs
    assert "ops/sdk_vector_double/op_host/sdk_vector_double_tiling.cpp" in inputs
    assert inputs["params.json"] == hashlib.sha256(b'{"factor":2}').hexdigest()


def test_distinct_recipe_owners(tmp_path):
    """Reject both conflicting declarations and an absent recipe before staging."""
    project = tmp_path / "operator"
    initialize(project)
    product = project / "product.toml"
    product.write_text('wrapper = "another"')
    with pytest.raises(ValueError, match="exactly one"):
        stage([project], tmp_path / "ambiguous")
    product.unlink()
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace("[native]", "[other]"))
    with pytest.raises(ValueError, match="exactly one"):
        stage([project], tmp_path / "missing")

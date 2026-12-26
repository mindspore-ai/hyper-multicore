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
"""Exercise the exported SDK outside the repository without site packages."""

import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys


def _contents(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}


def test_exported_sdk_has_no_parent_imports_or_writes(tmp_path, scale_root):
    """Run in a clean interpreter with only the exported source and parser."""
    sdk = Path(__file__).resolve().parents[1]
    exported = shutil.copytree(sdk / "src", tmp_path / "independent", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(sdk / "include", exported / "hmc_sdk_native/include")
    if sys.version_info < (3, 11):
        parser = Path(importlib.util.find_spec("tomli").origin).parent
        shutil.copytree(parser, exported / "tomli")
    before = _contents(exported)
    script = """
import sys
from hmc_sdk import Provider, load_component, resolve
from hmc_sdk.build import include_dir
from hmc_sdk.build.dispatch import bind_dispatch
from hmc_sdk.core.graph import TilePartition
from hmc_sdk.core.queues import strided_views
from hmc_sdk.core.resources import CoreSpec
from hmc_sdk.core.writer import PlanWriter
from hmc_sdk.providers.comm.lease import RuntimeLease
from hmc_sdk.providers.comm.peers import PeerWorkers
writer = PlanWriter({2: 2}, 2, 1)
writer.emit(2, 101, TilePartition(33, 32).count, 32, signals=0)
assert writer.finalize().thresholds == ((0, 2),)
scale = load_component(sys.argv[1])
assert (include_dir() / "hmc_sdk/local_tiles.h").is_file()
assert PeerWorkers(1, 4, (4, 7)).worker(2, 0) == 7
class Runtime:
    users = 0
    def root_members(self, group):
        return tuple(group)
    def acquire(self, root_group, *, heap_size_bytes):
        assert heap_size_bytes == 64
        self.users += 1
    def release(self):
        self.users -= 1
runtime = Runtime()
lease = RuntimeLease(runtime, (0, 1), 0)
assert lease.acquire(64) and not lease.acquire(64) and runtime.users == 1
lease.release()
lease.release()
assert runtime.users == 0
class QueueRuntime(Runtime):
    def acquire(self, root_group, *, heap_size_bytes, default_udma_qp_count=None):
        assert default_udma_qp_count == 4
        super().acquire(root_group, heap_size_bytes=heap_size_bytes)
runtime = QueueRuntime()
lease = RuntimeLease(runtime, (0, 1), 0)
assert lease.acquire(64, default_udma_qp_count=4)
assert not lease.acquire(64, default_udma_qp_count=2) and runtime.users == 1
lease.release()
assert runtime.users == 0
assert len(strided_views(2, CoreSpec(1, 2).num_vector_cores, 0, 5)) == 2
table = bind_dispatch(scale, "scale", "arch35", {"plan.lower_rows": lambda t, w, n: w.emit(2, t.local_id, n, 32)})
compiled = table.compile([(101, 2)], workers={2: 2}, task_capacity=2)
assert "impl.ScaleRows(task)" in table.device_header(compiled)
core = Provider("core", "1", "1" * 64, ("arch35",))
plan = resolve([scale], ["arch35"], lock=[core])
assert plan.host_entries == ("AcmeScale",)
assert not set(sys.modules).intersection({"hyper_multicore", "torch", "torch_npu"})
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", script, str(scale_root)], cwd=exported,
                   env={}, check=True, timeout=30)
    assert before == _contents(exported)


def test_runtime_without_build_packages(tmp_path):
    """Install just the package entry and Core, with no site packages or PYTHONPATH."""
    source = Path(__file__).resolve().parents[1] / "src" / "hmc_sdk"
    target = tmp_path / "hmc_sdk"
    shutil.copytree(source / "core", target / "core")
    shutil.copyfile(source / "__init__.py", target / "__init__.py")
    probe = """
import sys
from hmc_sdk.core.runtime import allocate_runtime_config, serialize_runtime_config
assert callable(allocate_runtime_config) and callable(serialize_runtime_config)
assert not any(name.startswith(('hmc_sdk.build', 'hmc_sdk.contract', 'hmc_sdk.providers', 'torch'))
               for name in sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-E", "-S", "-c", probe], cwd=tmp_path, check=True)

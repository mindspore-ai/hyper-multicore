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
"""Compile the actual generated static dispatch with minimal component implementations."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

from hmc_sdk import load_component
from hmc_sdk.build import include_dir
from hmc_sdk.build.dispatch import bind_dispatch


def _tiles(task, writer, count):
    return writer.emit(2, task.local_id, count, 32)


def test_program_binding_and_wrong_lowering(scale_root):
    """Reject missing or incompatible Host callbacks before program execution."""
    component = load_component(scale_root)
    with pytest.raises(ValueError, match="Missing Host lowering"):
        bind_dispatch(component, "scale", "arch35", {})
    registered = {"plan.lower_rows": _tiles}
    table = bind_dispatch(component, "scale", "arch35", registered)
    registered.clear()
    with pytest.raises(ValueError, match="Unknown task"):
        table.compile([(102, 3)], workers={2: 2}, task_capacity=3)
    compiled = table.compile([(101, 3)], workers={2: 2}, task_capacity=3)
    assert compiled.plan.queues == ((2, (0, 1, 2)),)
    assert table.labels() == {101: "ScaleRows"}
    wrong = bind_dispatch(component, "scale", "arch35",
                          {"plan.lower_rows": lambda _, w, count: w.emit(1, 101, count, 32)})
    with pytest.raises(ValueError, match="does not match"):
        wrong.compile([(101, 1)], workers={1: 1}, task_capacity=1)


def test_generated_dispatch_and_completion_are_program_local(scale_root, tmp_path):
    """Reuse an opcode with different kernels, including provider-owned completion."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler required")
    path = scale_root / "component.toml"
    source = path.read_text(encoding="utf-8")
    other = source[source.index("[[programs]]"):].replace("scale", "grad").replace("Scale", "Grad")
    path.write_text(source + "\n" + other.replace('"worker"', '"provider"'), encoding="utf-8")
    component = load_component(scale_root)
    first = bind_dispatch(component, "scale", "arch35", {"plan.lower_rows": _tiles})
    second = bind_dispatch(component, "grad", "arch35", {"plan.lower_rows": _tiles})
    assert first.symbol != second.symbol
    assert first.labels() == {101: "ScaleRows"} and second.labels() == {101: "GradRows"}
    original = first.compile([(101, 1)], workers={2: 1}, task_capacity=1)
    with pytest.raises(ValueError, match="stale program mapping"):
        second.device_header(original)
    for table in (first, second):
        compiled = table.compile([(101, 1)], workers={2: 1}, task_capacity=1)
        (tmp_path / f"{table.symbol}.h").write_text(table.device_header(compiled), encoding="utf-8")
    code = f"""
#define __aicore__
#include <cassert>
#include "hmc_sdk/local_tiles.h"
#include "{first.symbol}.h"
#include "{second.symbol}.h"
using A = {first.symbol};
using B = {second.symbol};
struct Ops {{
  int count = 0;
  void ScaleRows(int value) {{ count += value; }}
  void GradRows(int value) {{ count -= value; }}
  unsigned seen[9] = {{}};
  void ScaleRows(const HmcSdk::Tile &tile) {{
    assert(tile.offset < 2051 && tile.offset % 256 == 0);
    assert(tile.count == (tile.offset == 2048 ? 3 : 256));
    ++seen[tile.offset / 256];
  }}
  void GradRows(const HmcSdk::Tile &) {{ assert(false); }}
}};
int main() {{
  Ops ops;
  assert(A::Run<true>(101, ops, 3) == A::Completion::Worker);
  assert(B::Run<true>(101, ops, 2) == B::Completion::Provider);
  assert(A::Run<false>(101, ops, 7) == A::Completion::Invalid);
  assert(B::Run<true>(102, ops, 7) == B::Completion::Invalid);
  assert(ops.count == 1);
  for (unsigned lane = 0; lane < 4; ++lane) {{
    assert((HmcSdk::RunLocalTiles<A, true>(lane, 4, 2051, 256, 101, ops)));
  }}
  for (unsigned visits : ops.seen) assert(visits == 1);
  assert((!HmcSdk::RunLocalTiles<A, true>(0, 0, 2051, 256, 101, ops)));
  assert((!HmcSdk::RunLocalTiles<A, true>(0, 1, 2051, 0, 101, ops)));
  assert((!HmcSdk::RunLocalTiles<A, true>(0, 1, 2051, 256, 102, ops)));
  assert((!HmcSdk::RunLocalTiles<B, true>(0, 1, 2051, 256, 101, ops)));
}}
"""
    command = [compiler, "-std=c++17", "-I", str(include_dir()), "-x", "c++", "-", "-o", str(tmp_path / "check")]
    subprocess.run(command, input=code, text=True, check=True, cwd=tmp_path)
    subprocess.run([str(tmp_path / "check")], check=True)
    missing = subprocess.run(command, input=code.replace("void GradRows", "void Missing"),
                             text=True, capture_output=True, cwd=tmp_path, check=False)
    assert missing.returncode and "GradRows" in missing.stderr

@pytest.mark.parametrize("arch", ["arch22", "arch35"])
def test_standalone_scale_plan(tmp_path, arch):
    """Build both entries from the real component without device packages."""
    source = Path(__file__).resolve().parents[1] / "examples/scale"
    example = shutil.copytree(source, tmp_path / "external scale")
    generate = runpy.run_path(str(example / "build.py"))["generate"]
    destination = tmp_path / "generated"
    generate(destination, arch, 2051)
    header = (destination / "scale_plan.h").read_text(encoding="utf-8")
    labels = json.loads((destination / "labels.json").read_text(encoding="utf-8"))
    assert "kWorkers = 4u" in header
    assert header.count("case 101u") == 2
    assert labels["forward"]["tasks"] == {"101": "Scale"}
    assert labels["backward"]["tasks"] == {"101": "ScaleGrad"}
    assert labels["forward"]["handle"] != labels["backward"]["handle"]
    for invalid in (0, 1 << 32):
        with pytest.raises(ValueError, match="uint32"):
            generate(destination, arch, invalid)

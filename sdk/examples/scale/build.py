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
"""Build a bounded FP32 Scale example from an installed SDK and CANN."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
import subprocess

from hmc_sdk import load_component
from hmc_sdk.build import include_dir
from hmc_sdk.build.dispatch import bind_dispatch
from hmc_sdk.core.graph import TilePartition

ROOT = Path(__file__).resolve().parent
ARCHES = {"arch22": "2201", "arch35": "3510"}


def _tiles(task, writer, partition):
    return writer.emit(2, task.local_id, partition.count, partition.tile)


def generate(output: Path, target: str, elements: int) -> None:
    """Compile both Program-local tables and their shared strided work partition."""
    if not 0 < elements < 1 << 32:
        raise ValueError("elements must be a positive uint32")
    component = load_component(ROOT)
    partition = TilePartition(elements, 256)
    workers = min(4, partition.count)
    code = ["#pragma once", f"constexpr unsigned kElements = {elements}u, kTile = {partition.tile}u;",
            f"constexpr unsigned kWorkers = {workers}u;"]
    labels = {}
    for entry in ("forward", "backward"):
        table = bind_dispatch(component, entry, target, {"plan.tiles": _tiles})
        opcode, = table.tasks
        compiled = table.compile([(opcode, partition)], workers={2: workers}, task_capacity=partition.count)
        plan = compiled.plan
        span, = plan.spans
        if plan.queues != ((2, tuple(span.ids)),):
            raise ValueError("Scale requires an unmodified strided queue")
        code.extend([table.device_header(compiled), f"using {entry.title()} = {table.symbol};",
                     f"constexpr unsigned k{entry.title()}Id = {span.opcode}u;"])
        labels[entry] = {"handle": asdict(table.handle), "tasks": table.labels()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "scale_plan.h").write_text("\n".join(code) + "\n", encoding="utf-8")
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Build outside the component tree using the current CANN installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=ARCHES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--elements", type=int, default=2051, help="Maximum number of input elements")
    args = parser.parse_args()
    output = args.output.resolve()
    generate(output, args.target, args.elements)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    includes = ("asc", "asc/include", "asc/include/interface", "asc/include/utils", "asc/impl",
                "include", "include/runtime", "pkg_inc", "pkg_inc/runtime")
    subprocess.run(["bisheng", "-x", "asc", "--npu-arch=dav-" + ARCHES[args.target], "--cce-auto-sync=off",
                    "-std=c++17", "-O2", "-fPIC", "-c", str(ROOT / "scale.asc"),
                    "-I" + str(output), "-I" + str(include_dir()),
                    *("-I" + str(cann / item) for item in includes), "-o", "scale.o"], cwd=output, check=True)
    subprocess.run(["g++", "-shared", "scale.o", "-L" + str(cann / "lib64"), "-Wl,-z,defs", "-lascendc_runtime",
                    "-lprofapi", "-lmmpa", "-lc_sec", "-lunified_dlog", "-lascendcl", "-lruntime",
                    "-o", "libscale.so"], cwd=output, check=True)


if __name__ == "__main__":
    main()

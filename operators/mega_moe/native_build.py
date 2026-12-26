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
"""Native contributions for expert computation, routing and replica placement."""

from __future__ import annotations

from pathlib import Path
import runpy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hmc_sdk.build.context import CommunicationTarget, NativeBuildContext

_ROOT = Path(__file__).resolve().parent
_BUILDER = _ROOT / "build_replica.py"
_REPLICA = _ROOT / "python/hot_replica"
_CAPABILITY = runpy.run_path(str(_ROOT / "python/_capability_replica.py"))


def _toolchain(target: CommunicationTarget) -> list:
    return ["--library-dir", target.library_dir, "--includes", *target.includes,
            "--libraries", *target.libraries]


def common_artifacts(ctx: NativeBuildContext) -> None:
    """Build target utilities, including on a vendor cache hit."""
    for target in ctx.targets:
        if target.backend == "arch35":
            if ctx.export_headers is None:
                raise ValueError("The indexed route requires the SDK header export service")
            headers = ctx.workspace / "route-sort-headers"
            ctx.export_headers("token_permute.forward", headers / "moe_init_routing_v2", backend=target.backend)
            ctx.export_headers("common_headers.include", headers / "shared/common/include", backend=target.backend)
        replica = _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].get(target.backend)
        if replica and replica[0] in ctx.socs:
            output = target.device_output / "hot_replica"
            ctx.run_python([_BUILDER, "--phase", "common", "--npu-arch", target.npu_arch,
                            "--output-dir", output, *_toolchain(target)],
                           label=f"compile-hot_replica-device-{target.backend}", target=target)
            ctx.check_library(output / "libhmc_hot_replica_kernels.so", target=target)


def shared_host(ctx: NativeBuildContext) -> None:
    """Build the host planner once for all framework versions."""
    if any(soc in ctx.socs for soc, _ in _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].values()):
        ctx.run_python([_BUILDER, "--phase", "planner", "--output-dir", ctx.host_output],
                       label="compile-shared-hot_replica-planner")
        ctx.check_library(ctx.host_output / _CAPABILITY["PLANNER"])


def torch_definitions(ctx: NativeBuildContext) -> list[str]:
    """Supply the route headers and utility targets to Torch."""
    archs = sorted({str(target.npu_arch) for target in ctx.targets})
    return [f"-DHP_ROUTE_SORT_HEADERS={ctx.workspace / 'route-sort-headers'}",
            f"-DHP_MULTICORE_NPU_ARCHS={';'.join(archs)}"]


def adapter(ctx: NativeBuildContext) -> dict:
    """Build and load the bridge only on supported targets."""
    target, = ctx.targets
    replica = _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].get(target.backend)
    if not replica or replica[0] not in ctx.socs:
        return {}
    if target.adapter_output is None or not ctx.variant or not ctx.cxx_standard:
        raise ValueError("The replica bridge requires an adapter output, a variant and a C++ standard")
    output = target.adapter_output / "hot_replica"
    device = target.device_output / "hot_replica"
    ctx.run_python([_BUILDER, "--phase", "adapter", "--device-root", device,
                    "--cxx-standard", ctx.cxx_standard, "--output-dir", output, *_toolchain(target)],
                   label=f"compile-{ctx.variant}-hot_replica-{target.backend}", target=target)
    ctx.check_library(output / "_hot_replica_shared_bridge.so", target=target, dependencies=(output, device))
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "from planner.receive import load_replica_planner; load_replica_planner(Path(sys.argv[2]))")
    ctx.run_python(["-c", code, _REPLICA, ctx.host_output / _CAPABILITY["PLANNER"]],
                   label=f"load-planner-{ctx.variant}", target=target)
    return {replica[1]: _CAPABILITY["hot_replica_bf16_paths"](ctx.layout, ctx.variant, target.backend)}


def capabilities(backend: str, socs: list[str]) -> dict:
    """Declare the supported communication features."""
    if backend == "arch22" and "ascend910_93" in socs:
        return {"bf16_replica_partials": True, "bf16_pull_runtime_rows": True}
    return {}

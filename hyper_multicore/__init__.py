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
"""Torch-only Multicore business APIs and generic diagnostic integration."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from hyper_multicore.modules.mega_moe.numerics import (
    MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions

if TYPE_CHECKING:
    from hyper_multicore.diagnostics import (
        MegaKernelDiagnostics, prepare_mega_kernel_diagnostics, validate_mega_kernel_diagnostic_contract,
    )
    from hyper_multicore.modules.mega_gate.module import MegaGate
    from hyper_multicore.modules.mega_mhc.module import MegaMhc
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts
    from hyper_multicore.modules.mega_moe.routing import HotReplicaPlanner, MegaMoeRoutingOptions, MoonEPPlanner

__all__ = [
    "SiTUGLUParameters", "SwiGLUParameters",
    "MegaGate", "MegaMhc", "MegaMoeExperts", "MegaMoeNumericsOptions", "MegaMoeRecomputeOptions",
    "MegaMoeRoutingOptions", "HotReplicaPlanner", "MoonEPPlanner",
    "MegaKernelDiagnostics",
    "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
]


def __dir__() -> list[str]:  # pylint: disable=invalid-name
    """Expose public entry points without loading their execution dependencies."""
    return sorted(set(globals()).union(__all__, {"diagnostics"}))


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Load optional multicore modules only when their API is requested."""
    if name == "MegaMhc":
        from hyper_multicore.modules.mega_mhc.module import (  # pylint: disable=import-outside-toplevel
            MegaMhc as value,
        )
    elif name == "MegaGate":
        from hyper_multicore.modules.mega_gate.module import (  # pylint: disable=import-outside-toplevel
            MegaGate as value,
        )
    elif name == "MegaMoeExperts":
        from hyper_multicore.modules.mega_moe.module import (  # pylint: disable=import-outside-toplevel
            MegaMoeExperts as value,
        )
    elif name in ("MegaMoeRoutingOptions", "HotReplicaPlanner", "MoonEPPlanner"):
        from hyper_multicore.modules.mega_moe import routing  # pylint: disable=import-outside-toplevel
        value = getattr(routing, name)
    elif name in ("diagnostics", "MegaKernelDiagnostics", "prepare_mega_kernel_diagnostics",
                  "validate_mega_kernel_diagnostic_contract"):
        diagnostics = import_module(".diagnostics", __name__)
        value = diagnostics if name == "diagnostics" else getattr(diagnostics, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value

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

from typing import TYPE_CHECKING, Any

from hyper_multicore.modules.mega_moe.numerics import (
    MegaMoeNumericsOptions, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.diagnostics import (
    MegaKernelDiagnostics, prepare_mega_kernel_diagnostics, validate_mega_kernel_diagnostic_contract,
)

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.placement_options import MegaMoePlacementOptions
    from hyper_multicore.modules.base_planner import BasePlanner, ExpertPlacement, PlacementRequest
    from hyper_multicore.modules.mega_gate.module import MegaGate
    from hyper_multicore.modules.mega_mhc.module import MegaMhc
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts
    from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayEngine, KdaChunkReplayPool
    from hyper_multicore.modules.mega_kda.module import MegaKda

__all__ = [
    "BasePlanner", "ExpertPlacement", "PlacementRequest", "SiTUGLUParameters", "SwiGLUParameters",
    "MegaGate", "MegaMhc", "MegaMoeExperts", "MegaKda",
    "KdaChunkReplayEngine", "KdaChunkReplayPool", "MegaMoeNumericsOptions",
    "MegaMoePlacementOptions", "MegaKernelDiagnostics",
    "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
]


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Load optional multicore modules only when their API is requested."""
    if name in ("BasePlanner", "ExpertPlacement", "PlacementRequest"):
        from hyper_multicore.modules import base_planner  # pylint: disable=import-outside-toplevel

        value = getattr(base_planner, name)
    elif name == "MegaMoePlacementOptions":
        from hyper_multicore.modules.mega_moe.placement_options import (  # pylint: disable=import-outside-toplevel
            MegaMoePlacementOptions as value,
        )
    elif name == "MegaMhc":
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
    elif name == "MegaKda":
        from hyper_multicore.modules.mega_kda.module import (  # pylint: disable=import-outside-toplevel
            MegaKda as value,
        )
    elif name in ("KdaChunkReplayEngine", "KdaChunkReplayPool"):
        from hyper_multicore.modules.mega_kda import chunk_replay  # pylint: disable=import-outside-toplevel

        value = getattr(chunk_replay, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value

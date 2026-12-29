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
"""Public experimental APIs whose signatures may change between releases.

These APIs support the documented behavior in the current release, but do not
carry the compatibility guarantees of the stable model-facing interfaces.
Importing tuning options does not load the MegaMoe executor or initialize an
NPU runtime. The built-in planners now live at the package root. Explicit
legacy imports resolve to the same classes for compatibility.
"""

from typing import TYPE_CHECKING, Any

from hyper_multicore.modules.mega_moe import routing as _routing
from hyper_multicore.modules.mega_moe.hot_replica.planner.api import BasePlanner, ExpertPlacement, PlacementRequest

from ._mega_moe import (
    CubeScheduleOptions, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    PhaseScheduleOptions, VectorScheduleOptions,
)

HotReplicaPlanner = _routing.HotReplicaPlanner
MoonEPPlanner = _routing.MoonEPPlanner


if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.joint_replay import JointReplay
    from hyper_multicore.modules.mega_moe.bounded import bounded_push
    from hyper_multicore.modules.mega_moe.joint import JointMegaMoeExperts

__all__ = [
    "JointReplay",
    "bounded_push",
    "JointMegaMoeExperts",
    "MegaMoeTuningOptions", "MegaMoeSchedulerOptions", "MegaMoePriorityOptions",
    "CubeScheduleOptions", "VectorScheduleOptions", "PhaseScheduleOptions",
    "BasePlanner", "ExpertPlacement", "PlacementRequest", "HotReplicaPlanner", "MoonEPPlanner",
]


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Import tensor APIs only when explicitly requested."""
    # pylint: disable=import-outside-toplevel
    if name == "bounded_push":
        from hyper_multicore.modules.mega_moe.bounded import bounded_push
        globals()[name] = bounded_push
        return bounded_push
    if name == "JointReplay":
        from hyper_multicore.modules.mega_moe.joint_replay import JointReplay
        globals()[name] = JointReplay
        return JointReplay
    if name == "JointMegaMoeExperts":
        from hyper_multicore.modules.mega_moe.joint import JointMegaMoeExperts
        globals()[name] = JointMegaMoeExperts
        return JointMegaMoeExperts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

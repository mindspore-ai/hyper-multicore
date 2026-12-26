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
NPU runtime.
"""

from hyper_multicore.modules.mega_moe.backends.bf16.selective import MergedOutput
from hyper_multicore.modules.mega_moe.hot_replica.planner.api import BasePlanner, ExpertPlacement, PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.planner.bf16_moonep import BF16MoonEPPlanner
from hyper_multicore.modules.mega_moe.hot_replica.planner.hot_replica import HotReplicaPlanner
from hyper_multicore.modules.mega_moe.hot_replica.planner.moonep import MoonEPPlanner

from ._mega_moe import (
    CubeScheduleOptions, MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions,
    PhaseScheduleOptions, VectorScheduleOptions,
)

__all__ = [
    "MegaMoeTuningOptions", "MegaMoeSchedulerOptions", "MegaMoePriorityOptions",
    "CubeScheduleOptions", "VectorScheduleOptions", "PhaseScheduleOptions",
    "BF16MoonEPPlanner", "MergedOutput", "BasePlanner", "ExpertPlacement", "PlacementRequest", "HotReplicaPlanner", "MoonEPPlanner",
]

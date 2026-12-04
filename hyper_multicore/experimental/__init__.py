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

from typing import TYPE_CHECKING, Any

from ._mega_moe import MegaMoeTuningOptions, MegaMoeSchedulerOptions

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_muon.distributed import DistributedMegaMuon, MuonShardPlan
    from hyper_multicore.modules.mega_muon.momentum import apply_muon_update_, muon_nesterov_step

__all__ = [
    "DistributedMegaMuon", "MuonShardPlan", "MegaMoeTuningOptions", "MegaMoeSchedulerOptions",
    "apply_muon_update_", "muon_nesterov_step",
]


def __getattr__(name: str) -> Any:
    """Load distributed and vector Muon operations when requested."""
    if name in ("DistributedMegaMuon", "MuonShardPlan"):
        from hyper_multicore.modules.mega_muon import distributed  # pylint: disable=import-outside-toplevel

        value = getattr(distributed, name)
    elif name in ("apply_muon_update_", "muon_nesterov_step"):
        from hyper_multicore.modules.mega_muon import momentum  # pylint: disable=import-outside-toplevel

        value = getattr(momentum, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value

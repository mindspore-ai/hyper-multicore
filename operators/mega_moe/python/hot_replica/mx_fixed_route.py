# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Plan MXFP8 source suffixes without splitting a 64-row reduction group."""

from __future__ import annotations

from typing import Any, Sequence, TYPE_CHECKING
import torch

from hyper_multicore.runtime import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import _upload_route_tensor

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec

# The count header carries only the physical layout choice. All ranks run
# the same K64 planner, including the capacity repair pass.


HOME_PREFIX = 1 << 12


def use_home_prefix(spec: MegaMoeSpec) -> bool:
    """Source-local exchange requires full Dispatch messages and a paired FIFO."""
    return (spec.dispatch_mode == "push" and spec.transport_engine == "udma"
            and spec.dispatch_split >= spec.local_num_tokens
            and not spec.ready_depth and spec.local_experts > 1
            and spec.schedule_policy in ("auto", "two_expert_pipeline"))


class MXDeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(
        self, spec: MegaMoeSpec, rank_nodes: Sequence, device: torch.device, *, mte_edges: Any = (),
        receive_percent: int = 0, slots: int = 1, moon: bool = False, preserve_token_order: bool = False,
    ) -> None:
        """Bind the replica topology and placement limits."""
        self.preserve_token_order = preserve_token_order
        self.moon = moon
        self.slots = slots
        self.width = spec.local_experts + slots
        self.cap = spec.max_receive_rows
        self.receive_percent = receive_percent
        ub = device_ub_bytes(torch.device(device).index)
        if ub is None:
            raise RuntimeError("Device replica planning requires the NPU UB size")
        nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
        allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
        edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
        self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k

    def prepare(self, gathered: torch.Tensor, rank: int, hidden_size: int, prefix: bool) -> tuple:
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        return multicore_ops.capacity_replica_route(
            gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size,
            self.receive_percent, self.slots, prefix, moon=self.moon,
            preserve_token_order=self.preserve_token_order,
        )

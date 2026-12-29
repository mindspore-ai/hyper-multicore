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
"""Bind module-specific CP settings to the KDA task schedule."""

import torch
import torch.distributed as dist

from hyper_multicore.modules.mega_kda.graph import CP_MODE_PREFIX_SUM, MegaKdaScheduleSpec

from hyper_multicore.tasks.mega_kda_plan import replay_enabled, schedule_for_layout


def check_prefix_group(group: dist.ProcessGroup | None, device: torch.device) -> None:
    """Reject mixed or invalid replay settings before a rank starts waiting on its neighbor."""
    try:
        mode = int(replay_enabled())
    except ValueError:
        mode = 2
    # One check per module, outside the steady-state launch path. Even ranks with a
    # malformed setting must participate so peers do not get stuck in a collective.
    flags = torch.tensor([int(mode == i) for i in range(3)], dtype=torch.int32, device=device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    off, on, invalid = flags.tolist()
    if invalid or (off and on):
        raise ValueError("All PrefixSum ranks must agree on HYPER_MEGA_KDA_PREFIX_REPLAY (0 or 1)")


def forward_schedule(device: torch.device, spec: MegaKdaScheduleSpec) -> torch.Tensor:
    """Bind the forward graph before entering the autograd function."""
    replay = spec.cp_size > 2 and spec.cp_mode == CP_MODE_PREFIX_SUM and replay_enabled()
    return schedule_for_layout(device, "forward", spec.num_cube_cores, spec.cp_size, spec.cp_rank, replay)

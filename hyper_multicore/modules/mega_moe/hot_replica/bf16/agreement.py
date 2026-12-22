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
"""Fast agreement for validated single-guest BF16 placements."""
from __future__ import annotations

import struct

import torch
import torch.distributed as dist

from hyper_multicore import _collective


def _packet(signature, report, size: int) -> list[int]:
    """Keep collective shapes independent of local failure, home choice and guest width."""
    # The final eight words preserve the entire dispatch SHA-256 digest.
    fallback = [-1] + [0] * (size + 8)
    if report is not None:
        return fallback
    if signature is None:
        return [0] * (size + 9)
    width, copies, digest = signature
    if width != 1 or len(copies) != size:
        return fallback
    return [1, *(row[0] for row in copies), *struct.unpack("<8i", digest)]


def signatures_agree(signature, report, *, group, device: torch.device) -> bool:
    """Skip object exchange only if every rank observed the same supported result."""
    if not dist.is_initialized():
        return False
    try:
        size = dist.get_world_size(group)
        if size <= 1:
            return False
        local = torch.tensor(_packet(signature, report, size), dtype=torch.int32, device=device)
        gathered = local.new_empty(size * local.numel())
        dist.all_gather_into_tensor(gathered, local, group=group)
        rows = gathered.view(size, -1).cpu().numpy()
        return bool(rows[0, 0] >= 0 and (rows == rows[0]).all())
    except Exception as error:  # pylint: disable=broad-exception-caught
        # Never issue a second collective on a potentially failed process group.
        raise _collective.CollectiveConvergenceError(f"HotReplica planner agreement: {error}") from error

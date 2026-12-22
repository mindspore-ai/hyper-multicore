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
"""Choose expert intervals directly from the receive, slot and link budgets."""
from __future__ import annotations

from ...capacity import _capacity_factor


def receive_percent(factor: float | None) -> int | None:
    """Encode a HotReplica multiplier exactly for the device policy."""
    if factor is None:
        return None
    value = _capacity_factor("device_route_receive_factor", factor)
    if value > (2**31 - 1) / 100:
        raise ValueError("HotReplica device_route_receive_factor exceeds the INT32 percentage limit")
    percent = round(value * 100)
    if percent / 100 != value:
        raise ValueError("HotReplica device_route_receive_factor must be a multiple of 0.01")
    return percent


def receive_limit(percent: int | None, total: int, ranks: int) -> int | None:
    """Return the exact limit in routed rows. Automatic capacity has no ceiling."""
    return None if percent is None else (total * percent + 100 * ranks - 1) // (100 * ranks)

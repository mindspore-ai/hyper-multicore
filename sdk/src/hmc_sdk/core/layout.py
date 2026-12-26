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
"""Capacity checks and byte accounting for a dense runtime image."""
from dataclasses import dataclass


def _check_capacity(value: int, name: str, minimum: int = 0) -> None:
    """Reject values that cannot be represented by aligned runtime arrays."""
    is_integer = isinstance(value, int) and not isinstance(value, bool)
    if not is_integer:
        raise ValueError(f"{name} must be an integer >= {minimum} aligned to 16, got {value!r}.")
    if value < minimum or value % 16:
        raise ValueError(f"{name} must be an integer >= {minimum} aligned to 16, got {value!r}.")


@dataclass(frozen=True)
class DenseLayout:
    """Wire widths supplied by the runtime ABI, with optional component storage."""

    fixed_bytes: int
    task_bytes: int
    event_bytes: int
    minimum_events: int

    def __post_init__(self) -> None:
        for size in (self.fixed_bytes, self.task_bytes, self.event_bytes, self.minimum_events):
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValueError("Layout sizes must be nonnegative integers")

    def check_capacities(self, task_capacity: int, event_capacity: int) -> None:
        """Check array limits before computing any component-specific allocation."""
        _check_capacity(task_capacity, "task_capacity")
        _check_capacity(event_capacity, "event_capacity", self.minimum_events)

    def size(self, task_capacity: int, event_capacity: int, *, extension_bytes: int = 0) -> int:
        """Return the exact dense image size with uint32 offsets."""
        self.check_capacities(task_capacity, event_capacity)
        if not isinstance(extension_bytes, int) or isinstance(extension_bytes, bool) or extension_bytes < 0:
            raise ValueError("extension_bytes must be a nonnegative integer")
        size = self.fixed_bytes + event_capacity * self.event_bytes + task_capacity * self.task_bytes + extension_bytes
        if size >= 1 << 32:
            raise ValueError("runtime descriptor exceeds uint32 device byte offsets")
        return size

# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Ownership of a single runtime reference across multiple symmetric reservations."""
from typing import Any, Protocol


class CommunicationRuntime(Protocol):
    """Operations supplied by the selected communication backend."""

    def root_members(self, group: Any) -> tuple[int, ...]:
        """Return the ordered global ranks without acquiring a reference."""

    def acquire(self, root_group: Any, *, heap_size_bytes: int,
                default_udma_qp_count: int | None = None) -> None:
        """Acquire one reference or raise before committing the reference."""

    def release(self) -> None:
        """Retire one reference after the consumer has stopped using its allocations."""


class RuntimeLease:
    """One reference to a root on a device. The resource owner serializes transitions."""

    def __init__(self, runtime: CommunicationRuntime, group: Any, device: Any) -> None:
        """Freeze the ordered membership before the first collective reservation."""
        self._runtime = runtime
        self.root_group = group
        self.members = self._runtime.root_members(group)
        self.device = device
        self._attached = False

    @property
    def attached(self) -> bool:
        """True only between a successful acquisition and a successful retirement."""
        return self._attached

    def check_binding(self, group: Any, device: Any) -> None:
        """Allow equivalent group handles, but never reorder ranks or change devices."""
        if self.members != self._runtime.root_members(group) or self.device != device:
            raise RuntimeError("Communication lease requires one device and ordered Root per process")

    def acquire(self, heap_bytes: int, *, default_udma_qp_count: int | None = None) -> bool:
        """Return whether this call acquired the reference and must roll it back on error."""
        if self.attached:
            return False
        if default_udma_qp_count is None:
            self._runtime.acquire(self.root_group, heap_size_bytes=heap_bytes)
        else:
            self._runtime.acquire(self.root_group, heap_size_bytes=heap_bytes,
                                  default_udma_qp_count=default_udma_qp_count)
        self._attached = True
        return True

    def release(self) -> None:
        """Drop the reference once the owner has retired its buffers. Failure retains ownership."""
        if self.attached:
            self._runtime.release()
            self._attached = False

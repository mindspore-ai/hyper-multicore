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
"""Process-local admission for MegaMoE forwards and backwards."""

import threading
import time
from types import TracebackType


class _SubmissionGate:
    """Close admission before device STOP and require quiescence before retirement."""

    def __init__(self) -> None:
        """Start with admission open and no active calls."""
        self._idle = threading.Condition(threading.Lock())
        self._active = 0
        self._closing = False

    def __enter__(self) -> None:
        """Register a call only while submissions are open."""
        with self._idle:
            if self._closing:
                raise RuntimeError("SHMEM root frozen for step recovery")
            self._active += 1

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Release the admission even when the call was interrupted."""
        with self._idle:
            self._active -= 1
            if self._closing and not self._active:
                self._idle.notify()

    def freeze(self) -> int:
        """Reject new calls while admitted calls finish publishing their events."""
        with self._idle:
            if self._closing:
                raise RuntimeError("MegaMoE recovery already in progress")
            self._closing = True
            return self._active

    def wait_idle(self, deadline: float) -> None:
        """Wait without holding heap or lifecycle locks needed by an admitted caller."""
        with self._idle:
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"MegaMoE drain timed out waiting for {self._active} host submissions")
                self._idle.wait(remaining)

    def resume(self) -> None:
        """Allow submissions only after a successful rebind."""
        with self._idle:
            self._closing = False


submissions = _SubmissionGate()

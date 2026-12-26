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
"""Version-isolated adapters for cleanup before Torch communication teardown."""

from __future__ import annotations

import atexit
import functools
import logging
import sys
from collections.abc import Callable
from typing import Any, Optional

import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

from . import _collective

_LOGGER = logging.getLogger(__name__)


def unwinding_device_trap() -> bool:
    """Recognize torch_npu's terminal AICore trap during explicit or backend teardown."""
    error = sys.exc_info()[1]
    # A rejected route chains the stream failure to the original input error.
    for cause in (error, error.__cause__ if error is not None else None):
        if isinstance(cause, RuntimeError):
            message = str(cause)
            if "NPU function error:" in message and "error code is 507015" in message:
                return True
    return False


def exchange(value: Any) -> list[Any]:
    """Exchange resource metadata on the registered cleanup Root."""
    return _collective.exchange(
        value,
        group=_CLEANUP.root_group,
        failure_prefix="Multicore metadata exchange failed while converging rank results",
    )


def collective_call(
    callback: Callable[[], None],
    *,
    stage: str,
) -> None:
    """Converge resource callback failures on the registered cleanup Root."""
    _collective.collective_call(
        callback,
        stage=stage,
        group=_CLEANUP.root_group,
    )


class _Cleanup:
    """Own a single exit hook and dependencies for the current runtime generation."""

    def __init__(self) -> None:
        """Start without native owners or patched framework entry points."""
        self.callback: Optional[Callable[[], None]] = None
        self.dependencies: set[Any] = set()
        self.installed = False
        self.root_group: Any = None

    def close(self) -> None:
        """Keep both the callback and communication available if release fails."""
        if self.callback is not None:
            self.callback()
            self.clear()

    def clear(self) -> None:
        """Forget dependencies only after every owner on this root has retired."""
        self.callback = None
        self.root_group = None
        self.dependencies.clear()

    def at_exit(self) -> None:
        """Best-effort cleanup before torch_npu closes its device runtime."""
        try:
            self.close()
        # Exit must continue through the framework's own device cleanup on failure.
        except Exception:  # pylint: disable=broad-exception-caught
            _LOGGER.exception("Automatic multicore cleanup failed during process exit")

    def install(self) -> None:
        """Intercept the backend boundary, including previously imported destroy aliases."""
        if self.installed:
            return
        if hasattr(c10d.ProcessGroup, "shutdown"):
            owner, name = c10d.ProcessGroup, "shutdown"
        elif hasattr(c10d, "_shutdown_backend"):
            owner, name = c10d, "_shutdown_backend"
        else:
            raise RuntimeError("unsupported Torch process-group lifecycle; no automatic cleanup boundary")
        original = getattr(owner, name)

        @functools.wraps(original)
        def shutdown(group: Any, *args: Any, **kwargs: Any) -> Any:
            """Run cleanup before a dependent communicator is destroyed.

            Args:
                group: Communication dependency being destroyed.
                *args: Original framework arguments.
                **kwargs: Original framework keyword arguments.
            """
            if group in self.dependencies:
                self.close()
            return original(group, *args, **kwargs)

        setattr(owner, name, shutdown)
        # A real NPU input requires torch_npu initialization before this first binding.
        atexit.register(self.at_exit)
        self.installed = True


_CLEANUP = _Cleanup()


def register(callback: Callable[[], None], root_group: Any) -> None:
    """Register native owners without changing the user's process-group API.

    Args:
        callback: Collective release operation; failures must preserve ownership.
        root_group: SHMEM Root dependency and lifecycle metadata group.
    """
    if root_group is None:
        root_group = dist.group.WORLD
    if _CLEANUP.callback is not None and _CLEANUP.root_group is not root_group:
        raise RuntimeError("Close active multicore resources before switching communication root")
    _CLEANUP.install()
    _CLEANUP.root_group = root_group
    _CLEANUP.callback = callback
    _CLEANUP.dependencies.update(group for group in (root_group, dist.group.WORLD) if group is not None)


def unregister(callback: Callable[[], None]) -> None:
    """End an idle generation without invoking the backend hook a second time."""
    if _CLEANUP.callback == callback:
        _CLEANUP.clear()

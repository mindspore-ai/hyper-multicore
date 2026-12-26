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
import sys
from collections.abc import Callable
from typing import Any, Optional

import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

from . import _collective
from .shmem._runtime import _report_exception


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
        self.terminating = False
        self.recovery_holds: set[object] = set()
        self.root_group: Any = None

    def terminate(self) -> None:
        """Mark the worker before attempting any local diagnostics."""
        if not self.terminating:
            self.terminating = True
            _report_exception()

    def skip_cleanup(self) -> bool:
        """Keep ownership local once communication is unsafe."""
        if not self.terminating and unwinding_device_trap():
            self.terminate()
        return self.terminating

    def close(self) -> None:
        """Keep both the callback and communication available if release fails."""
        if self.recovery_holds:
            # A dependent process group is going away. Neither the old Root nor
            # a partially rebuilt one can participate in collective cleanup.
            self.terminate()
            return
        if self.callback is not None and not self.skip_cleanup():
            # Older workers may only reach this boundary after an asynchronous fault.
            _report_exception()
            self.callback()
            self.callback = None
            self.dependencies.clear()

    def at_exit(self) -> None:
        """Interpreter exit has no peer participation guarantee."""
        self.terminating = True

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


def mark_process_terminating() -> None:
    """Disable collective module cleanup for a worker that must exit.

    Call before any group teardown on an unrecoverable failure. This local,
    irreversible operation neither releases resources nor signals other ranks.
    """
    _CLEANUP.terminate()


def skip_cleanup() -> bool:
    """Check for a terminal worker at an explicit module cleanup boundary."""
    if _CLEANUP.skip_cleanup():
        return True
    if _CLEANUP.recovery_holds:
        raise RuntimeError("Cannot close modules during SHMEM recovery")
    return False


def hold_for_recovery() -> Callable[[], None]:
    """Block module execution and collective cleanup until the controller permits replay.

    Acquire once on the first local fault or STOP, before testing DMA isolation.
    This process-local hold neither touches the device nor drains outstanding writes.

    Returns:
        A one-shot release callback. Call only after all domains can retry, including
        retries that retained the original heap. On failure leave the hold in place
        and restart the worker.
    """
    require_running()
    token = object()
    _CLEANUP.recovery_holds.add(token)

    def release() -> None:
        """A stale controller callback cannot unlock another incident or a retired heap."""
        if _CLEANUP.terminating:
            raise RuntimeError("Cannot resume a terminating process")
        if _CLEANUP.recovery_holds != {token}:
            raise RuntimeError("Stale controller release or unfinished SHMEM recovery")
        _CLEANUP.recovery_holds.remove(token)

    return release


def suspend_for_recovery() -> None:
    """Fence submissions and collective cleanup until the Root is rebound."""
    if _CLEANUP.terminating:
        raise RuntimeError("Cannot recover a terminating process")
    _CLEANUP.recovery_holds.add("shmem")


def resume_after_recovery() -> None:
    """A shutdown during recovery permanently invalidates this process."""
    if _CLEANUP.terminating:
        raise RuntimeError("Process group shutdown interrupted recovery")
    _CLEANUP.recovery_holds.remove("shmem")


def require_running() -> None:
    """Reject further use of resources left for process teardown."""
    if _CLEANUP.terminating:
        raise RuntimeError("Multicore process is terminating; execution requires a process restart")
    if _CLEANUP.recovery_holds:
        raise RuntimeError("Cannot execute modules during SHMEM recovery")


def register(callback: Callable[[], None], root_group: Any) -> None:
    """Register native owners without changing the user's process-group API.

    Args:
        callback: Collective release operation; failures must preserve ownership.
        root_group: SHMEM Root dependency and lifecycle metadata group.
    """
    require_running()
    _CLEANUP.install()
    _CLEANUP.root_group = root_group
    _CLEANUP.callback = callback
    _CLEANUP.dependencies.update(group for group in (root_group, dist.group.WORLD) if group is not None)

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
"""Lazy access to the private Torch SHMEM Runtime binding."""

from __future__ import annotations

__all__ = [
    "_load_native",
    "_report_exception",
    "_synchronize_or_report",
    "_torch_modules",
]

import ctypes
import importlib.util
import os
import stat
import sys
from pathlib import Path
from typing import Any, Final

from hyper_multicore._loader import (
    NativeComponentUnavailableError, load_torch_npu, native_loading, native_context, native_ready,
    require_multicore_environment, validate_native_compatibility,
    select_native_shmem,
)
from hyper_multicore._native_manifest import SHMEM_DEPENDENCIES, resource_path


_NATIVE_MODULE: Final = "hyper_multicore_shmem_torch"

_native: Any | None = None
_native_libraries: list[Any] = []


def _configure_logging() -> None:
    """Set the process-wide SHMEM logging defaults before loading the native binding."""
    # CANN resets the level during initialization unless the environment overrides it.
    os.environ.setdefault("SHMEM_LOG_LEVEL", "INFO")
    if os.environ.get("SHMEM_LOG_TO_STDOUT") == "1" or os.environ.get("SHMEM_LOG_PATH"):
        return

    for name in ("ASCEND_PROCESS_LOG_PATH", "MA_LOG_DIR"):
        root = os.environ.get(name)
        if not root:
            continue
        try:
            directory = Path(root) / "shmem"
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            # CANN rejects foreign owners and directories writable by group or others.
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid not in (os.getuid(), 0) or info.st_mode & 0o022:
                continue
            if os.access(directory, os.W_OK | os.X_OK):
                os.environ["SHMEM_LOG_PATH"] = str(directory)
                return
        except OSError:
            continue


def _load_native() -> Any:
    """Import and cache the private binding after the first successful load."""
    global _native  # pylint: disable=global-statement

    if native_ready("shmem"):
        return _native
    require_multicore_environment()
    load_torch_npu()
    selected = validate_native_compatibility()
    backend, resources = select_native_shmem(selected)
    path = resource_path(selected["root"], selected["variant"]["shmem_so"][backend])
    with native_loading("shmem") as needed:
        if needed:
            _configure_logging()
            for dependency in SHMEM_DEPENDENCIES:
                library = resource_path(selected["root"], f"{resources['shmem_root']}/{dependency}")
                _native_libraries.append(ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL))
            cached = sys.modules.get(_NATIVE_MODULE)
            if cached is not None:
                if Path(getattr(cached, "__file__", "")).resolve() != path:
                    raise NativeComponentUnavailableError(f"Unexpected SHMEM module already loaded: {cached!r}")
                _native = cached
            else:
                try:
                    spec = importlib.util.spec_from_file_location(_NATIVE_MODULE, path)
                    if spec is None or spec.loader is None:
                        raise ImportError(f"No extension loader for {path}")
                    native = importlib.util.module_from_spec(spec)
                    sys.modules[_NATIVE_MODULE] = native
                    spec.loader.exec_module(native)
                    _native = native
                except BaseException as error:
                    sys.modules.pop(_NATIVE_MODULE, None)
                    raise NativeComponentUnavailableError(
                        f"[HYPER-MULTICORE-SHMEM-LOAD-FAILED] path={path} {native_context()}: {error}"
                    ) from error
    return _native


def _report_exception() -> None:
    """Report locally without loading a backend or replacing the original training error."""
    if _native is None or sys.is_finalizing():
        return
    try:
        _native._report_exception()  # pylint: disable=protected-access
    except Exception:  # pylint: disable=broad-exception-caught
        return


def _synchronize_or_report(target: Any, *args: Any) -> None:
    """Preserve a local sync failure before teardown proceeds to peer coordination."""
    try:
        target.synchronize(*args)
    except RuntimeError:
        _report_exception()
        raise


def _torch_modules() -> tuple[Any, Any]:
    """Load Torch only when the internal SHMEM boundary is used."""
    import torch  # pylint: disable=C0415
    import torch.distributed as dist  # pylint: disable=C0415

    return torch, dist

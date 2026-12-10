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
"""Detect stock non-reentrant checkpoint initial forwards safely."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from types import CodeType
from typing import Any

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from hyper_multicore._loader import NativeComponentUnavailableError, get_multicore_paths
from hyper_multicore.diagnostics.common.session import _get_active_session


@lru_cache(maxsize=1)
def _stock_checkpoint_contract() -> tuple[CodeType, type, Any] | None:
    """Resolve PyTorch's stock non-reentrant checkpoint hook contract."""
    try:
        # pylint: disable=import-outside-toplevel
        from torch.utils.checkpoint import _CheckpointFrame, _checkpoint_hook, _default_meta_extractor
    except ImportError:
        return None
    pack_code = next(
        (
            const
            for const in _checkpoint_hook.__init__.__code__.co_consts
            if isinstance(const, CodeType) and const.co_name == "pack_hook"
        ),
        None,
    )
    if pack_code is None:
        return None
    return pack_code, _CheckpointFrame, _default_meta_extractor


_NATIVE_PROBE: Any = None


def _native_pack_hook_probe() -> Any:
    """Resolve the GIL-holding C probe in libhyper_multicore_torch for Torch < 2.9."""
    global _NATIVE_PROBE  # pylint: disable=global-statement
    if _NATIVE_PROBE is not None:
        return _NATIVE_PROBE
    try:
        _, adapter = get_multicore_paths()
        if not adapter.is_file():
            return None
        library = ctypes.PyDLL(str(adapter))
        probe = library.hyper_multicore_active_saved_tensors_pack_hook
    except (AttributeError, NativeComponentUnavailableError, OSError):
        return None
    probe.argtypes = []
    probe.restype = ctypes.c_void_p
    ctypes.pythonapi.Py_DecRef.argtypes = [ctypes.py_object]
    ctypes.pythonapi.Py_DecRef.restype = None
    _NATIVE_PROBE = probe
    return probe


def _active_pack_hook() -> Any:
    """Return the active top saved-tensors pack hook, or None when unavailable."""
    # pylint: disable-next=protected-access
    top_hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top_hooks is not None:
        hooks = top_hooks(False)
        return None if hooks is None else hooks[0]
    probe = _native_pack_hook_probe()
    if probe is None:
        return None
    ptr = probe()
    if not ptr:
        return None
    hook = ctypes.cast(ptr, ctypes.py_object).value
    ctypes.pythonapi.Py_DecRef(ctypes.py_object(hook))
    return hook


def _has_active_torch_mode() -> bool:
    """Return True when a Python dispatch or function mode may intercept forward tensors."""
    if _get_current_dispatch_mode() is not None:
        return True
    # pylint: disable-next=protected-access
    is_function_mode = getattr(torch._C, "_is_torch_function_mode_enabled", None)
    return bool(is_function_mode is not None and is_function_mode())


def _extract_checkpoint_frame(pack_hook: Any, frame_type: type) -> Any:
    """Extract the _CheckpointFrame bound to a stock checkpoint pack hook."""
    closure = getattr(pack_hook, "__closure__", None) or ()
    for cell in closure:
        if isinstance(cell.cell_contents, frame_type):
            return cell.cell_contents
    return None


def can_elide_checkpoint_forward_copies() -> bool:
    """Return True only when stock non-reentrant checkpoint drops saved values.

    In PyTorch's stock ``checkpoint(..., use_reentrant=False)`` initial forward,
    ``_checkpoint_hook`` discards saved tensor storage and retains only shape,
    dtype, and device metadata; recomputation later regenerates owned tensors
    under ``_recomputation_hook``. Recompute, retained-graph replays, selective
    checkpoint dispatch modes, debug mode, custom saved-tensor hooks, tracing,
    and tensor dump diagnostics all return False.
    """
    dump_session = _get_active_session("tensor_dump")
    if dump_session is not None and dump_session.is_capture_enabled():
        return False
    # pylint: disable-next=protected-access
    if torch._C._current_graph_task_id() != -1 or _has_active_torch_mode():
        return False
    contract = _stock_checkpoint_contract()
    if contract is None:
        return False
    pack_code, frame_type, default_meta = contract
    pack_hook = _active_pack_hook()
    if pack_hook is None or getattr(pack_hook, "__code__", None) is not pack_code:
        return False
    frame = _extract_checkpoint_frame(pack_hook, frame_type)
    if frame is None:
        return False
    if getattr(frame, "metadata_fn", None) not in (None, default_meta):
        return False
    if getattr(frame, "unpack_error_cb", None) is not None:
        return False
    return not getattr(frame, "is_recomputed", None)

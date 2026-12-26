# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Optional eager MXFP8 tiling through the installed CANN C++ operator registry."""

import ctypes as c
from functools import lru_cache
import logging
import os
from pathlib import Path
from platform import machine
from threading import Lock
from weakref import finalize

from hyper_multicore._loader import _component_root

_LOG = logging.getLogger(__name__)
_LOCK = Lock()


class _Request(c.Structure):
    _fields_ = [("m", c.c_int64), ("n", c.c_int64), ("k", c.c_int64),
                ("transpose_a", c.c_int32), ("transpose_b", c.c_int32), ("output_bytes", c.c_int32)]


class _Record(c.Structure):
    _fields_ = [("key", c.c_uint64), ("block_dim", c.c_uint32), ("size", c.c_uint32),
                ("workspace_count", c.c_uint32), ("workspaces", c.c_uint64 * 8), ("data", c.c_uint8 * 512)]

    def descriptor(self) -> dict:
        """Copy populated fields from the native tiling record."""
        return {"tiling_key": self.key, "tiling_data": bytes(self.data[:self.size]), "block_dim": self.block_dim,
                "workspaces": list(self.workspaces[:self.workspace_count])}


@lru_cache(maxsize=1)
def _library():
    """Load the installed or source-built Host bridge when the platform supplies its CANN dependencies."""
    library = _component_root() / "libhyper_multicore_qbmm_tiling.so"
    if not library.is_file():
        return None
    try:
        lib = c.CDLL(str(library))
    except OSError as error:
        _LOG.warning("CANN typed MXFP8 tiling library is unavailable. Using compile tiling: %s", error)
        return None
    lib.hmc_qbmm_tiler_create.argtypes = (c.c_char_p, c.c_int32, c.c_char_p, c.POINTER(c.c_int))
    lib.hmc_qbmm_tiler_create.restype = c.c_void_p
    lib.hmc_qbmm_tiler_run.argtypes = (c.c_void_p, c.POINTER(_Request), c.c_int32, c.c_int32, c.POINTER(_Record))
    lib.hmc_qbmm_tiler_run.restype = c.c_int
    lib.hmc_qbmm_tiler_destroy.argtypes = (c.c_void_p,)
    lib.hmc_qbmm_tiler_destroy.restype = None
    return lib


class _Tiler:
    """Keep the CANN registry and parsed operator state alive for a device."""

    def __init__(self, lib: c.CDLL, soc: str, cubes: int, opp_path: str) -> None:
        """Open the platform tiler for one device configuration."""
        self.lib = lib
        host = Path(opp_path) / f"built-in/op_impl/ai_core/tbe/op_host/lib/linux/{machine()}/libophost_nn.so"
        status = c.c_int()
        self.handle = self.lib.hmc_qbmm_tiler_create(soc.encode(), cubes, os.fsencode(host), c.byref(status))
        if not self.handle:
            raise RuntimeError(f"CANN typed tiler initialization returned {status.value}")
        self._release = finalize(self, self.lib.hmc_qbmm_tiler_destroy, self.handle)

    def tile(self, request: _Request, deterministic: bool, level: int) -> dict:
        """Request one native descriptor."""
        record = _Record()
        status = self.lib.hmc_qbmm_tiler_run(self.handle, c.byref(request), deterministic, level, c.byref(record))
        if status:
            raise RuntimeError(f"CANN typed tiler returned {status}")
        return record.descriptor()


@lru_cache(maxsize=32)
def _tiler(device, cubes, opp_path, custom_opp_path):
    """Keep distinct operator search paths from sharing a registry handle."""
    del custom_opp_path  # The path scopes the cache key.
    import torch  # pylint: disable=import-outside-toplevel

    lib = _library()
    if lib is None:
        return None
    try:
        return _Tiler(lib, torch.npu.get_device_name(device), cubes, opp_path)
    except (OSError, AttributeError, RuntimeError) as error:
        _LOG.warning("CANN typed MXFP8 tiling unavailable on %s. Using compile tiling: %s", device, error)
        return None


@lru_cache(maxsize=32)
def _announce(device, fallback):
    if fallback:
        _LOG.warning("CANN typed MXFP8 descriptor failed on %s. Using compile tiling for the affected shape.", device)
    else:
        _LOG.info("MXFP8 tiling uses the CANN typed provider on %s", device)


def tile(device: str, cubes: int, layout: str, m: int, n: int, k: int,
         output_bytes: int, context: tuple) -> dict | None:
    """Return CANN's descriptor for the live shape or request the compile fallback."""
    opp_path, custom_opp_path, deterministic, level = context
    if not opp_path:
        return None
    deterministic = str(deterministic).lower()
    if deterministic not in ("0", "1", "false", "true"):
        return None
    request = _Request(m, n, k, layout[0] == "T", layout[1] == "T", output_bytes)
    with _LOCK:
        provider = _tiler(device, cubes, opp_path, custom_opp_path)
        if provider is None:
            return None
        try:
            return provider.tile(request, deterministic in ("1", "true"), level)
        except RuntimeError:
            _announce(device, fallback=True)
            return None


def announce_result(device: str, valid: bool) -> None:
    """Log the selected provider after checking the returned descriptor."""
    _announce(device, fallback=not valid)

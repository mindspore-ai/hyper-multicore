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
"""Run eager MXFP8 batches through the installed CANN operator registry."""

from __future__ import annotations

import ctypes as c
from functools import lru_cache
import os
from pathlib import Path
from platform import machine
from threading import Lock
from typing import TYPE_CHECKING
from weakref import finalize

from hyper_multicore._loader import _component_root

if TYPE_CHECKING:
    import torch

# (layout, M, N, K, output bytes) in execution order.
Matrix = tuple[str, int, int, int, int]
Platform = tuple["torch.device", int, str, str | None]
_LOCK = Lock()


class TilingError(RuntimeError):
    """Identify a failed matrix without depending on the caller's stage names."""

    def __init__(self, index: int, reason: str) -> None:
        """Keep the failing index for translation into the corresponding stage."""
        super().__init__(reason)
        self.index = index


class _Request(c.Structure):
    _fields_ = [("m", c.c_int64), ("n", c.c_int64), ("k", c.c_int64),
                ("transpose_a", c.c_int32), ("transpose_b", c.c_int32), ("output_bytes", c.c_int32)]


class _Record(c.Structure):
    _fields_ = [("key", c.c_uint64), ("block_dim", c.c_uint32), ("size", c.c_uint32),
                ("workspace_count", c.c_uint32), ("workspaces", c.c_uint64 * 8), ("data", c.c_uint8 * 512)]

    @property
    def payload(self) -> bytes:
        """Copy only the initialized bytes out of this call's native storage."""
        return bytes(self.data[:self.size])


@lru_cache(maxsize=1)
def _library():
    """The Ascend 950 payload always includes the native tiler."""
    lib = c.CDLL(str(_component_root() / "libhyper_multicore_qbmm_tiling.so"))
    lib.hmc_qbmm_tiler_create.argtypes = (c.c_char_p, c.c_int32, c.c_char_p, c.POINTER(c.c_int))
    lib.hmc_qbmm_tiler_create.restype = c.c_void_p
    lib.hmc_qbmm_tiler_batch.argtypes = (
        c.c_void_p, c.POINTER(_Request), c.c_uint32, c.c_int32, c.POINTER(_Record), c.POINTER(c.c_uint32),
    )
    lib.hmc_qbmm_tiler_batch.restype = c.c_int
    lib.hmc_qbmm_tiler_destroy.argtypes = (c.c_void_p,)
    lib.hmc_qbmm_tiler_destroy.restype = None
    return lib


class _Tiler:
    """Own the registered operator, platform and parsed compile info across shape misses."""

    def __init__(self, soc: str, cubes: int, opp_path: str) -> None:
        """Resolve the registry once for this platform."""
        self.lib = _library()
        host = Path(opp_path) / f"built-in/op_impl/ai_core/tbe/op_host/lib/linux/{machine()}/libophost_nn.so"
        status = c.c_int()
        self.handle = self.lib.hmc_qbmm_tiler_create(soc.encode(), cubes, os.fsencode(host), c.byref(status))
        if not self.handle:
            raise RuntimeError(f"Cannot initialize CANN QuantBatchMatmulV3 for {soc}, {cubes} cubes: {status.value}")
        self._release = finalize(self, self.lib.hmc_qbmm_tiler_destroy, self.handle)

    def tile(self, shapes: tuple[Matrix, ...], level: int) -> c.Array:
        """Run one batch with call-local request and result storage."""
        count = len(shapes)
        requests = (_Request * count)(*(_Request(m, n, k, layout == "TN", layout == "NT", size)
                                        for layout, m, n, k, size in shapes))
        records = (_Record * count)()
        index = c.c_uint32()
        status = self.lib.hmc_qbmm_tiler_batch(self.handle, requests, count, level, records, c.byref(index))
        if status:
            raise TilingError(index.value, f"CANN QuantBatchMatmulV3 tiling returned {status}")
        return records


def context(device: torch.device, cubes: int) -> tuple[Platform, int]:
    """Snapshot the effective PTA level and the operator search paths for the result cache."""
    import torch  # pylint: disable=import-outside-toplevel

    # Older PTA releases only provide the boolean PyTorch setting.
    get_level = getattr(torch.npu, "_get_deterministic_level", None)
    level = get_level() if get_level is not None else int(torch.are_deterministic_algorithms_enabled())
    return (device, cubes, os.environ["ASCEND_OPP_PATH"], os.getenv("ASCEND_CUSTOM_OPP_PATH")), level


@lru_cache(maxsize=32)
def _tiler(device, cubes, opp_path, custom_opp_path):
    """Keep registrations separate across devices and OPP search paths."""
    del custom_opp_path  # Part of the operator registry identity.
    import torch  # pylint: disable=import-outside-toplevel

    return _Tiler(torch.npu.get_device_name(device), cubes, opp_path)


def tile(platform: Platform, level: int, shapes: tuple[Matrix, ...]) -> c.Array:
    """Serialize registry access and mutable CANN state only on a result cache miss."""
    with _LOCK:
        return _tiler(*platform).tile(shapes, level)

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
"""Cached device capabilities shared by execution and placement kernels."""
import ctypes
from functools import lru_cache
from typing import Any

import torch

from hyper_multicore._loader import query_npu_arch, validate_native_compatibility

# Public enum from CANN's acl/acl_platform.h.
_ACL_PLATFORM_AICORE_UB_SIZE = 1


@lru_cache(maxsize=None)
def device_ub_bytes(device_index: int) -> int | None:
    """Look up this visible device's packaged UB size without initializing CANN tiling."""
    capacities = validate_native_compatibility()["build_info"].get("device_ub_bytes")
    if not capacities:
        return None
    by_soc = capacities.get(str(query_npu_arch(device_index)))
    if not by_soc:
        return None
    name = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_LOCAL).aclrtGetSocName
    name.argtypes = []
    name.restype = ctypes.c_char_p
    with torch.npu.device(device_index):
        soc = name()
    return by_soc.get(soc.decode("ascii", errors="replace").lower()) if soc else None


@lru_cache(maxsize=1)
def _platform_query() -> Any:
    """Resolve the legacy platform query for HotReplica payloads without a matching entry."""
    library = ctypes.CDLL("libascendcl.so")
    query = getattr(library, "aclplatformGetDeviceInfo", None)
    if query is None:
        raise RuntimeError("The selected CANN runtime must provide the platform-query API matching its native build")
    query.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    query.restype = ctypes.c_int
    return query


@lru_cache(maxsize=None)
def require_device_ub_bytes(device_index: int) -> int:
    """Supply HotReplica's mandatory UB budget for both current and older payloads."""
    size = device_ub_bytes(device_index)
    if size is not None:
        return size
    value = ctypes.create_string_buffer(32)
    with torch.npu.device(device_index):
        status = _platform_query()(_ACL_PLATFORM_AICORE_UB_SIZE, value, ctypes.sizeof(value))
    if status:
        raise RuntimeError(f"CANN UB query failed for device {device_index}: status={status}")
    try:
        size = int(value.value)
    except ValueError as error:
        raise RuntimeError(f"CANN returned an invalid UB size: {value.value!r}") from error
    if size <= 0:
        raise RuntimeError(f"CANN returned a nonpositive UB size for device {device_index}: {size}")
    return size


def device_core_limit(device: torch.device, name: str) -> int:
    """Read a positive core limit from the active NPU runtime configuration."""
    index = device.index if device.index is not None else torch.npu.current_device()
    cores = torch.npu.get_device_limit(index).get(name)
    if not isinstance(cores, int) or isinstance(cores, bool) or cores <= 0:
        raise RuntimeError(
            f"torch.npu.get_device_limit() returned an invalid {name} "
            f"for NPU {index}: {cores!r}."
        )
    return cores

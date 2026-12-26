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
"""Append an opaque device launch record without exposing scheduler header offsets."""

from collections.abc import Callable
import struct

import torch

from .config import RuntimeConfigC

_HEADER = RuntimeConfigC.extension_offset.offset
_MARKER = struct.Struct("<II")


def extend_runtime(base: torch.Tensor, version: int, payload: bytes, *, alignment: int,
                   upload: Callable[[torch.Tensor, torch.device], torch.Tensor]) -> torch.Tensor:
    """Append an opaque record with one upload. The caller owns the record and the upload stream."""
    base = base.view(torch.uint8)
    if base.ndim != 1 or base.numel() < _HEADER + _MARKER.size or alignment not in (8, 64):
        raise ValueError("Invalid runtime extension base or alignment")
    padding = -base.numel() % alignment
    offset = base.numel() + padding
    if not (0 < version < 1 << 32 and payload and offset + len(payload) < 1 << 32):
        raise ValueError("Invalid runtime extension version or size")
    buffer = bytearray(padding) + _MARKER.pack(offset, version) + payload
    encoded = upload(torch.frombuffer(buffer, dtype=torch.uint8), base.device)
    end = padding + _MARKER.size
    return torch.cat((base[:_HEADER], encoded[padding:end], base[_HEADER + _MARKER.size:],
                      encoded[:padding], encoded[end:]))


def copy_runtime_extension(runtime: torch.Tensor, ordinary: torch.Tensor, extended: torch.Tensor) -> torch.Tensor:
    """Attach the same launch record to a diagnostic copy without modifying either input."""
    if runtime.numel() != ordinary.numel() or extended.numel() <= ordinary.numel():
        raise RuntimeError("Changed runtime extension offset")
    end = _HEADER + _MARKER.size
    return torch.cat((runtime[:_HEADER], extended[_HEADER:end], runtime[end:], extended[ordinary.numel():]))

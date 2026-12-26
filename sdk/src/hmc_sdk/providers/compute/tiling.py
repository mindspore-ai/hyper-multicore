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
"""Per-plan tiling data and the legacy registration entry points."""

from __future__ import annotations

from typing import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class TilingTable:
    """Keep positions local to a single plan, even when builds overlap."""

    def __init__(self) -> None:
        """Start with an empty plan-local tiling table."""
        self._records = {}

    def register(self, position: int, data: bytes) -> None:
        """Store the serialized tiling for one operand position."""
        self._records[position] = data

    def get(self, position: int) -> bytes:
        """Return a registered tiling or reject an unbound position."""
        if position not in self._records:
            raise KeyError(f"No tiling registered at position {position}")
        return self._records[position]

    def clear(self) -> None:
        """Discard all tilings owned by this plan."""
        self._records.clear()


_current = ContextVar("tiling_table", default=None)


def _table():
    table = _current.get()
    if table is None:
        table = TilingTable()
        _current.set(table)
    return table


@contextmanager
def tiling_scope() -> Iterator[TilingTable]:
    """Restore the caller's table on completion, including exceptional exits."""
    table = TilingTable()
    token = _current.set(table)
    try:
        yield table
    finally:
        _current.reset(token)


def register_tiling(tiling_position: int, data: bytes) -> None:
    """Register pre-serialized tiling bytes in the current scope."""
    _table().register(tiling_position, data)


def get_tiling(tiling_position: int) -> bytes:
    """Retrieve the current scope's tiling bytes."""
    return _table().get(tiling_position)


def clear() -> None:
    """Clear only the current scope."""
    _table().clear()

# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Strict readers for the data-only component format."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass


def digest(value: object) -> str:
    """Hash canonical JSON. Callers sort sets but retain positional arrays."""
    data = asdict(value) if is_dataclass(value) else value
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fields(record: dict, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    """Reject misspelled fields, including optional settings."""
    if not isinstance(record, dict):
        raise ValueError("expected a TOML table")
    missing = set(required) - record.keys()
    unknown = record.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"missing fields {sorted(missing)}, unknown fields {sorted(unknown)}")


def sequence(value: object, field: str) -> list:
    """Require a TOML array, never an iterable string."""
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def text(value: object, field: str) -> str:
    """Reject blank values and ambiguous surrounding whitespace."""
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def identifier(value: object, field: str, *, dotted: bool = False) -> str:
    """Validate a portable name or a dotted Python reference."""
    pattern = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*" if dotted else r"[A-Za-z_]\w*"
    if not re.fullmatch(pattern, text(value, field), re.ASCII):
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def unique(values: Iterable, field: str) -> tuple:
    """Reject duplicates without changing the declared order."""
    items = tuple(values)
    if len(set(items)) != len(items):
        raise ValueError(f"duplicate {field}: {items}")
    return items


def names(record: dict, field: str) -> tuple[str, ...]:
    """Read an optional list of unique strings."""
    values = sequence(record.get(field, []), field)
    return unique((text(item, field) for item in values), field)


def uint(value: object, field: str, minimum: int = 0) -> int:
    """Read a uint32 field without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value < 2**32:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def alignment(value: object) -> int:
    """Require a nonzero power of two in bytes."""
    size = uint(value, "alignment_bytes", 1)
    if size & (size - 1):
        raise ValueError("alignment_bytes must be a power of two")
    return size


def choice(value: object, field: str, options: tuple[str, ...]) -> str:
    """Read one of the explicitly supported string values."""
    if value not in options:
        raise ValueError(f"invalid {field}: {value!r}, expected one of {options}")
    return value

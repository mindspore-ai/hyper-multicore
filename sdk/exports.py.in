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
"""Public entry points of the selected distribution."""

from importlib import import_module
from typing import Any

from ._exports import EXPORTS

__all__ = list(EXPORTS)


def _public_names() -> list[str]:
    """Include lazy names when inspecting the selected public surface."""
    return sorted(set(globals()).union(__all__))


__dir__ = _public_names


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Import a selected component only when its API is requested."""
    if name not in EXPORTS:
        raise AttributeError(name)
    module, symbol = EXPORTS[name]
    value = getattr(import_module(module, __name__), symbol)
    globals()[name] = value
    return value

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
"""Offline component contracts and build planning."""

from importlib import import_module

_EXPORTS = {
    "SDK_API_VERSION": "contract.component",
    "BuildPlan": "build.resolve",
    "ComponentSpec": "contract.component",
    "load_component": "contract.component",
    "ProgramSpec": "contract.program",
    "link_program": "contract.program",
    "FrameworkVariant": "build.resolve",
    "Provider": "build.resolve",
    "resolve": "build.resolve",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> object:  # pylint: disable=invalid-name
    """Keep the runtime importable without build tooling."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value

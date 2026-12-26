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
"""Public version 1 contract for trusted native component hooks."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CommunicationTarget:
    """Communication toolchain and component outputs for one device family."""

    backend: str
    npu_arch: int
    includes: tuple[Path, ...]
    library_dir: Path
    libraries: tuple[str, ...]
    device_output: Path
    adapter_output: Path | None = None


@dataclass(frozen=True)
class NativeBuildContext:
    """The SDK supplies target resources and executes commands in the active toolchain."""

    socs: tuple[str, ...]
    workspace: Path
    targets: tuple[CommunicationTarget, ...]
    host_output: Path
    run_python: Callable
    check_library: Callable
    layout: type
    export_headers: Callable | None = None
    variant: str | None = None
    cxx_standard: str | None = None
    api_version = "1"

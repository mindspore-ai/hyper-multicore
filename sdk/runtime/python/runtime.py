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
"""Component-facing runtime API. The development SDK is never imported here."""

from importlib import import_module
from typing import NamedTuple

from hyper_multicore._core_spec import CoreSpec, DEFAULT_CORE_SPEC, get_device_core_spec
from hyper_multicore._loader import load_torch_npu, query_npu_arch, require_multicore_environment, validate_native_compatibility

# Bound once by the component plan for every delivery format.
_TASKS = None

_AVAILABLE = None

# Optional resources are selected by the component, never loaded on package import.
_OPTIONAL = {
    "MulticoreModule": (".modules.module", "MulticoreModule"),
    "RuntimeOwner": (".modules.module", "RuntimeOwner"),
    "device_ub_bytes": ("._device", "device_ub_bytes"),
    "PlanWriter": (".scheduler._core.writer", "PlanWriter"),
    "TilePartition": (".scheduler._core.graph", "TilePartition"),
    "preserve_fp32_parameters": (".modules._precision", "preserve_fp32_parameters"),
    "prepare_execution_plan": (".diagnostics.api", "prepare_mega_kernel_diagnostics"),
    "execute_plan": (".diagnostics.api", "execute_plan"),
    "active_session": (".diagnostics.common.session", "_get_active_session"),
}
__all__ = [
    "CoreSpec", "DEFAULT_CORE_SPEC", "get_device_core_spec", "load_torch_npu", "query_npu_arch",
    "check_native_environment", "validate_native_compatibility", "load_native",
    "task_binding", "program_tasks", "TaskBinding",
]

if _AVAILABLE is not None:
    _OPTIONAL = {key: binding for key, binding in _OPTIONAL.items() if key in _AVAILABLE}
__all__.extend(_OPTIONAL)


def check_native_environment() -> None:
    """Check activation paths without initializing a framework or returning vendor directories."""
    require_multicore_environment()


def load_native() -> None:
    """Register this distribution's selected Torch kernels on first use."""
    from hyper_multicore.torch._registration import _load_native  # pylint: disable=import-outside-toplevel
    _load_native()


def __getattr__(name: str) -> object:  # pylint: disable=invalid-name
    """Keep adapter and scheduler imports independent of communication initialization."""
    if name not in _OPTIONAL:
        raise AttributeError(name)
    module, symbol = _OPTIONAL[name]
    value = getattr(import_module(module, __package__), symbol)
    globals()[name] = value
    return value


class TaskBinding(NamedTuple):
    """One program-local task. The numeric opcode is meaningful only within its entry."""

    name: str
    worker: int
    opcode: int
    completion: str


def _entry(host_entry, target):
    """Check availability before selecting a program-local table."""
    index = _TASKS
    if index is None:
        raise RuntimeError("Missing assembled SDK task bindings")
    try:
        targets, tasks = index[host_entry]
    except KeyError:
        return {}
    if target is not None and target not in targets:
        raise ValueError(f"Program {host_entry} is unavailable for {target}")
    return tasks


def program_tasks(host_entry: str, *, target: str | None = None) -> tuple[TaskBinding, ...]:
    """Return registered bindings. Unregistered legacy kernels have an empty table."""
    return tuple(TaskBinding(name, *fields) for name, fields in _entry(host_entry, target).items())


def task_binding(host_entry: str, name: str, *, target: str | None = None) -> tuple[int, int]:
    """Look up the (worker type, local opcode) pair accepted by PlanWriter.emit."""
    try:
        worker, opcode, _ = _entry(host_entry, target)[name]
    except KeyError as error:
        raise ValueError(f"Unknown task {host_entry}.{name}") from error
    return worker, opcode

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
"""Bind one Program's Host calls, device cases and diagnostic labels together."""
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from hmc_sdk.contract._fields import digest
from hmc_sdk.contract.component import ComponentSpec
from hmc_sdk.contract.program import ProgramHandle, ProgramSpec, TaskDef, link_program
from hmc_sdk.core.writer import Plan, PlanWriter, TaskSpan

Lowering = Callable[[TaskDef, PlanWriter, object], TaskSpan]


@dataclass(frozen=True)
class ProgramPlan:
    """A static plan whose task IDs are meaningful only under its original handle."""

    handle: ProgramHandle
    plan: Plan


@dataclass(frozen=True)
class DispatchTable:
    """Immutable bindings local to one entry, target and task-table revision."""

    handle: ProgramHandle
    tasks: Mapping[int, TaskDef]
    lowerings: Mapping[int, Lowering]

    @property
    def symbol(self) -> str:
        """Provide a distinct C++ type even for entries reusing local IDs."""
        return "HmcProgram_" + digest(self.handle)

    def labels(self) -> dict[int, str]:
        """Map emitted opcodes to component-defined diagnostic names."""
        return {key: task.name for key, task in self.tasks.items()}

    def compile(self, calls: Iterable[tuple[int, object]], *, workers: Mapping[int, int],
                task_capacity: int, event_capacity: int = 0) -> ProgramPlan:
        """Use a fresh writer so partial or mixed-Program plans cannot escape."""
        writer = PlanWriter(workers, task_capacity, event_capacity)
        for local_id, spec in calls:
            self._lower(local_id, writer, spec)
        return ProgramPlan(self.handle, writer.finalize())

    def _lower(self, local_id: int, writer: PlanWriter, spec: object) -> TaskSpan:
        """Lower exactly one declared batch, rejecting a mismatched opcode or core."""
        if local_id not in self.tasks:
            raise ValueError(f"Unknown task {local_id} in {self.handle.program_id}")
        task = self.tasks[local_id]
        start = writer.count
        span = self.lowerings[local_id](task, writer, spec)
        core = 1 if task.core == "cube" else 2
        if (not isinstance(span, TaskSpan) or not writer.spans or writer.spans[-1] is not span
                or span.ids.start != start or span.core != core or span.opcode != local_id):
            raise ValueError(f"Lowering does not match task {task.name}")
        if task.completion == "ordered" and any(event is not None for event in span.waits + span.signals):
            raise ValueError("Ordered pipeline tasks cannot carry external events")
        return span

    def device_header(self, compiled: ProgramPlan) -> str:
        """Emit static calls, leaving completion publishing to the declared owner."""
        self.handle.check_compatible(compiled.handle)
        return _device_header(self.symbol, self.tasks.values())


def native_dispatch_header(program: ProgramSpec) -> str:
    """Emit a scoped table for a native entry whose launch plan is compiled at run time."""
    return _device_header(program.host_entry + "Dispatch", program.tasks)


def _device_header(symbol: str, tasks: Iterable[TaskDef]) -> str:
    """Generate a switch scoped to the target program and worker type."""
    lines = [
        "#pragma once",
        f"struct {symbol} {{",
        "  enum class Completion { Invalid, Worker, Provider, Ordered };",
        "  template <bool OnVector, bool LocalOnly = false, class Implementation, class Task>",
        "  __aicore__ static inline Completion Run(unsigned id, Implementation &impl, const Task &task) {",
        "    switch (id) {",
    ]
    for task in tasks:
        key = task.local_id
        condition = "OnVector" if task.core == "vector" else "!OnVector"
        if task.completion != "worker":
            condition += " && !LocalOnly"
        lines.extend([
            f"      case {key}u:",
            f"        if constexpr ({condition}) {{",
            f"          impl.{task.device_impl}(task);",
            f"          return Completion::{task.completion.title()};",
            "        }",
            "        return Completion::Invalid;",
        ])
    lines.extend(["      default: return Completion::Invalid;", "    }", "  }", "};", ""])
    return "\n".join(lines)


def bind_dispatch(component: ComponentSpec, entry: str, target: str,
                  lowerings: Mapping[str, Lowering]) -> DispatchTable:
    """Bind named callbacks explicitly without importing any component code."""
    handle = link_program(component, entry, target)
    program = next(item for item in component.programs if item.entry == entry)
    if not program.tasks:
        raise ValueError(f"{entry} has no task dispatch table")
    tasks = {task.local_id: task for task in program.tasks}
    callbacks = {}
    for key, task in tasks.items():
        callback = lowerings.get(task.lower)
        if not callable(callback):
            raise ValueError(f"Missing Host lowering {task.lower} for {handle.program_id}")
        callbacks[key] = callback
    return DispatchTable(handle, MappingProxyType(tasks), MappingProxyType(callbacks))

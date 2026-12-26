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
"""Program-local ports, task bindings and capability identities."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hmc_sdk.contract._fields import alignment, choice, digest, fields, identifier, names, sequence, text, uint, unique

if TYPE_CHECKING:
    from hmc_sdk.contract.component import ComponentSpec


@dataclass(frozen=True)
class Port:
    """Positional tensor or scalar port. An empty shape denotes a scalar."""

    name: str
    access: str
    dtype: str
    shape: tuple[int | str, ...]
    layout: str
    alignment_bytes: int
    optional: bool
    alias_group: str | None


@dataclass(frozen=True)
class PrimitiveSpec:
    """Private device operation with no independent scheduling credit."""

    name: str
    version: int
    device_impl: str
    scratch_bytes: int
    alignment_bytes: int


@dataclass(frozen=True)
class TaskDef:
    """One independently scheduled task. Port and primitive order are significant."""

    local_id: int
    name: str
    version: int
    ports: tuple[str, ...]
    core: str
    lower: str
    device_impl: str
    completion: str
    primitives: tuple[str, ...]


@dataclass(frozen=True)
class ProgramSpec:
    """An entry and its complete local dispatch table."""

    entry: str
    executor: str
    layout: str
    host_entry: str
    device_entry: str
    host_sources: tuple[str, ...]
    device_sources: tuple[str, ...]
    protocol: str
    targets: tuple[str, ...]
    requires: tuple[str, ...]
    ports: tuple[Port, ...]
    primitives: tuple[PrimitiveSpec, ...]
    tasks: tuple[TaskDef, ...]
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class ProgramHandle:
    """Identity used to reject stale task mappings before reuse."""

    program_id: str
    layout: str
    task_table_digest: str
    capability_digest: str

    def check_compatible(self, previous: "ProgramHandle") -> None:
        """Refuse reuse when the component, dispatch table or target changed."""
        if previous != self:
            raise ValueError(f"stale program mapping for {self.program_id}")


def _port(data):
    fields(data, ("name", "access", "dtype", "shape", "layout", "alignment_bytes"), ("optional", "alias_group"))
    shape = tuple(identifier(dim, "shape") if isinstance(dim, str) else uint(dim, "shape")
                  for dim in sequence(data["shape"], "shape"))
    optional = data.get("optional", False)
    if not isinstance(optional, bool):
        raise ValueError("optional must be a boolean")
    alias = identifier(data["alias_group"], "alias_group") if "alias_group" in data else None
    return Port(identifier(data["name"], "port"), choice(data["access"], "access", ("read", "write", "readwrite")),
                text(data["dtype"], "dtype"), shape, text(data["layout"], "layout"),
                alignment(data["alignment_bytes"]), optional, alias)


def _primitive(data):
    fields(data, ("name", "version", "device_impl"), ("scratch_bytes", "alignment_bytes"))
    return PrimitiveSpec(identifier(data["name"], "primitive"), uint(data["version"], "version", 1),
                         identifier(data["device_impl"], "device_impl"),
                         uint(data.get("scratch_bytes", 0), "scratch_bytes"),
                         alignment(data.get("alignment_bytes", 1)))


def _task(data, executor, ports, primitives):
    """Reject unbound operands and ambiguous completion ownership."""
    fields(data, ("local_id", "name", "version", "ports", "resources", "lower", "device_impl", "completion"),
           ("primitives",))
    local_id = uint(data["local_id"], "local_id")
    if local_id in (0, 10):
        raise ValueError(f"reserved local_id {local_id}")
    resources = data["resources"]
    fields(resources, (), ("cube", "vector"))
    if len(resources) != 1 or uint(next(iter(resources.values())), "core count") != 1:
        raise ValueError("a task requires exactly one cube or vector")
    completion = choice(data["completion"], "completion", ("worker", "provider", "ordered"))
    if completion == "ordered" and executor != "pipeline":
        raise ValueError("ordered completion requires a pipeline")
    bindings = names(data, "ports")
    operations = names(data, "primitives")
    if not ports.issuperset(bindings) or not primitives.issuperset(operations):
        raise ValueError(f"unbound port or primitive in task {local_id}")
    return TaskDef(local_id, identifier(data["name"], "task"), uint(data["version"], "version", 1),
                   bindings, next(iter(resources)), identifier(data["lower"], "lower", dotted=True),
                   identifier(data["device_impl"], "device_impl"), completion, operations)


def parse_program(data: dict, component_targets: tuple[str, ...]) -> ProgramSpec:
    """Validate the complete entry before publishing an immutable declaration."""
    fields(data, ("entry", "executor", "layout", "host_entry", "device_entry", "protocol", "ports"),
           ("targets", "requires", "tasks", "diagnostics", "primitives", "host_sources", "device_sources"))
    executor = choice(data["executor"], "executor", ("native", "pipeline", "queued"))
    targets = tuple(sorted(names(data, "targets"))) if "targets" in data else component_targets
    if not targets or not set(targets).issubset(component_targets):
        raise ValueError(f"invalid program targets: {targets}")
    ports = tuple(_port(item) for item in sequence(data["ports"], "ports"))
    primitives = tuple(_primitive(item) for item in sequence(data.get("primitives", []), "primitives"))
    port_names = set(unique((port.name for port in ports), "port"))
    primitive_names = set(unique((primitive.name for primitive in primitives), "primitive"))
    tasks = tuple(_task(item, executor, port_names, primitive_names)
                  for item in sequence(data.get("tasks", []), "tasks"))
    if (executor == "queued" and not tasks) or (executor == "native" and tasks):
        raise ValueError(f"{executor} has an invalid task table")
    unique((task.local_id for task in tasks), "local_id")
    unique((task.name for task in tasks), "task name")
    return ProgramSpec(identifier(data["entry"], "entry"), executor, text(data["layout"], "layout"),
                       identifier(data["host_entry"], "host_entry"), identifier(data["device_entry"], "device_entry"),
                       names(data, "host_sources"), names(data, "device_sources"), text(data["protocol"], "protocol"),
                       targets, tuple(sorted(names(data, "requires"))), ports,
                       tuple(sorted(primitives, key=lambda item: item.name)),
                       tuple(sorted(tasks, key=lambda item: item.local_id)), tuple(sorted(names(data, "diagnostics"))))


def link_program(component: "ComponentSpec", entry: str, target: str) -> ProgramHandle:
    """Bind a validated local table to one component, entry and architecture."""
    program = next((item for item in component.programs if item.entry == entry), None)
    if program is None or target not in program.targets:
        raise ValueError(f"unsupported entry {component.key}/{entry} on {target}")
    providers = {item.partition("@")[0] for item in component.requires + program.requires}
    if program.protocol == "shmem" and "shmem" not in providers:
        raise ValueError(f"{component.key}/{entry} on {target}: protocol shmem requires provider shmem")
    identity = f"{component.key}@{component.version}/{entry}"
    return ProgramHandle(identity, program.layout, digest(program),
                         digest((target, component.requires, program.requires)))

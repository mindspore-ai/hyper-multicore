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
"""Compute the closed input set for a product before any build action."""

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from hmc_sdk.contract._fields import digest, text, unique
from hmc_sdk.contract.component import ComponentSpec
from hmc_sdk.contract.program import ProgramHandle, link_program


@dataclass(frozen=True)
class Provider:
    """One locked provider. Its digest covers the pinned source and adaptations."""

    name: str
    version: str
    sha256: str
    targets: tuple[str, ...]
    requires: tuple[str, ...] = ()

    def __post_init__(self):
        if "@" in text(self.name, "provider") or "@" in text(self.version, "version"):
            raise ValueError("provider name and version cannot contain @")
        if not re.fullmatch("[0-9a-f]{64}", text(self.sha256, "sha256")):
            raise ValueError(f"invalid provider sha256: {self.name}")
        for field in ("targets", "requires"):
            items = getattr(self, field)
            if not isinstance(items, tuple):
                raise ValueError(f"{field} must be a tuple")
            values = unique((text(item, field) for item in items), field)
            object.__setattr__(self, field, tuple(sorted(values)))


@dataclass(frozen=True)
class FrameworkVariant:
    """Pinned build identity and the key used to select its adapter."""

    name: str
    torch_release: str
    pta_release: str
    torch_cxx11_abi: bool

    def __post_init__(self):
        text(self.name, "variant")
        for field in ("torch_release", "pta_release"):
            label = text(getattr(self, field), field)
            match = re.match(r"[vV]?(\d+\.\d+\.\d+)", label)
            if match and label != match[1]:
                raise ValueError(f"{field} must use the adapter release key {match[1]}")
        if not isinstance(self.torch_cxx11_abi, bool):
            raise ValueError("torch_cxx11_abi must be boolean")


def _variants(items):
    variants = tuple(sorted(items, key=lambda item: item.name))
    unique((item.name for item in variants), "variant")
    unique(((item.torch_release, item.pta_release, item.torch_cxx11_abi) for item in variants), "adapter key")
    return variants


@dataclass(frozen=True)
class TargetPlan:
    """Program identities, selected device inputs and dependency-first provider order."""

    target: str
    programs: tuple[ProgramHandle, ...]
    device_sources: tuple[tuple[str, str], ...]
    providers: tuple[Provider, ...]
    excluded: tuple[str, ...]


@dataclass(frozen=True)
class BuildPlan:
    """Shared component inputs and per-architecture selections."""

    components: tuple[ComponentSpec, ...]
    targets: tuple[TargetPlan, ...]
    host_entries: tuple[str, ...]
    host_sources: tuple[tuple[str, str], ...]
    features: tuple[str, ...]
    variants: tuple[FrameworkVariant, ...]
    toolchain: str

    @property
    def fingerprint(self) -> str:
        """Hash the complete selected inputs without any machine-local paths."""
        return digest(self)

    def to_json(self) -> str:
        """Return a reproducible, inspectable plan including its input digest."""
        return json.dumps({"fingerprint": self.fingerprint, **asdict(self)}, sort_keys=True, indent=2)


def _dependencies(requirements, catalog, target):
    """Visit transitive dependencies once but check every incoming pin."""
    ordered = {}
    visiting = []

    def visit(requirement: str) -> None:
        """Track the active path to report dependency cycles."""
        name, pinned, version = requirement.partition("@")
        provider = catalog.get(name)
        if provider is None:
            raise ValueError(f"missing provider {name} on {target}, required by {visiting}")
        if pinned and provider.version != version:
            raise ValueError(f"provider conflict: {requirement}, locked {provider.version}")
        if target not in provider.targets:
            raise ValueError(f"provider {name} does not support {target}")
        if name in visiting:
            raise ValueError("provider cycle: " + " -> ".join([*visiting, name]))
        if name in ordered:
            return
        visiting.append(name)
        for dependency in provider.requires:
            visit(dependency)
        visiting.pop()
        ordered[name] = provider

    for requirement in sorted(requirements):
        visit(requirement)
    return tuple(ordered.values())


def _target_plan(components, target, features, catalog):
    """Keep variant-only devices and providers out of unsupported targets."""
    requirements = set(features)
    handles = []
    excluded = []
    device_sources = []
    for component in components:
        if not any(target in program.targets for program in component.programs):
            raise ValueError(f"component {component.key} has no entry on {target}")
        requirements.update(component.requires)
        sources = list(component.sources.device)
        for program in component.programs:
            if target not in program.targets:
                excluded.append(f"{component.key}/{program.entry}: unsupported on {target}")
                continue
            requirements.update(program.requires)
            handles.append(link_program(component, program.entry, target))
            sources.extend(program.device_sources)
        device_sources.extend((component.key, path) for path in dict.fromkeys(sources))
    return TargetPlan(target, tuple(handles), tuple(device_sources),
                      _dependencies(requirements, catalog, target), tuple(excluded))


def _selected_component(component, targets):
    """Retain shared files and private sources of selected entries only."""
    programs = tuple(item for item in component.programs if targets.intersection(item.targets))
    shared = component.sources
    needed = set(shared.host + shared.device + shared.torch + shared.patches + shared.headers
                 + component.runtime_files + component.build_inputs)
    for program in programs:
        needed.update(program.host_sources + program.device_sources)
    directories = shared.include_dirs + shared.python
    hashes = tuple((name, value) for name, value in component.file_hashes
                   if name in needed or any(name == path or name.startswith(path + "/") for path in directories))
    return replace(component, programs=programs, file_hashes=hashes)


def _host_sources(components):
    for component in components:
        sources = list(component.sources.host)
        for program in component.programs:
            sources.extend(program.host_sources)
        for path in dict.fromkeys(sources):
            yield component.key, path


def _catalog(lock):
    catalog = {}
    for provider in lock:
        if provider.name in catalog:
            raise ValueError(f"conflicting lock for {provider.name}")
        catalog[provider.name] = provider
    return catalog


def _selection(items, field):
    if isinstance(items, str):
        raise ValueError(f"{field} selection must be a collection of names")
    return tuple(sorted(unique((text(item, field) for item in items), field)))


def resolve(components: Iterable[ComponentSpec], targets: Iterable[str], *,
            lock: Iterable[Provider] = (), features: Iterable[str] = (),
            variants: Iterable[FrameworkVariant] = (), toolchain: str = "unspecified") -> BuildPlan:
    """Resolve explicitly supplied snapshots and pins, without I/O or device probing.

    A component must supply an entry on every requested target. Narrower entries
    participate in the common host union only if selected on at least one target.
    """
    selected = tuple(sorted(components, key=lambda item: item.key))
    architectures = _selection(targets, "target")
    if not selected or not architectures:
        raise ValueError("select at least one component and one target")
    unique((item.key for item in selected), "component")
    unique((export.public_name for item in selected for export in item.exports), "export")
    catalog = _catalog(lock)
    requested = _selection(features, "feature")
    adapters = _variants(variants)
    plans = tuple(_target_plan(selected, target, requested, catalog) for target in architectures)
    common = tuple(_selected_component(item, set(architectures)) for item in selected)
    entries = tuple(entry for item in common for entry in item.programs)
    host = unique((entry.host_entry for entry in entries), "host entry")
    unique((entry.device_entry for entry in entries), "device entry")
    return BuildPlan(common, plans, host, tuple(_host_sources(common)), requested, adapters,
                     text(toolchain, "toolchain"))

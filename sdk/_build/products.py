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
"""Resolve named component sets from declarations, without importing the components."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import runpy

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


OPERATORS = Path(__file__).resolve().parents[2] / "operators"


def _read(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def build_inputs() -> dict:
    """Only an explicit, trusted product may add source roots or preflight checks."""
    path = os.environ.get("HP_BUILD_PRODUCT_FILE")
    if not path:
        return {}
    inputs = _read(Path(path)).get("build", {})
    for key in ("source_dirs", "source_files", "preflight", "description", "requirements"):
        values = inputs.get(key, [])
        for entry in values if isinstance(values, list) else [values]:
            if (not isinstance(entry, str) or entry in {"", "."} or Path(entry).is_absolute()
                    or ".." in Path(entry).parts):
                raise ValueError(f"Invalid product input: {entry}")
    return inputs


@dataclass(frozen=True)
class DistributionPolicy:
    """Read publication settings from a trusted product, separate from the Python package namespace."""

    name: str = "hyper-multicore"
    repository: str = ""
    summary: str = "HyperMulticore native runtime"
    repair_full_wheel: bool = False

    @property
    def wheel_name(self) -> str:
        """Use the normalized distribution name in wheel metadata directories."""
        return self.name.replace("-", "_")


def distribution_policy() -> DistributionPolicy:
    """A standalone component bundle keeps its local version and needs no upstream project URL."""
    path = os.environ.get("HP_BUILD_PRODUCT_FILE")
    if not path:
        return DistributionPolicy()
    data = _read(Path(path))
    values = data.get("distribution", {})
    policy = DistributionPolicy(name=data.get("name", DistributionPolicy.name), **values)
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", policy.name):
        raise ValueError("Invalid distribution name")
    if policy.repository and not re.fullmatch(r"[\w.-]+/[\w.-]+", policy.repository):
        raise ValueError("Invalid release repository")
    if not isinstance(policy.repair_full_wheel, bool) or (policy.repair_full_wheel and not policy.repository):
        raise ValueError("Invalid wheel repair policy")
    return policy


def release_metadata() -> tuple[str, str]:
    """Use the caller's release identity, or the SDK standalone distribution defaults."""
    path = os.environ.get("HP_BUILD_RELEASE_FILE")
    if not path:
        return "0.5.0", ">=3.10"
    data = _read(Path(path))
    return data["version"], data["requires_python"]


def bind_runtime(root: Path, programs: Iterable[dict], exports: set[str]) -> None:
    """Embed local worker bindings in the same runtime module for full and selected wheels."""
    template = root / "runtime.py"
    source = template.read_text(encoding="utf-8")
    if source.count("_TASKS = None") != 1:
        raise ValueError("Expected a fresh runtime template")
    index = runpy.run_path(str(Path(__file__).resolve().parents[1] / "runtime/python/_wire.py"))["task_index"]
    tasks = index(programs)
    source = source.replace("_AVAILABLE = None", f"_AVAILABLE = {tuple(sorted(exports))!r}")
    template.write_text(source.replace("_TASKS = None", f"_TASKS = {tasks!r}"), encoding="utf-8")


def recipe(name: str) -> dict:
    """Support an inline native section or a separate build recipe, never both."""
    root = OPERATORS / name
    inline = _read(root / "component.toml").get("native")
    separate = root / "product.toml"
    if (inline is not None) == separate.is_file():
        raise ValueError(f"Declare exactly one of [native] and product.toml for {name}")
    result = inline if inline is not None else _read(separate)
    if not isinstance(result, dict) or not {"wrapper", "symbols", "schemas"} <= result.keys():
        raise ValueError(f"Invalid native declaration for {name}")
    symbols = result["symbols"]
    if not isinstance(symbols, list) or any(not isinstance(symbol, str) or not symbol.isidentifier()
                                            or symbol.startswith("_") for symbol in symbols):
        raise ValueError(f"Expected public wrapper symbols for {name}")
    return result


def requirements(declaration: dict, targets: Iterable[str]) -> set[str]:
    """Return the provider names needed by this component on the requested targets."""
    active = set(targets)
    needed = set(declaration.get("requires", ()))
    for program in declaration["programs"]:
        if active.intersection(program.get("targets", declaration["targets"])):
            needed.update(program.get("requires", ()))
    return {key.partition("@")[0] for key in needed}


@dataclass(frozen=True)
class Product:
    """The full facade is opt-in. Standalone installations have no default inventory."""

    components: tuple[str, ...]
    wheel_label: str = ""

    @property
    def declarations(self) -> tuple[dict, ...]:
        """Read selected component declarations."""
        return tuple(_read(OPERATORS / name / "component.toml") for name in self.components)

    @property
    def identity(self) -> dict:
        """Record the component inventory separately from the adapter manifest's layout discriminator."""
        versions = {item["sdk_api"] for item in self.declarations}
        if len(versions) != 1:
            raise ValueError("Expected one component SDK API version")
        return {"components": list(self.components), "sdk_api": versions.pop()}

    @property
    def recipes(self) -> dict[str, dict]:
        """Read component-owned native build options."""
        return {name: recipe(name) for name in self.components}

    def requirements(self, targets: Iterable[str]) -> set[str]:
        """Include requirements only from programs in the active target closure."""
        return {name for item in self.declarations for name in requirements(item, targets)}

    def communication_targets(self, backends: dict[str, dict]) -> dict[str, dict]:
        """Filter build contexts and capability publication by the same owner and target."""
        return {name: backend for name, backend in backends.items() if "shmem" in self.requirements((name,))}

    @property
    def communication(self) -> bool:
        """Whether any declared target uses communication."""
        return "shmem" in self.requirements({t for item in self.declarations for t in item["targets"]})

    @property
    def python_dependencies(self) -> list[str]:
        """Collect explicitly declared runtime requirements of selected components."""
        dependencies = set()
        for name, options in self.recipes.items():
            entries = options.get("python_dependencies", [])
            if not isinstance(entries, list) or not all(isinstance(item, str) and item.strip() for item in entries):
                raise ValueError(f"Invalid python_dependencies for {name}")
            dependencies.update(entries)
        return sorted(dependencies)

    def uses(self, capability: str) -> bool:
        """Whether at least one selected component needs a runtime feature."""
        return any(capability in options.get("capabilities", ()) for options in self.recipes.values())

    def hooks(self, phase: str) -> Iterator[tuple[str, Callable]]:
        """Load explicitly declared, trusted build inputs only in the build process."""
        for name, options in self.recipes.items():
            if "build_hook" in options:
                root = OPERATORS / name
                path = root / options["build_hook"]
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or path.suffix != ".py":
                    raise ValueError(f"Invalid build hook: {path}")
                callback = runpy.run_path(str(path)).get(phase)
                if callback is not None:
                    yield name, callback

    @property
    def variant_keys(self) -> tuple[str, ...]:
        """Return optional fields contributed to each adapter record."""
        return tuple(key for recipe in self.recipes.values() for key in recipe.get("variant_keys", ()))

    @property
    def programs(self) -> tuple[dict, ...]:
        """Enumerate program declarations before target selection."""
        return tuple(program for item in self.declarations for program in item["programs"])

    @property
    def kernels(self) -> tuple[str, ...]:
        """Return the unconditional device entries."""
        return tuple(item["device_entry"] for item in self.programs if "targets" not in item)

    def kernels_for(self, arch: str) -> set[str]:
        """Compute the exact device inventory for this target."""
        return {item["device_entry"] for item in self.programs if arch in item.get("targets", (arch,))}

    def version(self, base: str) -> str:
        """Preserve the full version or append the selected wheel label."""
        if not self.wheel_label:
            return base
        return base + ("." if "+" in base else "+") + self.wheel_label


def full_product() -> Product:
    """Only the product launcher supplies an official catalog. SDK jobs select explicit components."""
    path = os.environ.get("HP_BUILD_PRODUCT_FILE")
    if not path:
        return Product(())
    data = _read(Path(path))
    if data.get("api", {}).get("scopes") != ["public", "experimental"]:
        raise ValueError("Product must declare the public and experimental API scopes")
    names = data["components"]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.isascii() or not name.isidentifier() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid product component list")
    return Product(tuple(names))


def selection(value: str) -> str:
    """Only consult explicitly selected components, including in large external workspaces."""
    names = sorted(value.split(","))
    if len(names) != len(set(names)) or any(
            not name.isidentifier() or not name.isascii() or not (OPERATORS / name / "component.toml").is_file()
            for name in names):
        raise ValueError(f"Unsupported component selection: {value}")
    return ",".join(names)


def select(value: str | None) -> Product:
    """Return a deterministic product, without precomputing the power set."""
    official = full_product()
    if value is None and not official.components:
        raise ValueError("Specify at least one component or a product catalog")
    if value is None or value == ",".join(sorted(official.components)):
        return official
    names = tuple(selection(value).split(","))
    fragments = [recipe(name).get("wheel_label", name) for name in names]
    labels = [re.sub("_+", ".", fragment).strip(".").lower() for fragment in fragments]
    if not all(re.fullmatch(r"[a-z0-9]+(?:[.][a-z0-9]+)*", label) for label in labels):
        raise ValueError("Invalid component wheel label")
    # The repository catalog owns its established release labels. External projects
    # need a stable identity across workspaces, even with identical display labels.
    if not set(names).issubset(official.components):
        identity = [(item["namespace"], item["name"], item["version"]) for item in Product(names).declarations]
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        labels.append("c" + digest[:16])
    return Product(names, ".".join(labels))


def from_metadata(info: dict) -> Product:
    """Recover a canonical selection from the recorded package metadata."""
    if "components" in info:
        product = select(",".join(info["components"]))
        if not product.wheel_label or list(product.components) != info["components"]:
            raise ValueError("Unknown product component selection")
    else:
        product = select(None)
    if "product" in info and info["product"] != product.identity:
        raise ValueError("Deployment identity differs from the selected components or SDK API")
    return product

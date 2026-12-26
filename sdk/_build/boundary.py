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
"""Check the component-facing runtime API before compiling native sources."""

import ast
from functools import lru_cache
import json
from importlib.util import resolve_name
from pathlib import Path
import re
import runpy

from hmc_sdk.contract.component import ComponentSpec

from .products import requirements
from .python_bindings import PythonBindings

_ROOT = Path(__file__).resolve().parents[1] / "runtime/python"
_PRIVATE = re.compile(
    r"(?:^|[/\\])(sdk|hmc_sdk|providers|_build|_core)(?:[/\\]|$)|shmem/ccsrc|ops/runtime|runtime/core")


@lru_cache(maxsize=1)
def _api():
    return json.loads((_ROOT.parents[1] / "docs/api.json").read_text(encoding="utf-8"))


def _exports(path):
    """Read literal export declarations without executing the runtime or importing Torch."""
    result = set()
    for node in ast.parse((_ROOT / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            declared = node.targets[0].id in {"_EXPORTS", "_OPTIONAL", "__all__"}
            if declared and isinstance(node.value, (ast.Dict, ast.List)):
                result.update(ast.literal_eval(node.value))
    return result


def _implementation(product, communication):
    """Return just the symbols selected by the component."""
    public = {
        "": {"runtime", "diagnostics", "scheduler", "torch"},
        "runtime": _exports("runtime.py"),
        "scheduler": _exports("scheduler/__init__.py"),
        "diagnostics": _exports("diagnostics/__init__.py"),
        "torch": {"ops"},
        "torch.ops": set(product["symbols"]),
    }
    capabilities = product.get("capabilities", ())
    if "typed_tiling" in capabilities:
        public[""].add("tasks")
        public["tasks"] = _exports("tasks/__init__.py")
        public["tasks.typed_tiling"] = _exports("tasks/typed_tiling.py")
    if "module" not in capabilities:
        public["runtime"].difference_update({"MulticoreModule", "RuntimeOwner"})
    if "parameter_precision" not in capabilities:
        public["runtime"].discard("preserve_fp32_parameters")
    if communication:
        public[""].add("shmem")
        public["shmem"] = _exports("shmem/__init__.py") | {"runtime"}
        public["shmem.runtime"] = _exports("shmem/runtime.py")
        public["shmem.runtime.collective"] = _exports("_collective.py")
    else:
        public["runtime"].discard("device_ub_bytes")
    return public


def runtime_surface(
    product: dict, communication: bool, targets: list[str] | tuple[str, ...] = (),
) -> dict[str, set[str]]:
    """The versioned contract and implementation must agree before analyzing any client."""
    api = _api()
    if api["version"] != 1 or set(targets).difference(api["targets"]):
        raise ValueError("Unsupported SDK API version or target")
    enabled = {"base", *product.get("capabilities", ())}
    if communication:
        enabled.add("shmem")
    public = {"torch.ops": set(product["symbols"])}
    for capability in enabled:
        if capability not in api["runtime"]:
            raise ValueError(f"Unknown runtime capability: {capability}")
        for module, symbols in api["runtime"][capability].items():
            key = module.removeprefix("hyper_multicore").lstrip(".")
            public.setdefault(key, set()).update(symbols)
    if public != _implementation(product, communication):
        raise ValueError("Runtime exports differ from the SDK API contract")
    return public


def _dynamic_module(argument, package, constant):
    """Resolve static module names and allow component-local backend selection."""
    if isinstance(argument, ast.Name) and constant is not None:
        return resolve_name(constant, package)
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return resolve_name(argument.value, package)
    if isinstance(argument, ast.JoinedStr) and len(argument.values) >= 2:
        prefix, separator = argument.values[:2]
        if (isinstance(prefix, ast.FormattedValue) and getattr(prefix.value, "id", "") == "__name__"
                and getattr(separator, "value", None) == "."):
            return None
    raise ValueError(f"Undeclared dynamic dependency at {package}:{argument.lineno}")


def _literal_import_names(tree, bindings):
    """Only bind unambiguous string constants, irrespective of AST traversal order."""
    values = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                value = node.value.value if isinstance(node.value, ast.Constant) else None
                key = bindings.key(target, target.id)
                values[key] = value if key not in values else None
    return {key: value for key, value in values.items() if isinstance(value, str)}


def _import_result(node, module, function):
    """The built-in importer returns the root unless a non-empty fromlist was requested."""
    if function == "import_module":
        return module
    names = node.args[3] if len(node.args) > 3 else next((k.value for k in node.keywords if k.arg == "fromlist"), None)
    if names is None:
        return module.split(".")[0]
    try:
        return module if ast.literal_eval(names) else module.split(".")[0]
    except (ValueError, TypeError) as error:
        raise ValueError(f"Undeclared dynamic dependency at line {node.lineno}") from error


def _references(tree, package, calls):
    """Resolve relative references and literal dynamic imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield node.lineno, module, item.name
        elif calls.get(node):
            yield node.lineno, calls[node][0], ""


def _python_modules(paths):
    """Map deployed files to import names, independently of checkout contents."""
    modules = {}
    for path in paths:
        if path.suffix == ".py":
            module = path.parent if path.name == "__init__.py" else path.with_suffix("")
            name = ".".join(module.parts)
            if name in modules:
                raise ValueError(f"Duplicate Python module: {name}")
            modules[name] = path
    return modules


def _bindings(project, deployment, declaration, product):
    """Validate entries against precisely the frozen deployment files."""
    if not product["symbols"]:
        raise ValueError(f"Missing wrapper symbols for {project.name}")
    files = set(map(Path, deployment))
    modules = _python_modules(files)
    entries = ["torch." + product["wrapper"], *(item["module"] for item in declaration["exports"])]
    for module in entries:
        if module not in modules:
            raise ValueError(f"Undeclared Python entry for {project.name}: {module}")
    if "adapter_check" in product:
        check = Path(product["adapter_check"])
        if check.parent != Path("torch") or check not in files or check.suffix != ".py":
            raise ValueError(f"Invalid adapter_check for {project.name}: {check}")
    return modules


def _defined_names(tree):
    """Track direct top-level bindings in execution order, without running the module."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(item.asname or item.name.split(".")[0] for item in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.Delete):
            names.difference_update(item.id for item in ast.walk(node)
                                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Del))
    return names


def _check_entries(declaration, product, symbols):
    """Validate the generated imports and the runpy adapter lookup without executing the client."""
    entries = [(item["module"], item["symbol"]) for item in declaration["exports"]]
    entries.extend(("torch." + product["wrapper"], symbol) for symbol in product["symbols"])
    if "adapter_check" in product:
        entries.append(("torch." + Path(product["adapter_check"]).stem, "check_adapter"))
    for module, symbol in entries:
        if symbol not in symbols.get(module, ()):
            raise ValueError(f"Missing Python symbol: {module}.{symbol}")


_DISPATCHER = "torch.ops.hyper_multicore"
_IMPORTERS = {"importlib.import_module": "import_module", "builtins.__import__": "__import__"}


def _imports(tree, package, bindings):
    """Record fully qualified origins, including local re-exports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                name = item.name.partition(".")[0]
                yield bindings.key(item, item.asname or name), item.name if item.asname else name
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield bindings.key(item, item.asname or item.name), f"{source}.{item.name}"


def _member(node):
    """Read ordinary attributes and their literal getattr equivalent."""
    if isinstance(node, ast.Attribute):
        return node.value, node.attr
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") in {"getattr", "hasattr"} and len(node.args) >= 2:
        return node.args[0], getattr(node.args[1], "value", None)
    return None, None


def _return_values(function):
    """Collect returns from one function body, excluding nested scopes."""
    nodes = list(function.body)
    while nodes:
        node = nodes.pop()
        if isinstance(node, ast.Return):
            yield node.value
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.extend(ast.iter_child_nodes(node))


def _direct_consumer(func, consumers, bindings):
    return isinstance(func, ast.Name) and (
        func.id in {"getattr", "hasattr"} or bindings.key(func, func.id) in consumers)


def _opaque_inputs(node, consumers, bindings):
    """Identify SDK module uses whose receiver cannot be checked as a local alias."""
    if isinstance(node, ast.Call):
        if not _direct_consumer(node.func, consumers, bindings):
            yield from node.args
            yield from (keyword.value for keyword in node.keywords)
    elif isinstance(node, ast.arguments):
        yield from node.defaults
        yield from node.kw_defaults
    elif isinstance(node, ast.ClassDef):
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from _return_values(method)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not isinstance(getattr(node, "ctx", None), ast.Store):
        yield from node.elts
    elif isinstance(node, ast.Dict):
        yield from node.values
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
        if any(not isinstance(target, ast.Name) for target in targets):
            yield node.value


def _presence_check(node):
    """Allow local names and explicit tests without transferring the underlying handle."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return all(isinstance(target, ast.Name) for target in targets)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        return any(isinstance(x, ast.Constant) and x.value is None for x in (node.left, *node.comparators))
    return False


def _item_types(origins):
    """Use one collection contract for indexing, iteration and destructuring."""
    return {name[:-2] for name in origins if name.startswith("@") and name.endswith("[]")}


class _ModuleReferences:
    """Propagate module and importer identities through the selected component graph."""

    def __init__(self, root: Path, path: Path, tree: ast.Module) -> None:
        """Index a single selected source without importing the client."""
        self.path = root / path
        self.package = ".".join(("hyper_multicore", *path.parent.parts))
        self.tree = tree
        self.bindings = PythonBindings(tree)
        self.constants = _literal_import_names(tree, self.bindings)
        self.imports = list(_imports(tree, self.package, self.bindings))
        self.aliases = {(tree, "__import__"): {"builtins.__import__"}}
        self.calls = {}
        self.nodes = list(ast.walk(tree))
        self.functions = {}
        self.records = {}
        self.tuples = {}
        self._changed = False

    def _extend(self, known, values):
        if not known.issuperset(values):
            known.update(values)
            self._changed = True

    def _bind(self, key, origins):
        if origins:
            self._extend(self.aliases.setdefault(key, set()), origins)

    def register_definitions(self, module: str, signatures: dict) -> None:
        """Register scoped record fields and link calls to the receiving parameter bindings."""
        for node in self.nodes:
            if isinstance(node, ast.ClassDef):
                self._record_fields(module, node)
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = self.bindings.key(node, node.name)
                function, expressions = node, tuple(_return_values(node))
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda) and isinstance(
                    node.targets[0], ast.Name):
                key = self.bindings.key(node.targets[0], node.targets[0].id)
                function, expressions = node.value, (node.value.body,)
            else:
                continue
            handle = f"{module}:{function.lineno}:{function.col_offset}"
            self._bind(key, {handle})
            self.functions[handle] = expressions
            args = function.args
            positional = args.posonlyargs + args.args
            destinations = {arg.arg: self.aliases.setdefault(self.bindings.key(arg, arg.arg), set())
                            for arg in positional + args.kwonlyargs}
            signatures[handle] = [destinations[arg.arg] for arg in positional], destinations

    def _record_fields(self, module, cls):
        """Keep fields of typed component records tied to their declaring class."""
        fields = {field.target.id: self.bindings.fields[field] for field in cls.body
                  if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)}
        if fields:
            handle = f"#{module}:{cls.lineno}:{cls.col_offset}"
            self._bind(self.bindings.key(cls, cls.name), {handle})
            self.records[handle] = fields
            for arg in self.bindings.receivers[cls]:
                self._bind(self.bindings.key(arg, arg.arg), {handle})

    def _pass_arguments(self, call, signature, index):
        """Transfer known identities via this call's actual arguments, never by matching spelling."""
        positional, names = signature
        for destination, arg in zip(positional, call.args):
            if isinstance(arg, ast.Starred):
                break
            self._extend(destination, self.origins(arg, index))
        for keyword in call.keywords:
            if keyword.arg in names:
                self._extend(names[keyword.arg], self.origins(keyword.value, index))

    def _constant(self, node):
        if isinstance(node, ast.Name):
            return self.constants.get(self.bindings.key(node, node.id))
        return None

    def origins(self, node: ast.AST | None, index: dict[str, set[str]]) -> set[str] | tuple[str, ...]:
        """Resolve module, callable and typed value identities without executing client code."""
        if isinstance(node, ast.Name):
            return self.aliases.get(self.bindings.key(node, node.id), ())
        if isinstance(node, (ast.NamedExpr, ast.Await)):
            return self.origins(node.value, index)
        if isinstance(node, ast.Tuple):
            return self.tuples.get(node, ())
        if node in self.bindings.super_calls:
            arg = self.bindings.super_calls[node]
            return self.aliases.get(self.bindings.key(arg, arg.arg), ())
        if isinstance(node, ast.Subscript):
            return self._item_origins(node.value, node.slice, index)
        if node in self.calls:
            return (self.calls[node][1],)
        if isinstance(node, ast.IfExp):
            return {*self.origins(node.body, index), *self.origins(node.orelse, index)}
        base, attr = _member(node)
        if base is None and isinstance(node, ast.Call):
            return {ref for name in self.origins(node.func, index) for ref in index.get(name + "()", ())}
        if base is None:
            return ()
        return {ref for name in self.origins(base, index) for ref in index.get(f"{name}.{attr}", ())}

    def _item_origins(self, base, key, index):
        """Check module cache access and preserve collection types across slices."""
        origins = self.origins(base, index)
        if "sys.modules" in origins:
            name = getattr(key, "value", None)
            if isinstance(key, ast.Name):
                name = self._constant(key)
            if isinstance(name, str) and name.partition(".")[0] in {"sdk", "hmc_sdk", "hyper_multicore"}:
                raise ValueError(f"Undeclared or private dependency at {self.path}:{key.lineno}: {name}")
        if isinstance(key, ast.Slice):
            return origins
        return _item_types(origins) | self._tuple_slot(origins, getattr(key, "value", None), index)

    @staticmethod
    def _tuple_slot(origins, position, index):
        """An explicit tuple can return SDK values alongside unrelated local objects."""
        return {item for origin in origins for item in index.get(f"{origin}[{position}]", ())}

    def _track_call(self, node, index, signatures):
        """Resolve known local calls, explicit imports and interpreter cache lookups."""
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            self._item_origins(node.func.value, node.args[0], index)
        for origin in tuple(self.origins(node.func, index)):
            if origin in signatures:
                self._pass_arguments(node, signatures[origin], index)
            if origin not in _IMPORTERS:
                continue
            argument = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
            if argument:
                module = _dynamic_module(argument, self.package, self._constant(argument))
                if module:
                    self.calls[node] = (module, _import_result(node, module, _IMPORTERS[origin]))

    def _annotation_types(self, annotation, index):
        if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
            return self._annotation_types(annotation.left, index) | self._annotation_types(annotation.right, index)
        return {value for origin in self.origins(annotation, index)
                for value in index.get(origin + "()", ()) if value.startswith(("@", "#"))}

    def _track_arguments(self, index, build):
        """A hook gets an SDK-owned context even when it omits the annotation."""
        hooks = {"common_artifacts", "shared_host", "torch_definitions", "adapter"}
        for arg, annotation in self.bindings.annotations.items():
            self._bind(self.bindings.key(arg, arg.arg), self._annotation_types(annotation, index))
        for decl, annotation in self.bindings.fields.items():
            if isinstance(decl.target, ast.Name):
                self._assign(decl.target, self._annotation_types(annotation, index), index)
        for handle, fields in self.records.items():
            index[handle + "()"] = {handle}
            for name, annotation in fields.items():
                types = self._annotation_types(annotation, index)
                if types:
                    self._extend(index.setdefault(f"{handle}.{name}", set()), types)
        if build:
            for node in self.tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in hooks:
                    arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    if arguments:
                        arg = arguments[0]
                        self._bind(self.bindings.key(arg, arg.arg), {"@NativeBuildContext"})

    def _track_class(self, cls, index):
        """Propagate inheritance without treating component members as SDK members."""
        bases = {origin for base in cls.bases
                 for origin in self.origins(base.value if isinstance(base, ast.Subscript) else base, index)}
        if bases.intersection({"@MulticoreModule", "@component_module"}):
            self._bind(self.bindings.key(cls, cls.name), {"@component_module"})
            for arg in self.bindings.receivers[cls]:
                self._bind(self.bindings.key(arg, arg.arg), {"@component_module"})

    def propagate(self, index: dict[str, set[str]], module: str, build: bool, signatures: dict) -> bool:
        """Keep scoped bindings in the fixed point. Export module-level names only."""
        self._changed = False
        for key, origin in self.imports:
            self._bind(key, index.get(origin))
        self._track_arguments(index, build)
        self._track_expressions(module, index, signatures)
        for handle, expressions in self.functions.items():
            values = {ref for expr in expressions for ref in self.origins(expr, index)}
            if values:
                self._extend(index.setdefault(handle + "()", set()), values)
        for (scope, name), values in self.aliases.items():
            if scope is self.tree and values:
                self._extend(index.setdefault(f"{module}.{name}", set()), values)
        return self._changed

    def _track_expressions(self, module, index, signatures):
        """Follow calls, assignments and iteration in the current propagation pass."""
        for node in self.nodes:
            if isinstance(node, ast.Call):
                self._track_call(node, index, signatures)
            elif isinstance(node, ast.ClassDef):
                self._track_class(node, index)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                self._assign(node.target, _item_types(self.origins(node.iter, index)), index)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                origins = self.origins(node.value, index)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self._assign(target, origins, index)
            elif isinstance(node, ast.Tuple) and isinstance(node.ctx, ast.Load):
                self._track_tuple(module, node, index)

    def _track_tuple(self, module, node, index):
        handle = f"{module}:{node.lineno}:{node.col_offset}:tuple"
        for position, value in enumerate(node.elts):
            values = self.origins(value, index)
            if values:
                self.tuples[node] = (handle,)
                self._extend(index.setdefault(f"{handle}[{position}]", set()), values)

    def _assign(self, target, origins, index):
        if isinstance(target, ast.Name):
            self._bind(self.bindings.key(target, target.id), origins)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for position, item in enumerate(target.elts):
                if isinstance(item, ast.Starred):
                    self._assign(item.value, origins, index)
                else:
                    items = _item_types(origins) | self._tuple_slot(origins, position, index)
                    self._assign(item, items, index)

    def _check_module_arguments(self, surface, index):
        """Keep opaque calls and object storage from hiding SDK module handles."""
        public = {f"hyper_multicore.{key}.{symbol}" for key, names in surface.items() for symbol in names}
        consumers = {key for key, origin in self.imports if origin in public}
        for node in self.nodes:
            for value in _opaque_inputs(node, consumers, self.bindings):
                for origin in self.origins(value, index):
                    prefix, _, name = origin.partition(".")
                    if origin == _DISPATCHER or (prefix == "hyper_multicore" and name in surface):
                        raise ValueError(f"Undeclared or private dependency at {self.path}:{value.lineno}: "
                                         f"pass the required public symbol instead of module {origin}")

    def _check_binding_access(self, node, index, enums, tasks):
        """Distinguish common and locally declared ids from other installed task tables."""
        if isinstance(node, ast.Call):
            for origin in self.origins(node.func, index):
                if origin == "@binding":
                    _check_binding(node, tasks, self.path)
                if origin[1:] in enums and node.args and isinstance(node.args[0], ast.Constant):
                    if node.args[0].value not in enums[origin[1:]].values():
                        raise ValueError(f"Undeclared task id at {self.path}:{node.lineno}: {node.args[0].value}")
        if isinstance(node, ast.Subscript):
            for origin in self.origins(node.value, index):
                if origin[1:] in enums:
                    key = getattr(node.slice, "value", None)
                    _check_typed_member(origin[1:], key, self.path, node.lineno, enums)
        if isinstance(node, (ast.For, ast.comprehension)):
            if any(origin[1:] in enums for origin in self.origins(node.iter, index)):
                raise ValueError(f"Enumerating unscoped component ids at {self.path}:{node.iter.lineno}")

    def _check_presence(self, index):
        """Opaque session results can be named locally and compared with None only."""
        presence = {"@" + kind for kind, access in _api()["return_only"].items() if access == "presence"}
        for parent in self.nodes:
            if _presence_check(parent):
                continue
            for node in ast.iter_child_nodes(parent):
                if isinstance(node, ast.expr) and presence.intersection(self.origins(node, index)):
                    raise ValueError(f"Undeclared or private dependency at {self.path}:{node.lineno}: "
                                     "opaque result permits only a presence check")

    def check_members(self, surface: dict[str, set[str]], index: dict[str, set[str]],
                      registrations: set[str] | frozenset[str], bindings: tuple[dict, dict]) -> None:
        """Check each possible SDK origin at the point where its attribute is consumed."""
        self._check_module_arguments(surface, index)
        enums, tasks = bindings
        self._check_presence(index)
        for node in self.nodes:
            self._check_binding_access(node, index, enums, tasks)
            base, attr = _member(node)
            if base is None:
                continue
            for origin in self.origins(base, index):
                prefix, _, name = origin.partition(".")
                if origin == "@component_module":
                    if not isinstance(attr, str) or attr in _resource_members():
                        raise ValueError(f"Private SDK resource access at {self.path}:{node.lineno}: {attr}")
                elif origin.startswith("@"):
                    _check_typed_member(origin[1:], attr, self.path, node.lineno, enums)
                if origin == _DISPATCHER and attr not in registrations:
                    raise ValueError(f"Undeclared or private dependency at {self.path}:{node.lineno}: {origin}.{attr}")
                if prefix == "hyper_multicore" and name in surface and attr not in surface[name]:
                    raise ValueError(f"Undeclared or private dependency at {self.path}:{node.lineno}: {name}.{attr}")


# Only literal schemas in registration blocks of this component establish ownership.
# Tokenize comments and string literals atomically so examples and lambda bodies do not grant access.
_CPP_TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\w+|[^\s]', re.S)
_LIBRARY = {"TORCH_LIBRARY", "TORCH_LIBRARY_FRAGMENT"}


def _registered_names(path: Path):
    """Read the receiver's literal definitions inside each HyperMulticore library block."""
    tokens = [s for s in _CPP_TOKEN.findall(path.read_text(encoding="utf-8")) if not s.startswith(("//", "/*"))]
    depth, start, receiver = 0, 0, None
    for index, token in enumerate(tokens):
        if not depth:
            if (token in _LIBRARY and tokens[index + 1:index + 4] == ["(", "hyper_multicore", ","]
                    and tokens[index + 5:index + 7] == [")", "{"]):
                receiver = tokens[index + 4]
                depth = 1
                start = index + 7
            continue
        if index < start:
            continue
        if token in {"{", "}"}:
            depth += 1 if token == "{" else -1
        elif depth == 1 and token == receiver and tokens[index + 1:index + 4] == [".", "def", "("]:
            match = re.match(r'"(\w+)(?:\.|\(|")', tokens[index + 4])
            if not match:
                raise ValueError(f"Expected literal dispatcher schema in {path}")
            yield match[1]


def dispatcher_schemas(owner: Path, sources: tuple[str, ...]) -> set[str]:
    """The small runtime smoke-test list is not the full dispatcher registration table."""
    return {name for path in sources for name in _registered_names(owner / path)}


def _check_dispatcher_import(module, symbol, registrations, path, line):
    """Apply the same ownership rule to imports and attribute-based lookups."""
    if module == _DISPATCHER or module.startswith(_DISPATCHER + "."):
        child = module.removeprefix(_DISPATCHER).lstrip(".") or symbol
        if child and child not in registrations:
            raise ValueError(f"Undeclared or private dependency at {path}:{line}: {module} {symbol}")


def _check_imports(refs, surface, symbols, registrations, *, build=False):
    """Enforce ownership of imported names."""
    tree, package, calls, path = refs.tree, refs.package, refs.calls, refs.path
    for line, module, symbol in _references(tree, package, calls):
        prefix, _, name = module.partition(".")
        _check_dispatcher_import(module, symbol, registrations, path, line)
        if build and module == "hmc_sdk.build.context" and symbol in {"NativeBuildContext", "CommunicationTarget"}:
            continue
        if prefix == "hyper_multicore":
            if name == "shmem.runtime.collective":
                raise ValueError(f"Use from hyper_multicore.shmem.runtime import collective at {path}:{line}")
            child = ".".join(filter(None, (name, symbol)))
            if child in symbols or symbol in symbols.get(name, ()):
                continue
            if name in surface and (not symbol or symbol in surface[name]):
                continue
        elif prefix not in {"hmc_sdk", "sdk", "operators", "_build", "_native_manifest", "_wire"}:
            continue
        raise ValueError(f"Undeclared or private dependency at {path}:{line}: {module} {symbol}")


@lru_cache(maxsize=1)
def _resource_members():
    """Private methods and member storage owned by the shared module base."""
    tree = ast.parse((_ROOT / "modules/module.py").read_text(encoding="utf-8"))
    base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MulticoreModule")
    names = {node.name for node in base.body if isinstance(node, ast.FunctionDef)}
    names.update(node.attr for node in ast.walk(base) if isinstance(node, ast.Attribute)
                 and getattr(node.value, "id", None) == "self")
    return {name for name in names if name.startswith("_") and not name.startswith("__")}


@lru_cache(maxsize=1)
def _reserved_ids():
    """Read the SDK's own enum literals without importing a framework or a merged package."""
    tables = {}
    for source in ("config.py", "graph.py"):
        tree = ast.parse((_ROOT / "scheduler" / source).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "legacy_enum":
                _, name, group, base = node.args
                keys = ast.literal_eval(base)
                for item in node.keywords:
                    keys.update(ast.literal_eval(item.value))
                tables[name.value] = group.value, keys
    return tables


def _owned_bindings(root, declaration, product):
    """Scope legacy enum extensions and program-local task names to the declaring owner."""
    wire = product.get("extensions", {}).get("wire")
    if wire and (wire not in declaration.get("runtime_files", ()) or Path(wire).name != wire):
        raise ValueError(f"Invalid wire registration: {wire}")
    extra = runpy.run_path(str(_ROOT / "_wire.py"))["records"]([root / wire] if wire else [])
    enums = {name: {**keys, **extra[kind]} for name, (kind, keys) in _reserved_ids().items()}
    tasks = {p["host_entry"]: {t["name"] for t in p.get("tasks", ())} for p in declaration["programs"]}
    return enums, tasks


def _check_binding(call, tasks, path):
    """The entry point must be explicit. A dynamic task stays scoped by its owning entry at runtime."""
    args = dict(zip(("host_entry", "name"), call.args))
    args.update({kw.arg: kw.value for kw in call.keywords})
    host = getattr(args.get("host_entry"), "value", None)
    task = args.get("name")
    if not isinstance(host, str) or host not in tasks or (
            isinstance(task, ast.Constant) and task.value not in tasks[host]):
        raise ValueError(f"Undeclared task binding at {path}:{call.lineno}: {host}")


def _check_typed_member(owner, attr, path, line, enums):
    """Public class names do not convey access to instance implementation state."""
    api = _api()
    members = api["build"].get(owner, api["members"].get(owner))
    if owner in enums and attr not in {"value", "name"}:
        members = enums[owner]
    if not isinstance(attr, str) or attr.startswith("_") or (members is not None and attr not in members):
        raise ValueError(f"Undeclared or private dependency at {path}:{line}: {owner}.{attr}")


def _type_index(surface, build):
    """Keep SDK constructors distinct from module handles and local user classes."""
    types = {f"hyper_multicore.{module}.{name}": name for module, symbols in surface.items()
             for name in symbols if name[:1].isupper() and not name.isupper()}
    if build:
        types.update({f"hmc_sdk.build.context.{name}": name for name in _api()["build"]})
    index = {"@component_module()": {"@component_module"}}
    for member, result in _api()["member_types"].items():
        key = "@" + member
        if key.endswith("()"):
            method = key.removesuffix("()")
            index[method] = {method}
        index[key] = {"@" + result}
    for factory, result in _api()["returns"].items():
        index[factory] = {factory}
        index[factory + "()"] = {"@" + result}
    for name in ("task_binding", "program_tasks"):
        index.setdefault(f"hyper_multicore.runtime.{name}", set()).add("@binding")
    for full, name in types.items():
        index[full] = {full, "@" + name}
        index[full + "()"] = {"@" + name}
    return index


def _check_sources(root, modules, surface, *, registrations=frozenset(), build=False, bindings=None):
    """Resolve local submodules and attributes against exactly the selected files."""
    trees = {name: ast.parse((root / path).read_text(encoding="utf-8"), filename=str(root / path))
             for name, path in modules.items()}
    symbols = {name: _defined_names(tree) for name, tree in trees.items()}
    references = {"hyper_multicore." + name: _ModuleReferences(root, modules[name], tree)
                  for name, tree in trees.items()}
    handles = {"hyper_multicore", "importlib", "builtins", *_IMPORTERS, *references,
               "sys", "sys.modules", "torch", "torch.ops", _DISPATCHER}
    handles.update(f"hyper_multicore.{key}" for key in surface if key)
    index = {name: {name} for name in handles}
    index.update(_type_index(surface, build))
    signatures = {}
    for name, refs in references.items():
        refs.register_definitions(name, signatures)
    changed = True
    while changed:
        changed = False
        for name, refs in references.items():
            changed |= refs.propagate(index, name, build, signatures)
    for refs in references.values():
        refs.check_members(surface, index, registrations, bindings or ({}, {}))
        _check_imports(refs, surface, symbols, registrations, build=build)
    return symbols


def validate_project(project: Path, owner: Path, component: ComponentSpec, declaration: dict, product: dict,
                     targets: list[str] | tuple[str, ...], registrations: set[str]) -> set[str]:
    """Validate owner inputs and return its declared runtime exports for assembly."""
    if "build_hook" in product and product.get("build_api") != "1":
        raise ValueError(f"Unsupported build_api for {project.name}")
    communication = {target for target in targets if "shmem" in requirements(declaration, (target,))}
    surface = runtime_surface(product, bool(communication), targets)
    experimental = {item.public_name for item in component.exports if item.scope == "experimental"}
    if experimental:
        surface["experimental"] = experimental
    deployment = set(component.runtime_files)
    modules = _bindings(project, deployment, declaration, product)
    bindings = _owned_bindings(owner, declaration, product)
    symbols = _check_sources(owner, modules, surface, registrations=registrations, bindings=bindings)
    _check_entries(declaration, product, symbols)
    hooks = list(product.get("build_inputs", ()))
    if "build_hook" in product:
        hooks.append(product["build_hook"])
    build_modules = _python_modules(map(Path, hooks))
    _check_sources(project, build_modules, {}, build=True)
    for paths in declaration["sources"].values():
        for value in paths:
            if _PRIVATE.search(value):
                raise ValueError(f"Private SDK source in {project}: {value}")
    _check_mounts(project, product)
    for path in [project / hook for hook in hooks] + [project / "component.toml", project / "product.toml"]:
        if path.is_file():
            _check_private_paths(path)
    _check_paths(owner, component, product, set(targets), communication, deployment)
    return surface["runtime"]


def _check_mounts(project, product):
    """Check local resource ownership and reject private output locations."""
    for mount in product.get("mounts", ()):
        for directory in mount["into"]:
            if _PRIVATE.search(directory) or ".." in Path(directory).parts or Path(directory).is_absolute():
                raise ValueError(f"Invalid mount destination: {directory}")
        if mount["asset"].startswith("local:"):
            relative = Path(mount["asset"][6:])
            origin = project / "native" / relative
            if not origin.exists() or not origin.resolve().is_relative_to((project / "native").resolve()):
                raise ValueError(f"Unknown local asset: {relative}")


def _relative_header(project, path, name, product):
    """A missing quoted include can fall through to -I<owner>/../<other>."""
    base = project / path.relative_to(project).parts[0]
    header = (path.parent / name).resolve()
    if not header.is_relative_to(base.resolve()):
        return False
    if header.is_file():
        return True
    # A local tree may itself be mounted next to a provider at assembly time.
    roots = [path.parent]
    mounts = product.get("mounts", ())
    for mount in mounts:
        if mount["asset"].startswith("local:"):
            origin = base / mount["asset"][6:]
            if path.is_relative_to(origin):
                roots.extend(base / dest / path.parent.relative_to(origin) for dest in mount["into"])
    return any((root / name).resolve().is_relative_to((base / dest).resolve())
               for root in roots for mount in mounts for dest in mount["into"])


def _check_private_paths(path):
    source = path.read_text(encoding="utf-8")
    if re.search(r"""(?:^|[/'"\s])(?:sdk/|providers/|shmem/ccsrc/|hmc_sdk/|_build/)""", source):
        raise ValueError(f"Private SDK path in component: {path}")


def _check_paths(owner, component, product, targets, communication, deployment):
    """Use program ownership for translation units and component scope for shared inputs."""
    scopes = {}
    for program in component.programs:
        for key in program.host_sources + program.device_sources:
            scopes.setdefault(key, set()).update(program.targets)
    for key in component.sources.host + component.sources.device:
        scopes[key] = targets
    for key, _ in component.file_hashes:
        path = owner / key
        active = targets.intersection(scopes.get(key, targets))
        if not active:
            continue
        if path.suffix in {".cmake", ".sh", ".toml"} or (key in deployment and path.suffix == ".py"):
            _check_private_paths(path)
        native = path.suffix in {".c", ".cc", ".cpp", ".cxx", ".asc", ".h", ".hpp", ".inc", ".inl", ".tpp", ".cuh"}
        if native or (key not in deployment and key.startswith(("ops/", "torch/csrc/"))):
            _check_includes(owner, path, active <= communication, product)


def _check_includes(project, path, communication, product):
    """Enforce native ownership independently of Python package selection."""
    source = path.read_text(encoding="utf-8").replace("\\\n", "")
    for name in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)', source, re.M):
        if Path(name).is_absolute() or (".." in Path(name).parts and
                                       not _relative_header(project, path, name, product)):
            raise ValueError(f"Include escapes component in {path}: {name}")
        name = Path(name).as_posix()
        if not communication and (name == "shmem.h" or name.startswith(
                ("shmem/", "hmc_sdk/comm/", "data_plane/", "aclshmem"))):
            raise ValueError(f"Undeclared shmem include in {path}: {name}")
        if name.startswith("hmc_sdk/") and name in _api()["headers"]:
            if name.startswith("hmc_sdk/torch/") and not path.is_relative_to(project / "torch/csrc"):
                raise ValueError(f"Torch header outside the Torch binding in {path}: {name}")
            continue
        if _PRIVATE.search(name) or name.startswith(("runtime/", "data_plane/", "shmem/data_plane/",
                                                     "shmem/cann/", "csrc/cached_op_api.h")):
            raise ValueError(f"Private SDK include in {path}: {name}")

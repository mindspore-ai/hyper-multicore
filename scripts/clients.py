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
"""Cross-check executable use of the SDK by tools, applications, examples and documentation."""

import ast
from pathlib import Path
import re
import textwrap


_FENCES = re.compile(r"^```(python|py|bash|shell|sh|console|cmake|cpp|diff|c\+\+|yaml|yml)\s*\n(.*?)^```", re.M | re.S)
_JOIN = re.compile(r"""['"]\s*(?:/|\+|,)\s*['"]""")
_PRIVATE_PATH = re.compile(
    r"\bsdk[/\.](?:_[\w]+|runtime|src|include|primitives|cmake|tools|third_party|plan)(?:[/.\s'\"\\]|$)"
    r"|\b(?:hyper_multicore|hmc_sdk)(?:\.\w+)*\._(?!_)[a-zA-Z]"
    r"|(?P<resource>(?:\.|[\"'])(?:_resource_group|_resource_member_token|_execution_binding)\b)")
_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](hmc_sdk/[^>"]+)', re.M)
_PRODUCT = re.compile(r"\bsdk/product\.py[\w\s'\"\)\(]*?\[\s*['\"](\w+)['\"]\s*\]")
_COMMAND = re.compile(r"\bsdk/product\.py[\"']?\s+([\w-]+)")


def _chunks(path, source):
    """Separate executable instructions from source links, license notices and package inventories."""
    if path.name == "MANIFEST.in":
        return
    if path.suffix == ".md":
        yield from _FENCES.findall(source)
    elif path.suffix in {".py", ".pyi"}:
        yield "python", source
    elif path.suffix == ".patch":
        yield "patch", "\n".join(line[1:] for line in source.splitlines() if line.startswith("+"))
    elif path.suffix in {".sh", ".bash", ".yaml", ".yml", ".cmake", ".toml", ".asc", ".h", ".hpp",
                        ".c", ".cc", ".cpp", ".inc", ".in", ".cuh", ".inl", ".tpp"} or path.name in {
                            "CMakeLists.txt", "Makefile", "Dockerfile"} or source.startswith("#!"):
        yield path.suffix, source


def _surface(api):
    """Use the SDK inventories and the product's generated type snapshots as separate sources."""
    modules = {"sdk.product": api["product"]["sdk.product"], **api["application"], **api["development"]}
    public = {"hyper_multicore", "hyper_multicore.experimental", "hyper_multicore.__all__", "hyper_multicore.__file__"}
    for mapping in (modules, *api["runtime"].values()):
        for module, names in mapping.items():
            # A dotted import also binds the intermediate package namespaces.
            parts = module.split(".")
            public.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
            public.update(f"{module}.{name}" for name in names)
    package = Path(__file__).resolve().parents[1] / "src/hyper_multicore"
    for stub in package.rglob("__init__.pyi"):
        prefix = ".".join(stub.parent.relative_to(package.parent).parts)
        for node in ast.parse(stub.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom):
                public.update(f"{prefix}.{alias.asname or alias.name}" for alias in node.names)
    return public


def _imports(tree):
    """Yield the local name, its binding and the complete module that must be checked."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # import a.b binds a, whereas import a.b as c binds c to a.b.
                root = alias.name.partition(".")[0]
                yield alias.asname or root, alias.name if alias.asname else root, alias.name
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = f"{node.module or 'hyper_multicore'}.{alias.name}"
                yield alias.asname or alias.name, name, name


def _origin(node, aliases):
    """Identify API module handles, including product entry points opened as a script."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id, "")
    if isinstance(node, ast.Attribute):
        parent = _origin(node.value, aliases)
        if parent == "@sdk.product" and node.attr == "get":
            # The method belongs to run_path's dictionary. Check the key at the call.
            return ""
        return f"{parent}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return f"{_origin(node.value, aliases)}.{getattr(node.slice, 'value', '')}"
    if not isinstance(node, ast.Call) or not node.args:
        return ""
    return _call_origin(node, aliases)


def _call_origin(node, aliases):
    """Account for module loaders, dictionary lookups and reflected attributes."""
    name = getattr(node.func, "id", getattr(node.func, "attr", ""))
    if name in {"run_path", "spec_from_file_location"} and "sdk/product.py" in _JOIN.sub("/", ast.unparse(node)):
        return "@sdk.product" if name == "run_path" else "sdk.product"
    if name in {"import_module", "__import__", "find_spec"}:
        value = getattr(node.args[0], "value", "")
        return value if isinstance(value, str) else ""
    if name in {"getattr", "hasattr"} and len(node.args) > 1:
        return f"{_origin(node.args[0], aliases)}.{getattr(node.args[1], 'value', '')}"
    if name == "get" and isinstance(node.func, ast.Attribute):
        return f"{_origin(node.func.value, aliases)}.{getattr(node.args[0], 'value', '')}"
    return ""


def _private(name, public):
    """Check paths to SDK operations, leaving component-owned code to its own compiler."""
    name = name.removeprefix("@")
    if not name.startswith(("sdk.", "hyper_multicore.", "hmc_sdk.")):
        return False
    if name in public:
        return False
    # Imported public types expose their documented methods and enum values.
    parent, _, attr = name.rpartition(".")
    if parent in public and parent.split(".")[-1][:1].isupper():
        return attr.startswith("_") and attr != "__name__"
    if name.startswith("hyper_multicore.modules."):
        owner = name.split(".")[2]
        return not (Path(__file__).resolve().parents[1] / "operators" / owner / "component.toml").is_file()
    return True


def _check_python(source, public):
    """Check direct imports, aliases, helper lookups and reflection without executing examples."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        # Incomplete examples can still contain complete import statements.
        lines = re.findall(r"^\s*((?:from|import) (?:hyper_multicore|hmc_sdk|sdk)\b[^\n;()]+)$", source, re.M)
        if not lines:
            return
        tree = ast.parse("\n".join(lines))
    imports = list(_imports(tree))
    aliases = {local: binding for local, binding, _ in imports}
    for _, _, name in imports:
        if _private(name, public):
            yield name
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = _origin(node.value, aliases)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)):
            name = _origin(node, aliases)
            if _private(name, public):
                yield name


def _examples(kind, text):
    """Extract executable Python even when the surrounding file is a workflow or shell program."""
    if kind in {"python", "py"}:
        yield text
        return
    if kind == "diff":
        yield "\n".join(line[1:] for line in text.splitlines() if line.startswith("+") and not line.startswith("+++"))
    for match in re.finditer(r"""\s-c\s+(['"])(.*?)\1""", text):
        yield match.group(2)
    for match in re.finditer(r"""<<-?\s*['"]?(\w+)['"]?\s*\n(.*?)^\s*\1\s*$""", text, re.S | re.M):
        yield match.group(2)
    for match in re.finditer(r"(?m)^\s*((?:from|import) (?:hyper_multicore|hmc_sdk|sdk)\b[^\n;()]+)$", text):
        yield match.group(1)


def _violations(kind, text, api, component):
    """Check embedded commands and SDK paths independently of language-specific analysis."""
    permissions = api["product"]
    public = permissions["sdk.product"]
    normalized = _JOIN.sub("/", text)
    for match in _PRIVATE_PATH.finditer(normalized):
        # Component-local Python files, including generated extensions, are checked
        # against the owner's actual deployment inventory by the compiler.
        if component and (match.group("resource") or match.group().startswith("hyper_multicore.")):
            continue
        yield match.group()
    for header in _INCLUDE.findall(text):
        if header not in api["headers"]:
            yield header
    for name in _PRODUCT.findall(normalized):
        if name not in public:
            yield name
    for action in _COMMAND.findall(normalized if kind not in {"py", "python"} else ""):
        if action not in permissions["commands"]:
            yield action
    if not component:
        for example in _examples(kind, text):
            yield from _check_python(example, api["client_surface"])


def check_client(path: Path, api: dict, failures: list[str], *, component: bool = False) -> int:
    """Visit each non-test consumer, including new top-level directories and hidden workflow files."""
    if "client_surface" not in api:
        api["client_surface"] = _surface(api)
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return 0
    source = data.decode("utf-8")
    component_python = component and path.suffix == ".py"
    for language, chunk in _chunks(path, source):
        for item in sorted(set(_violations(language, chunk, api, component_python))):
            failures.append(f"Private or unregistered SDK use: {path}: {item}")
    return 1

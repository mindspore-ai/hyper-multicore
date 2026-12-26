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
"""Verify actual native plans and target selection without CANN or a product checkout."""

import ast
import json
import os
import py_compile
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

from hmc_sdk.build import native
from hmc_sdk.build.native import initialize, stage


def _project(path, name):
    """Make an independent client with a separate build recipe."""
    initialize(path)
    for item in sorted(path.rglob("*"), key=lambda p: -len(p.parts)):
        if item.is_file():
            text = item.read_text().replace("vector_double", name).replace("SdkVectorDouble", "Sdk" + name.title())
            item.write_text(text.replace('namespace = "example"', f'namespace = "example.{name}"'))
        if "vector_double" in item.name:
            item.rename(item.with_name(item.name.replace("vector_double", name)))
    # Also exercise the split recipe format used by more complex components.
    manifest = path / "component.toml"
    common, rest = manifest.read_text().split("[native]\n")
    recipe, sources = rest.split("[sources]\n")
    manifest.write_text(common + "[sources]\n" + sources)
    (path / "product.toml").write_text(recipe)
    return path


def _resolve(work, projects, targets, providers=(), failure=None):
    """Resolve a staged native product in a clean interpreter."""
    root = work / "checkout"
    names = stage(projects, root)
    dest = work / "output"
    dest.mkdir()
    request = {"components": names, "targets": targets, "pins": {p: {"commit": "test"} for p in providers},
               "variants": [], "toolchain": "host-test"}
    run = subprocess.run([sys.executable, str(root / "sdk/plan.py"), str(dest), json.dumps(request)],
                         cwd=dest, env={**os.environ, "PYTHONPATH": str(root / "sdk/src")},
                         capture_output=True, text=True, check=False)
    if failure:
        assert run.returncode != 0 and failure in run.stderr, run.stderr
        assert not (dest / "plan.json").exists()
        return None
    assert run.returncode == 0, run.stderr
    return json.loads((dest / "plan.json").read_text())


def _cmake(work, soc):
    """Evaluate the actual kernel loop with the CANN commands stubbed out."""
    root = work / "checkout"
    path = work / "output/check.cmake"
    commands = [f'set(ASCEND_COMPUTE_UNIT "{soc}")', 'include("${CMAKE_CURRENT_LIST_DIR}/selected.cmake")']
    for name in ("npu_op_kernel_library", "npu_op_kernel_options", "npu_op_package_add"):
        commands.extend([f"function({name})", "endfunction()"])
    commands.extend(["function(npu_op_kernel_sources)", 'message("device=${ARGV2}")', "endfunction()",
                     f'include("{root}/sdk/cmake/vendor/op_kernel/CMakeLists.txt")',
                     'message("comm=${HP_WITH_COMM}")', 'message("excluded=${HP_EXCLUDED_TYPES}")'])
    path.write_text("\n".join(commands))
    return subprocess.run(["cmake", "-P", str(path)], capture_output=True, text=True, check=True).stderr.splitlines()


@pytest.mark.parametrize(("target", "soc"), [("arch22", "ascend910b"), ("arch35", "ascend950")])
def test_one_target_and_program_communication(tmp_path, target, soc):
    """No external file should control kernel inclusion or program-level communication."""
    project = _project(tmp_path / "single", "first")
    manifest = project / "component.toml"
    text = manifest.read_text().replace('["arch22", "arch35"]', f'["{target}"]')
    manifest.write_text(text.replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem", "gmm"]'))
    plan = _resolve(tmp_path, [project], [target], ["gmm", "shmem"])
    assert {item["name"] for item in plan["targets"][0]["providers"]} == {"gmm", "shmem"}
    assert "shmem/_runtime.py" in plan["components"][0]["runtime_files"]
    assert _cmake(tmp_path, soc) == ["device=SdkFirst", "comm=ON", "excluded="]


def test_asymmetric_program_closure(tmp_path):
    """Keep target-only entries out of unrelated device registries."""
    project = _project(tmp_path / "one", "first")
    manifest = project / "component.toml"
    text = manifest.read_text()
    extra = text[text.index("[[programs]]"):].replace('entry = "forward"', 'entry = "extra"\ntargets = ["arch22"]')
    extra = extra.replace("SdkFirst", "SdkExtra").replace('device_entry = "sdk_first"', 'device_entry = "sdk_extra"')
    manifest.write_text(text + "\n" + extra.replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]'))
    plan = _resolve(tmp_path, [project], ["arch22", "arch35"], ["shmem"])
    assert not plan["targets"][1]["providers"]
    assert sorted(_cmake(tmp_path, "ascend910b")) == ["comm=ON", "device=SdkExtra", "device=SdkFirst", "excluded="]
    assert _cmake(tmp_path, "ascend950") == ["device=SdkFirst", "comm=OFF", "excluded=SdkExtra"]
    script = tmp_path / "checkout/sdk/cmake/vendor/op_host/filter_ops_info.py"
    ini = tmp_path / "ops.ini"
    ini.write_text("[SdkFirst]\nkeep\n[SdkExtra]\nremove\n[SdkExtra2]\nkeep\n")
    runpy.run_path(str(script))["_filter_device_ops"](ini, ["SdkExtra"])
    assert ini.read_text() == "[SdkFirst]\nkeep\n[SdkExtra2]\nkeep\n"


def test_two_independent_extensions(tmp_path):
    """Allow separate namespaces to contribute to a single shared library."""
    projects = [_project(tmp_path / key, key) for key in ("first", "second")]
    for project in projects:
        extension = f"sdk_{project.name}/aux.cmake"
        (project / "native" / extension).write_text("# private extension\n")
        with (project / "product.toml").open("a") as stream:
            stream.write(f'\ntorch_extension = "ops/{extension}"\n')
    plan = _resolve(tmp_path, projects, ["arch35"])
    assert {c["namespace"] for c in plan["components"]} == {"example.first", "example.second"}
    cmake = (tmp_path / "output/selected.cmake").read_text()
    assert cmake.count("set(HP_TORCH_EXTENSION_") == 2


@pytest.mark.parametrize(("failure", "field", "value"), [
    ("duplicate wrapper symbol", "symbols", "helper"), ("duplicate schema", "schemas", "shared"),
    ("duplicate adapter key", "variant_keys", "bridge"), ("Conflicting runtime file", "runtime_files", "model.json"),
])
def test_ambiguous_ownership_fails_before_compilation(tmp_path, failure, field, value):
    """Reject conflicting symbols and files at planning time."""
    projects = [_project(tmp_path / key, key) for key in ("first", "second")]
    for project in projects:
        path = project / ("component.toml" if field == "runtime_files" else "product.toml")
        text = "\n".join(line for line in path.read_text().splitlines() if not line.startswith(field + " ="))
        path.write_text(f'{field} = ["{value}"]\n{text}\n')
        if field == "symbols":
            with (project / f"python/torch/{project.name}.py").open("a") as wrapper:
                wrapper.write(f"\nhelper = {project.name}\n")
        if field == "runtime_files":
            (project / "python/model.json").write_text("{}")
    _resolve(tmp_path, projects, ["arch35"], failure=failure)


def test_readonly_installed_sdk(tmp_path, monkeypatch):
    """Staging must not depend on write access to the SDK or retain a read-only project."""

    installation = tmp_path / "installed"
    project = _project(tmp_path / "template", "example")
    stage([project], installation)
    assets = installation / "sdk"
    initialize(assets / "templates/vector_double")
    (assets / "src/hmc_sdk").chmod(0o755)
    core = (assets / "src/hmc_sdk").rename(installation / "hmc_sdk")
    (assets / "src").rmdir()
    monkeypatch.setattr(native, "_roots", lambda: (core, assets))
    paths = [assets, *assets.rglob("*"), core, *core.rglob("*")]
    modes = {p: p.stat().st_mode for p in paths}
    try:
        for path in paths:
            path.chmod(modes[path] & ~0o222)
        client = tmp_path / "client"
        initialize(client, shmem=True)
        assert 'requires = ["shmem"]' in (client / "component.toml").read_text()
        assert all(path.stat().st_mode & 0o200 for path in client.rglob("*"))
        original = {path: path.stat().st_mode for path in (client, *client.rglob("*"))}
        for path, mode in original.items():
            path.chmod(mode & ~0o222)
        root = tmp_path / "fresh"
        try:
            stage([client], root)
            assert all(path.stat().st_mode == mode & ~0o222 for path, mode in original.items())
        finally:
            for path, mode in original.items():
                path.chmod(mode)
        assert (root / "sdk/src/hmc_sdk/__init__.py").is_file()
        assert all(path.stat().st_mode & 0o200 for path in root.rglob("*"))
        shutil.rmtree(root)
        assert all(path.stat().st_mode == modes[path] & ~0o222 for path in paths)
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def test_legacy_constants_cannot_redefine_runtime_ids(tmp_path):
    project = _project(tmp_path / "single", "first")
    manifest = project / "component.toml"
    manifest.write_text('runtime_files = ["_wire_first.inc"]\n' + manifest.read_text())
    with (project / "product.toml").open("a") as stream:
        stream.write('\n[extensions]\nwire = "_wire_first.inc"\n')
    (project / "python/_wire_first.inc").write_text("HMC_TASK(TASK_FIRST, 10)\n")
    _resolve(tmp_path, [project], ["arch35"], failure="conflicts with reserved id")


def test_peer_training_closure(tmp_path):
    """Host opcodes and the compiled worker must come from the same external project."""
    project = Path(__file__).parents[1] / "examples/peer_linear"
    plan = _resolve(tmp_path, [project], ["arch22", "arch35"], ["shmem"])
    component, = plan["components"]
    assert plan["host_entries"] == ["SdkPeerLinear"]
    assert all([p["name"] for p in target["providers"]] == ["shmem"] for target in plan["targets"])
    assert {"runtime.py", "shmem/runtime.py"} <= set(component["runtime_files"])
    assert component["sources"]["python"] == ["torch/peer_linear.py"]
    assert "ops/hmc_sdk/runtime/mm_tile.h" in dict(component["file_hashes"])
    root = tmp_path / "output/component"
    header = (tmp_path / "output/owners/peer_linear/ops/sdk_peer_linear/op_kernel/SdkPeerLinear_dispatch.h").read_text()
    index = (root / "runtime.py").read_text()
    for task in component["programs"][0]["tasks"]:
        assert f'case {task["local_id"]}u:' in header
        assert f'impl.{task["device_impl"]}(task)' in header
        assert repr(task["name"]) in index and "SdkPeerLinear" in index


@pytest.mark.parametrize("line", [
    "from .._loader import load_torch_npu",
    "from hyper_multicore.modules._precision import preserve_fp32_parameters",
    "from _build import build_controller",
    "from hyper_multicore.runtime import _OPTIONAL",
    "import hyper_multicore as h\nh.scheduler._core",
    "from hyper_multicore import runtime\ndef get_runtime(): return runtime\nget_runtime()._TASKS",
    "from hyper_multicore import runtime\ndef get_runtime(): return runtime\nf = get_runtime\ngetattr(f(), '_TASKS')",
    "import hyper_multicore as h\ndef first(): return h.runtime\ndef second(): return first()\nsecond()._TASKS",
    "from hyper_multicore import runtime\nget_runtime = lambda: runtime\nget_runtime()._TASKS",
    "from hyper_multicore import runtime\ndef read(engine=runtime): return engine\nread()._TASKS",
    "from hyper_multicore import runtime\ndef read(engine): return engine\nread(runtime)._TASKS",
    "from hyper_multicore import runtime\nclass X:\n    def read(self): return runtime\nX().read()._TASKS",
    "from hyper_multicore import runtime\nx = [runtime]\nx[0]._TASKS",
    "from hyper_multicore import runtime as engine\nengine._TASKS",
    "from hyper_multicore import runtime\nr = runtime\nx = r._TASKS",
    "import importlib\nname = 'hyper_multicore._loader'\nimportlib.import_module(name)",
    "from hyper_multicore.scheduler.config import TaskType",
    "from importlib import import_module as load\nload('hyper_multicore._loader')",
    "__import__('hyper_multicore.scheduler._core.abi')",
    "from hmc_sdk.core.writer import PlanWriter",
    "from hyper_multicore import shmem",
    "from hyper_multicore.tasks import typed_tiling",
    "from hyper_multicore.modules.unrelated import Private",
    "from sdk.product import check_sources",
    "import sys\nsys.modules['hyper_multicore.runtime']._TASKS",
    "import sys\nname='hyper_multicore.runtime'\nsys.modules.get(name)._TASKS",
    "from hyper_multicore.runtime import prepare_execution_plan as prep\nprep()._runtime",
    "from hyper_multicore.scheduler import allocate_runtime_config\nallocate_runtime_config(3).__dict__",
    "from hyper_multicore.scheduler import ComputeGraph\ndef f(g: 'ComputeGraph'):\n    return g._nodes_by_name",
    "from hyper_multicore.scheduler import ComputeGraph as G\nG()._nodes_by_name",
    "from hyper_multicore.scheduler import ComputeGraph\ngraph = ComputeGraph()\ngetattr(graph, '_nodes_by_name')",
    "from hyper_multicore.scheduler import TaskType\nTaskType.TASK_GATE_SOFTPLUS",
    "from hyper_multicore.scheduler import TaskType as T\nT['TASK_GATE_SOFTPLUS']",
    "from hyper_multicore.scheduler import OpType\nOpType.FOREIGN",
    "from hyper_multicore.scheduler import DynamicType\nDynamicType.DYNAMIC_FOREIGN",
])
def test_private_dependency_rejected(tmp_path, line):
    """Both private paths and valid but unrequested optional APIs must fail before compilation."""
    project = _project(tmp_path / "client", "first")
    source = project / "python/torch/first.py"
    source.write_text(line + "\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("suffix", [".h", ".tpp", ""])
def test_native_header_boundary(tmp_path, suffix):
    """Private runtime layout cannot be used by a native client."""
    project = _project(tmp_path / "client", "first")
    (project / f"native/sdk_first/probe{suffix}").write_text('#include "runtime/core/mm_tile.h"\n')
    _resolve(tmp_path, [project], ["arch35"], failure="Private SDK include")


def test_declaration_has_no_implicit_sdk_path(tmp_path):
    """A declaration cannot claim a private SDK source or another component's files."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace("python = [", 'python = ["_loader.py", '))
    _resolve(tmp_path, [project], ["arch35"], failure="Unknown local component input")


def test_selected_task_index_and_diagnostics(tmp_path):
    """Two components can use the same opcode without sharing their labels or targets."""
    projects = []
    for name in ("First", "Second"):
        project = tmp_path / name
        shutil.copytree(Path(__file__).parents[1] / "examples/peer_linear", project)
        manifest = project / "component.toml"
        content = manifest.read_text().replace("SdkPeerLinear", "Sdk" + name)
        content = content.replace("Projection", name + "Projection").replace("peer_linear", name.lower())
        manifest.write_text(content)
        for binding in ("python/torch/peer_linear.py", "torch/csrc/peer_linear.cpp"):
            source = project / binding
            renamed = source.read_text().replace("peer_linear", name.lower()).replace("SdkPeerLinear", "Sdk" + name)
            source.write_text(renamed.replace("Projection", name + "Projection"))
        for path in sorted(project.rglob("*"), key=lambda item: -len(item.parts)):
            if "peer_linear" in path.name:
                path.rename(path.with_name(path.name.replace("peer_linear", name.lower())))
        projects.append(project)
    _resolve(tmp_path, projects, ["arch35"], ["shmem"])
    root = tmp_path / "output/component"
    tree = ast.parse((root / "runtime.py").read_text())
    index = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "_TASKS")
    for name in ("First", "Second"):
        targets, tasks = index["Sdk" + name]
        assert targets == ("arch35",)
        assert tasks[name + "Projection"] == (1, 1, "worker")
        assert len(tasks) == 3


def test_unknown_hook_version_rejected_before_execution(tmp_path):
    """A build contract mismatch is diagnosed during planning."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as stream:
        stream.write('\nbuild_hook = "hook.py"\nbuild_api = "99"\n')
    (project / "hook.py").write_text('raise AssertionError("unexpected execution")\n')
    _resolve(tmp_path, [project], ["arch35"], failure="Unsupported build_api")


def test_unregistered_extension_is_inert(tmp_path):
    """A file name alone cannot add a task or a validator."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text('runtime_files = ["_wire_first.inc"]\n' + manifest.read_text())
    (project / "python/_wire_first.inc").write_text("HMC_TASK(TASK_FIRST, 10)\n")
    _resolve(tmp_path, [project], ["arch35"])
    root = tmp_path / "output/component"
    assert not list(root.rglob("component*_ids.inc"))
    assert "_wire_first.inc" not in (root / "_wire.py").read_text()


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("header", ["shmem/data_plane/rma.h", "hmc_sdk/comm/data_plane/rma.h",
                                    "hmc_sdk/comm/cann/buffer_limits.h", "shmem.h"])
def test_native_communication_requires_own_declaration(tmp_path, header, combined):
    """A sibling selecting SHMEM must never supply implicit includes."""
    project = _project(tmp_path / "local", "first")
    (project / "native/sdk_first/query.hpp").write_text(f'#include <{header}>\n')
    inputs = [project]
    if combined:
        inputs.append(Path(__file__).parents[1] / "examples/peer_linear")
    _resolve(tmp_path, inputs, ["arch35"], ["shmem"] if combined else [], failure="Undeclared shmem include")


def test_module_state_is_not_a_component_api(tmp_path):
    """The module capability exposes the public binding contract only."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.runtime import MulticoreModule\n"
        "class Client(MulticoreModule):\n"
        "    def setup(self):\n"
        "        return self._resource_group.resources\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Private SDK resource access")


def test_device_inputs_match_standalone_view(tmp_path):
    """Compile one public client against both SDK and assembled headers, and probe missing dependencies."""
    project = _project(tmp_path / "client", "first")
    peer = Path(__file__).parents[1] / "examples/peer_linear"
    _resolve(tmp_path, [project, peer], ["arch35"], ["shmem"])
    staged = tmp_path / "checkout/sdk"
    code = """from pathlib import Path
from _hyper_multicore_bootstrap import load_module
load_module('assemble_multicore_source').assemble(Path('output'), Path('assembly'), 'arch35', Path('cache'))
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True,
                   env={**os.environ, "PYTHONPATH": str(staged / "_build")})
    units = tmp_path / "assembly/source/units"
    local = units / "first"
    remote = units / "peer_linear"
    assert not (local / "sdk_peer_linear").exists()
    assert not (remote / "sdk_first").exists()
    assert not (local / "shmem").exists()
    assert not (local / "hmc_sdk/comm").exists()
    assert not (remote / "shmem").exists()
    header = Path("hmc_sdk/comm/data_plane/rma.h")
    assert (remote / header).read_bytes() == (staged / "include" / header).read_bytes()
    for index, root in enumerate((local, staged / "include")):
        program = tmp_path / f"client-{index}"
        subprocess.run(["c++", "-std=c++17", "-I", str(root), str(Path(__file__).with_name("runtime_bounds.cpp")),
                        "-o", str(program)], check=True)
        subprocess.run([str(program)], check=True)


@pytest.mark.parametrize("communication", [False, True])
def test_module_runtime_exports_match_selected_capabilities(tmp_path, communication):
    """A module-only client must not acquire communication symbols from copied helpers."""
    client = _project(tmp_path / "local", "first")
    with (client / "product.toml").open("a") as stream:
        stream.write('\ncapabilities = ["module"]\n')
    projects = [client]
    if communication:
        projects.append(Path(__file__).parents[1] / "examples/peer_linear")
    _resolve(tmp_path, projects, ["arch35"], ["shmem"] if communication else [])
    root = tmp_path / "output/component"
    api = json.loads((tmp_path / "checkout/sdk/docs/api.json").read_text())["runtime"]
    capabilities = ["base", "module"] + (["shmem"] if communication else [])
    expected = sorted({name for key in capabilities for name in api[key].get("hyper_multicore.runtime", [])})
    assert (root / "_device.py").exists() == communication
    package = tmp_path / "installed/hyper_multicore"
    package.parent.mkdir()
    shutil.copytree(root, package)
    subprocess.run([sys.executable, "-c", (
        "from hyper_multicore import runtime; "
        f"assert sorted(runtime.__all__) == {expected!r}; "
        f"assert hasattr(runtime, 'device_ub_bytes') == {communication!r}"
    )], env={**os.environ, "PYTHONPATH": str(package.parent)}, cwd=tmp_path, check=True)


def test_unselected_client_does_not_invalidate_plan(tmp_path):
    """Source provenance can change without changing the selected compilation inputs."""
    project = _project(tmp_path / "local", "first")
    other = _project(tmp_path / "other", "second")
    before = _resolve(tmp_path / "one", [project], ["arch35"])
    checkout = tmp_path / "one/checkout"
    shutil.copytree(other, checkout / "operators/second")
    dest = tmp_path / "second-plan"
    dest.mkdir()
    request = {"components": ["first"], "targets": ["arch35"], "pins": {}, "variants": [], "toolchain": "host-test"}
    subprocess.run([sys.executable, str(checkout / "sdk/plan.py"), str(dest), json.dumps(request)],
                   env={**os.environ, "PYTHONPATH": str(checkout / "sdk/src")}, check=True)
    after = json.loads((dest / "plan.json").read_text())
    assert before["fingerprint"] == after["fingerprint"]


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
def test_private_compilation_inputs(tmp_path, order):
    """The public compile roots never supply a sibling's private files or CMake extension."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    projects = list(clients.values())
    if "second" in clients:
        other = clients["second"] / "native/sdk_second"
        (other / "private.cmake").write_text("# owned by second\n")
        (other / "op_host/only_b.h").write_text("#define PRIVATE_VALUE 42\n")
    work = tmp_path / "plan"
    _resolve(work, projects, ["arch35"])
    code = """from pathlib import Path
from _hyper_multicore_bootstrap import load_module
load_module('assemble_multicore_source').assemble(Path('output'), Path('assembly'), 'arch35', Path('cache'))
"""
    subprocess.run([sys.executable, "-c", code], cwd=work, check=True,
                   env={**os.environ, "PYTHONPATH": str(work / "checkout/sdk/_build")})
    for name in order:
        host = work / "assembly/source/units" / name
        torch = work / "output/owners" / name / "ops"
        for include in (host, torch):
            result = subprocess.run(["c++", "-x", "c++", "-fsyntax-only", "-I", str(include), "-"],
                                    input='#include "sdk_second/op_host/only_b.h"\nstatic_assert(PRIVATE_VALUE == 42);',
                                    text=True, capture_output=True, check=False)
            assert (result.returncode == 0) == (name == "second"), result.stderr
    with (clients["first"] / "product.toml").open("a") as stream:
        stream.write('torch_extension = "ops/sdk_second/private.cmake"\n')
    _resolve(tmp_path / "bad", projects, ["arch35"], failure="Invalid Torch extension")


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
@pytest.mark.parametrize("statement", ["from .private_helper import origin", "from . import private_helper"])
def test_missing_local_python_file(tmp_path, order, statement):
    """An unlisted Python dependency cannot silently resolve to a packaged sibling."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    for name, project in clients.items():
        (project / "python/torch/private_helper.py").write_text(f'origin = "{name}"\n')
        if name == "second":
            manifest = project / "component.toml"
            manifest.write_text(manifest.read_text().replace('python = [', 'python = ["torch/private_helper.py", '))
    (clients["first"] / "python/torch/first.py").write_text(statement + "\n")
    _resolve(tmp_path / "plan", list(clients.values()), ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("name", ["runtime", "modules", "torch", "scheduler", "shmem", "diagnostics", "tasks"])
def test_reserved_modules_are_not_callable_exports(tmp_path, name):
    """Lazy imports must not change the meaning of a public name."""
    project = _project(tmp_path / "client", "first")
    path = project / "component.toml"
    path.write_text(path.read_text().replace('public_name="first"', f'public_name="{name}"'))
    _resolve(tmp_path, [project], ["arch35"], failure="Duplicate public export")


@pytest.mark.parametrize("field", ["export", "wrapper", "adapter_check"])
def test_binding_ownership(tmp_path, field):
    """Entry points must be shipped by the declaring component."""
    first, second = [_project(tmp_path / key, key) for key in ("first", "second")]
    manifest = first / "component.toml"
    recipe = first / "product.toml"
    if field == "export":
        manifest.write_text(manifest.read_text().replace('module="torch.first"', 'module="torch.second"'))
    elif field == "wrapper":
        recipe.write_text(recipe.read_text().replace('wrapper = "first"', 'wrapper = "second"'))
    else:
        recipe.write_text(recipe.read_text() + 'adapter_check = "torch/second.py"\n')
    _resolve(tmp_path, [first, second], ["arch35"],
             failure="Invalid adapter_check" if field == "adapter_check" else "Undeclared Python entry")


def test_program_cannot_borrow_communication(tmp_path):
    """A sibling's provider cannot satisfy a known protocol, and custom protocols stay extensible."""
    project = _project(tmp_path / "client", "first")
    path = project / "component.toml"
    original = path.read_text()
    path.write_text(original.replace('protocol = "local"', 'protocol = "shmem"'))
    peer = Path(__file__).parents[1] / "examples/peer_linear"
    for index, projects in enumerate(([project], [peer, project], [project, peer])):
        _resolve(tmp_path / str(index), projects, ["arch35"], ["shmem"], failure="requires provider shmem")
    path.write_text(original.replace('protocol = "local"', 'protocol = "external"'))
    plan = _resolve(tmp_path / "other", [project], ["arch22", "arch35"])
    assert not any(target["providers"] for target in plan["targets"])


@pytest.mark.parametrize("setting", [
    "set(CROSS_OWNER true CACHE BOOL temporary)", "add_compile_definitions(OTHER=1)",
    "include_directories(private)", "add_compile_options(-Werror)",
])
def test_reject_directory_wide_torch_settings(tmp_path, setting):
    """Changing the entire directory would also reconfigure other owners' compile commands."""
    rules = Path(__file__).parents[1] / "cmake/torch_compat.cmake"
    (tmp_path / "extension.cmake").write_text(setting + "\n")
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.18)
project(extension_check NONE)
include("{rules.as_posix()}")
set(HP_TORCH_TARGET hp_torch_first)
hp_apply_torch_extension(first "${{CMAKE_CURRENT_SOURCE_DIR}}/extension.cmake")
""")
    run = subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build")],
                         check=False, text=True, capture_output=True)
    message = "the shared CMake cache" if "CACHE" in setting else "directory-wide"
    assert run.returncode != 0 and f"first changed {message}" in run.stderr, run.stderr


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
def test_missing_relative_header_cannot_fall_through_to_sibling(tmp_path, order):
    """The compiler retries missing quoted includes with each -I prefix, including parent paths."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    source = next((clients["first"] / "native/sdk_first/op_host").glob("*_tiling.cpp"))
    with source.open("a") as stream:
        stream.write('#include "../second/sdk_second/op_host/only_b.h"\n')
    if "second" in clients:
        (clients["second"] / "native/sdk_second/op_host/only_b.h").touch()
    _resolve(tmp_path / "bad", list(clients.values()), ["arch35"], failure="Include escapes component")


@pytest.mark.parametrize("name", ["torch", "modules", "tasks", "scheduler", "shmem", "diagnostics"])
def test_python_file_cannot_shadow_runtime_package(tmp_path, name):
    """Reject root-level module files even when their matching optional package is absent."""
    project = _project(tmp_path / "first", "first")
    manifest = project / "component.toml"
    (project / f"python/{name}.py").touch()
    manifest.write_text(manifest.read_text().replace('python = [', f'python = ["{name}.py", '))
    _resolve(tmp_path, [project], ["arch35"], failure="Reserved runtime path")


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
@pytest.mark.parametrize("access", [
    'import importlib as lib\nload = lib.import_module\nfetch = load\n'
    'def first(): return fetch("hyper_multicore.runtime").MulticoreModule',
    'def first(): return __import__("hyper_multicore.runtime").runtime.MulticoreModule',
    'def first(): return __import__("hyper_multicore.runtime", fromlist=["x"]).MulticoreModule',
    'from importlib import import_module\nrt = import_module("hyper_multicore.runtime")\nother = rt\n'
    'def first(): return other.MulticoreModule',
    'from importlib import import_module as load\n'
    'def first(): return load("hyper_multicore.runtime").MulticoreModule',
    'import importlib as lib\nNAME = "hyper_multicore.runtime"\n'
    'def first(): return getattr(lib.import_module(NAME), "MulticoreModule")',
])
def test_dynamic_capability_ownership(tmp_path, order, access):
    """A sibling cannot satisfy dynamic accesses any more than ordinary imports."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    for project in clients.values():
        if project != clients["first"]:
            with (project / "product.toml").open("a") as recipe:
                recipe.write('capabilities = ["module"]\n')
    (clients["first"] / "python/torch/first.py").write_text(access + "\n")
    _resolve(tmp_path / "bad", list(clients.values()), ["arch35"], failure="Undeclared or private dependency")
    with (clients["first"] / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    _resolve(tmp_path / "good", list(clients.values()), ["arch35"])


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
@pytest.mark.parametrize("module", ["torch/ops", "modules/module", "_loader", "torch/_registration"])
def test_package_cannot_shadow_sdk_file(tmp_path, order, module):
    """Python prefers packages to sibling file modules with the same dotted name."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    first = clients["first"]
    package = first / "python" / module
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('origin = "first"\n')
    manifest = first / "component.toml"
    manifest.write_text(manifest.read_text().replace('python = [', f'python = ["{module}/__init__.py", '))
    _resolve(tmp_path / "plan", list(clients.values()), ["arch22"], failure="Reserved runtime path")


def test_only_deployed_modules_supply_exports(tmp_path):
    """Unused files cannot block the component or provide a missing export."""
    project = _project(tmp_path / "client", "first")
    (project / "python/unused.py").write_text('from . import unknown\npath = "sdk/_build/internal"\n')
    _resolve(tmp_path / "clean", [project], ["arch35"])
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('symbol="first"', 'symbol="missing"'))
    _resolve(tmp_path / "bad", [project], ["arch35"], failure="Missing Python symbol")


@pytest.mark.parametrize("entry", ["wrapper", "adapter"])
def test_missing_binding_symbol(tmp_path, entry):
    """A nested function or a bare annotation cannot satisfy generated imports."""
    project = _project(tmp_path / "first", "first")
    recipe = project / "product.toml"
    if entry == "wrapper":
        recipe.write_text(recipe.read_text().replace('symbols = ["first"]', 'symbols = ["missing"]'))
    else:
        with recipe.open("a") as stream:
            stream.write('adapter_check = "torch/first.py"\n')
    (project / "python/torch/first.py").write_text("check_adapter: object\ndef first():\n    def missing(): pass\n")
    _resolve(tmp_path / "bad", [project], ["arch35"], failure="Missing Python symbol")


def test_selected_python_resource_is_checked(tmp_path):
    """An explicit runtime file is deployed even if it is outside sources.python."""
    project = _project(tmp_path / "first", "first")
    manifest = project / "component.toml"
    manifest.write_text('runtime_files = ["other.py"]\n' + manifest.read_text())
    (project / "python/other.py").write_text("from hyper_multicore import shmem\n")
    _resolve(tmp_path / "bad", [project], ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
def test_local_import_graph_preserves_ownership(tmp_path, order):
    """Follow re-exported handles and importer functions through the selected local package."""
    clients = {name: _project(tmp_path / name, name) for name in order}
    if "second" in clients:
        with (clients["second"] / "product.toml").open("a") as recipe:
            recipe.write('capabilities = ["module"]\n')
    first = clients["first"]
    manifest = first / "component.toml"
    manifest.write_text(manifest.read_text().replace('python = [', 'python = ["torch/helper.py", '))
    folder = first / "python/torch"
    (folder / "helper.py").write_text(
        "from hyper_multicore import runtime as rt\nfrom importlib import import_module\n"
        "def get_runtime(): return rt\n")
    for index, access in enumerate(("rt", 'import_module("hyper_multicore.runtime")', "get_runtime()")):
        (folder / "first.py").write_text(
            f"from .helper import rt, import_module, get_runtime\ndef first(): return {access}.RuntimeOwner")
        _resolve(tmp_path / str(index), list(clients.values()), ["arch22", "arch35"],
                 failure="Undeclared or private dependency")
    with (first / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    _resolve(tmp_path / "valid", list(clients.values()), ["arch22", "arch35"])


@pytest.mark.parametrize("key", ["torch/ops/__init__.pyc", "_loader.so", "torch/ops.abi3.so"])
def test_runtime_data_cannot_supply_executable_modules(tmp_path, key):
    """Python can resolve an extension or bytecode package before the SDK file."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(f'runtime_files = ["{key}"]\n' + manifest.read_text())
    path = project / "python" / key
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pyc":
        py_compile.compile(str(project / "python/torch/first.py"), cfile=str(path), doraise=True)
    else:
        path.touch()
    _resolve(tmp_path, [project], ["arch35"], failure="Executable runtime resource")


@pytest.mark.parametrize("combined", [False, True])
def test_snapshot_is_the_checked_and_deployed_source(tmp_path, combined):
    """Logical prefixes must not redirect runtime resources to the native source tree."""
    first = _project(tmp_path / "first", "first")
    projects = [first]
    if combined:
        projects.append(_project(tmp_path / "second", "second"))
        with (projects[1] / "product.toml").open("a") as stream:
            stream.write('capabilities = ["module"]\n')
    manifest = first / "component.toml"
    keys = ["ops/help.json", "torch/csrc/plugin.py"]
    manifest.write_text(f'runtime_files = {json.dumps(keys)}\n' + manifest.read_text())
    for key, body in zip(keys, ('{"version":1}', 'def foo(): return "checked"')):
        path = first / "python" / key
        path.parent.mkdir(parents=True)
        path.write_text(body)
    (first / keys[1]).write_text("from hyper_multicore.runtime import MulticoreModule")
    (first / "python/torch/first.py").write_text("from .csrc.plugin import foo\ndef first(): return foo()")
    _resolve(tmp_path, projects, ["arch22", "arch35"])
    code = """from pathlib import Path
import json
from _build.selected import stage_python
stage_python(json.loads(Path('output/plan.json').read_text()), Path('output'), Path('hyper_multicore'))
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True,
                   env={**os.environ, "PYTHONPATH": str(tmp_path / "checkout/sdk")})
    for key in keys:
        assert (tmp_path / "hyper_multicore" / key).read_bytes() == (first / "python" / key).read_bytes()
    # The offline SDK test environment can lack the framework needed by the facade.
    code = """import importlib.util, runpy
assert runpy.run_path('hyper_multicore/torch/csrc/plugin.py')['foo']() == 'checked'
if importlib.util.find_spec("torch"):
    import hyper_multicore as h
    assert h.first() == 'checked'
"""
    subprocess.run([sys.executable, "-c", code],
                   cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True)
    (first / "python" / keys[1]).write_text("from hyper_multicore.runtime import MulticoreModule")
    _resolve(tmp_path / "invalid", projects, ["arch35"], failure="Undeclared or private dependency")


def test_target_scoped_device_sources(tmp_path):
    """An inactive translation unit cannot acquire or block another target's dependencies."""
    project = _project(tmp_path / "one", "first")
    manifest = project / "component.toml"
    text = manifest.read_text()
    extra = text[text.index("[[programs]]"):].replace('entry = "forward"', 'entry = "other"\ntargets = ["arch35"]')
    extra = extra.replace("SdkFirst", "SdkOther").replace('device_entry = "sdk_first"', 'device_entry = "sdk_other"')
    source = "ops/sdk_other/op_kernel/sdk_other.cpp"
    extra = extra.replace("ops/sdk_first/op_kernel/sdk_first.cpp", source)
    extra = extra.replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]')
    manifest.write_text(text + "\n" + extra)
    path = project / "native" / Path(source).relative_to("ops")
    path.parent.mkdir(parents=True)
    path.write_text('#include "shmem.h"\n')
    (project / "native/unused.cpp").write_text('#include "shmem.h"\n')
    for selection in (["arch22"], ["arch35"], ["arch22", "arch35"]):
        pins = ["shmem"] if "arch35" in selection else []
        plan = _resolve(tmp_path / "-".join(selection), [project], selection, pins)
        for target in plan["targets"]:
            assert bool(target["providers"]) == (target["target"] == "arch35")
    (project / "native/sdk_first/op_kernel/sdk_first.cpp").write_text('#include "shmem.h"\n')
    _resolve(tmp_path / "invalid", [project], ["arch22", "arch35"], ["shmem"], failure="Undeclared shmem include")


@pytest.mark.parametrize("targets", [["arch22"], ["arch35"], ["arch22", "arch35"]])
def test_vendor_header_namespace(tmp_path, targets):
    """Check the actual flat installation name independently of the source directory."""
    projects = []
    for name in ("first", "second"):
        project = _project(tmp_path / name, name)
        projects.append(project)
        manifest = project / "component.toml"
        basename = f"aclnn_sdk_{name}"
        manifest.write_text(manifest.read_text().replace(basename, "aclnn_shared"))
        for path in project.rglob(f"{basename}.*"):
            path.rename(path.with_name("aclnn_shared" + path.suffix))
        _resolve(tmp_path / ("solo-" + name), [project], targets)
    for index, order in enumerate((projects, projects[::-1])):
        _resolve(tmp_path / str(index), order, targets, failure="Conflicting ACLNN header aclnn_shared.h")


@pytest.mark.parametrize("field, failure", [
    ("empty", "Missing wrapper symbols"), ("builtin", "Duplicate public export"),
])
def test_generated_module_contract(tmp_path, field, failure):
    """An accepted declaration must be representable in the generated Python modules."""
    project = _project(tmp_path / "first", "first")
    if field == "empty":
        recipe = project / "product.toml"
        recipe.write_text(recipe.read_text().replace('symbols = ["first"]', 'symbols = []'))
    else:
        manifest = project / "component.toml"
        manifest.write_text(manifest.read_text().replace('public_name="first"', 'public_name="__path__"'))
    _resolve(tmp_path, [project], ["arch35"], failure=failure)


def test_wrapper_uses_final_module_bindings(tmp_path):
    """A deleted name must be rebound before it can be exported."""
    project = _project(tmp_path / "client", "first")
    wrapper = project / "python/torch/first.py"
    wrapper.write_text("def first(): return 1\ndel first\n")
    _resolve(tmp_path / "bad", [project], ["arch35"], failure="Missing Python symbol")
    with wrapper.open("a") as source:
        source.write("def first(): return 2\n")
    _resolve(tmp_path / "good", [project], ["arch35"])


def test_native_and_deployed_files_cannot_share_a_snapshot_slot(tmp_path):
    """Overlapping ownership is rejected even if the two inputs have identical bytes."""
    project = _project(tmp_path / "client", "first")
    key = "torch/csrc/first.cpp"
    manifest = project / "component.toml"
    manifest.write_text(f'runtime_files = ["{key}"]\n' + manifest.read_text())
    path = project / "python" / key
    path.parent.mkdir(parents=True)
    shutil.copyfile(project / key, path)
    _resolve(tmp_path, [project], ["arch35"], failure="Overlapping native and deployment inputs")


@pytest.mark.parametrize("scope", ["experimental", "private"])
def test_external_product_export_scope(tmp_path, scope):
    """Only declared API scopes are accepted, independent of the product catalog."""
    project = _project(tmp_path / "client", "first")
    path = project / "component.toml"
    path.write_text(path.read_text().replace('public_name="first"', f'public_name="first", scope="{scope}"'))
    if scope == "private":
        _resolve(tmp_path, [project], ["arch35"], failure="Unknown export scope")
        return
    _resolve(tmp_path, [project], ["arch35"])
    output = tmp_path / "output/component"
    assert "first" not in (output / "__init__.pyi").read_text()
    assert "first" in (output / "experimental/__init__.pyi").read_text()
    assert (output / "diagnostics/profiler/__init__.py").is_file()


@pytest.mark.parametrize("expression", ["collective.dist", "getattr(collective, 'dist')",
                                         "getattr(collective, dynamic)", "get().dist"])
def test_collective_members_checked_after_import(tmp_path, expression):
    """Declaring SHMEM does not export the collective module's framework imports."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('requires = []', 'requires = ["shmem"]'))
    assert 'requires = ["shmem"]' in manifest.read_text()
    with (project / "python/torch/first.py").open("a") as source:
        source.write("\nfrom hyper_multicore.shmem.runtime import collective\n"
                     f"def get(): return collective\nprobe = {expression}\n")
    _resolve(tmp_path, [project], ["arch35"], ["shmem"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("statement", [
    "probe = torch.ops.hyper_multicore.sdk_unselected",
    "from torch import ops as other\nprobe = other.hyper_multicore.sdk_second",
    "from torch.ops.hyper_multicore import sdk_second",
    "ops = torch.ops.hyper_multicore\nprobe = getattr(ops, 'sdk_second')",
    "hasattr(torch.ops.hyper_multicore, 'sdk_second')",
    "getattr(torch.ops.hyper_multicore, unknown)",
    "def get(): return torch.ops.hyper_multicore\nget().sdk_second",
])
@pytest.mark.parametrize("order", [("first",), ("first", "second"), ("second", "first")])
def test_dispatcher_ownership_is_component_local(tmp_path, statement, order):
    """Neither a neighbour nor a comment can authorize native bindings."""
    projects = [_project(tmp_path / name, name) for name in order]
    with (tmp_path / "first/python/torch/first.py").open("a") as wrapper:
        wrapper.write(f"\n{statement}\n")
    with (tmp_path / "first/torch/csrc/first.cpp").open("a") as source:
        source.write('\n// m.def("sdk_second() -> int");\n'
                     'TORCH_LIBRARY_FRAGMENT(other, m) { m.def("sdk_second() -> int"); }\n')
    _resolve(tmp_path, projects, ["arch35"], failure="Undeclared or private dependency")


def test_dispatcher_uses_full_registration_not_smoke_list(tmp_path):
    """A literal registration beyond the smoke inventory is usable only by its owner."""
    projects = [_project(tmp_path / name, name) for name in ("first", "second")]
    with (projects[0] / "torch/csrc/first.cpp").open("a") as source:
        source.write('\nTORCH_LIBRARY_FRAGMENT(hyper_multicore, lib) { lib.def("extra() -> int"); }\n')
    with (projects[0] / "python/torch/first.py").open("a") as wrapper:
        wrapper.write('\nops = torch.ops.hyper_multicore\nprobe = getattr(ops, "extra")\n')
    _resolve(tmp_path, projects, ["arch35"])


def test_duplicate_native_registration_outside_smoke_inventory(tmp_path):
    """A second component cannot claim a registration omitted from both smoke lists."""
    projects = [_project(tmp_path / name, name) for name in ("first", "second")]
    for project in projects:
        with (project / f"torch/csrc/{project.name}.cpp").open("a") as source:
            source.write('\nTORCH_LIBRARY_FRAGMENT(hyper_multicore, lib) { lib.def("shared() -> int"); }\n')
    _resolve(tmp_path, projects, ["arch35"], failure="duplicate schema shared")


@pytest.mark.parametrize("expression", [
    "typed_tiling._library()", "getattr(typed_tiling, '_LOG')", "expose().compiler_state",
])
def test_tiling_facade_does_not_expose_vendor_binding(tmp_path, expression):
    """Declaring tiling authorizes only the public operations, even through a returned alias."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["typed_tiling"]\n')
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.tasks import typed_tiling\ndef expose():\n    return typed_tiling\n" + expression)
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("expression", [
    "ctx._workspace", "ctx.undocumented", "ctx.targets[0]._private", "ctx.layout.__dict__", "ctx.layout.private",
    "getattr(ctx, '_export_headers')", "[t._internal for t in ctx.targets]",
])
def test_hook_context_is_a_limited_interface(tmp_path, expression):
    """An unannotated hook receives exactly the same public context as an annotated one."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('build_hook = "hook.py"\nbuild_api = "1"\n')
    (project / "hook.py").write_text(f"def shared_host(ctx):\n    return {expression}\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("name", ["task_binding", "program_tasks"])
def test_unrelated_program_is_not_visible_by_name(tmp_path, name):
    """A program in a sibling project must not expand the caller's available task bindings."""
    first = _project(tmp_path / "one", "first")
    second = _project(tmp_path / "two", "second")
    (first / "python/torch/first.py").write_text(
        f"from hyper_multicore.runtime import {name} as lookup\nlookup('SdkSecond', name='FOREIGN')\n")
    _resolve(tmp_path, [first, second], ["arch35"], failure="Undeclared task binding")


def test_communication_lease_is_not_a_runtime_backdoor(tmp_path):
    """Only the lease operations belong to the optional communication contract."""
    first = _project(tmp_path / "client", "first")
    manifest = first / "component.toml"
    manifest.write_text(manifest.read_text().replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]'))
    (first / "python/torch/first.py").write_text(
        "from hyper_multicore.shmem.runtime import RuntimeLease\nlease = RuntimeLease()\nlease._runtime\n")
    _resolve(tmp_path, [first], ["arch35"], ["shmem"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("header", [
    "hmc_sdk/runtime/unregistered.h", "runtime/get_mem.h", "./runtime/get_mem.h", "csrc/cached_op_api.h",
    "data_plane/rma.h", "shmem/data_plane/rma.h",
])
@pytest.mark.parametrize("suffix", ["h", "inc"])
def test_private_header_aliases_do_not_reappear_with_communication(tmp_path, header, suffix):
    """Even the shmem provider gives a component only the named SDK headers."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]'))
    (project / f"native/sdk_first/probe.{suffix}").write_text(f'#include "{header}"\n')
    _resolve(tmp_path, [project], ["arch35"], ["shmem"], failure="Private SDK include")


def test_unpacked_communication_target_cannot_access_storage(tmp_path):
    """A single-target adapter still receives a constrained SDK object after unpacking."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('build_hook = "hook.py"\nbuild_api = "1"\n')
    (project / "hook.py").write_text("def adapter(ctx):\n    target, = ctx.targets\n    return target.__dict__\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


@pytest.mark.parametrize("expression, error", [
    ("TaskType(121)", "Undeclared task id"),
    ("[t for t in TaskType if t.name.startswith('TASK_OTHER')]", "Enumerating unscoped"),
])
def test_only_component_owned_enum_extensions_are_visible(tmp_path, expression, error):
    """Neither a numeric id nor iterating the complete installed enum conveys ownership."""
    project = _project(tmp_path / "client", "first")
    (project / "python/torch/first.py").write_text("from hyper_multicore.scheduler import TaskType\n" + expression)
    _resolve(tmp_path, [project], ["arch35"], failure=error)


def test_local_private_members_do_not_belong_to_the_sdk(tmp_path):
    """The same spelling on an unrelated component-owned class is legitimate."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    with (project / "python/torch/first.py").open("a") as body:
        body.write("\nclass Local:\n    _execution_binding = 3\nassert Local()._execution_binding == 3\n")
    _resolve(tmp_path, [project], ["arch35"])


def test_installed_task_ids_ignore_foreign_header_search_roots(tmp_path):
    """An unrelated project cannot inject task ids just by exporting the same file name."""
    root = Path(__file__).parents[1] / "include"
    for name in ("component_ids.inc", "component_task_ids.inc", "component_dynamic_ids.inc"):
        (tmp_path / name).write_text('#error "foreign task table was consumed"\n')
    source = tmp_path / "client.cpp"
    source.write_text('#include <hmc_sdk/runtime/task_ids.h>\n'
                      'static_assert(int(MulticoreRuntime::TaskType::TASK_TERMINATE) == 0);\n')
    subprocess.run(["c++", "-std=c++17", "-I", str(root), "-I", str(tmp_path), "-fsyntax-only", str(source)],
                   check=True)


def test_host_can_check_communication_buffers_without_device_headers(tmp_path):
    """The provider budget must also be available before launching any device code."""
    root = Path(__file__).parents[1] / "include"
    source = tmp_path / "preflight.cpp"
    source.write_text('#include <hmc_sdk/comm/cann/buffer_limits.h>\n'
                      'static_assert(hyper_multicore::shmem::cann::device::CALLER_UB_LIMIT_BYTES > 0);\n')
    subprocess.run(["c++", "-std=c++17", "-I", str(root), "-fsyntax-only", str(source)], check=True)


@pytest.mark.parametrize("source", [
    "from hyper_multicore.runtime import PlanWriter\nPlanWriter({}, 8, 8).compiler_state",
    "from hyper_multicore.runtime import PlanWriter\nPlanWriter({}, 8, 8).finalize()._state",
    "from hyper_multicore.scheduler import ComputeGraph\nComputeGraph().get_op('stage').diagnostic_name = 'x'",
    "from hyper_multicore.scheduler import allocate_runtime_config\nallocate_runtime_config(16).dynamic_data.storage",
    "from hyper_multicore.runtime import get_device_core_spec\nget_device_core_spec(0).driver",
    "from hyper_multicore.runtime import PlanWriter\nPlanWriter({}, 8, 8).finalize().spans[0]._queue",
    "from hyper_multicore.scheduler import ComputeGraph\nComputeGraph().get_op('s').split_spec.storage",
    "from hyper_multicore.scheduler import ComputeGraph\nfor op in ComputeGraph().topological_sort(): op._cache",
    "from hyper_multicore.scheduler import allocate_runtime_config\n"
    "allocate_runtime_config(8).all_tasks[0].inputs[0].gm",
    "from hyper_multicore.scheduler import allocate_runtime_config\ntask, = allocate_runtime_config(8).all_tasks[:1]\n"
    "task.borrow",
])
def test_component_uses_only_documented_object_members(tmp_path, source):
    """An allowed constructor, factory or chained result does not export all its attributes."""
    project = _project(tmp_path / "client", "first")
    (project / "python/torch/first.py").write_text(source)
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


def test_wrapper_cannot_publish_a_private_helper(tmp_path):
    """A wrapper contributes explicit public names, never an internal loader."""
    project = _project(tmp_path / "client", "first")
    recipe = project / "product.toml"
    recipe.write_text(recipe.read_text().replace('symbols = [', 'symbols = ["_borrow", '))
    _resolve(tmp_path, [project], ["arch35"], failure="Expected public wrapper symbols")


def test_collective_is_an_attribute_not_an_importable_package(tmp_path):
    """A nested API handle must be obtained through its real parent module."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]'))
    source = project / "python/torch/first.py"
    with source.open("a") as stream:
        stream.write("\nfrom hyper_multicore.shmem.runtime.collective import exchange\n")
    _resolve(tmp_path, [project], ["arch35"], ["shmem"], failure="from hyper_multicore.shmem.runtime import collective")


def test_python_binding_scopes(tmp_path):
    """The same spelling in independent scopes never grants or restricts SDK access."""
    project = _project(tmp_path / "client", "first")
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.scheduler import ComputeGraph\n"
        "class Local:\n"
        "    def own(self): return 1\n"
        "def first():\n"
        "    x = ComputeGraph()\n"
        "    def create(): return x\n"
        "    return create().topological_sort()\n"
        "def local():\n"
        "    x = Local()\n"
        "    def create(): return x\n"
        "    return create().own()\n"
        "def typed(x: 'ComputeGraph'): return x.topological_sort()\n"
        "def other(x): return x.own()\n"
        "x = ComputeGraph()\n"
        "f = lambda x: x.own()\n"
        "values = [x.own() for x in [Local()]]\n"
        "def handles():\n"
        "    from importlib import import_module\n"
        "    name = 'hyper_multicore.runtime'\n"
        "    return import_module(name).PlanWriter\n"
        "def unrelated(name): return name.own()\n"
        "def imported():\n"
        "    from hyper_multicore.scheduler import ComputeGraph as Local\n"
        "    return Local().topological_sort()\n")
    _resolve(tmp_path, [project], ["arch35"])


@pytest.mark.parametrize("source", [
    "    x = ComputeGraph()\n    def nested(): return x.own()\n",
    "    x = ComputeGraph()\n    def nested():\n        nonlocal x\n        return x.own()\n",
    "    def nested(): return ComputeGraph()\n    return nested().own()\n",
    "    x = ComputeGraph()\n    return (lambda: x.own())()\n",
    "    def f(x: 'ComputeGraph'): return x.own()\n",
    "    async def f(x: ComputeGraph): return x.own()\n",
    "    x = ComputeGraph()\n    return [x.own() for value in [0]]\n",
    "    if (x := ComputeGraph()): return x.own()\n",
    "    from hyper_multicore.scheduler import ComputeGraph as Local\n    return Local().own()\n",
    "    class Context:\n        graph: 'ComputeGraph'\n    return Context().graph.own()\n",
    "    def run(x: ComputeGraph | None): return x.own()\n",
    "    def build(): return Local(), ComputeGraph()\n    _, g = build()\n    return g.own()\n",
    "    def build(): return Local(), ComputeGraph()\n    return build()[1].own()\n",
    "    global graph\n    graph = ComputeGraph()\n\ndef use(): return graph.own()\n",
])
def test_captured_sdk_bindings(tmp_path, source):
    """Closures and explicit outer bindings retain the SDK identity."""
    project = _project(tmp_path / "client", "first")
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.scheduler import ComputeGraph\n"
        "class Local: pass\n"
        "def first():\n" + source)
    _resolve(tmp_path, [project], ["arch35"], failure="ComputeGraph.own")


def test_build_hook_parameter_does_not_escape(tmp_path):
    """Only the build callback and its actual closures receive the build context."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('build_hook = "hook.py"\nbuild_api = "1"\n')
    (project / "hook.py").write_text(
        "def shared_host(ctx): return ctx.workspace\n"
        "def helper(ctx): return ctx.local_path\n")
    _resolve(tmp_path, [project], ["arch35"])


@pytest.mark.parametrize("access", [
    "def use(self): return self._execution_binding(None)",
    "def use(receiver): return receiver._resource_group",
    "def use(self): return self._resource_member_token",
    "def use(self):\n        alias = self\n        return alias._resource_group",
    "def use(self): return getattr(self, '_execution_binding')",
    "def use(self): return super()._execution_binding(None)",
    "@classmethod\n    def use(cls): return cls._execution_binding",
    "def use(self):\n        def nested(): return self._resource_group\n        return nested()",
    "def use(self): return Derived()._resource_group",
    "def use(self): return Derived._execution_binding",
    "def use(self): return super(Derived, self)._resource_group",
])
def test_module_inheritance_contract(tmp_path, access):
    """The SDK owns base state across aliases, multiple inheritance and intermediate classes."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.runtime import MulticoreModule as Root\n"
        "class First(Root): pass\n"
        "class Mixin: pass\n"
        "Base = First\n"
        "class Derived(Mixin, Base):\n    " + access + "\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Private SDK resource access")


@pytest.mark.parametrize("member", ["_resource_group", "resource_specification"])
def test_module_inheritance_through_reexports(tmp_path, member):
    """A re-exported subclass preserves only the SDK-owned resource restrictions."""
    project = _project(tmp_path / "client", "first")
    with (project / "product.toml").open("a") as recipe:
        recipe.write('capabilities = ["module"]\n')
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('python = [', 'python = ["torch/base.py", "torch/bridge.py", '))
    folder = project / "python/torch"
    (folder / "base.py").write_text(
        "from hyper_multicore.runtime import MulticoreModule\nclass Base(MulticoreModule): pass\n")
    (folder / "bridge.py").write_text("from .base import Base as Parent\n")
    (folder / "first.py").write_text(
        "from .bridge import Parent as Base\n"
        "class Child(Base):\n"
        "    class Local:\n"
        "        def read(self): return self._resource_group\n"
        "    @staticmethod\n"
        "    def inspect(self): return self._resource_group\n"
        "    def read(self):\n"
        "        self.local_field = 1\n"
        "        def local(self): return self._resource_group\n"
        f"        return self.{member}\n"
        "def first(): return Child()\n")
    failure = "Private SDK resource access" if member.startswith("_") else None
    _resolve(tmp_path, [project], ["arch35"], failure=failure)


@pytest.mark.parametrize("expression", [
    "worker_tasks(cfg, 0).not_a_member",
    "install_worker_queues(cfg, [], []).other",
    "install_strided_worker_queues(cfg)._private",
    "program_tasks('SdkFirst', target='arch35')[0]._asdict()",
    "for item in program_tasks('SdkFirst'): item._private",
    "first, = program_tasks('SdkFirst')[:1]\nfirst.extra",
    "active_session().step()",
    "use(active_session())",
    "session = active_session()\nif session: pass",
    "def expose(): return active_session()",
    "lookup = program_tasks\nlookup('SdkFirst')[0].unregistered",
    "session = active_session()\nreturn_value = session._internal",
])
def test_factory_return_contract(tmp_path, expression):
    """Result-only objects and typed collections have explicit member limits."""
    project = _project(tmp_path / "client", "first")
    with (project / "python/torch/first.py").open("a") as body:
        body.write("\nfrom hyper_multicore.runtime import program_tasks, active_session\n"
                   "from hyper_multicore.scheduler import worker_tasks, install_worker_queues, "
                   "install_strided_worker_queues\n" + expression + "\n")
    _resolve(tmp_path, [project], ["arch35"], failure="Undeclared or private dependency")


def test_factory_public_results(tmp_path):
    """Check result fields, iteration and session presence without granting an implementation import."""
    project = _project(tmp_path / "client", "first")
    with (project / "python/torch/first.py").open("a") as body:
        body.write("\nfrom hyper_multicore.runtime import program_tasks, active_session\n"
                   "from hyper_multicore.scheduler import worker_tasks, install_worker_queues, "
                   "install_strided_worker_queues\n"
                   "def inspect(cfg):\n"
                   "    cfg = install_strided_worker_queues(cfg)\n"
                   "    cfg = install_worker_queues(cfg, [], [])\n"
                   "    info = worker_tasks(cfg, 0)\n"
                   "    pairs = [(x.name, x.opcode) for x in program_tasks('SdkFirst')]\n"
                   "    session = active_session()\n"
                   "    return session is not None, cfg.num_workers, info.tasks, info.fifo, info.candidates, pairs\n")
    _resolve(tmp_path, [project], ["arch35"])


@pytest.mark.parametrize("expression", [
    "runtime_transport()._asdict()", "runtime_transport().not_a_member", "runtime_transport().driver",
    "from hyper_multicore.shmem.runtime import TransportCapabilities", "",
])
def test_transport_result_contract(tmp_path, expression):
    """Use the record returned by the declared communication capability without exposing its private module."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('protocol = "local"', 'protocol = "shmem"\nrequires = ["shmem"]'))
    with (project / "python/torch/first.py").open("a") as body:
        body.write("\nfrom hyper_multicore.shmem.runtime import runtime_transport\n"
                   "transport = runtime_transport()\nengine, qps = transport\n"
                   "assert transport.engine == engine and transport.udma_qps == qps\n" + expression + "\n")
    _resolve(tmp_path, [project], ["arch35"], ["shmem"],
             failure="Undeclared or private dependency" if expression else None)


@pytest.mark.parametrize("argument", [
    "graph", "item=graph", "ComputeGraph()", "factory()", "factory",
])
def test_sdk_arguments_reach_imported_helpers(tmp_path, argument):
    """Follow actual arguments into an imported helper, regardless of either local spelling."""
    project = _project(tmp_path / "client", "first")
    manifest = project / "component.toml"
    manifest.write_text(manifest.read_text().replace('python = [', 'python = ["torch/helper.py", '))
    folder = project / "python/torch"
    access = "item().compiler_state" if argument == "factory" else "item.compiler_state"
    (folder / "helper.py").write_text(f"def read(item): return {access}\n")
    (folder / "first.py").write_text(
        "from hyper_multicore.scheduler import ComputeGraph\n"
        "from .helper import read as inspect\n"
        "def factory(): return ComputeGraph()\n"
        "def first():\n"
        "    graph = ComputeGraph()\n"
        f"    return inspect({argument})\n")
    _resolve(tmp_path, [project], ["arch35"], failure="ComputeGraph.compiler_state")


def test_helper_preserves_local_owner_and_public_fields(tmp_path):
    """Only the helper receiving a concrete SDK value is subject to that value's contract."""
    project = _project(tmp_path / "client", "first")
    (project / "python/torch/first.py").write_text(
        "from hyper_multicore.scheduler import ComputeGraph\n"
        "class Local:\n"
        "    def own(self): return 1\n"
        "def inspect(item): return item.topological_sort()\n"
        "def other(item): return item.own()\n"
        "def pair(): return Local(), ComputeGraph()\n"
        "def first():\n"
        "    local, graph = pair()\n"
        "    return inspect(graph), other(local)\n")
    _resolve(tmp_path, [project], ["arch35"])

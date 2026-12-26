# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Fast source-build checks using temporary data and no framework or device runtime."""

from collections.abc import Iterator
from collections import namedtuple
from contextlib import contextmanager, ExitStack, nullcontext, redirect_stderr, redirect_stdout
import fcntl
import hashlib
from itertools import combinations
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import tarfile
import shutil
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]
os.environ["HP_BUILD_PRODUCT_FILE"] = str(ROOT / "packaging/product.toml")
SPEC = importlib.util.spec_from_file_location(
    "_hyper_multicore_bootstrap", ROOT / "sdk/_build/_hyper_multicore_bootstrap.py")
BOOTSTRAP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BOOTSTRAP
SPEC.loader.exec_module(BOOTSTRAP)
BUILD = BOOTSTRAP.load_module("build_controller")
PUBLICATION = BOOTSTRAP.load_module("build_publication")
PYPI = BOOTSTRAP.load_module("pypi_wheel")
FRAMEWORK = BOOTSTRAP.load_module("framework_environments")
VENDOR = BOOTSTRAP.load_module("vendor_cache")
WORKSPACE = BOOTSTRAP.load_module("build_workspace")
ARTIFACTS = BOOTSTRAP.load_module("artifacts")
MERGE = BOOTSTRAP.load_module("merge_multicore_vendors")
DEPENDENCIES = BOOTSTRAP.load_module("prepare_dependencies")
SOC_SELECTION = BOOTSTRAP.load_module("soc_selection")
with patch.dict(sys.modules, prepare_dependencies=DEPENDENCIES):
    ASSEMBLY = BOOTSTRAP.load_module("assemble_multicore_source")


def write(path: Path, text: str = "fixture") -> Path:
    """Create one small fixture without touching checkout outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def git(directory: Path, *args: str) -> str:
    """Run Git only against a check's temporary source repository."""
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


class _HandoffCommands:
    """Record commands and publish the controlled SDK handoff."""

    def __init__(self, handoff: dict[str, dict[str, object]]) -> None:
        """Keep the SDK handoff and recorded build commands."""
        self.handoff, self.calls = handoff, []
        self.fail_vendor = False
        self.events = []
        self.add_event = self.events.append

    def scope(self, name: str) -> nullcontext[str]:
        """Accept a command scope without changing command recording."""
        return nullcontext(name)

    def __call__(self, command: list[str], **kwargs: Any) -> str | None:
        """Record the command and emit the handoff during the common build."""
        self.calls.append(command)
        if command[:2] == ["cmake", "-S"] and command[2].endswith("/torch"):
            build_dir = Path(command[command.index("-B") + 1])
            write(build_dir / "torch_cxx_standard.txt", "20")
        if self.fail_vendor and kwargs.get("label", "").startswith("vendor-"):
            raise RuntimeError("vendor failed")
        if kwargs.get("label") == "component-plan":
            subprocess.run(command, env=kwargs["env"], check=True)
        if kwargs.get("label") == "common-prepare":
            write(Path(kwargs["env"]["HP_SHMEM_HANDOFF"]), json.dumps({"architectures": self.handoff}))
            return json.dumps({"ops_nn_source": "nn", "ops_transformer_source": "transformer",
                               "host_input_identity": "f" * 64, "pending": list(self.handoff)})
        return None


class BuildChecks(unittest.TestCase):
    """Protect dependency requests, cached kernels, output commits and owned paths."""

    def setUp(self) -> None:
        """Keep every filesystem effect and environment setting local to this check."""
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.root = Path(self.resources.enter_context(
            tempfile.TemporaryDirectory(prefix="hyper-multicore-build-check-")))
        self.resources.enter_context(patch.dict(os.environ, HYPER_MULTICORE_VENV_PATH=str(self.root / "envs")))

    def test_package_readme_links_to_build_revision_and_raw_images(self) -> None:
        """Keep source links usable outside GitHub without rewriting example code."""
        readme = write(self.root / "README.md", (
            '<a href="README.zh.md">中文</a> <a href="#install">Install</a>\n'
            '<source srcset="dark.svg"><img src="light.svg">\n'
            '[Guide](docs/build.md#默认构建) ![Chart](chart.svg) [PyPI](https://pypi.org/)\n'
            '```text\n[example](relative)\n```\n'
        ))
        original = readme.read_text(encoding="utf-8")
        text = PYPI.package_readme(self.root, "abc123")
        repo = "mindspore-ai/hyper-multicore"
        files = f"https://github.com/{repo}/blob/abc123/"
        images = f"https://raw.githubusercontent.com/{repo}/abc123/"
        self.assertEqual(text, (
            f'<a href="{files}README.zh.md">中文</a> <a href="{files}README.md#install">Install</a>\n'
            f'<source srcset="{images}dark.svg"><img src="{images}light.svg">\n'
            f'[Guide]({files}docs/build.md#默认构建) ![Chart]({images}chart.svg) [PyPI](https://pypi.org/)\n'
            '```text\n[example](relative)\n```\n'
        ))
        self.assertEqual(readme.read_text(encoding="utf-8"), original)
        self.assertIn(f"/blob/v{ARTIFACTS.COMPONENT_VERSION}/", PYPI.package_readme(self.root, None))

    def test_standalone_description_needs_no_product_repository(self) -> None:
        """Leave a client description intact when there is no project to link to."""
        example = "[Examples](examples/) [Install](#install)"
        write(self.root / "sdk/README.md", example)
        with patch.dict(os.environ):
            os.environ.pop("HP_BUILD_PRODUCT_FILE", None)
            self.assertEqual(PYPI.package_readme(self.root, "abc123"), example)

    def test_package_description_resolves_readme_links(self):
        """Keep links usable outside the checkout without editing the source README."""
        readme = (
            "[English](README.en.md) [构建](./docs/build.md#默认构建) ![diagram](docs/diagram.svg)\n"
            '<source srcset="small.png 1x, ./large.png 2x"><a href="docs">Docs</a>\n'
            '![Logo][brand] [More][guide]\n\n[brand]: logo.svg\n[guide]: docs/start.md\n'
            '[Home](#home) [URL](https://example.org/) `[sample](local.md)`\n'
            '```md\n[Example](local.md)\n```\n'
        )
        (self.root / "docs").mkdir()
        source = write(self.root / "README.md", readme)
        commit = "a" * 40
        description = PYPI.package_description(readme, commit, self.root)
        project = "mindspore-ai/hyper-multicore"
        repo = f"https://github.com/{project}/blob/{commit}"
        raw = f"https://raw.githubusercontent.com/{project}/{commit}"
        tree = f"https://github.com/{project}/tree/{commit}"
        self.assertEqual(description, (
            f"[English]({repo}/README.en.md) [构建]({repo}/docs/build.md#默认构建) ![diagram]({raw}/docs/diagram.svg)\n"
            f'<source srcset="{raw}/small.png 1x, {raw}/large.png 2x"><a href="{tree}/docs">Docs</a>\n'
            f'![Logo][brand] [More][guide]\n\n[brand]: {raw}/logo.svg\n[guide]: {repo}/docs/start.md\n'
            f'[Home]({repo}/README.md#home) [URL](https://example.org/) `[sample](local.md)`\n'
            '```md\n[Example](local.md)\n```\n'
        ))
        self.assertEqual(source.read_text(encoding="utf-8"), readme)

    def test_pypi_rejects_mislabeled_native_wheels(self):
        """Match the release ABI, Python requirement and CPU to the native build."""
        build = {"python_abi": "cp311", "host_arch": "aarch64"}
        tag = PYPI.Tag("cp311", "cp311", "manylinux_2_34_aarch64")
        PYPI.validate_platform(tag, ">=3.10", build)
        for wrong in (PYPI.Tag("cp311", "cp310", tag.platform), PYPI.Tag("cp311", "cp311", "linux_x86_64")):
            with self.subTest(tag=wrong), self.assertRaises(ValueError):
                PYPI.validate_platform(wrong, ">=3.10", build)
        with self.assertRaises(ValueError):
            PYPI.validate_platform(tag, ">=3.12", build)

    def test_wheel_tools_are_isolated_to_the_packaging_environment(self):
        """Keep native-only builds and other adapters independent of wheel repair."""
        config = ROOT / "packaging/frameworks.lock.json"
        self.assertEqual(config.read_bytes(), (ROOT / "sdk/tools/frameworks.lock.json").read_bytes())
        native = FRAMEWORK.load_targets(config)
        subset = FRAMEWORK.load_targets(config, package_wheel=True, repair=False)
        self.assertFalse(any(req.startswith(("auditwheel", "patchelf")) for req in subset[0]["build_requirements"]))
        self.assertTrue(any(req.startswith("wheel==") for req in subset[0]["build_requirements"]))
        full = FRAMEWORK.load_targets(config, package_wheel=True)
        self.assertEqual(native[1:], full[1:])
        self.assertTrue(any(req.startswith("auditwheel==") for req in full[0]["build_requirements"]))
        self.assertFalse(any(req.startswith("auditwheel") for req in native[0]["build_requirements"]))

    def test_only_full_builds_repair_the_staged_wheel(self):
        """Pass only the final wheel to integrity validation and the dist/ handoff."""
        def commands(argv: list[str], *, label: str, env: dict) -> None:
            """Model the two build stages in their respective private directories."""
            self.assertIn("HYPER_MULTICORE_NATIVE_OUTPUT_ROOT", env)
            if label == "package-wheel":
                write(Path(argv[-1]) / "native.whl")
            else:
                self.assertEqual(label, "repair-wheel")
                self.assertTrue(Path(argv[-2]).is_file())
                write(Path(argv[-1]) / "repaired.whl")

        for mode, components, name in (("all", [], "repaired.whl"), ("current", [], "native.whl"),
                                       ("all", ["mega_moe"], "native.whl")):
            run = SimpleNamespace(commands=commands, events=[], isolated=mode == "all")
            payload = self.root / (mode + "".join(components)) / "payload"
            info = {"build_mode": mode, "components": components}
            guard = SimpleNamespace(check_source=lambda: None)
            with self.subTest(mode=mode, components=components), patch.object(BUILD, "validate_wheel") as validate:
                wheel = BUILD.package_wheel(Path(sys.executable), run, payload, info, guard)
                self.assertEqual(wheel.name, name)
                self.assertEqual(list(payload.parent.rglob("*.whl")), [wheel])
                validate.assert_called_once_with(wheel, payload, info)

    def test_pypi_rejects_unresolved_links_and_missing_backends(self):
        """A platform tag alone proves neither the description nor native resources are ready."""
        with self.assertRaises(ValueError):
            PYPI.check_description(b"Name: hyper-multicore\n\n![Logo](docs/logo.svg)", "a" * 40)
        wheel = self.root / "incomplete.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("hyper_multicore/adapters/manifest.json", json.dumps({
                "schema_version": 2, "python_abi": "cp311", "host_arch": "aarch64",
                "architectures": {}, "variants": [],
            }))
        with zipfile.ZipFile(wheel) as archive, self.assertRaises(ValueError):
            PYPI.validate_payload(archive, archive.namelist(), {"host_arch": "aarch64"})

    def test_pypi_keeps_local_wheel_and_rejects_unpublishable_version(self):
        """A current-framework build must never be retagged as a public release."""
        original = write(self.root / "dist/hyper_multicore-0.5.0+pt.2.10.0-cp311-cp311-linux_aarch64.whl")
        output = self.root / "candidates"
        with self.assertRaises(ValueError):
            PYPI.prepare_wheel(original, output)
        self.assertEqual(original.read_text(encoding="utf-8"), "fixture")
        self.assertFalse(output.exists())

    def test_assembled_vendor_keeps_transitive_transport_headers(self):
        """Device transport includes must resolve inside the isolated vendor source tree."""
        ops = self.root / "ops"
        shmem = self.root / "shmem"
        write(ops / "runtime/worker.h")
        write(ops / "common/mega_moe/adapters/arch35/backward_epilogue.h")
        write(ops / "common/mega_gate/op_host/launch_buffer.h")
        write(ops / "common/mega_moe/transport_task.h", '#include "data_plane/dual_qp_rma.h"\n')
        # pylint: disable-next=protected-access
        for operator in BUILD.full_product().kernels_for("arch35"):
            write(ops / operator / "op_kernel/task.h")
        for name in ("device.h", "signal.h"):
            write(shmem / "cann" / name)
        for name in ("rma.h", "sync.h"):
            write(shmem / "data_plane" / name)
        dual = '#include "data_plane/rma.h"\n#include "data_plane/dual_qp_split.h"\n'
        write(shmem / "data_plane/dual_qp_rma.h", dual)
        write(shmem / "data_plane/dual_qp_split.h", "stripe fixture\n")
        output = self.root / "assembled"
        shutil.copytree(ops, output)
        pins = ASSEMBLY.provider_pins(BUILD.full_product().requirements(["arch22"]))
        for name, pin in pins.items():
            for relative in pin["spec"]["paths"]:
                path = output / "providers" / name / relative
                write(path if path.suffix == ".h" else path / "fixture.h")
        for name in ("situ_glu", "situ_glu_grad"):
            write(output / f"providers/situ/activation/{name}/op_kernel/{name}.hpp")
        with patch.object(ASSEMBLY, "_REPO_ROOT", self.root):
            shutil.copytree(shmem, self.root / "sdk/include/hmc_sdk/comm")
            ASSEMBLY.materialize("shmem", pins, self.root, output, "arch22")
        with patch.object(ASSEMBLY, "_run_git_apply") as apply_patch:
            ASSEMBLY.mount_assets(output, "arch22", pins, BUILD.full_product())
            self.assertEqual(apply_patch.call_count, 4)
        for kernel in ("hyper_mega_moe", "hyper_mega_moe_grad"):
            local = output / kernel / "op_kernel/common"
            self.assertFalse((local / "mega_gate").exists())
            self.assertTrue((local / "mega_moe/transport_task.h").is_file())
            self.assertTrue((local / "mega_moe/adapters/arch35/moe_token_permute_grad.h").is_file())
        self.assertTrue((output / "common/mega_moe/adapters/arch35/moe_token_permute_grad.h").is_file())
        self.assertEqual((output / "shmem/data_plane/dual_qp_rma.h").read_text(), dual)
        self.assertEqual((output / "shmem/data_plane/dual_qp_split.h").read_text(), "stripe fixture\n")

    def test_arch22_does_not_acquire_the_arch35_mxfp8_revision(self):
        """Keep arch22 builds usable with their required ops-nn revisions."""
        ops_nn = DEPENDENCIES.load_dependency_locks()["ops_nn"]
        for architectures, expected in (
            ({"arch22"}, {"common", "situ"}),
            ({"arch35"}, {"common", "situ", "mxfp8", "mxfp8_swiglu_grad"}),
            ({"arch22", "arch35"}, {"common", "situ", "mxfp8", "mxfp8_swiglu_grad"}),
        ):
            with self.subTest(architectures=architectures):
                self.assertEqual(set(DEPENDENCIES.dependency_revisions(ops_nn, architectures=frozenset(architectures))),
                                 expected)

    def test_gate_plan_resolves_only_local_programs_and_required_sources(self) -> None:
        """Generate a real component plan without downloads, frameworks or compilers."""
        revision = DEPENDENCIES.dependency_revisions(DEPENDENCIES.load_dependency_locks()["ops_nn"])["common"]
        request = {"targets": ["arch22", "arch35"], "components": ["mega_gate"],
                   "pins": {"linear_index": revision}, "toolchain": "test",
                   "variants": [{"name": "fixture", "torch_release": "2.12.0", "pta_release": "2.12.0",
                                 "torch_cxx11_abi": True}]}
        subprocess.run([sys.executable, str(ROOT / "sdk/plan.py"), str(self.root), json.dumps(request)],
                       env={**os.environ, "PYTHONPATH": str(ROOT / "sdk/src")}, cwd=self.root, check=True)
        plan = json.loads((self.root / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(set(plan["host_entries"]), {"HyperMegaGateRoute", "HyperMegaGateRouteGrad"})
        self.assertEqual({target["target"] for target in plan["targets"]}, set(request["targets"]))
        for target in plan["targets"]:
            self.assertEqual([(pin["name"], pin["version"]) for pin in target["providers"]],
                             [("linear_index", revision["commit"])])
        component, = plan["components"]
        inputs = dict(component["file_hashes"])
        self.assertFalse(component["sources"]["patches"])
        self.assertFalse(any(part in path for path in inputs for part in ("mega_moe", "mega_mhc", "shmem")))
        required = {"__init__.py", "modules/mega_gate/module.py", "torch/ops.py", "torch/_checks.py"}
        self.assertTrue(required <= inputs.keys())
        self.assertEqual(len(component["sources"]["torch"]), 2)
        for path, digest in inputs.items():
            private = path.startswith(("ops/", "torch/csrc/", "torch/hmc_sdk/"))
            stage = self.root / "owners" / component["name"] if private else self.root / "component"
            self.assertEqual(hashlib.sha256((stage / path).read_bytes()).hexdigest(), digest)

    def test_developer_links_reuse_the_release_plan(self):
        """Editable sources match copies. Never link generated files or publish source provenance."""
        roots = [self.root / "copy", self.root / "editable"]
        command = [sys.executable, str(ROOT / "scripts/prepare_python.py"), "--ops", "mega_gate"]
        for target, extra in zip(roots, [[], ["--link"]]):
            subprocess.run([*command, str(target), *extra], check=True, cwd=self.root)
        copies, links = roots
        self.assertFalse(any(p.is_symlink() for p in copies.rglob("*")))
        self.assertTrue((links / "hyper_multicore/modules/mega_gate/module.py").is_symlink())
        self.assertFalse((links / "hyper_multicore/runtime.py").is_symlink())
        self.assertFalse((links / "hyper_multicore/_exports.py").is_symlink())
        inventories = [{p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
                       for root in roots]
        self.assertEqual(*inventories)

    def test_relocatable_runtime_checks_inventory_before_publish(self):
        """Reject missing, untracked, corrupt or linked files and preserve a previous good archive."""
        package = runpy.run_path(str(ROOT / "scripts/package_runtime.py"))["package"]
        stage = self.root / "stage"
        archive = self.root / "runtime.tar.gz"
        path = write(stage / "hyper_multicore/diagnostics/__init__.py")
        product = BUILD.full_product().identity
        adapter = write(stage / "hyper_multicore/adapters/manifest.json", json.dumps({"schema_version": 2}))
        hashes = {p.relative_to(stage / "hyper_multicore").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (path, adapter)}
        write(stage / "hyper_multicore/build_info.json", json.dumps({
            "complete_package": True, "product": product, "payload_sha256": hashes}))
        package(stage, archive)
        good = archive.read_bytes()
        with tarfile.open(archive) as bundle:
            self.assertEqual(set(bundle.getnames()), {"runtime/hyper_multicore/diagnostics/__init__.py",
                "runtime/hyper_multicore/adapters/manifest.json",
                "runtime/hyper_multicore/build_info.json", "SHA256SUMS", "LICENSE",
                "Third_Party_Open_Source_Software_Notice", "README.md"})
            readme = bundle.extractfile("README.md").read()
            self.assertEqual(readme, (ROOT / "docs/runtime.md").read_bytes())
            sums = bundle.extractfile("SHA256SUMS").read().decode()
            self.assertIn(hashlib.sha256(readme).hexdigest() + "  README.md", sums)
        metadata = path.parents[1] / "build_info.json"
        original = metadata.read_text()
        for update in ({"sdk_api": "999.0"}, {"components": ["fictional"]}):
            metadata.write_text(json.dumps(dict(json.loads(original), product={**product, **update})))
            with self.assertRaisesRegex(ValueError, "identity"):
                package(stage, archive)
        metadata.write_text(json.dumps(dict(json.loads(original), paths=[{"path": "/private/host"}])))
        with self.assertRaisesRegex(ValueError, "Build-machine paths"):
            package(stage, archive)
        metadata.write_text(original)
        extra = write(path.parent / "unexpected.py")
        with self.assertRaisesRegex(ValueError, "file set"):
            package(stage, archive)
        extra.unlink()
        write(path, "edited")
        with self.assertRaisesRegex(ValueError, "Changed"):
            package(stage, archive)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "file set"):
            package(stage, archive)
        path.symlink_to(write(self.root / "external.py"))
        with self.assertRaisesRegex(ValueError, "Redirected"):
            package(stage, archive)
        self.assertEqual(archive.read_bytes(), good)

    def test_archive_activation_preserves_cann_modules(self):
        """The documented activation must work in a new directory without hiding CANN Python modules."""
        project = self.root / "project with spaces"
        root = project / "build/stage/hyper_multicore"
        files = {
            "__init__.py": "import tbe\n__all__ = ['fixture']",
            "lib/set_env.bash": "export FIXTURE_ACTIVATED=yes",
            "adapters/manifest.json": json.dumps({"schema_version": 3, "components": ["fixture"]}),
        }
        for name, content in files.items():
            write(root / name, content)
        write(root / "build_info.json", json.dumps({
            "complete_package": True, "components": ["fixture"],
            "product": {"components": ["fixture"], "sdk_api": "1"},
            "payload_sha256": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()},
        }))
        (project / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
        cann = self.root / "fake cann"
        write(cann / "tbe/__init__.py", "fixture = True")
        write(cann / "set_env.sh", 'export PYTHONPATH="$CANN_ROOT"')
        env = {**os.environ, "CANN_ROOT": str(cann), "TMPDIR": str(self.root),
               "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
        guide = (ROOT / "docs/build.md").read_text().split("### 导出可搬迁的运行包")[1].split("### ")[0]
        shell = guide.split("```bash")[1].split("```")[0]
        verify = """
test "$FIXTURE_ACTIVATED" = yes
python -c 'import tbe, hyper_multicore as h; assert tbe.fixture and h.__all__ == ["fixture"]'
"""
        subprocess.run(["bash", "-ec", 'source "$CANN_ROOT/set_env.sh"\n' + shell + verify],
                       cwd=project, env=env, check=True, capture_output=True)
        unpack = self.root / "fresh node"
        unpack.mkdir()
        subprocess.run(["tar", "-xzf", "dist/runtime.tar.gz", "-C", str(unpack)], cwd=project, check=True)
        shell = (unpack / "README.md").read_text().split("```bash")[1].split("```")[0]
        subprocess.run(["bash", "-ec", shell + verify], cwd=unpack, env=env, check=True, capture_output=True)

    def test_sdk_has_no_implicit_inventory(self):
        """A neighboring repository or a forged legacy list cannot select an SDK component."""
        products = BOOTSTRAP.load_module("products")
        source = self.root / "operators"
        write(source / "full.toml", 'components = ["unknown"]')
        with patch.dict(os.environ), patch.object(products, "OPERATORS", source):
            os.environ.pop("HP_BUILD_PRODUCT_FILE", None)
            self.assertEqual(products.full_product().components, ())
            with self.assertRaisesRegex(ValueError, "at least one"):
                products.select(None)

    def test_composed_local_product_is_canonical_and_excludes_transport(self) -> None:
        """Order does not change the product, provider set or artifact version."""
        product = BUILD.parse_arguments(["--ops", "mega_mhc,mega_gate"]).product
        self.assertEqual(product, BUILD.parse_arguments(["--ops=mega_gate,mega_mhc"]).product)
        self.assertFalse(product.communication)
        self.assertEqual(product.version("1.2.3+pt.2"), "1.2.3+pt.2.gate.mhc")
        self.assertEqual(set(product.kernels), {"hyper_mega_gate_route", "hyper_mega_gate_route_grad",
                                               "hyper_mega_mhc", "hyper_mega_mhc_grad"})
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            BUILD.parse_arguments(["--component", "mega_gate"])
        for value in ("", "mega_gate,mega_gate", "mega_mhc,", "mega_mhc,unknown"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BUILD.parse_arguments(["--ops", value])

    def test_ci_job_alias_is_explicit(self) -> None:
        """Keep the published CI invocation without accepting arbitrary option prefixes."""
        args = BUILD.parse_arguments(["--all", "--job", "64"])
        self.assertEqual(args, BUILD.parse_arguments(["--all", "--jobs", "64"]))
        self.assertEqual(args.jobs, 64)
        self.assertTrue(args.tests)
        for flags in (["--job", "0"], ["--jo", "64"], ["--op", "mega_gate"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BUILD.parse_arguments(flags)

    def test_ops_retry_preserves_selection(self) -> None:
        """A C++20 build retry must select exactly the same operator set."""
        identity = {"torch_version": "2.12.0", "pta_version": "2.12.0.post3"}
        args = BUILD.parse_arguments(["--ops=mega_mhc,mega_gate", "--all", "--soc-list", "ascend950"])
        detail = BUILD.framework_failure(identity, args, Path(sys.executable), RuntimeError("C++20 required"))
        self.assertIn("bash build.sh --all --ops mega_gate,mega_mhc --soc-list ascend950", detail)
        self.assertNotIn("--component", detail)

    def _check_full_exports(self, payload):
        for scope in (Path("."), Path("experimental")):
            expected = ROOT / "src/hyper_multicore" / scope / "__init__.pyi"
            self.assertEqual((payload / scope / "__init__.pyi").read_bytes(), expected.read_bytes())
            loader = payload / scope / "__init__.py"
            self.assertEqual(loader.read_bytes(), (ROOT / "sdk/exports.py.in").read_bytes())
            exported = runpy.run_path(str(payload / scope / "_exports.py"))["EXPORTS"]
            symbols = {line.split()[-1] for line in expected.read_text().splitlines()}
            self.assertEqual(set(exported), symbols)

    def test_selected_provider_and_device_closure(self) -> None:
        """Resolve all distributions without running an adapter compiler or importing Torch."""
        selected = BOOTSTRAP.load_module("selected")

        def _invoke(command, *, label, env):
            self.assertEqual(label, "component-plan")
            subprocess.run(command, env=env, cwd=self.root, check=True)

        identity = {"python_abi": "cp311", "host_arch": "aarch64", "torch_version": "2.12.0+cpu",
                    "torch_release": "2.12.0", "pta_release": "2.12.0", "pta_version": "2.12.0.post3",
                    "torch_cxx11_abi": True, "cann_version": "test"}
        all_names = ",".join(sorted(BUILD.full_product().components))
        self.assertEqual(BUILD.parse_arguments(["--ops", all_names]).product, BUILD.full_product())
        for name in [",".join(items) for size in (1, 2, 3)
                     for items in combinations(sorted(BUILD.full_product().components), size)]:
            product = BUILD.select(name)
            with self.subTest(name=name):
                work = self.root / name
                work.mkdir()
                # A clean export has neither the source import shim nor unselected operators.
                checkout = work / "checkout"
                for directory in ["sdk", *(f"operators/{item}" for item in product.components)]:
                    shutil.copytree(ROOT / directory, checkout / directory,
                                    ignore=shutil.ignore_patterns("__pycache__"))
                if name == "mega_gate,mega_mhc":
                    # Plans sort by namespace.name, selections sort by name alone.
                    manifest = checkout / "operators/mega_mhc/component.toml"
                    manifest.write_text(manifest.read_text().replace('namespace = "hyper_multicore"',
                                                                    'namespace = "acme"'))
                run = SimpleNamespace(root=checkout, directory=work, commands=_invoke)
                args = BUILD.parse_arguments(["--ops", name])
                plan, pins = selected.prepare_plan(args, run, work, [identity], os.environ.copy())
                self.assertEqual("shmem" in pins, product.communication)
                self.assertEqual("sinkhorn" in pins, "mega_mhc" in product.components)
                self.assertEqual("linear_index" in pins, "mega_gate" in product.components)
                for target in plan["targets"]:
                    devices = {Path(source).stem for _, source in target["device_sources"]}
                    expected = set(product.kernels)
                    if product.communication and target["target"] == "arch35":
                        expected.update(("hyper_mega_moe_mxfp8", "hyper_mega_moe_mxfp8_grad"))
                    self.assertEqual(devices, expected)
                write(work / "component/scratch_helper.py", "raise AssertionError")
                selected.stage_python(plan, work, work / "payload")
                self.assertFalse((work / "payload/scratch_helper.py").exists())
                payload = work / "payload"
                for module in ("diagnostics/profiler", "diagnostics/dumper", "diagnostics"):
                    self.assertTrue((payload / module / "__init__.py").is_file())
                self.assertFalse((payload / "ops").exists())
                self.assertEqual((payload / "shmem").exists(), product.communication)
                needs_precision = bool({"mega_gate", "mega_mhc"}.intersection(product.components))
                self.assertEqual((payload / "modules/_precision.py").exists(), needs_precision)
                if not product.wheel_label:
                    self._check_full_exports(payload)
                self.assertEqual((payload / "modules/mega_moe/presets/aiv_bound.yaml").exists(), product.communication)
                for component in BUILD.full_product().components:
                    self.assertEqual((payload / "modules" / component).exists(), component in product.components)
                self.assertFalse(any((payload / "scheduler/_core").rglob("*.pyc")))

    def test_component_selection_is_explicit_and_requires_matching_python(self) -> None:
        """A selected adapter must not end up behind the full source-tree loader."""
        full = BUILD.parse_arguments([]).product
        self.assertEqual(set(full.components), {"mega_gate", "mega_mhc", "mega_moe"})
        self.assertTrue(full.communication)
        args = BUILD.parse_arguments(["--ops", "mega_gate"])
        self.assertEqual(args.product.components, ("mega_gate",))
        self.assertFalse(args.product.communication)
        self.assertLess(set(args.product.kernels), set(full.kernels))
        with patch.object(BUILD, "adapter_environment") as adapter_env:
            BUILD.build_shared_host(Path(sys.executable), "aarch64", args, SimpleNamespace(), self.root)
            adapter_env.assert_not_called()
        local = BUILD.parse_arguments(["--ops", "mega_gate", "--native-only"])
        self.assertEqual(local.product, args.product)
        for options in (["--ops", "unknown"], ["--ops", "mega_gate,mega_gate"]):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BUILD.parse_arguments(options)

    def test_soc_arguments_group_all_supported_subsets(self):
        """Every nonempty subset selects only its required SHMEM backends."""
        socs = ("ascend910b", "ascend910_93", "ascend950")
        for size in (1, 2, 3):
            for subset in combinations(socs, size):
                with self.subTest(subset=subset):
                    args = BUILD.parse_arguments(["--soc-list", ",".join(subset)])
                    expected = {}
                    for soc in subset:
                        expected.setdefault("arch35" if soc == "ascend950" else "arch22", []).append(soc)
                    self.assertEqual(args.architectures, expected)
        for flags in ([], ["--all"]):
            self.assertEqual(BUILD.parse_arguments(flags).soc_list, ",".join(socs))
            self.assertEqual(BUILD.parse_arguments([*flags, "--soc-list", " ascend950 , ascend910_93 "]).soc_list,
                             "ascend950,ascend910_93")
        for value in ("ascend950,ascend950", "", ",ascend950", "unknown", "ascend 950"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                BUILD.parse_arguments(["--soc-list", value])
            self.assertEqual(error.exception.code, 2)

    def test_device_ub_table_uses_platform_identity(self):
        """Use full INI identities and omit unsupported, incomplete and conflicting rows."""
        directory = self.root / "aarch64-linux/data/platform_config"
        rows = (
            ("Ascend910B2", "Ascend910B", 2201, 196608),
            ("Ascend910_9382", "Ascend910_93", 2201, 196608),
            ("Ascend950PR_9599", "Ascend950", 3510, 253952),
            ("Ascend950DT_9581", "Ascend950", 3510, 253952),
            ("Ascend910B", "Ascend910", 1001, 262144),
            ("Ascend310B1", "Ascend310B", 3002, 253952),
            ("Ascend910_9391", "Ascend910_93", 3510, 253952),
            ("Ascend910_9381", "Ascend910_93", 2201, 0),
            ("Ascend910B3", "Ascend910B", 2201, 196608),
            ("Ascend910B3", "Ascend910B", 2201, 262144),
        )
        for index, (name, series, arch, size) in enumerate(rows):
            write(directory / f"{index}.ini", f"[version]\nSoC_version={name}\nShort_SoC_version={series}\n"
                  f"NpuArch={arch}\n[AICoreSpec]\nub_size={size}\n")
        write(directory / "invalid.ini", "missing section\n")
        self.assertEqual(SOC_SELECTION.read_device_ub_bytes(self.root, "aarch64"), {
            "2201": {"ascend910b2": 196608, "ascend910_9382": 196608},
            "3510": {"ascend950pr_9599": 253952, "ascend950dt_9581": 253952},
        })
        self.assertEqual(SOC_SELECTION.read_device_ub_bytes(self.root, "x86_64"), {})

    def test_selected_guard_tracks_only_the_component_closure(self):
        """Unselected additions, edits and removals must not invalidate an in-flight build."""
        for name in ("setup.py", "MANIFEST.in", "build.sh", "requirements.txt"):
            write(self.root / name)
        selected = write(self.root / "operators/selected/native/main.cpp")
        guard = PUBLICATION.SourceGuard(self.root, ("selected",))
        other = write(self.root / "operators/other/component.toml")
        guard.check_source()
        other.write_text("unrelated")
        guard.check_source()
        other.unlink()
        guard.check_source()
        selected.write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Source inputs changed"):
            guard.check_source()

    def test_selected_matrix_preflight_without_unselected_sources(self):
        """Run the matrix preflight in a checkout containing only the selected operator."""
        project = self.root / "checkout"

        def ignore_outputs(directory: str, files: list[str]) -> set[str]:
            """Skip packaging outputs while retaining the SDK build package."""
            ignored = shutil.ignore_patterns("*.egg-info", "__pycache__", ".pytest_cache")(directory, files)
            if Path(directory) == ROOT / "sdk":
                ignored.update({"build", "dist"})
            return ignored

        for name in ("sdk", "packaging", "operators/mega_gate", "src"):
            shutil.copytree(ROOT / name, project / name, ignore=ignore_outputs)
        args = BUILD.parse_arguments(["--all", "--ops", "mega_gate", "--soc-list", "ascend950"])
        self.assertTrue(args.tests)
        run = BUILD.BuildContext(project, project / "build/native")
        run.directory.mkdir(parents=True, exist_ok=True)
        BUILD.check_sources(args, run)
        plan = json.loads((run.directory / "build-plan.json").read_text())
        self.assertEqual([item["name"] for item in plan["components"]], ["mega_gate"])
        (project / "operators/mega_gate/component.toml").unlink()
        with self.assertRaises((OSError, RuntimeError, subprocess.CalledProcessError)):
            BUILD.check_sources(args, run)

    def test_reject_private_sdk_calls_in_every_client_role(self):
        """New folders, CI commands, type stubs and runnable snippets share the public inventory."""
        check = runpy.run_path(str(ROOT / "scripts/clients.py"))["check_client"]
        api = json.loads((ROOT / "sdk/docs/api.json").read_text())
        probes = {
            "future/consumer.py": "from hyper_multicore.runtime import require_multicore_environment",
            "api.pyi": "from hyper_multicore.scheduler.runtime import grouped_matmul_group_list_capacity",
            "tools/private.py": "from hmc_sdk.contract.component import read_manifest",
            "examples/tester.py": "import hyper_multicore.runtime as r\nr.require_multicore_environment()",
            "example.py": "import hyper_multicore as h\ngetattr(h, '_loader')",
            ".github/workflows/x.yml": "run: python -c 'from hyper_multicore import _loader'",
            ".jenkins/check.sh": "python -c 'from hyper_multicore import _loader'",
            "deploy.sh": "python sdk/_build/prepare_dependencies.py",
            "x.md": "```diff\n+from hyper_multicore import _loader\n```",
            "deploy.py": "x=runpy.run_path('sdk/product.py')\nload=x['_load']",
            "dotted.py": "import hyper_multicore.runtime\nhyper_multicore.runtime.require_multicore_environment()",
            "dotted_sdk.py": "import sdk.product\nsdk.product.get('inspect_release')",
            "private_module.py": "import hmc_sdk.contract.component",
            "publish.py": "x=runpy.run_path('sdk/product.py')\nf=x.get('_load')",
            "workflow.py": "runpy.run_path(str(root / 'sdk' / '_build' / 'tools.py'))",
            "split.py": "x=runpy.run_path(str(root / 'sdk' / 'product.py'))\nx.get('_load')",
            "kernel.asc": '#include "hmc_sdk/runtime/unknown.h"',
        }
        for name, source in probes.items():
            with self.subTest(name=name):
                errors = []
                check(write(self.root / name, source), api, errors)
                self.assertTrue(errors, name)
        errors = []
        check(write(self.root / "user.py", "from hyper_multicore import MegaMoeExperts"), api, errors)
        check(write(self.root / "build.py", "from sdk.product import release_inputs"), api, errors)
        check(write(self.root / "guide.md", "[sources](../sdk/_build/)"), api, errors)
        check(write(self.root / "device.py", "import hyper_multicore.runtime\n"
                    "hyper_multicore.runtime.check_native_environment()"), api, errors)
        check(write(self.root / "release.py", "import sdk.product\nsdk.product.inspect_release(wheel)"), api, errors)
        check(write(self.root / "tool.py", "x=runpy.run_path('sdk/product.py')\nx.get('inspect_release')"), api, errors)
        check(write(self.root / "operator.py", "class Local:\n    _execution_binding = 3\n"
                    "assert Local()._execution_binding == 3"), api, errors, component=True)
        self.assertFalse(errors)

    def test_release_steps_use_the_trusted_catalog(self):
        """Both release jobs must resolve a full payload with no inherited build settings."""
        workflow = (ROOT / ".github/workflows/publish-pypi.yml").read_text()
        candidate = self.root / "candidate"
        for filename in ("packaging/frameworks.lock.json", "sdk/tools/frameworks.lock.json",
                         "sdk/third_party/manifests/dependencies.lock.json"):
            write(candidate / filename, (ROOT / filename).read_text())
        write(candidate / "sdk/product.py", "raise RuntimeError('Never import the candidate product')")
        git(candidate, "init", "-q")
        git(candidate, "add", ".")
        git(candidate, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--no-gpg-sign", "-qm", "candidate")
        revision = git(candidate, "rev-parse", "HEAD")
        for command in ("prepare", "verify"):
            step = workflow.split("run: python .github/scripts/pypi_wheels.py " + command)[0].rsplit("env:", 1)[1]
            env = {key: value for key, value in os.environ.items() if not key.startswith("HP_BUILD_")}
            for line in step.splitlines():
                key, _, value = line.strip().partition(": ")
                if key.startswith("HP_BUILD_") or key == "PYTHONPATH":
                    env[key] = value.replace("${{ github.workspace }}", str(ROOT))
            self.assertEqual(Path(env["HP_BUILD_PRODUCT_FILE"]), ROOT / "packaging/product.toml")
            self.assertEqual(Path(env["HP_BUILD_RELEASE_FILE"]), ROOT / "packaging/release.toml")
            subprocess.run([sys.executable, "-c", (
                "import json, sys; from pathlib import Path; from sdk import product; "
                "assert Path(product.__file__).resolve() == Path('sdk/product.py').resolve(); "
                "assert callable(product.inspect_release) and product.check_sources(['mega_gate']) > 0; "
                "root, sha, path = Path(sys.argv[1]), sys.argv[2], 'packaging/frameworks.lock.json'; "
                "identity, pairs = product.release_inputs(root, sha, path); "
                "expected = json.loads((root / path).read_text())['targets']; "
                "assert pairs == sorted((t['torch_version'], t['pta_build_version']) for t in expected); "
                "assert identity['build_commit'] == sha and 'torch' not in sys.modules"
            ), str(candidate), revision], env=env, cwd=ROOT, check=True)

    def test_deployment_metadata_has_logical_identities_only(self):
        """Do not ship compiler paths, resolver URLs or the environment of a cached vendor."""
        product = BUILD.full_product()
        private = {"cann_root": "/private/cann", "framework_locations": {"torch": "/private/lib"},
                   "framework_environment": {"installation": {"url": "file:///private/pip"}}}
        vendor = {"soc": "target", "reused": True, "origin": {
            "source_sha256": "abc", "build_commit": "rev", "environment": {"PATH": "/private/bin"}}}
        record = {**private, "torch_so": "adapters/a/lib.so"}
        info = {**private, "variants": [record], "architectures": {"arch": {"install_root": "/private/sdk"}},
                "vendor_sources": [vendor]}
        result = ARTIFACTS.deployment_metadata(info, product)
        self.assertNotIn("/private", json.dumps(result))
        self.assertEqual(result["product"]["components"], list(product.components))
        self.assertEqual(result["product"]["sdk_api"], "1")
        self.assertEqual(result["variants"][0]["torch_so"], record["torch_so"])
        self.assertEqual(result["vendor_sources"][0]["origin"]["source_sha256"], "abc")
        self.assertEqual(info["variants"][0]["cann_root"], "/private/cann")
        result["product"]["components"] = []
        with self.assertRaises(ValueError):
            ARTIFACTS.from_metadata(result)

    def test_operator_inputs_contribute_to_product_identity(self):
        """Headers included by host APIs and packaged presets must invalidate the product fingerprint."""
        for name in ("setup.py", "MANIFEST.in", "build.sh", "requirements.txt"):
            write(self.root / name)
        guard = PUBLICATION.SourceGuard(self.root, ("example",))
        for name in ("native/op_host/shared.inc", "native/op_kernel/impl.inl", "native/op_kernel/shared.cuh",
                     "native/op_kernel/private.tpp", "native/lib/lookup", "python/modules/presets/plan.yaml"):
            before = guard.observe()[0]["source_sha256"]
            write(self.root / "operators/example" / name, "input")
            with self.subTest(name=name):
                self.assertNotEqual(guard.observe()[0]["source_sha256"], before)

    def test_implicit_guard_has_no_undeclared_component_inputs(self):
        """With no catalog, the default inventory belongs to the SDK alone."""
        with patch.dict(os.environ, {"HP_BUILD_PRODUCT_FILE": ""}):
            guard = PUBLICATION.SourceGuard(self.root)
            write(self.root / "operators/unselected/build.py")
            guard.check_source()
            write(self.root / "sdk/product.py")
            with self.assertRaises(RuntimeError):
                guard.check_source()

    def test_native_test_changes_update_identity_and_stop_publication(self):
        """Freeze the contents and membership of the compiled SHMEM test sources."""
        for name in ("setup.py", "MANIFEST.in", "build.sh", "requirements.txt"):
            write(self.root / name)
        sources = self.root / "sdk/primitives/communication/tests"
        for name in ("native_config_test.cpp", "native_device_identity_test.cpp", "native_log_test.cpp"):
            path = write(sources / name, "original")
            guard = PUBLICATION.SourceGuard(self.root)
            before = guard.frozen[0]["source_sha256"]
            guard.check_source()
            path.write_text("changed")
            with self.subTest(source=name):
                self.assertNotEqual(guard.observe()[0]["source_sha256"], before)
                with self.assertRaises(RuntimeError):
                    guard.check_source()
        added = sources / "additional_test.cpp"
        for operation in ("add", "remove"):
            guard = PUBLICATION.SourceGuard(self.root)
            before = guard.frozen[0]["source_sha256"]
            if operation == "add":
                write(added)
            else:
                added.unlink()
            with self.subTest(operation=operation):
                self.assertNotEqual(guard.observe()[0]["source_sha256"], before)
                with self.assertRaises(RuntimeError):
                    guard.check_source()

    def test_invalid_arguments_leave_outputs_and_tools_untouched(self):
        """Each distinct validator must reject bad arguments before cleanup or tools."""
        root = self.root / "repo"
        for name in ("build.sh", "packaging/product.toml", "packaging/release.toml", "sdk/build.sh", "sdk/product.py",
                     "sdk/primitives/communication/build.sh", "sdk/tools/cann_version.sh",
                     "sdk/runtime/python/_native_manifest.py"):
            write(root / name, (ROOT / name).read_text())
        shutil.copytree(ROOT / "sdk/_build", root / "sdk/_build",
                        ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("dist/previous.whl", "build/stage/hyper_multicore/library.so",
                     "build/native/logs/build.log", "build/native/logs/tools.log", "build/native/logs/stages.json",
                     f"build/native/common/{os.uname().machine}/work/input",
                     f"build/native/common/{os.uname().machine}/payload/shmem/lib/previous.so"):
            write(root / name)
        tools = self.root / "tools"
        for name in ("cmake", "gcc", "g++", "bisheng", "git"):
            write(tools / name, '#!/bin/sh\necho called >> "$TOOL_CALLS"\nexit 99\n').chmod(0o755)
        env = {key: value for key, value in os.environ.items() if not key.startswith("HP_")}
        env.update(PYTHON_BIN=sys.executable, PYTHONDONTWRITEBYTECODE="1",
                   PATH=str(tools) + os.pathsep + os.environ["PATH"], TOOL_CALLS=str(self.root / "calls"))
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        for entry, stage in (("build.sh", ""), ("sdk/build.sh", "common"),
                             ("sdk/primitives/communication/build.sh", "")):
            for arguments in (["--soc-list", "ascend950,unknown"], ["--jobs", "0"]):
                with self.subTest(entry=entry, arguments=arguments):
                    result = subprocess.run(["bash", str(root / entry), "--clean", *arguments], cwd=root,
                                            env={**env, "HP_NATIVE_STAGE": stage}, capture_output=True, text=True,
                                            check=False)
                    expected = 2 if entry == "build.sh" or arguments[0] == "--jobs" else 10
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    if entry == "build.sh":
                        self.assertIn("error:", result.stderr)
                    self.assertEqual({p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()},
                                     before)
                    self.assertFalse(Path(env["TOOL_CALLS"]).exists())
                    self.assertFalse((root / "build/native/.build.lock").exists())

    def test_header_export_applies_overlays_and_target_patches(self):
        """File and directory exports must come from the exact same provider closure."""
        def _export(source, target, commit, paths):
            self.assertEqual((source, commit), (self.root / "base/src", "test") if paths == ("include/extra",)
                             else (self.root / "bundle/src", "test"))
            for path in paths:
                write(target / path / "file.h", "before\n")

        adapter = write(self.root / "header.patch", "--- a/include/extra/file.h\n+++ b/include/extra/file.h\n"
                        "@@ -1 +1 @@\n-before\n+after\n")
        pins = {
            "base": {"spec": {"lock": "base", "paths": ["include/extra"]}, "commit": "test"},
            "bundle": {"spec": {"lock": "bundle", "paths": ["include/core"], "overlay": ["base"],
                                "exports": {"tree": "include", "file": "include/extra/file.h"}},
                       "patches": [{"path": str(adapter), "sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
                                    "architectures": ["arch35"]}], "commit": "test"},
        }
        with (patch.object(ASSEMBLY.deps, "verify_git_dependency"),
              patch.object(ASSEMBLY, "_export_git_tree", _export)):
            for arch, expected in (("arch22", "before"), ("arch35", "after")):
                root = self.root / arch
                ASSEMBLY.export_headers(pins, self.root, "bundle.tree", root / "tree", arch=arch)
                ASSEMBLY.export_headers(pins, self.root, "bundle.file", root / "file.h", arch=arch)
                self.assertEqual((root / "tree/extra/file.h").read_bytes(), (root / "file.h").read_bytes())
                self.assertEqual((root / "file.h").read_text().strip(), expected)

    def test_python_dependencies_belong_to_selected_components(self):
        """A local client can use YAML while an unrelated communication client need not."""
        recipes = {"local": {"python_dependencies": ["PyYAML>=6.0"]}, "comm": {}}
        products = BOOTSTRAP.load_module("products")
        with patch.object(products, "recipe", side_effect=recipes.__getitem__):
            self.assertEqual(products.Product(("comm",)).python_dependencies, [])
            self.assertEqual(products.Product(("local", "comm")).python_dependencies, ["PyYAML>=6.0"])
            recipes["comm"]["python_dependencies"] = "PyYAML"
            with self.assertRaisesRegex(ValueError, "python_dependencies"):
                _ = products.Product(("comm",)).python_dependencies

    def _hook_product(self, names):
        """Make two trusted plugins which intentionally use identical local names."""
        for name in names:
            write(self.root / name / "component.toml", 'programs = []\n')
            write(self.root / name / "product.toml",
                  'build_hook = "plugin.py"\nwrapper = "wrapper"\nsymbols = []\nschemas = []\n')
            write(self.root / name / "plugin.py", f"""
def torch_definitions(ctx):
    return ["-DBLOCK_SIZE={16 if name == 'first' else 64}", "-DARCH_LIST=22;35"]

def shared_host(ctx):
    ctx.host_output.mkdir(exist_ok=True, parents=True)
    (ctx.host_output / "helper.txt").write_text("{name}")
""")
        return BUILD.Product(names)

    def test_capabilities_follow_owner_communication_targets(self):
        """Another owner's transport cannot enable a feature on a local-only backend."""
        products = BOOTSTRAP.load_module("products")
        targets = ("arch22", "arch35")
        sdks = {arch: {"npu_arch": int(arch[-2:]), "sdk_soc_type": arch, "soc_list": [arch],
                       "kernel_root": "kernels", "shmem_root": arch, "install_root": str(self.root)}
                for arch in targets}
        with patch.object(products, "OPERATORS", self.root):
            for names in (("first",), ("first", "second"), ("second", "first")):
                args = SimpleNamespace(product=self._hook_product(names), soc_list="ascend910_93,ascend950")
                write(self.root / "first/component.toml",
                      'targets = ["arch22", "arch35"]\n[[programs]]\ntargets = ["arch22"]\nrequires = ["shmem"]\n'
                      '[[programs]]\ntargets = ["arch35"]\n')
                write(self.root / "first/plugin.py", 'def capabilities(backend, socs): return {"feature": True}\n')
                write(self.root / "second/component.toml", 'requires = ["shmem"]\nprograms = []\n')
                active = args.product.communication_targets(sdks)
                context = BUILD._hook_context(  # pylint: disable=protected-access
                    "first", Path(sys.executable), args, None, self.root / "work", active, {})
                inventory = BUILD._backend_inventory(args, active)  # pylint: disable=protected-access
                self.assertEqual([target.backend for target in context.targets], ["arch22"])
                self.assertEqual(set(inventory), set(targets[:len(names)]))
                self.assertEqual(inventory["arch22"]["capabilities"], {"feature": True})
                self.assertNotIn("capabilities", inventory.get("arch35", {}))

    def test_external_product_identity(self):
        """Readable labels can normalize identically without collapsing different wheels."""
        products = BOOTSTRAP.load_module("products")
        with patch.object(products, "OPERATORS", self.root):
            for name in ("alpha", "beta", "alpha_beta"):
                write(self.root / name / "component.toml",
                      f'namespace = "example"\nname = "{name}"\nversion = "1"\n')
                write(self.root / name / "product.toml", 'wrapper = "run"\nsymbols = ["run"]\nschemas = []\n')
            version = products.select("alpha,beta").version("1.0+pt.2")
            self.assertEqual(version, products.select("beta,alpha").version("1.0+pt.2"))
            self.assertNotEqual(version, products.select("alpha_beta").version("1.0+pt.2"))
            write(self.root / "alpha/component.toml", 'namespace = "other"\nname = "alpha"\nversion = "1"\n')
            self.assertNotEqual(version, products.select("alpha,beta").version("1.0+pt.2"))

    def test_host_hook_collision(self):
        """Both orders must fail before a previous contribution can be overwritten."""
        products = BOOTSTRAP.load_module("products")
        run = SimpleNamespace(isolated=False)
        with (patch.object(products, "OPERATORS", self.root),
              patch.object(BUILD, "adapter_environment", return_value={})):
            for names in (("first", "second"), ("second", "first")):
                common = self.root / names[0] / "work/payload"
                args = SimpleNamespace(soc_list="ascend950", product=self._hook_product(names))
                with self.assertRaisesRegex(ValueError, "helper.txt"):
                    BUILD.build_shared_host(Path(sys.executable), "aarch64", args, run, common)
                self.assertEqual((common / "host/helper.txt").read_text(), names[0])

    def test_torch_hooks_keep_local_definitions(self):
        """Observe the real CMake target properties after applying both private extensions."""
        products = BOOTSTRAP.load_module("products")
        run = SimpleNamespace(isolated=False)
        with (patch.object(products, "OPERATORS", self.root),
              patch.object(BUILD, "adapter_environment", return_value={})):
            for names in (("first",), ("second",), ("first", "second"), ("second", "first")):
                work = self.root / "-".join(names)
                args = SimpleNamespace(soc_list="ascend950", product=self._hook_product(names))
                definitions = BUILD.torch_definitions(Path(sys.executable), args, run, work / "payload", {}, {})
                write(work / "unit.cpp", "// target fixture")
                write(work / "extension.cmake", """
if(NOT "${ARCH_LIST}" STREQUAL "22;35")
    message(FATAL_ERROR "lost list definition")
endif()
target_compile_definitions(${HP_TORCH_TARGET} PRIVATE BLOCK_SIZE=${BLOCK_SIZE})
""")
                write(work / "CMakeLists.txt", f"""
cmake_minimum_required(VERSION 3.18)
project(private_definitions CXX)
include("{ROOT}/sdk/cmake/torch_compat.cmake")
add_library(hyper_multicore_torch SHARED unit.cpp)
foreach(owner {' '.join(names)})
    set(HP_TORCH_TARGET hp_torch_${{owner}})
    add_library(${{HP_TORCH_TARGET}} OBJECT unit.cpp)
    hp_apply_torch_extension("${{owner}}" "${{CMAKE_CURRENT_SOURCE_DIR}}/extension.cmake")
    get_property(actual TARGET ${{HP_TORCH_TARGET}} PROPERTY COMPILE_DEFINITIONS)
    file(WRITE "${{CMAKE_CURRENT_BINARY_DIR}}/${{owner}}.txt" "${{actual}}")
endforeach()
""")
                subprocess.run(["cmake", "-S", str(work), "-B", str(work / "out"), *definitions],
                               check=True, capture_output=True)
                for owner in names:
                    self.assertEqual((work / f"out/{owner}.txt").read_text(),
                                     "BLOCK_SIZE=16" if owner == "first" else "BLOCK_SIZE=64")

    def test_hook_context_is_scoped_to_its_component(self) -> None:
        """A combined build cannot lend another component its providers or export workspace."""
        args = BUILD.parse_arguments(["--soc-list", "ascend950"])
        sdks = {"arch35": {"shmem_root": "relocated", "npu_arch": 3510, "install_root": str(self.root)}}
        exports = []

        def _context(name):
            return BUILD._hook_context(  # pylint: disable=protected-access
                name, Path(sys.executable), args, _HandoffCommands({}), self.root / "payload", sdks, {},
                export=lambda asset, path, arch: exports.append((asset, path, arch)))

        local = _context("mega_gate")
        owner = _context("mega_moe")
        public = sys.modules["hmc_sdk.build.context"]
        self.assertIsInstance(owner, public.NativeBuildContext)
        self.assertIsInstance(owner.targets[0], public.CommunicationTarget)
        self.assertFalse(local.targets)
        self.assertEqual(owner.targets[0].device_output, owner.workspace / "device/arch35")
        self.assertEqual(owner.targets[0].libraries, ("hyper_multicore_shmem", "hyper_multicore_shmem_utils"))
        asset = "token_permute.forward"
        with self.assertRaisesRegex(ValueError, "Undeclared provider"):
            local.export_headers(asset, local.workspace / "headers")
        with self.assertRaisesRegex(ValueError, "outside component workspace"):
            owner.export_headers(asset, local.workspace / "headers")
        with self.assertRaisesRegex(ValueError, "Undeclared provider"):
            owner.export_headers(asset, owner.workspace / "headers", backend="arch22")
        owner.export_headers(asset, owner.workspace / "headers")
        self.assertEqual(exports, [(asset, owner.workspace / "headers", "arch35")])

    def test_multi_target_header_identity(self):
        """Two-argument exports remain valid only for target-independent results."""
        def _export(asset, path, *, arch):
            if asset == "gmm.kernel":
                path.mkdir()
                (path / "value.h").write_text("shared", encoding="utf-8")
            else:
                path.write_text(arch, encoding="utf-8")

        args = BUILD.parse_arguments(["--soc-list", "ascend910_93,ascend950"])
        ctx = BUILD._hook_context(  # pylint: disable=protected-access
            "mega_moe", Path(sys.executable), args, _HandoffCommands({}), self.root / "payload", {}, {},
            export=_export)
        directory = ctx.workspace / "common/gmm"
        ctx.export_headers("gmm.kernel", directory)
        self.assertEqual((directory / "value.h").read_text(encoding="utf-8"), "shared")
        header = ctx.workspace / "grad.h"
        with self.assertRaisesRegex(ValueError, "Specify backend"):
            ctx.export_headers("permute_grad.kernel", header)
        self.assertFalse(header.exists())
        ctx.export_headers("permute_grad.kernel", header, backend="arch22")
        self.assertEqual(header.read_text(encoding="utf-8"), "arch22")

    def test_isolated_planner_probe(self):
        """The adapter can check the host ABI before the training package exists."""
        planner_root = ROOT / "operators/mega_moe/python/hot_replica"
        subprocess.run([
            sys.executable, "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from planner.receive import load_replica_planner; "
            "assert callable(load_replica_planner) and 'hyper_multicore' not in sys.modules",
            str(planner_root),
        ], check=True, cwd=self.root)

    def _assert_replica_artifacts(self, commands, record, sdks, common):
        """Check HotReplica common, adapter, and planner artifacts."""
        replica_calls = [call for call in commands.calls if "--phase" in call
                         and any(str(value).endswith("/mega_moe/build_replica.py") for value in call)]
        targets = {"arch22": ("ascend910_93", "hot_replica", "2201"),
                   "arch35": ("ascend950", "hot_replica_bf16_arch35", "3510")}
        expected = [(backend, target) for backend, target in targets.items()
                    if target[0] in sdks.get(backend, {}).get("soc_list", ())]
        phases = [call[call.index("--phase") + 1] for call in replica_calls]
        self.assertEqual(phases.count("common"), len(expected))
        self.assertEqual(phases.count("adapter"), len(expected))
        self.assertEqual(phases.count("planner"), bool(expected))
        for backend, (soc, key, arch) in expected:
            self.assertEqual(record[key]["soc"], soc)
            self.assertEqual(record[key]["planner"], "host/_replica_host.so")
            device = common.parent / "extensions/mega_moe/device" / backend / "hot_replica"
            common_call = next(call for call in replica_calls if "--npu-arch" in call and str(device) in call)
            self.assertEqual(common_call[common_call.index("--npu-arch") + 1], arch)
            adapter = next(call for call in replica_calls if "--device-root" in call and str(device) in call)
            self.assertEqual(adapter[adapter.index("--cxx-standard") + 1], "20")
            self._assert_link_libraries(common_call, adapter)

    def _assert_link_libraries(self, *commands):
        """Device and adapter commands use the communication target's ordered libraries."""
        for call in commands:
            self.assertEqual(call[call.index("--libraries") + 1:],
                             ["hyper_multicore_shmem", "hyper_multicore_shmem_utils"])

    def _assert_framework_artifacts(self, commands, record, sdks, common):
        """Check per-framework outputs and the common HotReplica handoff."""
        configured = [call for call in commands.calls if call[:2] == ["cmake", "-S"]]
        self.assertEqual(len(configured), 1 + len(sdks))
        self.assertEqual(set(record["shmem_so"]), set(sdks))
        self.assertEqual(record["id"], "pt2.12.0-pta2.12.0.post3-ffffffffffff")
        self.assertIn(record["id"], record["torch_so"])
        self._assert_replica_artifacts(commands, record, sdks, common)
        for backend in sdks:
            flag = "-DHP_SHMEM_SOC_TYPE=" + sdks[backend]["sdk_soc_type"]
            binding = next(call for call in configured if flag in call)
            self.assertIn(f"-DSHMEM_OPS_LIB={common}/shmem/lib/{backend}/libhyper_multicore_shmem_ops.so",
                          binding)

    @patch.object(ASSEMBLY, "export_headers", lambda pins, cache, name, target, arch:
                  target.mkdir(parents=True, exist_ok=True))
    def test_backend_handoff_reaches_bindings_and_rejects_mismatch(self):
        """Share Torch once and compile every requested binding against its own SDK."""
        previous_common = None
        for socs, mismatch in (("ascend910b,ascend910_93,ascend950", False),
                               ("ascend910_93", False), ("ascend950", False),
                               ("ascend950", True)):
            args = BUILD.parse_arguments(["--soc-list", socs, "--jobs", "1"])
            handoff = {name: {"install_root": str(self.root / name),
                              "sdk_soc_type": BUILD.ARCHITECTURES[name]["sdk_soc_type"],
                              "soc_list": selected, "toolchain_key": "fixture"}
                       for name, selected in args.architectures.items()}
            if mismatch:
                handoff["arch35"]["sdk_soc_type"] = "Ascend910B"
            commands = _HandoffCommands(handoff)
            run = SimpleNamespace(commands=commands, events=[], isolated=False, root=ROOT, directory=self.root)
            identity = {"torch_release": "2.12.0", "pta_release": "2.12.0", "cann_version": "test",
                        "python_abi": "cp310", "host_arch": "aarch64", "torch_version": "2.12.0",
                        "pta_version": "2.12.0.post3", "torch_cxx11_abi": True,
                        "build_fingerprint": "f" * 64, "source_sha256": "f" * 64, "build_commit": "fixture"}
            with self.subTest(socs=socs, mismatch=mismatch), \
                    patch.multiple(BUILD, ROOT=self.root, NATIVE=self.root / "native", _source_identity=lambda *_: {},
                                   adapter_environment=lambda *a, **kw: {}, validate_elf=lambda *a: None,
                                   load_backend=lambda *a: None), \
                    patch.object(FRAMEWORK, "cann_tool_environment", return_value={}):
                if mismatch:
                    with self.assertRaises(ValueError):
                        BUILD.build_common(args, run, Path(sys.executable), [identity])
                    continue
                common, sdks = BUILD.build_common(args, run, Path(sys.executable), [identity])
                self.assertEqual(common, self.root / "native/common" / os.uname().machine / "payload")
                if previous_common is not None:
                    self.assertEqual(common, previous_common)
                    self.assertFalse((common / "stale-selection").exists())
                write(common / "stale-selection")
                previous_common = common
                BUILD.build_shared_host(Path(sys.executable), identity["host_arch"], args, run, common)
                _, record = BUILD.build_framework(Path(sys.executable), identity, common, sdks, args, run)
                self._assert_framework_artifacts(commands, record, sdks, common)
                if len(sdks) == 2:
                    commands.calls.clear()
                    commands.fail_vendor = True
                    with self.assertRaises(RuntimeError):
                        BUILD.build_common(args, run, Path(sys.executable), [identity])
                    self.assertFalse(any("merge" in call for call in commands.calls))

    def test_vendor_schedule_overlaps_misses_with_bounded_jobs(self):
        """Compile only misses, share the job budget and leave serial builds fully funded."""
        def check_schedule(pending: list[str], jobs: int, expected: list[int]) -> None:
            """Check one schedule's tasks, quotas and isolated environments."""
            started = {arch: threading.Event() for arch in pending}
            calls = []
            lock = threading.Lock()

            def execute(command: list[str], **kwargs: Any) -> None:
                """Wait for the other task only when both have a concurrent budget."""
                arch = command[command.index("--arch") + 1]
                with lock:
                    calls.append((arch, int(command[-1]), kwargs["env"]))
                started[arch].set()
                if len(pending) == 2 and jobs >= 4:
                    self.assertTrue(all(event.wait(2) for event in started.values()))

            execute.add_event = lambda _: None
            execute.scope = lambda _: nullcontext()
            run = SimpleNamespace(commands=execute)
            env = {"SDK_HANDOFF": "shared"}
            BUILD.build_vendors(["vendor"], pending, jobs, run, env)
            self.assertEqual(sorted((arch, budget) for arch, budget, _ in calls),
                             sorted(zip(pending, expected)))
            self.assertTrue(all(selected == env and selected is not env for _, _, selected in calls))

        for pending, jobs, expected in ((["arch22", "arch35"], 9, [5, 4]),
                                         (["arch22", "arch35"], 3, [3, 3]),
                                         (["arch35"], 9, [9]), ([], 9, [])):
            with self.subTest(pending=pending, jobs=jobs):
                check_schedule(pending, jobs, expected)

    def test_vendor_failure_stops_other_architecture(self):
        """A failed architecture terminates its peer and preserves the initiating failure."""
        script = write(self.root / "vendor.py", '''import os, sys, time
from pathlib import Path
arch = sys.argv[sys.argv.index("--arch") + 1]
root = Path(__file__).parent
print("COMPILER_PROGRESS", flush=True)
(root / arch).write_text(str(os.getpid()))
deadline = time.monotonic() + 3
while not all((root / name).exists() for name in ("arch22", "arch35")):
    if time.monotonic() > deadline:
        sys.exit(8)
    time.sleep(0.01)
if arch == "arch35":
    sys.exit(7)
time.sleep(30)
''')
        commands = BUILD.CONSOLE.Commands(self.root / "logs", root=self.root)
        terminal = io.StringIO()
        try:
            with redirect_stdout(terminal), self.assertRaises(RuntimeError) as failure:
                BUILD.build_vendors([sys.executable, str(script)], ["arch22", "arch35"],
                                    4, SimpleNamespace(commands=commands), os.environ.copy())
            self.assertTrue(commands.cancelled.is_set())
            self.assertIs(commands.failure, failure.exception)
            self.assertTrue(any(event.get("exit_code") == 7 for event in commands.events))
            pid = int((self.root / "arch22").read_text())
            self.assertFalse(Path(f"/proc/{pid}").exists())
            lines = [line for line in terminal.getvalue().splitlines() if "COMPILER_PROGRESS" in line]
            self.assertEqual(len(lines), 2)
            for arch in ("arch22", "arch35"):
                self.assertTrue(any(line.startswith("[") and arch in line.partition("]")[0] for line in lines))
        finally:
            commands.cancel(RuntimeError("test cleanup"))

    def test_captured_stdout_preserves_live_stderr(self):
        """Display stderr before child exit while returning machine stdout without echoing it."""
        ready = self.root / "progress-seen"
        terminal = io.StringIO()
        original_write = terminal.write

        def display(text: str) -> int:
            """Acknowledge progress through the same output stream the user sees."""
            count = original_write(text)
            if "SDK_PROGRESS" in text:
                ready.touch()
            return count

        script = '''import json, sys, time
from pathlib import Path
print(json.dumps({"machine_value": 42}), flush=True)
print("SDK_PROGRESS", file=sys.stderr, flush=True)
deadline = time.monotonic() + 3
while not Path(sys.argv[1]).exists():
    if time.monotonic() > deadline:
        sys.exit(2)
    time.sleep(0.01)
'''
        commands = BUILD.CONSOLE.Commands(self.root / "logs", root=self.root)
        with redirect_stdout(terminal), patch.object(terminal, "write", side_effect=display):
            result = commands([sys.executable, "-c", script, str(ready)], label="common-prepare", capture=True)
        self.assertEqual(json.loads(result), {"machine_value": 42})
        self.assertIn("SDK_PROGRESS", terminal.getvalue())
        self.assertNotIn("machine_value", terminal.getvalue())
        raw = commands.log.read_text(encoding="utf-8")
        self.assertEqual(raw.count("SDK_PROGRESS"), 1)
        self.assertEqual(raw.count("machine_value"), 1)

    def test_activation_checks_backends_without_exporting_sdk_search_paths(self):
        """Activation requires all packaged SDKs while only the vendor enters global lookup."""
        payload = self.root / "payload"
        script = write(payload / "lib/set_env.bash", (ROOT / "sdk/set_env.bash").read_text())
        op_api = write(payload / "lib/vendors/hyper_multicore_nn/op_api/lib/libcust_opapi.so")
        backends = {name: {"shmem_root": f"shmem/lib/{name}"} for name in ("arch22", "arch35")}
        for backend in backends.values():
            for name in ("libhyper_multicore_shmem_ops.so", "shmem/libhyper_multicore_shmem.so"):
                write(payload / backend["shmem_root"] / name)
        write(payload / "adapters/manifest.json", json.dumps({"schema_version": 2, "architectures": backends}))
        command = ["bash", "-euc", 'source "$1"; printf "%s\\n" "$LD_LIBRARY_PATH"', "activation", str(script)]
        environment = {**os.environ, "LD_LIBRARY_PATH": "/existing"}
        result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), str(op_api.parent) + ":/existing")
        (payload / "shmem/lib/arch35/shmem/libhyper_multicore_shmem.so").unlink()
        result = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HP-NATIVE-PAYLOAD-MISSING", result.stderr)

    def _sdk_fixture(self, directory):
        """Use real locked Git objects and recording tools in an isolated SDK project."""
        project, shmem, source = (directory / name for name in ("project", "shmem", "custom-json"))
        for repository in (shmem, source):
            repository.mkdir(parents=True)
            git(repository, "init", "-q")
            git(repository, "config", "user.name", "SDK Test")
            git(repository, "config", "user.email", "sdk-test@example.invalid")
            git(repository, "config", "commit.gpgsign", "false")
        write(shmem / "CMakeLists.txt", "project(test)")
        write(shmem / "src/input.cpp")
        git(shmem, "add", ".")
        git(shmem, "commit", "-qm", "SDK")
        header = write(source / "single_include/nlohmann/json.hpp", "locked A\n")
        git(source, "add", ".")
        git(source, "commit", "-qm", "A")
        pinned = git(source, "rev-parse", "HEAD")
        header.write_text("current B\n")
        git(source, "commit", "-qam", "B")
        dependencies = {"shmem": {"source_dir": str(shmem), "commit": git(shmem, "rev-parse", "HEAD")},
                        "nlohmann_json": {"source_dir": str(source), "commit": pinned}}
        lock = write(project / "sdk/third_party/manifests/dependencies.lock.json",
                     json.dumps({"components": {"multicore": dependencies}}))
        write(project / "sdk/_build/prepare_dependencies.py",
              "import json, os, sys\n"
              "name = sys.argv[sys.argv.index('--dependency') + 1]\n"
              "if name == 'nlohmann_json' and os.environ.get('FAIL_JSON'): raise SystemExit(7)\n"
              f"print(json.dumps({dependencies!r}))\n")
        for name in ("sdk/cmake/hardening.cmake",
                     "sdk/primitives/communication/cmake/shmem_wrapper/CMakeLists.txt"):
            write(project / name)
        for name in ("sdk/primitives/communication/_build/shmem_sdk.sh", "sdk/_build/soc_selection.py"):
            write(project / name, (ROOT / name).read_text())
        for name in ("__init__.py", "_hyper_multicore_bootstrap.py", "build_workspace.py",
                     "build_utils.py", "command_runner.py"):
            relative = "sdk/_build/" + name
            write(project / relative, (ROOT / relative).read_text())
        tools = directory / "tools"
        for name in ("bisheng", "cmake", "gcc", "g++"):
            write(tools / name, '#!/bin/sh\nprintf "%s\\n" "$*" >> "$TOOL_CALLS"\n').chmod(0o755)
        cann = directory / "cann"
        cann.mkdir()
        env = {key: value for key, value in os.environ.items() if not key.startswith("HP_")}
        env.update(PATH=str(tools) + os.pathsep + os.environ["PATH"], PYTHON_BIN=sys.executable,
                   ASCEND_HOME_PATH=str(cann), TOOL_CALLS=str(directory / "calls"))
        return SimpleNamespace(project=project, source=source, lock=lock, env=env)

    def _prepare_sdk(self, fixture, soc):
        """Execute SDK preparation without invoking the compiler or CMake."""
        result = subprocess.run(
            ["bash", "-euc", 'source "$1"; hp_prepare_shmem_sdk "$2" "$3" 1; '
             'printf "BACKEND=%s\\nKEY=%s\\n" "$HP_SHMEM_SOC_TYPE" "$HP_SHMEM_TOOLCHAIN_KEY"', "sdk-test",
             str(fixture.project / "sdk/primitives/communication/_build/shmem_sdk.sh"), str(fixture.project), soc],
            env=fixture.env, capture_output=True, text=True, check=False)
        return result

    def test_sdk_exports_locked_json_without_changing_source(self):
        """The 950 SDK must use the returned locked object rather than source HEAD."""
        fixture = self._sdk_fixture(self.root)
        head = git(fixture.source, "rev-parse", "HEAD")
        result = self._prepare_sdk(fixture, "ascend950")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        workspace = fixture.project / "build/native/sdk" / os.uname().machine / "arch35"
        header = workspace / "shmem-source/3rdparty/json/single_include/nlohmann/json.hpp"
        self.assertEqual(header.read_text(), "locked A\n")
        self.assertEqual(git(fixture.source, "rev-parse", "HEAD"), head)
        self.assertEqual(git(fixture.source, "status", "--porcelain"), "")
        self.assertEqual((fixture.source / "single_include/nlohmann/json.hpp").read_text(), "current B\n")
        self.assertIn("BACKEND=Ascend950", result.stdout)
        self.assertIn("-DSOC_TYPE=Ascend950", Path(fixture.env["TOOL_CALLS"]).read_text(encoding="utf-8"))
        stale = write(workspace / "previous-build/input")
        result = self._prepare_sdk(fixture, "ascend950")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(stale.exists())
        self.assertTrue((workspace / ".workspace.json").is_file())

    def test_sdk_workspace_rejects_unknown_and_redirected_data(self):
        """SDK preparation must reject unsafe roots before any compiler is called."""
        fixture = self._sdk_fixture(self.root)
        outside = write(self.root / "outside/toolchain/user.txt", "keep")
        unknown = write(self.root / "unknown/manual.txt", "keep")
        foreign = self.root / "foreign"
        WORKSPACE.claim_workspace(foreign, self.root / "other-checkout")
        foreign_data = write(foreign / "manual.txt", "keep")
        link = self.root / "redirected"
        link.symlink_to(outside.parent.parent, target_is_directory=True)
        for workspace in (unknown.parent, foreign, link, link / "nested/arch35"):
            with self.subTest(workspace=workspace):
                fixture.env["HP_SHMEM_WORK_ROOT"] = str(workspace)
                result = self._prepare_sdk(fixture, "ascend950")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SHMEM_WORKSPACE_INVALID", result.stdout)
                self.assertEqual(outside.read_text(), "keep")
                self.assertEqual(unknown.read_text(), "keep")
                self.assertEqual(foreign_data.read_text(), "keep")
                self.assertFalse(Path(fixture.env["TOOL_CALLS"]).exists())

    def test_shmem_stage_builds_only_sdk_and_ops_without_torch(self):
        """The SDK/ops entry must run without framework packages or binding compilation."""
        fixture = self._sdk_fixture(self.root)
        script = "sdk/primitives/communication/build.sh"
        write(fixture.project / script, (ROOT / script).read_text())
        tools = self.root / "tools"
        python = write(tools / "without-framework", f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
        python.chmod(0o755)
        cmake = write(tools / "cmake", '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["CMAKE_CALLS"], "a") as output:
    output.write(json.dumps(args) + "\\n")
if "-S" in args:
    work = Path(args[args.index("-B") + 1]); work.mkdir(parents=True, exist_ok=True)
    options = dict(a[2:].split("=", 1) for a in args if a.startswith("-D"))
    (work / "fixture.json").write_text(json.dumps(options))
elif "--install" in args:
    work = Path(args[1]); options = json.loads((work / "fixture.json").read_text())
    root = Path(args[args.index("--prefix") + 1]) if "--prefix" in args else Path(options["CMAKE_INSTALL_PREFIX"])
    if "HP_SHMEM_RESOURCE_ARCH" in options:
        root = root / "lib" / options["HP_SHMEM_RESOURCE_ARCH"]
        root.mkdir(parents=True, exist_ok=True)
        (root / "libhyper_multicore_shmem_ops.so").write_text("fixture")
        root = root / "shmem"
    root = root / "lib" if "--prefix" in args else root
    root.mkdir(parents=True, exist_ok=True)
    for name in ("libhyper_multicore_shmem.so", "libhyper_multicore_shmem_utils.so",
                 "aclshmem_bootstrap_uid.so", "aclshmem_bootstrap_config_store.so"):
        (root / name).write_text("fixture")
''')
        cmake.chmod(0o755)
        readelf = write(tools / "readelf",
                        '#!/bin/bash\necho " (SONAME) [$(basename "${!#}")]"\necho " 1 hpshmem_log"\n')
        readelf.chmod(0o755)
        common = fixture.project / "build/native/common" / os.uname().machine
        component = common / "payload"
        calls = self.root / "cmake-calls"
        result = subprocess.run(["bash", str(fixture.project / script), "--soc-list", "ascend950"],
                                env={**fixture.env, "PYTHON_BIN": str(python),
                                     "CMAKE_CALLS": str(calls)}, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        configurations = [json.loads(line) for line in calls.read_text().splitlines() if '"-S"' in line]
        self.assertEqual({args[args.index("-S") + 1] for args in configurations}, {
            str(fixture.project / "sdk/primitives/communication/cmake/shmem_wrapper"),
            str(fixture.project / "sdk/primitives/communication/ccsrc/ops")})
        self.assertTrue((component / "shmem/lib/arch35/libhyper_multicore_shmem_ops.so").is_file())
        handoff = json.loads((common / "sdk.json").read_text())["architectures"]["arch35"]
        sdk = fixture.project / "build/native/sdk" / os.uname().machine / "arch35"
        self.assertEqual(Path(handoff["install_root"]), sdk / "shmem-install")
        self.assertTrue((common / ".workspace.json").is_file())

    def test_shmem_cancellation_reaps_children_before_unlock(self):
        """Cancelling the SDK entry must stop its compiler before releasing the shared lock."""
        fixture = self._sdk_fixture(self.root)
        script = "sdk/primitives/communication/build.sh"
        write(fixture.project / script, (ROOT / script).read_text())
        pid_file = self.root / "compiler.pid"
        write(self.root / "tools/cmake", '''#!/usr/bin/env python3
import os, time
from pathlib import Path
pid = Path(os.environ["COMPILER_PID"])
temporary = pid.with_suffix(".tmp")
temporary.write_text(str(os.getpid()))
temporary.replace(pid)
time.sleep(30)
''').chmod(0o755)
        with (self.root / "cancel.log").open("w", encoding="utf-8") as output, subprocess.Popen(
            ["bash", str(fixture.project / script), "--soc-list", "ascend950"],
            env={**fixture.env, "COMPILER_PID": str(pid_file)},
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        ) as process:
            compiler_group = None
            try:
                deadline = time.monotonic() + 5
                while not pid_file.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(pid_file.exists(), "SDK build did not reach the compiler")
                compiler_pid = int(pid_file.read_text())
                compiler_group = os.getpgid(compiler_pid)
                with (fixture.project / "build/native/.build.lock").open("a+", encoding="utf-8") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    process.terminate()
                    self.assertEqual(process.wait(timeout=5), 130)
                    stat = Path(f"/proc/{compiler_pid}/stat")
                    try:
                        state = stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
                    except FileNotFoundError:
                        state = None
                    self.assertIn(state, (None, "Z"))
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                for group in {process.pid, compiler_group} - {None}:
                    try:
                        os.killpg(group, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=5)

    def test_sdk_dependency_failure_stops_before_compilation(self):
        """Both dependency preparation and locked-header export failures stop SDK builds."""
        for failure in ("prepare", "missing-header"):
            with self.subTest(failure=failure):
                fixture = self._sdk_fixture(self.root / failure)
                if failure == "prepare":
                    fixture.env["FAIL_JSON"] = "1"
                else:
                    helper = fixture.project / "sdk/_build/prepare_dependencies.py"
                    pinned = git(fixture.source, "rev-parse", "HEAD~")
                    git(fixture.source, "rm", "single_include/nlohmann/json.hpp")
                    git(fixture.source, "commit", "-qm", "no header")
                    helper.write_text(helper.read_text().replace(pinned, git(fixture.source, "rev-parse", "HEAD")))
                result = self._prepare_sdk(fixture, "ascend950")
                self.assertEqual(result.returncode, 6, result.stdout + result.stderr)
                calls = Path(fixture.env["TOOL_CALLS"]).read_text(encoding="utf-8").splitlines()
                self.assertFalse(any(call.startswith(("-S ", "--build ", "--install ")) for call in calls))

    def test_sdk_json_lock_changes_only_950_build_identity(self):
        """Only SDKs consuming JSON may depend on its lock record."""
        for soc, backend in (("ascend950", "Ascend950"), ("ascend910b", "Ascend910B")):
            with self.subTest(soc=soc):
                fixture = self._sdk_fixture(self.root / soc)
                first = self._prepare_sdk(fixture, soc)
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                record = json.loads(fixture.lock.read_text())
                record["components"]["multicore"]["nlohmann_json"]["version"] = "new identity"
                fixture.lock.write_text(json.dumps(record))
                if soc == "ascend910b":
                    fixture.env["FAIL_JSON"] = "1"
                second = self._prepare_sdk(fixture, soc)
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                first_key = next(line for line in first.stdout.splitlines() if line.startswith("KEY="))
                second_key = next(line for line in second.stdout.splitlines() if line.startswith("KEY="))
                self.assertEqual(first_key != second_key, soc == "ascend950")
                self.assertIn(f"BACKEND={backend}", second.stdout)
                self.assertIn(f"-DSOC_TYPE={backend}", Path(fixture.env["TOOL_CALLS"]).read_text(encoding="utf-8"))

    def vendor_fixture(self, compile_soc: str, series: list[str]) -> Path:
        """Build a complete target inventory with shared host fixtures."""
        vendor = self.root / compile_soc / "hyper_multicore_nn"
        for name in ("op_api/lib/libcust_opapi.so", "op_impl/ai_core/tbe/op_tiling/liboptiling.so",
                     "op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so",
                     "op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so"):
            write(vendor / name)
        tbe = vendor / "op_impl/ai_core/tbe"
        for soc in series:
            write(tbe / f"config/{soc}/aic-{soc}-ops-info.json", "{}")
        index = {}
        arch = SOC_SELECTION.SOC_ARCHITECTURES[compile_soc]
        for operator in sorted(BUILD.full_product().kernels_for(arch)):
            relative = f"{compile_soc}/{operator}/kernel"
            write(tbe / f"kernel/{relative}.o")
            write(tbe / f"kernel/{relative}.json", "{}")
            write(tbe / f"kernel/config/{compile_soc}/{operator}.json", json.dumps({
                "binList": [{"binInfo": {"jsonFilePath": relative + ".json"}}]}))
            index[operator] = {"binaryList": [{"binPath": relative + ".o", "jsonPath": relative + ".json"}]}
        write(tbe / f"kernel/config/{compile_soc}/binary_info_config.json", json.dumps(index))
        write(vendor / "framework/tensorflow/npu_supported_ops.json", "{}")
        return vendor

    def test_architecture_vendor_shares_kernels_and_preserves_soc_registration(self):
        """Shared binaries retain every selected lookup and reject wrong or missing resources."""
        # Host ELF inspection is covered by real builds; no compiler runs in these source checks.
        # pylint: disable=protected-access
        b = self.vendor_fixture("ascend910b", ["ascend910b", "ascend910_93"])
        a5 = self.vendor_fixture("ascend950", ["ascend950"])
        socs = ["ascend910b", "ascend910_93", "ascend950"]
        output = self.root / "payload/lib/vendors/hyper_multicore_nn"
        identities = {soc: "f" * 64 for soc in ("ascend910b", "ascend950")}
        with patch.object(MERGE, "_host_elf_abi_fingerprint", return_value={}):
            MERGE.merge_vendors([("ascend910b", b), ("ascend950", a5)], output, identities, socs)
            ARTIFACTS._validate_vendor_resources(self.root / "payload", socs, "aarch64")
            kernel = output / "op_impl/ai_core/tbe/kernel"
            self.assertEqual({p.name for p in kernel.iterdir()}, {"arch22", "arch35", "config"})
            left = kernel / "config/ascend910b/hyper_mega_moe.json"
            right = kernel / "config/ascend910_93/hyper_mega_moe.json"
            self.assertEqual(json.loads(left.read_text()), json.loads(right.read_text()))
            original = left.read_text()
            left.write_text(original.replace("arch22/", "arch35/"))
            with self.assertRaises(RuntimeError):
                ARTIFACTS._validate_vendor_resources(self.root / "payload", socs, "aarch64")
            left.write_text(original)
            (kernel / "arch35/hyper_mega_moe/kernel.o").unlink()
            with self.assertRaises(RuntimeError):
                ARTIFACTS._validate_vendor_resources(self.root / "payload", socs, "aarch64")
            c_only = self.root / "c_only/lib/vendors/hyper_multicore_nn"
            MERGE.merge_vendors([("ascend910b", b)], c_only, {"ascend910b": "f" * 64}, ["ascend910_93"])
            ARTIFACTS._validate_vendor_resources(self.root / "c_only", ["ascend910_93"], "aarch64")
            self.assertEqual({p.name for p in (c_only / "op_impl/ai_core/tbe/config").iterdir()}, {"ascend910_93"})
            missing = c_only / "op_impl/ai_core/tbe/kernel/config/ascend910_93/hyper_mega_gate_route_grad.json"
            missing.unlink()
            with self.assertRaises(RuntimeError):
                ARTIFACTS._validate_vendor_resources(self.root / "c_only", ["ascend910_93"], "aarch64")
            write(b / "op_impl/ai_core/tbe/config/ascend910_93/aic-ascend910_93-ops-info.json", '{"different":true}')
            with self.assertRaises(ValueError):
                MERGE.merge_vendors([("ascend910b", b)], c_only, {"ascend910b": "f" * 64}, ["ascend910_93"])

    def test_framework_sources_and_environment_reuse(self):
        """Exact roots use configured mirrors and a successful venv is never reinstalled."""
        target = {"id": "fixture", "torch_version": "1.0.0", "pta_build_version": "1.0.0",
                  "torch_release": "1.0.0", "pta_release": "1.0.0", "build_requirements": ["numpy"],
                  "indexes": {"torch": "https://torch.example/simple", "pta": "https://pta.example/simple",
                              "dependencies": "https://pypi.example/simple",
                              "dependencies_extra": ["https://mirror.example/simple"]}}
        commands = []

        def run(command: list[str], **_kwargs: Any) -> None:
            """Record installation commands and create their expected fixture outputs."""
            commands.append(command)
            if "--dest" in command:
                name, version = command[-1].split("==")
                name = name.replace("-", "_")
                destination = Path(command[command.index("--dest") + 1])
                with zipfile.ZipFile(destination / f"{name}-{version}-py3-none-any.whl", "w") as archive:
                    archive.writestr(f"{name}-{version}.dist-info/METADATA",
                                     f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            if "--report" in command:
                write(Path(command[command.index("--report") + 1]), '{"install": []}')

        def probe(python: Path, expected: dict[str, str]) -> list[dict[str, str]]:
            """Return installed package records after checking the selected environment."""
            self.assertEqual(python.parent.parent.parent, self.root / "envs")
            self.assertEqual(expected, {"torch": "1.0.0", "torch-npu": "1.0.0"})
            probes.append(expected)
            return [{"name": name, "version": version} for name, version in expected.items()]

        probes = []
        version_info = namedtuple("VersionInfo", "major minor micro releaselevel serial")(*sys.version_info)
        version = f"{version_info.major}.{version_info.minor}"
        with patch.object(sys, "version", f"{version}.21 (original interpreter build)"), \
                patch.object(sys, "version_info", version_info._replace(micro=21)):
            python = FRAMEWORK.prepare_environment(target, self.root, run, Path(sys.executable), identity_probe=probe)
        installs = [command for command in commands if "--index-url" in command]
        self.assertEqual(len(installs), 3)
        for command in installs:
            self.assertEqual(command[command.index("--extra-index-url") + 1], "https://mirror.example/simple")
        self.assertEqual([command[command.index("--index-url") + 1] for command in installs],
                         [target["indexes"][name] for name in ("torch", "pta", "dependencies")])
        commands.clear()
        installation = json.loads((python.parent.parent / "ready.json").read_text())["installation"]
        with patch.object(sys, "version", f"{version}.22 (updated interpreter build)"), \
                patch.object(sys, "version_info", version_info._replace(micro=22)):
            self.assertEqual(FRAMEWORK.prepare_environment(
                target, self.root, run, Path(sys.executable), identity_probe=probe), python)
        self.assertFalse(commands)
        renamed = {**target, "id": "renamed"}
        renamed["indexes"] = {**target["indexes"], "dependencies_extra": ["https://new-mirror.example/simple"]}
        self.assertEqual(FRAMEWORK.prepare_environment(
            renamed, self.root, run, Path(sys.executable), identity_probe=probe), python)
        self.assertFalse(commands)
        self.assertEqual(len(probes), 3)
        ready = json.loads((python.parent.parent / "ready.json").read_text())
        self.assertEqual(ready["request"], renamed)
        self.assertEqual(ready["target"], "renamed")
        self.assertEqual(ready["installation"], installation)
        requests = ({**target, "torch_version": "1.0.1", "torch_release": "1.0.1"},
                    {**target, "build_requirements": ["numpy>=2"]},
                    {**target, "indexes": {**target["indexes"], "torch": "https://new-torch.example/simple"}})
        for changed in requests:
            self.assertNotEqual(FRAMEWORK.environment_key(target, Path(sys.executable)),
                                FRAMEWORK.environment_key(changed, Path(sys.executable)))
        with patch.object(FRAMEWORK, "verify_environment", side_effect=RuntimeError("framework changed")):
            with self.assertRaisesRegex(RuntimeError, "framework changed"):
                FRAMEWORK.prepare_environment(target, self.root, run, Path(sys.executable))

    def test_framework_python_abi_isolation(self):
        """Reuse compatible runtimes while separating ABI, version, architecture and base paths."""
        target = FRAMEWORK.load_targets(ROOT / "packaging/frameworks.lock.json")[0]
        base = Path(sys.executable)
        original = FRAMEWORK.environment_key(target, base)
        changes = (
            patch.object(sys, "version_info", (sys.version_info.major, sys.version_info.minor + 1, 0)),
            patch.object(FRAMEWORK.sysconfig, "get_config_var", return_value="different-soabi"),
            patch.object(FRAMEWORK.platform, "machine", return_value="different-architecture"),
        )
        for change in changes:
            with change:
                self.assertNotEqual(FRAMEWORK.environment_key(target, base), original)
        self.assertNotEqual(FRAMEWORK.environment_key(target, self.root / "another-python"), original)

        run = BUILD.BuildContext(self.root, self.root / "native")
        run.isolated = True
        with patch.object(FRAMEWORK.sysconfig, "get_config_var", return_value="incompatible-soabi"):
            with self.assertRaisesRegex(RuntimeError, "Framework Python ABI changed"):
                BUILD.probe_identity(base, "ascend910b", run, source={}, expected={"torch": "not-installed"})

    def test_environment_pruning_keeps_only_selected_managed_environments(self):
        """Discard old managed installs while preserving current and unrelated data."""
        environments = self.root / "envs"
        selected = environments / ("current-" + "a" * 20)
        old = environments / ("old-" + "b" * 20)
        pending = environments / ("pending-" + "c" * 20)
        for path, key, marker in ((selected, "a", "ready.json"), (old, "b", "ready.json"),
                                  (pending, "c", "pending.json")):
            write(path / marker, json.dumps({"owner": "hyper-multicore-framework-env",
                                            "environment_key": key * 64, "request": {},
                                            "last_successful_build": 1}))
        python = write(selected / "bin/python")
        unrelated = write(environments / "manual/keep.txt")
        external = write(self.root / "external/keep.txt")
        link = environments / "redirected"
        link.symlink_to(external.parent, target_is_directory=True)
        self.assertEqual(set(FRAMEWORK.prune_environments(self.root, [python])), {str(old), str(pending)})
        self.assertTrue(python.is_file())
        self.assertFalse(old.exists())
        self.assertFalse(pending.exists())
        self.assertEqual(unrelated.read_text(), "fixture")
        self.assertEqual(external.read_text(), "fixture")
        self.assertTrue(link.is_symlink())

    def test_vendor_reuse_rejects_changed_source_and_corrupt_output(self):
        """An intact snapshot is reusable; local header edits and damaged kernels are misses."""
        sdk = self.root / "sdk"
        component = self.root / "sdk"
        for name in VENDOR.SCRIPTS:
            write(component / name)
        for name in VENDOR.SOURCE_TREES:
            write(component / name / "input.h")
        for name in ("include", "src/device", "lib"):
            write(sdk / name / "input")
        header = write(self.root / "sdk/include/hmc_sdk/comm/data_plane/rma.h", "original")
        cann = self.root / "cann"
        write(cann / "opp/version.info", "Version=9.2.0")
        candidate = self.root / "work/vendor"
        write(candidate / "kernel.o")
        request = self.root / "request.json"
        with patch.dict(os.environ, ASCEND_HOME_PATH=str(cann), HP_PRODUCT_COMPONENTS="probe",
                        HP_VENDOR_ORIGIN='{"build_commit":"original"}'), \
                patch.object(VENDOR, "tool_inputs", return_value={"compiler": "fixture"}):
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            VENDOR.built(request, candidate, time.time())
            VENDOR.publish(self.root, [json.loads(request.read_text(encoding="utf-8"))])
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            hit = json.loads(request.read_text(encoding="utf-8"))
            self.assertTrue(hit["reused"])
            # Each build has a fresh staging area. An existing copy would mask a false hit.
            def reused(stage: str) -> bool:
                """Check reuse in an isolated build directory."""
                probe = self.root / stage / "request.json"
                probe.parent.mkdir()
                VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, probe)
                return json.loads(probe.read_text(encoding="utf-8"))["reused"]

            write(header, "changed")
            self.assertFalse(reused("header-change"))
            write(header, "original")
            write(self.root / "operators/unselected/component.toml", "local_id = 7")
            write(self.root / "operators/unselected/native/kernel.cpp")
            self.assertTrue(reused("unselected-change"))
            declaration = write(self.root / "operators/probe/component.toml", "local_id = 42")
            self.assertFalse(reused("contract-change"))
            declaration.unlink()
            self.assertTrue(reused("restored"))
            write(Path(hit["directory"]) / "vendor/kernel.o", "corrupted")
            self.assertFalse(reused("damaged"))

    @contextmanager
    def staged_build(self) -> Iterator[tuple[SimpleNamespace, WORKSPACE.BuildOutputs]]:
        """Run actual publication with only expensive preparation and native workers replaced."""
        candidate = write(self.root / "staging/candidate/new.so").parent
        wheel = write(self.root / "staging/candidate.whl")
        outputs = WORKSPACE.BuildOutputs(self.root / "dist", self.root / "stage/hyper_multicore")
        write(outputs.payload / "old.so")
        write(outputs.distribution / "old.whl")
        replacements = {
            "ROOT": self.root, "NATIVE": self.root / "native", "validate_toolchain": lambda: None,
            "prepare_frameworks": lambda *_: ([], [Path(sys.executable)], [{}]),
            "build_common": lambda *_: (self.root / "common", self.root / "sdk"),
            "build_adapters": lambda *_: ([], [{"pta_version": "fixture"}]),
            "assemble_payload": lambda *_: (candidate, {"variants": [], "architectures": {}}),
            "package_wheel": lambda *_: wheel,
        }
        with patch.multiple(BUILD, **replacements), patch.object(ARTIFACTS, "validate_payload"), \
                patch.object(PUBLICATION.SourceGuard, "observe", return_value={}):
            yield SimpleNamespace(all=False, tests=False, native_only=False, product=BUILD.full_product()), outputs

    def test_precommit_failure_leaves_no_formal_outputs(self):
        """A payload switch failure also removes the already published wheel."""
        with self.staged_build() as (args, outputs), \
                patch.object(BUILD, "publish_payload", side_effect=OSError("publication interrupted")):
            with self.assertRaisesRegex(OSError, "publication interrupted"), outputs:
                BUILD.build(args, outputs)
            self.assertFalse(outputs.committed)
            self.assertFalse(outputs.payload.exists())
            self.assertFalse(list(outputs.distribution.iterdir()))

    def test_maintenance_failure_retains_committed_outputs(self):
        """Maintenance cannot undo the successfully committed artifact pair."""
        with self.staged_build() as (args, outputs), \
                patch.object(BUILD.VENDOR, "publish", side_effect=OSError("maintenance interrupted")):
            with outputs:
                BUILD.build(args, outputs)
            self.assertTrue(outputs.committed)
            self.assertTrue((outputs.payload / "new.so").is_file())
            self.assertEqual([path.name for path in outputs.distribution.iterdir()], ["candidate.whl"])

    def test_workspace_reset_preserves_unknown_and_redirected_data(self):
        """Only owned real workspaces may be erased for a rebuild."""
        workspace = self.root / "variants/target"
        manual = write(workspace / "manual.txt")
        with self.assertRaisesRegex(ValueError, "Unattributed"):
            WORKSPACE.reset_workspace(workspace, self.root)
        self.assertTrue(manual.is_file())
        shutil.rmtree(workspace)
        outside = write(self.root / "outside/keep.txt")
        workspace.symlink_to(outside.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            WORKSPACE.reset_workspace(workspace, self.root)
        self.assertTrue(outside.is_file())
        ancestor = self.root / "redirected"
        ancestor.symlink_to(outside.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            WORKSPACE.reset_workspace(ancestor / "new/target", self.root)
        self.assertFalse((outside.parent / "new").exists())
        self.assertTrue(outside.is_file())

    def test_program_table_in_full_payload(self):
        """New full wheels checksum their generated Host registry and reject its removal."""
        manifest = BOOTSTRAP.load_module("native_manifest")
        root = self.root / "payload"
        registry = write(root / "runtime.py", "_TASKS = {}")
        info = {"payload_sha256": {"runtime.py": hashlib.sha256(registry.read_bytes()).hexdigest()}}
        recorded, actual = manifest.payload_members(root, info)
        manifest.validate_resource_hashes(root, info, recorded, actual)
        registry.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            manifest.payload_members(root, info)

    def test_component_resources_in_payload(self):
        """Include custom data files and ignore only the identity and Python bytecode cache."""
        manifest = BOOTSTRAP.load_module("native_manifest")
        root = self.root / "payload"
        resource = write(root / "configs/shape.json", "{}")
        write(root / "build_info.json", "{}")
        write(root / "__pycache__/module.pyc", "cache")
        info = {"components": ["custom"], "payload_sha256": {"configs/shape.json": "digest"}}
        self.assertEqual(manifest.payload_members(root, info)[1], {"configs/shape.json"})
        resource.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            manifest.payload_members(root, info)
        write(resource, "{}")
        write(root / "configs/untracked.json", "{}")
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            manifest.payload_members(root, info)

    def test_wheel_integrity_rejects_changed_and_missing_payload(self):
        """Payload membership and hashes reject invalid staged wheel contents."""
        content = b"native fixture"
        payload = self.root / "payload"
        write(payload / "build_info.json", "{}")
        write(payload / "adapters/manifest.json", "{}")
        relative = "adapters/fixture/libhyper_multicore_torch.so"
        info = {"payload_sha256": {relative: hashlib.sha256(content).hexdigest(),
                                  "adapters/manifest.json": hashlib.sha256(b"{}").hexdigest()}}
        info["payload_sha256"]["runtime.py"] = hashlib.sha256(b"_TASKS = {}").hexdigest()
        wheel = self.root / "fixture.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("hyper_multicore/runtime.py", "_TASKS = {}")
            archive.writestr("hyper_multicore/" + relative, content)
            archive.writestr("hyper_multicore/build_info.json", "{}")
            archive.writestr("hyper_multicore/adapters/manifest.json", "{}")
        with zipfile.ZipFile(wheel) as archive:
            members = archive.namelist()
            PUBLICATION.validate_wheel_payload(archive, members, payload, info)
            info["payload_sha256"][relative] = "0" * 64
            with self.assertRaisesRegex(ValueError, "payload mismatch"):
                PUBLICATION.validate_wheel_payload(archive, members, payload, info)
            with self.assertRaisesRegex(ValueError, "membership mismatch"):
                PUBLICATION.validate_wheel_payload(archive, [], payload, info)


if __name__ == "__main__":
    unittest.main(verbosity=2, buffer=True)

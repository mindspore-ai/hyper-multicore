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

from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "_hyper_multicore_bootstrap", ROOT / "hyper_multicore/_build/_hyper_multicore_bootstrap.py")
BOOTSTRAP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BOOTSTRAP
SPEC.loader.exec_module(BOOTSTRAP)
BUILD = BOOTSTRAP.load_module("build_controller")
PUBLICATION = BOOTSTRAP.load_module("build_publication")
PYPI = BOOTSTRAP.load_module("pypi_wheel")
FRAMEWORK = BOOTSTRAP.load_module("framework_environments")
VENDOR = BOOTSTRAP.load_module("vendor_cache")
CACHE = BOOTSTRAP.load_module("native_cache")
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
        if kwargs.get("label", "").startswith("compile-hot_replica-device-"):
            output = Path(command[command.index("--output-dir") + 1])
            write(output / "libhmc_hot_replica_kernels.so", command[command.index("--npu-arch") + 1])
        if self.fail_vendor and kwargs.get("label", "").startswith("vendor-"):
            raise RuntimeError("vendor failed")
        if kwargs.get("label") == "common-prepare":
            for backend in self.handoff:
                (Path(kwargs["env"]["HP_COMPONENT_ROOT"]) / "shmem/lib" / backend).mkdir(parents=True)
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
            '[Home](#home) [URL](https://example.org/) `[sample](local.md)`\n'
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
        config = ROOT / "hyper_multicore/_build/frameworks.lock.json"
        native = FRAMEWORK.load_targets(config)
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

        for mode, name in (("all", "repaired.whl"), ("current", "native.whl")):
            run = SimpleNamespace(commands=commands, events=[], isolated=mode == "all")
            payload = self.root / mode / "payload"
            info = {"build_mode": mode}
            guard = SimpleNamespace(check_source=lambda: None)
            with self.subTest(mode=mode), patch.object(BUILD, "validate_wheel") as validate:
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
        write(ops / "common/mega_moe/transport_task.h", '#include "data_plane/dual_qp_rma.h"\n')
        # pylint: disable-next=protected-access
        for operator in (*ASSEMBLY._HYPER_OPERATORS, "hyper_mega_mhc", "hyper_mega_mhc_grad"):
            write(ops / operator / "op_kernel/task.h")
        for name in ("device.h", "signal.h"):
            write(shmem / "cann" / name)
        for name in ("rma.h", "sync.h"):
            write(shmem / "data_plane" / name)
        dual = '#include "data_plane/rma.h"\n#include "data_plane/dual_qp_split.h"\n'
        write(shmem / "data_plane/dual_qp_rma.h", dual)
        write(shmem / "data_plane/dual_qp_split.h", "stripe fixture\n")
        nn, transformer, mhc = (self.root / name for name in ("nn", "transformer", "mhc"))
        # pylint: disable-next=protected-access
        for root, paths in ((nn, ASSEMBLY._OPS_NN_PATHS),
                            # pylint: disable-next=protected-access
                            (transformer, ASSEMBLY._OPS_TRANSFORMER_PATHS),
                            # pylint: disable-next=protected-access
                            (mhc, ASSEMBLY._OPS_TRANSFORMER_MHC_PATHS)):
            for relative in paths:
                path = root / relative
                write(path if path.suffix == ".h" else path / "fixture.h")
        output = self.root / "assembled"
        with patch.object(ASSEMBLY, "_MULTICORE_OPS", ops), patch.object(ASSEMBLY, "_SHMEM_CCSRC", shmem):
            # pylint: disable-next=protected-access
            ASSEMBLY._compose_hyper_multicore_ops(output, nn, transformer, mhc)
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

    def test_package_readme_links_to_build_revision_and_raw_images(self):
        """Keep source links usable outside GitHub without rewriting example code."""
        readme = write(self.root / "README.md", (
            '<a href="README.zh.md">中文</a> <a href="#install">Install</a>\n'
            '<source srcset="dark.svg"><img src="light.svg">\n'
            '[Guide](docs/build.md#默认构建) ![Chart](chart.svg) [PyPI](https://pypi.org/)\n'
            '```text\n[example](relative)\n```\n'
        ))
        original = readme.read_text(encoding="utf-8")
        text = ARTIFACTS.package_readme(self.root, "abc123")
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
        self.assertIn(f"/blob/v{ARTIFACTS.COMPONENT_VERSION}/", ARTIFACTS.package_readme(self.root, None))

    def test_native_test_changes_update_identity_and_stop_publication(self):
        """Freeze the contents and membership of the compiled SHMEM test sources."""
        for name in ("setup.py", "MANIFEST.in", "build.sh", "requirements.txt"):
            write(self.root / name)
        sources = self.root / "tests/ut/shmem/cpp"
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
        for name in ("build.sh", "hyper_multicore/build.sh", "hyper_multicore/shmem/build.sh",
                     "scripts/native/cann_version.sh", "hyper_multicore/_native_manifest.py"):
            write(root / name, (ROOT / name).read_text())
        shutil.copytree(ROOT / "hyper_multicore/_build", root / "hyper_multicore/_build",
                        ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("dist/previous.whl", "build/native/payload/hyper_multicore/library.so",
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
        exposed = self.root / "public"
        exposed.mkdir()
        exposed.chmod(0o755)
        linked = self.root / "link"
        linked.symlink_to(self.root, target_is_directory=True)
        root_cases = [["--native-cache", str(path)] for path in (exposed, linked, exposed / ".." / "cache")]
        root_cases.extend([["--ops", "unknown"], ["--ops", "megamoe-mxfp8", "--soc-list", "ascend910b"]])
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        for entry, stage, extra in (("build.sh", "", root_cases), ("hyper_multicore/build.sh", "common", []),
                                    ("hyper_multicore/shmem/build.sh", "", [])):
            cases = [["--soc-list", "ascend950,unknown"], ["--jobs", "0"], *extra]
            for arguments in cases:
                with self.subTest(entry=entry, arguments=arguments):
                    result = subprocess.run(["bash", str(root / entry), "--clean", *arguments], cwd=root,
                                            env={**env, "HP_NATIVE_STAGE": stage}, capture_output=True, text=True,
                                            check=False)
                    expected = 2 if entry == "build.sh" or arguments[0] == "--jobs" else 10
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertEqual({p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()},
                                     before)
                    self.assertFalse(Path(env["TOOL_CALLS"]).exists())
                    self.assertFalse((root / "build/native/.build.lock").exists())

    def _assert_replica_artifacts(self, commands, record, sdks, common):
        """Check HotReplica common, adapter, and planner artifacts."""
        replica_calls = [call for call in commands.calls if "--phase" in call
                         and any(str(value).endswith("/mega_moe/hot_replica/build.py") for value in call)]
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
            device = common / f"shmem/lib/{backend}/hot_replica"
            self.assertEqual((device / "libhmc_hot_replica_kernels.so").read_text(), arch)
            adapter = next(call for call in replica_calls if "--device-root" in call and str(device) in call)
            self.assertEqual(adapter[adapter.index("--cxx-standard") + 1], "20")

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

    def test_backend_handoff_reaches_bindings_and_rejects_mismatch(self):
        """Share Torch once and compile every requested binding against its own SDK."""
        previous_common = None
        for socs, mismatch, jobs in (("ascend910b,ascend910_93,ascend950", False, 1),
                                     ("ascend910b,ascend910_93,ascend950", False, 9),
                                     ("ascend910_93", False, 1), ("ascend950", False, 1),
                                     ("ascend950", True, 1)):
            args = BUILD.parse_arguments(["--all", "--soc-list", socs, "--jobs", str(jobs)])
            handoff = {name: {"install_root": str(self.root / name),
                              "sdk_soc_type": BUILD.ARCHITECTURES[name]["sdk_soc_type"],
                              "soc_list": selected, "toolchain_key": "fixture"}
                       for name, selected in args.architectures.items()}
            if mismatch:
                handoff["arch35"]["sdk_soc_type"] = "Ascend910B"
            commands = _HandoffCommands(handoff)
            run = SimpleNamespace(commands=commands, events=[], isolated=False)
            identity = {"python_abi": "cp310", "host_arch": "aarch64", "torch_version": "2.12.0",
                        "pta_version": "2.12.0.post3", "torch_cxx11_abi": True,
                        "build_fingerprint": "f" * 64, "source_sha256": "f" * 64, "build_commit": "fixture"}
            with self.subTest(socs=socs, mismatch=mismatch, jobs=jobs), \
                    patch.multiple(BUILD, ROOT=self.root, NATIVE=self.root / "native", _source_identity=lambda _: {},
                                   adapter_environment=lambda *a, **kw: {}, validate_elf=lambda *a: None,
                                   load_backend=lambda *a: None), \
                    patch.object(FRAMEWORK, "cann_tool_environment", return_value={}):
                if mismatch:
                    with self.assertRaises(ValueError):
                        BUILD.build_common(args, run, Path(sys.executable))
                    continue
                common, sdks = BUILD.build_common(args, run, Path(sys.executable))
                self.assertEqual(common, self.root / "native/common" / os.uname().machine / "payload")
                if previous_common is not None:
                    self.assertEqual(common, previous_common)
                    self.assertFalse((common / "stale-selection").exists())
                write(common / "stale-selection")
                previous_common = common
                BUILD.build_shared_host_planner(Path(sys.executable), identity["host_arch"], args, run, common)
                _, record = BUILD.build_framework(Path(sys.executable), identity, common, sdks, args, run)
                self._assert_framework_artifacts(commands, record, sdks, common)
                if jobs > 1:
                    vendor_jobs = [int(c[-1]) for c in commands.calls if "vendor" in c]
                    self.assertEqual(sum(vendor_jobs), jobs - 1)
                    adapter_jobs = [int(c[c.index("--parallel") + 1]) for c in commands.calls if "--parallel" in c]
                    self.assertEqual(adapter_jobs[0], jobs)
                    self.assertEqual(sorted(adapter_jobs[1:]), [4, 5])
                    self.assertEqual(sum(c[0] == "ctest" for c in commands.calls), 2)
                elif len(sdks) == 2:
                    commands.calls.clear()
                    commands.fail_vendor = True
                    with self.assertRaises(RuntimeError):
                        BUILD.build_common(args, run, Path(sys.executable))
                    self.assertFalse(any("merge" in call for call in commands.calls))

    def test_matrix_keeps_probe_order_while_compiling_common(self):
        """Finish environments out of order and require both inputs before building any adapter."""
        args = BUILD.parse_arguments(["--all", "--jobs", "8"])
        run = BUILD.BuildContext(self.root, self.root / "native")
        targets = FRAMEWORK.load_targets(ROOT / "hyper_multicore/_build/frameworks.lock.json")[:3]
        ready = threading.Barrier(3, timeout=5)
        third = threading.Event()
        order = []

        def prepare(target: dict, *_args: Any, identity_probe: Any, python_abi: dict) -> Path:
            """The first two environments must overlap CANN, and the last must run before the first returns."""
            self.assertTrue(python_abi["soabi"])
            index = targets.index(target)
            if index < 2:
                ready.wait()
            if index == 0:
                self.assertTrue(third.wait(5))
            python = self.root / target["id"] / "bin/python"
            packages = identity_probe(python, {"torch": target["torch_version"]})
            self.assertEqual(packages, [target["id"]])
            write(python.parent.parent / "ready.json", json.dumps({"request": target}))
            order.append(index)
            if index == 2:
                third.set()
            return python

        def probe(python: Path, *_args: Any, expected: dict, **_kwargs: Any) -> Any:
            """Keep the version identity and package record tied to the selected interpreter."""
            return BUILD.PreparedFramework(python, expected, [python.parent.parent.name])

        def common(*_args: Any) -> tuple:
            """Do not allow the framework phase to precede all compilation."""
            ready.wait()
            return self.root, {}

        def adapters(selected: Any, context: Any, pythons: list, identities: list, *_rest: Any) -> tuple:
            """The matrix must keep order and all corresponding version metadata."""
            self.assertIs(selected, args)
            self.assertIs(context, run)
            self.assertEqual(order, [1, 2, 0])
            self.assertEqual([p.parent.parent.name for p in pythons], [t["id"] for t in targets])
            for target, identity in zip(targets, identities):
                self.assertEqual(identity["torch"], target["torch_version"])
                self.assertEqual(identity["framework_environment"]["installed_packages"], [target["id"]])
            return [], []

        with patch.dict(os.environ, ASCEND_HOME_PATH=str(self.root)), \
                patch.object(FRAMEWORK, "load_targets", return_value=targets), \
                patch.object(FRAMEWORK, "prepare_environment", prepare), \
                patch.multiple(BUILD, probe_identity=probe, build_common=common, build_adapters=adapters,
                               _source_identity=lambda _: {}, assemble_payload=lambda *_: (self.root, {})):
            BUILD.prepare_native(args, run, SimpleNamespace(check_source=lambda: None))

    def test_matrix_failure_cancels_common_before_publication(self):
        """A failed framework probe must stop a running compiler and prevent assembly."""
        args = BUILD.parse_arguments(["--all", "--jobs", "8"])
        run = BUILD.BuildContext(self.root, self.root / "native")
        started = threading.Event()
        stopped = threading.Event()

        def common(*_args: Any) -> None:
            """Wait for the framework error to cancel the parallel step."""
            started.set()
            if run.commands.cancelled.wait(5):
                stopped.set()

        def frameworks(*_args: Any) -> None:
            """Fail only after the independent step has started."""
            self.assertTrue(started.wait(5))
            raise ValueError("bad framework")

        with patch.multiple(BUILD, prepare_frameworks=frameworks, build_common=common), \
                patch.object(BUILD, "build_adapters") as adapters, self.assertRaisesRegex(ValueError, "bad framework"):
            BUILD.prepare_native(args, run, None)
        self.assertTrue(stopped.is_set())
        adapters.assert_not_called()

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
        script = write(payload / "lib/set_env.bash", (ROOT / "hyper_multicore/set_env.bash").read_text())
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
        lock = write(project / "hyper_multicore/_build/dependencies.lock.json",
                     json.dumps({"components": {"multicore": dependencies}}))
        write(project / "hyper_multicore/_build/prepare_dependencies.py",
              "import json, os, sys\n"
              "name = sys.argv[sys.argv.index('--dependency') + 1]\n"
              "if name == 'nlohmann_json' and os.environ.get('FAIL_JSON'): raise SystemExit(7)\n"
              f"print(json.dumps({dependencies!r}))\n")
        for name in ("hyper_multicore/cmake/hardening.cmake",
                     "hyper_multicore/shmem/cmake/shmem_wrapper/CMakeLists.txt"):
            write(project / name)
        for name in ("hyper_multicore/shmem/_build/shmem_sdk.sh", "hyper_multicore/_build/soc_selection.py"):
            write(project / name, (ROOT / name).read_text())
        for name in ("__init__.py", "_hyper_multicore_bootstrap.py", "build_workspace.py",
                     "build_utils.py", "command_runner.py"):
            relative = "hyper_multicore/_build/" + name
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
             str(fixture.project / "hyper_multicore/shmem/_build/shmem_sdk.sh"), str(fixture.project), soc],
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
        script = "hyper_multicore/shmem/build.sh"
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
            str(fixture.project / "hyper_multicore/shmem/cmake/shmem_wrapper"),
            str(fixture.project / "hyper_multicore/shmem/ccsrc/ops")})
        self.assertTrue((component / "shmem/lib/arch35/libhyper_multicore_shmem_ops.so").is_file())
        handoff = json.loads((common / "sdk.json").read_text())["architectures"]["arch35"]
        sdk = fixture.project / "build/native/sdk" / os.uname().machine / "arch35"
        self.assertEqual(Path(handoff["install_root"]), sdk / "shmem-install")
        self.assertTrue((common / ".workspace.json").is_file())

    def test_shmem_cancellation_reaps_children_before_unlock(self):
        """Cancelling the SDK entry must stop its compiler before releasing the shared lock."""
        fixture = self._sdk_fixture(self.root)
        script = "hyper_multicore/shmem/build.sh"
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
                    helper = fixture.project / "hyper_multicore/_build/prepare_dependencies.py"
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

    def vendor_fixture(self, compile_soc: str, series: list[str], operators: list[str] | None = None) -> Path:
        """Build a minimal vendor with one kernel pair per selected operator."""
        vendor = self.root / compile_soc / "hyper_multicore_nn"
        for name in ("op_api/lib/libcust_opapi.so", "op_impl/ai_core/tbe/op_tiling/liboptiling.so",
                     "op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so",
                     "op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so"):
            write(vendor / name)
        tbe = vendor / "op_impl/ai_core/tbe"
        for soc in series:
            write(tbe / f"config/{soc}/aic-{soc}-ops-info.json", "{}")
        index = {}
        if operators is None:
            operators = ["hyper_mega_moe", "hyper_mega_mhc", "hyper_mega_gate_route"]
            if compile_soc == "ascend950":
                operators.append("hyper_mega_moe_mxfp8")
        for operator in [base + suffix for base in operators for suffix in ("", "_grad")]:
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
        target = FRAMEWORK.load_targets(ROOT / "hyper_multicore/_build/frameworks.lock.json")[0]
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

    def test_cold_matrix_shares_one_python_identity(self):
        """Exercise real scheduling and marker keys before sysconfig has been initialized."""
        code = """
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, "hyper_multicore/_build")
from _hyper_multicore_bootstrap import load_module
build = load_module("build_controller")
framework = build.FRAMEWORK
targets = framework.load_targets(Path("hyper_multicore/_build/frameworks.lock.json"))
base = Path(sys.executable).absolute()
args = build.parse_arguments(["--all", "--jobs", "80"])
run = SimpleNamespace(commands=lambda *a, **k: None)
probed = []

def probe(python, *args, python_abi, **kwargs):
    probed.append(python_abi)
    return build.PreparedFramework(python, {})

with patch.object(framework, "install_framework", return_value={}), patch.object(build, "probe_identity", probe):
    result = build.prepare_matrix_environments(targets, run, base, args, {})
assert len(probed) == len(targets) and all(identity is probed[0] for identity in probed)
assert probed[0]["soabi"] and probed[0] == framework.python_identity()
for item, target in zip(result, targets):
    assert item.python.parent.parent.name.endswith(framework.environment_key(target, base)[:20])
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_megamoe_profile_is_scoped_to_950(self):
        """Operator pruning is explicit and cannot silently produce a reduced release."""
        args = BUILD.parse_arguments(["--a5-megamoe"])
        self.assertEqual(args.architectures, {"arch35": ["ascend950"]})
        self.assertEqual(BUILD.operator_profile(args), "a5-megamoe")
        self.assertEqual(BUILD.operator_profile(BUILD.parse_arguments([])), "full")
        self.assertNotEqual(ARTIFACTS.artifact_version("2.12.0"), ARTIFACTS.artifact_version("2.12.0", "a5-megamoe"))
        for flags in (["--a5-megamoe", "--all"], ["--a5-megamoe", "--soc-list", "ascend910_93"],
                      ["--native-cache", "relative"], ["--native-cache", str(self.root), "--all"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BUILD.parse_arguments(flags)

    def test_operator_selection_and_wheel_isolation(self):
        """Aliases agree, canonical order is stable, and release pins exclude reduced wheels."""
        legacy = BUILD.parse_arguments(["--a5-megamoe", "--soc-list", " ascend950 "])
        a5 = BUILD.parse_arguments(["--soc-list", "ascend950", "--ops", "megamoe"])
        self.assertEqual(legacy.operators, a5.operators)
        self.assertEqual(legacy.operator_profile, a5.operator_profile)
        self.assertEqual(a5.operators, ("hyper_mega_moe", "hyper_mega_moe_mxfp8"))
        a3 = BUILD.parse_arguments(["--soc-list", "ascend910_93", "--ops", "megamoe"])
        self.assertEqual(a3.operators, ("hyper_mega_moe",))
        for name in ("megagate", "megamhc", "megamoe-mxfp8", "megamoe-bf16", "megamoe"):
            args = BUILD.parse_arguments(["--soc-list", "ascend950", "--ops", name])
            reduced = ARTIFACTS.artifact_version("2.12.0", args.operator_profile, args.soc_list)
            self.assertNotIn(reduced, SpecifierSet("==" + ARTIFACTS.COMPONENT_VERSION))
            self.assertEqual(BUILD.replica_backends(args), ["arch35"] if name.startswith("megamoe") else [])
        mixed = BUILD.parse_arguments(["--ops", "megamoe-mxfp8,megagate"])
        self.assertEqual(BUILD.replica_backends(mixed), ["arch35"])
        pair = BUILD.parse_arguments(["--ops", "megagate, megamhc"])
        self.assertEqual(pair.operators, ("hyper_mega_mhc", "hyper_mega_gate_route"))
        self.assertEqual(pair.operator_profile, BUILD.parse_arguments(["--ops", "megamhc,megagate"]).operator_profile)
        for flags in (["--ops", ""], ["--ops", "megagate,"], ["--ops", "megagate,megagate"],
                      ["--ops", "megamoe,megamoe-bf16"], ["--ops", "megamoe-mxfp8"],
                      ["--ops", "megamhc", "--all"], ["--a5-megamoe", "--ops", "megamoe"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BUILD.parse_arguments(flags)

    def test_compiler_retry_preserves_operator_scope(self):
        """The C++20 retry must produce the same type of wheel and use the same native cache."""
        identity = {"torch_version": "2.14.0", "pta_version": "2.14.0"}
        for flags in (["--ops", "megagate"], ["--a5-megamoe"]):
            args = BUILD.parse_arguments([*flags, "--native-cache", str(self.root / "cache")])
            message = BUILD.framework_failure(identity, args, Path(sys.executable), RuntimeError("C++20 required"))
            self.assertIn(" ".join(flags), message)
            self.assertIn("--native-cache", message)

    def test_selected_vendor_requires_exact_kernel_pairs(self):
        """A gate-only payload must include its gradient and reject a mismatched profile."""
        # pylint: disable=protected-access
        socs = ["ascend950"]
        vendor = self.vendor_fixture("ascend950", socs, ["hyper_mega_gate_route"])
        root = self.root / "selected"
        output = root / "lib/vendors/hyper_multicore_nn"
        with patch.object(MERGE, "_host_elf_abi_fingerprint", return_value={}):
            MERGE.merge_vendors([("ascend950", vendor)], output, {"ascend950": "a" * 64}, socs)
        ARTIFACTS._validate_vendor_resources(root, socs, "aarch64", "megagate")
        extra = write(output / "op_impl/ai_core/tbe/kernel/arch35/hyper_mega_mhc/unwanted.o")
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            ARTIFACTS._validate_vendor_resources(root, socs, "aarch64", "megagate")
        extra.unlink()
        with self.assertRaises(RuntimeError):
            ARTIFACTS._validate_vendor_resources(root, socs, "aarch64", "megamhc")
        grad = output / "op_impl/ai_core/tbe/kernel/arch35/hyper_mega_gate_route_grad/kernel.o"
        grad.unlink()
        with self.assertRaises(RuntimeError):
            ARTIFACTS._validate_vendor_resources(root, socs, "aarch64", "megagate")

    def test_untracked_native_inputs_disable_snapshots(self):
        """Custom toolchains and directory symlinks must not allow stale binary reuse."""
        write(self.root / "build.sh")
        external = write(self.root / "outside/src/kernel.h")
        native = self.root / "hyper_multicore"
        native.mkdir()
        with patch.dict(os.environ, CMAKE_TOOLCHAIN_FILE=str(external)):
            self.assertIsNone(CACHE.cache_key(self.root, {}, "full"))
            with self.assertRaisesRegex(ValueError, "CMAKE_TOOLCHAIN_FILE"):
                VENDOR.vendor_inputs(self.root, self.root, "arch35", dict(os.environ))
        with patch.dict(os.environ, CMAKE_TOOLCHAIN_FILE=""):
            (native / "ops").symlink_to(external.parent, target_is_directory=True)
            self.assertIsNone(CACHE.cache_key(self.root, {}, "full"))
            with self.assertRaisesRegex(ValueError, "linked source"):
                VENDOR.development_files(native / "ops")

    def test_native_snapshot_identity_across_worktrees(self):
        """Runtime-only edits reuse compiled code, native inputs and different targets do not."""
        first, other = self.root / "one", self.root / "two"
        for root in (first, other):
            write(root / "build.sh")
            write(root / "hyper_multicore/ops/kernel.h")
            write(root / "hyper_multicore/modules/mega_moe/presets/aiv_bound.yaml", root.name)
        abi = {"torch_version": "2.12.0", "build_commit": "old"}
        with patch.object(VENDOR, "tool_inputs", side_effect=lambda env: {"compiler": env["CXX"]}), \
                patch.dict(os.environ, HYPER_MULTICORE_FRAMEWORK_CXX="", CXXFLAGS=""):
            key = CACHE.cache_key(first, abi, "full")
            self.assertEqual(key, CACHE.cache_key(other, dict(abi, build_commit="new"), "full"))
            with patch.dict(os.environ, HYPER_MULTICORE_FRAMEWORK_CXX="adapter-g++"):
                adapter_key = CACHE.cache_key(first, abi, "full")
                self.assertNotEqual(key, adapter_key)
                self.assertEqual(adapter_key, CACHE.cache_key(other, abi, "full"))
            self.assertNotEqual(key, CACHE.cache_key(other, abi, "a5-megamoe"))
            self.assertNotEqual(key, CACHE.cache_key(first, dict(abi, torch_version="2.13.0"), "full"))
            with patch.dict(os.environ, CXXFLAGS="-g"):
                self.assertNotEqual(key, CACHE.cache_key(first, abi, "full"))
            write(other / "hyper_multicore/ops/kernel.h", "changed")
            self.assertNotEqual(key, CACHE.cache_key(other, abi, "full"))

    def test_native_snapshot_copy_is_private_and_rejects_damage(self):
        """A bad entry must never reach the loader or erase unrelated data."""
        slot = CACHE.private_directory(self.root / "cache") / "entry"
        src = self.root / "original"
        target = self.root / "restored"
        identity = {"build_commit": "old", "source_sha256": "src", "build_fingerprint": "bin"}
        write(src / "build_info.json", json.dumps(dict(identity, operator_profile="full", build_mode="current")))
        write(src / "lib/a.so", "original")
        CACHE.publish(slot, src)
        with patch.object(ARTIFACTS, "validate_payload") as verify:
            hit = CACHE.restore(slot, target, dict(identity, build_commit="new"), "full")
            self.assertEqual(hit["native_cache"]["origin"], identity)
            self.assertEqual(hit["build_commit"], "new")
            write(target / "lib/a.so", "modified")
            self.assertEqual((slot / "payload/lib/a.so").read_text(), "original")
            write(slot / "payload/lib/a.so", "corrupt")
            self.assertIsNone(CACHE.restore(slot, self.root / "rejected", identity, "full"))
            verify.assert_called_once()
        CACHE.publish(slot, src)
        self.assertEqual((slot / "payload/lib/a.so").read_text(), "original")
        extra = write(slot / "manual")
        with self.assertRaises(ValueError):
            CACHE.publish(slot, src)
        self.assertTrue(extra.is_file())
        linked = self.root / "linked"
        linked.symlink_to(slot.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            CACHE.private_directory(linked)

    def test_vendor_reuse_rejects_changed_source_and_corrupt_output(self):
        """An intact snapshot is reusable; local header edits and damaged kernels are misses."""
        sdk = self.root / "sdk"
        component = self.root / "hyper_multicore"
        for name in VENDOR.SCRIPTS:
            write(component / name)
        for name in VENDOR.SOURCE_TREES:
            write(component / name / "input.h")
        for name in ("include", "src/device", "lib"):
            write(sdk / name / "input")
        header = write(component / "shmem/ccsrc/data_plane/rma.h", "original")
        cann = self.root / "cann"
        write(cann / "opp/version.info", "Version=9.2.0")
        candidate = self.root / "work/vendor"
        write(candidate / "kernel.o")
        request = self.root / "request.json"
        with patch.dict(os.environ, ASCEND_HOME_PATH=str(cann), HP_VENDOR_ORIGIN='{"build_commit":"original"}'), \
                patch.object(VENDOR, "tool_inputs", return_value={"compiler": "fixture"}):
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            VENDOR.built(request, candidate, time.time())
            VENDOR.publish(self.root, [json.loads(request.read_text(encoding="utf-8"))])
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            hit = json.loads(request.read_text(encoding="utf-8"))
            self.assertTrue(hit["reused"])
            write(header, "changed")
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            self.assertFalse(json.loads(request.read_text(encoding="utf-8"))["reused"])
            write(header, "original")
            write(Path(hit["directory"]) / "vendor/kernel.o", "corrupted")
            VENDOR.prepare(self.root, self.root / "native", "arch22", sdk, request)
            self.assertFalse(json.loads(request.read_text(encoding="utf-8"))["reused"])

    @contextmanager
    def staged_build(self) -> Iterator[tuple[SimpleNamespace, WORKSPACE.BuildOutputs]]:
        """Run actual publication with only expensive preparation and native workers replaced."""
        candidate = write(self.root / "staging/candidate/new.so").parent
        wheel = write(self.root / "staging/candidate.whl")
        outputs = WORKSPACE.BuildOutputs(self.root / "dist", self.root / "native/payload/hyper_multicore")
        write(outputs.payload / "old.so")
        write(outputs.distribution / "old.whl")
        replacements = {
            "ROOT": self.root, "NATIVE": self.root / "native", "validate_toolchain": lambda: None,
            "prepare_frameworks": lambda *_: ([], [Path(sys.executable)], [{}]),
            "build_common": lambda *_: (self.root / "common", self.root / "sdk"),
            "build_adapters": lambda *_: ([], [{"pta_version": "fixture"}]),
            "assemble_payload": lambda *_: (candidate, {}), "package_wheel": lambda *_: wheel,
        }
        with patch.multiple(BUILD, **replacements), patch.object(PUBLICATION.SourceGuard, "observe", return_value={}):
            yield SimpleNamespace(all=False, tests=False, native_only=False), outputs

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

    def test_wheel_integrity_rejects_changed_and_missing_payload(self):
        """Payload membership and hashes reject invalid staged wheel contents."""
        content = b"native fixture"
        payload = self.root / "payload"
        write(payload / "build_info.json", "{}")
        write(payload / "adapters/manifest.json", "{}")
        relative = "adapters/fixture/libhyper_multicore_torch.so"
        info = {"payload_sha256": {relative: hashlib.sha256(content).hexdigest(),
                                  "adapters/manifest.json": hashlib.sha256(b"{}").hexdigest()}}
        wheel = self.root / "fixture.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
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

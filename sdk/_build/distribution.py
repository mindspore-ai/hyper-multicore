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
"""Package standalone Python sources and an explicitly built native payload."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_NAME = "_hyper_multicore_bootstrap"
if BOOTSTRAP_NAME not in sys.modules:
    bootstrap_spec = importlib.util.spec_from_file_location(
        BOOTSTRAP_NAME, ROOT / "sdk/_build/_hyper_multicore_bootstrap.py"
    )
    bootstrap_module = importlib.util.module_from_spec(bootstrap_spec)
    sys.modules[BOOTSTRAP_NAME] = bootstrap_module
    bootstrap_spec.loader.exec_module(bootstrap_module)
load_module = sys.modules[BOOTSTRAP_NAME].load_module

BUILD_HELPERS = load_module("artifacts")
COMPONENT_VERSION = BUILD_HELPERS.COMPONENT_VERSION
INPUTS = load_module("products").build_inputs()
POLICY = load_module("products").distribution_policy()
payload = os.environ.get("HYPER_MULTICORE_NATIVE_OUTPUT_ROOT", "").strip()
info = (
    json.loads((Path(payload) / "build_info.json").read_text(encoding="utf-8"))
    if payload and "sdist" not in sys.argv
    else None
)


def get_install_requires() -> list[str]:
    """Read runtime requirements without constraining framework distribution versions."""
    if info is not None and not info.get("complete_package"):
        raise RuntimeError("Wheel requires a complete component plan. Run bash build.sh.")
    path = ROOT / INPUTS.get("requirements", "sdk/tools/requirements.txt") if info is None else (
        ROOT / "sdk/tools/requirements.txt")
    shared = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.strip().startswith("#")]
    if info is None:
        return shared
    return list(dict.fromkeys([*shared, *BUILD_HELPERS.from_metadata(info).python_dependencies]))


class BuildPy(build_py):
    """Copy only a validated, explicitly selected native payload into a wheel."""

    def run(self) -> None:
        """Reject release wheels without native files; use the same assembled package for every wheel."""
        if info is None:
            raise RuntimeError("Native payload required for wheels; run bash build.sh. "
                               "Use a prepared Python tree for Host UT.")
        BUILD_HELPERS.validate_payload(Path(payload), info)
        package_build = Path(self.build_lib) / "hyper_multicore"
        if package_build.exists():
            shutil.rmtree(package_build)
        shutil.copytree(payload, package_build)


class BinaryDistribution(Distribution):
    """Keep native wheel tags specific to the actual Python ABI and Host platform."""

    def has_ext_modules(self) -> bool:
        """Return true because published wheels contain native extensions."""
        return True


setup(
    name=POLICY.name,
    version=info["artifact_version"] if info else COMPONENT_VERSION,
    description=POLICY.summary,
    long_description=load_module("pypi_wheel").package_readme(ROOT, info.get("build_commit") if info else None),
    long_description_content_type="text/markdown",
    url=f"https://github.com/{POLICY.repository}" if POLICY.repository else None,
    license="Apache-2.0",
    license_files=["LICENSE", "Third_Party_Open_Source_Software_Notice"],
    python_requires=BUILD_HELPERS.PYTHON_REQUIRES,
    packages=["hyper_multicore"],
    package_dir={"hyper_multicore": "sdk"} if info else {"": "src"},
    install_requires=get_install_requires(),
    scripts=["sdk/tools/hyper_multicore_set_env.bash", "sdk/tools/hyper_multicore_build_info"],
    include_package_data=False,
    cmdclass={"build_py": BuildPy},
    distclass=BinaryDistribution,
)

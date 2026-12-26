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
"""Ship the offline API and the optional native compiler inputs together."""
from __future__ import annotations

from pathlib import Path
import runpy
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class NativeAssets(build_py):
    """Do not scan the parent checkout, generated build trees or operator workspaces."""

    def run(self) -> None:
        """Stage the SDK development assets in the wheel build directory."""
        super().run()
        root = Path(__file__).resolve().parent
        target = Path(self.build_lib) / "hmc_sdk_native"
        if target.exists():
            shutil.rmtree(target)
        runpy.run_path(str(root / "_assets.py"))["copy_assets"](root, target)
        for name in ("templates", "examples"):
            shutil.copytree(root / name, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Keep the documentation navigable in an extracted development wheel.
        for name in ("test_public_api.py", "test_writer.py", "test_resolve.py", "conftest.py",
                     "runtime_bounds.cpp", "fixtures/scale/component.toml"):
            destination = target / "tests" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "tests" / name, destination)


setup(cmdclass={"build_py": NativeAssets})

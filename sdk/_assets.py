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
from pathlib import Path
import shutil


def copy_assets(root: Path, target: Path) -> None:
    """Copy the native compiler and runtime templates."""
    target.mkdir()
    for name in ("_build", "cmake", "docs", "include", "primitives", "runtime", "third_party", "tools"):
        shutil.copytree(root / name, target / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.so", ".pytest_cache", ".git", "lib", "build"))
    for name in ("build.sh", "checks.py.in", "exports.py.in", "plan.py", "product.py", "set_env.bash",
                 "LICENSE", "Third_Party_Open_Source_Software_Notice", "README.md", "CMakeLists.txt"):
        shutil.copyfile(root / name, target / name)
    for path in root.glob("_*.py"):
        shutil.copyfile(path, target / path.name)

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
"""Verify conflict-free multi-slot MXFP8 gradient team assignment on CPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.common.native_sources import mega_moe_include


class TestMxGradientTeams(unittest.TestCase):
    """Compile and run the host C++ regression for MxGradientTargets."""

    def test_conflict_free_multislot_assignment(self):
        """Compile and run the standalone multi-slot gradient assignment checks."""
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ is required for the gradient team assignment test")
        source = Path(__file__).with_name("mx_gradient_teams_test.cpp")
        with tempfile.TemporaryDirectory() as tmp:
            include = mega_moe_include(Path(tmp), "contracts/mx_replica_edges.h")
            executable = Path(tmp) / "mx_gradient_teams_test"
            subprocess.run(
                [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{include}", str(source), "-o", str(executable)],
                check=True,
                timeout=30,
            )
            result = subprocess.run([str(executable)], check=True, text=True, capture_output=True, timeout=30)
            self.assertIn("PASS", result.stdout)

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
"""Single-device launcher for the optional queued Ascend C operator."""

import os
from pathlib import Path
import subprocess
import sys

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_device_command
from tests.common.multicore._test_env import multicore_adapter_is_available, prepare_multicore_test_environment


@arg_mark(plat_marks=["platform_ascend", "platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_ascendc_symmetric_matmul() -> None:
    """Check symmetric GEMM and fused Newton-Schulz in two fresh matmul environments on one leased NPU."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("Symmetric matmul ST requires a payload built with bash build.sh")
    run_device_command([sys.executable, str(Path(__file__).resolve())], "symmetric_matmul")


if __name__ == "__main__":
    worker = Path(__file__).resolve().with_name("_test_symmetric_matmul.py")
    node = f"{worker}::test_symmetric_operators"
    env = dict(os.environ, TASK_QUEUE_ENABLE="1", CLOSE_MATMUL_K_SHIFT="1")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", node], env=env, check=True)
    del env["CLOSE_MATMUL_K_SHIFT"]
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", f"{node}[asym5]"], env=env, check=True)

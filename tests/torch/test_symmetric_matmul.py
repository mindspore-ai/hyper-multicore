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
from unittest.mock import patch

import pytest

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import multicore_adapter_is_available, prepare_multicore_test_environment


def _run_case(case: str, *, close_k_shift: bool = True) -> None:
    """Launch one NPU worker with the requested matmul K-shift setting."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("Symmetric matmul ST requires a payload built with bash build.sh")
    worker = str(Path(__file__).with_name("_test_symmetric_matmul.py"))
    with patch.dict(os.environ, {"TASK_QUEUE_ENABLE": "1"}):
        if close_k_shift:
            os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"
        else:
            os.environ.pop("CLOSE_MATMUL_K_SHIFT", None)
        run_multicore_case(worker, case, num_proc=1)


@arg_mark(plat_marks=["platform_ascend", "platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_ascendc_symmetric_matmul() -> None:
    """Feature: Ascend C symmetric GEMM.

    Description: Execute Gram and square on a non-default NPU stream.
    Expectation: Results match native matmul, off-diagonal mirrors agree bitwise and guards remain intact.
    """
    _run_case("test_ascendc_symmetric_matmul")


@arg_mark(plat_marks=["platform_ascend", "platform_ascend910b"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
def test_ascendc_fused_ns_step() -> None:
    """Exercise fused Newton–Schulz on Ascend A2, A3, and A5."""
    _run_case("test_ascendc_fused_ns_step")


@pytest.mark.parametrize("close_k_shift", [False, True], ids=["default-matmul", "no-k-shift"])
@arg_mark(plat_marks=["platform_ascend", "platform_ascend910b"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
def test_ascendc_asym5(close_k_shift: bool) -> None:
    """Compare five independent native and fused iterates in a fresh worker per matmul mode."""
    _run_case("test_ascendc_asym5", close_k_shift=close_k_shift)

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
"""Framework-free launcher for the MegaKda head-count gradient oracle across NPU boundaries."""

from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import (
    multicore_adapter_is_available,
    prepare_multicore_test_environment,
    without_inherited_rank_environment,
)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("heads", [8, 16, 32, 64, 96])
def test_mega_kda_head_counts(monkeypatch: pytest.MonkeyPatch, heads: int) -> None:
    """Verify MegaKda forward and backward gradients against PyTorch reference across head counts."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("MegaKda NPU ST requires a payload built with bash build.sh")
    monkeypatch.setenv("MEGAKDA_TEST_HEADS", str(heads))
    worker = str(Path(__file__).resolve().with_name("_test_mega_kda_heads.py"))
    with without_inherited_rank_environment():
        run_multicore_case(worker, "test_head_counts", num_proc=1, timeout=240, device_timeout=900)

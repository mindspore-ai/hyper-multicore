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
"""Launch the single-device MegaKda packed training regression."""

from pathlib import Path

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import (
    multicore_adapter_is_available,
    prepare_multicore_test_environment,
    without_inherited_rank_environment,
)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
def test_mega_kda_packed_training() -> None:
    """Check packed softplus training with empty and unaligned documents."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("MegaKda ST requires a wheel or a source-build payload")
    worker = Path(__file__).with_name("_test_mega_kda.py")
    with without_inherited_rank_environment():
        run_multicore_case(str(worker), "test_mega_kda_packed_training", num_proc=1, timeout=420)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
def test_mega_kda_precision() -> None:
    """Check FP64 gradients and bitwise replay at chunk boundaries."""
    prepare_multicore_test_environment()
    if not multicore_adapter_is_available():
        raise RuntimeError("MegaKda ST requires a wheel or a source-build payload")
    worker = Path(__file__).with_name("_test_mega_kda.py")
    with without_inherited_rank_environment():
        run_multicore_case(str(worker), "test_mega_kda_precision", num_proc=1, timeout=420)

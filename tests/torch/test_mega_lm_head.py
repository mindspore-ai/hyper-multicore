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
"""NPU launcher for MegaLMHead training and symmetric-memory integration."""

import os

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import prepare_multicore_test_environment
from tests.common.port_utils import allocate_port


@arg_mark(
    plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential",
)
def test_mega_lm_head_shmem(monkeypatch) -> None:
    """Run two outstanding forwards, their gradients and an uneven-token DP mean."""
    prepare_multicore_test_environment()
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT", f"tcp://127.0.0.1:{allocate_port()}")
    worker = os.path.join(os.path.dirname(__file__), "_test_mega_lm_head.py")
    run_multicore_case(worker, "test_mega_lm_head_shmem", num_proc=8, timeout=600)

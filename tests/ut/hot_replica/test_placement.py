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
"""Receive bound arithmetic for the device planners."""

from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import receive_limit


def test_receive_limit_is_exact_and_auto_has_no_limit() -> None:
    assert receive_limit(None, 525, 4) is None
    assert receive_limit(102, 525, 4) == 134
    assert receive_limit(100, 525, 4) == 132

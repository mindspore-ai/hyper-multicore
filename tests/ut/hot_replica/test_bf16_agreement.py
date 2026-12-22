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
"""The fast path and the object diagnostic must make the same decision on every rank."""
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import _collective
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import agreement

_PLAN = (1, ((-1,), (0,)), bytes(range(32)))
_OTHER = (1, ((-1,), (0,)), bytes(range(31)) + b"\xff")
_WIDE = (2, ((-1, -1), (0, -1)), _PLAN[2])


@pytest.mark.parametrize("left,right,report,match", [
    (None, None, None, True),
    (_PLAN, _PLAN, None, True),
    (_OTHER, _OTHER, None, True),
    (_PLAN, _OTHER, None, False),
    (None, _PLAN, None, False),
    (_PLAN, (1, ((1,), (-1,)), _PLAN[2]), None, False),
    (_PLAN, None, ("ValueError", "invalid quotas"), False),
    (_WIDE, _WIDE, None, False),
])
def test_agreement(left, right, report, match):
    """A remote plan error or unsupported width triggers the original all-rank fallback."""
    ep = object()

    def gather(output, local, *, group):
        assert group is ep
        assert local.dtype == torch.int32 and local.numel() == 11
        output[:11].copy_(local)
        output[11:].copy_(torch.tensor(agreement._packet(right, report, 2)))

    with patch.object(agreement, "dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        assert agreement.signatures_agree(left, None, group=ep, device=torch.device("cpu")) is match
        dist.get_world_size.assert_called_once_with(ep)


def test_failed_transport_is_terminal():
    """Do not fall back to object collectives after a transport exception."""
    with patch.object(agreement, "dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = RuntimeError("broken group")
        with pytest.raises(_collective.CollectiveConvergenceError, match="broken group"):
            agreement.signatures_agree(None, None, group=None, device=torch.device("cpu"))
        dist.all_gather_object.assert_not_called()

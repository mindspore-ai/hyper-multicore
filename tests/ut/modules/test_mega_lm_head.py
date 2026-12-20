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
"""Projection, target masking and symmetric workspace contracts."""

from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional

from hyper_multicore import MegaLMHead, _collective, shmem


@pytest.mark.parametrize("ignore", [-1, -100])
@pytest.mark.parametrize("all_ignored", [True, False])
def test_loss_and_gradients(ignore, all_ignored):
    """Non-contiguous inputs, custom ignore values, upstream scaling and both gradients."""
    x = torch.randn(3, 2, 7).transpose(0, 1).requires_grad_()
    weight = torch.randn(19, 7, requires_grad=True)
    targets = torch.tensor([[0, 12, ignore], [4, ignore, 18]])
    if all_ignored:
        targets.fill_(ignore)
    head = MegaLMHead()
    assert not head.state_dict()
    actual = head(x, weight, targets, ignore_index=ignore)
    expected = functional.cross_entropy(
        (x @ weight.t()).flatten(0, 1), targets.flatten(), ignore_index=ignore, reduction="sum",
    )
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(actual * 0.37, (x, weight))
    reference = torch.autograd.grad(expected * 0.37, (x, weight))
    torch.testing.assert_close(gradients, reference)


def test_workspace_and_shape_contract():
    """An explicit SHMEM request cannot silently allocate a local tensor instead."""
    x, weight, y = torch.randn(3, 7), torch.randn(9, 7), torch.arange(3)
    with pytest.raises(RuntimeError, match="shared_workspace"):
        MegaLMHead(use_shmem=True)(x, weight, y)
    with pytest.raises(ValueError, match="targets"):
        MegaLMHead()(x, weight, y[:2])
    with pytest.raises(TypeError, match="int64"):
        MegaLMHead()(x, weight, y.float())


@pytest.mark.parametrize("failure", ["synchronize", "barrier", "peer_exit", "training", "exchange"])
def test_shared_memory_release_fences(monkeypatch, failure):
    """Never free unconfirmed memory or gather after a peer has voted to close."""
    stream = Mock()
    monkeypatch.setattr(torch, "npu", Mock(current_stream=Mock(return_value=stream)), raising=False)
    monkeypatch.setattr(shmem, "root_members", lambda _: (0, 1))
    monkeypatch.setattr(shmem, "empty", torch.empty)
    for name in ("acquire", "release", "free", "host_barrier", "all_gather"):
        monkeypatch.setattr(shmem, name, Mock())

    def vote(phase, group):
        del group
        phase.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    if failure == "exchange":
        error = _collective.CollectiveConvergenceError("exchange failed")
        monkeypatch.setattr(_collective, "exchange", Mock(side_effect=error))
    elif failure == "synchronize":
        stream.synchronize.side_effect = RuntimeError("synchronize failed")
    elif failure == "barrier":
        shmem.host_barrier.side_effect = RuntimeError("barrier failed")
    with pytest.raises(RuntimeError, match="peer exited" if failure == "peer_exit" else failure):
        with MegaLMHead.shared_workspace(8, 16) as workspace:
            if failure == "training":
                raise RuntimeError("training failed")
            if failure == "peer_exit":
                workspace.global_mean(torch.tensor(1.0), torch.tensor([1]))
    if failure in ("training", "exchange"):
        shmem.host_barrier.assert_not_called()
        stream.synchronize.assert_not_called()
    shmem.all_gather.assert_not_called()
    if failure == "peer_exit":
        assert shmem.free.call_count == 2
        shmem.release.assert_called_once()
    else:
        shmem.free.assert_not_called()
        shmem.release.assert_not_called()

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
"""Device worker for real HMC SHMEM and NPU projection gradients."""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  # pylint: disable=unused-import
from torch.nn import functional

from hyper_multicore import MegaLMHead


def test_mega_lm_head_shmem() -> None:
    """Use different masks per rank and retain both autograd contexts across workspace reuse."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    torch.manual_seed(41 + rank)
    try:
        weight = torch.randn(4096, 256, device="npu", dtype=torch.bfloat16, requires_grad=True)
        x = torch.randn(256, 256, device="npu", dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 4096, (256,), device="npu")
        labels[:rank + 1] = -100
        head = MegaLMHead(use_shmem=True)
        with MegaLMHead.shared_workspace(256, 4096) as workspace:
            first = head(x, weight, labels)
            second = head(-x, weight, labels)
            actual = torch.autograd.grad(first * 0.125 + second * 0.25, (x, weight))
            count = labels.ne(-100).sum()
            mean = workspace.global_mean(first, count)
            pair = torch.stack((first.detach(), count.float()))
            dist.all_reduce(pair)
            torch.testing.assert_close(mean, pair[0] / pair[1])
            ignored = head(x, weight, torch.full_like(labels, -100))
            torch.testing.assert_close(ignored, torch.zeros_like(ignored))
            for grad in torch.autograd.grad(ignored, (x, weight)):
                torch.testing.assert_close(grad, torch.zeros_like(grad))
        ref = [functional.cross_entropy(functional.linear(h, weight).float(), labels, reduction="sum")
               for h in (x, -x)]
        torch.testing.assert_close((first, second), tuple(ref))
        expected = torch.autograd.grad(ref[0] * 0.125 + ref[1] * 0.25, (x, weight))
        torch.testing.assert_close(actual, expected)
    finally:
        dist.destroy_process_group()

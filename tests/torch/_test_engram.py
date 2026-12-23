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
"""Numerical NPU regression for native Engram operators."""

import os

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from hyper_multicore.torch.ops import hyper_mega_engram_fused


def eager_engram(hidden: torch.Tensor, key_value: torch.Tensor, weight: torch.Tensor,
                 eps: float = 1.0e-6, clamp_value: float = 1.0e-6) -> torch.Tensor:
    """Evaluate the Engram signed-root gate with differentiable Torch operations."""
    key, value = key_value.split(
        [hidden.shape[-2] * hidden.shape[-1], hidden.shape[-1]], dim=-1,
    )
    key = key.float().unflatten(-1, hidden.shape[-2:])
    hidden_fp32 = hidden.float()
    reciprocal_std = torch.rsqrt(hidden_fp32.square().mean(-1) + eps)
    reciprocal_std = reciprocal_std * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hidden_fp32 * weight.float() * key).sum(-1)
    dot = dot * reciprocal_std * hidden.shape[-1] ** -0.5
    root = dot.abs().clamp_min(clamp_value).sqrt()
    gate = torch.sigmoid(torch.where(dot < 0, -root, root))
    return (hidden_fp32 + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


def run_engram(hidden: torch.Tensor, key_value: torch.Tensor, weight: torch.Tensor,
               upstream: torch.Tensor, native: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one forward/backward path and detach its numerical evidence."""
    hidden = hidden.detach().clone().requires_grad_(True)
    key_value = key_value.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    function = hyper_mega_engram_fused if native else eager_engram
    output = function(hidden, key_value, weight)
    output.backward(upstream)
    return output.detach(), hidden.grad.detach(), key_value.grad.detach(), weight.grad.detach()


def test_engram_forward_backward() -> None:
    """Compare native output and all input gradients against the eager reference."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    device = torch.device("npu", torch.npu.current_device())
    # For aligned hidden and key vectors the two RMSNorm gradient terms nearly cancel.
    for dtype in (torch.bfloat16, torch.float16):
        hidden = torch.ones((1, 1, 1, 64), device=device, dtype=dtype)
        key_value = torch.ones((1, 1, 128), device=device, dtype=dtype)
        weight = torch.ones((1, 64), device=device, dtype=torch.float32)
        upstream = torch.ones_like(hidden)
        expected = run_engram(hidden, key_value, weight, upstream, native=False)
        actual = run_engram(hidden, key_value, weight, upstream, native=True)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=1e-6)
        torch.testing.assert_close(actual[2][..., :64], expected[2][..., :64], rtol=0, atol=1e-6)

    for hidden_size in (4096, 4100):
        torch.manual_seed(42)
        hidden = torch.randn((1, 32, 2, hidden_size), device=device, dtype=torch.bfloat16)
        key_value = torch.randn((1, 32, 3 * hidden_size), device=device, dtype=torch.bfloat16)
        weight = torch.randn((2, hidden_size), device=device, dtype=torch.bfloat16)
        upstream = torch.randn_like(hidden)
        expected = run_engram(hidden, key_value, weight, upstream, native=False)
        actual = run_engram(hidden, key_value, weight, upstream, native=True)
        torch.npu.synchronize()
        for index, (actual_tensor, expected_tensor) in enumerate(zip(actual, expected)):
            torch.testing.assert_close(
                actual_tensor,
                expected_tensor,
                rtol=0.02 if index == 0 else 0.05,
                atol=0.02 if index == 0 else 0.05,
                msg=f"Engram tensor {index} mismatch for hidden size {hidden_size}",
            )

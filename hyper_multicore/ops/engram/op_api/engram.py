# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Autograd and metadata APIs for native Engram operators."""
from typing import Any

import torch


class HyperMegaEngramFunction(torch.autograd.Function):
    """Bind the native forward and backward operators as one autograd step."""

    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, key_value: torch.Tensor, weight: torch.Tensor,
                eps: float, clamp_value: float) -> torch.Tensor:
        """Run native forward and retain inputs and statistics for backward."""
        from hyper_multicore.torch.ops import hyper_mega_engram  # pylint: disable=C0415

        ctx.weight_dtype = weight.dtype
        weight_fp32 = weight.float()
        output, *stats = hyper_mega_engram(hidden, key_value, weight_fp32, eps, clamp_value)
        ctx.save_for_backward(hidden, key_value, weight_fp32, *stats)
        ctx.eps = eps
        ctx.clamp_value = clamp_value
        return output

    @staticmethod
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        """Run native backward and restore the input weight dtype."""
        from hyper_multicore.torch.ops import hyper_mega_engram_grad  # pylint: disable=C0415

        hidden, key_value, weight, *stats = ctx.saved_tensors
        grad_hidden, grad_key_value, grad_weight = hyper_mega_engram_grad(
            hidden, key_value, weight, upstream, stats, ctx.eps, ctx.clamp_value,
        )
        return grad_hidden, grad_key_value, grad_weight.to(ctx.weight_dtype), None, None


def hyper_mega_engram_fused(hidden: torch.Tensor, key_value: torch.Tensor, weight: torch.Tensor,
                            eps: float = 1.0e-6, clamp_value: float = 1.0e-6) -> torch.Tensor:
    """Apply the native HyperMegaEngram forward and backward."""
    if hidden.device.type != "npu" or hidden.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("HyperMegaEngram requires an NPU BF16/FP16 hidden tensor")
    if hidden.dim() != 4 or key_value.dim() != 3 or hidden.shape[-1] > 8192:
        raise ValueError("HyperMegaEngram expects [B,S,C,H] hidden with H <= 8192")
    if key_value.shape[-1] != (hidden.shape[-2] + 1) * hidden.shape[-1]:
        raise ValueError("HyperMegaEngram key/value layout does not match the hidden layout")
    return HyperMegaEngramFunction.apply(hidden, key_value, weight, eps, clamp_value)


def engram_unique_rows(global_ids: torch.Tensor, logical_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sorted unique row IDs and inverse indices without a global sort."""
    flat_ids = global_ids.reshape(-1).long()
    if logical_rows > flat_ids.numel():
        return torch.unique(flat_ids, sorted=True, return_inverse=True)
    counts = torch.bincount(flat_ids, minlength=logical_rows)
    unique_ids = torch.nonzero(counts, as_tuple=False).flatten()
    inverse = torch.empty_like(counts)
    inverse[unique_ids] = torch.arange(unique_ids.numel(), device=flat_ids.device)
    return unique_ids, inverse[flat_ids]


def engram_owner_plan(global_ids: torch.Tensor, logical_rows: int, rows_per_owner: int,
                      ep_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unique IDs, inverse indices, EP owners and send counts for one fetch."""
    if rows_per_owner <= 0 or ep_size <= 0:
        raise ValueError("rows_per_owner and ep_size must be positive")
    if logical_rows > rows_per_owner * ep_size:
        raise ValueError("logical_rows exceeds EP table capacity")
    unique_ids, inverse = engram_unique_rows(global_ids, logical_rows)
    owner = torch.div(unique_ids, rows_per_owner, rounding_mode="floor")
    send_counts = torch.bincount(owner, minlength=ep_size).to(torch.long)
    return unique_ids, inverse, owner, send_counts

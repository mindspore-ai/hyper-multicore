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
"""Chunked Engram projection and masked residual gate on Ascend."""
import math
from functools import lru_cache
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from hyper_multicore.torch.ops import _load_native

__all__ = ["mega_engram"]


@lru_cache(maxsize=None)
def _gate_stream(device):
    return torch.npu.Stream(device=device)


def _refine(hidden, kv, weight, output, stats, eps, clamp):
    """Recompute sensitive signed roots and the matching backward statistics in FP32."""
    # Disabled rows have zero reciprocal RMS. Even a zero dot must bypass refinement on those rows.
    active = stats[3] != 0
    rows = torch.nonzero(active & (stats[1].abs() < max(0.002, 2 * clamp))).flatten()
    if not rows.numel():
        return
    width = hidden.size(-1)
    packed = kv.view(-1, width)
    for indices in rows.split(512):
        token, channel = indices // 4, indices % 4
        x = hidden.view(-1, width).index_select(0, indices).float()
        key = packed.index_select(0, token * 5 + channel)
        value = packed.index_select(0, token * 5 + 4)
        raw = (x * weight.index_select(0, channel) * key).sum(-1)
        rx = torch.rsqrt(x.square().mean(-1) + eps)
        rk = torch.rsqrt(key.square().mean(-1) + eps)
        dot = raw * (rx * rk) * width**-0.5
        root = dot.abs().clamp_min(clamp).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -root, root))
        for dest, corrected in zip(stats.unbind(), (raw, dot, gate, rx, rk)):
            dest.index_copy_(0, indices, corrected)
        output.view(-1, width).index_copy_(0, indices, (x + gate[:, None] * value).to(hidden.dtype))


def _project_and_gate(embeddings, projection, hidden, weight, mask, eps, clamp, chunk_tokens):
    """Project on the caller stream and dispatch a gate as each chunk becomes ready."""
    tokens = mask.numel()
    width = hidden.size(-1)
    inputs = embeddings.view(tokens, -1)
    x = hidden.view(tokens, 4, width)
    kv = inputs.new_empty((tokens, 5 * width))
    output = torch.empty_like(x)
    stats = inputs.new_empty((5, tokens * 4))
    producer = torch.npu.current_stream(hidden.device)
    consumer = _gate_stream(hidden.device)
    try:
        for start in range(0, tokens, chunk_tokens):
            end = min(start + chunk_tokens, tokens)
            tile = slice(start, end)
            torch.mm(inputs[tile], projection.t(), out=kv[tile])
            consumer.wait_stream(producer)
            with torch.npu.stream(consumer):
                torch.ops.hyper_multicore.mega_engram_gate_out(
                    x[tile],
                    kv[tile],
                    weight,
                    mask[tile],
                    eps,
                    clamp,
                    output=output[tile],
                    stats=stats[:, 4 * start : 4 * end],
                )
    finally:
        # Rejoin on error too, before the producer can reuse any tile's storage.
        producer.wait_stream(consumer)
    _refine(x, kv, weight, output, stats, eps, clamp)
    return output.view_as(hidden), kv, stats


class _MegaEngram(torch.autograd.Function):
    """Each forward owns its projected keys, shared value and gate statistics."""

    @staticmethod
    def forward(
        ctx: Any,
        embeddings: torch.Tensor,
        projection: torch.Tensor,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        mask: torch.Tensor,
        eps: float,
        clamp: float,
        chunk_tokens: int,
    ) -> torch.Tensor:
        """Keep this invocation's KV and corrected statistics for the gradient kernel."""
        mask = mask.reshape(-1).int().contiguous()
        with torch.autocast(hidden.device.type, enabled=False):
            output, kv, stats = _project_and_gate(
                embeddings, projection, hidden, weight, mask, eps, clamp, chunk_tokens
            )
        ctx.save_for_backward(embeddings, projection, hidden, weight, mask, kv, stats)
        ctx.scalars = (eps, clamp)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Propagate the fused gate gradient through the bias-free projection."""
        embeddings, projection, hidden, weight, mask, kv, stats = ctx.saved_tensors
        x = hidden.view(-1, 4, hidden.size(-1))
        with torch.autocast(hidden.device.type, enabled=False):
            dx, dkv, dw = torch.ops.hyper_multicore.mega_engram_gate_grad(
                x, kv, weight, mask, stats, grad_output.contiguous().view_as(x), *ctx.scalars
            )
            de = (dkv @ projection).view_as(embeddings) if ctx.needs_input_grad[0] else None
            dp = dkv.t() @ embeddings.flatten(0, 1) if ctx.needs_input_grad[1] else None
        return de, dp, dx.view_as(hidden), dw, None, None, None, None


def _hidden_shape(hidden):
    """Validate token and workspace limits shared by the two kernels."""
    if hidden.ndim != 4 or hidden.size(2) != 4 or hidden.dtype != torch.bfloat16:
        raise ValueError("expected BF16 hidden [B, S, 4, H]")
    batch, seq, _, width = hidden.shape
    if not 0 < batch * seq <= 8192 or not 0 < width <= 8192 or width % 32:
        raise ValueError("expected 1..8192 tokens and H a multiple of 32 in [32, 8192]")
    return batch, seq, width


def _check_layout(embeddings, projection, hidden, weight, mask):
    """Check the four channel weights, shared value and token mask before allocating KV."""
    batch, seq, width = _hidden_shape(hidden)
    if embeddings.ndim != 3 or embeddings.shape[:2] != (batch, seq) or not 0 < embeddings.size(2) <= 8192:
        raise ValueError("expected embeddings [B, S, K] with K in [1, 8192]")
    if projection.shape != (5 * width, embeddings.size(2)) or weight.shape != (4, width):
        raise ValueError("expected projection [5H, K] and weight [4, H]")
    if any(t.dtype != torch.float32 for t in (embeddings, projection, weight)):
        raise ValueError("embeddings, projection and weight must be FP32")
    if mask.shape != (batch, seq) or mask.dtype not in (torch.bool, torch.int32):
        raise ValueError("expected bool or int32 mask [B, S]")


def mega_engram(
    embeddings: torch.Tensor,
    projection: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-5,
    clamp: float = 1e-6,
    *,
    chunk_tokens: int = 2304,
) -> torch.Tensor:
    """Apply bias-free WKV projection and a masked four-channel residual gate.

    Args:
        embeddings: Finite FP32 lookup result [B, S, K], including masked rows.
        projection: FP32 WKV weight [5H, K], with four keys followed by a shared value.
        hidden: BF16 residual input [B, S, 4, H].
        weight: FP32 product of query and key weights [4, H].
        mask: Boolean or int32 [B, S]. Zero bypasses the update.
        eps: Positive RMS normalization epsilon.
        clamp: Positive floor for the absolute dot product before the signed square root.
        chunk_tokens: Maximum number of flattened tokens in each projection.

    Returns:
        BF16 output shaped like hidden. Supports first-order gradients for the four floating inputs.
    """
    _check_layout(embeddings, projection, hidden, weight, mask)
    if not isinstance(chunk_tokens, int) or isinstance(chunk_tokens, bool) or chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    if not all(math.isfinite(v) and v > 0 for v in (eps, clamp)):
        raise ValueError("eps and clamp must be finite and positive")
    if hidden.device.type != "npu" or any(t.device != hidden.device for t in (embeddings, projection, weight, mask)):
        raise ValueError("all inputs must be on the same NPU")
    _load_native()
    if not hasattr(torch.ops.hyper_multicore, "mega_engram_gate_out"):
        raise RuntimeError("MegaEngram requires an adapter built for NPU_ARCH=2201")
    with torch.npu.device(hidden.device):
        return _MegaEngram.apply(
            embeddings.contiguous(),
            projection.contiguous(),
            hidden.contiguous(),
            weight.contiguous(),
            mask,
            eps,
            clamp,
            chunk_tokens,
        )

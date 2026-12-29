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
"""Optional FLA arithmetic for comparing packed Ulysses layers at identical rounding points."""
from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

import torch
from torch.nn import functional as F


def fla_ulysses(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    g_out: torch.Tensor,
    *,
    conv_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    log_scale: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    offsets: tuple[int, ...],
    cp_rank: int,
    cp_size: int,
    exchange: Callable[[torch.Tensor, int, int], torch.Tensor],
) -> torch.Tensor:
    """Use FLA convolution and chunk recurrence, keeping the output gate on the sequence shard."""
    try:
        causal_conv1d = import_module("fla.modules.conv").causal_conv1d
        chunk_kda = import_module("fla.ops.kda").chunk_kda
    except (ImportError, AttributeError) as error:
        raise ImportError("MegaKda backend='fla' requires the Ascend FLA convolution and KDA ops") from error
    heads, width = log_scale.numel(), norm_weight.numel()
    local_heads = heads // cp_size
    first = cp_rank * local_heads
    selected = slice(first, first + local_heads)
    total = offsets[-1]
    # Send a single record per head. The gate only participates after the inverse exchange.
    features = [item.reshape(1, -1, heads, width) for item in (q, k, v, g)]
    features.append(beta.reshape(1, -1, heads, 1))
    merged = exchange(torch.cat(features, dim=-1), 2, 1)
    qkv, logits, rates = merged.split((3 * width, width, 1), dim=-1)
    qkv = qkv.reshape(1, total, local_heads, 3, width).transpose(2, 3).reshape(1, total, -1)
    filters = torch.cat([w.reshape(heads, width, 4)[selected] for w in conv_weights]).reshape(-1, 4)
    segments = []
    for start, end in zip(offsets, offsets[1:]):
        projected, _ = causal_conv1d(
            qkv[:, start:end].contiguous(), weight=filters, activation=None, backend="triton"
        )
        segments.append(F.silu(projected))
    convolved = torch.cat(segments, dim=1).view(1, total, 3, local_heads, width)
    query, key, value = (part.contiguous() for part in convolved.unbind(dim=2))
    decay = -log_scale[selected].exp().view(1, 1, -1, 1) * F.softplus(
        logits.float() + bias.view(heads, width)[selected]
    )
    recurrent, _ = chunk_kda(
        q=query, k=key, v=value, g=decay.contiguous(), beta=rates.squeeze(-1).float().sigmoid().contiguous(),
        scale=width ** -0.5, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False, safe_gate=False, chunk_size=64, disable_recompute=True,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int64, device=q.device),
    )
    output = exchange(recurrent.to(q.dtype), 1, 2).float()
    normalized = output * torch.rsqrt(output.square().mean(dim=-1, keepdim=True) + eps)
    scaled = (normalized * norm_weight.float()).to(q.dtype).reshape_as(q)
    return (scaled.float() * g_out.float().sigmoid()).to(q.dtype)

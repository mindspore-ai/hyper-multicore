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
"""Independent pre-FC2 reference for MXFP8 GroupQuant with an FP32 origin."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _mx_blocks(values):
    """Encode 32-element blocks with E8M0 scales and saturating E4M3FN casts."""
    blocks = values.unflatten(-1, (-1, 32))
    maximum = blocks.abs().amax(-1)
    # Keep exact powers of two and round the remaining scales up.
    scaled = maximum * (1.0 / 448.0)
    mantissa, exponent = torch.frexp(scaled)
    exponent = (exponent - (mantissa == 0.5).int()).clamp_min(-127)
    exponent = torch.where(maximum == 0, -127, exponent)
    inverse = torch.where(maximum == 0, 0.0, torch.exp2(-exponent.float()))
    data = (blocks * inverse.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return data.flatten(-2), (exponent + 127).byte().unflatten(-1, (-1, 2))


def weighted_swiglu_reference(
    up: torch.Tensor, probability: torch.Tensor, group: torch.Tensor, clamp_limit: float | None = None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Evaluate activation on the source device and pack each expert independently on CPU."""
    gate, linear = up.float().chunk(2, dim=-1)
    if clamp_limit is not None:
        gate = gate.clamp(max=clamp_limit)
        linear = linear.clamp(-clamp_limit, clamp_limit)
    origin = (gate * torch.sigmoid(gate)) * linear
    weighted = (origin * probability.float().reshape(-1, 1)).cpu()
    row, row_scale = _mx_blocks(weighted)
    rows, width = weighted.shape
    column = torch.empty_like(row)
    column_scale = torch.zeros(((rows + 63) // 64 + group.numel(), width, 2), dtype=torch.uint8)
    start = 0
    for expert, end in enumerate(group.tolist()):
        if start == end:
            continue
        padded = F.pad(weighted[start:end].T, (0, (start - end) % 64))
        data, scale = _mx_blocks(padded)
        column[start:end] = data.T[:end - start]
        offset = start // 64 + expert
        column_scale[offset:offset + scale.shape[1]] = scale.transpose(0, 1)
        start = end
    return tuple(x.to(up.device) for x in (row, row_scale, column, column_scale)), origin


def weighted_swiglu_grad_reference(
    up: torch.Tensor, probability: torch.Tensor, da: torch.Tensor, clamp_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 derivatives. Cast dU once before grouped MXFP8 quantization."""
    gate_raw, linear_raw = up.float().chunk(2, dim=-1)
    gate, linear = gate_raw, linear_raw
    if clamp_limit is not None:
        gate = gate.clamp(max=clamp_limit)
        linear = linear.clamp(-clamp_limit, clamp_limit)
    sigmoid = torch.sigmoid(gate)
    silu = gate * sigmoid
    grad = da.float() * probability.float().reshape(-1, 1)
    dgate = grad * linear * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    dlinear = grad * silu
    if clamp_limit is not None:
        dgate = torch.where(gate_raw <= clamp_limit, dgate, 0.0)
        dlinear = torch.where(linear_raw.abs() <= clamp_limit, dlinear, 0.0)
    dp = (da.float() * (silu * linear)).sum(dim=-1)
    return torch.cat((dgate, dlinear), dim=-1).to(da.dtype), dp.reshape_as(probability)

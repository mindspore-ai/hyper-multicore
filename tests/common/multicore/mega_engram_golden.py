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
"""Independent PyTorch reference and numerical checks for MegaEngram."""
import math

import torch


def engram_reference(
    embeddings: torch.Tensor, projection: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Evaluate the full projection and masked gate using independent PyTorch ops."""
    width = hidden.size(-1)
    keys, value = (embeddings @ projection.t()).split((4 * width, width), dim=-1)
    keys = keys.view_as(hidden)
    x = hidden.float()
    scale = torch.rsqrt(x.square().mean(-1) + 1.0e-5) * torch.rsqrt(keys.square().mean(-1) + 1.0e-5)
    dot = (x * weight * keys).sum(-1) * scale * width**-0.5
    root = dot.abs().clamp_min(1.0e-6).sqrt()
    gate = torch.where(dot < 0, -root, root).sigmoid()
    update = (x + gate.unsqueeze(-1) * value.unsqueeze(-2)).bfloat16()
    return torch.where(mask[..., None, None], update, hidden)


def check_engram_error(actual: torch.Tensor, expected: torch.Tensor, name: str) -> float:
    """Check the full relative L2 error with bounded scratch space, requiring exact zero for zero references."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    squared_error = 0.0
    squared_norm = 0.0
    # The full projection gradient alone is nearly 1 GiB. Keep temporary FP32 buffers bounded.
    block = 4 * 1024 * 1024
    for result, target in zip(actual.detach().flatten().split(block), expected.detach().flatten().split(block)):
        squared_error += (result.float() - target.float()).square().sum().item()
        squared_norm += target.float().square().sum().item()
    assert math.isfinite(squared_error) and math.isfinite(squared_norm), name
    if squared_norm == 0:
        assert squared_error == 0, (name, squared_error)
        return 0.0
    relative = math.sqrt(squared_error / squared_norm)
    assert relative <= 0.003, (name, relative)
    return relative

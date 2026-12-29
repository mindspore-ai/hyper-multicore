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

"""CPU token recurrence for the softplus, CP1, single-document regression."""

import torch
import torch.nn.functional as F

PARAMETERS = ("q_conv1d_weight", "k_conv1d_weight", "v_conv1d_weight", "A_log", "dt_bias", "o_norm_weight")


def reference(
    tensors: tuple[torch.Tensor, ...], dy: torch.Tensor, eps: float, scale: float,
) -> tuple[torch.Tensor, ...]:
    """Use actual input and parameter values before promotion, including any BF16 rounding."""
    width = 128
    length, heads = tensors[4].shape
    args = tuple(value.detach().cpu().double().requires_grad_() for value in tensors)
    q, k, v, decay, beta, gate, wq, wk, wv, log_scale, bias, norm = args

    def convolve(tensor: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Apply a four-tap causal convolution followed by SiLU."""
        padded = F.pad(tensor, (0, 0, 3, 0))
        filtered = sum(padded[i:i + length] * weights[:, 0, i] for i in range(4))
        return F.silu(filtered).view(length, heads, width)

    def normalize(tensor: torch.Tensor) -> torch.Tensor:
        """Normalize each query or key across channels."""
        return tensor * (tensor.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

    q = normalize(convolve(q, wq))
    k = normalize(convolve(k, wk))
    v = convolve(v, wv)
    g = F.softplus((decay + bias).view(length, heads, width), threshold=50)
    retention = (-log_scale.exp().view(1, heads, 1) * g).exp()
    state = q.new_zeros(heads, width, width)
    projected = []
    for qt, kt, vt, factor, rate in zip(*(x.unbind() for x in (q, k, v, retention, beta.sigmoid()))):
        prior = state * factor.unsqueeze(-1)
        innovation = rate[:, None] * (vt - (kt[:, None] @ prior).squeeze(1))
        state = prior + kt[:, :, None] * innovation[:, None]
        projected.append((qt[:, None] @ state).squeeze(1))
    out = torch.stack(projected) * scale
    out = out * (out.square().mean(-1, keepdim=True) + eps).rsqrt()
    y = (out * norm * gate.view_as(out).sigmoid()).reshape_as(dy)
    gradients = torch.autograd.grad(y, args, dy.detach().cpu().double())
    return (y.detach(), *gradients)

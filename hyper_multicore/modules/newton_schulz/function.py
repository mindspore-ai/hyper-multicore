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
"""Fused BF16 Newton–Schulz iteration for Ascend NPUs."""

import math
from collections.abc import Sequence
from functools import lru_cache

import torch

from hyper_multicore.torch.ops import newton_schulz_step


@lru_cache(maxsize=None)
def _fused_ns_max_width(device: torch.device) -> int:
    name = torch.npu.get_device_name(device).lower()
    if name.startswith(("ascend910b", "ascend910_93")):
        # The 2201 Cube input copy encodes the contiguous stride as uint16.
        return 2**16 - 1
    if name.startswith("ascend950"):
        # The vector epilogue stores the row gap in 32-byte blocks.
        return (2**16 - 1) * 16 + 64
    return 0


def _supports_fused_ns(inputs: torch.Tensor) -> bool:
    if inputs.device.type != "npu" or inputs.dtype != torch.bfloat16 or inputs.ndim not in (2, 3):
        return False
    rows, cols = inputs.shape[-2:]
    return (
        0 < inputs.numel() <= 2**31 - 1
        and rows % 64 == 0
        and cols % 64 == 0
        and max(rows, cols) <= _fused_ns_max_width(inputs.device)
    )


def _validate_iteration(coefficients, epsilon):
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if not coefficients or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in coefficients):
        raise ValueError("coefficients must be a nonempty sequence of finite triples")


@lru_cache(maxsize=16)
def _a3_batch_size(device, shape):
    if torch.npu.get_device_name(device).lower() == "ascend910_9382":
        if shape in ((4, 2816, 4096), (8, 2816, 4096)):
            return 4
        if shape == (4, 4096, 1408):
            return 4
        if shape in ((8, 4096, 1408), (16, 4096, 1408), (24, 4096, 1408)):
            return 8
        if shape in ((12288, 4096), (10944, 4096)):
            return 1
    return None


def _fused_matrix_batches(source, coefficients, epsilon, batch_size, *, reuse_input=False):
    """Reuse one rectangular scratch bank and two Gram banks across matrix batches."""
    norms = source.norm(dim=(-2, -1), keepdim=True) + epsilon
    result = source if reuse_input else source.new_empty(source.shape)
    scratch = source.new_empty((batch_size, *source.shape[-2:]))
    gram = source.new_empty((batch_size, source.size(-2), source.size(-2)))
    poly = torch.empty_like(gram)
    for start in range(0, source.size(0), batch_size):
        inputs = source[start:start + batch_size]
        output = result[start:start + batch_size]
        size = inputs.size(0)
        # Choose the initial bank so that the final round writes directly to the result.
        x, out = (scratch[:size], output) if len(coefficients) % 2 else (output, scratch[:size])
        torch.div(inputs, norms[start:start + size], out=x)
        for a, b, c in coefficients:
            newton_schulz_step(x, a, b, c, gram=gram[:size], poly=poly[:size], out=out)
            x, out = out, x
    return result


@torch.no_grad()
def newton_schulz(
    x: torch.Tensor, *, coefficients: Sequence[tuple[float, float, float]], epsilon: float,
    reuse_input: bool = False,
) -> torch.Tensor:
    """Orthogonalize a floating-point matrix or matrix batch, without tracking gradients.

    Normalize each matrix by its Frobenius norm plus epsilon and apply one
    quintic iteration per coefficient triple. Eligible BF16 Ascend matrices
    use the fused kernel. Other floating-point matrices use Torch matmul.
    The result preserves the input shape, dtype and device.

    With reuse_input enabled, the caller transfers ownership of the input
    storage to this operation. The input must have been allocated and used
    exclusively on the current stream. For eligible contiguous batches with
    an odd number of iterations, the result can use the input storage.
    """
    if x.ndim not in (2, 3) or not x.is_floating_point():
        raise ValueError("newton_schulz requires a floating-point matrix or matrix batch")
    _validate_iteration(coefficients, epsilon)
    fused = _supports_fused_ns(x)
    transposed = x.size(-2) > x.size(-1)
    batch_size = _a3_batch_size(x.device, tuple(x.shape)) if fused and x.is_contiguous() else None
    if transposed:
        x = x.mT
    if batch_size is not None and x.ndim == 3:
        overwrite = reuse_input and not transposed and len(coefficients) % 2 == 1
        result = _fused_matrix_batches(x, coefficients, epsilon, batch_size, reuse_input=overwrite)
        return result.mT if transposed else result
    norms = x.norm(dim=(-2, -1), keepdim=True) + epsilon
    if batch_size == 1:
        source = x
        x = source.new_empty(source.shape)
        torch.div(source, norms, out=x)
    else:
        x = x / norms
        if fused:
            x = x.contiguous()
    gram = x.new_empty((*x.shape[:-1], x.size(-2)))
    poly = torch.empty_like(gram)
    out = x.new_empty(x.shape)
    for a, b, c in coefficients:
        if fused:
            newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
            x, out = out, x
        else:
            torch.matmul(x, x.mT, out=gram)
            torch.matmul(gram, gram, out=poly)
            gram.mul_(b).add_(poly.mul_(c))
            torch.matmul(gram, x, out=out)
            x.mul_(a).add_(out)
    return x.mT if transposed else x

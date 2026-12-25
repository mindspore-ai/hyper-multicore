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
"""Check masked Engram outputs and all floating gradients on one NPU."""
import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from hyper_multicore.torch.mega_engram import mega_engram
from tests.common.multicore.mega_engram_golden import check_engram_error, engram_reference


def _check(inputs, mask, dy, chunk):
    """Check all four input gradients, including exact bypass on inactive rows."""
    expected = engram_reference(*inputs, mask)
    actual = mega_engram(*inputs, mask, chunk_tokens=chunk)
    grads = torch.autograd.grad(actual, inputs, dy)
    reference = torch.autograd.grad(expected, inputs, dy)
    check_engram_error(actual, expected, "output")
    for name, result, target in zip(("embeddings", "projection", "hidden", "weight"), grads, reference):
        check_engram_error(result, target, name)
    if not mask.all().item():
        assert torch.equal(actual[~mask], inputs[2][~mask])
        assert torch.equal(grads[2][~mask], dy[~mask])
        assert not grads[0][~mask].any().item()
    for channel in range(4):
        check_engram_error(grads[3][channel], reference[3][channel], f"weight[{channel}]")


def _check_cancellation():
    """A wrong FP32 product order moves a zero dot outside the 0.002 refinement window."""
    width = 8192
    embeddings = torch.zeros(1, 1, 32)
    embeddings[..., 0] = 1.0
    projection = torch.zeros(5, width, 32)
    projection[:4, :2, 0] = torch.tensor([1.1, -1.0])
    projection[4, :, 0] = 1.0
    hidden = torch.zeros(1, 1, 4, width, dtype=torch.bfloat16)
    hidden[..., :2] = torch.tensor([1.5, 1.0])
    weight = torch.zeros(4, width)
    weight[:, 0] = 624.0
    weight[:, 1] = 1.5 * weight[:, 0] * projection[0, 0, 0]
    tensors = (embeddings, projection.flatten(0, 1), hidden, weight)
    inputs = tuple(t.to("npu").requires_grad_() for t in tensors)
    mask = torch.ones(1, 1, dtype=torch.bool, device="npu")
    _check(inputs, mask, torch.ones_like(inputs[2]), 1)


def _check_boundaries():
    """Check individual gradients on both sides of the clamp and the refinement threshold."""
    width = 32
    embeddings = torch.ones(1, 1, 1, device="npu", requires_grad=True)
    projection = torch.ones(5 * width, 1, device="npu", requires_grad=True)
    hidden = torch.ones(1, 1, 4, width, dtype=torch.bfloat16, device="npu", requires_grad=True)
    mask = torch.ones(1, 1, dtype=torch.bool, device="npu")
    for threshold in (1.0e-6, 0.002):
        weight = torch.zeros(4, width)
        weight[:, 0] = torch.tensor([-1.01, -0.99, 0.99, 1.01]) * threshold * width**0.5 * 1.00001
        inputs = (embeddings, projection, hidden, weight.to("npu").requires_grad_())
        _check(inputs, mask, torch.ones_like(hidden), 1)


def _check_gate_weights(inputs, mask, dy, chunk):
    """Verify the caller's query and key scale gradients on fixed inputs."""
    query = inputs[3]
    key = torch.linspace(0.75, 1.25, query.numel(), device=query.device).view_as(query).requires_grad_()
    reference = engram_reference(*inputs[:3], query * key, mask)
    output = mega_engram(*inputs[:3], query * key, mask, chunk_tokens=chunk)
    expected = torch.autograd.grad(reference, (query, key), dy)
    actual = torch.autograd.grad(output, (query, key), dy)
    for name, result, target in zip(("q_weight", "k_weight"), actual, expected):
        check_engram_error(result, target, name)


def test_mega_engram_parity() -> None:
    """Cover the last short tile, masked identity, near-zero rows and a width crossing 4096."""
    generator = torch.Generator().manual_seed(880)

    def _sample(*shape):
        return torch.randn(shape, generator=generator).to("npu")

    for tokens, width, inner, chunk in ((1024, 512, 384, 288), (10, 8192, 32, 8)):
        embeddings = _sample(1, tokens, inner)
        projection = _sample(5 * width, inner) * inner**-0.5
        hidden = _sample(1, tokens, 4, width).bfloat16()
        weight = _sample(4, width)
        weight[0].zero_()
        mask = (torch.arange(tokens, device="npu") % 8 != 0).view(1, tokens)
        inputs = tuple(t.requires_grad_() for t in (embeddings, projection, hidden, weight))
        dy = _sample(*hidden.shape).bfloat16()
        _check(inputs, mask, dy, chunk)
        _check_gate_weights(inputs, mask, dy, chunk)
    _check_cancellation()
    _check_boundaries()

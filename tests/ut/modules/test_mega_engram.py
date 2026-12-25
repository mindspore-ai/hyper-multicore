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
"""Exercise the Engram adapter without loading the native library."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.torch.mega_engram import _MegaEngram, _refine, mega_engram


def _inputs():
    generator = torch.Generator().manual_seed(880)
    return [
        torch.randn(2, 3, 16, generator=generator, requires_grad=True),
        torch.randn(160, 16, generator=generator, requires_grad=True),
        torch.randn(2, 3, 4, 32, dtype=torch.bfloat16, generator=generator, requires_grad=True),
        torch.ones(4, 32, requires_grad=True),
        torch.tensor([[True, False, True], [True, False, True]]),
    ]


@pytest.mark.parametrize(
    "index,invalid,reason",
    [
        (0, torch.zeros(2, 3, 0), "embeddings"),
        (1, torch.zeros(159, 16), "projection"),
        (2, torch.zeros(2, 3, 4, 33, dtype=torch.bfloat16), "multiple"),
        (3, torch.zeros(4, 32, dtype=torch.bfloat16), "FP32"),
        (4, torch.ones(2, 3), "mask"),
    ],
)
def test_invalid_layout(index, invalid, reason):
    """Reject bad shapes and dtypes before attempting to load native code."""
    inputs = _inputs()
    inputs[index] = invalid
    with pytest.raises(ValueError, match=reason):
        mega_engram(*inputs)


@pytest.mark.parametrize(
    "options",
    [{"eps": 0}, {"clamp": float("nan")}, {"chunk_tokens": 0}, {"chunk_tokens": True}, {"chunk_tokens": 1.5}, {}],
)
def test_options_and_cpu_rejection(options):
    """CPU calls and invalid scalar options fail explicitly."""
    with pytest.raises(ValueError, match=next(iter(options), "NPU")):
        mega_engram(*_inputs(), **options)


def test_refine_signed_root_and_mask():
    """Correct both signs and exact zero across a 512-row boundary, preserving inactive rows."""
    hidden = torch.ones(130, 4, 32, dtype=torch.bfloat16)
    kv = torch.ones(130, 5 * 32)
    weight = torch.tensor([0.0, 1.0e-4, -1.0e-4, 1.0])[:, None].expand(4, 32)
    stats = torch.ones(5, 520)
    stats[1].zero_()
    stats[3, :4] = 0
    stats[1, 7] = 1
    out = torch.zeros_like(hidden)
    _refine(hidden, kv, weight, out, stats, 1.0e-5, 1.0e-6)
    assert not out[0].any() and not out[1, 3].any()
    assert stats[2, 7] == 1
    dot = weight[:, 0] * (32**0.5 / 1.00001)
    root = dot.abs().clamp_min(1.0e-6).sqrt()
    gate = torch.where(dot < 0, -root, root).sigmoid()
    torch.testing.assert_close(stats[1, -4:], dot)
    torch.testing.assert_close(stats[2, -4:], gate)
    torch.testing.assert_close(out[-1, :, 0], (1 + gate).bfloat16())


def test_refine_cancelling_products():
    """Use the eager multiplication order for both the output and the saved dot."""
    width = 8192
    hidden = torch.zeros(1, 4, width, dtype=torch.bfloat16)
    hidden[:, :, :2] = torch.tensor([1.5, 1.0])
    kv = torch.zeros(1, 5, width)
    kv[:, :4, :2] = torch.tensor([1.1, -1.0])
    kv[:, 4] = 1.0
    weight = torch.zeros(4, width)
    weight[:, 0] = 624.0
    weight[:, 1] = 1.5 * weight[:, 0] * kv[0, 0, 0]
    stats = torch.ones(5, 4)
    stats[1].fill_(0.001)
    output = torch.empty_like(hidden)
    _refine(hidden, kv.flatten(1), weight, output, stats, 1.0e-5, 1.0e-6)
    assert not stats[:2].any()
    expected_gate = torch.tensor(0.001).sigmoid()
    torch.testing.assert_close(stats[2], expected_gate.expand(4))
    torch.testing.assert_close(output, (hidden.float() + expected_gate).bfloat16())


def _streams(monkeypatch):
    events = []
    producer = SimpleNamespace(wait_stream=lambda _: events.append("join"))
    consumer = SimpleNamespace(wait_stream=lambda _: events.append("ready"))
    npu = SimpleNamespace(
        current_stream=lambda _: producer, Stream=lambda **_: consumer, stream=lambda _: nullcontext()
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr("hyper_multicore.torch.mega_engram._gate_stream", lambda _: consumer)
    return events


def test_chunk_tail_and_saved_context(monkeypatch):
    """Run a linear stand-in gate to check projection gradients and two outstanding forwards."""
    events = _streams(monkeypatch)

    def _forward(x, kv, weight, mask, eps, clamp, *, output, stats):
        del weight, eps, clamp
        events.append(len(kv))
        assert mask.dtype == torch.int32
        stats.fill_(1.0)
        stats[0].copy_(kv[:, :4].flatten())
        output.copy_(x + kv[:, :128].view_as(x) * mask[:, None, None])

    def _backward(x, kv, weight, mask, stats, dy, eps, clamp):
        del x, eps, clamp
        torch.testing.assert_close(stats[0], kv[:, :4].flatten())
        grad = torch.zeros_like(kv)
        grad[:, :128] = dy.flatten(1).float() * mask[:, None]
        return dy, grad, torch.zeros_like(weight)

    ops = SimpleNamespace(mega_engram_gate_out=_forward, mega_engram_gate_grad=_backward)
    monkeypatch.setattr(torch.ops, "hyper_multicore", ops)
    emb, proj, hidden, weight, mask = _inputs()
    first = _MegaEngram.apply(emb, proj, hidden, weight, mask, 1.0e-5, 1.0e-6, 4)
    assert events == ["ready", 4, "ready", 2, "join"]
    second = _MegaEngram.apply(emb * 2, proj, hidden, weight, ~mask, 1.0e-5, 1.0e-6, 8)
    torch.autograd.grad(second.sum(), emb)
    expected = (hidden + (emb @ proj[:128].t()).view_as(hidden) * mask[..., None, None]).bfloat16()
    torch.testing.assert_close(first, expected)
    actual = torch.autograd.grad(first.sum(), (emb, proj, hidden))
    reference = torch.autograd.grad(expected.sum(), (emb, proj, hidden))
    for result, target in zip(actual, reference):
        torch.testing.assert_close(result, target)


def test_rejoin_after_error(monkeypatch):
    """A failed gate still joins the caller stream before buffers leave scope."""
    events = _streams(monkeypatch)

    def _fail(*_args, **_kwargs):
        raise RuntimeError("gate submission failed")

    monkeypatch.setattr(torch.ops, "hyper_multicore", SimpleNamespace(mega_engram_gate_out=_fail))
    with pytest.raises(RuntimeError, match="gate submission failed"):
        _MegaEngram.apply(*_inputs(), 1.0e-5, 1.0e-6, 4)
    assert events == ["ready", "join"]

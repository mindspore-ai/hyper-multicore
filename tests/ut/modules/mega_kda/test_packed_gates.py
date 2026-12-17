# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of gate projection ownership and chunk alignment."""

import pytest
import torch
from torch.nn.functional import linear

from hyper_multicore.modules.mega_kda import module
from hyper_multicore.modules.mega_kda.gates import check_gate_inputs, gate_backward


@pytest.mark.parametrize("length", [1, 63, 64, 65, 127, 128, 192])
@pytest.mark.parametrize("freeze", [None, 0, 1, 2, 3, 4])
def test_unpadded_gate_grads(length, freeze):
    gen = torch.Generator().manual_seed(910)
    args = [torch.randn(shape, generator=gen, dtype=torch.double, requires_grad=i != freeze)
            for i, shape in enumerate(((length, 12), (4, 12), (16, 4), (2, 12), (16, 12)))]
    x, wa, wb, beta, gate = args
    out = (linear(linear(x, wa), wb), linear(x, beta), linear(x, gate))
    grad = tuple(torch.randn(t.shape, generator=gen, dtype=t.dtype) for t in out)
    expected = torch.autograd.grad(out, [a for a in args if a.requires_grad], grad)
    actual = gate_backward(args, grad)
    assert (freeze is None) or actual[freeze] is None
    torch.testing.assert_close(tuple(g for g in actual if g is not None), expected)


def test_padded_gate_inputs(monkeypatch):
    plan = module.build_chunk_align_plan((0, 63, 129), 129, 0, 1, 64, torch.device("cpu"), align_varlen=True)
    assert plan.local_pad_len == 192
    moved = []

    def shift(tensors, *args):
        moved.append(len(tensors))
        return tensors

    monkeypatch.setattr(module, "shift_boundary_fwd", shift)
    x = torch.arange(129).view(-1, 1)
    weights = tuple(object() for _ in range(4))
    q, k, v, gate = module._align_gate_inputs(x, x + 1, x + 2, (x + 3, *weights), plan, None)
    assert moved == [4] and gate[1:] == weights
    for i, t in enumerate((q, k, v, gate[0])):
        assert t.shape == (192, 1)
        assert not t[63].any() and not t[130:].any()
        torch.testing.assert_close(module.gather_unpad_output(t, plan), x + i)


@pytest.mark.parametrize("heads", [32, 96])
def test_projection_checks(heads):
    def bf(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="meta")
    width = heads * 128
    x = bf(1, 1025, 4096)
    q = bf(1, 1025, width)
    w = (bf(128, 4096), bf(width, 128), bf(heads, 4096), bf(width, 4096))
    check_gate_inputs(q, q, q, x, *w, heads, 128)
    for bad in [bf(2, 1025, 4096), x.float(), bf(1, 0, 4096), bf(1, 1025, 8192)[:, :, ::2]]:
        with pytest.raises(ValueError):
            check_gate_inputs(q, q, q, bad, *w, heads, 128)
    with pytest.raises(ValueError):
        check_gate_inputs(q, q, q, x, *w, heads, 64)

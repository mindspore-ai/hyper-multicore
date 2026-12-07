# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check public Muon arithmetic and the one-step NS scratch contract on CPU."""
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore import newton_schulz
from hyper_multicore.experimental import apply_muon_update_, muon_nesterov_step
from hyper_multicore.modules.newton_schulz import function


@pytest.mark.parametrize("rounds,reuse", [(2, True), (3, False), (3, True)])
def test_fused_ns_reuses_workspaces(monkeypatch, rounds, reuse):
    """Exercise ping-pong parity and a partial final batch through the PR #75 API."""
    original = torch.randn((5, 8, 12), generator=torch.Generator().manual_seed(14))
    inputs = original.clone()
    coefficients = ((1.5, -0.5, 0.1), (1.2, -0.3, 0.1), (1.3, -0.4, 0.1))[:rounds]
    expected = newton_schulz(original, coefficients=coefficients, epsilon=1e-7)
    calls = []

    def ns_step(x, a, b, c, *, gram, poly, out):
        assert all(t.is_contiguous() for t in (x, gram, poly, out))
        assert len({t.untyped_storage().data_ptr() for t in (x, gram, poly, out)}) == 4
        assert gram.shape == poly.shape == (x.size(0), x.size(1), x.size(1))
        calls.append((x.size(0), gram.data_ptr(), poly.data_ptr()))
        torch.matmul(x, x.mT, out=gram)
        torch.matmul(gram, gram, out=poly)
        gram.mul_(b).add_(poly.mul_(c))
        out.copy_(x * a + gram @ x)

    monkeypatch.setattr(function, "_supports_fused_ns", lambda _: True)
    monkeypatch.setattr(function, "_a3_batch_size", lambda *_: 2)
    monkeypatch.setattr(function, "newton_schulz_step", ns_step)
    actual = newton_schulz(inputs, coefficients=coefficients, epsilon=1e-7, reuse_input=reuse)

    assert [size for size, _, _ in calls] == [2] * (2 * rounds) + [1] * rounds
    assert len({(gram, poly) for _, gram, poly in calls}) == 1
    assert (actual.data_ptr() == inputs.data_ptr()) == (reuse and rounds % 2 == 1)
    if actual.data_ptr() != inputs.data_ptr():
        assert torch.equal(inputs, original)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_ns_width_fallback(monkeypatch):
    """Do not submit widths that overflow the 2201 Cube input copy."""
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda _: "Ascend910_9382"), raising=False)

    class Device:
        type = "npu"

    class Operand:
        ndim = 2
        dtype = torch.bfloat16
        device = Device()

        def __init__(self, width):
            self.shape = (64, width)

        def numel(self):
            return 64 * self.shape[1]

    assert function._supports_fused_ns(Operand(65472))
    assert not function._supports_fused_ns(Operand(65536))


def test_momentum_and_scaled_parameter_update():
    """Use unequal coefficients and preserve BF16 scaling before the FP32 add."""
    rng = torch.Generator().manual_seed(17)
    grad, state, weight = (torch.randn((7, 9), generator=rng) for _ in range(3))
    expected_state, expected_weight = state.clone(), weight.clone()
    first, second, scale, decay, alpha = .92, .83, 12.8, .99999, -.003
    destination = torch.empty((7, 9), dtype=torch.bfloat16)
    for index in range(3):
        expected, = torch._foreach_add([grad], [expected_state], alpha=first)
        expected_state.mul_(second).add_(grad)
        expected.mul_(first).add_(grad)
        scaled = expected.bfloat16().mul_(scale)
        expected_weight.mul_(decay)
        torch._foreach_add_([expected_weight], [scaled], alpha=alpha)
        out = destination if index % 2 else None
        update = muon_nesterov_step(grad, state, first, second, out=out)
        assert out is None or update is out
        snapshot = update.clone()
        apply_muon_update_(weight, update, scale, decay, alpha)
        assert torch.equal(state, expected_state)
        assert torch.equal(update, expected.bfloat16()) and torch.equal(update, snapshot)
        assert torch.equal(weight, expected_weight)
    with pytest.raises(ValueError, match="independent storage"):
        muon_nesterov_step(grad, grad, first, second)


@pytest.mark.parametrize("grad_scale", [0.0, 0.137])
def test_muon_nesterov_scales_the_gradient_before_both_updates(grad_scale):
    grad = torch.randn(7, 9)
    original = grad.clone()
    state = torch.randn_like(grad)
    expected_state = state.clone()
    expected = muon_nesterov_step(grad * grad_scale, expected_state, .92, .83)
    out = torch.empty_like(grad, dtype=torch.bfloat16)
    actual = muon_nesterov_step(grad, state, .92, .83, out=out, grad_scale=grad_scale)

    assert actual is out
    assert torch.equal(state, expected_state)
    assert torch.equal(actual, expected)
    assert torch.equal(grad, original)

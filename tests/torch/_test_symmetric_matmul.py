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
"""On-device coverage for the Ascend C symmetric writeback paths."""

import pytest
import torch
import torch_npu

from hyper_multicore.torch.ops import newton_schulz_step, symm_gemm


@torch.no_grad()
def _check_symmetric_matmul() -> None:
    """Compare the queued product to native matmul and check off-diagonal mirror bits."""
    torch.manual_seed(42)
    torch_npu.npu.set_device(0)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for dtype in (torch.bfloat16, torch.float16):
            for batch, n, k in ((2, 513, 257), (32, 1024, 2048), (64, 512, 2048)):
                x = torch.randn(batch, k, n, dtype=dtype, device="npu") / k**0.5
                x = x.mT
                storage = x.new_full((batch * n * n + 2,), 17)
                out = storage[1:-1].view(batch, n, n)
                symm_gemm(x, x.mT, out=out)
                expected = x @ x.mT
                torch.testing.assert_close(out, expected, rtol=0.008, atol=2e-5)
                torch.testing.assert_close(storage[[0, -1]], x.new_full((2,), 17))
                square = torch.empty_like(out)
                symm_gemm(out, out, out=square)
                torch.testing.assert_close(square, out @ out, rtol=0.008, atol=2e-5)
                for result in (out, square):
                    bits = result.view(torch.int16)
                    for row in range(256, n, 256):
                        lower = bits[..., row:row + 256, :row]
                        upper = bits[..., :row, row:row + 256].mT
                        torch.testing.assert_close(lower, upper, rtol=0, atol=0)
            for transposed in (False, True):
                x = torch.randn((6144, 640) if transposed else (640, 6144), dtype=dtype, device="npu")
                x = x / 128
                if transposed:
                    x = x.mT
                out = x.new_empty((640, 640))
                symm_gemm(x, x.mT, out=out)
                torch.testing.assert_close(out, x @ x.mT, rtol=0.008, atol=2e-5)
                torch.testing.assert_close(out[256:, :256], out[:256, 256:].mT, rtol=0, atol=0)
                # Exercise padded input with a reduction beyond the arch2201 row stride limit.
                x = torch.randn((65537, 160) if transposed else (160, 65537), dtype=dtype, device="npu") / 128
                if transposed:
                    x = x.mT
                out = x.new_empty((160, 160))
                symm_gemm(x, x.mT, out=out)
                torch.testing.assert_close(out, x @ x.mT, rtol=0.008, atol=2e-5)
        stream.synchronize()


@torch.no_grad()
def _check_fused_newton_schulz_step() -> None:
    """Compare queued fused steps with standalone SYMM GEMM and Torch writebacks."""
    torch.manual_seed(42)
    torch_npu.npu.set_device(0)
    device_name = torch.npu.get_device_name(0).lower()
    if not device_name.startswith(("ascend910b", "ascend910_93", "ascend950")):
        pytest.skip(f"Fused Newton-Schulz requires Ascend A2, A3, or A5, found {device_name}")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for shape in ((64, 128), (64, 1024), (2, 320, 448), (12, 576, 640)):
            x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
            x = x / x.norm(dim=(-2, -1), keepdim=True)
            expected_input = x.clone()
            out = torch.empty_like(x)
            gram = x.new_empty((*x.shape[:-1], x.size(-2)))
            poly = torch.empty_like(gram)
            ref_gram = torch.empty_like(gram)
            ref_square = torch.empty_like(gram)

            for a, b, c in ((1.5, -0.5, 0.25), (4.0848, -6.8946, 2.927)):
                symm_gemm(x, x.mT, out=ref_gram)
                symm_gemm(ref_gram, ref_gram, out=ref_square)
                ref_poly = (b * ref_gram) + (c * ref_square)
                expected = (a * x) + (ref_poly @ x)
                result = newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
                torch.testing.assert_close(gram, ref_gram, rtol=0, atol=0)
                torch.testing.assert_close(poly, ref_poly, rtol=0.008, atol=2e-5)
                torch.testing.assert_close(result, expected, rtol=0.016, atol=4e-5)
                torch.testing.assert_close(x, expected_input, rtol=0, atol=0)
                x, out = out, x
                expected_input.copy_(x)
    stream.synchronize()
    _check_fused_newton_schulz_workspace_reuse()
    _check_fused_newton_schulz_multistream()
    _check_fused_newton_schulz_split_k()
    _check_native_reduction_order(device_name)
    if not device_name.startswith("ascend950"):
        _check_fused_newton_schulz_long_k()


def _check_fused_newton_schulz_workspace_reuse() -> None:
    """Exercise reuse of scratch allocations with more writes queued on the same stream."""
    coefficients = ((1.5, -0.5, 0.25), (1.2, -0.3, 0.15))
    stream = torch.npu.Stream()
    pending = []
    with torch.npu.stream(stream):
        for index in range(8):
            inputs = torch.randn((2, 320, 448), dtype=torch.bfloat16, device="npu")
            output = (inputs / (inputs.norm(dim=(-2, -1), keepdim=True) + 1e-10)).contiguous()
            gram = output.new_empty((2, 320, 320))
            poly = torch.empty_like(gram)
            alternate = torch.empty_like(output)
            for a, b, c in coefficients:
                newton_schulz_step(output, a, b, c, gram=gram, poly=poly, out=alternate)
                output, alternate = alternate, output
            pending.append((inputs, output))
            del gram, poly, alternate
            inputs.new_full((2, 320, 320), index)
    # Physical cache release must also respect work still queued on the host.
    torch.npu.empty_cache()
    stream.synchronize()
    with torch.npu.stream(stream):
        for inputs, output in pending:
            expected = (inputs / (inputs.norm(dim=(-2, -1), keepdim=True) + 1e-10)).contiguous()
            gram = expected.new_empty((2, 320, 320))
            poly = torch.empty_like(gram)
            alternate = torch.empty_like(expected)
            for a, b, c in coefficients:
                newton_schulz_step(expected, a, b, c, gram=gram, poly=poly, out=alternate)
                expected, alternate = alternate, expected
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    stream.synchronize()


def _check_fused_newton_schulz_multistream() -> None:
    """Interleave full-core launches on two streams before waiting for either."""
    pending = []
    for shape in ((12, 576, 640), (12, 576, 640), (640, 6144)):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            x = torch.randn(shape, dtype=torch.bfloat16, device="npu") / 1024
            x.diagonal(dim1=-2, dim2=-1).fill_(1.)
            gram = x.new_empty((*shape[:-1], x.size(-2)))
            pending.append((stream, x, gram, torch.empty_like(gram), torch.empty_like(x), torch.empty_like(x)))
    for _ in range(4):
        for stream, x, gram, poly, identity, update in pending:
            with torch.npu.stream(stream):
                newton_schulz_step(x, 1., 0., 0., gram=gram, poly=poly, out=identity)
                newton_schulz_step(x, 1.5, -0.5, 0.25, gram=gram, poly=poly, out=update)
    for stream, x, _, _, identity, update in pending:
        stream.synchronize()
        with torch.npu.stream(stream):
            torch.testing.assert_close(identity, x, rtol=0, atol=0)
            gram = x @ x.mT
            poly = -0.5 * gram + 0.25 * (gram @ gram)
            torch.testing.assert_close(update, 1.5 * x + poly @ x, rtol=0.016, atol=4e-5)


def _check_fused_newton_schulz_split_k() -> None:
    """Check long reductions and mirror writes across a 128-row tail."""
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = torch.randn((640, 6144), dtype=torch.bfloat16, device="npu")
        x = x / x.norm()
        gram = x.new_empty((640, 640))
        poly = torch.empty_like(gram)
        out = torch.empty_like(x)
        for a, b, c in ((3.4445, -4.775, 2.0315), (1.5, -0.5, 0.25)):
            expected_gram = x @ x.mT
            expected_poly = (b * expected_gram) + (c * (expected_gram @ expected_gram))
            expected = (a * x) + (expected_poly @ x)
            newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
            relative_gram_error = (gram.float() - expected_gram.float()).norm() / expected_gram.float().norm()
            torch.testing.assert_close(relative_gram_error, torch.zeros_like(relative_gram_error), rtol=0, atol=0.002)
            torch.testing.assert_close(gram[256:, :256], gram[:256, 256:].mT, rtol=0, atol=0)
            torch.testing.assert_close(out, expected, rtol=0.016, atol=4e-5)
            x, out = out, x
    stream.synchronize()


def _check_native_reduction_order(device_name: str) -> None:
    """Cover full-K Gram on 910B."""
    if not device_name.startswith("ascend910b"):
        return
    n, k = 1024, 4096
    x = torch.empty((k, n), device="npu", dtype=torch.bfloat16).uniform_(-1, 1).mT
    gram = x.new_empty((n, n))
    poly = torch.empty_like(gram)
    symm_gemm(x, x.mT, out=gram)
    assert torch.equal(gram.view(torch.int16), (x @ x.mT).view(torch.int16))
    symm_gemm(gram, gram, out=poly)
    assert torch.equal(poly.view(torch.int16), (gram @ gram).view(torch.int16))

    x = (x / x.norm()).contiguous()
    out = torch.empty_like(x)
    a, b, c = 4.0848, -6.8946, 2.9270
    ref_gram = x @ x.mT
    ref_poly = b * ref_gram + c * (ref_gram @ ref_gram)
    ref_out = a * x + ref_poly @ x
    newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
    for actual, reference in ((gram, ref_gram), (poly, ref_poly), (out, ref_out)):
        assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))


def _check_fused_newton_schulz_long_k() -> None:
    """Compare automatic packing and reused transposed buffers with CANN long-K Newton-Schulz."""
    stream = torch.npu.Stream()
    coefficients = ((4.0848, -6.8946, 2.927), (3.9505, -6.3029, 2.6377))
    with torch.npu.stream(stream):
        for shape in ((64, 65536), (2, 64, 65600)):
            x = torch.empty(shape, device="npu", dtype=torch.bfloat16).uniform_(-1, 1)
            x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-10)
            reference = x
            packed = x.mT.contiguous().mT
            packed_out = torch.empty_like(packed.mT).mT
            gram = x.new_empty((*x.shape[:-1], x.size(-2)))
            poly = torch.empty_like(gram)
            out = torch.empty_like(x)

            for a, b, c in coefficients:
                ref_gram = reference @ reference.mT
                ref_poly = (b * ref_gram) + (c * (ref_gram @ ref_gram))
                reference = (a * reference) + (ref_poly @ reference)

                newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
                torch.testing.assert_close(gram, ref_gram, rtol=0.008, atol=2e-6)
                torch.testing.assert_close(out, reference, rtol=0.016, atol=4e-5)
                newton_schulz_step(packed, a, b, c, gram=gram, poly=poly, out=packed_out)
                torch.testing.assert_close(packed_out, out, rtol=0, atol=0)
                x, out = out, x
                packed, packed_out = packed_out, packed
    stream.synchronize()


@torch.no_grad()
def _check_asym5() -> None:
    """Follow HyperParallel asym5 with separate BF16 states and workspaces."""
    torch.manual_seed(42)
    torch_npu.npu.set_device(0)
    coefficients = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
                    (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                    (2.8366, -3.0525, 1.2012))
    for shape in ((2, 320, 448), (640, 4096)):
        x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-10)
        ref = x.clone()
        gram = x.new_empty((*shape[:-1], shape[-2]))
        poly = torch.empty_like(gram)
        out = torch.empty_like(x)
        ref_gram = torch.empty_like(gram)
        ref_poly = torch.empty_like(poly)
        ref_update = torch.empty_like(x)
        for step, (a, b, c) in enumerate(coefficients, start=1):
            torch.matmul(ref, ref.mT, out=ref_gram)
            torch.matmul(ref_gram, ref_gram, out=ref_poly)
            ref_gram.mul_(b).add_(ref_poly.mul_(c))
            torch.matmul(ref_gram, ref, out=ref_update)
            ref.mul_(a).add_(ref_update)

            newton_schulz_step(x, a, b, c, gram=gram, poly=poly, out=out)
            x, out = out, x
            expected = ref.float()
            delta = x.float() - expected
            rel_l2 = (delta.norm(dim=(-2, -1)) / expected.norm(dim=(-2, -1))).max().item()
            max_abs = delta.abs().max().item()
            print(f"asym5 {shape=} {step=} {rel_l2=:.6g} {max_abs=:.6g}")
            # Independent BF16 products and five rounded updates can diverge near zero.
            # Bound each matrix's normwise error to two BF16 epsilons.
            assert rel_l2 <= 2 * torch.finfo(torch.bfloat16).eps, (shape, step, rel_l2, max_abs)


@pytest.mark.parametrize("check", [_check_symmetric_matmul, _check_fused_newton_schulz_step, _check_asym5],
                         ids=["gram-square", "fused-step", "asym5"])
def test_symmetric_operators(check) -> None:
    """Run each check as a separate pytest item in the same initialized NPU worker."""
    check()

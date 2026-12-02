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
def test_ascendc_symmetric_matmul() -> None:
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
        stream.synchronize()


@torch.no_grad()
def test_ascendc_fused_ns_step() -> None:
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
    _check_fused_ns_workspace_reuse()
    if device_name.startswith("ascend950"):
        _check_fused_ns_multistream()


def _check_fused_ns_workspace_reuse() -> None:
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


def _check_fused_ns_multistream() -> None:
    """Queue two full-core launches before waiting for either stream."""
    results = []
    for stream in (torch.npu.Stream(), torch.npu.Stream()):
        with torch.npu.stream(stream):
            x = torch.randn((12, 576, 640), dtype=torch.bfloat16, device="npu") / 1024
            gram = x.new_empty((12, 576, 576))
            out = newton_schulz_step(x, 1., 0., 0., gram=gram, poly=torch.empty_like(gram), out=torch.empty_like(x))
            results.append((stream, x, out))
    for stream, x, out in results:
        stream.synchronize()
        torch.testing.assert_close(out, x, rtol=0, atol=0)

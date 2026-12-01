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
"""NPU workers for MegaMhc training and cached-plan isolation."""

import os

import torch
import torch_npu  # noqa: F401  # pylint: disable=unused-import

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.modules.mega_mhc.function import _hyper_mega_mhc_forward, hyper_mega_mhc
from hyper_multicore.modules.mega_mhc_common import training_hidden_limit
from hyper_multicore.modules.mega_mhc_grad.function import hyper_mega_mhc_grad
from tests.common.multicore.mega_mhc_golden import torch_mega_mhc


def _make_case(
    seed: int, *, tokens: int = 256, hidden: int = 512,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Create reproducible inputs and upstream gradients for one mHC boundary."""
    torch.manual_seed(seed)
    device = torch.device("npu", torch.npu.current_device())
    inputs = (
        torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16),
        torch.randn(tokens, 4, hidden, device=device, dtype=torch.bfloat16),
        torch.sigmoid(torch.randn(tokens, 4, device=device)),
        2 * torch.sigmoid(torch.randn(tokens, 4, device=device)),
        torch.softmax(torch.randn(tokens, 4, 4, device=device), dim=-1),
        torch.randn(24, 4 * hidden, device=device) / (4 * hidden) ** 0.5,
        torch.ones(3, device=device),
        torch.zeros(24, device=device),
        torch.ones(hidden, device=device, dtype=torch.bfloat16),
    )
    gradients = tuple(torch.randn_like(inputs[index]) * 0.1 for index in (1, 2, 3, 4, 0))
    return inputs, gradients


def _run_case(inputs: tuple[torch.Tensor, ...], gradients: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Run paired forward/backward calls without a host or device synchronize."""
    outputs, cache = _hyper_mega_mhc_forward(*inputs, need_backward=True)
    grad_outputs = hyper_mega_mhc_grad(*gradients, *inputs, cache)
    return (*outputs, *grad_outputs)


def test_wide_training_matches_reference() -> None:
    """Exercise the wide-row backward path and a tail tile through public autograd."""
    device_index = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(device_index)
    tokens = max(64, torch.npu.get_device_limit(device_index)["vector_core_num"]) + 1
    max_hidden = training_hidden_limit(device_ub_bytes(device_index))
    for hidden in (5760, 5888, 8192, max_hidden):
        print(f"MegaMhc training parity: H={hidden}, T={tokens}", flush=True)
        inputs, upstream = _make_case(17, tokens=tokens, hidden=hidden)
        inputs = tuple(value.requires_grad_() for value in inputs)
        actual = hyper_mega_mhc(*inputs)
        reference = torch_mega_mhc(*inputs)
        for value, expected in zip(actual, reference, strict=True):
            torch.testing.assert_close(value, expected, rtol=2e-2, atol=2e-2)

        actual_gradients = torch.autograd.grad(actual, inputs, grad_outputs=upstream)
        reference_gradients = torch.autograd.grad(reference, inputs, grad_outputs=upstream)
        for index, (value, expected) in enumerate(zip(actual_gradients, reference_gradients, strict=True)):
            value = value.float().flatten()
            expected = expected.float().flatten()
            relative_l2 = (value - expected).norm() / expected.norm()
            cosine = torch.nn.functional.cosine_similarity(value, expected, dim=0)  # pylint: disable=not-callable
            assert relative_l2 <= 2e-2 and cosine >= 0.999, (hidden, index, relative_l2.item(), cosine.item())


def test_same_shape_multistream_forward_backward() -> None:
    """Compare concurrent invocations to serial native executions, not a performance golden."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    with torch.no_grad():
        cases = (_make_case(17), _make_case(23))
        # Warm both LRU plans on the default stream before testing counter isolation.
        expected = tuple(_run_case(*case) for case in cases)
        torch.npu.synchronize()
        default_stream = torch.npu.current_stream()
        streams = (torch.npu.Stream(), torch.npu.Stream())
        for stream in streams:
            stream.wait_stream(default_stream)
        pending = []
        for _ in range(4):
            for index, stream in enumerate(streams):
                with torch.npu.stream(stream):
                    pending.append((index, _run_case(*cases[index])))
        for stream in streams:
            stream.synchronize()
        for index, outputs in pending:
            for actual, serial in zip(outputs, expected[index]):
                torch.testing.assert_close(actual, serial, rtol=3e-3, atol=3e-3)

# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Verify the deployed FP32 Scale component and input gradients without the SDK."""
import torch

from acme_scale import capacity, scale


def _check(count, factor, stream):
    source = torch.arange(count, dtype=torch.float32).reshape(1, count) + 0.25
    with torch.npu.stream(stream):
        x = source.to("npu:0").requires_grad_()
        y = scale(x, factor)
        y.sum().backward()
    torch.npu.current_stream().wait_stream(stream)
    torch.testing.assert_close(y.cpu(), source * factor, rtol=0, atol=0)
    torch.testing.assert_close(x.grad.cpu(), torch.full_like(source, factor), rtol=0, atol=0)
    print("forward and backward matched", count, factor)


def _reject(tensor, error):
    try:
        scale(tensor, 2.0)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def main() -> None:
    """Compare empty, exact and partial blocks and reject invalid inputs."""
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    limit = capacity()
    for count in sorted({0, 1, min(256, limit), min(257, limit), limit}):
        _check(count, 2.0, stream)
    _check(limit, -0.5, torch.npu.current_stream())
    _reject(torch.empty(1), TypeError)
    _reject(torch.empty(1, device="npu", dtype=torch.float16), TypeError)
    _reject(torch.empty(1, device="npu").expand(limit + 1), ValueError)
    print("invalid device, dtype and capacity rejected")


if __name__ == "__main__":
    main()

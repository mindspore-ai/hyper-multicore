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
"""Exercise the installed Meta kernels and pre-launch NPU validation."""
from collections.abc import Callable
from functools import partial

import torch
import torch_npu

from hyper_multicore.torch import ops


def rejects(callback: Callable[[], object], expected: str) -> None:
    """Check that native validation reports the expected contract violation."""
    try:
        callback()
    except RuntimeError as error:
        assert expected in str(error), error
    else:
        raise AssertionError(f"Expected {expected}")


def _check_scalars(args: dict, forward: Callable, backward: Callable, decode: Callable) -> None:
    """Exercise invalid head counts and gate bounds across the three kernels."""
    for fn in (forward, backward, decode):
        for heads in (0, 3, 1026, 1 << 61):
            rejects(partial(fn, heads), "num_heads")
    for bound in (0.25, float("nan"), float("inf")):
        args["lower_bound"] = bound
        for fn in (forward, backward, decode):
            rejects(fn, "lower_bound")
    args["lower_bound"] = -5.


def check(device: torch.device) -> None:
    """Exercise operator shapes, buffer aliases and gate bounds."""
    def tensor(*size: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Allocate one test operand on the selected device."""
        return torch.empty(size, device=device, dtype=dtype)

    x = tensor(64, 256)
    inputs = [x, x, x, x, tensor(64, 2), x, *[tensor(256, 4) for _ in range(3)],
              tensor(2, dtype=torch.float32), tensor(256, dtype=torch.float32), tensor(128)]
    send, recv, cfg, cache = [tensor(512, dtype=torch.uint8) for _ in range(4)]
    ev, diag = [tensor(256, dtype=torch.int32) for _ in range(2)]
    out = tensor(1, 64, 256)
    args = {"head_dim": 128, "chunk_size": 64, "cp_size": 2, "cp_rank": 0, "cp_mode": 2,
            "has_lower_bound": True, "lower_bound": -5., "norm_eps": 1e-5, "scale": 0.1}

    def forward(heads: int = 2, buf: torch.Tensor = cache) -> torch.Tensor:
        """Call the native forward with an overridable cache."""
        return ops.mega_kda(*inputs, send, recv, cfg, ev, diag, buf, out,
                            num_heads=heads, head_groups=1, num_segs=1, save_for_bwd=True, **args)

    def backward(heads: int = 2) -> tuple[torch.Tensor, ...]:
        """Call the native backward with the requested head count."""
        return ops.mega_kda_grad(out, *inputs, cache, send, recv, ev, num_heads=heads, **args)

    def decode(heads: int = 2) -> torch.Tensor:
        """Call the native decode with fresh state tensors."""
        return ops.mega_kda_decode(*inputs, tensor(1, dtype=torch.float32), tensor(1),
                                   tensor(1, dtype=torch.float32), ev, ev, ev, num_heads=heads,
                                   lower_bound=args["lower_bound"], has_lower_bound=args["has_lower_bound"])

    _check_scalars(args, forward, backward, decode)

    original = diag
    diag = original[:15]
    rejects(forward, "diagnostic_buffer")
    diag = original
    for bad in (x.view(32, 512), tensor(64, 512)):
        inputs[1] = bad
        rejects(forward, "trailing dim")
        rejects(decode, "trailing dim")
        rejects(backward, "trailing dim")
    inputs[1] = x
    if x.is_meta:
        assert forward().shape == out.shape
        assert decode().shape == x.shape
        grads = backward()
        assert len(grads) == 10 and grads[0].shape == x.shape and grads[4].shape == (64, 2)
        for enabled, bound in ((True, -5.5), (True, 0.), (False, 1.)):
            args.update(has_lower_bound=enabled, lower_bound=bound)
            assert forward().shape == out.shape and decode().shape == x.shape
        for index in (0, 4, 1, 2, 3, 5):
            inputs[index] = inputs[index].unsqueeze(0)
            assert [g.shape for g in backward()[:6]] == [x.shape] * 4 + [(64, 2), x.shape]
        assert forward().shape == out.shape
    else:
        rejects(lambda: forward(buf=send), "single memory location")
        rejects(lambda: forward(buf=recv), "single memory location")
    print("PASS", device, "shape, scalar and buffer validation")


if __name__ == "__main__":
    torch_npu.npu.set_device(0)
    check(torch.device("meta"))
    check(torch.device("npu", 0))

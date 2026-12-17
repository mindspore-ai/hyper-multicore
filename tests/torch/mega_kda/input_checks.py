# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed Meta kernels and pre-launch NPU validation."""
import torch
import torch_npu

from hyper_multicore.torch import ops


def rejects(callback, expected):
    try:
        callback()
    except RuntimeError as error:
        assert expected in str(error), error
    else:
        raise AssertionError(f"Expected {expected}")


def check(device):
    def tensor(*size, dtype=torch.bfloat16):
        return torch.empty(size, device=device, dtype=dtype)

    x = tensor(64, 256)
    inputs = [x, x, x, x, tensor(64, 2), x, *[tensor(256, 4) for _ in range(3)],
              tensor(2, dtype=torch.float32), tensor(256, dtype=torch.float32), tensor(128)]
    send, recv, cfg, cache = [tensor(512, dtype=torch.uint8) for _ in range(4)]
    ev, diag = [tensor(256, dtype=torch.int32) for _ in range(2)]
    out = tensor(1, 64, 256)
    args = dict(head_dim=128, chunk_size=64, cp_size=2, cp_rank=0, cp_mode=2,
                has_lower_bound=True, lower_bound=-5., norm_eps=1e-5, scale=0.1)

    def forward(heads=2, buf=cache):
        return ops.mega_kda(*inputs, send, recv, cfg, ev, diag, buf, out,
                            num_heads=heads, head_groups=1, num_segs=1, save_for_bwd=True, **args)

    def backward(heads=2):
        return ops.mega_kda_grad(out, *inputs, cache, send, recv, ev, num_heads=heads, **args)

    def decode(heads=2):
        return ops.mega_kda_decode(*inputs, tensor(1, dtype=torch.float32), tensor(1),
                                   tensor(1, dtype=torch.float32), ev, ev, ev, num_heads=heads,
                                   lower_bound=args["lower_bound"], has_lower_bound=args["has_lower_bound"])

    for fn in (forward, backward, decode):
        for heads in (0, 3, 1026, 1 << 61):
            rejects(lambda: fn(heads), "num_heads")
    for bound in (0.25, float("nan"), float("inf")):
        args["lower_bound"] = bound
        for fn in (forward, backward, decode):
            rejects(fn, "lower_bound")
    args["lower_bound"] = -5.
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

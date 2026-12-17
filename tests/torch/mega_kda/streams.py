# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Cross-stream reuse of the same KDA pool, with forward and gradient checks."""
import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model


def main():
    rank = int(os.environ["RANK"])
    size = int(os.environ["WORLD_SIZE"])
    dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(dev)
    dist.init_process_group("hccl", device_id=dev)
    core = make_model(32, dev, mode="prefix_sum", size=size, rank=rank)
    try:
        source = [inputs_for((256,), 32, dev, 1801 + 3 * rank + i) for i in range(3)]

        def run(row):
            inputs = [v.detach().requires_grad_() for v in row]
            y = core(*inputs)
            grads = torch.autograd.grad(y, (*inputs, *core.parameters()), torch.ones_like(y))
            return (y.detach(), *grads)

        expected = [run(x) for x in source]
        torch.npu.synchronize(dev)
        streams = [torch.npu.Stream(device=dev) for _ in range(2)]
        outputs = []
        for idx in range(9):
            with torch.npu.stream(streams[(idx // 2) % 2]):
                outputs.append(run(source[idx % len(source)]))
        torch.npu.synchronize(dev)
        for i, tensors in enumerate(outputs):
            for t, ref in zip(tensors, expected[i % len(source)]):
                assert torch.equal(t.cpu().view(torch.uint8), ref.cpu().view(torch.uint8))
        dist.barrier()
        if rank == 0:
            print("PASS", size, "ranks, 9 multi-stream steps, output and 12 gradients")
    finally:
        core.release_resources()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

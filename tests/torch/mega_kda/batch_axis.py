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
"""Compare [1, S, C] training with [S, C] on the same CP group."""
import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model


def check(device: torch.device, size: int, rank: int, mode: str) -> None:
    """Compare two-dimensional projections to equivalent singleton batches."""
    core = make_model(32, device, mode=mode, size=size, rank=rank)
    try:
        for stride in (1, 2):
            source = inputs_for((256 * stride + 1,), 32, device, 1831 + rank)
            rows = [x[1::stride] for x in source]

            def run(batched: bool, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
                """Collect one output and all input and parameter gradients."""
                args = [(t.unsqueeze(0) if batched else t).detach().requires_grad_() for t in inputs]
                out = core(*args)
                assert out.shape == args[0].shape
                grads = torch.autograd.grad(out, (*args, *core.parameters()), torch.ones_like(out))
                assert len(grads) == 12
                assert all(t.shape == g.shape for t, g in zip(args, grads))
                return (out.detach(), *grads)

            plain, batch = run(False, rows), run(True, rows)
            for actual, expected in zip(batch, plain):
                a = actual.cpu().contiguous().view(torch.uint8).flatten()
                b = expected.cpu().contiguous().view(torch.uint8).flatten()
                assert torch.equal(a, b)
            dist.barrier()
            if rank == 0:
                print("PASS", mode, "stride", stride, "output and 12 gradients", flush=True)
    finally:
        core.release_resources()


if __name__ == "__main__":
    dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(dev)
    dist.init_process_group("hccl", device_id=dev)
    try:
        for cp_mode in ("prefix_sum", "allgather"):
            check(dev, dist.get_world_size(), dist.get_rank(), cp_mode)
    finally:
        dist.destroy_process_group()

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
"""Exercise CP2/4, variable document boundaries and CP1 outside the H=32 specialization."""

from collections.abc import Sequence

import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model

rank = int(os.environ["RANK"])
size = int(os.environ["WORLD_SIZE"])
dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
torch_npu.npu.set_device(dev)
dist.init_process_group("hccl", device_id=dev)


def check(heads: int, mode: str, lower_bound: float | None, lengths: Sequence[int]) -> None:
    """Check gradient finiteness and compare with individual serial documents."""
    s = sum(lengths)
    assert s % size == 0
    cut = slice(rank * (s // size), (rank + 1) * (s // size))
    cp = make_model(heads, dev, mode=mode, size=size, rank=rank, lower_bound=lower_bound)
    serial = make_model(heads, dev, lower_bound=lower_bound).eval()
    try:
        values = inputs_for((s,), heads, dev, 5301)
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        args = [x[cut].clone().requires_grad_() for x in values]
        y = cp(*args, cu_seqlens=boundaries if len(lengths) > 1 else None)
        gradients = torch.autograd.grad(y, (*args, *cp.parameters()), grad_outputs=torch.ones_like(y))
        assert len(gradients) == 12 and all(torch.isfinite(g).all() for g in gradients)
        with torch.no_grad():
            pieces = [serial(*(x[a:b].clone() for x in values)) for a, b in zip(boundaries, boundaries[1:])]
            expected = torch.cat(pieces)[cut]
            count = (y.view(torch.int16) != expected.view(torch.int16)).sum()
            dist.all_reduce(count)
            if rank == 0:
                print(size, heads, mode, lower_bound, lengths, "bit differences", count.item(), flush=True)
            assert count.item() == 0
    finally:
        cp.release_resources()
        serial.release_resources()
    dist.barrier()


try:
    if size == 1:
        check(64, "auto", -6.0, [13, 61, 131, 51])
        check(32, "auto", None, [63, 64, 65])
    else:
        check(32, "allgather", -5.0, [size * 256])
        check(32, "prefix_sum", -5.0, [size * 256])
        check(32, "prefix_sum", -6.0, [13, 61, 131, size * 256 - 205])
finally:
    dist.destroy_process_group()

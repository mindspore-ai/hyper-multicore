# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare output/gradient digests before and after changes to the backward workspace."""
import hashlib
import os
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model


def run(device, rank, cp, heads, mode, bound, packed):
    model = make_model(heads, device, mode=mode, size=cp, rank=rank, lower_bound=bound)
    try:
        length = 128
        boundaries = [0, 3, 15, 18, 39, 59, 73, 105, length * cp] if packed else None
        values = inputs_for((length,), heads, device, 1701 + rank)
        inputs = [t.requires_grad_() for t in values]
        out = model(*inputs, cu_seqlens=boundaries)
        grads = torch.autograd.grad(out, (*inputs, *model.parameters()), torch.ones_like(out))
        assert len(grads) == 12
        digest = hashlib.sha256()
        for tensor in (out, *grads):
            assert torch.isfinite(tensor).all()
            digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, digest.hexdigest())
        if dist.get_rank() == 0:
            spec = next(iter(model._sched_cache.values()))
            print("CHECK", spec.num_cube_cores, cp, heads, mode, bound, packed,
                  hashlib.sha256(str(records).encode()).hexdigest(), flush=True)
    finally:
        model.release_resources()


def main():
    rank = int(os.environ["RANK"])
    cp = int(os.environ["WORLD_SIZE"])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        with patch.dict(os.environ, HYPER_MEGA_KDA_ALIGN_VARLEN="0"):
            for heads in (16, 24, 26, 32, 48):
                run(device, rank, cp, heads, "prefix_sum", -5., False)
            run(device, rank, cp, 32, "allgather", -5., False)
            run(device, rank, cp, 32, "prefix_sum", -5., True)
            for bound in (-5.5, -5., -6., 0., None):
                run(device, 0, 1, 4, "auto", bound, True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Alternate both AllGather decisions on the same counters and check all gradients."""
import hashlib
import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model


def main():
    rank, cp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert cp >= 4
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    model = make_model(32, device, mode="allgather", size=cp, rank=rank)
    try:
        spec, _, capacity = model._get_schedule(256, device)
        events = model._ensure_pool(device).get(spec, capacity).event_counters
        # DecisionLine in ops/common/mega_kda/zero_transition.h.
        offset = events.numel() - 16 * (2 * (cp + 1) + cp + 2 * spec.num_cube_cores + 1)
        assert offset >= 0
        x = inputs_for((256,), 32, device, 853 + rank)
        x[3].zero_()
        previous = {}
        for decay in (0., -12.) * 3:
            with torch.no_grad():
                model.A_log.zero_()
                model.dt_bias.fill_(decay)
            xs = [v.detach().requires_grad_() for v in x]
            out = model(*xs)
            forward = int(events[offset].item())
            gradients = torch.autograd.grad(out, (*xs, *model.parameters()), torch.ones_like(out))
            backward = int(events[offset].item())
            assert forward == backward == int(decay == 0.), (rank, decay, forward, backward)
            digest = hashlib.sha256()
            for value in (out, *gradients):
                assert torch.isfinite(value).all()
                digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            assert previous.setdefault(decay, digest.hexdigest()) == digest.hexdigest()
        results = [None] * cp
        dist.all_gather_object(results, previous)
        if rank == 0:
            print("PASS", cp, "ranks, alternating decisions", hashlib.sha256(str(results).encode()).hexdigest())
    finally:
        model.release_resources()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

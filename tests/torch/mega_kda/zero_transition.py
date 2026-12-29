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
"""Alternate both AllGather decisions on the same counters and check all gradients."""
from unittest.mock import patch

import hashlib
import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model
from hyper_multicore.modules.mega_kda.resources import MegaKdaResourcePool, MegaKdaBuffers
from hyper_multicore.modules.mega_kda.graph import MegaKdaScheduleSpec


def main() -> None:
    """Verify that repeated AllGather decisions reuse the same event counters."""
    rank, cp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert cp >= 4
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    model = make_model(32, device, mode="allgather", size=cp, rank=rank)
    try:
        launches = []
        get = MegaKdaResourcePool.get

        def observe(pool: MegaKdaResourcePool, spec: MegaKdaScheduleSpec, *args: object,
                    **kwargs: object) -> MegaKdaBuffers:
            """Capture the actual event buffer and launch geometry chosen by the module."""
            buffers = get(pool, spec, *args, **kwargs)
            launches.append((buffers.event_counters, spec.num_cube_cores))
            return buffers
        x = inputs_for((256,), 32, device, 853 + rank)
        x[3].zero_()
        previous = {}
        for decay in (0., -12.) * 3:
            with torch.no_grad():
                model.A_log.zero_()
                model.dt_bias.fill_(decay)
            xs = [v.detach().requires_grad_() for v in x]
            with patch.object(MegaKdaResourcePool, "get", observe):
                out = model(*xs)
            events, cubes = launches[-1]
            assert events is launches[0][0]
            offset = events.numel() - 16 * (2 * (cp + 1) + cp + 2 * cubes + 1)
            assert offset >= 0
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

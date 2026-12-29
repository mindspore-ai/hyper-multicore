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
"""Compare output/gradient digests before and after changes to the backward workspace."""
import hashlib
import os
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model
from hyper_multicore._device import device_core_limit


def run(device: torch.device, rank: int, cp: int, heads: int, mode: str, bound: float | None, packed: bool) -> None:
    """Record one digest covering all ranks, outputs and gradients."""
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
            cubes = device_core_limit(device, "cube_core_num")
            print("CHECK", cubes, cp, heads, mode, bound, packed,
                  hashlib.sha256(str(records).encode()).hexdigest(), flush=True)
    finally:
        model.release_resources()


def main() -> None:
    """Exercise gradient workspace sizes across head counts and gate modes."""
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

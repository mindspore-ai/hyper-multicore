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
"""Inference-first cache creation, cross-stream training and padded B=2."""
import hashlib
import os

import torch
import torch.distributed as dist
import torch_npu

from cases import inputs_for, make_model
from hyper_multicore.modules.mega_kda.varlen import clear_varlen_meta_cache


def main() -> None:
    """Compare inference-first cache creation with training on two streams."""
    rank, cp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    model = make_model(32, device, mode="prefix_sum", size=cp, rank=rank)
    try:
        stream = torch.npu.Stream(device=device)
        digests = []
        for shape, bounds in [((256,), tuple(range(0, 256 * cp + 1, 16))), ((2, 129), None)]:
            values = inputs_for(shape, 32, device, 5555 + rank)
            with torch.inference_mode():
                expected = model(*values, cu_seqlens=bounds)
            torch.npu.synchronize(device)

            def train(values: tuple[torch.Tensor, ...], bounds: tuple[int, ...] | None) -> tuple[torch.Tensor, ...]:
                """Run a fresh graph with the supplied packing boundaries."""
                xs = [v.detach().requires_grad_() for v in values]
                y = model(*xs, cu_seqlens=bounds)
                grads = torch.autograd.grad(y, (*xs, *model.parameters()), torch.ones_like(y))
                return (y.detach(), *grads)

            references = train(values, bounds)
            assert torch.equal(expected, references[0])
            torch.npu.synchronize(device)
            with torch.npu.stream(stream):
                outputs = train(values, bounds)
            clear_varlen_meta_cache()
            # Reuse the original allocation stream before synchronizing the reader.
            pressure = [torch.zeros(1024, dtype=torch.int32, device=device) for _ in range(64)]
            stream.synchronize()
            del pressure
            for value, ref in zip(outputs, references):
                assert torch.isfinite(value).all()
                raw = value.contiguous().view(torch.uint8).cpu()
                assert torch.equal(raw, ref.contiguous().view(torch.uint8).cpu())
                digests.append(hashlib.sha256(raw.numpy().tobytes()).hexdigest())
        gathered = [None] * cp
        dist.all_gather_object(gathered, digests)
        if rank == 0:
            print("PASS", cp, "ranks, packed and padded", hashlib.sha256(str(gathered).encode()).hexdigest())
    finally:
        model.release_resources()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

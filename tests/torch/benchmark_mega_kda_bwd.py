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
"""MegaKda core forward+backward latency benchmark (self-contained)."""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import

from hyper_multicore.modules.mega_kda import MegaKda


def _bench_fwd_bwd(
    module: MegaKda,
    inputs: tuple[torch.Tensor, ...],
    dy_local: torch.Tensor,
    mode: str,
    warmup: int,
    iters: int,
    sync_dist: bool,
) -> tuple[float, float]:
    """Measure average forward and backward latencies in milliseconds."""
    for _ in range(warmup):
        module.zero_grad(set_to_none=True)
        leaves = tuple(t.detach().requires_grad_(True) for t in inputs)
        out = module(*leaves, cp_mode=mode)
        out.backward(dy_local)
    torch.npu.synchronize()
    if sync_dist:
        dist.barrier()

    fwd_ms_total = 0.0
    bwd_ms_total = 0.0
    for _ in range(iters):
        module.zero_grad(set_to_none=True)
        leaves = tuple(t.detach().requires_grad_(True) for t in inputs)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        out = module(*leaves, cp_mode=mode)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        out.backward(dy_local)
        torch.npu.synchronize()
        t2 = time.perf_counter()
        fwd_ms_total += (t1 - t0) * 1000.0
        bwd_ms_total += (t2 - t1) * 1000.0
    if sync_dist:
        dist.barrier()
    return fwd_ms_total / iters, bwd_ms_total / iters


def main() -> None:
    """Run MegaKda core forward+backward benchmark across CP modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-full", type=int, default=4096)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    parser.add_argument("--cp-modes", type=str, default="ulysses,allgather,prefix_sum")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    cp_group = None
    if world_size > 1:
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
        cp_group = dist.group.WORLD

    torch.manual_seed(42)
    lower_bound = None if args.lower_bound >= 0 else args.lower_bound
    module = MegaKda(
        num_heads=args.num_heads, head_dim=args.head_dim,
        gate_lower_bound=lower_bound,
        cp_size=world_size, cp_rank=rank, cp_group=cp_group, cp_mode="auto", device=device,
    )

    proj_dim = args.num_heads * args.head_dim
    seq_local = args.seq_full // world_size
    inputs = (
        torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5,
        torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5,
        torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5,
        torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5,
        torch.randn(1, seq_local, args.num_heads, device=device, dtype=torch.bfloat16) * 0.5,
        torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5,
    )
    dy_local = torch.randn(1, seq_local, proj_dim, device=device, dtype=torch.bfloat16) * 0.5
    modes = ["ulysses"] if world_size == 1 else [m.strip() for m in args.cp_modes.split(",") if m.strip()]

    for mode in modes:
        fwd_ms, bwd_ms = _bench_fwd_bwd(
            module, inputs, dy_local, mode, args.warmup, args.iters, sync_dist=(world_size > 1),
        )
        if rank == 0:
            print(
                f"  [MegaKda ({mode:10s})] fwd={fwd_ms:7.3f} ms  bwd={bwd_ms:7.3f} ms  tot={fwd_ms + bwd_ms:7.3f} ms",
                flush=True,
            )

    module.release_resources()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

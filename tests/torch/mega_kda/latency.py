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
"""Measure the full projected layer or the isolated MegaKda operator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from time import perf_counter_ns

import torch
import torch.distributed as dist
from torch import nn
import torch_npu

from hyper_multicore.modules.mega_kda import module


class K31DeltaAttnLayer(nn.Module):
    """Exact projection + MegaKda structure of MindSpeed-MM KimiDeltaAttention (K3.1)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int = 128,
        conv_size: int = 4,
        use_full_rank_gate: bool = True,
    ) -> None:
        """Construct the projections, convolution filters and gate parameters."""
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_size = conv_size
        self.use_full_rank_gate = use_full_rank_gate
        proj_size = num_heads * head_dim

        self.q_proj = nn.Linear(hidden_size, proj_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, proj_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, proj_size, bias=False)
        self.f_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.f_b_proj = nn.Linear(head_dim, proj_size, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        if use_full_rank_gate:
            self.g_proj = nn.Linear(hidden_size, proj_size, bias=False)
        else:
            self.g_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
            self.g_b_proj = nn.Linear(head_dim, proj_size, bias=False)
        self.o_proj = nn.Linear(proj_size, hidden_size, bias=False)

        self.q_conv1d_weight = nn.Parameter(torch.empty(proj_size, 1, conv_size))
        self.k_conv1d_weight = nn.Parameter(torch.empty(proj_size, 1, conv_size))
        self.v_conv1d_weight = nn.Parameter(torch.empty(proj_size, 1, conv_size))
        self.register_parameter("A_log", nn.Parameter(torch.empty(num_heads, dtype=torch.float32)))
        self.dt_bias = nn.Parameter(torch.empty(proj_size, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.ones(head_dim))

    def init_weights(self, seed: int, device: torch.device) -> K31DeltaAttnLayer:
        """Use reproducible host initialization and retain FP32 decay parameters."""
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name == "A_log":
                    val = (1 + 3 * torch.rand(p.shape, generator=gen)).log()
                elif name == "o_norm_weight":
                    val = torch.ones(p.shape)
                else:
                    val = torch.randn(p.shape, generator=gen)
                    val.mul_(0.1 if name == "dt_bias" else 0.02)
                dtype = torch.float32 if name in {"A_log", "dt_bias", "o_norm_weight"} else torch.bfloat16
                p.data = val.to(dtype=dtype)
        return self.to(device)

    def project_inputs(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project the hidden states into the six inputs consumed by MegaKda."""
        q = self.q_proj(hidden)
        k = self.k_proj(hidden)
        v = self.v_proj(hidden)
        gate = self.f_b_proj(self.f_a_proj(hidden))
        beta = self.b_proj(hidden)
        gate_out = self.g_proj(hidden) if self.use_full_rank_gate else self.g_b_proj(self.g_a_proj(hidden))
        return q, k, v, gate, beta, gate_out

    def forward_with_core(self, hidden: torch.Tensor, core: module.MegaKda) -> torch.Tensor:
        """Include both input and output projections in the measured layer."""
        return self.o_proj(core(*self.project_inputs(hidden)))


def _fingerprint(layer, core, x, dy):
    """Hash an unmeasured step of the projected layer after collecting the timing and memory data."""
    def digest(value: torch.Tensor) -> str:
        """Fingerprint a contiguous finite tensor after timing."""
        host = value.detach().cpu().contiguous()
        if not torch.isfinite(host).all() or (not isinstance(x, tuple) and not torch.count_nonzero(host)):
            raise ValueError("Non-finite or entirely zero layer output or input gradient")
        return hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest()

    if isinstance(x, tuple):
        args = tuple(t.detach().requires_grad_() for t in x)
        y = core(*args)
        grads = torch.autograd.grad(y, (*args, *core.parameters()), dy)
        assert len(grads) == 12
        return {"output": digest(y), "inputs": [digest(t) for t in args], "grads": [digest(g) for g in grads]}

    layer.zero_grad(set_to_none=True)
    inp = x.detach().requires_grad_(True)
    out = layer.forward_with_core(inp, core)
    out.backward(dy)
    return {"output": digest(out), "input_grad": digest(inp.grad)}


def _parse_args() -> argparse.Namespace:
    """Read benchmark configuration."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument(
        "--configs",
        type=str,
        default="a_one:1:32:1024,a_one:2:32:1024,n:1:32:1024,n:2:32:1024,b_one:2:32:1024,b_one:1:32:1024",
    )
    ap.add_argument("--hidden-size", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--rank-timings", action="store_true",
        help="Include already gathered [rank][step] wall times and the slowest total-time rank for each step",
    )
    ap.add_argument(
        "--fingerprints", action="store_true",
        help="Check a separate step after timing and save per-rank output and input gradient hashes",
    )
    ap.add_argument(
        "--core-only", action="store_true", help="Time MegaKda on pre-projected inputs without linear layers",
    )
    return ap.parse_args()


def _prepare_layer(
    args: argparse.Namespace, run: str, heads: int, device: torch.device, rank: int, world: int,
) -> tuple[K31DeltaAttnLayer, module.MegaKda, str]:
    """Initialize and bind the selected layer before measuring."""
    layer = K31DeltaAttnLayer(args.hidden_size, heads).train()
    layer.init_weights(1234, device)

    # Simulate a prescribed log decay without changing the measured graph.
    decay = run.split("_", 1)[-1] if "_" in run else "normal"
    if decay in ("one", "slow"):
        count = 128 if decay == "one" else heads * 128
        with torch.no_grad():
            layer.f_b_proj.weight[:count].zero_()
            target = math.log(0.005 / 0.995) / layer.A_log.exp().repeat_interleave(128)
            layer.dt_bias[:count].copy_(target[:count])
    with torch.device("meta"):
        core = module.MegaKda(
            num_heads=heads,
            head_dim=128,
            conv_size=4,
            dtype=torch.bfloat16,
            gate_lower_bound=-5.0,
            rms_norm_eps=1e-5,
            cp_size=world,
            cp_rank=rank,
            cp_mode="prefix_sum",
            cp_group=dist.group.WORLD,
        )
    assert core.cp_mode == "prefix_sum"
    placeholder = "_dummy_varlen_meta"
    core.register_buffer(placeholder, torch.zeros_like(core.get_buffer(placeholder), device=device),
                         persistent=False)
    core.q_conv1d_weight = layer.q_conv1d_weight
    core.k_conv1d_weight = layer.k_conv1d_weight
    core.v_conv1d_weight = layer.v_conv1d_weight
    core.A_log = layer.A_log
    core.dt_bias = layer.dt_bias
    core.o_norm_weight = layer.o_norm_weight

    if args.fingerprints and any(t.is_meta for t in core.buffers()):
        raise ValueError("Materialize all MegaKda buffers on the benchmark device before timing")
    return layer, core, decay


def _record_result(
    args: argparse.Namespace, results: list, run: str, heads: int, length: int, batch: int, world: int,
    core: module.MegaKda, decay: str, all_fwd: list, all_bwd: list, all_tot: list,
    all_peak: list, peak_res: int, hashes: list | None,
) -> None:
    """Summarize critical ranks and memory usage for one configuration."""
    step_fwd = [max(all_fwd[r][i] for r in range(world)) for i in range(args.iters)]
    step_bwd = [max(all_bwd[r][i] for r in range(world)) for i in range(args.iters)]
    step_tot = [max(all_tot[r][i] for r in range(world)) for i in range(args.iters)]
    row = {
        "label": args.label,
        "vendor": "hyper_multicore",
        "H": heads,
        "S_local": length,
        "S_global": length * world,
        "B": batch,
        "run": run,
        "mode": core.cp_mode,
        "decay": decay,
        "replay": os.environ.get("HYPER_MEGA_KDA_PREFIX_REPLAY", "0"),
        "samples_ms": step_tot,
        "hidden_size": args.hidden_size,
        "fwd_ms": statistics.median(step_fwd),
        "bwd_ms": statistics.median(step_bwd),
        "tot_ms": statistics.median(step_tot),
        "peak_alloc_mib": max(all_peak) / (1024 * 1024),
        "peak_res_mib": peak_res / (1024 * 1024),
    }
    if args.core_only:
        row["core_only"] = True
    if args.rank_timings:
        # Preserve both phases of the *same* rank. Independent phase maxima
        # need not occur on the rank setting the step latency.
        row["rank_timings"] = {
            "fwd_ms": all_fwd,
            "bwd_ms": all_bwd,
            "total_ms": all_tot,
            "critical_rank": [
                max(range(world), key=lambda r, step=i, times=all_tot: times[r][step]) for i in range(args.iters)
            ],
        }
    if args.fingerprints:
        row["fingerprints"] = hashes
    results.append(row)
    print(
        f"[{run} B={batch}] {'CORE' if args.core_only else 'LAYER'} H={heads} S={length} "
        f"(G={length * world}): "
        f"fwd={row['fwd_ms']:.3f}ms bwd={row['bwd_ms']:.3f}ms tot={row['tot_ms']:.3f}ms | "
        f"peak_alloc={row['peak_alloc_mib']:.1f}MiB",
        flush=True,
    )


def _benchmark_config(
    args: argparse.Namespace, spec: str, device: torch.device, rank: int, world: int, results: list,
) -> None:
    """Measure one configuration and gather timings from all participants."""
    run, batch_s, heads_text, length_text = spec.split(":")
    batch = int(batch_s)
    heads, length = int(heads_text), int(length_text)

    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device)

    layer, core, decay = _prepare_layer(args, run, heads, device, rank, world)
    gen = torch.Generator().manual_seed(1235 + rank)
    x = (torch.randn((batch, length, args.hidden_size), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    dy = (torch.randn((batch, length, args.hidden_size), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )

    if args.core_only:
        with torch.no_grad():
            x = layer.project_inputs(x)
            dy = torch.randn(x[0].shape, generator=gen).to(device=device, dtype=torch.bfloat16)

    def run_once(
        layer: K31DeltaAttnLayer = layer, core: module.MegaKda = core,
        x: torch.Tensor | tuple[torch.Tensor, ...] = x, dy: torch.Tensor = dy,
    ) -> tuple[float, float, float]:
        """Measure one synchronized forward and backward pass in milliseconds."""
        layer.zero_grad(set_to_none=True)
        if args.core_only:
            inp = tuple(t.detach().requires_grad_() for t in x)
        else:
            inp = x.detach().requires_grad_(True)
        torch.npu.synchronize(device)
        t0 = perf_counter_ns()
        out = core(*inp) if args.core_only else layer.forward_with_core(inp, core)
        torch.npu.synchronize(device)
        t1 = perf_counter_ns()
        out.backward(dy)
        torch.npu.synchronize(device)
        t2 = perf_counter_ns()
        return (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t2 - t0) / 1e6

    for _ in range(args.warmup):
        run_once()

    torch.npu.reset_peak_memory_stats(device)
    dist.barrier()

    fwd_l, bwd_l, tot_l = [], [], []
    for _ in range(args.iters):
        f_ms, b_ms, t_ms = run_once()
        fwd_l.append(f_ms)
        bwd_l.append(b_ms)
        tot_l.append(t_ms)

    peak_alloc = torch.npu.max_memory_allocated(device)
    peak_res = torch.npu.max_memory_reserved(device)

    all_fwd = [None] * world
    all_bwd = [None] * world
    all_tot = [None] * world
    all_peak = [None] * world
    dist.all_gather_object(all_fwd, fwd_l)
    dist.all_gather_object(all_bwd, bwd_l)
    dist.all_gather_object(all_tot, tot_l)
    dist.all_gather_object(all_peak, peak_alloc)

    hashes = None
    if args.fingerprints:
        hashes = [None] * world
        dist.all_gather_object(hashes, _fingerprint(layer, core, x, dy))

    core.release_resources()
    dist.barrier()

    if rank == 0:
        _record_result(args, results, run, heads, length, batch, world, core, decay, all_fwd, all_bwd,
                       all_tot, all_peak, peak_res, hashes)


def main() -> None:
    """Benchmark synchronized forward and backward times on all ranks."""
    args = _parse_args()
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(2)
    device = torch.device("npu", local_rank)
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)

    results = []
    try:
        for spec in args.configs.split(","):
            _benchmark_config(args, spec, device, rank, world, results)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

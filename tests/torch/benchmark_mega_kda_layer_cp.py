# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-node Kimi KDA layer benchmark with real HCCL context parallelism.
Run with torchrun --standalone --nproc-per-node=4. Sequence length is global.
Defaults to state AllGather on both paths. No optimizer or parameter-gradient all-reduce.
Includes all activation exchanges.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu

from benchmark_mega_kda_layer import EPS, HEAD_DIM, LOWER, FlaChunk, KdaLayer, load_function
from hyper_multicore import MegaKda
from hyper_multicore.modules.mega_kda.module import _UlyssesAllToAll


try:
    import hyper_parallel as hp
    from hyper_parallel.components.modules import KimiDeltaAttention
    from hyper_parallel.distributed.context_parallel.kimi_delta_attention import KimiDeltaAttentionLayerCP
    from hyper_parallel.components.functional.linear_attention_packed import PackedSequenceInfo
except ModuleNotFoundError as exc:
    if exc.name != "hyper_parallel":
        raise
    hp = None


class GatedNorm(torch.nn.Module):
    """Keep the same NPU RMSNorm and sigmoid as the MindSpeed baseline."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, out, gate):
        """Apply RMS normalization and the sigmoid output gate."""
        return torch_npu.npu_rms_norm(out, self.weight, EPS)[0] * gate.sigmoid()


class ParallelLayer(KdaLayer):
    """Same projections and weights as the CP=1 benchmark."""

    def enable_cp(self, mode, fla_mode, seq):
        """Replace the unsharded core with one using the same weights on the CP group."""
        self.core = self._parallel_core(mode)
        self.fla_ag = self._allgather_layer(seq) if fla_mode == "allgather" else None

    def _parallel_core(self, mode):
        core = MegaKda(num_heads=self.heads, gate_lower_bound=LOWER, rms_norm_eps=EPS,
                       cp_group=dist.group.WORLD, cp_rank=dist.get_rank(), cp_size=dist.get_world_size(),
                       cp_mode=mode, dtype=torch.bfloat16, device=self.core.A_log.device)
        core.load_state_dict(self.core.state_dict())
        self.core.release_resources()
        return core

    def _allgather_layer(self, seq):
        """Use HyperParallel's AscendC state summary, halo and backward exchange."""
        if hp is None:
            raise RuntimeError("The FLA AllGather reference requires HyperParallel on PYTHONPATH")

        # One global document. The halo uses these intervals to distinguish CP and document boundaries.
        start = self.core.cp_rank * (seq // self.core.cp_size)
        self.sequence_info = PackedSequenceInfo((0, seq), start, start + seq // self.core.cp_size)
        mesh = hp.init_device_mesh("npu", (self.core.cp_size,), mesh_dim_names=("cp",))
        with torch.device("meta"):
            model = KimiDeltaAttention(hidden_size=self.q_proj.in_features, num_heads=self.heads,
                                       use_full_rank_gate=False, gate_lower_bound=LOWER, rms_norm_eps=EPS)
        for name in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj",
                     "g_a_proj", "g_b_proj", "o_proj"):
            setattr(model, name, getattr(self, name))
        for conv, weight in zip((model.q_conv1d, model.k_conv1d, model.v_conv1d), self.conv_weights()):
            conv.weight = weight
        model.A_log = self.core.A_log
        model.dt_bias = self.core.dt_bias
        model.o_norm = GatedNorm(self.core.o_norm_weight)
        if set(model.parameters()) != set(self.parameters()):
            raise RuntimeError("Expected all layer parameters to be shared across both implementations")
        return KimiDeltaAttentionLayerCP(model, mesh, backend="ascendc", ulysses_degree=1,
                                         state_cp_method="allgather")

    def forward(self, x, backend):
        """Evaluate the local sequence shard with MegaKDA or the selected FLA backend."""
        if backend == "mega":
            return super().forward(x, backend)
        if backend != "fla":
            raise ValueError(backend)
        if self.fla_ag is not None:
            return self.fla_ag(x, packed_sequence_info=self.sequence_info)
        core = self.core
        heads = self.heads // core.cp_size
        h0 = core.cp_rank * heads
        cols = slice(h0 * HEAD_DIM, (h0 + heads) * HEAD_DIM)

        def gather(t):
            return _UlyssesAllToAll.apply(t, core.cp_group, 2, 1)

        qkv = (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        full = [gather(t) for t in qkv]
        q, k, v = [self.fla_conv(t, w[cols].squeeze(1), heads, activation="silu")[0]
                   for t, w in zip(full, self.conv_weights())]
        decay = gather(self.f_b_proj(self.f_a_proj(x))).unflatten(-1, (heads, HEAD_DIM))
        beta = gather(self.b_proj(x)).float()
        out = FlaChunk.apply(q, k, v, decay, beta, core.A_log[h0:h0 + heads], core.dt_bias[cols])
        out = _UlyssesAllToAll.apply(out, core.cp_group, 1, 2)
        gate = self.g_b_proj(self.g_a_proj(x)).unflatten(-1, (self.heads, HEAD_DIM))
        norm = torch_npu.npu_rms_norm(out, core.o_norm_weight, EPS)[0]
        return self.o_proj((norm * gate.sigmoid()).flatten(-2))


def evaluate(layer, x, dy, backend):
    layer.zero_grad(set_to_none=True)
    leaf = x.detach().requires_grad_()
    out = layer(leaf, backend)
    out.backward(dy)
    if any(p.grad is None for p in layer.parameters()):
        raise RuntimeError("Incomplete gradients")
    return out.detach(), leaf.grad


def check(reference, actual):
    """Check global relative L2 errors for the output and input gradient across all CP ranks."""
    # Global L2, with each rank holding its own piece of the reference.
    norms = []
    for expected, value in zip(reference, actual):
        norms.extend([(value.float() - expected.float()).square().sum(), expected.float().square().sum()])
    sums = torch.stack(norms).reshape(2, 2)
    dist.all_reduce(sums)
    values = (sums[:, 0] / sums[:, 1].clamp_min(1e-25)).sqrt()
    if not torch.isfinite(values).all() or values.max().item() > 0.05:
        raise RuntimeError(f"CP result inconsistent with unsharded MegaKDA: {values.tolist()}")
    return dict(zip(("out_rel_l2", "dx_rel_l2"), values.tolist()))


def measure(layer, x, dy, args):
    """Time synchronized layer steps and report the slowest rank per sample."""
    names = ("mega", "fla")
    samples = {name: [] for name in names}
    for i in range(args.warmup + args.iters):
        for name in (names if i % 2 == 0 else names[::-1]):
            layer.zero_grad(set_to_none=True)
            leaf = x.detach().requires_grad_()
            dist.barrier()
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            out = layer(leaf, name)
            torch.npu.synchronize()
            t1 = time.perf_counter_ns()
            out.backward(dy)
            torch.npu.synchronize()
            t2 = time.perf_counter_ns()
            if i >= args.warmup:
                samples[name].append([(t1-t0)/1e6, (t2-t1)/1e6, (t2-t0)/1e6])
    report = {}
    for name in names:
        worst = torch.tensor(samples[name], device=x.device, dtype=torch.float32)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        rows = worst.tolist()
        report[name] = dict(zip(("fwd_ms", "bwd_ms", "step_ms"), map(statistics.median, zip(*rows))))
        report[name]["samples_ms"] = rows
    report["fla_over_mega"] = report["fla"]["step_ms"] / report["mega"]["step_ms"]
    return report


def sustained(layer, x, dy, args):
    """Alternate blocks of full steps and synchronize only at block boundaries."""
    samples = {"mega": [], "fla": []}
    for i in range(args.blocks + 1):
        for name in (("mega", "fla") if i % 2 == 0 else ("fla", "mega")):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(args.iters):
                layer.zero_grad(set_to_none=True)
                leaf = x.detach().requires_grad_()
                layer(leaf, name).backward(dy)
            torch.npu.synchronize()
            elapsed = (time.perf_counter_ns() - start) / (1e6 * args.iters)
            if i:
                samples[name].append(elapsed)
    result = {}
    for name, times in samples.items():
        slowest = torch.tensor(times, device=x.device, dtype=torch.float32)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        times = slowest.tolist()
        latency = statistics.median(times)
        result[name] = {"step_ms": latency, "tokens_per_s": args.seq * 1000 / latency, "blocks_ms": times}
    result["fla_over_mega"] = result["fla"]["step_ms"] / result["mega"]["step_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--cp", type=int, default=4)
    parser.add_argument("--mode", choices=["ulysses", "allgather", "prefix_sum"], default="allgather")
    parser.add_argument("--fla-mode", choices=["allgather", "ulysses"], default="allgather")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--blocks", type=int, default=6, help="Timed continuous blocks of --iters steps (0 disables)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mindspeed-root", type=Path, default=Path.home() / "code/MindSpeed-MM")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.cp < 2 or int(os.environ["WORLD_SIZE"]) != args.cp:
        parser.error("Run torchrun with one local process per CP rank")
    if args.seq <= 0 or args.seq % (64 * args.cp) or args.heads <= 0 or args.heads % (2 * args.cp):
        parser.error("Each rank requires an even head count and sequence length divisible by 64")
    if args.warmup < 0 or args.iters <= 0 or args.blocks < 0:
        parser.error("Invalid warmup or iteration count")
    rank = int(os.environ["LOCAL_RANK"])
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        size = len(cpus) // args.cp
        if size:
            os.sched_setaffinity(0, cpus[rank*size:(rank+1)*size])
    torch.set_num_threads(4)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    torch.manual_seed(args.seed)
    conv_path = args.mindspeed_root / "mindspeed_mm/fsdp/ops/gdn/causal_conv1d_ascendc.py"
    conv = load_function(conv_path, "causal_conv1d_ascendc") if args.fla_mode == "ulysses" else None
    layer = ParallelLayer(args.hidden, args.heads, None, conv).to(device)
    try:
        shape = (1, args.seq, args.hidden)
        x, dy = [torch.randn(shape).bfloat16().to(device) for _ in range(2)]
        # Every rank creates the same full inputs before taking different sequence shards.
        reference = evaluate(layer, x, dy, "mega")
        def shard(t):
            return t.chunk(args.cp, dim=1)[rank].clone()
        x, dy = shard(x), shard(dy)
        reference = tuple(map(shard, reference))
        torch.npu.synchronize()
        layer.enable_cp(args.mode, args.fla_mode, args.seq)
        checks = {}
        for backend in ("mega", "fla"):
            checks[backend] = check(reference, evaluate(layer, x, dy, backend))
            if rank == 0:
                print(backend, checks[backend], flush=True)
        result = measure(layer, x, dy, args)
        throughput = sustained(layer, x, dy, args) if args.blocks else None
        if rank == 0:
            info = {
                "args": vars(args), "head_dim": HEAD_DIM, "local_seq": x.shape[1], "batch": 1, "dtype": "BF16",
                "device": torch.npu.get_device_name(), "torch": torch.__version__, "torch_npu": torch_npu.__version__,
                "fla": importlib.metadata.version("flash-linear-attention-npu-a2"), "fla_mode": args.fla_mode,
                "vs_unsharded_mega": checks, "timing": result, "sustained": throughput,
            }
            args.json.write_text(json.dumps(info, default=str, indent=2, allow_nan=False) + "\n")
            for backend in ("mega", "fla"):
                print(backend, {k:v for k,v in result[backend].items() if k != "samples_ms"})
            print("FLA/MegaKDA", result["fla_over_mega"], flush=True)
            print("Sustained", throughput, flush=True)
        dist.barrier()
    finally:
        layer.core.release_resources()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

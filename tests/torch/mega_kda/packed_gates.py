# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Eager CP16 packed layer regression: external gate projections vs gate/conv overlap."""

import argparse
from itertools import accumulate
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu

from cases import decode_reference
from latency import K31DeltaAttnLayer
from hyper_multicore.modules.mega_kda.module import MegaKda, clear_varlen_meta_cache


def boundaries(layout, seq, world):
    """Global boundaries, including packs that cut through a document on odd ranks."""
    patterns = {
        "aligned": (seq // 2, seq, seq // 2),
        "tail": (seq // 4 - 1, seq - seq // 4 + 1),
        "mixed": (seq // 8 - 7, seq - 56, seq // 8 + 1, seq - seq // 4 + 62),
        "single": (seq * world,),
    }
    lengths = patterns[layout]
    assert sum(lengths) in (seq, 2 * seq, seq * world)
    return tuple(accumulate(lengths * (seq * world // sum(lengths)), initial=0))


def pack_offsets(layout, seq, world, packs, step):
    if layout != "dynamic":
        return (boundaries(layout, seq, world),) * packs
    # Every pair of ranks shares one crossing document. Vary the shift,
    # internal boundaries and tail padding without changing the token budget.
    result = []
    for pack in range(packs):
        offset = [0]
        for pair in range(world // 2):
            i = step * packs + pack + 13 * pair
            left = seq // 4 - 1 - (17 * i) % 63
            middle = seq + 1 + (29 * i) % 61
            right = seq + seq // 2 - 1 - (11 * i) % 59
            start = 2 * seq * pair
            offset.extend(start + x for x in (left, middle, right, 2 * seq))
        result.append(tuple(offset))
    return tuple(result)


def make_core(layer, heads, device, world, rank):
    core = MegaKda(num_heads=heads, head_dim=128, conv_size=4, dtype=torch.bfloat16,
                   device="cpu", gate_lower_bound=-5., rms_norm_eps=1e-5,
                   cp_size=world, cp_rank=rank, cp_mode="prefix_sum" if world > 1 else "auto",
                   cp_group=dist.group.WORLD if world > 1 else None).to(device)
    for name in ("q_conv1d_weight", "k_conv1d_weight", "v_conv1d_weight", "A_log", "dt_bias", "o_norm_weight"):
        setattr(core, name, getattr(layer, name))
    return core


def run_pack(layer, core, hidden, cu, fused):
    if not fused:
        return core(*layer.project_inputs(hidden), cu_seqlens_cpu=cu)
    return core.forward_with_gates(
        layer.q_proj(hidden), layer.k_proj(hidden), layer.v_proj(hidden), hidden,
        layer.f_a_proj.weight, layer.f_b_proj.weight, layer.b_proj.weight, layer.g_proj.weight,
        cu_seqlens_cpu=cu,
    )


def project_output(layer, outputs):
    return layer.o_proj(outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs))


@torch.no_grad()
def replay_pack(layer, decode, hidden, cu, rank, world):
    # Start at the beginning of the first local document, never at a CP cut.
    seq = hidden.size(0)
    left, right = rank * seq, (rank + 1) * seq
    start = max(i for i in cu if i <= left)
    ends = [i for i in cu if start < i < right] + [right]
    lengths = [b - a for a, b in zip([start, *ends], ends)]
    full = hidden.new_empty((seq * world, hidden.size(1)))
    dist.all_gather_into_tensor(full, hidden.contiguous())
    inputs = layer.project_inputs(full[start:right].clone())
    return decode_reference(decode, inputs, lengths, 1)[left - start:]


def check_results(layer, core, decode, rows, dy, cu, rank, world):
    params = (*rows, *layer.parameters())

    def step(fused):
        outputs = [run_pack(layer, core, x, cu[i], fused) for i, x in enumerate(rows)]
        y = project_output(layer, outputs)
        return (*outputs, y, *torch.autograd.grad(y, params, dy))

    ref, got = step(False), step(True)
    labels = [f"core{i}" for i in range(len(rows))] + ["output"]
    labels += [f"dx{i}" for i in range(len(rows))] + [k for k, _ in layer.named_parameters()]
    pairs = list(zip(labels, got, ref, strict=True))
    if decode is not None:
        for i, x in enumerate(rows):
            target = replay_pack(layer, decode, x, cu[i], rank, world)
            pairs += [(f"base_cp1_{i}", ref[i], target), (f"gates_cp1_{i}", got[i], target)]
    errors = []
    for key, a, b in pairs:
        assert a.shape == b.shape and a.dtype == b.dtype
        a, b = a.detach().contiguous(), b.detach().contiguous()
        if not torch.isfinite(a).all() or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            errors.append((key, (a.float() - b.float()).abs().max().item()))
    all_errors = [None] * world
    dist.all_gather_object(all_errors, errors)
    if any(all_errors):
        raise AssertionError([(i, e) for i, e in enumerate(all_errors) if e][:3])


def benchmark(layer, core, rows, dy, offsets, warmup, dynamic):
    params = (*rows, *layer.parameters())
    sync = torch.npu.synchronize
    values = {"external": [], "gates": []}
    for mode in ("external", "gates", "gates", "external"):
        if dynamic:
            clear_varlen_meta_cache()
        for step, cu in enumerate(offsets):
            if step == warmup:
                dist.barrier()
            sync()
            start = perf_counter_ns()
            outputs = [run_pack(layer, core, x, cu[i], mode == "gates") for i, x in enumerate(rows)]
            out = project_output(layer, outputs)
            del outputs
            sync()
            middle = perf_counter_ns()
            grads = torch.autograd.grad(out, params, dy)
            sync()
            end = perf_counter_ns()
            if step >= warmup:
                values[mode].append(((middle - start) / 1e6, (end - middle) / 1e6, (end - start) / 1e6))
            del out, grads
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, values)
    result = {}
    for mode in values:
        steps = list(zip(*(r[mode] for r in records), strict=True))
        samples = {key: [max(s[i] for s in ranks) for ranks in steps]
                   for i, key in enumerate(("fwd", "bwd", "total"))}
        result[mode] = {k: median(v) for k, v in samples.items()}
        result[mode]["p95"] = sorted(samples["total"])[math.ceil(0.95 * len(steps)) - 1]
        result[mode]["samples_ms"] = samples
    result["saving_pct"] = {k: 100 * (1 - result["gates"][k] / result["external"][k])
                            for k in ("fwd", "bwd", "total", "p95")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", nargs="+", type=int, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 2048])
    parser.add_argument("--packs", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--layouts", nargs="+", choices=("aligned", "tail", "mixed", "dynamic", "single"),
                        default=["aligned", "tail", "mixed", "dynamic"])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--max-regression-pct", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(os.getenv(k) != "1" for k in ("CLOSE_MATMUL_K_SHIFT", "HYPER_MEGA_KDA_PREFIX_REPLAY",
                                         "HYPER_MEGA_KDA_ALIGN_VARLEN")):
        parser.error("Set CLOSE_MATMUL_K_SHIFT, HYPER_MEGA_KDA_PREFIX_REPLAY, HYPER_MEGA_KDA_ALIGN_VARLEN to 1")
    if min(args.packs) < 1 or args.iters < 1 or args.warmup < 0 or any(s < 256 or s % 128 for s in args.lengths):
        parser.error("Use positive packs/iters, nonnegative warmup and local lengths divisible by 128 and >=256")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world < 2 or world % 2:
        parser.error("Use an even number of CP ranks")
    torch.set_num_threads(2)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch_npu.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    results = []
    try:
        for heads in args.heads:
            layer = K31DeltaAttnLayer(4096, heads).init_weights(1234, device)
            if args.slow:
                with torch.no_grad():
                    layer.f_b_proj.weight[:128].zero_()
                    layer.dt_bias[:128].fill_(math.log(0.005 / 0.995) / layer.A_log[0].exp().item())
            core = make_core(layer, heads, device, world, rank)
            decode = None if args.skip_replay else make_core(layer, heads, device, 1, 0)
            for seq in args.lengths:
                for packs in args.packs:
                    gen = torch.Generator().manual_seed(1235 + rank)
                    rows = [(torch.randn((seq, 4096), generator=gen) * 0.5).to(
                        device, torch.bfloat16).requires_grad_() for _ in range(packs)]
                    dy = torch.randn((packs, seq, 4096), generator=gen).to(device, torch.bfloat16)
                    for layout in args.layouts:
                        dynamic = layout == "dynamic"
                        offsets = [pack_offsets(layout, seq, world, packs, step)
                                   for step in range(args.warmup + args.iters)]
                        label = dict(heads=heads, packs=packs, local=seq, cp=world, layout=layout, slow=args.slow)
                        if not rank:
                            print("check", label, flush=True)
                        for idx in ([0, -1] if dynamic else [0]):
                            check_results(layer, core, decode, rows, dy, offsets[idx], rank, world)
                        result = benchmark(layer, core, rows, dy, offsets, args.warmup, dynamic)
                        cu = offsets[0] if dynamic else offsets[0][0]
                        label.update(warmup=args.warmup, iters=args.iters)
                        results.append(dict(**label, cu=cu, bitwise=True, replay=decode is not None, **result))
                        if not rank:
                            print("saving_pct", result["saving_pct"], flush=True)
                            args.output.parent.mkdir(parents=True, exist_ok=True)
                            args.output.write_text(json.dumps(results, indent=2) + "\n")
            core.release_resources()
            if decode is not None:
                decode.release_resources()
    finally:
        dist.destroy_process_group()
    if args.max_regression_pct is not None and any(
        r["saving_pct"][k] < -args.max_regression_pct for r in results for k in ("fwd", "total")
    ):
        raise SystemExit("A packed forward or training step exceeded the regression threshold")


if __name__ == "__main__":
    main()

# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Dense KimiDeltaAttention layer correctness and timing on Ascend 910B.

Activate the CANN, FLA NPU and HyperMulticore payloads and add this checkout to
PYTHONPATH. Run with --mindspeed-root /path/to/MindSpeed-MM. The pure Torch
reference runs on CPU in FP32 using the same rounded parameters, x and dy.
Timings are synchronized wall time including projection, layout and autograd.
"""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
import torch.nn.functional as F
import torch_npu
from fla_npu.ops.ascendc import chunk_kda_bwd, chunk_kda_fwd

from hyper_multicore import MegaKda

HEAD_DIM = 128
EPS = 1e-6
LOWER = -5.0
SCALE = HEAD_DIM ** -0.5


def load_function(path, name):
    """Import the standalone MindSpeed operator without loading its training framework."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class FlaChunk(torch.autograd.Function):
    """FLA NPU arch22 chunk-64 ABI with saved Q/K norm and beta sigmoid."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, a_log, bias):
        """Run the AscendC forward pass and save the tensors needed by its backward kernel."""
        b, h, s, d = q.shape
        q_hat, k_hat = torch.empty_like(q), torch.empty_like(k)
        q_inv = torch.empty((b, h, s), dtype=torch.float32, device=q.device)
        k_inv, prob = torch.empty_like(q_inv), torch.empty_like(q_inv)
        out, _, gk, aqk, akk, w, _, qg, kg, v_new, states, _ = chunk_kda_fwd(
            q, k, v, g.transpose(1, 2).contiguous(), beta.transpose(1, 2).contiguous(),
            SCALE, 64, layout="BNSD", safe_gate=True, lower_bound=LOWER,
            use_gate_in_kernel=True, A_log=a_log, dt_bias=bias, disable_recompute=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
            q_hat_out=q_hat, k_hat_out=k_hat, q_rstd_out=q_inv, k_rstd_out=k_inv, beta_eff_out=prob,
        )
        ctx.save_for_backward(q_hat, k_hat, v, beta, gk, aqk, akk, w, qg, kg, v_new, states,
                              g, a_log, bias, q_inv, k_inv, prob)
        if out.shape != (b, s, h, d):
            raise RuntimeError(f"Expected BSND output from FLA, got {out.shape}")
        return out

    @staticmethod
    def backward(ctx, dy):
        """Compute gradients in the same input order as the forward pass."""
        saved = ctx.saved_tensors
        g, a_log, bias, q_inv, k_inv, prob = saved[12:]
        dq, dk, dv, db, dg, _, da, dbias = chunk_kda_bwd(
            *saved[:12], dy.contiguous(), SCALE, raw_g=g, A_log=a_log, dt_bias=bias,
            chunk_size=64, safe_gate=True, lower_bound=LOWER, use_gate_in_kernel=True,
            disable_recompute=True, q_rstd=q_inv, k_rstd=k_inv, layout="BNSD",
            use_beta_sigmoid_in_kernel=True, beta_eff=prob,
        )
        return dq, dk, dv, dg, db, da, dbias.reshape_as(bias)


class KdaLayer(nn.Module):
    """Kimi K3 low-rank output gate, no padding or sequence parallelism."""

    def __init__(self, hidden, heads, native_chunk, fla_conv):
        super().__init__()
        self.heads = heads
        self.native_chunk = native_chunk
        self.fla_conv = fla_conv
        width = heads * HEAD_DIM

        def linear(in_features, out_features):
            return nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)

        self.q_proj = linear(hidden, width)
        self.k_proj = linear(hidden, width)
        self.v_proj = linear(hidden, width)
        self.f_a_proj = linear(hidden, HEAD_DIM)
        self.f_b_proj = linear(HEAD_DIM, width)
        self.b_proj = linear(hidden, heads)
        self.g_a_proj = linear(hidden, HEAD_DIM)
        self.g_b_proj = linear(HEAD_DIM, width)
        self.o_proj = linear(width, hidden)
        self.core = MegaKda(num_heads=heads, gate_lower_bound=LOWER, rms_norm_eps=EPS,
                            dtype=torch.bfloat16, device="cpu")
        with torch.no_grad():
            self.core.A_log.uniform_(1, 16).log_()
            self.core.dt_bias.normal_(0, 0.1)
            for weight in self.conv_weights():
                weight.normal_(0, 0.02)

    def conv_weights(self):
        return self.core.q_conv1d_weight, self.core.k_conv1d_weight, self.core.v_conv1d_weight

    def native_conv(self, x, weight):
        y = F.conv1d(x.transpose(1, 2), weight, padding=3, groups=x.shape[-1])
        return F.silu(y[:, :, :x.shape[1]]).transpose(1, 2).unflatten(-1, (self.heads, HEAD_DIM))

    def forward(self, x, backend):
        """Run the selected attention implementation between the shared projections."""
        qkv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        decay = self.f_b_proj(self.f_a_proj(x))
        beta = self.b_proj(x)
        gate = self.g_b_proj(self.g_a_proj(x))
        core = self.core
        if backend == "mega":
            return self.o_proj(core(*qkv, decay, beta, gate))

        decay = decay.unflatten(-1, (self.heads, HEAD_DIM))
        gate = gate.unflatten(-1, (self.heads, HEAD_DIM))
        if backend == "native":
            q, k, v = [self.native_conv(t, w) for t, w in zip(qkv, self.conv_weights())]
            out, _ = self.native_chunk(
                q, k, v, decay, beta, A_log=core.A_log, dt_bias=core.dt_bias,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                safe_gate=True, lower_bound=LOWER, chunk_size=64,
            )
            norm = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + EPS) * core.o_norm_weight
        elif backend == "fla":
            q, k, v = [self.fla_conv(t, w.squeeze(1), self.heads, activation="silu")[0]
                       for t, w in zip(qkv, self.conv_weights())]
            out = FlaChunk.apply(q, k, v, decay, beta, core.A_log, core.dt_bias)
            norm = torch_npu.npu_rms_norm(out, core.o_norm_weight, EPS)[0]
        else:
            raise ValueError(backend)
        return self.o_proj((norm * gate.sigmoid()).flatten(-2))


def collect(layer, backend, x, dy):
    """Copy the layer output, input gradient and all parameter gradients to CPU FP32."""
    layer.zero_grad(set_to_none=True)
    x = x.detach().requires_grad_(True)
    out = layer(x, backend)
    out.backward(dy)
    values = {"out": out, "dx": x.grad}
    for name, param in layer.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"{backend}: missing gradient for {name}")
        values[name] = param.grad
    return {key: value.detach().cpu().float().clone() for key, value in values.items()}


def compare(reference, actual):
    """Measure relative L2, maximum absolute error and cosine similarity for each tensor."""
    metrics = {}
    for name, expected in reference.items():
        # Accumulate large projection norms in double precision.
        observed = actual[name].double()
        expected = expected.double()
        if observed.shape != expected.shape:
            raise RuntimeError(f"{name} shape {observed.shape} differs from reference {expected.shape}")
        if not torch.isfinite(expected).all() or not torch.isfinite(observed).all():
            raise RuntimeError(f"Non-finite tensor {name}")
        delta = observed - expected
        metrics[name] = {
            "rel_l2": float(delta.norm() / expected.norm().clamp_min(1e-30)),
            "max_abs": float(delta.abs().max()),
            "cos": float(F.cosine_similarity(observed.flatten(), expected.flatten(), dim=0)),
        }
    return metrics


def benchmark(layer, x, dy, warmup, iters):
    """Alternate backend order and report synchronized forward and backward times."""
    samples = {"mega": [], "fla": []}
    for i in range(warmup + iters):
        for backend in (("mega", "fla") if i % 2 == 0 else ("fla", "mega")):
            layer.zero_grad(set_to_none=True)
            leaf = x.detach().requires_grad_(True)
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            out = layer(leaf, backend)
            torch.npu.synchronize()
            mid = time.perf_counter_ns()
            out.backward(dy)
            torch.npu.synchronize()
            end = time.perf_counter_ns()
            if i >= warmup:
                samples[backend].append(((mid - start) / 1e6, (end - mid) / 1e6, (end - start) / 1e6))
    result = {}
    for name, times in samples.items():
        result[name] = dict(zip(("fwd_ms", "bwd_ms", "step_ms"), map(statistics.median, zip(*times))))
        result[name]["samples_ms"] = times
    result["speedup"] = result["fla"]["step_ms"] / result["mega"]["step_ms"]
    return result


def check_metrics(seq, backend, metrics, max_rel_l2):
    """Report all metrics and return any MegaKDA errors above the requested threshold."""
    failures = []
    for name, info in metrics.items():
        print(seq, backend, name, info, flush=True)
        if backend == "mega" and max_rel_l2 is not None and info["rel_l2"] > max_rel_l2:
            failures.append((seq, name, info["rel_l2"]))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mindspeed-root", type=Path, default=Path.home() / "code/MindSpeed-MM")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--seq", type=int, nargs="+", default=[128, 2048])
    parser.add_argument("--reference-seq", type=int, nargs="+",
                        help="Lengths checked against native Torch (default: --seq)")
    parser.add_argument("--max-rel-l2", type=float, help="Fail if a MegaKDA relative L2 error exceeds this limit")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    args.reference_seq = args.reference_seq or args.seq
    if args.heads <= 0 or args.heads % 2 or args.hidden <= 0:
        parser.error("Use a positive even head count and a positive hidden size")
    if args.iters < 1 or args.warmup < 0 or any(s <= 0 or s % 64 for s in [*args.seq, *args.reference_seq]):
        parser.error("Use positive multiples of 64 for sequence lengths, warmup >= 0 and iters >= 1")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    ops = args.mindspeed_root / "mindspeed_mm/fsdp/ops"
    native_chunk = load_function(ops / "kda/chunk_kda_naive.py", "chunk_kda_naive")
    fla_conv = load_function(ops / "gdn/causal_conv1d_ascendc.py", "causal_conv1d_ascendc")
    layer = KdaLayer(args.hidden, args.heads, native_chunk, fla_conv)
    native = KdaLayer(args.hidden, args.heads, native_chunk, fla_conv).float()
    native.load_state_dict(layer.state_dict())
    layer.to(device)
    report = {"args": vars(args), "torch": torch.__version__, "torch_npu": torch_npu.__version__,
              "device": torch.npu.get_device_name(), "precision": "BF16 vs CPU FP32",
              "fla": importlib.metadata.version("flash-linear-attention-npu-a2"), "accuracy": {}, "timings": {}}

    def data(seq):
        return torch.randn((1, seq, args.hidden)).bfloat16()

    failures = []
    try:
        for seq in dict.fromkeys(args.reference_seq + args.seq):
            x, dy = data(seq), data(seq)
            x_npu, dy_npu = x.to(device), dy.to(device)
            if seq in args.reference_seq:
                reference = collect(native, "native", x.float(), dy.float())
                report["accuracy"][seq] = {}
                for backend in ("fla", "mega"):
                    values = collect(layer, backend, x_npu, dy_npu)
                    metrics = compare(reference, values)
                    report["accuracy"][seq][backend] = metrics
                    failures.extend(check_metrics(seq, backend, metrics, args.max_rel_l2))
                del values, reference
            if seq not in args.seq:
                continue
            result = benchmark(layer, x_npu, dy_npu, args.warmup, args.iters)
            report["timings"][seq] = result
            for backend in ("mega", "fla"):
                print(seq, backend, {k: v for k, v in result[backend].items() if k != "samples_ms"})
            print(seq, "FLA / MegaKDA", result["speedup"], flush=True)
        if args.json:
            args.json.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
        if failures:
            raise AssertionError(f"MegaKDA relative L2 threshold exceeded: {failures}")
    finally:
        layer.core.release_resources()


if __name__ == "__main__":
    main()

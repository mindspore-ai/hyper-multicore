# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Phase 3 Gate 3 verification: HyperMegaKdaGrad (P4-P7 + AIV outer) accuracy, recompute, determinism, perf."""
from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from hyper_multicore import MegaKda


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().double().reshape(-1)
    bf = b.detach().cpu().double().reshape(-1)
    na = af.norm().item()
    nb = bf.norm().item()
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(torch.dot(af, bf).item() / (na * nb + 1e-30))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().double().reshape(-1)
    bf = b.detach().cpu().double().reshape(-1)
    return float((af - bf).norm().item() / (bf.norm().item() + 1e-30))


def _bit_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.dtype == torch.bfloat16:
        return int((a.detach().cpu().view(torch.int16) != b.detach().cpu().view(torch.int16)).sum().item())
    return int((a.detach().cpu().view(torch.int32) != b.detach().cpu().view(torch.int32)).sum().item())


def exact_megakda_fp32_autograd(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
    g_in: torch.Tensor, beta_in: torch.Tensor, g_out: torch.Tensor,
    w_conv_q: torch.Tensor, w_conv_k: torch.Tensor, w_conv_v: torch.Tensor,
    a_log: torch.Tensor, dt_bias: torch.Tensor, o_norm_weight: torch.Tensor,
    d_out: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int = 128,
    lower_bound: float = -5.0,
    qk_eps: float = 1e-6,
    rms_eps: float = 1e-5,
    cu_seqlens: list[int] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact CPU FP32 autograd reference for full MegaKda (ShortConv+L2Norm+KDA+GatedRMSNorm)."""
    S = q_in.shape[0]
    H, D = num_heads, head_dim
    scale = D ** -0.5

    inputs = [
        t.detach().cpu().float().requires_grad_(True)
        for t in (q_in, k_in, v_in, g_in, beta_in, g_out,
                  w_conv_q, w_conv_k, w_conv_v, a_log, dt_bias, o_norm_weight)
    ]
    q, k, v, g, beta, go, wcq, wck, wcv, alog, dtb, onw = inputs
    segs = [(0, S)] if cu_seqlens is None else list(zip(cu_seqlens[:-1], cu_seqlens[1:]))

    def short_conv_silu(x: torch.Tensor, w: torch.Tensor, do_l2: bool) -> torch.Tensor:
        # x: [S, H*D], w: [H*D, 4] (tap 3 = current)
        outs = []
        for s0, s1 in segs:
            xs = x[s0:s1]  # [L, HD]
            L = s1 - s0
            pad = F.pad(xs.transpose(0, 1).unsqueeze(0), (3, 0))  # [1, HD, L+3]
            ws = w.unsqueeze(1)  # [HD, 1, 4]
            z = F.conv1d(pad, ws, groups=H * D).squeeze(0).transpose(0, 1)  # [L, HD]
            s = F.silu(z).view(L, H, D)
            if do_l2:
                rstd = torch.rsqrt((s * s).sum(dim=-1, keepdim=True) + qk_eps)
                s = s * rstd
            outs.append(s)
        return torch.cat(outs, dim=0)  # [S, H, D]

    q_c = short_conv_silu(q, wcq, True)
    k_c = short_conv_silu(k, wck, True)
    v_c = short_conv_silu(v, wcv, False)

    # safe_gate: -exp(A_log) * (-lower_bound * sigmoid(g + dt_bias)) = lower_bound * exp(A_log) * sigmoid(g + dt_bias)
    # Wait: check exact KDA gate formula: g_eff = -exp(A_log) * (-lower_bound) * sigmoid(...) ?
    # Exact flashserve formula (verified in Phase 0/2):
    #   gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))
    g_3d = g.view(S, H, D)
    dtb_3d = dtb.view(1, H, D)
    exp_a = torch.exp(alog).view(1, H, 1)
    g_eff = lower_bound * torch.sigmoid(exp_a * (g_3d + dtb_3d))
    b_eff = torch.sigmoid(beta)  # [S, H]

    o_list = []
    for s0, s1 in segs:
        h_state = torch.zeros((H, D, D), dtype=torch.float32)
        seg_o = []
        for t in range(s0, s1):
            qt = q_c[t] * scale          # [H, D]
            kt = k_c[t]                  # [H, D]
            vt = v_c[t]                  # [H, D]
            gt = torch.exp(g_eff[t])     # [H, D]
            bt = b_eff[t].unsqueeze(-1)  # [H, 1]
            h_state = h_state * gt.unsqueeze(-1)
            kv_proj = (h_state * kt.unsqueeze(-1)).sum(dim=1)  # [H, D]
            delta = (vt - kv_proj) * bt
            h_state = h_state + kt.unsqueeze(-1) * delta.unsqueeze(1)
            ot = (h_state * qt.unsqueeze(-1)).sum(dim=1)       # [H, D]
            seg_o.append(ot)
        o_list.append(torch.stack(seg_o, dim=0))
    o_attn = torch.cat(o_list, dim=0)  # [S, H, D]

    # GatedRMSNorm
    rstd = torch.rsqrt((o_attn * o_attn).mean(dim=-1, keepdim=True) + rms_eps)
    o_norm = (o_attn * rstd) * onw.view(1, 1, D)
    out = (o_norm * torch.sigmoid(go.view(S, H, D))).reshape(S, H * D)

    loss = (out * d_out.detach().cpu().float()).sum()
    grads = list(torch.autograd.grad(loss, inputs))
    return out.detach(), grads


def make_inputs(S: int, H: int, device: torch.device, seed: int = 42):
    torch.manual_seed(seed)
    D = 128
    q = (torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    k = (torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    v = (torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    g = (torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    beta = (torch.randn(S, H, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    g_out = (torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    d_out = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3
    return q, k, v, g, beta, g_out, d_out


def run_module_bwd(
    mod: MegaKda,
    q, k, v, g, beta, g_out, d_out,
    *,
    cu_seqlens: list[int] | None,
    save_mode: str,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    inps = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, g_out)]
    mod.zero_grad(set_to_none=True)
    out = mod(*inps, cu_seqlens=cu_seqlens, save_mode=save_mode)
    out.backward(d_out)
    grads = [t.grad.detach().clone() for t in inps] + [
        mod.q_conv1d_weight.grad.detach().clone(),
        mod.k_conv1d_weight.grad.detach().clone(),
        mod.v_conv1d_weight.grad.detach().clone(),
        mod.A_log.grad.detach().clone(),
        mod.dt_bias.grad.detach().clone(),
        mod.o_norm_weight.grad.detach().clone(),
    ]
    return out.detach().clone(), grads


GRAD_NAMES = [
    "dq", "dk", "dv", "dg", "dbeta", "dg_out",
    "dw_conv_q", "dw_conv_k", "dw_conv_v",
    "dA_log", "d_dt_bias", "d_o_norm_w",
]


def test_vs_fp32_oracle():
    device = torch.device("npu:0")
    cases = [
        ("dense_t256_h4", 256, 4, None),
        ("varlen_t300_h4", 300, 4, [0, 70, 195, 300]),
        ("varlen_tiny_h4", 131, 4, [0, 1, 33, 64, 65, 131]),
    ]
    for name, S, H, cu in cases:
        print(f"\n=== [Oracle Check] {name} (S={S}, H={H}, cu={cu}) ===")
        torch.manual_seed(1234 + S)
        mod = MegaKda(num_heads=H, head_dim=128, chunk_size=64, conv_size=4, device=device)
        with torch.no_grad():
            mod.dt_bias.uniform_(-0.3, 0.3)
            mod.o_norm_weight.uniform_(0.7, 1.3)
        q, k, v, g, beta, g_out, d_out = make_inputs(S, H, device, seed=100 + S)

        ref_out, ref_grads = exact_megakda_fp32_autograd(
            q, k, v, g, beta, g_out,
            mod.q_conv1d_weight, mod.k_conv1d_weight, mod.v_conv1d_weight,
            mod.A_log, mod.dt_bias, mod.o_norm_weight,
            d_out, num_heads=H, cu_seqlens=cu,
        )

        mode_grads = {}
        for mode in ("save", "recompute"):
            out, grads = run_module_bwd(mod, q, k, v, g, beta, g_out, d_out, cu_seqlens=cu, save_mode=mode)
            torch.npu.synchronize()
            out_cos = _cos(out, ref_out)
            assert out_cos > 0.9995, f"{name}/{mode} fwd out cos={out_cos}"
            print(f"  [{mode:9s}] fwd_cos={out_cos:.6f}")
            for gname, ga, gb in zip(GRAD_NAMES, grads, ref_grads):
                assert torch.isfinite(ga).all(), f"{name}/{mode} {gname} has non-finite!"
                c = _cos(ga, gb)
                r = _rel_l2(ga, gb)
                print(f"    {gname:10s}: cos={c:.6f}  rel_l2={r:.5f}")
                assert c >= 0.999 and r < 0.01, f"{name}/{mode} {gname} cos={c:.6f}, rel_l2={r:.5f} (>= 1%)"
            mode_grads[mode] = grads

        # Compare save vs recompute directly
        print("  [save vs recompute]:")
        for gname, gs, gr in zip(GRAD_NAMES, mode_grads["save"], mode_grads["recompute"]):
            c = _cos(gs, gr)
            r = _rel_l2(gs, gr)
            print(f"    {gname:10s}: cos={c:.6f}  rel_l2={r:.5f}")
            assert c >= 0.9998, f"{name} save vs recompute {gname} cos={c:.6f}"


def test_determinism_and_large_shapes():
    device = torch.device("npu:0")
    cases = [
        ("dense_1k_h32", 1024, 32, None),
        ("dense_2k_h32", 2048, 32, None),
        ("dense_4k_h32", 4096, 32, None),
        ("varlen_2k_h32", 2000, 32, [0, 130, 505, 1170, 2000]),
        ("varlen_4k_h32", 4096, 32, [0, 31, 97, 513, 1025, 2049, 4096]),
    ]
    for name, S, H, cu in cases:
        print(f"\n=== [Large Shape & Determinism] {name} ===")
        torch.manual_seed(2026 + S)
        mod = MegaKda(num_heads=H, head_dim=128, chunk_size=64, conv_size=4, device=device)
        q, k, v, g, beta, g_out, d_out = make_inputs(S, H, device, seed=300 + S)

        _, g_save1 = run_module_bwd(mod, q, k, v, g, beta, g_out, d_out, cu_seqlens=cu, save_mode="save")
        _, g_save2 = run_module_bwd(mod, q, k, v, g, beta, g_out, d_out, cu_seqlens=cu, save_mode="save")
        _, g_recomp = run_module_bwd(mod, q, k, v, g, beta, g_out, d_out, cu_seqlens=cu, save_mode="recompute")
        torch.npu.synchronize()

        for idx, gname in enumerate(GRAD_NAMES):
            assert torch.isfinite(g_save1[idx]).all(), f"{name}/save {gname} non-finite"
            assert torch.isfinite(g_recomp[idx]).all(), f"{name}/recompute {gname} non-finite"
            bd = _bit_diff(g_save1[idx], g_save2[idx])
            assert bd == 0, f"{name} non-deterministic {gname}: bit_diff={bd}"
            c = _cos(g_save1[idx], g_recomp[idx])
            assert c >= 0.9998, f"{name} save vs recompute {gname}: cos={c:.6f}"
        min_cos = min(_cos(a, b) for a, b in zip(g_save1, g_recomp))
        print(f"  PASS: all 12 grads finite, 0-ULP deterministic across runs, min_cos(save,recomp)={min_cos:.6f}")


def benchmark_cp1_fwd_bwd():
    device = torch.device("npu:0")
    H = 32
    mod = MegaKda(num_heads=H, head_dim=128, chunk_size=64, conv_size=4, device=device)
    print("\n=== [CP=1 Fwd + Bwd Latency & Peak HBM (H=32, 910C)] ===")
    cases = [
        ("dense_1k", 1024, None),
        ("dense_2k", 2048, None),
        ("dense_4k", 4096, None),
        ("varlen_2k", 2000, [0, 130, 505, 1170, 2000]),
        ("varlen_4k", 4096, [0, 31, 97, 513, 1025, 2049, 4096]),
    ]
    for name, S, cu in cases:
        q, k, v, g, beta, g_out, d_out = make_inputs(S, H, device, seed=500 + S)
        for mode in ("save", "recompute"):
            # Warmup
            for _ in range(3):
                run_module_bwd(mod, q, k, v, g, beta, g_out, d_out, cu_seqlens=cu, save_mode=mode)
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device)

            # Time fwd and bwd separately using NPU events
            fwd_ms, bwd_ms = [], []
            for _ in range(10):
                inps = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, g_out)]
                mod.zero_grad(set_to_none=True)
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e2 = torch.npu.Event(enable_timing=True)
                e0.record()
                out = mod(*inps, cu_seqlens=cu, save_mode=mode)
                e1.record()
                out.backward(d_out)
                e2.record()
                torch.npu.synchronize()
                fwd_ms.append(e0.elapsed_time(e1))
                bwd_ms.append(e1.elapsed_time(e2))
            peak_mb = torch.npu.max_memory_allocated(device) / (1024.0 * 1024.0)
            fm = sorted(fwd_ms)[len(fwd_ms) // 2]
            bm = sorted(bwd_ms)[len(bwd_ms) // 2]
            print(f"  {name:10s} [{mode:9s}]: fwd={fm:6.3f} ms  bwd={bm:6.3f} ms  total={fm+bm:6.3f} ms  peak={peak_mb:6.1f} MB")


if __name__ == "__main__":
    test_vs_fp32_oracle()
    test_determinism_and_large_shapes()
    benchmark_cp1_fwd_bwd()
    print("\nALL GATE 3 TESTS PASSED!")

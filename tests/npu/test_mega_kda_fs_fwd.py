# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Phase 2 Gate 2 verification: MegaKda Forward (1K/2K/4K + non-aligned varlen) + Stage R1 0-ULP Replay + Benchmark."""
from __future__ import annotations

import math
import statistics
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from fla_npu.ops import ascendc as fla_ascendc

from hyper_multicore import MegaKda
from hyper_multicore.modules.mega_kda import KdaChunkReplayEngine, KdaChunkReplayPool


def ref_shortconv_silu_l2norm(
    x: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens: list[int] | None,
    do_l2norm: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 reference matching MegaKda causal 4-tap conv1d + SiLU + optional Q/K L2Norm."""
    S, HD = x.shape
    H = HD // 128
    xf = x.float()
    wf = w.float()  # [HD, 4], tap 3 = current token
    out = torch.zeros_like(xf)
    segs = [(0, S)] if cu_seqlens is None else list(zip(cu_seqlens[:-1], cu_seqlens[1:]))
    for s0, s1 in segs:
        seg = xf[s0:s1]  # [L, HD]
        L = s1 - s0
        padded = F.pad(seg, (0, 0, 3, 0))  # [L+3, HD]
        acc = torch.zeros_like(seg)
        for tap in range(4):
            acc = acc + padded[tap:tap + L] * wf[:, tap].unsqueeze(0)
        acc = acc.to(torch.bfloat16).float()
        acc = acc * torch.sigmoid(acc.clamp(-80.0, 80.0))
        if do_l2norm:
            acc = acc.to(torch.bfloat16).float().view(L, H, 128)
            rstd = torch.rsqrt((acc * acc).sum(dim=-1, keepdim=True) + eps)
            acc = (acc * rstd).view(L, HD)
        out[s0:s1] = acc
    return out.to(torch.bfloat16).view(S, H, 128).transpose(0, 1).contiguous()  # [H, S, 128]


def ref_gated_rmsnorm(
    o_hm: torch.Tensor,  # [H, S, 128] BF16
    g_out: torch.Tensor, # [S, H*128] BF16
    w_norm: torch.Tensor, # [128] BF16
    eps: float = 1e-5,
) -> torch.Tensor:
    H, S, D = o_hm.shape
    o_tok = o_hm.transpose(0, 1).contiguous().float()  # [S, H, 128]
    g_tok = g_out.view(S, H, D).float()
    rstd = torch.rsqrt((o_tok * o_tok).mean(dim=-1, keepdim=True) + eps)
    o_norm = (o_tok * rstd * w_norm.float().view(1, 1, D)).to(torch.bfloat16).float()
    g_sig = torch.sigmoid(g_tok.clamp(-80.0, 80.0)).to(torch.bfloat16).float()
    return (o_norm * g_sig).to(torch.bfloat16).view(S, H * D)


def ref_kda_core_fp32(
    q_hm: torch.Tensor,  # [H, S, 128]
    k_hm: torch.Tensor,
    v_hm: torch.Tensor,
    g_hm: torch.Tensor,
    beta_hm: torch.Tensor,  # [H, S] raw logits
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: list[int] | None,
    scale: float,
    lower_bound: float = -5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential FP32 KDA recurrence oracle (ground truth, zero chunking shortcuts)."""
    H, S, D = q_hm.shape
    qf, kf, vf = q_hm.float(), k_hm.float(), v_hm.float()
    gf = g_hm.float()
    bf = torch.sigmoid(beta_hm.float())  # [H, S]
    a_exp = torch.exp(a_log.float()).view(H, 1, 1)
    dt = dt_bias.float().view(H, 1, D)
    decay = torch.exp(lower_bound * torch.sigmoid(a_exp * (gf + dt)))  # [H, S, D]

    segs = [(0, S)] if cu_seqlens is None else list(zip(cu_seqlens[:-1], cu_seqlens[1:]))
    o_out = torch.zeros_like(vf)
    final_states = []
    for s0, s1 in segs:
        state = torch.zeros((H, D, D), dtype=torch.float32, device=q_hm.device)
        for t in range(s0, s1):
            state = state * decay[:, t, :].unsqueeze(-1)
            kt = kf[:, t, :]        # [H, D]
            vt = vf[:, t, :]        # [H, D]
            bt = bf[:, t].unsqueeze(-1)  # [H, 1]
            v_pred = torch.einsum("hkv,hk->hv", state, kt)
            delta = (vt - v_pred) * bt
            state = state + torch.einsum("hk,hv->hkv", kt, delta)
            qt = qf[:, t, :] * scale
            o_out[:, t, :] = torch.einsum("hkv,hk->hv", state, qt)
        final_states.append(state)
    return o_out.to(torch.bfloat16), torch.stack(final_states, dim=0)


def run_standalone_fla_full(
    layer: MegaKda,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    g: torch.Tensor, beta: torch.Tensor, g_out: torch.Tensor,
    cu_seqlens: list[int] | None,
):
    """Run PyTorch outer ShortConv+L2Norm -> standalone flashserve 3-op core -> PyTorch GatedRMSNorm."""
    S, HD = q.shape
    H = layer.num_heads
    q_hm = ref_shortconv_silu_l2norm(q, layer.q_conv1d_weight, cu_seqlens, True, layer.qk_norm_eps)
    k_hm = ref_shortconv_silu_l2norm(k, layer.k_conv1d_weight, cu_seqlens, True, layer.qk_norm_eps)
    v_hm = ref_shortconv_silu_l2norm(v, layer.v_conv1d_weight, cu_seqlens, False, layer.qk_norm_eps)
    g_hm = g.view(S, H, 128).transpose(0, 1).contiguous()
    beta_hm = beta.transpose(0, 1).contiguous()

    is_varlen = cu_seqlens is not None
    layout = "NTD" if is_varlen else "BNSD"
    ci_list = None
    if is_varlen:
        ci_list = []
        for s in range(len(cu_seqlens) - 1):
            nc = (cu_seqlens[s + 1] - cu_seqlens[s] + 63) // 64
            for c in range(nc):
                ci_list.extend([s, c])
    b4 = (lambda t: t.unsqueeze(0)) if not is_varlen else (lambda t: t)
    b4_h = (lambda t: t.unsqueeze(0)) if is_varlen else (lambda t: t)

    prep = fla_ascendc.npu_chunk_kda_fwd_prepare(
        b4(q_hm), b4(k_hm), b4(v_hm), b4(g_hm), b4(beta_hm),
        layer.scale, chunk_size=64, layout=layout,
        cu_seqlens=cu_seqlens, chunk_indices=ci_list,
        safe_gate=True, lower_bound=layer.lower_bound,
        use_gate_in_kernel=True, A_log=layer.A_log, dt_bias=layer.dt_bias,
        use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=True,
        use_exp2=True, backward_mode="save",
    )
    gk, aqk, akk, w, u, qg, kg, qg_scaled = prep[:8]
    h4, v_new4, final_state = fla_ascendc.npu_chunk_fwd_h(
        b4_h(kg), b4_h(w), b4_h(u), gk=b4_h(gk), output_final_state=True,
        chunk_size=64, save_new_value=True,
        cu_seqlens=cu_seqlens, chunk_indices=ci_list, use_exp2=True, state_v_first=False,
    )
    v_new_fin = v_new4.squeeze(0) if is_varlen else v_new4
    o_core = fla_ascendc.npu_chunk_kda_fwd_finalize(
        qg_scaled, aqk, v_new_fin, h4,
        output_layout=layout, state_v_first=False,
        cu_seqlens=cu_seqlens, chunk_indices=ci_list,
    )
    o_hm = o_core if is_varlen else o_core.squeeze(0)
    return ref_gated_rmsnorm(o_hm, g_out, layer.o_norm_weight, layer.rms_norm_eps), final_state


def compare(label: str, actual: torch.Tensor, ref: torch.Tensor, *, cos_min: float = 0.9999, exact: bool = False):
    a = actual.detach().cpu().double()
    r = ref.detach().cpu().double()
    assert a.shape == r.shape, f"{label}: shape {a.shape} != {r.shape}"
    assert torch.isfinite(a).all(), f"{label}: non-finite!"
    max_abs = float((a - r).abs().max().item())
    cos = float((a.flatten() @ r.flatten()) / (a.norm() * r.norm())) if (a.norm() > 0 and r.norm() > 0) else 1.0
    mismatched_bits = int((actual.detach().cpu().contiguous().view(torch.int16) != ref.detach().cpu().contiguous().view(torch.int16)).sum().item()) if actual.dtype == torch.bfloat16 else -1
    print(f"  [CHECK] {label:32s} shape={tuple(a.shape)} max_abs={max_abs:.3e} cos={cos:.8f} bit_diff={mismatched_bits}")
    if exact:
        assert mismatched_bits == 0, f"{label} expected 0-ULP bit-exact, got {mismatched_bits} diffs!"
    else:
        assert cos >= cos_min, f"{label} FAILED: cos={cos} < {cos_min}"


def make_case(H: int, S: int, seed: int = 100, device: str = "npu:0"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    HD = H * 128
    q = (torch.randn((S, HD), generator=gen) * 0.4).to(torch.bfloat16).to(device)
    k = (torch.randn((S, HD), generator=gen) * 0.4).to(torch.bfloat16).to(device)
    v = (torch.randn((S, HD), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    g = (torch.randn((S, HD), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    beta = (torch.randn((S, H), generator=gen) * 0.8).to(torch.bfloat16).to(device)
    g_out = (torch.randn((S, HD), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    return q, k, v, g, beta, g_out


def test_accuracy_case(label: str, H: int, S: int, cu_seqlens: list[int] | None, check_fp32_seq: bool = False):
    print(f"\n=== [Accuracy] {label} (H={H}, S={S}, varlen={cu_seqlens}) ===")
    torch.manual_seed(123)
    layer_g2 = MegaKda(H, head_groups=2, device="npu:0")
    layer_g1 = MegaKda(H, head_groups=1, device="npu:0")
    layer_g1.load_state_dict(layer_g2.state_dict())
    q, k, v, g, beta, g_out = make_case(H, S, seed=100 + S)

    with torch.no_grad():
        out_eval, fh_eval, _ = layer_g2(q, k, v, g, beta, g_out, cu_seqlens=cu_seqlens, return_final_state=True)
        out_g1 = layer_g1(q, k, v, g, beta, g_out, cu_seqlens=cu_seqlens)
        out_fla, fh_fla = run_standalone_fla_full(layer_g2, q, k, v, g, beta, g_out, cu_seqlens)

    # Also check save & recompute forward modes (train mode with grad enabled)
    q_r = q.detach().requires_grad_(True)
    out_save = layer_g2(q_r, k, v, g, beta, g_out, cu_seqlens=cu_seqlens, save_mode="save")
    out_recomp = layer_g2(q_r, k, v, g, beta, g_out, cu_seqlens=cu_seqlens, save_mode="recompute")
    torch.npu.synchronize()

    compare("eval vs standalone_fla", out_eval, out_fla, cos_min=0.99995)
    compare("final_state vs standalone_fla", fh_eval, fh_fla, cos_min=0.99995)
    compare("g2 vs g1 (0-ULP)", out_eval, out_g1, exact=True)
    compare("save vs eval (0-ULP)", out_save, out_eval, exact=True)
    compare("recompute vs eval (0-ULP)", out_recomp, out_eval, exact=True)

    if check_fp32_seq:
        with torch.no_grad():
            q_hm = ref_shortconv_silu_l2norm(q, layer_g2.q_conv1d_weight, cu_seqlens, True, layer_g2.qk_norm_eps)
            k_hm = ref_shortconv_silu_l2norm(k, layer_g2.k_conv1d_weight, cu_seqlens, True, layer_g2.qk_norm_eps)
            v_hm = ref_shortconv_silu_l2norm(v, layer_g2.v_conv1d_weight, cu_seqlens, False, layer_g2.qk_norm_eps)
            g_hm = g.view(S, H, 128).transpose(0, 1).contiguous()
            b_hm = beta.transpose(0, 1).contiguous()
            o_fp32, fh_fp32 = ref_kda_core_fp32(
                q_hm, k_hm, v_hm, g_hm, b_hm, layer_g2.A_log, layer_g2.dt_bias,
                cu_seqlens, layer_g2.scale, layer_g2.lower_bound,
            )
            out_fp32 = ref_gated_rmsnorm(o_fp32, g_out, layer_g2.o_norm_weight, layer_g2.rms_norm_eps)
        compare("eval vs exact_FP32_oracle", out_eval, out_fp32, cos_min=0.9995)
        compare("final_state vs FP32_oracle", fh_eval, fh_fp32, cos_min=0.9995)


def test_stage_r1_chunk_replay(H: int = 32, total_len: int = 195, prompt_len: int = 100):
    print(f"\n=== [Stage R1 0-ULP Chunk Replay] H={H}, prompt={prompt_len} -> total={total_len} ===")
    torch.manual_seed(777)
    layer = MegaKda(H, head_groups=2, device="npu:0")
    q, k, v, g, beta, g_out = make_case(H, total_len, seed=777)

    with torch.no_grad():
        full_out = layer(q, k, v, g, beta, g_out)
        pool = KdaChunkReplayPool(max_slots=2, num_heads=H, device="npu:0")
        engine = KdaChunkReplayEngine(layer, pool)

        prefill_out = engine.prefill_slot(
            0, q[:prompt_len], k[:prompt_len], v[:prompt_len],
            g[:prompt_len], beta[:prompt_len], g_out[:prompt_len],
        )
        decoded = [prefill_out]
        for t in range(prompt_len, total_len):
            step_out = engine.decode_step(
                [0], q[t:t+1], k[t:t+1], v[t:t+1], g[t:t+1], beta[t:t+1], g_out[t:t+1],
            )
            decoded.append(step_out)
        replay_out = torch.cat(decoded, dim=0)
        torch.npu.synchronize()

    compare("Stage R1 prefill (0-ULP)", prefill_out, full_out[:prompt_len], exact=True)
    compare("Stage R1 full replay (0-ULP)", replay_out, full_out, exact=True)


def benchmark_fwd(H: int, S: int, cu_seqlens: list[int] | None = None, warmup: int = 5, iters: int = 20):
    layer_g2 = MegaKda(H, head_groups=2, device="npu:0")
    layer_g1 = MegaKda(H, head_groups=1, device="npu:0")
    layer_g1.load_state_dict(layer_g2.state_dict())
    q, k, v, g, beta, g_out = make_case(H, S, seed=999 + S)

    def time_fn(fn):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.npu.synchronize()
            times = []
            for _ in range(iters):
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                torch.npu.synchronize()
                times.append(e0.elapsed_time(e1))
        return statistics.median(times)

    t_g2 = time_fn(lambda: layer_g2(q, k, v, g, beta, g_out, cu_seqlens=cu_seqlens))
    t_g1 = time_fn(lambda: layer_g1(q, k, v, g, beta, g_out, cu_seqlens=cu_seqlens))
    t_fla = time_fn(lambda: run_standalone_fla_full(layer_g2, q, k, v, g, beta, g_out, cu_seqlens))
    tag = f"varlen_{S}" if cu_seqlens else f"dense_{S}"
    print(f"  [BENCH] {tag:14s} H={H}: MegaKda(G2)={t_g2:.3f} ms | MegaKda(G1)={t_g1:.3f} ms | StandaloneFLA+PyTorchOuter={t_fla:.3f} ms | Speedup={t_fla/t_g2:.2f}x")


def main():
    # 1. Exact FP32 oracle + standalone flashserve accuracy
    test_accuracy_case("fixed_t256_h4", H=4, S=256, cu_seqlens=None, check_fp32_seq=True)
    test_accuracy_case("varlen_t300_h4_nonaligned", H=4, S=300, cu_seqlens=[0, 70, 195, 300], check_fp32_seq=True)
    test_accuracy_case("dense_1k_h32", H=32, S=1024, cu_seqlens=None, check_fp32_seq=False)
    test_accuracy_case("dense_2k_h32", H=32, S=2048, cu_seqlens=None, check_fp32_seq=False)
    test_accuracy_case("dense_4k_h32", H=32, S=4096, cu_seqlens=None, check_fp32_seq=False)
    test_accuracy_case("varlen_2k_h32_nonaligned", H=32, S=2000, cu_seqlens=[0, 130, 505, 1170, 2000], check_fp32_seq=False)
    test_accuracy_case("varlen_4k_h32_nonaligned", H=32, S=4096, cu_seqlens=[0, 31, 97, 513, 1025, 2049, 4096], check_fp32_seq=False)

    # 2. Stage R1 0-ULP Chunk Replay
    test_stage_r1_chunk_replay(H=32, total_len=195, prompt_len=100)
    test_stage_r1_chunk_replay(H=4, total_len=140, prompt_len=63)

    # 3. Latency benchmark (CP=1, 1K / 2K / 4K + varlen)
    print("\n=== [Latency Benchmark: CP=1 Forward (H=32)] ===")
    benchmark_fwd(H=32, S=1024)
    benchmark_fwd(H=32, S=2048)
    benchmark_fwd(H=32, S=4096)
    benchmark_fwd(H=32, S=2000, cu_seqlens=[0, 130, 505, 1170, 2000])

    print("\nALL PHASE 2 GATE 2 TESTS PASSED!")


if __name__ == "__main__":
    main()

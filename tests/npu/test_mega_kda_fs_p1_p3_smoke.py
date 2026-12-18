# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Phase 1 Gate 1 verification: P1 (FwdPrepare MIX 1:2) + P3 (FwdFinalize AIC) + concurrent AIV."""
from __future__ import annotations

import math
import struct
import sys
import time
import torch
import torch_npu  # noqa: F401
from fla_npu.ops import ascendc as fla_ascendc

from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks.aimix import MixGroupScheduleBuilder
from hyper_multicore.torch.ops import _load_native

_load_native()

P1_GROUP_WORKSPACE_BYTES = 0x98000  # 608 KiB per logical core
SUBTASK_STRIDE_BYTES = 128
RECORD_FMT = "<4IQ8I3fI6I"
assert struct.calcsize(RECORD_FMT) == 96


def pack_record(
    *,
    op_kind: int,
    head_offset: int = 0,
    head_count: int = 0,
    total_heads: int = 0,
    workspace_byte_offset: int = 0,
    seq_len: int = 0,
    batch: int = 1,
    seq_num: int = 1,
    total_chunks: int = 0,
    is_varlen: int = 0,
    output_mode: int = 2,
    use_exp2: int = 1,
    has_dt_bias: int = 1,
    lower_bound: float = -5.0,
    scale: float = 1.0 / math.sqrt(128.0),
    epsilon: float = 1e-6,
    aiv_elems: int = 0,
) -> bytes:
    raw = struct.pack(
        RECORD_FMT,
        op_kind, head_offset, head_count, total_heads,
        workspace_byte_offset,
        seq_len, batch, seq_num, total_chunks,
        is_varlen, output_mode, use_exp2, has_dt_bias,
        lower_bound, scale, epsilon, aiv_elems,
        0, 0, 0, 0, 0, 0,
    )
    return raw + b"\x00" * (SUBTASK_STRIDE_BYTES - len(raw))


def make_chunk_indices(cu_seqlens: list[int], chunk_size: int = 64) -> torch.Tensor:
    rows = []
    for s in range(len(cu_seqlens) - 1):
        seg_len = cu_seqlens[s + 1] - cu_seqlens[s]
        n_chunks = (seg_len + chunk_size - 1) // chunk_size
        for c in range(n_chunks):
            rows.append([s, c])
    return torch.tensor(rows, dtype=torch.int64)


def compare_tensor(name: str, actual: torch.Tensor, ref: torch.Tensor, atol: float = 1e-5) -> None:
    a = actual.detach().cpu().double()
    r = ref.detach().cpu().double()
    assert a.shape == r.shape, f"{name}: shape mismatch {a.shape} vs {r.shape}"
    assert torch.isfinite(a).all(), f"{name}: contains non-finite values!"
    diff = (a - r).abs()
    max_abs = float(diff.max().item()) if a.numel() > 0 else 0.0
    denom = a.norm() * r.norm()
    cos = float((a.flatten() @ r.flatten()) / denom) if denom > 0 else 1.0
    bit_exact = bool(torch.equal(actual.detach().cpu(), ref.detach().cpu()))
    print(f"  [CHECK] {name:12s} shape={tuple(a.shape)} bit_exact={bit_exact} max_abs={max_abs:.3e} cos={cos:.8f}")
    assert max_abs <= atol and cos >= 0.999999, f"{name} FAILED: max_abs={max_abs}, cos={cos}"


def make_inputs(H: int, T: int, cu_seqlens_list: list[int] | None, seed: int = 42, device: str = "npu:0"):
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    D = 128
    q = (torch.randn((1, H, T, D), generator=g_gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(device)
    k = (torch.randn((1, H, T, D), generator=g_gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(device)
    v = (torch.randn((1, H, T, D), generator=g_gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)
    raw_g = (torch.randn((1, H, T, D), generator=g_gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)
    beta = torch.sigmoid(torch.randn((1, H, T), generator=g_gen, dtype=torch.float32)).to(torch.bfloat16).to(device)
    a_log = (-1.0 + 0.2 * torch.randn((H,), generator=g_gen, dtype=torch.float32)).to(device)
    dt_bias = (0.1 * torch.randn((H * D,), generator=g_gen, dtype=torch.float32)).to(device)

    is_varlen = cu_seqlens_list is not None
    if is_varlen:
        cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int64, device=device)
        chunk_indices = make_chunk_indices(cu_seqlens_list, 64).to(device)
        total_chunks = int(chunk_indices.shape[0])
        seq_num = len(cu_seqlens_list) - 1
    else:
        cu_seqlens = torch.zeros((2,), dtype=torch.int64, device=device)
        chunk_indices = torch.zeros((1, 2), dtype=torch.int64, device=device)
        total_chunks = (T + 63) // 64
        seq_num = 1

    return {
        "q": q, "k": k, "v": v, "g": raw_g, "beta": beta,
        "a_log": a_log, "dt_bias": dt_bias,
        "cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices,
        "is_varlen": is_varlen, "total_chunks": total_chunks, "seq_num": seq_num,
        "H": H, "T": T, "scale": 1.0 / math.sqrt(D), "lower_bound": -5.0,
    }


def run_standalone_fla(inp: dict, output_mode: int = 2):
    """Run standalone flashserve P1 -> P2 -> P3 for exact reference."""
    is_varlen = inp["is_varlen"]
    layout = "NTD" if is_varlen else "BNSD"
    backward_mode = "save" if output_mode == 2 else "recompute"
    cu_list = inp["cu_seqlens"].cpu().tolist() if is_varlen else None
    ci_list = inp["chunk_indices"].cpu().flatten().tolist() if is_varlen else None
    s3 = (lambda t: t.squeeze(0)) if is_varlen else (lambda t: t)
    b4 = (lambda t: t.unsqueeze(0)) if is_varlen else (lambda t: t)

    prep = fla_ascendc.npu_chunk_kda_fwd_prepare(
        s3(inp["q"]), s3(inp["k"]), s3(inp["v"]), s3(inp["g"]), s3(inp["beta"]),
        inp["scale"], chunk_size=64,
        layout=layout, cu_seqlens=cu_list, chunk_indices=ci_list,
        safe_gate=True, lower_bound=inp["lower_bound"],
        use_gate_in_kernel=True, A_log=inp["a_log"], dt_bias=inp["dt_bias"],
        use_qk_l2norm_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        use_exp2=True, backward_mode=backward_mode,
    )
    gk, aqk, akk, w, u, qg, kg, qg_scaled = prep[:8]
    h4, v_new4, final_state = fla_ascendc.npu_chunk_fwd_h(
        b4(kg), b4(w), b4(u), gk=b4(gk), output_final_state=True,
        chunk_size=64, save_new_value=True,
        cu_seqlens=cu_list, chunk_indices=ci_list, use_exp2=True, state_v_first=False,
    )
    v_new_for_fin = v_new4.squeeze(0) if is_varlen else v_new4
    attn_out = fla_ascendc.npu_chunk_kda_fwd_finalize(
        qg_scaled, aqk, v_new_for_fin, h4,
        output_layout=layout, state_v_first=False,
        cu_seqlens=cu_list, chunk_indices=ci_list,
    )
    h5 = h4.unsqueeze(0) if h4.ndim == 4 else h4
    return {
        "gk": b4(gk).contiguous(), "aqk": b4(aqk).contiguous(),
        "akk": (b4(akk).contiguous() if akk is not None else None),
        "w": b4(w).contiguous(), "u": b4(u).contiguous(),
        "qg": (b4(qg).contiguous() if qg is not None else None), "kg": b4(kg).contiguous(),
        "qg_scaled": b4(qg_scaled).contiguous(),
        "h": h5.contiguous(), "v_new": v_new4.contiguous(),
        "final_state": final_state, "attn_out": b4(attn_out).contiguous(),
    }


def launch_fs_core(
    inp: dict,
    h: torch.Tensor,
    v_new: torch.Tensor,
    records: list[bytes],
    cfg,
    num_cube_cores: int,
    workspace_bytes: int,
    aiv_in: torch.Tensor,
):
    device = inp["q"].device
    H, T = inp["H"], inp["T"]
    gk = torch.empty((1, H, T, 128), dtype=torch.float32, device=device)
    aqk = torch.empty((1, H, T, 64), dtype=torch.bfloat16, device=device)
    akk = torch.empty((1, H, T, 64), dtype=torch.bfloat16, device=device)
    w = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    u = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    qg = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    kg = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    qg_scaled = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    attn_out = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=device)
    aiv_out = torch.empty_like(aiv_in)

    table_bytes = b"".join(records)
    tiling_table = torch.frombuffer(bytearray(table_bytes), dtype=torch.uint8).to(device)
    cfg_bytes = serialize_runtime_config(cfg)
    cfg_tensor = torch.frombuffer(bytearray(cfg_bytes), dtype=torch.uint8).to(device)
    events = torch.zeros((cfg.event_capacity,), dtype=torch.int32, device=device)
    diag = torch.zeros((256,), dtype=torch.int32, device=device)

    torch.ops.hyper_multicore.mega_kda_fs_core(
        inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
        inp["a_log"], inp["dt_bias"], inp["cu_seqlens"], inp["chunk_indices"],
        h, v_new,
        gk, aqk, akk, w, u, qg, kg, qg_scaled,
        aiv_in, aiv_out,
        tiling_table, cfg_tensor, events, diag, attn_out,
        num_cube_cores, workspace_bytes,
    )
    torch.npu.synchronize()
    return {
        "gk": gk, "aqk": aqk, "akk": akk, "w": w, "u": u,
        "qg": qg, "kg": kg, "qg_scaled": qg_scaled,
        "attn_out": attn_out, "aiv_out": aiv_out,
    }


def test_single_group_p1_p3(label: str, H: int, T: int, cu_seqlens: list[int] | None, output_mode: int = 2, num_cores: int = 8):
    print(f"\n=== [Test 1] Single-Group P1 + Event + P3: {label} (mode={output_mode}, cores={num_cores}) ===")
    inp = make_inputs(H, T, cu_seqlens)
    ref = run_standalone_fla(inp, output_mode=output_mode)

    rec_p1 = pack_record(
        op_kind=0, head_offset=0, head_count=H, total_heads=H,
        workspace_byte_offset=0, seq_len=T, batch=1,
        seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
        is_varlen=int(inp["is_varlen"]), output_mode=output_mode,
        scale=inp["scale"], lower_bound=inp["lower_bound"],
    )
    rec_p3 = pack_record(
        op_kind=2, head_offset=0, head_count=H, total_heads=H,
        workspace_byte_offset=0, seq_len=T, batch=1,
        seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
        is_varlen=int(inp["is_varlen"]), output_mode=output_mode,
        scale=inp["scale"], lower_bound=inp["lower_bound"],
    )

    b = MixGroupScheduleBuilder(num_cores)
    ev = b.alloc_event()
    b.add_mix_task_group(range(num_cores), TaskType.TASK_KDA_FS_FWD_PREPARE,
                         trigger_event=ev, tiling_data_offset=0)
    b.add_cube_task_group(range(num_cores), TaskType.TASK_KDA_FS_FWD_FINALIZE,
                          dependent_event=ev, tiling_data_offset=SUBTASK_STRIDE_BYTES)
    cfg = b.finalize()

    aiv_in = torch.zeros((64,), dtype=torch.float32, device="npu:0")
    out = launch_fs_core(
        inp, ref["h"], ref["v_new"], [rec_p1, rec_p3], cfg,
        num_cube_cores=num_cores,
        workspace_bytes=num_cores * P1_GROUP_WORKSPACE_BYTES,
        aiv_in=aiv_in,
    )
    keys = [k for k in ["gk", "aqk", "akk", "w", "u", "qg", "kg", "qg_scaled"] if ref[k] is not None]
    for k in keys:
        compare_tensor(k, out[k], ref[k])
    compare_tensor("attn_out", out["attn_out"], ref["attn_out"])


def test_heterogeneous_concurrent(label: str, H: int, T: int, cu_seqlens: list[int] | None, num_cores: int = 24, iters: int = 1):
    print(f"\n=== [Test 2] Heterogeneous Concurrent (P1 MIX ∥ P3 AIC ∥ AIV): {label} (H={H}, T={T}, cores={num_cores}, iters={iters}) ===")
    assert H % 2 == 0 and num_cores % 2 == 0
    half_h = H // 2
    half_c = num_cores // 2
    g0_cores = list(range(0, half_c))
    g1_cores = list(range(half_c, num_cores))
    g0_vecs = [2 * c + s for c in g0_cores for s in (0, 1)]
    g1_vecs = [2 * c + s for c in g1_cores for s in (0, 1)]

    inp = make_inputs(H, T, cu_seqlens)
    ref = run_standalone_fla(inp, output_mode=2)

    aiv_elems = 65536
    aiv_in = torch.randn((aiv_elems,), dtype=torch.float32, device="npu:0")
    aiv_ref = 2.0 * aiv_in + 1.0

    # 5 subtask records:
    # 0: P1 Group 0 (ws offset 0)
    # 1: P3 Group 1 (headOffset=half_h, totalHeads=H)
    # 2: AIV load (first half of aiv_in -> actually full aiv_in in Phase 1, checked after Phase 2)
    # 3: P1 Group 1 (ws offset half_c * P1_GROUP_WORKSPACE_BYTES)
    # 4: P3 Group 0 (headOffset=0, totalHeads=H)
    records = [
        pack_record(op_kind=0, head_offset=0, head_count=half_h, total_heads=H,
                    workspace_byte_offset=0, seq_len=T, batch=1,
                    seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
                    is_varlen=int(inp["is_varlen"]), output_mode=2,
                    scale=inp["scale"], lower_bound=inp["lower_bound"]),
        pack_record(op_kind=2, head_offset=half_h, head_count=half_h, total_heads=H,
                    workspace_byte_offset=0, seq_len=T, batch=1,
                    seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
                    is_varlen=int(inp["is_varlen"]), output_mode=2,
                    scale=inp["scale"], lower_bound=inp["lower_bound"]),
        pack_record(op_kind=3, aiv_elems=aiv_elems),
        pack_record(op_kind=0, head_offset=half_h, head_count=half_h, total_heads=H,
                    workspace_byte_offset=half_c * P1_GROUP_WORKSPACE_BYTES, seq_len=T, batch=1,
                    seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
                    is_varlen=int(inp["is_varlen"]), output_mode=2,
                    scale=inp["scale"], lower_bound=inp["lower_bound"]),
        pack_record(op_kind=2, head_offset=0, head_count=half_h, total_heads=H,
                    workspace_byte_offset=0, seq_len=T, batch=1,
                    seq_num=inp["seq_num"], total_chunks=inp["total_chunks"],
                    is_varlen=int(inp["is_varlen"]), output_mode=2,
                    scale=inp["scale"], lower_bound=inp["lower_bound"]),
    ]

    # Phase 1:
    #   g0_cores: MIX 1:2 P1 (Group 0) -> triggers ev_p1_g0
    #   g1_cores (AIC): pure AIC P3 (Group 1) -> triggers ev_p1_g1_done
    #   g1_vecs  (AIV): pure AIV y=2x+1 (concurrent on SAME physical cores as P3!) -> triggers ev_p1_g1_done
    # Note: P3 Group 1 uses ref qg_scaled/aqk? Wait: P3 reads from io[IDX_QGSCALED] and io[IDX_AQK]!
    # So to test TRUE concurrent P1(G0) || P3(G1) || AIV(G1):
    # Pre-seed qg_scaled[:, half_h:] and aqk[:, half_h:] with ref for Group 1 BEFORE Phase 1,
    # OR run P1(G1) first? Wait: even better!
    # Wave A: g0_cores run P1(G0), g1_cores run P1(G1) -> NO, that tests P1 || P1.
    # For TRUE P1(G0) MIX || P3(G1) AIC || AIV(G1) in the SAME wave:
    #   Wave 1: g1_cores run P1(G1) -> ev_g1_prep
    #   Wave 2 (TRUE HETEROGENEOUS OVERLAP!):
    #     - g0_cores run MIX 1:2 P1(G0)             [triggers ev_g0_prep]
    #     - g1_cores (AIC) run pure AIC P3(G1)      [depends on ev_g1_prep]
    #     - g1_vecs  (AIV) run pure AIV y=2x+1      [depends on ev_g1_prep]
    #   Wave 3:
    #     - g0_cores (AIC) run pure AIC P3(G0)      [depends on ev_g0_prep]
    #     - g0_vecs  (AIV) run pure AIV y=2x+1      [depends on ev_g0_prep] (waits on ev_wave2_aiv to avoid race on aiv_out!)
    b = MixGroupScheduleBuilder(num_cores)
    ev_g1_prep = b.alloc_event()
    ev_g0_prep = b.alloc_event()
    ev_g1_aiv = b.alloc_event()

    # Wave 1: Group 1 Prepare (MIX 1:2 on g1_cores)
    b.add_mix_task_group(g1_cores, TaskType.TASK_KDA_FS_FWD_PREPARE,
                         trigger_event=ev_g1_prep, tiling_data_offset=3 * SUBTASK_STRIDE_BYTES)

    # Wave 2 (SIMULTANEOUS HETEROGENEOUS OVERLAP across all 24 cores!):
    #   Cores 0..11:  MIX 1:2 FwdPrepare(Group 0)
    #   Cores 12..23: Pure AIC FwdFinalize(Group 1)  ||  Vector lanes 24..47: Pure AIV y=2x+1
    b.add_mix_task_group(g0_cores, TaskType.TASK_KDA_FS_FWD_PREPARE,
                         trigger_event=ev_g0_prep, tiling_data_offset=0 * SUBTASK_STRIDE_BYTES)
    b.add_cube_task_group(g1_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
                          dependent_event=ev_g1_prep, tiling_data_offset=1 * SUBTASK_STRIDE_BYTES)
    b.add_vector_task_group(g1_vecs, TaskType.TASK_KDA_CONV,
                            dependent_event=ev_g1_prep, trigger_event=ev_g1_aiv,
                            tiling_data_offset=2 * SUBTASK_STRIDE_BYTES)

    # Wave 3: Group 0 Finalize (AIC on g0_cores) || AIV (on g0_vecs, after Wave 2 AIV finishes)
    b.add_cube_task_group(g0_cores, TaskType.TASK_KDA_FS_FWD_FINALIZE,
                          dependent_event=ev_g0_prep, tiling_data_offset=4 * SUBTASK_STRIDE_BYTES)
    b.add_vector_task_group(g0_vecs, TaskType.TASK_KDA_CONV,
                            dependent_event=ev_g1_aiv, tiling_data_offset=2 * SUBTASK_STRIDE_BYTES)
    cfg = b.finalize()

    ws_bytes = num_cores * P1_GROUP_WORKSPACE_BYTES
    t0 = time.perf_counter()
    for it in range(iters):
        out = launch_fs_core(
            inp, ref["h"], ref["v_new"], records, cfg,
            num_cube_cores=num_cores, workspace_bytes=ws_bytes, aiv_in=aiv_in,
        )
        if it == 0 or it == iters - 1:
            for k in ["gk", "aqk", "akk", "w", "u", "qg", "kg", "qg_scaled", "attn_out"]:
                compare_tensor(f"{k}[it={it}]", out[k], ref[k])
            compare_tensor(f"aiv_out[it={it}]", out["aiv_out"], aiv_ref)
    dt = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"  [PASS] {label}: {iters} iters OK, avg {dt:.3f} ms/iter")


def main():
    quick_sanitizer = "--sanitizer" in sys.argv
    if quick_sanitizer:
        # Compact fast concurrent run for mssanitizer synccheck / memcheck
        test_heterogeneous_concurrent("sanitizer_varlen_t195_h4", H=4, T=195, cu_seqlens=[0, 70, 195], num_cores=8, iters=1)
        print("\nALL SANITIZER CASES PASSED!")
        return

    # 1. Single-group P1 + P3 (dense & non-64-aligned varlen, Save & Recompute)
    test_single_group_p1_p3("fixed_t256_h4_save", H=4, T=256, cu_seqlens=None, output_mode=2, num_cores=8)
    test_single_group_p1_p3("fixed_t256_h4_recompute", H=4, T=256, cu_seqlens=None, output_mode=1, num_cores=8)
    test_single_group_p1_p3("varlen_t300_h4_save", H=4, T=300, cu_seqlens=[0, 70, 195, 300], output_mode=2, num_cores=8)

    # 2. Heterogeneous concurrent stress tests (focused 1K/2K/4K + non-64-aligned varlen)
    test_heterogeneous_concurrent("fixed_t256_h4", H=4, T=256, cu_seqlens=None, num_cores=8, iters=1)
    test_heterogeneous_concurrent("varlen_t300_h4_100x", H=4, T=300, cu_seqlens=[0, 70, 195, 300], num_cores=24, iters=100)
    test_heterogeneous_concurrent("dense_1k_h32_100x", H=32, T=1024, cu_seqlens=None, num_cores=24, iters=100)
    test_heterogeneous_concurrent("dense_2k_h32", H=32, T=2048, cu_seqlens=None, num_cores=24, iters=5)
    test_heterogeneous_concurrent("dense_4k_h32", H=32, T=4096, cu_seqlens=None, num_cores=24, iters=5)
    test_heterogeneous_concurrent("varlen_2k_nonaligned_h32", H=32, T=2000, cu_seqlens=[0, 130, 505, 1170, 2000], num_cores=24, iters=5)

    print("\nALL PHASE 1 GATE 1 TESTS PASSED!")


if __name__ == "__main__":
    main()

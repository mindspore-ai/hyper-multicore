# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Phase 4 Gate 4: CP=16 PrefixSum (built-in SHMEM v1.8.0) vs CP=1 parity + 1K/2K/4K dense & varlen benchmark."""
from __future__ import annotations

import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from hyper_multicore import MegaKda
from hyper_multicore.modules.mega_kda.workspace import compute_bwd_cache_bytes


GRAD_NAMES = [
    "dq", "dk", "dv", "dg", "dbeta", "dg_out",
    "dw_conv_q", "dw_conv_k", "dw_conv_v",
    "dA_log", "d_dt_bias", "d_o_norm_w",
]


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


def _make_global_tensors(T_global: int, H: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    D = 128
    q = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    k = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    v = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    g = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    beta = (torch.randn(T_global, H, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    g_out = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    d_out = (torch.randn(T_global, H * D, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    return q, k, v, g, beta, g_out, d_out


def _init_deterministic_weights(mod: MegaKda, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if name == "A_log":
                val = (torch.rand(p.shape, generator=gen) * 0.8 + 0.2).log().neg()
            elif name == "o_norm_weight":
                val = torch.rand(p.shape, generator=gen) * 0.6 + 0.7
            elif name == "dt_bias":
                val = (torch.rand(p.shape, generator=gen) - 0.5) * 0.6
            else:
                val = (torch.rand(p.shape, generator=gen) - 0.5) * 0.5
            p.copy_(val.to(device=p.device, dtype=p.dtype))


def _all_gather_tokens(local_t: torch.Tensor, world: int) -> torch.Tensor:
    parts = [torch.empty_like(local_t) for _ in range(world)]
    dist.all_gather(parts, local_t.contiguous())
    return torch.cat(parts, dim=0)


def test_cp16_vs_cp1_parity(rank: int, world: int, device: torch.device):
    H = 32
    cases = [
        ("cp16_dense_1k", 1024, None),
        (
            "cp16_varlen_1k_nonaligned",
            1024,
            [0, 70, 505, 1170, 2048, 2111, 5000, 10250, 1024 * world],
        ),
        (
            "cp16_varlen_non64_local",
            1000,
            [0, 130, 505, 1170, 2000, 3333, 7777, 12345, 1000 * world],
        ),
        ("cp16_dense_2k", 2048, None),
        (
            "cp16_varlen_2k_nonaligned",
            2048,
            [0, 130, 505, 1170, 2048, 3333, 7777, 15000, 22222, 2048 * world],
        ),
        ("cp16_dense_4k", 4096, None),
        (
            "cp16_varlen_4k_nonaligned",
            4096,
            [0, 70, 505, 1170, 4096, 5500, 12345, 30000, 49155, 4096 * world],
        ),
    ]

    mod_cp = MegaKda(
        num_heads=H, head_dim=128, chunk_size=64, conv_size=4,
        cp_size=world, cp_rank=rank, cp_group=dist.group.WORLD, device=device,
    )
    _init_deterministic_weights(mod_cp, seed=777)

    mod_ref = None
    if rank == 0:
        mod_ref = MegaKda(num_heads=H, head_dim=128, chunk_size=64, conv_size=4, device=device)
        _init_deterministic_weights(mod_ref, seed=777)

    for name, seq_local, cu_global in cases:
        T_global = seq_local * world
        q_g, k_g, v_g, g_g, b_g, go_g, do_g = _make_global_tensors(T_global, H, seed=900 + seq_local)
        s0, s1 = rank * seq_local, (rank + 1) * seq_local

        for mode in ("save", "recompute"):
            # CP=16 run across all 16 ranks
            inps_cp = [
                t[s0:s1].to(device=device).detach().clone().requires_grad_(True)
                for t in (q_g, k_g, v_g, g_g, b_g, go_g)
            ]
            do_cp = do_g[s0:s1].to(device=device)
            mod_cp.zero_grad(set_to_none=True)
            out_cp = mod_cp(*inps_cp, cu_seqlens=cu_global, save_mode=mode)
            out_cp.backward(do_cp)
            torch.npu.synchronize(device)

            out_full_cpu = _all_gather_tokens(out_cp.detach(), world).cpu() if rank == 0 else _all_gather_tokens(out_cp.detach(), world)
            tok_grads_full_cpu = []
            for t in inps_cp:
                g_full = _all_gather_tokens(t.grad.detach(), world)
                tok_grads_full_cpu.append(g_full.cpu() if rank == 0 else None)
                del g_full
            param_grads_cp_cpu = [
                p.grad.detach().cpu() if rank == 0 else None
                for p in (
                    mod_cp.q_conv1d_weight, mod_cp.k_conv1d_weight, mod_cp.v_conv1d_weight,
                    mod_cp.A_log, mod_cp.dt_bias, mod_cp.o_norm_weight,
                )
            ]
            del out_cp, inps_cp, do_cp
            if rank != 0:
                del out_full_cpu
            mod_cp.zero_grad(set_to_none=True)
            torch.npu.empty_cache()

            if rank == 0:
                all_cp = tok_grads_full_cpu + param_grads_cp_cpu
                assert mod_ref is not None
                inps_ref = [
                    t.to(device=device).detach().clone().requires_grad_(True)
                    for t in (q_g, k_g, v_g, g_g, b_g, go_g)
                ]
                do_ref = do_g.to(device=device)
                mod_ref.zero_grad(set_to_none=True)
                out_ref = mod_ref(*inps_ref, cu_seqlens=cu_global, save_mode=mode)
                out_ref.backward(do_ref)
                torch.npu.synchronize(device)

                out_ref_cpu = out_ref.detach().cpu()
                all_ref = [t.grad.detach().cpu() for t in inps_ref] + [
                    p.grad.detach().cpu()
                    for p in (
                        mod_ref.q_conv1d_weight, mod_ref.k_conv1d_weight, mod_ref.v_conv1d_weight,
                        mod_ref.A_log, mod_ref.dt_bias, mod_ref.o_norm_weight,
                    )
                ]
                del out_ref, inps_ref, do_ref
                mod_ref.zero_grad(set_to_none=True)
                torch.npu.empty_cache()

                oc = _cos(out_full_cpu, out_ref_cpu)
                or2 = _rel_l2(out_full_cpu, out_ref_cpu)
                print(f"\n=== [CP={world} vs CP=1 Parity] {name} [{mode}] ===", flush=True)
                print(f"  fwd_out   : cos={oc:.6f}  rel_l2={or2:.5f}", flush=True)
                assert torch.isfinite(out_full_cpu).all() and oc >= 0.9995, f"{name}/{mode} fwd cos={oc}"
                for gname, ga, gb in zip(GRAD_NAMES, all_cp, all_ref):
                    assert torch.isfinite(ga).all(), f"{name}/{mode} {gname} non-finite!"
                    c = _cos(ga, gb)
                    r = _rel_l2(ga, gb)
                    print(f"  {gname:10s}: cos={c:.6f}  rel_l2={r:.5f}", flush=True)
                    assert c >= 0.999, f"{name}/{mode} {gname} cos={c:.6f} < 0.999"
                del out_full_cpu, out_ref_cpu, all_cp, all_ref

            dist.barrier()


def benchmark_cp16(rank: int, world: int, device: torch.device):
    H = 32
    mod = MegaKda(
        num_heads=H, head_dim=128, chunk_size=64, conv_size=4,
        cp_size=world, cp_rank=rank, cp_group=dist.group.WORLD, device=device,
    )
    _init_deterministic_weights(mod, seed=123)

    if rank == 0:
        print(f"\n=== [CP={world} Fwd + Bwd Latency & bwd_cache HBM (H=32, {world}x 910C)] ===", flush=True)

    cases = [
        ("dense_1k", 1024, None),
        ("dense_2k", 2048, None),
        ("dense_4k", 4096, None),
        ("varlen_2k", 2048, [0, 130, 1505, 5170, 12000, 21000, 2048 * world]),
        ("varlen_4k", 4096, [0, 31, 2097, 10513, 25025, 45049, 4096 * world]),
    ]
    for name, S, cu_global in cases:
        D = 128
        torch.manual_seed(42 + rank)
        q = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3
        k = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3
        v = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3
        g = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.5
        b = torch.randn(S, H, device=device, dtype=torch.bfloat16) * 0.5
        go = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.5
        do = torch.randn(S, H * D, device=device, dtype=torch.bfloat16) * 0.3

        for mode in ("save", "recompute"):
            # Warmup
            for _ in range(3):
                inps = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, b, go)]
                mod.zero_grad(set_to_none=True)
                out = mod(*inps, cu_seqlens=cu_global, save_mode=mode)
                out.backward(do)
            torch.npu.synchronize(device)
            dist.barrier()

            fwd_ms, bwd_ms = [], []
            for _ in range(10):
                inps = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, b, go)]
                mod.zero_grad(set_to_none=True)
                dist.barrier()
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e2 = torch.npu.Event(enable_timing=True)
                e0.record()
                out = mod(*inps, cu_seqlens=cu_global, save_mode=mode)
                e1.record()
                out.backward(do)
                e2.record()
                torch.npu.synchronize(device)
                fwd_ms.append(e0.elapsed_time(e1))
                bwd_ms.append(e1.elapsed_time(e2))

            fm = sorted(fwd_ms)[len(fwd_ms) // 2]
            bm = sorted(bwd_ms)[len(bwd_ms) // 2]
            # Take max across ranks for true synchronous step latency
            lat = torch.tensor([fm, bm], dtype=torch.float32, device=device)
            dist.all_reduce(lat, op=dist.ReduceOp.MAX)
            if rank == 0:
                save_int = 2 if mode == "save" else 1
                cache_mb = compute_bwd_cache_bytes(S, H, (S + 63) // 64, save_int, cp_size=world) / (1024.0 * 1024.0)
                print(
                    f"  {name:10s} (global={S*world:5d}) [{mode:9s}]: "
                    f"fwd={lat[0].item():6.3f} ms  bwd={lat[1].item():6.3f} ms  "
                    f"total={(lat[0]+lat[1]).item():6.3f} ms  bwd_cache={cache_mb:5.1f} MB/rank",
                    flush=True,
                )


def main():
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    test_cp16_vs_cp1_parity(rank, world, device)
    benchmark_cp16(rank, world, device)

    dist.barrier()
    if rank == 0:
        print(f"\nALL GATE 4 CP={world} TESTS PASSED!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

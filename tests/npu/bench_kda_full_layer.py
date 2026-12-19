# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Full KDA layer (KimiDeltaAttention) apples-to-apples benchmark & parity suite.

Compares three backends inside the exact same KimiDeltaAttention full layer
(q/k/v/f_a/f_b/b/g/o_proj + ShortConv1d + KDA + GatedRMSNorm):
  1. fla_allgather  : MindSpeed-MM-megakda-cp16-20261215 baseline
                      (AscendC causal_conv1d + fla_npu chunk_kda + AllGather CP + npu_rms_norm*sigmoid)
  2. ours_save      : hyper-multicore flashserve MegaKda (save_mode="save", SHMEM v1.8.0 CP=16)
  3. ours_recompute : hyper-multicore flashserve MegaKda (save_mode="recompute", SHMEM v1.8.0 CP=16)
  4. ref_megakda    : reference megakda-20261215 MegaKda (cp_mode="prefix_sum" or "allgather")
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import warnings
from typing import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

warnings.filterwarnings("ignore", category=FutureWarning)

MM_CP16_ROOT = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-scale-llm/qinhaibo/MindSpeed-MM-megakda-cp16-20261215"


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    return F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()


class FullKdaLayer(nn.Module):
    """Exact KimiDeltaAttention full layer matching MindSpeed-MM-kda8 / megakda-cp16-20261215."""

    def __init__(
        self,
        *,
        backend: str,
        hidden_size: int = 4096,
        num_heads: int = 32,
        head_dim: int = 128,
        conv_size: int = 4,
        use_full_rank_gate: bool = True,
        gate_lower_bound: float = -5.0,
        rms_norm_eps: float = 1e-6,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_group=None,
        ref_cp_mode: str = "prefix_sum",
        fuse_g_proj: bool = False,
        fuse_o_proj: bool = False,
        device: torch.device = torch.device("npu:0"),
    ):
        super().__init__()
        self.backend = backend
        self.fuse_g_proj = bool(fuse_g_proj)
        self.fuse_o_proj = bool(fuse_o_proj)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_size = conv_size
        self.use_full_rank_gate = use_full_rank_gate
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = rms_norm_eps
        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.cp_group = cp_group

        proj_dim = num_heads * head_dim
        kw = dict(bias=False, device=device, dtype=torch.bfloat16)
        self.q_proj = nn.Linear(hidden_size, proj_dim, **kw)
        self.k_proj = nn.Linear(hidden_size, proj_dim, **kw)
        self.v_proj = nn.Linear(hidden_size, proj_dim, **kw)
        self.f_a_proj = nn.Linear(hidden_size, head_dim, **kw)
        self.f_b_proj = nn.Linear(head_dim, proj_dim, **kw)
        self.b_proj = nn.Linear(hidden_size, num_heads, **kw)
        if use_full_rank_gate:
            self.g_proj = nn.Linear(hidden_size, proj_dim, **kw)
        else:
            self.g_a_proj = nn.Linear(hidden_size, head_dim, **kw)
            self.g_b_proj = nn.Linear(head_dim, proj_dim, **kw)
        self.o_proj = nn.Linear(proj_dim, hidden_size, **kw)

        if backend == "fla_allgather":
            self._cc1d = _load_module(
                "cc1d_ascendc", f"{MM_CP16_ROOT}/mindspeed_mm/fsdp/ops/gdn/causal_conv1d_ascendc.py"
            )
            self._agcp = _load_module(
                "agcp_kda", f"{MM_CP16_ROOT}/mindspeed_mm/fsdp/ops/kda/allgather_cp.py"
            )
            self.q_conv1d_weight = nn.Parameter(torch.empty(proj_dim, conv_size, device=device, dtype=torch.bfloat16))
            self.k_conv1d_weight = nn.Parameter(torch.empty(proj_dim, conv_size, device=device, dtype=torch.bfloat16))
            self.v_conv1d_weight = nn.Parameter(torch.empty(proj_dim, conv_size, device=device, dtype=torch.bfloat16))
            self.A_log = nn.Parameter(torch.empty(num_heads, device=device, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.empty(proj_dim, device=device, dtype=torch.float32))
            self.o_norm_weight = nn.Parameter(torch.ones(head_dim, device=device, dtype=torch.bfloat16))
            self.core = None
        elif backend in ("ours_save", "ours_recompute"):
            from hyper_multicore.modules.mega_kda import MegaKda

            save_mode = "save" if backend == "ours_save" else "recompute"
            self.core = MegaKda(
                num_heads=num_heads,
                head_dim=head_dim,
                chunk_size=64,
                conv_size=conv_size,
                gate_lower_bound=gate_lower_bound,
                rms_norm_eps=rms_norm_eps,
                save_mode=save_mode,
                cp_size=cp_size,
                cp_rank=cp_rank,
                cp_group=cp_group,
                device=device,
            )
        elif backend == "ref_megakda":
            from hyper_multicore.modules.mega_kda import MegaKda

            self.core = MegaKda(
                num_heads=num_heads,
                head_dim=head_dim,
                chunk_size=64,
                conv_size=conv_size,
                gate_lower_bound=gate_lower_bound,
                rms_norm_eps=rms_norm_eps,
                cp_size=cp_size,
                cp_rank=cp_rank,
                cp_group=cp_group,
                cp_mode=ref_cp_mode,
                device=device,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        self.init_deterministic(seed=2026)

    def init_deterministic(self, seed: int = 2026) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, p in sorted(self.named_parameters(), key=lambda kv: kv[0].replace("core.", "")):
                if name.endswith("A_log"):
                    val = -torch.rand(p.shape, generator=gen) * 0.8 - 0.1
                elif name.endswith("o_norm_weight"):
                    val = torch.ones(p.shape) + (torch.rand(p.shape, generator=gen) - 0.5) * 0.2
                elif "conv1d" in name:
                    val = (torch.rand(p.shape, generator=gen) - 0.5) * 0.5
                elif name.endswith("dt_bias"):
                    val = (torch.rand(p.shape, generator=gen) - 0.5) * 0.4
                else:
                    val = (torch.rand(p.shape, generator=gen) - 0.5) * (0.5 / (p.shape[-1] ** 0.5))
                p.copy_(val.to(device=p.device, dtype=p.dtype))

    def _run_fla_allgather_core(
        self,
        q_p: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        g_p: torch.Tensor,
        b_p: torch.Tensor,
        go_p: torch.Tensor,
        cu_seqlens: Sequence[int] | None,
    ) -> torch.Tensor:
        batch, tokens = q_p.shape[:2]
        H, D = self.num_heads, self.head_dim
        width = self.conv_size - 1

        if self.cp_size > 1:
            # Exact MindSpeed-MM-megakda-cp16-20261215 forward_kda_allgather flow
            tails = self._agcp.convolution_halo(torch.cat((q_p, k_p, v_p), dim=-1), self.cp_group, width)
            halos = tails.chunk(3, dim=-1)
            qkv_bnsd = []
            for proj, halo, w in zip(
                (q_p, k_p, v_p), halos, (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight)
            ):
                ext = torch.cat((halo, proj), dim=1)
                # causal_conv1d_ascendc directly returns BNSD [1, H, S+3, D]!
                y_bnsd, _ = self._cc1d.causal_conv1d_ascendc(ext, w, H=H, activation="silu", cu_seqlens=None)
                qkv_bnsd.append(y_bnsd[:, :, width:, :].contiguous())
            q_bnsd, k_bnsd, v_bnsd = qkv_bnsd
            exchange = self._agcp._NativeStateExchange(self.cp_group)
            metadata = {}
        else:
            cu_list = list(cu_seqlens) if cu_seqlens is not None else None
            qkv_bnsd = []
            for proj, w in zip(
                (q_p, k_p, v_p), (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight)
            ):
                y_bnsd, _ = self._cc1d.causal_conv1d_ascendc(proj, w, H=H, activation="silu", cu_seqlens=cu_list)
                qkv_bnsd.append(y_bnsd.contiguous())
            q_bnsd, k_bnsd, v_bnsd = qkv_bnsd
            exchange = None
            if cu_list is not None:
                ci = []
                for s_idx in range(len(cu_list) - 1):
                    seg_len = cu_list[s_idx + 1] - cu_list[s_idx]
                    n_c = (seg_len + 63) // 64
                    for c_idx in range(n_c):
                        ci.extend([s_idx, c_idx])
                metadata = {
                    "cu_seqlens": tuple(cu_list),
                    "chunk_indices": tuple(ci),
                }
            else:
                metadata = {}

        g_bsnd = g_p.view(batch, tokens, H, D).contiguous()
        b_bsh = b_p.contiguous()
        o_bsnd = self._agcp._AscendCKDAStages.apply(
            q_bnsd,
            k_bnsd,
            v_bnsd,
            g_bsnd,
            b_bsh,
            self.A_log,
            self.dt_bias.view(H, D),
            D ** -0.5,
            float(self.gate_lower_bound),
            metadata,
            exchange,
        )
        # Exact KimiK_3_MoeRMSNormGated (NPU fused RMSNorm * sigmoid(g_out))
        o_normed = torch_npu.npu_rms_norm(o_bsnd, self.o_norm_weight, self.rms_norm_eps)[0]
        o_normed = o_normed * F.sigmoid(go_p.view(batch, tokens, H, D))
        return o_normed.reshape(batch, tokens, -1)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: Sequence[int] | None = None) -> torch.Tensor:
        # Shared linear projections across all backends
        q_p = self.q_proj(hidden_states)
        k_p = self.k_proj(hidden_states)
        v_p = self.v_proj(hidden_states)
        g_p = self.f_b_proj(self.f_a_proj(hidden_states))
        b_p = self.b_proj(hidden_states)
        o_w = self.o_proj.weight if (self.fuse_o_proj and self.backend in ("ours_save", "ours_recompute")) else None
        if self.fuse_g_proj and self.use_full_rank_gate and self.backend in ("ours_save", "ours_recompute"):
            out = self.core(
                q_p, k_p, v_p, g_p, b_p,
                cu_seqlens=cu_seqlens,
                hidden_states=hidden_states,
                g_proj_weight=self.g_proj.weight,
                o_proj_weight=o_w,
            )
            return out if o_w is not None else self.o_proj(out)
        if self.use_full_rank_gate:
            go_p = self.g_proj(hidden_states)
        else:
            go_p = self.g_b_proj(self.g_a_proj(hidden_states))
        if self.backend == "fla_allgather":
            o_core = self._run_fla_allgather_core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens)
            return self.o_proj(o_core)
        out = self.core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=cu_seqlens, o_proj_weight=o_w) if o_w is not None else self.core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=cu_seqlens)
        return out if o_w is not None else self.o_proj(out)

    def forward_core_only(
        self,
        q_p: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        g_p: torch.Tensor,
        b_p: torch.Tensor,
        go_p: torch.Tensor,
        cu_seqlens: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if self.backend == "fla_allgather":
            return self._run_fla_allgather_core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens)
        return self.core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=cu_seqlens)


def run_benchmark(args):
    is_dist = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_dist:
        dist.init_process_group(backend="hccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        group = dist.group.WORLD
    else:
        rank, world, group = 0, 1, None

    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")

    H = args.heads
    hidden = args.hidden_size
    layer = FullKdaLayer(
        backend=args.backend,
        hidden_size=hidden,
        num_heads=H,
        head_dim=128,
        conv_size=4,
        use_full_rank_gate=True,
        gate_lower_bound=-5.0,
        rms_norm_eps=1e-6,
        cp_size=world,
        cp_rank=rank,
        cp_group=group,
        ref_cp_mode=args.ref_cp_mode,
        fuse_g_proj=args.fuse_g_proj,
        fuse_o_proj=args.fuse_o_proj,
        device=device,
    )

    if world == 1:
        cases = [
            ("dense_1k", 1024, None),
            ("dense_2k", 2048, None),
            ("dense_4k", 4096, None),
            ("varlen_2k", 2048, [0, 130, 505, 1170, 2048]),
            ("varlen_4k", 4096, [0, 70, 505, 1170, 2048, 2500, 3333, 4096]),
        ]
    else:
        cases = [
            ("dense_1k", 1024, None),
            ("dense_2k", 2048, None),
            ("dense_4k", 4096, None),
        ]
        if args.backend != "fla_allgather":
            cases += [
                ("varlen_2k", 2048, [0, 130, 505, 1170, 2048, 3333, 7777, 15000, 2048 * world]),
                ("varlen_4k", 4096, [0, 70, 505, 1170, 4096, 5500, 12345, 30000, 4096 * world]),
            ]

    if rank == 0:
        tag = f"{args.backend}" + ("+fuse_g" if args.fuse_g_proj else "") + ("+fuse_dwo" if args.fuse_o_proj else "") + (f"({args.ref_cp_mode})" if args.backend == "ref_megakda" else "")
        print(f"\n=== [Full KDA Layer + Core] backend={tag}  CP={world}  H={H}  hidden={hidden} ===", flush=True)

    if args.dump_parity or args.check_parity:
        S_p = 1024
        gen = torch.Generator(device="cpu").manual_seed(777 + rank)
        x_p = (torch.randn(1, S_p, hidden, generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        do_p = (torch.randn(1, S_p, hidden, generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
        layer.zero_grad(set_to_none=True)
        out_p = layer(x_p, cu_seqlens=None)
        out_p.backward(do_p)
        torch.npu.synchronize(device)
        snap = {
            "out": out_p.detach().cpu(),
            "dx": x_p.grad.detach().cpu(),
            "dq_proj": layer.q_proj.weight.grad.detach().cpu(),
            "dk_proj": layer.k_proj.weight.grad.detach().cpu(),
            "dv_proj": layer.v_proj.weight.grad.detach().cpu(),
            "dg_proj": layer.g_proj.weight.grad.detach().cpu(),
            "do_proj": layer.o_proj.weight.grad.detach().cpu(),
        }
        if args.dump_parity:
            if rank == 0:
                torch.save(snap, args.dump_parity)
                print(f"[parity] dumped {args.backend} CP={world} H={H} -> {args.dump_parity}", flush=True)
        if args.check_parity:
            if rank == 0:
                ref = torch.load(args.check_parity, map_location="cpu", weights_only=True)
                parts = []
                for k_name in ("out", "dx", "dq_proj", "dk_proj", "dv_proj", "dg_proj", "do_proj"):
                    if k_name not in ref:
                        continue
                    c = _cos(snap[k_name], ref[k_name])
                    parts.append(f"{k_name}={c:.6f}")
                print(f"[parity] {args.backend} vs ref (CP={world} H={H} S=1024): " + "  ".join(parts), flush=True)
        if args.backend == "ref_megakda" and layer.core is not None and hasattr(layer.core, "release_resources"):
            layer.core.release_resources()
        if is_dist:
            dist.barrier()
            dist.destroy_process_group()
        return

    for name, S, cu in cases:
        # 1) Full KDA Layer (hidden_states -> o_proj)
        x = (torch.randn(1, S, hidden, dtype=torch.bfloat16, device=device) * 0.2).detach().clone().requires_grad_(True)
        do = torch.randn(1, S, hidden, dtype=torch.bfloat16, device=device) * 0.2

        for _ in range(args.warmup):
            layer.zero_grad(set_to_none=True)
            x.grad = None
            out = layer(x, cu_seqlens=cu)
            out.backward(do)
        torch.npu.synchronize(device)
        if is_dist:
            dist.barrier()

        torch.npu.reset_peak_memory_stats(device)
        f_ms, b_ms = [], []
        for _ in range(args.iters):
            layer.zero_grad(set_to_none=True)
            x.grad = None
            if is_dist:
                dist.barrier()
            torch.npu.synchronize(device)
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            e0.record()
            out = layer(x, cu_seqlens=cu)
            e1.record()
            out.backward(do)
            e2.record()
            torch.npu.synchronize(device)
            f_ms.append(e0.elapsed_time(e1))
            b_ms.append(e1.elapsed_time(e2))
        peak_mb = torch.npu.max_memory_allocated(device) / (1024 * 1024)
        if is_dist:
            dist.barrier()

        # 2) Core-only (conv + KDA + CP comm + GatedRMSNorm)
        proj_dim = H * 128
        inps_c = [
            (torch.randn(1, S, proj_dim, dtype=torch.bfloat16, device=device) * 0.2).detach().clone().requires_grad_(True)
            for _ in range(4)
        ]
        b_c = (torch.randn(1, S, H, dtype=torch.bfloat16, device=device) * 0.2).detach().clone().requires_grad_(True)
        go_c = (torch.randn(1, S, proj_dim, dtype=torch.bfloat16, device=device) * 0.2).detach().clone().requires_grad_(True)
        do_c = torch.randn(1, S, proj_dim, dtype=torch.bfloat16, device=device) * 0.2

        for _ in range(args.warmup):
            layer.zero_grad(set_to_none=True)
            for t in (*inps_c, b_c, go_c):
                t.grad = None
            oc = layer.forward_core_only(inps_c[0], inps_c[1], inps_c[2], inps_c[3], b_c, go_c, cu_seqlens=cu)
            oc.backward(do_c)
        torch.npu.synchronize(device)
        if is_dist:
            dist.barrier()

        cf_ms, cb_ms = [], []
        for _ in range(args.iters):
            layer.zero_grad(set_to_none=True)
            for t in (*inps_c, b_c, go_c):
                t.grad = None
            if is_dist:
                dist.barrier()
            torch.npu.synchronize(device)
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            e0.record()
            oc = layer.forward_core_only(inps_c[0], inps_c[1], inps_c[2], inps_c[3], b_c, go_c, cu_seqlens=cu)
            e1.record()
            oc.backward(do_c)
            e2.record()
            torch.npu.synchronize(device)
            cf_ms.append(e0.elapsed_time(e1))
            cb_ms.append(e1.elapsed_time(e2))
        if is_dist:
            dist.barrier()

        if rank == 0:
            fm = sorted(f_ms)[len(f_ms) // 2]
            bm = sorted(b_ms)[len(b_ms) // 2]
            cfm = sorted(cf_ms)[len(cf_ms) // 2]
            cbm = sorted(cb_ms)[len(cb_ms) // 2]
            print(
                f"  {name:10s} (G={S*world:5d}) | "
                f"FULL: fwd={fm:6.3f} bwd={bm:6.3f} tot={fm+bm:6.3f} ms (peak={peak_mb:6.1f} MB) | "
                f"CORE: fwd={cfm:6.3f} bwd={cbm:6.3f} tot={cfm+cbm:6.3f} ms",
                flush=True,
            )

    if args.backend == "ref_megakda" and layer.core is not None and hasattr(layer.core, "release_resources"):
        layer.core.release_resources()
    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["fla_allgather", "ours_save", "ours_recompute", "ref_megakda"])
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--hidden-size", type=int, default=4096)
    p.add_argument("--ref-cp-mode", type=str, default="prefix_sum")
    p.add_argument("--fuse-g-proj", action="store_true")
    p.add_argument("--fuse-o-proj", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--dump-parity", type=str, default="")
    p.add_argument("--check-parity", type=str, default="")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()

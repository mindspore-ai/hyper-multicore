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
"""MegaKda core forward precision & performance benchmark (self-contained reference)."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # pylint: disable=unused-import

from hyper_multicore.modules.mega_kda import MegaKda


def _ulysses_all_to_all(x: torch.Tensor, group: Any, scatter_dim: int, gather_dim: int) -> torch.Tensor:
    """All-to-all across sequence and head dimensions for the Ulysses reference."""
    cp_size = dist.get_world_size(group)
    if cp_size == 1:
        return x
    chunks = [t.contiguous() for t in torch.chunk(x, cp_size, dim=scatter_dim)]
    in_buf = torch.stack(chunks, dim=0).contiguous()
    out_buf = torch.empty_like(in_buf)
    dist.all_to_all_single(out_buf, in_buf, group=group)
    return torch.cat(list(out_buf.unbind(0)), dim=gather_dim).contiguous()


def _short_conv1d_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D short convolution followed by SiLU."""
    seq_len = x.shape[1]
    channels = x.shape[2]
    y = F.conv1d(x.transpose(1, 2), weight, bias=None, padding=weight.shape[-1] - 1, groups=channels)[..., :seq_len]
    return F.silu(y.float()).to(x.dtype).transpose(1, 2).contiguous()


def _l2_norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Last-dimension L2 normalization in FP32."""
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _chunk_kda_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Self-contained exact PyTorch FP32 reference for KDA recurrence."""
    bsz, seq_len, num_heads, head_dim = q.shape
    state = torch.zeros((bsz, num_heads, head_dim, head_dim), device=q.device, dtype=torch.float32)
    outputs = []
    for t_idx in range(seq_len):
        key = k[:, t_idx].float()
        state = state * gate[:, t_idx].exp().unsqueeze(-1)
        residual = v[:, t_idx].float() - (key.unsqueeze(-1) * state).sum(dim=-2)
        state = state + key.unsqueeze(-1) * (beta[:, t_idx].unsqueeze(-1) * residual).unsqueeze(-2)
        outputs.append(((q[:, t_idx].float().unsqueeze(-1) * state).sum(dim=-2) * scale).to(q.dtype))
    return torch.stack(outputs, dim=1)


def _reference_core_forward(
    module: MegaKda,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    g_out: torch.Tensor,
    *,
    cp_group: Any = None,
) -> torch.Tensor:
    """Run core PyTorch reference forward matching MegaKda."""
    cp_size, cp_rank = module.cp_size, module.cp_rank
    bsz, seq_local, _ = q.shape
    num_heads, head_dim = module.num_heads, module.head_dim
    local_heads = num_heads // cp_size
    d_off = cp_rank * local_heads * head_dim
    d_end = d_off + local_heads * head_dim

    if cp_size > 1:
        q = _ulysses_all_to_all(q, cp_group, scatter_dim=2, gather_dim=1)
        k = _ulysses_all_to_all(k, cp_group, scatter_dim=2, gather_dim=1)
        v = _ulysses_all_to_all(v, cp_group, scatter_dim=2, gather_dim=1)
        raw_g = _ulysses_all_to_all(raw_g, cp_group, scatter_dim=2, gather_dim=1)
        beta = _ulysses_all_to_all(beta, cp_group, scatter_dim=2, gather_dim=1)
        w_cq = module.q_conv1d_weight[d_off:d_end]
        w_ck = module.k_conv1d_weight[d_off:d_end]
        w_cv = module.v_conv1d_weight[d_off:d_end]
        a_log = module.A_log[cp_rank * local_heads : (cp_rank + 1) * local_heads]
        dt_bias = module.dt_bias[d_off:d_end]
    else:
        w_cq, w_ck, w_cv = module.q_conv1d_weight, module.k_conv1d_weight, module.v_conv1d_weight
        a_log, dt_bias = module.A_log, module.dt_bias

    seq_eff = seq_local * cp_size
    q_c = _l2_norm_ref(_short_conv1d_ref(q, w_cq).view(bsz, seq_eff, local_heads, head_dim))
    k_c = _l2_norm_ref(_short_conv1d_ref(k, w_ck).view(bsz, seq_eff, local_heads, head_dim))
    v_c = _short_conv1d_ref(v, w_cv).view(bsz, seq_eff, local_heads, head_dim)
    g_arg = raw_g.float() + dt_bias.float().view(1, 1, -1)
    a_exp = a_log.float().exp().view(1, 1, local_heads, 1)
    if module.gate_lower_bound is not None:
        gate = module.gate_lower_bound * torch.sigmoid(a_exp * g_arg.view(bsz, seq_eff, local_heads, head_dim))
    else:
        gate = -a_exp * F.softplus(g_arg.view(bsz, seq_eff, local_heads, head_dim))
    out = _chunk_kda_reference(q_c, k_c, v_c, gate, beta.float().sigmoid(), module.scale)
    if cp_size > 1:
        out = _ulysses_all_to_all(out, cp_group, scatter_dim=1, gather_dim=2)
    out_f = out.float()
    normed = out_f * torch.rsqrt((out_f * out_f).mean(dim=-1, keepdim=True) + module.rms_norm_eps)
    normed = normed * module.o_norm_weight.float().view(1, 1, 1, head_dim)
    gated = (normed * torch.sigmoid(g_out.view(bsz, seq_local, num_heads, head_dim).float())).to(q.dtype)
    return gated.reshape(bsz, seq_local, num_heads * head_dim)


def _measure_ms(fn: Any, warmup: int, iters: int, sync_dist: bool) -> float:
    """Measure average NPU execution latency in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    if sync_dist:
        dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    if sync_dist:
        dist.barrier()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _err_str(actual: torch.Tensor, expected: torch.Tensor) -> str:
    """Format max absolute error and relative L2 error."""
    diff = (actual.float() - expected.float()).abs()
    rel_l2 = diff.norm().item() / max(expected.float().norm().item(), 1e-12)
    return f"max_abs={diff.max().item():.5f}, rel_l2={rel_l2:.6f}"


def main() -> None:
    """Run MegaKda core forward precision and throughput evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-full", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    parser.add_argument("--cp-modes", type=str, default="ulysses,allgather,prefix_sum")
    parser.add_argument("--skip-ref", action="store_true")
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
    ).eval()

    proj_dim = args.num_heads * args.head_dim
    seq_local = args.seq_full // world_size
    s0, s1 = rank * seq_local, (rank + 1) * seq_local
    kw = {"device": device, "dtype": torch.bfloat16}
    q_local = (torch.randn(1, args.seq_full, proj_dim, **kw) * 0.5)[:, s0:s1].contiguous()
    k_local = (torch.randn(1, args.seq_full, proj_dim, **kw) * 0.5)[:, s0:s1].contiguous()
    v_local = (torch.randn(1, args.seq_full, proj_dim, **kw) * 0.5)[:, s0:s1].contiguous()
    g_local = (torch.randn(1, args.seq_full, proj_dim, **kw) * 0.5)[:, s0:s1].contiguous()
    b_local = (torch.randn(1, args.seq_full, args.num_heads, **kw) * 0.5)[:, s0:s1].contiguous()
    go_local = (torch.randn(1, args.seq_full, proj_dim, **kw) * 0.5)[:, s0:s1].contiguous()
    modes = ["ulysses"] if world_size == 1 else [m.strip() for m in args.cp_modes.split(",") if m.strip()]

    with torch.no_grad():
        out_ref = (
            None if args.skip_ref
            else _reference_core_forward(
                module, q_local, k_local, v_local, g_local, b_local, go_local, cp_group=cp_group
            )
        )
        for mode in modes:
            out_mega = module(q_local, k_local, v_local, g_local, b_local, go_local, cp_mode=mode)
            torch.npu.synchronize()
            if world_size > 1:
                dist.barrier()
            latency_ms = _measure_ms(
                lambda m=mode: module(q_local, k_local, v_local, g_local, b_local, go_local, cp_mode=m),
                args.warmup, args.iters, sync_dist=(world_size > 1),
            )
            if rank == 0:
                msg = f"  [MegaKda ({mode:10s})] {latency_ms:7.3f} ms"
                if out_ref is not None:
                    msg += f"  (vs ref: {_err_str(out_mega, out_ref)})"
                print(msg, flush=True)

    module.release_resources()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

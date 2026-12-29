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
"""Bitwise oracle for the CP16 P0 experiments (with matching K3.1 inputs)."""

from collections.abc import Sequence

import argparse
import hashlib
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu
import cases as tc
from latency import K31DeltaAttnLayer
from hyper_multicore.modules.mega_kda import module

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("on", "off"))
parser.add_argument(
    "--repeat-backward", type=int, default=1,
    help="Total passes per case, including the first. Check A_log and dt_bias gradients bitwise.",
)
parser.add_argument("--dv-balance", action="store_true", help="Exercise small-head V slices and full-width fallback.")
args = parser.parse_args()
if args.repeat_backward < 1:
    parser.error("--repeat-backward must be positive")
mode = args.mode
assert os.environ["HYPER_MEGA_KDA_PREFIX_REPLAY"] == str(int(mode == "on"))
rank = int(os.environ["RANK"])
dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
H, D, S, CP = 32, 128, 1024, 16
result = Path("verify") / f"{mode}-{rank}.json"
env = {
    k: os.environ.get(k)
    for k in (
        "HYPER_MEGA_KDA_PREFIX_REPLAY",
        "HYPER_MEGA_KDA_ALIGN_VARLEN",
        "CLOSE_MATMUL_K_SHIFT",
        "HCCL_DETERMINISTIC",
    )
}
result.parent.mkdir(exist_ok=True)
saved = []
rows = []


def sha(t: torch.Tensor) -> str:
    """Hash tensor bytes after checking floating-point values for finiteness."""
    v = t.detach().cpu().contiguous()
    if v.is_floating_point():
        assert torch.isfinite(v).all()
    return hashlib.sha256(v.view(torch.uint8).numpy().tobytes()).hexdigest()


def capture(*tensors: torch.Tensor, **kwargs: object) -> torch.Tensor:
    """Record initialized regions of the training cache after the native launch."""
    res = native_forward(*tensors, **kwargs)
    if kwargs["cp_size"] == 16 and kwargs["save_for_bwd"]:
        assert kwargs["cp_mode"] == 2 and not kwargs["has_varlen"]
        # Only hash initialized regions, skip padding and halo metadata.
        hc = H * S // 64
        sizes = [2 * H * S * D] * 3 + [4 * H * S] * 2 + [4 * H * S * D] + [4 * hc * 64 * 64] * 2 + [4 * hc * D]
        start = sum((size + 511) // 512 * 512 for size in sizes)
        length = 4 * hc * D * D + 4 * H * S * D + 2 * H * S * D + 4 * H * S
        cache = tensors[-2]
        assert cache.dtype == torch.uint8 and cache.numel() >= start + length
        parts = {}
        for field, n in [
            ("hChunks", 4 * hc * D * D),
            ("vNew", 4 * H * S * D),
            ("oAttn", 2 * H * S * D),
            ("oRstd", 4 * H * S),
        ]:
            parts[field] = sha(cache[start : start + n])
            start += n
        saved.append(parts)
    return res


def gather(x: torch.Tensor) -> torch.Tensor:
    """Reconstruct the sequence from consecutive CP partitions."""
    dst = [torch.empty_like(x) for _ in range(CP)]
    dist.all_gather(dst, x.contiguous())
    return torch.cat(dst, dim=1)


def check_repeated_backward(
    model: module.MegaKda, inputs: Sequence[torch.Tensor], dy: torch.Tensor,
    first_grad: Sequence[torch.Tensor], batch: int, case: str,
) -> None:
    """Rebuild each autograd graph and compare per-rank parameter gradients before any reduction."""
    names = ("A_log", "dt_bias")
    params = tuple(model.parameters())
    indices = {id(p): i for i, p in enumerate(params, start=len(inputs))}
    targets = {name: indices[id(getattr(model, name))] for name in names}
    expected = {name: sha(first_grad[i]) for name, i in targets.items()}
    for step in range(2, args.repeat_backward + 1):
        out = model(*inputs)
        current = torch.autograd.grad(out, (*inputs, *params), grad_outputs=dy)
        for name, i in targets.items():
            if sha(current[i]) != expected[name]:
                raise AssertionError(f"rank={rank} batch={batch} case={case} pass={step} changed {name} gradient")


def check_packing(heads: int) -> None:
    """Exercise 8:1 packing and document boundaries inside a chunk on CP16."""
    size = 1152
    model = tc.make_model(heads, dev, mode="prefix_sum", size=CP, rank=rank)
    one = tc.make_model(heads, dev).eval()
    cases = (("8to1", True, (0, 16384, 18432)),
             ("mixed", True, (0, 13, 4097, 13007, 18432)),
             ("raw", False, (0, 13, 4097, 13007, 18432)))
    results = []
    try:
        values = tc.inputs_for((size,), heads, dev, 1701 + rank)
        with torch.no_grad():
            for core in (model, one):
                core.dt_bias[:D].copy_((math.log(0.005 / 0.995) / core.A_log.exp().repeat_interleave(D))[:D])
            values[3][:, :D].zero_()
            whole = tuple(gather(t.unsqueeze(0))[0] for t in values)
        xs = tuple(t.requires_grad_() for t in values)
        for name, align, cu in cases:
            with patch.dict(os.environ, HYPER_MEGA_KDA_ALIGN_VARLEN=str(int(align))):
                y = model(*xs, cu_seqlens=cu)
                grad = torch.autograd.grad(y, (*xs, *model.parameters()), torch.ones_like(y))
                assert len(grad) == 12
                with torch.no_grad():
                    ng = model(*xs, cu_seqlens=cu)
                    assert sha(y) == sha(ng), (heads, name, rank)
                    # Raw mixed chunks do not use the decoder's per-document chunk grid.
                    if mode == "on" and align:
                        lengths = tuple(b - a for a, b in zip(cu, cu[1:]))
                        ref = tc.decode_reference(one, whole, lengths, 1)
                        assert sha(y) == sha(ref[rank * size:(rank + 1) * size]), (heads, name, rank)
                results.append({"name": name, "train": sha(y), "grad": [sha(g) for g in grad]})
        (result.parent / f"packing-{mode}-{heads}-{rank}.json").write_text(json.dumps(results))
    finally:
        model.release_resources()
        one.release_resources()
    dist.barrier()


def _bind_parameters(layer: K31DeltaAttnLayer, model: module.MegaKda, one: module.MegaKda) -> None:
    """Share the same parameter objects between serial and distributed execution."""
    for m in (model, one):
        m.rms_norm_eps = 1e-5
        for key in (
            "q_conv1d_weight",
            "k_conv1d_weight",
            "v_conv1d_weight",
            "A_log",
            "dt_bias",
            "o_norm_weight",
        ):
            setattr(m, key, getattr(layer, key))


def check(b: int, case: str) -> None:
    """Compare a projected batch against serial execution and replay."""
    layer = K31DeltaAttnLayer(4096, H).init_weights(1234, dev)
    model = tc.make_model(H, dev, mode="prefix_sum", size=CP, rank=rank, lower_bound=-5.0)
    one = tc.make_model(H, dev, lower_bound=-5.0).eval()
    try:
        assert model.cp_mode == "prefix_sum"
        with torch.no_grad():
            target = math.log(0.005 / 0.995) / layer.A_log.exp().repeat_interleave(D)
            cols = {
                "one": slice(0, D), "last": slice(-D, None), "all": slice(None),
                "normal": slice(0, 0), "seven": slice(0, 7 * D),
            }[case]
            layer.f_b_proj.weight[cols].zero_()
            layer.dt_bias[cols].copy_(target[cols])
            _bind_parameters(layer, model, one)

            gen = torch.Generator().manual_seed(1235 + rank)
            x = (torch.randn((b, S, 4096), generator=gen) * 0.5).to(dev, dtype=torch.bfloat16)
            dy = (torch.randn((b, S, H * D), generator=gen) * 0.5).to(dev, dtype=torch.bfloat16)
            xx = [
                layer.q_proj(x),
                layer.k_proj(x),
                layer.v_proj(x),
                layer.f_b_proj(layer.f_a_proj(x)),
                layer.b_proj(x),
                layer.g_proj(x),
            ]
            whole = [gather(t) for t in xx]
        inputs = [a.detach().requires_grad_() for a in xx]
        saved.clear()
        with patch.object(module, "mega_kda_op", capture):
            y = model.train()(*inputs)
        assert len(saved) == b
        grad = torch.autograd.grad(y, (*inputs, *model.parameters()), grad_outputs=dy)
        assert len(grad) == 12
        if args.repeat_backward > 1:
            check_repeated_backward(model, inputs, dy, grad, b, case)
        cut = slice(S * rank, S * (rank + 1))
        with torch.no_grad():
            ng = model.eval()(*xx)
            serial = one(*whole)[:, cut, :].contiguous()
            oracle = serial
            refkind = "CP1_full"
            if case == "one":
                # Use the real CP1 chunk-replay operator on the complete document.
                dec = tc.decode_reference(one, tuple(q if b > 1 else q[0] for q in whole), (CP * S,), b)
                oracle = dec.reshape(b, S * CP, -1)[:, cut, :].contiguous()
                refkind = "CP1_decode"
        counts = {
            k: int((t.cpu().contiguous().view(torch.int16) != oracle.cpu().view(torch.int16)).sum())
            for k, t in [("training", y), ("no_grad", ng), ("serial", serial)]
        }
        row = {
            "b": b,
            "case": case,
            "refkind": refkind,
            "counts": counts,
            "inputs": [sha(z) for z in xx],
            "train": sha(y),
            "inference": sha(ng),
            "reference": sha(oracle),
            "cache": list(saved),
            "grad": [sha(g) for g in grad],
        }
        if args.dv_balance:
            row.update(heads=H, local_length=S)
        if args.repeat_backward > 1:
            row["backward_passes"] = args.repeat_backward
        rows.append(row)
        report = {"mode": mode, "rank": rank, "env": env, "rows": rows}
        result.write_text(json.dumps(report, indent=1))
        if rank == 0:
            print("checked", b, case, counts, flush=True)
    finally:
        model.release_resources()
        one.release_resources()
    dist.barrier()


torch.set_num_threads(2)
torch_npu.npu.set_device(dev)
dist.init_process_group("hccl", timeout=timedelta(seconds=180))
assert dist.get_world_size() == CP
native_forward = module.mega_kda_op
scenarios = [(1, "one"), (2, "one"), (1, "last"), (1, "normal"), (1, "all")]
configs = [(H, S, batch, name) for batch, name in scenarios]
if args.dv_balance:
    configs += [(heads, 1024, batch, name) for heads in (8, 16) for batch, name in scenarios]
    configs += [(16, 1024, 1, "seven"), (8, 4096, 1, "one"), (16, 4096, 1, "one")]
try:
    for H, S, batch_size, scenario in configs:
        check(batch_size, scenario)
    if args.dv_balance:
        for head_count in (8, 16):
            check_packing(head_count)
finally:
    dist.destroy_process_group()
assert len(rows) == len(configs)
assert all(x["train"] == x["inference"] and x["counts"]["serial"] == 0 for x in rows)
if mode == "on":
    assert all(not any(x["counts"].values()) for x in rows)

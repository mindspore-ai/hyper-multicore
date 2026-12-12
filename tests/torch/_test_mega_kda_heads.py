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
"""Compare MegaKda forward and backward against an independent causal oracle across head counts."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # pylint: disable=unused-import

from hyper_multicore import shmem
from hyper_multicore.modules.mega_kda import MegaKda


def _convolve(z: torch.Tensor, weight: torch.Tensor, heads: int, projection: int) -> torch.Tensor:
    """Apply FP32 causal conv1d + SiLU matching the fused kernel precision."""
    out = F.conv1d(z.float().transpose(1, 2), weight.float(), padding=3, groups=projection)[..., :128]
    return F.silu(out).transpose(1, 2).contiguous().view(1, 128, heads, 128)


def _normalize(z: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Apply FP32 L2 normalization along the last dimension."""
    zf = z.float()
    return (zf * torch.rsqrt((zf * zf).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)


def _reference_forward(
    module: MegaKda,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    g_in: torch.Tensor,
    beta_in: torch.Tensor,
    g_out: torch.Tensor,
    heads: int,
    projection: int,
    device: torch.device,
) -> torch.Tensor:
    """Independent causal token-by-token KDA core forward oracle."""
    dtype = q_in.dtype
    q = _normalize(_convolve(q_in, module.q_conv1d_weight, heads, projection), dtype)
    k = _normalize(_convolve(k_in, module.k_conv1d_weight, heads, projection), dtype)
    v = _convolve(v_in, module.v_conv1d_weight, heads, projection).to(dtype)
    raw_g = g_in.view(1, 128, heads, 128).float()
    gate_arg = module.A_log.exp().view(1, 1, heads, 1) * (raw_g + module.dt_bias.view(1, 1, heads, 128))
    gate = -5.0 * torch.sigmoid(gate_arg)
    beta = beta_in.float().sigmoid()
    state = torch.zeros((1, heads, 128, 128), device=device, dtype=torch.float32)
    outputs = []
    for index in range(128):
        key = k[:, index].float()
        state = state * gate[:, index].exp().unsqueeze(-1)
        residual = v[:, index].float() - (key.unsqueeze(-1) * state).sum(dim=-2)
        state = state + key.unsqueeze(-1) * (beta[:, index].unsqueeze(-1) * residual).unsqueeze(-2)
        outputs.append(((q[:, index].float().unsqueeze(-1) * state).sum(dim=-2) * module.scale).to(dtype))
    out = torch.stack(outputs, dim=1).float()
    out = out * torch.rsqrt(out.square().mean(dim=-1, keepdim=True) + module.rms_norm_eps)
    out = out * module.o_norm_weight.float()
    output_gate = g_out.view(1, 128, heads, 128).float().sigmoid()
    return (out * output_gate).to(dtype).reshape(1, 128, projection)


def _collect_gradients(
    module: MegaKda,
    forward_fn: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    dy: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run forward + backward and collect CPU copies of output, input grads, and parameter grads."""
    module.zero_grad(set_to_none=True)
    leaves = tuple(t.detach().requires_grad_(True) for t in inputs)
    out = forward_fn(*leaves)
    out.backward(dy)
    result = {"out": out.detach().cpu()}
    for name, leaf in zip(("dq", "dk", "dv", "dg", "dbeta", "dg_out"), leaves):
        assert leaf.grad is not None, name
        result[name] = leaf.grad.detach().cpu()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        result[name] = parameter.grad.detach().cpu()
    return result


def _write_optional_report(heads: int, projection: int, metrics: dict[str, dict[str, float | bool]]) -> None:
    """Persist per-head-count JSON metrics when MEGAKDA_HEAD_REPORT_DIR is configured."""
    report_dir = os.environ.get("MEGAKDA_HEAD_REPORT_DIR")
    if not report_dir:
        return
    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "PASS" if all(m["passed"] for m in metrics.values()) else "FAIL",
        "heads": heads,
        "proj_dim": projection,
        "metrics": metrics,
    }
    (destination / f"heads-{heads}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_head_counts() -> None:
    """Verify forward and backward gradients match reference for the configured head count."""
    heads = int(os.environ["MEGAKDA_TEST_HEADS"])
    projection = heads * 128

    torch.npu.set_device(0)
    torch.set_num_threads(4)
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(1234 + heads)
    module = MegaKda(num_heads=heads, head_dim=128, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name == "A_log":
                value = (torch.rand(parameter.shape, generator=generator) * 3 + 1).log()
            elif name == "o_norm_weight":
                value = torch.ones(parameter.shape)
            else:
                value = torch.randn(parameter.shape, generator=generator) * (0.1 if name == "dt_bias" else 0.02)
            parameter.copy_(value.to(device=device, dtype=parameter.dtype))
    inputs = (
        (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
        (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
        (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
        (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
        (torch.randn((1, 128, heads), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
        (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16),
    )
    dy = (torch.randn((1, 128, projection), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16)

    try:
        expected = _collect_gradients(
            module, lambda *vals: _reference_forward(module, *vals, heads, projection, device), inputs, dy
        )
        actual = _collect_gradients(module, module, inputs, dy)
        metrics: dict[str, dict[str, float | bool]] = {}
        for name, exp_tensor in expected.items():
            a, b = actual[name].double(), exp_tensor.double()
            assert a.isfinite().all() and b.isfinite().all(), name
            norm = b.norm().item()
            error = (a - b).norm().item()
            relative = error / norm if norm else (0.0 if error == 0 else float("inf"))
            max_abs = float((a - b).abs().max())
            limit = 0.01 if name == "out" else 0.02
            print(f"{name}: relative_l2={relative:.9g} max_abs={max_abs:.9g}", flush=True)
            metrics[name] = {"relative_l2": relative, "max_abs": max_abs, "limit": limit, "passed": relative <= limit}
    finally:
        module.release_resources()

    _write_optional_report(heads, projection, metrics)
    state = shmem.debug_state()
    assert state["state"] == "Uninitialized" and state["reference_count"] == 0, state
    failures = {name: data for name, data in metrics.items() if not data["passed"]}
    assert not failures, failures

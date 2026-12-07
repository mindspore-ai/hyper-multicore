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
    value: torch.Tensor,
    heads: int,
    projection: int,
    device: torch.device,
) -> torch.Tensor:
    """Independent causal token-by-token KDA forward oracle."""
    q = _normalize(_convolve(module.q_proj(value), module.q_conv1d_weight, heads, projection), value.dtype)
    k = _normalize(_convolve(module.k_proj(value), module.k_conv1d_weight, heads, projection), value.dtype)
    v = _convolve(module.v_proj(value), module.v_conv1d_weight, heads, projection).to(value.dtype)
    raw_g = module.f_b_proj(module.f_a_proj(value)).view(1, 128, heads, 128).float()
    gate_arg = module.A_log.exp().view(1, 1, heads, 1) * (raw_g + module.dt_bias.view(1, 1, heads, 128))
    gate = -5.0 * torch.sigmoid(gate_arg)
    beta = module.b_proj(value).float().sigmoid()
    state = torch.zeros((1, heads, 128, 128), device=device, dtype=torch.float32)
    outputs = []
    for index in range(128):
        key = k[:, index].float()
        state = state * gate[:, index].exp().unsqueeze(-1)
        residual = v[:, index].float() - (key.unsqueeze(-1) * state).sum(dim=-2)
        state = state + key.unsqueeze(-1) * (beta[:, index].unsqueeze(-1) * residual).unsqueeze(-2)
        outputs.append(((q[:, index].float().unsqueeze(-1) * state).sum(dim=-2) * module.scale).to(value.dtype))
    out = torch.stack(outputs, dim=1).float()
    out = out * torch.rsqrt(out.square().mean(dim=-1, keepdim=True) + module.rms_norm_eps)
    out = out * module.o_norm_weight.float()
    assert module.g_a_proj is not None and module.g_b_proj is not None
    output_gate = module.g_b_proj(module.g_a_proj(value)).view(1, 128, heads, 128).float().sigmoid()
    return module.o_proj((out * output_gate).to(value.dtype).reshape(1, 128, projection))


def _collect_gradients(
    module: MegaKda,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dy: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run forward + backward and collect CPU copies of output, input grad, and parameter grads."""
    module.zero_grad(set_to_none=True)
    value = x.detach().requires_grad_(True)
    out = forward_fn(value)
    out.backward(dy)
    assert value.grad is not None
    result = {"out": out.detach().cpu(), "dx": value.grad.detach().cpu()}
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        result[name] = parameter.grad.detach().cpu()
    return result


def _write_optional_report(heads: int, hidden: int, metrics: dict[str, dict[str, float | bool]]) -> None:
    """Persist per-head-count JSON metrics when MEGAKDA_HEAD_REPORT_DIR is configured."""
    report_dir = os.environ.get("MEGAKDA_HEAD_REPORT_DIR")
    if not report_dir:
        return
    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "PASS" if all(m["passed"] for m in metrics.values()) else "FAIL",
        "heads": heads,
        "hidden_size": hidden,
        "metrics": metrics,
    }
    (destination / f"heads-{heads}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_head_counts() -> None:
    """Verify forward and backward gradients match reference for the configured head count."""
    heads = int(os.environ["MEGAKDA_TEST_HEADS"])
    hidden = min(4096, heads * 128)
    projection = heads * 128

    torch.npu.set_device(0)
    torch.set_num_threads(4)
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(1234 + heads)
    module = MegaKda(hidden_size=hidden, num_heads=heads, head_dim=128, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name == "A_log":
                value = (torch.rand(parameter.shape, generator=generator) * 3 + 1).log()
            elif name == "o_norm_weight":
                value = torch.ones(parameter.shape)
            else:
                value = torch.randn(parameter.shape, generator=generator) * (0.1 if name == "dt_bias" else 0.02)
            parameter.copy_(value.to(device=device, dtype=parameter.dtype))
    x = (torch.randn((1, 128, hidden), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16)
    dy = (torch.randn((1, 128, hidden), generator=generator) * 0.5).to(device=device, dtype=torch.bfloat16)

    try:
        expected = _collect_gradients(
            module, lambda val: _reference_forward(module, val, heads, projection, device), x, dy
        )
        actual = _collect_gradients(module, module, x, dy)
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

    _write_optional_report(heads, hidden, metrics)
    state = shmem.debug_state()
    assert state["state"] == "Uninitialized" and state["reference_count"] == 0, state
    failures = {name: data for name, data in metrics.items() if not data["passed"]}
    assert not failures, failures

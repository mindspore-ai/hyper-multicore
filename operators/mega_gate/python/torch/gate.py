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
"""Torch wrappers for the Gate fixed pipelines."""

from __future__ import annotations

from typing import Any
import torch

from hyper_multicore.diagnostics import MegaKernelDiagnostics
from hyper_multicore.runtime import execute_plan, load_native as _load_native


def mega_gate_route(
    logits: torch.Tensor,
    text_bias: torch.Tensor,
    vision_bias: torch.Tensor,
    image_mask: torch.Tensor,
    runtime_config: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    use_vision_bias: bool,
    diagnostics: MegaKernelDiagnostics | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run HyperMegaGateRoute with text-only or per-token vision bias.

    Args:
        logits: Borrowed contiguous FP32 ``[tokens, expert_count]`` tensor.
        text_bias: Borrowed contiguous FP32 ``[expert_count]`` text selection bias.
        vision_bias: Borrowed contiguous FP32 ``[expert_count]`` vision selection bias.
        image_mask: Borrowed contiguous BOOL token mask, or the shared ``[1]`` placeholder.
        runtime_config: Internal UINT8 AIV pipeline descriptors.
        diagnostic_buffer: Internal UINT8 cycle-record buffer or disabled placeholder.
        top_k: Number of selected experts in ``[1, expert_count]``.
        routed_scaling_factor: Finite factor applied to routed weights.
        use_vision_bias: Whether ``image_mask`` selects between text and vision bias.

    Returns:
        FP32 routing weights, route scores, selected scores and normalization
        denominator, plus INT64 expert indices. The final three FP32 tensors
        are internal forward state consumed by MegaGate backward.
        Completion follows current-stream order.
    """
    _load_native()
    def ordinary() -> tuple:
        """Run Route with its ordinary output allocation."""
        return torch.ops.hyper_multicore.mega_gate_route(
            logits, text_bias, vision_bias, image_mask, runtime_config, diagnostic_buffer,
            top_k, routed_scaling_factor, use_vision_bias,
        )

    if diagnostics is None:
        return ordinary()
    outputs = ()

    def bindings() -> tuple:
        """Allocate the five observable Route outputs."""
        nonlocal outputs
        tokens, experts = logits.shape
        outputs = (
            torch.empty((tokens, top_k), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, top_k), dtype=torch.int64, device=logits.device),
            torch.empty((tokens, experts), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, top_k), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, 1), dtype=logits.dtype, device=logits.device),
        )
        return (logits, text_bias, vision_bias, image_mask, runtime_config, diagnostic_buffer, *outputs)

    def submit(runtime: torch.Tensor, _: Any, buffer: torch.Tensor) -> tuple:
        """Write into the outputs bound to this diagnostic call."""
        return torch.ops.hyper_multicore.mega_gate_route_out(
            logits, text_bias, vision_bias, image_mask, runtime, buffer,
            *outputs, top_k, routed_scaling_factor, use_vision_bias,
        )

    return execute_plan(diagnostics, submit, bindings, direction="forward", ordinary=ordinary)


def mega_gate_route_grad(
    logits: torch.Tensor,
    route_scores: torch.Tensor,
    selected_scores: torch.Tensor,
    normalization_denominator: torch.Tensor,
    expert_indices: torch.Tensor,
    grad_routing_weights: torch.Tensor,
    runtime_config: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Differentiate the sqrt-softplus Route with RouteGrad and CANN post kernels.

    All tensors are borrowed, contiguous, and complete in current-stream order.
    """
    _load_native()
    return torch.ops.hyper_multicore.mega_gate_route_grad(
        logits,
        route_scores,
        selected_scores,
        normalization_denominator,
        expert_indices,
        grad_routing_weights,
        runtime_config,
        diagnostic_buffer,
        top_k,
        routed_scaling_factor,
    )

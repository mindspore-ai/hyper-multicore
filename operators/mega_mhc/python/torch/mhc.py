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
"""Torch bindings for the two MHC programs and their pre-Sinkhorn reference."""

from __future__ import annotations

from typing import Any
import torch

from hyper_multicore.runtime import execute_plan, load_native as _load_native
from hyper_multicore.diagnostics import MegaKernelDiagnostics


def _launch_diagnostic_out(
    operator, inputs, outputs, runtime_config_tensor, event_counters, diagnostic_buffer,
    diagnostics, direction, attributes,
):
    """Bind preallocated native out operands before the selected tool prepares."""
    def submit(runtime: torch.Tensor, events: torch.Tensor, buffer: torch.Tensor) -> Any:
        """Submit the operator with this call’s event and diagnostic buffers."""
        return operator(*inputs, runtime, events, buffer, *outputs, *attributes)

    return execute_plan(
        diagnostics, submit, lambda: (*inputs, runtime_config_tensor, event_counters, diagnostic_buffer, *outputs),
        direction=direction, event_counters=event_counters,
    )


# ---------------------------------------------------------------------------


# Python wrappers — thin pass-through to the registered C++ ops
# ---------------------------------------------------------------------------


def cann_mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    num_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call CANN MhcPreSinkhorn while retaining mappings needed by shifting.

    Args:
        x: Token-major residual input.
        phi: Projection weights.
        alpha: MhcPre scaling parameters.
        bias: MhcPre bias parameters.
        hc_eps: Sinkhorn numerical-stability epsilon.
        norm_eps: RMS normalization epsilon.
        num_iters: Sinkhorn iteration count.
    """
    _load_native()
    if x.ndim != 3:
        raise ValueError(f"x must be token-major [M, 4, H], got {tuple(x.shape)}.")
    token_count, hc_mult, hidden_size = x.shape
    hc_mix = hc_mult * hc_mult + 2 * hc_mult
    x_bsnd = x.unsqueeze(0)
    hin = torch.empty((1, token_count, hidden_size), dtype=x.dtype, device=x.device)
    h_post = torch.empty((1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    h_res = torch.empty((1, token_count, hc_mult * hc_mult), dtype=torch.float32, device=x.device)
    h_pre = torch.empty((1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    hc_before_norm = torch.empty((1, token_count, hc_mix), dtype=torch.float32, device=x.device)
    inv_rms = torch.empty((1, token_count, 1), dtype=torch.float32, device=x.device)
    sum_out = torch.empty((2 * num_iters, 1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    norm_out = torch.empty(
        (2 * num_iters, 1, token_count, hc_mult, hc_mult),
        dtype=torch.float32,
        device=x.device,
    )
    torch.ops.hyper_multicore.cann_mhc_pre_sinkhorn(
        x_bsnd,
        phi,
        alpha,
        bias,
        hin,
        h_post,
        h_res,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        hc_eps,
        norm_eps,
        num_iters,
    )
    return (
        hin.squeeze(0),
        h_post.squeeze(0),
        h_res.squeeze(0).reshape(token_count, hc_mult, hc_mult),
        h_pre.squeeze(0),
    )


def cann_mhc_pre_sinkhorn_with_cache(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    num_iters: int = 20,
) -> tuple[torch.Tensor, ...]:
    """Call CANN MhcPreSinkhorn and expose all native backward caches.

    Args:
        x: Token-major residual input.
        phi: Projection weights.
        alpha: MhcPre scaling parameters.
        bias: MhcPre bias parameters.
        hc_eps: Sinkhorn numerical-stability epsilon.
        norm_eps: RMS normalization epsilon.
        num_iters: Sinkhorn iteration count.
    """
    _load_native()
    if x.ndim != 3:
        raise ValueError(f"x must be token-major [M, 4, H], got {tuple(x.shape)}.")
    token_count, hc_mult, hidden_size = x.shape
    hc_mix = hc_mult * hc_mult + 2 * hc_mult
    x_bsnd = x.unsqueeze(0)
    hin = torch.empty((1, token_count, hidden_size), dtype=x.dtype, device=x.device)
    h_post = torch.empty((1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    h_res = torch.empty((1, token_count, hc_mult * hc_mult), dtype=torch.float32, device=x.device)
    h_pre = torch.empty((1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    hc_before_norm = torch.empty((1, token_count, hc_mix), dtype=torch.float32, device=x.device)
    inv_rms = torch.empty((1, token_count, 1), dtype=torch.float32, device=x.device)
    sum_out = torch.empty((2 * num_iters, 1, token_count, hc_mult), dtype=torch.float32, device=x.device)
    norm_out = torch.empty(
        (2 * num_iters, 1, token_count, hc_mult, hc_mult), dtype=torch.float32, device=x.device
    )
    torch.ops.hyper_multicore.cann_mhc_pre_sinkhorn(
        x_bsnd,
        phi,
        alpha,
        bias,
        hin,
        h_post,
        h_res,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        hc_eps,
        norm_eps,
        num_iters,
    )
    return hin, h_post, h_res, h_pre, hc_before_norm, inv_rms, sum_out, norm_out


def _allocate_hyper_mega_mhc_forward_cache(
    residual: torch.Tensor,
    num_iters: int,
) -> tuple[torch.Tensor, ...]:
    """Allocate the existing six native backward intermediates in ACLNN order."""
    batch_size, sequence_length, hc_mult, hidden_size = residual.shape
    hc_mix = hc_mult * hc_mult + 2 * hc_mult
    sinkhorn_steps = 2 * num_iters
    return (
        torch.empty(
            (batch_size, sequence_length, hc_mix),
            dtype=torch.float32,
            device=residual.device,
        ),
        torch.empty(
            (batch_size, sequence_length, 1),
            dtype=torch.float32,
            device=residual.device,
        ),
        torch.empty(
            (sinkhorn_steps, batch_size, sequence_length, hc_mult),
            dtype=torch.float32,
            device=residual.device,
        ),
        torch.empty(
            (sinkhorn_steps, batch_size, sequence_length, hc_mult, hc_mult),
            dtype=torch.float32,
            device=residual.device,
        ),
        torch.empty(
            (batch_size, sequence_length, hidden_size),
            dtype=residual.dtype,
            device=residual.device,
        ),
        torch.empty(
            (batch_size, sequence_length, 1),
            dtype=torch.float32,
            device=residual.device,
        ),
    )


def hyper_mega_mhc(
    previous_output: torch.Tensor,
    residual: torch.Tensor,
    previous_pre_mix: torch.Tensor,
    previous_post_mix: torch.Tensor,
    previous_residual_mix: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    *,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    num_iters: int = 20,
    need_backward: bool,
    diagnostics: MegaKernelDiagnostics | None = None,
) -> tuple[torch.Tensor, ...]:
    """Allocate outputs and launch the single-kernel shifted mHC implementation.

    Args:
        previous_output: Previous block output used by MhcPost.
        residual: Previous block residual state.
        previous_pre_mix: Previous block pre-mix coefficients.
        previous_post_mix: Previous block post-mix coefficients.
        previous_residual_mix: Previous block residual-mix coefficients.
        phi: Projection weights.
        alpha: MhcPre scaling parameters.
        bias: MhcPre bias parameters.
        norm_weight: Shifted RMSNorm weight.
        runtime_config: Serialized multicore schedule.
        all_event_counters: Device event-counter storage.
        diagnostic_buffer: Shared Device diagnostics storage or a disabled placeholder.
        hc_eps: Sinkhorn numerical-stability epsilon.
        norm_eps: RMS normalization epsilon.
        num_iters: Sinkhorn iteration count.
        need_backward: Whether MhcPre should populate backward caches.
        diagnostics: Standard execution plan for automatic task capture.

    Returns:
        Five public forward outputs followed by the six tensors consumed by
        ``HyperMegaMhcGrad``.
    """
    _load_native()
    if residual.ndim != 4:
        raise ValueError(f"residual must be BSND [B, S, 4, H], got {tuple(residual.shape)}.")
    batch_size, sequence_length, hc_mult, hidden_size = residual.shape
    new_residual = torch.empty_like(residual)
    next_pre_mix = torch.empty(
        (batch_size, sequence_length, hc_mult),
        dtype=torch.float32,
        device=residual.device,
    )
    next_post_mix = torch.empty_like(next_pre_mix)
    next_residual_mix = torch.empty(
        (batch_size, sequence_length, hc_mult * hc_mult),
        dtype=torch.float32,
        device=residual.device,
    )
    block_input = torch.empty(
        (batch_size, sequence_length, hidden_size),
        dtype=residual.dtype,
        device=residual.device,
    )
    cache_outputs = _allocate_hyper_mega_mhc_forward_cache(residual, num_iters)
    if diagnostics is not None:
        diagnostic_outputs = _launch_diagnostic_out(
            torch.ops.hyper_multicore.mega_mhc,
            (previous_output, residual, previous_pre_mix, previous_post_mix, previous_residual_mix,
             phi, alpha, bias, norm_weight),
            (new_residual, next_pre_mix, next_post_mix, next_residual_mix, block_input, *cache_outputs),
            runtime_config, all_event_counters, diagnostic_buffer, diagnostics, "forward",
            (hc_eps, norm_eps, num_iters, need_backward),
        )
        return (*diagnostic_outputs[:3],
                diagnostic_outputs[3].reshape(batch_size, sequence_length, hc_mult, hc_mult),
                *diagnostic_outputs[4:])
    torch.ops.hyper_multicore.mega_mhc(
        previous_output, residual,
        previous_pre_mix, previous_post_mix,
        previous_residual_mix, phi,
        alpha, bias,
        norm_weight, runtime_config,
        all_event_counters, diagnostic_buffer,
        new_residual, next_pre_mix,
        next_post_mix, next_residual_mix,
        block_input, *cache_outputs,
        hc_eps, norm_eps,
        num_iters, need_backward,
    )
    return (
        new_residual,
        next_pre_mix,
        next_post_mix,
        next_residual_mix.reshape(batch_size, sequence_length, hc_mult, hc_mult),
        block_input,
        *cache_outputs,
    )


def _allocate_hyper_mega_mhc_grad_outputs(
    previous_residual: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    previous_output: torch.Tensor,
    previous_pre: torch.Tensor,
    previous_post: torch.Tensor,
    previous_residual_mix: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Allocate output gradients required by the native backward ABI."""
    return (
        torch.empty_like(previous_residual),
        torch.empty_like(phi),
        torch.empty_like(alpha),
        torch.empty_like(bias),
        torch.empty_like(previous_output),
        torch.empty_like(previous_pre),
        torch.empty_like(previous_post),
        torch.empty_like(previous_residual_mix),
        torch.empty(norm_weight.shape, dtype=torch.float32, device=norm_weight.device),
    )


def hyper_mega_mhc_grad(
    grad_hin_placeholder: torch.Tensor,
    grad_h_post: torch.Tensor,
    grad_h_res: torch.Tensor,
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    previous_pre: torch.Tensor,
    hc_before_norm: torch.Tensor,
    inv_rms: torch.Tensor,
    sum_out: torch.Tensor,
    norm_out: torch.Tensor,
    grad_current_pre: torch.Tensor,
    mixed_input: torch.Tensor,
    rms_rstd: torch.Tensor,
    norm_weight: torch.Tensor,
    direct_grad_x: torch.Tensor,
    previous_residual: torch.Tensor,
    previous_output: torch.Tensor,
    previous_post: torch.Tensor,
    previous_residual_mix: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    *,
    hc_eps: float = 1e-6,
    diagnostics: MegaKernelDiagnostics | None = None,
) -> tuple[torch.Tensor, ...]:
    """Allocate gradients and launch the single-kernel shifted mHC backward.

    Args:
        grad_hin_placeholder: Placeholder gradient matching native ABI order.
        grad_h_post: Gradient of current post-mix coefficients.
        grad_h_res: Gradient of current residual-mix coefficients.
        x: Forward MhcPre input.
        phi: Projection weights.
        alpha: MhcPre scaling parameters.
        bias: MhcPre bias parameters.
        previous_pre: Previous pre-mix coefficients.
        hc_before_norm: Cached pre-normalization coefficients.
        inv_rms: Cached coefficient inverse RMS.
        sum_out: Cached Sinkhorn reductions.
        norm_out: Cached Sinkhorn normalization values.
        grad_current_pre: Gradient of current pre-mix coefficients.
        mixed_input: Cached shifted input mix.
        rms_rstd: Cached shifted RMSNorm reciprocal standard deviation.
        norm_weight: Shifted RMSNorm weight.
        direct_grad_x: Direct gradient of the current residual state.
        previous_residual: Previous residual state.
        previous_output: Previous block output.
        previous_post: Previous post-mix coefficients.
        previous_residual_mix: Previous residual-mix coefficients.
        runtime_config: Serialized multicore schedule.
        all_event_counters: Device event-counter storage.
        diagnostic_buffer: Shared Device diagnostics storage or a disabled placeholder.
        hc_eps: Sinkhorn numerical-stability epsilon.
        diagnostics: Standard execution plan for automatic task capture.
    """
    _load_native()
    grad_outputs = _allocate_hyper_mega_mhc_grad_outputs(
        previous_residual,
        phi,
        alpha,
        bias,
        previous_output,
        previous_pre,
        previous_post,
        previous_residual_mix,
        norm_weight,
    )
    if diagnostics is not None:
        return _launch_diagnostic_out(
            torch.ops.hyper_multicore.mega_mhc_grad,
            (grad_hin_placeholder, grad_h_post, grad_h_res, x, phi, alpha, bias, previous_pre,
             hc_before_norm, inv_rms, sum_out, norm_out, grad_current_pre, mixed_input, rms_rstd,
             norm_weight, direct_grad_x, previous_residual, previous_output, previous_post, previous_residual_mix),
            grad_outputs, runtime_config, all_event_counters, diagnostic_buffer, diagnostics, "backward", (hc_eps,),
        )
    return torch.ops.hyper_multicore.mega_mhc_grad(
        grad_hin_placeholder, grad_h_post,
        grad_h_res, x,
        phi, alpha,
        bias, previous_pre,
        hc_before_norm, inv_rms,
        sum_out, norm_out,
        grad_current_pre, mixed_input,
        rms_rstd, norm_weight,
        direct_grad_x, previous_residual,
        previous_output, previous_post,
        previous_residual_mix, runtime_config,
        all_event_counters, diagnostic_buffer,
        *grad_outputs, hc_eps,
    )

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
"""
hyper_multicore.torch.ops
=============================================
Out-of-tree PyTorch bindings for MegaMoE, MegaGate, MegaKDA and MegaMHC operators.

Registers into the ``hyper_multicore`` PyTorch namespace — does NOT modify
op-plugin or any PyTorch source. The operators are accessible via:

    torch.ops.hyper_multicore.mega_moe(...)
    torch.ops.hyper_multicore.mega_moe_grad(...)

Or via the Python wrappers in this module:

    from hyper_multicore.torch.ops import mega_moe, mega_moe_grad

Forward and backward ACLNN symbols are packaged in one component-owned
``hyper_multicore_nn`` vendor. Source the packaged ``set_env.bash``
before starting the application or framework Python process so CANN can discover that vendor.
"""
from __future__ import annotations

__all__ = [
    "mega_kda", "mega_kda_grad", "mega_kda_decode",
    "cann_mhc_pre_sinkhorn",
    "cann_mhc_pre_sinkhorn_with_cache",
    "hyper_mega_mhc",
    "hyper_mega_mhc_grad",
    "mega_moe",
    "mega_moe_grad",
    "moe_token_permute_grad",
    "mx_top8_rows",
    "moe_token_permute_out",
    "zero_empty_expert_gradients",
]

import torch

from hyper_multicore.tasks.mega_kda_plan import launch_buffers, replay_enabled, reserved_buffers
from hyper_multicore._loader import (
    NativeComponentUnavailableError,
    load_torch_npu,
    get_multicore_paths,
    preload_vendor_library,
    native_loading, native_context, native_ready,
)
from hyper_multicore.diagnostics import MegaKernelDiagnostics


def _launch_diagnostic_out(
    operator, inputs, outputs, runtime_config_tensor, event_counters, diagnostic_buffer,
    diagnostics, direction, attributes,
):
    """Bind preallocated native out operands before the selected tool prepares."""
    parameters = (*inputs, runtime_config_tensor, event_counters, diagnostic_buffer, *outputs)
    with diagnostics.launch(parameters, direction=direction, event_counters=event_counters) as call:
        return operator(*inputs, call.runtime_config_tensor, call.event_counters, call.diagnostic_buffer,
                        *outputs, *attributes)


def _load_native() -> None:
    """Register the ABI-specific native adapter once on first operation."""
    if native_ready("torch"):
        return
    load_torch_npu()
    vendor_root, adapter_path = get_multicore_paths()
    with native_loading("torch") as needed:
        if not needed:
            return
        preload_vendor_library(vendor_root)
        try:
            torch.ops.load_library(str(adapter_path))
            if torch.ops.hyper_multicore.mega_moe_transport_version() != 2:
                raise RuntimeError("adapter transport ABI mismatch; rebuild the Torch adapter")
            # Torch exposes operator alias metadata through this private schema attribute.
            schema = torch.ops.hyper_multicore.mega_moe_grad.default._schema  # pylint: disable=protected-access
            dispatch_alias = schema.arguments[0].alias_info.before_set
            input_grad_alias = schema.arguments[12].alias_info.before_set
            if not dispatch_alias or dispatch_alias != input_grad_alias:
                raise RuntimeError("adapter does not declare backward dispatch storage reuse; "
                                   "rebuild the Torch adapter")
        except (AttributeError, OSError, RuntimeError) as error:
            raise NativeComponentUnavailableError(
                "[HP-NATIVE-FRAMEWORK-ADAPTER-LOAD-FAILED] component=multicore framework=torch "
                f"library={adapter_path} error={error}; {native_context()}. "
                "Check the Python/Torch/torch_npu/CANN version combination and rebuild the Torch adapter."
            ) from error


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
        diagnostics: Active generic launch boundary, omitted on the ordinary path.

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
        diagnostics: Active generic launch boundary, omitted on the ordinary path.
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


def moe_token_permute_out(
    tokens: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
    mapping: torch.Tensor,
) -> None:
    """Permute all routed rows directly into caller-owned contiguous storage.

    Args:
        tokens: Contiguous token states shaped ``[tokens, hidden]``.
        indices: Contiguous INT32/INT64 expert IDs shaped ``[tokens, top_k]``.
        output: Output shaped ``[tokens * top_k, hidden]``, matching token dtype.
        mapping: Independent INT32 inverse mapping shaped ``[tokens * top_k]``.
    """
    _load_native()
    torch.ops.hyper_multicore.moe_token_permute_out(tokens, indices, output, mapping)


def mx_top8_ordered_sum(rows: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    """Accumulate eight BF16 contributions in router order in FP32 on Ascend 950."""
    _load_native()
    return torch.ops.hyper_multicore.mx_top8_ordered_sum(rows, mapping)


def mx_top8_rows(rows: torch.Tensor, mapping: torch.Tensor, *, expand: bool) -> torch.Tensor:
    """Use the bijective INT32 Top8 route on A5 to expand packets or expand/sum BF16 rows."""
    _load_native()
    return torch.ops.hyper_multicore.mx_top8_rows(rows, mapping, expand)


def moe_token_permute_from_mapping_out(
    tokens: torch.Tensor,
    mapping: torch.Tensor,
    probabilities: torch.Tensor,
    output: torch.Tensor,
    output_probabilities: torch.Tensor,
) -> None:
    """Expand rows and FP32 probabilities using an existing lossless Top-K map.

    ``mapping[token * top_k + slot]`` is the unique destination row returned
    by the original permutation. Inputs and independently owned outputs must
    be contiguous; outputs have ``tokens * top_k`` rows. No sorting, host
    readback or floating-point arithmetic is needed.
    """
    _load_native()
    torch.ops.hyper_multicore.moe_token_permute_from_mapping_out(
        tokens, mapping, probabilities, output, output_probabilities)


def mega_moe_unpermute_grad_out(
    permuted_tokens: torch.Tensor,
    grad_output: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    grad_permuted: torch.Tensor,
    grad_probs: torch.Tensor,
) -> None:
    """Write routing gradients into owned outputs inside a workspace lease.

    Args:
        permuted_tokens: Independently saved expert-major forward outputs.
        grad_output: Token-major output gradients.
        sorted_indices: Flat INT32 inverse mapping from input permutation.
        probs: Contiguous FP32 top-k probabilities saved by forward.
        grad_permuted: Contiguous symmetric source receiving expert-major dY.
        grad_probs: Independent FP32 output matching the probabilities.
    """
    _load_native()
    torch.ops.hyper_multicore.mega_moe_unpermute_grad_out(
        permuted_tokens, grad_output, sorted_indices, probs, grad_permuted, grad_probs,
    )


def mega_moe(
    dispatch_target: torch.Tensor,
    dispatch_target_off: torch.Tensor,
    dispatch_src: torch.Tensor,
    dispatch_src_off: torch.Tensor,
    dispatch_size: torch.Tensor,
    up_proj_weight: torch.Tensor,
    up_proj_glist: torch.Tensor,
    up_proj_y: torch.Tensor,
    swiglu_out: torch.Tensor,
    down_proj_weight: torch.Tensor,
    down_proj_glist: torch.Tensor,
    down_proj_y: torch.Tensor,
    combine_target: torch.Tensor,
    combine_target_off: torch.Tensor,
    combine_src_off: torch.Tensor,
    combine_size: torch.Tensor,
    gmm_workspace: torch.Tensor,
    up_proj_tiling: torch.Tensor,
    swiglu_tiling: torch.Tensor,
    down_proj_tiling: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    rank_id: int,
    ep: int,
    expert_num: int,
    hidden_size: int,
    seq_size: int,
) -> None:
    """
    MoE-FFN forward operator.

    Args:
        dispatch_target: First operator tensor; the detailed ABI is documented below.

    Writes in-place to: dispatch_target, up_proj_y, swiglu_out, down_proj_y,
                        combine_target.
    All output tensors must be pre-allocated with correct shapes.

    Args:
        dispatch_target: First tensor in the fixed flat forward ABI; the complete parameter groups are documented
            below and retain their registered schema order.

    Parameters
    ----------
    dispatch_target, dispatch_target_off, dispatch_src, dispatch_src_off,
    dispatch_size :
        AllToAll dispatch buffers — dispatch_target written in-place.
    up_proj_weight, up_proj_glist :
        Expert weight and cumulative group sizes for GMM1 (up-projection).
    up_proj_y, swiglu_out :
        GMM1 output and SwiGLU output — written in-place.
    down_proj_weight, down_proj_glist, down_proj_y :
        Expert weight, cumulative group sizes, and output for GMM2 (down-projection).
    combine_target, combine_target_off, combine_src_off, combine_size :
        AllToAll combine buffers — combine_target written in-place.
    gmm_workspace, up_proj_tiling, swiglu_tiling, down_proj_tiling :
        Pre-computed tiling tensors (from gen_runtime_data.py).
    runtime_config :
        Per-rank runtime config tensor (from gen_runtime_data.py).
    all_event_counters :
        Event synchronization counter tensor.
    rank_id, ep, expert_num, hidden_size, seq_size :
        Topology / shape attributes.
    """
    _load_native()
    torch.ops.hyper_multicore.mega_moe(
        dispatch_target,
        dispatch_target_off,
        dispatch_src,
        dispatch_src_off,
        dispatch_size,
        up_proj_weight,
        up_proj_glist,
        up_proj_y,
        swiglu_out,
        down_proj_weight,
        down_proj_glist,
        down_proj_y,
        combine_target,
        combine_target_off,
        combine_src_off,
        combine_size,
        gmm_workspace,
        up_proj_tiling,
        swiglu_tiling,
        down_proj_tiling,
        runtime_config,
        all_event_counters,
        all_event_counters,
        rank_id,
        ep,
        expert_num,
        hidden_size,
        seq_size,
    )


def mega_moe_grad(
    dispatch_target: torch.Tensor,
    dispatch_target_off: torch.Tensor,
    dy: torch.Tensor,
    dispatch_src_off: torch.Tensor,
    dispatch_size: torch.Tensor,
    hidden: torch.Tensor,
    hidden_dw: torch.Tensor,
    w2: torch.Tensor,
    act_grad_y: torch.Tensor,
    gate: torch.Tensor,
    grad_gate: torch.Tensor,
    w1: torch.Tensor,
    gate_dx: torch.Tensor,
    grad_x: torch.Tensor,
    combine_target_off: torch.Tensor,
    combine_src_off: torch.Tensor,
    combine_size: torch.Tensor,
    permute_out: torch.Tensor,
    gate_dw: torch.Tensor,
    group_list: torch.Tensor,
    act_grad_tiling: torch.Tensor,
    gate_grad_tiling: torch.Tensor,
    w1_grad_tiling: torch.Tensor,
    w2_grad_tiling: torch.Tensor,
    swiglu_grad_tiling: torch.Tensor,
    gmm_workspace: torch.Tensor,
    swiglu_grad_workspace: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    rank_id: int,
    ep: int,
    expert_num: int,
    hidden_size: int,
    seq_size: int,
) -> None:
    """Launch the public MoE-FFN backward operator.

    Tensor arguments describe dispatch/combine buffers, saved activations,
    output gradients, weights, tiling data, workspaces, RuntimeConfig and
    event counters. Integer arguments describe the rank-local topology and
    shape. Output and workspace tensors must be pre-allocated; the operator
    writes gradients and communication results in place.

    Args:
        dispatch_target: First tensor in the fixed flat backward ABI; remaining tensor and topology arguments retain
            their registered schema order.
    """
    _load_native()
    torch.ops.hyper_multicore.mega_moe_grad(
        dispatch_target,
        dispatch_target_off,
        dy,
        dispatch_src_off,
        dispatch_size,
        hidden,
        hidden_dw,
        w2,
        act_grad_y,
        gate,
        grad_gate,
        w1,
        gate_dx,
        grad_x,
        combine_target_off,
        combine_src_off,
        combine_size,
        permute_out,
        gate_dw,
        group_list,
        act_grad_tiling,
        gate_grad_tiling,
        w1_grad_tiling,
        w2_grad_tiling,
        swiglu_grad_tiling,
        gmm_workspace,
        swiglu_grad_workspace,
        runtime_config,
        all_event_counters,
        all_event_counters,
        rank_id,
        ep,
        expert_num,
        hidden_size,
        seq_size,
    )


def mega_moe_with_diagnostic_buffer(
    dispatch_target: torch.Tensor,
    dispatch_target_off: torch.Tensor,
    dispatch_src: torch.Tensor,
    dispatch_src_off: torch.Tensor,
    dispatch_size: torch.Tensor,
    up_proj_weight: torch.Tensor,
    up_proj_glist: torch.Tensor,
    up_proj_y: torch.Tensor,
    swiglu_out: torch.Tensor,
    down_proj_weight: torch.Tensor,
    down_proj_glist: torch.Tensor,
    down_proj_y: torch.Tensor,
    combine_target: torch.Tensor,
    combine_target_off: torch.Tensor,
    combine_src_off: torch.Tensor,
    combine_size: torch.Tensor,
    gmm_workspace: torch.Tensor,
    up_proj_tiling: torch.Tensor,
    swiglu_tiling: torch.Tensor,
    down_proj_tiling: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    rank_id: int,
    ep: int,
    expert_num: int,
    hidden_size: int,
    seq_size: int,
) -> None:
    """
    Launch the internal forward ABI with a shared diagnostic-buffer argument.

    Args:
        dispatch_target: First operator tensor; the detailed ABI is documented below.

    Writes in-place to: dispatch_target, up_proj_y, swiglu_out, down_proj_y,
                        combine_target.
    All output tensors must be pre-allocated with correct shapes.

    Args:
        dispatch_target: First tensor in the fixed diagnostic-forward ABI; the complete parameter groups are documented
            below and retain their registered schema order.

    Parameters
    ----------
    dispatch_target, dispatch_target_off, dispatch_src, dispatch_src_off,
    dispatch_size :
        AllToAll dispatch buffers — dispatch_target written in-place.
    up_proj_weight, up_proj_glist :
        Expert weight and cumulative group sizes for GMM1 (up-projection).
    up_proj_y, swiglu_out :
        GMM1 output and SwiGLU output — written in-place.
    down_proj_weight, down_proj_glist, down_proj_y :
        Expert weight, cumulative group sizes, and output for GMM2 (down-projection).
    combine_target, combine_target_off, combine_src_off, combine_size :
        AllToAll combine buffers — combine_target written in-place.
    gmm_workspace, up_proj_tiling, swiglu_tiling, down_proj_tiling :
        Pre-computed tiling tensors (from gen_runtime_data.py).
    runtime_config :
        Per-rank runtime config tensor (from gen_runtime_data.py).
    all_event_counters :
        Event synchronization counter tensor.
    diagnostic_buffer :
        Ordinary NPU memory receiving either profiling records or Task dump
        snapshots, selected by runtime_config. Unused in ordinary execution and Kernel dump.
    rank_id, ep, expert_num, hidden_size, seq_size :
        Topology / shape attributes.
    """
    _load_native()
    torch.ops.hyper_multicore.mega_moe(
        dispatch_target,
        dispatch_target_off,
        dispatch_src,
        dispatch_src_off,
        dispatch_size,
        up_proj_weight,
        up_proj_glist,
        up_proj_y,
        swiglu_out,
        down_proj_weight,
        down_proj_glist,
        down_proj_y,
        combine_target,
        combine_target_off,
        combine_src_off,
        combine_size,
        gmm_workspace,
        up_proj_tiling,
        swiglu_tiling,
        down_proj_tiling,
        runtime_config,
        all_event_counters,
        diagnostic_buffer,
        rank_id,
        ep,
        expert_num,
        hidden_size,
        seq_size,
    )


def mega_moe_grad_with_diagnostic_buffer(
    dispatch_target: torch.Tensor,
    dispatch_target_off: torch.Tensor,
    dy: torch.Tensor,
    dispatch_src_off: torch.Tensor,
    dispatch_size: torch.Tensor,
    hidden: torch.Tensor,
    hidden_dw: torch.Tensor,
    w2: torch.Tensor,
    act_grad_y: torch.Tensor,
    gate: torch.Tensor,
    grad_gate: torch.Tensor,
    w1: torch.Tensor,
    gate_dx: torch.Tensor,
    grad_x: torch.Tensor,
    combine_target_off: torch.Tensor,
    combine_src_off: torch.Tensor,
    combine_size: torch.Tensor,
    permute_out: torch.Tensor,
    gate_dw: torch.Tensor,
    group_list: torch.Tensor,
    act_grad_tiling: torch.Tensor,
    gate_grad_tiling: torch.Tensor,
    w1_grad_tiling: torch.Tensor,
    w2_grad_tiling: torch.Tensor,
    swiglu_grad_tiling: torch.Tensor,
    gmm_workspace: torch.Tensor,
    swiglu_grad_workspace: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    rank_id: int,
    ep: int,
    expert_num: int,
    hidden_size: int,
    seq_size: int,
) -> None:
    """Launch the diagnostic MoE-FFN backward ABI.

    The argument contract matches :func:`mega_moe_grad` with one additional
    ordinary-NPU-memory ``diagnostic_buffer``. Device workers write profiling
    records or Task dump snapshots according to runtime_config; ordinary execution and Kernel dump
    does not access the buffer. All output and workspace tensors remain
    caller-owned and are written in place.

    Args:
        dispatch_target: First tensor in the fixed diagnostic-backward ABI; remaining tensor and topology arguments
            retain their registered schema order.
    """
    _load_native()
    torch.ops.hyper_multicore.mega_moe_grad(
        dispatch_target,
        dispatch_target_off,
        dy,
        dispatch_src_off,
        dispatch_size,
        hidden,
        hidden_dw,
        w2,
        act_grad_y,
        gate,
        grad_gate,
        w1,
        gate_dx,
        grad_x,
        combine_target_off,
        combine_src_off,
        combine_size,
        permute_out,
        gate_dw,
        group_list,
        act_grad_tiling,
        gate_grad_tiling,
        w1_grad_tiling,
        w2_grad_tiling,
        swiglu_grad_tiling,
        gmm_workspace,
        swiglu_grad_workspace,
        runtime_config,
        all_event_counters,
        diagnostic_buffer,
        rank_id,
        ep,
        expert_num,
        hidden_size,
        seq_size,
    )


def moe_token_permute_grad(
    grad_permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    num_tokens: int,
    top_k: int,
) -> torch.Tensor:
    """Reduce dropless permuted gradients without retaining original token values.

    Args:
        grad_permuted_tokens: Expert-major gradients with shape [T * K, H].
        sorted_indices: Int32 inverse mapping returned by token permutation.
        num_tokens: Original token count T.
        top_k: Number of routes K per token.

    Returns:
        Owned [T, H] gradients with the input gradient's dtype and device.
    """
    _load_native()
    return torch.ops.hyper_multicore.moe_token_permute_grad(
        grad_permuted_tokens, sorted_indices, num_tokens, top_k
    )


def _mega_gate_route(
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
    if diagnostics is not None:
        tokens, experts = logits.shape
        outputs = (
            torch.empty((tokens, top_k), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, top_k), dtype=torch.int64, device=logits.device),
            torch.empty((tokens, experts), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, top_k), dtype=logits.dtype, device=logits.device),
            torch.empty((tokens, 1), dtype=logits.dtype, device=logits.device),
        )
        parameters = (logits, text_bias, vision_bias, image_mask, runtime_config, diagnostic_buffer, *outputs)
        with diagnostics.launch(parameters, direction="forward") as call:
            return torch.ops.hyper_multicore.mega_gate_route_out(
                logits, text_bias, vision_bias, image_mask, call.runtime_config_tensor, call.diagnostic_buffer,
                *outputs, top_k, routed_scaling_factor, use_vision_bias,
            )
    return torch.ops.hyper_multicore.mega_gate_route(
        logits,
        text_bias,
        vision_bias,
        image_mask,
        runtime_config,
        diagnostic_buffer,
        top_k,
        routed_scaling_factor,
        use_vision_bias,
    )


def _mega_gate_route_grad(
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


def zero_empty_expert_gradients(
    first: torch.Tensor, second: torch.Tensor, cumulative_groups: torch.Tensor,
) -> None:
    """Clear only cold expert rows before their native gradient producers run.

    The gradients are contiguous BF16/FP32 outputs; their matrix axis order may
    be EIO or EOI. The cumulative INT64 list comes from the validated route.
    No token-count readback, temporary gradient clone or host synchronization is used.
    """
    _load_native()
    torch.ops.hyper_multicore.zero_empty_expert_grad_(first, second, cumulative_groups)


def stage_mx_replica(packet: torch.Tensor, copies: torch.Tensor, weight: int, rank: int,
                     epoch: int = 0, gradients: tuple = (), groups: torch.Tensor | None = None) -> None:
    """Bind stream-current addresses and clear assigned cold expert rows on the device."""
    _load_native()
    torch.ops.hyper_multicore.stage_mx_replica_(packet, copies, weight, rank, epoch, gradients, groups)


def zero_empty_replica_gradients(
    first: torch.Tensor, second: torch.Tensor, groups_with_prefix: torch.Tensor, guest_experts: torch.Tensor,
) -> None:
    """Clear assigned zero-row slots using the last home endpoint and all guest endpoints."""
    _load_native()
    torch.ops.hyper_multicore.zero_empty_expert_grad_(first, second, groups_with_prefix, guest_experts)


def route_offsets(counts: torch.Tensor, rank: int, ub_bytes: int,
                  hidden_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Build row and element descriptors through the normal framework adapter."""
    _load_native()
    return torch.ops.hyper_multicore.route_offsets(counts, rank, ub_bytes, hidden_size)


def prepare_route(payload: torch.Tensor, rank: int, ub_bytes: int,
                  hidden_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare current row/element descriptors and the validated Host summary together."""
    _load_native()
    return torch.ops.hyper_multicore.prepare_route(payload, rank, ub_bytes, hidden_size)


def bounded_route(payload: torch.Tensor, rank: int, ub_bytes: int, hidden_size: int,
                  capacity: int, tokens: int, topk: int, *, scratch_bytes: int = 0) -> list[torch.Tensor]:
    """Bind row/element metadata and append zeroed scratch when requested."""
    _load_native()
    if scratch_bytes:
        return torch.ops.hyper_multicore.bounded_route(
            payload, rank, ub_bytes, hidden_size, capacity, tokens, topk, scratch_bytes)
    return torch.ops.hyper_multicore.bounded_route(payload, rank, ub_bytes, hidden_size, capacity, tokens, topk)


def bounded_indexed_route(payload: torch.Tensor, rank: int, ub_bytes: int, hidden_size: int,
                          capacity: int, tokens: int, topk: int, ids: torch.Tensor, probabilities: torch.Tensor,
                          mapping: torch.Tensor, index_storage: torch.Tensor, workers: int, *,
                          scratch_bytes: int = 0, pull: bool = True, wave_compute_rows: int = 0,
                          source_token_bound: int = 0, expert_order: bool = False) -> list[torch.Tensor]:
    """Append optional expert-ordered indices, then zeroed Wave scratch, to the metadata views."""
    _load_native()
    return torch.ops.hyper_multicore.bounded_route(
        payload, rank, ub_bytes, hidden_size, capacity, tokens, topk, scratch_bytes,
        ids, probabilities, mapping, index_storage, workers, pull, wave_compute_rows, source_token_bound, expert_order)


def mx_route_buffers(
    ids: torch.Tensor, experts: int, peers: int, workers: int, pull_slots: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Allocate indexed route stores and row/element views without launching route kernels."""
    _load_native()
    return torch.ops.hyper_multicore.mx_route_buffers(ids, experts, peers, workers, pull_slots)


def mx_shared_forward_buffers(like: torch.Tensor, shapes: tuple[tuple[int, ...], ...],
                              dtypes: tuple[torch.dtype, ...]) -> list[torch.Tensor]:
    """Allocate shared activations from one invocation's graph layout."""
    _load_native()
    return torch.ops.hyper_multicore.mx_shared_forward_buffers(like, shapes, dtypes)


def mx_push_forward_buffers(hidden: torch.Tensor, rows: int, width: int, experts: int, source_bytes: int,
                            workers: int, scratch_bytes: int, unpermute: bool, *,
                            save_x_columns: bool = False) -> list[torch.Tensor]:
    """Allocate per-invocation indexed Push operands in one native call."""
    _load_native()
    return torch.ops.hyper_multicore.mx_push_forward_buffers(
        hidden, rows, width, experts, source_bytes, workers, scratch_bytes, unpermute, save_x_columns)


def mx_push_backward_buffers(
    dy: torch.Tensor, rows: int, width: int, experts: int, shared_width: int, source_bytes: int,
    workers: int, scratch_bytes: int, *, activation: bool, shared_activation: bool, replay_x: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Allocate routed and shared temporaries without taking ownership of weight gradients."""
    _load_native()
    return torch.ops.hyper_multicore.mx_push_backward_buffers(
        dy, rows, width, experts, shared_width, source_bytes, workers, scratch_bytes,
        activation, shared_activation, replay_x)


def bf16_forward_buffers(like: torch.Tensor, rows: int, intermediate: int,
                         include_dispatch: bool) -> list[torch.Tensor]:
    """Allocate exact per-invocation activations through one native entry."""
    _load_native()
    return torch.ops.hyper_multicore.bf16_forward_buffers(like, rows, intermediate, include_dispatch)


def bf16_backward_buffers(like: torch.Tensor, weight1: torch.Tensor, weight2: torch.Tensor,
                          rows: int, intermediate: int, include_dx: bool, zero_weights: bool,
                          weight_grad_dtype: torch.dtype | None) -> list[torch.Tensor]:
    """Allocate current backward outputs without retaining a receive-capacity pool."""
    _load_native()
    return torch.ops.hyper_multicore.bf16_backward_buffers(
        like, weight1, weight2, rows, intermediate, include_dx, zero_weights, weight_grad_dtype)


def capacity_replica_route(
    payload: torch.Tensor, nodes: torch.Tensor, edges: torch.Tensor, rank: int, ub_bytes: int,
    max_receive_rows: int, max_source_tokens: int, top_k: int, hidden_size: int,
    receive_percent: int, slots: int, prefix: bool, *, moon: bool = False, preserve_token_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render a logical-order placement with bounded, multi-slot K64 repair."""
    _load_native()
    op = (torch.ops.hyper_multicore.moonep_replica_route if moon
          else torch.ops.hyper_multicore.capacity_replica_route_k64)
    return op(
        payload, nodes, edges, rank, ub_bytes, max_receive_rows, max_source_tokens, top_k, hidden_size,
        receive_percent, slots, prefix, preserve_token_order,
    )


def mega_kda(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    g_in: torch.Tensor,
    beta_in: torch.Tensor,
    g_out: torch.Tensor,
    w_conv_q: torch.Tensor,
    w_conv_k: torch.Tensor,
    w_conv_v: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    comm_send_buf: torch.Tensor,
    comm_recv_buf: torch.Tensor,
    runtime_config: torch.Tensor,
    all_event_counters: torch.Tensor,
    diagnostic_buffer: torch.Tensor,
    bwd_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    chunk_size: int,
    cp_size: int,
    cp_rank: int,
    head_groups: int,
    num_segs: int,
    has_lower_bound: bool,
    lower_bound: float,
    norm_eps: float,
    scale: float,
    cp_mode: int = 0,
    save_for_bwd: bool = False,
    varlen_meta: torch.Tensor | None = None,
    has_varlen: bool = False,
) -> torch.Tensor:
    """Run fused HyperMegaKda core forward kernel (CP=1 or CP>1).

    Args:
        q_in, k_in, v_in: Pre-projected Q, K, V activations [S_local, H*d].
        g_in: Pre-projected decay gate logits [S_local, H*d].
        beta_in: Pre-projected beta logits [S_local, H].
        g_out: Pre-projected output gate logits [S_local, H*d].
        w_conv_q, w_conv_k, w_conv_v: Q, K, V short-convolution weights [H*d, 4].
        a_log, dt_bias: FP32 decay log-rate and bias parameters.
        o_norm_weight: Output RMSNorm weight tensor [d].
        comm_send_buf, comm_recv_buf: Device/SHMEM send and receive buffers.
        runtime_config: Packed uint8 runtime configuration buffer.
        all_event_counters, diagnostic_buffer: Synchronization counters and int32 diagnostics.
        bwd_cache: Backward activation cache buffer (mutated when save_for_bwd=True).
        out: Output tensor written in place.
        num_heads, head_dim: Attention head count and per-head dimension (128).
        chunk_size: Recurrence chunk size (64).
        cp_size, cp_rank: Context-parallel group size and rank.
        head_groups, num_segs: Local head groups and sequence segments.
        has_lower_bound, lower_bound: Whether the decay gate bound is active and its value.
        norm_eps, scale: Gated RMSNorm epsilon and attention query scale.
        cp_mode: Encoded CP communication/stateful mode identifier.
        save_for_bwd: Whether to write activation cache for backward.
        varlen_meta: Packed int32 varlen metadata tensor (required when has_varlen=True).
        has_varlen: Whether packed variable-length sequence boundaries are enabled.

    Returns:
        Output tensor written in place.
    """
    _load_native()
    if has_varlen and varlen_meta is None:
        raise ValueError("varlen_meta is required when has_varlen=True")
    if has_varlen and varlen_meta.device.type == "npu":
        varlen_meta.record_stream(torch.npu.current_stream(varlen_meta.device))
    if varlen_meta is None:
        varlen_meta = torch.zeros((16,), dtype=torch.int32, device=q_in.device)
    local_events, _ = reserved_buffers(q_in.device)
    return torch.ops.hyper_multicore.mega_kda(
        q_in, k_in, v_in, g_in, beta_in, g_out,
        w_conv_q, w_conv_k, w_conv_v,
        a_log, dt_bias, o_norm_weight,
        comm_send_buf, comm_recv_buf,
        runtime_config, all_event_counters, diagnostic_buffer, bwd_cache,
        varlen_meta, local_events,
        out,
        num_heads, head_dim, chunk_size, cp_size, cp_rank,
        head_groups, num_segs, has_lower_bound,
        float(lower_bound), float(norm_eps), float(scale), int(cp_mode), bool(save_for_bwd),
        bool(has_varlen), cp_size > 2 and cp_mode == 2 and replay_enabled(),
    )


def mega_kda_grad(
    d_o_normed: torch.Tensor,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    g_in: torch.Tensor,
    beta_in: torch.Tensor,
    g_out: torch.Tensor,
    w_conv_q: torch.Tensor,
    w_conv_k: torch.Tensor,
    w_conv_v: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    bwd_cache: torch.Tensor,
    comm_send_buf: torch.Tensor,
    comm_recv_buf: torch.Tensor,
    all_event_counters: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    chunk_size: int,
    cp_size: int,
    cp_rank: int,
    cp_mode: int,
    has_lower_bound: bool,
    lower_bound: float,
    norm_eps: float,
    scale: float,
    varlen_meta: torch.Tensor | None = None,
    has_varlen: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run whole-layer fused HyperMegaKdaGrad backward kernel (CP=1 or CP>1).

    Args:
        d_o_normed: Upstream gradient with respect to normalized attention output.
        q_in: Pre-projected queries tensor.
        k_in: Pre-projected keys tensor.
        v_in: Pre-projected values tensor.
        g_in: Pre-projected decay gate logits tensor.
        beta_in: Pre-projected beta logits tensor.
        g_out: Pre-projected output gate logits tensor.
        w_conv_q: Query short-convolution weight tensor.
        w_conv_k: Key short-convolution weight tensor.
        w_conv_v: Value short-convolution weight tensor.
        a_log: FP32 decay log-rate parameter tensor.
        dt_bias: FP32 decay bias parameter tensor.
        o_norm_weight: Output RMSNorm weight tensor.
        bwd_cache: Saved forward backward-cache buffer.
        comm_send_buf: Device/SHMEM send communication buffer.
        comm_recv_buf: Device/SHMEM receive communication buffer.
        all_event_counters: Device/SHMEM synchronization counter buffer.
        num_heads: Number of attention heads.
        head_dim: Per-head dimension (128).
        chunk_size: Recurrence chunk size (64).
        cp_size: Context-parallel world size.
        cp_rank: Current rank within the CP group.
        cp_mode: Encoded CP communication mode identifier.
        has_lower_bound: Whether decay gate lower bound is active.
        lower_bound: Decay gate lower bound value.
        norm_eps: Epsilon for gated RMSNorm.
        scale: Attention query scaling factor.
        varlen_meta: Packed int32 varlen metadata tensor (required when has_varlen=True).
        has_varlen: Whether packed variable-length sequence boundaries are enabled.

    Returns:
        Tuple of 10 gradient tensors (d_q, d_k, d_v, d_g, d_beta, d_g_out,
        d_w_conv, d_a_log, d_dt_bias, d_o_norm_weight).
    """
    _load_native()
    if has_varlen and varlen_meta is None:
        raise ValueError("varlen_meta is required when has_varlen=True")
    if has_varlen and varlen_meta.device.type == "npu":
        varlen_meta.record_stream(torch.npu.current_stream(varlen_meta.device))
    if varlen_meta is None:
        varlen_meta = torch.zeros((16,), dtype=torch.int32, device=d_o_normed.device)
    runtime_config, local_events = launch_buffers(q_in.device, "backward", cp_size, cp_rank)
    _, diagnostic = reserved_buffers(q_in.device)
    return torch.ops.hyper_multicore.mega_kda_grad(
        d_o_normed,
        q_in, k_in, v_in, g_in, beta_in, g_out,
        w_conv_q, w_conv_k, w_conv_v,
        a_log, dt_bias, o_norm_weight,
        bwd_cache, comm_send_buf, comm_recv_buf, all_event_counters,
        varlen_meta, runtime_config, diagnostic, local_events,
        num_heads, head_dim, chunk_size, cp_size, cp_rank, cp_mode,
        has_lower_bound, float(lower_bound), float(norm_eps), float(scale), bool(has_varlen),
    )


def mega_kda_decode(
    q_new: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    fb_new: torch.Tensor,
    beta_new: torch.Tensor,
    g_new: torch.Tensor,
    w_conv_q: torch.Tensor,
    w_conv_k: torch.Tensor,
    w_conv_v: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    h_pool: torch.Tensor,
    tail_qkv: torch.Tensor,
    chunk_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    chunk_pos: torch.Tensor,
    token_offsets: torch.Tensor,
    *,
    num_heads: int = 32,
    head_dim: int = 128,
    has_lower_bound: bool = True,
    lower_bound: float = -5.0,
    norm_eps: float = 1e-6,
    scale: float = 0.0883883476,
) -> torch.Tensor:
    """Run batched stateful Chunk-Replay HyperMegaKdaDecode kernel (0-ULP bit-exact with 64-chunk train).

    Args:
        q_new: Packed pre-projected queries [T_total, H*d].
        k_new: Packed pre-projected keys [T_total, H*d].
        v_new: Packed pre-projected values [T_total, H*d].
        fb_new: Packed pre-projected decay logits [T_total, H*d].
        beta_new: Packed pre-projected beta logits [T_total, H].
        g_new: Packed pre-projected output gate logits [T_total, H*d].
        w_conv_q: Query short-convolution weight tensor.
        w_conv_k: Key short-convolution weight tensor.
        w_conv_v: Value short-convolution weight tensor.
        a_log: FP32 decay log-rate parameter tensor.
        dt_bias: FP32 decay bias parameter tensor.
        o_norm_weight: Output RMSNorm weight tensor.
        h_pool: Persistent 64-chunk boundary state pool [max_slots, H, d, d].
        tail_qkv: Persistent conv/post-norm tail pool [max_slots, H, 3, 67, d].
        chunk_cache: Persistent incremental chunk cache [max_slots, H, 57344].
        slot_indices: 1D int32 slot indices [B].
        chunk_pos: 1D int32 intra-chunk positions [B].
        token_offsets: 1D int32 packed token offsets [B+1].
        num_heads: Number of attention heads.
        head_dim: Per-head dimension (128).
        has_lower_bound: Whether decay gate lower bound is active.
        lower_bound: Decay gate lower bound value.
        norm_eps: Epsilon for gated RMSNorm.
        scale: Attention query scaling factor.

    Returns:
        Normalized attention output tensor [T_total, H*d].
    """
    _load_native()
    runtime_config, local_events = launch_buffers(q_new.device, "decode")
    _, diagnostic = reserved_buffers(q_new.device)
    return torch.ops.hyper_multicore.mega_kda_decode(
        q_new, k_new, v_new, fb_new, beta_new, g_new,
        w_conv_q, w_conv_k, w_conv_v,
        a_log, dt_bias, o_norm_weight,
        h_pool, tail_qkv, chunk_cache,
        slot_indices, chunk_pos, token_offsets, runtime_config, diagnostic, local_events,
        int(num_heads), int(head_dim), bool(has_lower_bound),
        float(lower_bound), float(norm_eps), float(scale),
    )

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
"""Torch bindings for expert computation, routing and workspace operations."""

from __future__ import annotations

import torch

from hyper_multicore.runtime import load_native as _load_native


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


def mx_top8_ordered_sum(rows: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    """Accumulate eight BF16 contributions in router order in FP32 on Ascend 950."""
    _load_native()
    return torch.ops.hyper_multicore.mx_top8_ordered_sum(rows, mapping)


def mx_top8_rows(rows: torch.Tensor, mapping: torch.Tensor, *, expand: bool) -> torch.Tensor:
    """Use the bijective INT32 Top8 route on A5 to expand packets or expand/sum BF16 rows."""
    _load_native()
    return torch.ops.hyper_multicore.mx_top8_rows(rows, mapping, expand)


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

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
"""Invocation-owned stores for the forward kernel's bounded indexed prologue."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from hyper_multicore.modules.mega_moe.formats import scaled
from hyper_multicore.torch.ops import mx_route_buffers

from hyper_multicore.modules.mega_moe.route import (
    _INDEXED_SOURCE_MASK, _MXFP8_SOURCE_MASK, _metadata_from_views, PreparedTopKRoute,
)
from hyper_multicore.modules.mega_moe.spec import (
    _device_route_capacity, _route_plan_tokens, is_indexed_bf16, is_indexed_joint,
)
from .launch import abort_fused_route

if TYPE_CHECKING:
    from .backend import Resources


def _prepare_envelope(resources: Resources, tokens: int) -> tuple[int, int]:
    """Reserve identical workspace geometry for success and failure headers."""
    spec = resources.spec
    bound = spec.device_route_token_bound
    reserved = tokens if bound is None else bound
    plan_tokens = _route_plan_tokens(reserved)
    capacity = spec.max_receive_rows if spec.device_replica_planner else _device_route_capacity(spec, reserved)
    resources.prepare_auto_workspace(plan_tokens, capacity)
    return plan_tokens, capacity


def reject_input(resources: Resources, hidden: torch.Tensor, error: Exception) -> None:
    """Publish one failed header only when the common source reservation is known."""
    spec = resources.spec
    tokens = spec.device_route_token_bound
    if tokens is None:
        if not isinstance(hidden, torch.Tensor) or hidden.ndim < 2 or hidden.shape[-1] != spec.hidden_size:
            return
        tokens = hidden.numel() // spec.hidden_size
    with torch.inference_mode(False), torch.no_grad():
        _prepare_envelope(resources, tokens)
        try:
            abort_fused_route(_physical_spec(resources), resources.workspace, resources.heap_manager.device)
        except RuntimeError as device_error:
            # Preserve the caller's input diagnostic even when synchronization traps.
            raise error from device_error


def _physical_spec(resources):
    spec = resources.spec
    if spec.device_replica_planner:
        return resources.route_spec(spec.num_experts + spec.ep_size * resources.placement.replica_slots_per_rank)
    return spec


def _local_receive_rows(spec, capacity: int, bound: int | None) -> int:
    """Limit local temporaries and the planner without shrinking the symmetric workspace."""
    if bound is None:
        return capacity
    if (spec.dispatch_mode != "push" or not spec.device_replica_planner or spec.route_mode != "bounded_device"
            or not 0 < bound <= capacity or not is_indexed_bf16(spec)
            or is_indexed_joint(spec) or spec.compute_split is not None):
        raise ValueError("Invalid single-bank BF16 Indexed Push receive bound")
    return bound


def allocate_route(
    resources: Resources, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, counts: torch.Tensor | None,
    mask: int, prepare_local: Callable[[], Any] | None, *, receive_bound: int | None = None,
) -> PreparedTopKRoute:
    """Bind validated route inputs to the workspace for this generation."""
    spec = resources.spec
    tokens = hidden.shape[0]
    plan_tokens, capacity = _prepare_envelope(resources, tokens)
    flat_ids = ids.contiguous().view(-1)
    physical = _physical_spec(resources)
    pull = spec.dispatch_mode == "pull"
    pull_slots = plan_tokens * spec.top_k if pull else 0
    views, stores = mx_route_buffers(flat_ids, physical.num_experts, spec.ep_size, spec.num_cube_cores - 1, pull_slots)
    layout, records, partials, header, offsets, sizes = stores
    mapping = layout[:flat_ids.numel()] if pull else layout
    if scaled(spec.forward_dispatch_dtype):
        mask |= _MXFP8_SOURCE_MASK
    local_rows = _local_receive_rows(spec, capacity, receive_bound)
    metadata = _metadata_from_views(views, local_rows, tokens, plan_tokens, spec.hidden_size)
    supplied = counts.contiguous() if counts is not None else header[:0]
    operands = (flat_ids, probs.float().contiguous(), supplied, partials, header, offsets, sizes)
    binding = None
    if spec.device_replica_planner:
        binding = resources.placement.bind_fused_route(hidden, metadata, plan_tokens, capacity)
    # The indexed scatter writes this map in original TopK order. MoonEP needs no second sort.
    order = None
    if spec.reduction_cores:
        order = mapping if spec.indexed_moonep else torch.empty_like(mapping)
    return PreparedTopKRoute(
        routed_tokens=hidden if pull else None, unpermute_mapping=mapping,
        tokens_per_expert=header[3:3 + spec.num_experts],
        weight_binding=binding,
        maximum_received_slots=local_rows, metadata=metadata,
        local_preparation=prepare_local() if prepare_local is not None else None,
        indexed_dispatch=True, dispatch_records=None if pull else records,
        indexed_layout_mapping=layout if pull else None,
        reduction_mapping=order,
        caller_stream=torch.npu.current_stream(hidden.device), route_operands=operands,
        route_mask=mask | _INDEXED_SOURCE_MASK,
    )

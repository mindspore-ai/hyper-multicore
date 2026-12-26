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
"""Per-invocation routing and leases shared by all expert precision backends."""
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any
import torch
from hyper_multicore.diagnostics import is_tensor_dump_active
from .heap_manager import _HeapCapacityError
from .hot_replica.checkpoint import agree_replay, route_record
from .route import (
    _CHECKPOINT_MASK, _FRAMEWORK_CALLBACKS_MASK, _INVALID_WEIGHT_MASK, _TENSOR_DUMP_MASK, PreparedTopKRoute,
    _SHARED_TILING_ERROR_MASK, _SharedTilingError, _materialize_route_permutation, prepare_topk_route,
)

if TYPE_CHECKING:
    from .hot_replica.planner.api import BasePlanner
    from .hot_replica.planner.moonep import MoonEPPlanner
    from .resources import _MegaMoeExecutionResources


def _route_participation_mask(
    hidden: torch.Tensor, probs: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor],
    weight_error: bool, tensor_dump: bool, *, tiling_error: bool,
    shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None,
) -> int:
    """Encode autograd, input-error, and dump participation for the route collective."""
    if weight_error:
        mask = _INVALID_WEIGHT_MASK
    elif tiling_error:
        mask = _SHARED_TILING_ERROR_MASK
    else:
        mask = (int(torch.is_grad_enabled()) | (int(hidden.requires_grad) << 1)
                | (int(weights[0].requires_grad) << 2) | (int(weights[1].requires_grad) << 3)
                | (int(probs.requires_grad) << 4))
        if shared_expert_weights is not None:
            w1, w2 = shared_expert_weights
            mask |= int(w1.requires_grad) << 12 | int(w2.requires_grad) << 13
    return mask | _TENSOR_DUMP_MASK if tensor_dump else mask


def _pull_plan_callback(resources, prepare_execution, hidden, probs, weights, weight_error):
    """Capture gradient participation before routing enters its no-grad scope.

    Shared tilings already encode the training mode in their own callback.
    """
    if prepare_execution is not None or resources.spec.forward_dispatch_dtype != "mxfp8":
        return prepare_execution
    retain = not weight_error and torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (hidden, probs, *weights))
    return partial(resources.prepare_forward, retain_backward=retain)


def _add_auto_workspace_options(options, resources, prepare_workspace, prepare_execution, prepare_local):
    """Install the callbacks required by automatic route preparation."""
    options["prepare_workspace"] = prepare_workspace
    if (resources.spec.route_mode == "bounded_device"
            or getattr(resources.spec, "fuse_token_permute", False)):
        options["prepare_execution"] = prepare_execution or resources.prepare_forward
        if resources.spec.compute_split is not None:
            options["size_launch_scratch"] = resources.bounded_wave_scratch_bytes
        if prepare_local is not None:
            options["prepare_local"] = prepare_local


def _route_options(mask, planner, placement):
    options = {"autograd_mask": mask}
    if planner is not None:
        options["select_placement"] = partial(placement.select, planner=planner)
        options["placement_wire_cache"] = placement.wire_cache
    return options


def _checkpoint_placement(resources, mask, hidden, ids, probs, counts, placement, prepare_workspace, tensor_dump):
    """Resolve checkpoint placement once and retain its routing state for replay."""
    restored_route = None
    record, replay = route_record(resources)
    if record is not None or replay:
        mask |= _CHECKPOINT_MASK
    if replay:
        if agree_replay(record, hidden, ids, probs, counts, resources.spec, mask):
            placement.statistics["route_replays"] += 1
            restored_route = _restore_checkpoint_route(record, hidden, ids, resources, prepare_workspace, tensor_dump)
            return record, mask, restored_route
        placement.statistics["route_replay_misses"] += 1
        record = None
    return record, mask, restored_route


def _prepare_auto_capacity(resources, tokens, received, placed, placement):
    try:
        resources.prepare_auto_workspace(tokens, received)
    except _HeapCapacityError:
        if placed:
            placement.statistics["heap_rejections"] += 1
        raise


@contextmanager
def prepare_expert_invocation(
    hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
    counts: torch.Tensor | None, weights: tuple[torch.Tensor, torch.Tensor],
    resources: "_MegaMoeExecutionResources", *, weight_error: bool = False,
    tiling_error: ValueError | None = None, planner: "BasePlanner | MoonEPPlanner | None" = None,
    shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    prepare_execution: Callable | None = None,
    prepare_local: Callable[[], Any] | None = None,
    framework_callbacks: int = 0,
) -> Iterator[PreparedTopKRoute]:
    """Converge preflight errors on the selected route protocol before expert execution.

    Pull source publication and consumption share one lease. Automatic capacity
    changes happen before claiming that lease. No precision implementation may
    repeat route preparation or add a second validation collective.
    """
    placement = getattr(resources, "placement", None)
    tensor_dump = placement is not None and is_tensor_dump_active()
    mask = _route_participation_mask(
        hidden, probs, weights, weight_error, tensor_dump,
        tiling_error=tiling_error is not None, shared_expert_weights=shared_expert_weights,
    )
    mask |= (framework_callbacks << 17) & _FRAMEWORK_CALLBACKS_MASK
    if resources.spec.fuse_route_metadata:
        with torch.inference_mode(False), torch.no_grad():
            route = resources.prepare_fused_route(hidden, ids, probs, counts, mask, prepare_local)
        yield route
        return
    pull = resources.spec.dispatch_mode == "pull"
    leased_workspace = None

    def prepare_workspace(tokens: int, received: int, *, placed: bool = False) -> None:
        """Prepare the capacity before claiming a source publication lease."""
        nonlocal leased_workspace
        _prepare_auto_capacity(resources, tokens, received, placed, placement)
        if pull:
            leased_workspace = resources.workspace

    record = None
    try:
        if placement is not None and getattr(resources.spec, "precision", "bf16") == "mxfp8":
            yield _prepare_mx_route(placement, hidden, ids, probs, counts, mask,
                                    prepare_workspace, planner, tensor_dump)
            return
        if placement is not None:
            record, mask, restored_route = _checkpoint_placement(
                resources, mask, hidden, ids, probs, counts, placement, prepare_workspace, tensor_dump)
            if restored_route is not None:
                yield restored_route
                return

        options = _route_options(mask, planner, placement)
        if resources.spec.auto_tokens:
            if pull:
                prepare_execution = _pull_plan_callback(
                    resources, prepare_execution, hidden, probs, weights, weight_error)
            _add_auto_workspace_options(options, resources, prepare_workspace, prepare_execution, prepare_local)
        elif pull:
            with torch.inference_mode(False):
                resources.workspace.ensure(resources.spec, hidden.dtype, hidden.device)
            resources.workspace.claim()
            leased_workspace = resources.workspace
        route = _prepare_route(hidden, ids, probs, resources, counts, options, tiling_error)
        if tensor_dump:
            _reject_active_replica_dump(route)
        if not pull and not resources.spec.auto_tokens:
            with torch.inference_mode(False):
                resources.ensure_capacity(route.maximum_received_slots)
        yield _record_checkpoint_route(route, record, counts, ids, mask)
    finally:
        if leased_workspace is not None:
            leased_workspace.release()


def _prepare_mx_route(placement, hidden, ids, probs, counts, mask, prepare_workspace, planner, tensor_dump):
    """Prepare a non-fused MX route under the same lease as its execution."""
    with torch.inference_mode(False), torch.no_grad():
        route = placement.prepare_route(hidden, ids, probs, counts, mask, prepare_workspace, planner)
    if tensor_dump:
        _reject_active_replica_dump(route)
    return route


def _prepare_route(hidden, ids, probs, resources, counts, options, tiling_error):
    """Attach the local tiling failure to a group-wide preflight rejection."""
    try:
        # Routing may allocate or replace persistent SHMEM owners.
        with torch.inference_mode(False), torch.no_grad():
            return prepare_topk_route(hidden, ids, probs, resources.spec, counts,
                                       workspace=resources.workspace, **options)
    except _SharedTilingError as error:
        if tiling_error is not None:
            raise _SharedTilingError(f"{error}: {tiling_error}") from tiling_error
        raise


def _reject_active_replica_dump(route: PreparedTopKRoute) -> None:
    """Reject only a final, EP-agreed replica binding, before any kernel launch."""
    if route.weight_binding is not None and route.tensor_dump:
        raise RuntimeError("Active HotReplica does not support Tensor Dump; disable expert placement "
                           "to capture ordinary MegaMoE")


def _restore_checkpoint_route(record, hidden, ids, resources, prepare_workspace, tensor_dump):
    """Reuse agreed descriptors, publishing a fresh permutation if recompute is required."""
    route = replace(record.route, checkpoint_record=record, tensor_dump=tensor_dump)
    _reject_active_replica_dump(route)
    if tensor_dump:
        record.allow_activation = False
    resources.workspace.wait_for_reuse()
    if not record.allow_activation:
        with torch.inference_mode(False), torch.no_grad():
            if resources.spec.dispatch_mode == "pull":
                prepare_workspace(route.metadata.plan_tokens, route.maximum_received_slots)
            binding = route.weight_binding
            virtual_ids = binding.placement.virtual_ids if binding is not None else ids
            rows, mapping = _materialize_route_permutation(hidden, virtual_ids, resources.spec, resources.workspace)
        route = replace(route, routed_tokens=rows, unpermute_mapping=mapping)
    return route


def _record_checkpoint_route(route, record, counts, ids, mask):
    """Keep the route descriptors and placement with the checkpoint invocation."""
    if record is None:
        return route
    record.supplied_counts = counts.detach().clone() if counts is not None else None
    saved_counts = record.supplied_counts if route.tokens_per_expert is counts else route.tokens_per_expert
    record.route = replace(route, routed_tokens=None, unpermute_mapping=None, tokens_per_expert=saved_counts)
    record.ids = ids.detach().clone()
    record.stream = torch.npu.current_stream(ids.device)
    record.autograd_mask = mask
    return replace(route, checkpoint_record=record)

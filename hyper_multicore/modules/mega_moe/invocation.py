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
from functools import partial
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any
import torch
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from .route import (
    _FRAMEWORK_CALLBACKS_MASK, _INVALID_WEIGHT_MASK, _TENSOR_DUMP_MASK, PreparedTopKRoute,
    _SHARED_TILING_ERROR_MASK, _SharedTilingError, prepare_topk_route,
)

if TYPE_CHECKING:
    from .hot_replica.planner.hot_replica import HotReplicaPlanner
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


@contextmanager
def prepare_expert_invocation(
    hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
    counts: torch.Tensor | None, weights: tuple[torch.Tensor, torch.Tensor],
    resources: "_MegaMoeExecutionResources", *, weight_error: bool = False,
    tiling_error: ValueError | None = None, planner: "HotReplicaPlanner | MoonEPPlanner | None" = None,
    joint_owner: Any = None, overlap: Callable[[], None] | None = None, push_out: bool = False,
    shared_expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    prepare_execution: Callable | None = None,
    prepare_local: Callable[[], Any] | None = None,
    framework_callbacks: int = 0, receive_bound: int | None = None,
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
            prepare = resources.prepare_fused_route
            if receive_bound is not None:
                prepare = partial(prepare, receive_bound=receive_bound)
            route = prepare(hidden, ids, probs, counts, mask, prepare_local)
        yield route
        return
    pull = resources.spec.dispatch_mode == "pull"
    leased_workspace = None

    def prepare_workspace(tokens: int, received: int) -> None:
        """Prepare the capacity before claiming a source publication lease."""
        nonlocal leased_workspace
        resources.prepare_auto_workspace(tokens, received)
        if push_out:
            resources.workspace.claim()
        if pull or push_out:
            leased_workspace = resources.workspace

    try:
        if placement is not None:
            prepare = placement.prepare_route
            if receive_bound is not None:
                prepare = partial(prepare, receive_bound=receive_bound)
            if joint_owner is not None:
                prepare = partial(prepare, joint_owner=joint_owner, overlap=overlap, push_out=push_out)
            yield _prepare_device_placement(prepare, hidden, ids, probs, counts, mask,
                                            prepare_workspace, planner, tensor_dump)
            return

        options = {"autograd_mask": mask}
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
        if not pull and not resources.spec.auto_tokens:
            with torch.inference_mode(False):
                resources.ensure_capacity(route.maximum_received_slots)
        yield route
    finally:
        if leased_workspace is not None:
            leased_workspace.release()


def _prepare_device_placement(prepare, hidden, ids, probs, counts, mask, prepare_workspace, planner, tensor_dump):
    """Prepare a standalone device route under the same lease as its execution."""
    with torch.inference_mode(False), torch.no_grad():
        route = prepare(hidden, ids, probs, counts, mask, prepare_workspace, planner)
    if tensor_dump and route.weight_binding is not None:
        raise RuntimeError("Active HotReplica does not support Tensor Dump; disable expert placement "
                           "to capture ordinary MegaMoE")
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

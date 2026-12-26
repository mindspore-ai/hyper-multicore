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
from dataclasses import dataclass, field, replace
from functools import partial
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any
import torch
from hyper_multicore.diagnostics.api import is_tensor_dump_active
from .heap_manager import _HeapCapacityError
from .hot_replica.checkpoint import agree_replay, route_record
from .route import (
    _CHECKPOINT_MASK, _FRAMEWORK_CALLBACKS_MASK, _INDEXED_SOURCE_MASK, _INVALID_WEIGHT_MASK, _MXFP8_SOURCE_MASK,
    _TENSOR_DUMP_MASK, PreparedTopKRoute,
    _SHARED_TILING_ERROR_MASK, _SharedTilingError, _materialize_route_permutation, prepare_topk_route,
    RouteMetadata, _RouteSummary, _compute_route_metadata, _permute_topk_input,
    _summarize_dynamic_rows, _summarize_host_route,
    _bind_metadata_views, _build_device_metadata, _publish_indexed_records,
)
from .spec import _align_capacity, _device_route_capacity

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

@dataclass
class PreparedExpertInvocation:
    """A group-admitted physical Push route and its externally managed weights.

    Counts are source-by-physical-expert INT32, or None for bounded indexed
    MXFP8 Push with device-fused route metadata. Device counts come with
    one host summary per source. IDs are in the original token/choice order.
    The caller must agree on the route, input validity and autograd
    participation across the entire EP group.
    """

    virtual_ids: torch.Tensor
    counts_by_source: torch.Tensor | None
    weight_binding: Any
    # Accelerator-resident counts come with the already transferred validation rows.
    host_summary_rows: list[list[int]] | None = None
    _metadata: RouteMetadata | None = field(init=False, default=None)
    _summary: _RouteSummary | None = field(init=False, default=None)
    _header: tuple | None = field(init=False, default=None)
    _host_table: torch.Tensor | None = field(init=False, default=None)
    forward_preparation: Any = field(init=False, default=None, repr=False)

    def _consume_preparation(self, resources, stream, tokens, capacity):
        """Do not retain scratch on the checkpoint tape or reuse a stale SHMEM view."""
        item, self.forward_preparation = self.forward_preparation, None
        if item is None:
            return None
        owner, receive, producer, source, rows, payload = item
        if (owner is resources and receive is resources.workspace.expert_buffer and producer == stream
                and (source, rows) == (tokens, capacity)):
            return payload
        return None

    @torch.no_grad()
    def prepare(self, hidden: torch.Tensor, resources: "_MegaMoeExecutionResources",
                probabilities: torch.Tensor | None = None) -> PreparedTopKRoute:
        """Compile the admitted discrete route once and permute the current activations."""
        spec = resources.spec
        counts, ids = self.counts_by_source, self.virtual_ids
        expected_device = torch.device("cpu") if self.host_summary_rows is None else hidden.device
        if (counts.device != expected_device or counts.dtype != torch.int32
                or counts.shape != (spec.ep_size, spec.num_experts)
                or ids.device != hidden.device or ids.shape != (hidden.shape[0], spec.top_k)
                or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Prepared MegaMoE route does not match the execution topology")
        if self._summary is None:
            if self.host_summary_rows is None:
                rows = [[0, sum(row) // spec.top_k, 0, *row] for row in counts.tolist()]
                summary = _summarize_host_route(rows, spec)
            else:
                rows = self.host_summary_rows
                # Like the dynamic route summary, an optional eighth field
                # records the minimum load across all physical slots on a rank.
                fields = len(rows[0]) if rows else 0
                if len(rows) != spec.ep_size or fields not in (7, 8) or any(len(row) != fields for row in rows):
                    raise ValueError("Prepared MegaMoE requires uniform seven- or eight-field summaries")
                active = fields == 8 and rows[spec.rank_id][7] > 0
                summary = _summarize_dynamic_rows(rows, spec, all_experts_active=active)
            if rows[spec.rank_id][1] != hidden.shape[0]:
                raise ValueError("Prepared MegaMoE counts disagree with the local token extent")
            self._summary = summary
            self._header = tuple(tuple(row[:3]) for row in rows)
        summary = self._summary
        if spec.fuse_token_permute:
            return self._prepare_indexed(hidden, resources, probabilities, counts, ids, summary)
        resources.prepare_auto_workspace(summary.plan_tokens, summary.maximum)
        if self._metadata is None:
            # The external planner already supplied the physical matrix. The
            # offsets compiler needs no collective header or padded device copy.
            table = counts
            if table.device != hidden.device:
                table = table.pin_memory().to(hidden.device, non_blocking=True)
            metadata = _compute_route_metadata(table[spec.rank_id], table, None, spec, summary.capacity)
            self._metadata = metadata.with_active_experts(
                summary.all_experts_active, hidden.shape[0], summary.plan_tokens,
            )
        routed, inverse = _permute_topk_input(hidden, ids)
        return PreparedTopKRoute(
            routed_tokens=routed, unpermute_mapping=inverse, tokens_per_expert=counts[spec.rank_id],
            metadata=self._metadata, maximum_received_slots=summary.maximum, weight_binding=self.weight_binding,
        )

    def _prepare_indexed(self, hidden, resources, probabilities, counts, ids, summary):
        """Compile indexed Push records from the admitted physical table without a count collective."""
        spec, workspace = resources.spec, resources.workspace
        if probabilities is None:
            raise ValueError("Prepared indexed Push requires routing probabilities")
        if summary.maximum > (2**31 - 1) // spec.hidden_size:
            raise ValueError("Prepared MegaMoE receive offsets exceed INT32")
        bounded = spec.route_mode == "bounded_device"
        if bounded:
            # Every rank has the same admitted source lengths, including uneven CP
            # partitions. A local length alone would give inconsistent scale offsets.
            source_max = max(row[1] for row in self._header)
            bound = spec.device_route_token_bound
            if bound is None:
                bound = source_max
            capacity = _device_route_capacity(spec, bound)
            if source_max > bound or summary.maximum > capacity:
                raise ValueError("Prepared MegaMoE route exceeds the common source or receive bound")
            plan_tokens = max(128, _align_capacity(bound))
            if plan_tokens * max(spec.hidden_size, spec.top_k) > 2**31 - 1:
                raise ValueError("Prepared MegaMoE source bound exceeds INT32 offsets")
        else:
            capacity = max(128, _align_capacity(summary.maximum))
            plan_tokens = summary.plan_tokens
            bound = plan_tokens
        resources.prepare_auto_workspace(plan_tokens, capacity)
        stream = torch.npu.current_stream(hidden.device)
        source_mask = _INDEXED_SOURCE_MASK | _MXFP8_SOURCE_MASK
        if self._host_table is None:
            header = torch.tensor([(0, n, source_mask) for _, n, _ in self._header], dtype=torch.int32)
            # The host planner already owns the physical counts. Transfer one immutable
            # descriptor on both original forward and replay, without a device concat.
            host = torch.cat((header, counts), dim=1) if counts.device.type == "cpu" else header
            self._host_table = host.pin_memory()
        table = self._host_table.to(hidden.device, non_blocking=True)
        if counts.device.type == "cpu":
            counts = table[:, 3:]
        else:
            table = torch.cat((table, counts), dim=1)
        flat_ids = ids.flatten()
        mapping = torch.empty_like(flat_ids, dtype=torch.int32)
        views, scratch, storage, bounds = _build_device_metadata(
            spec, table, hidden, hidden.shape[0], capacity if bounded else max(1, summary.maximum),
            workspace, flat_ids, probabilities, mapping, True, False, False, True,
            stream, 0, spec.compute_split or 0, bound,
        )
        order = views.pop() if spec.reduction_cores else None
        records = _publish_indexed_records(workspace, False, storage, bounds, spec.compute_split or 0,
                                           flat_ids.numel(), stream)
        metadata = _bind_metadata_views(views, capacity, hidden.shape[0], plan_tokens, spec.hidden_size,
                                        summary, (table, scratch), stream)
        return PreparedTopKRoute(
            routed_tokens=None, unpermute_mapping=mapping, tokens_per_expert=counts[spec.rank_id],
            metadata=metadata, reduction_mapping=order, caller_stream=stream,
            maximum_received_slots=summary.maximum, weight_binding=self.weight_binding,
            launch_scratch=scratch, indexed_dispatch=True, dispatch_records=records,
            forward_preparation=self._consume_preparation(resources, stream, plan_tokens, capacity),
        )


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
        try:
            resources.prepare_auto_workspace(tokens, received)
        except _HeapCapacityError:
            if placed:
                placement.statistics["heap_rejections"] += 1
            raise
        if pull:
            leased_workspace = resources.workspace

    record, replay = None, False
    try:
        if placement is not None and getattr(resources.spec, "precision", "bf16") == "mxfp8":
            yield _prepare_mx_route(placement, hidden, ids, probs, counts, mask,
                                    prepare_workspace, planner, tensor_dump)
            return
        if placement is not None:
            record, replay = route_record(resources)
            if record is not None or replay:
                mask |= _CHECKPOINT_MASK
            if replay:
                if agree_replay(record, hidden, ids, probs, counts, resources.spec, mask):
                    placement.statistics["route_replays"] += 1
                    yield _restore_checkpoint_route(record, hidden, ids, resources, prepare_workspace, tensor_dump)
                    return
                placement.statistics["route_replay_misses"] += 1
                record = None

        options = {"autograd_mask": mask}
        if planner is not None:
            options["select_placement"] = partial(placement.select, planner=planner)
            options["placement_wire_cache"] = placement.wire_cache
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

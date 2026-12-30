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
"""Host quota selection for the original BF16 expert_placement interface."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from typing import Any

import numpy as np
import torch

from hyper_multicore import _collective

from ...route import (
    PlacementWire, PlacementWireCache, PreparedTopKRoute, _host_count_metadata, _INVALID_ROUTE_INPUT_MASK,
    _permute_topk_input, _resolve_counts,
    _route_counts_mask, _summarize_host_route, _upload_route_tensor,
)
from ...spec import MegaMoeSpec
from ..checkpoint import agree_replay, is_checkpointing, route_record
from ..device_route import DevicePlacement
from ..placement import _LoweredPlacement, remap_expert_ids, validate_lowered_ids, validate_quotas
from ..planner.api import BasePlanner, PlacementRequest
from ..planner.hot_replica import HotReplicaPlanner
from ..planner.plan import ExpertExecutionPlan
from ..planner.receive import receive_limit
from .resources import DeviceBF16Placement


@dataclass(frozen=True)
class _HostGeometry:
    """Reproduce the last physical partition for diagnostics without pinning any device buffers."""

    plan: ExpertExecutionPlan
    spec: MegaMoeSpec
    width: int

    @property
    def owners(self) -> tuple[tuple[int, ...], ...]:
        """Return the expert assigned to each guest slot, or -1 for padding."""
        home = self.plan.config.home_experts
        return tuple(row[home:home + self.width] for row in self.plan.slot_to_logical)

    @property
    def peak(self) -> int:
        """Largest receiver in this dispatch."""
        return max(self.plan.destination_loads)

    @property
    def owner_rows(self) -> tuple[int, ...]:
        """Rows processed by the local home slots, excluding guests."""
        return self.plan.destination_counts[self.spec.rank_id][:self.plan.config.home_experts]

    def lower(self, hidden: torch.Tensor, ids: torch.Tensor, inverse: torch.Tensor | None) -> "_HostRoute":
        """Reconstruct a physical mapping for callers inspecting the last dispatch."""
        return self.render(ids.device).lower(hidden, ids, inverse)

    def render(self, device: torch.device) -> "_RenderedPlacement":
        """Upload only the used prefix of each rank's physical slots."""
        plan, spec = self.plan, self.spec
        home = plan.config.home_experts
        ranks, rank = spec.ep_size, spec.rank_id
        width = home + self.width
        table = np.asarray(plan.dispatch_counts, dtype=np.int32).reshape(ranks, ranks, -1)
        table = table[:, :, :width].copy().reshape(ranks, -1)
        logical = np.asarray(plan.slot_to_logical, dtype=np.int32)[:, :width].reshape(-1)
        slots = np.argsort(logical, kind="stable").astype(np.int32, copy=False)
        sorted_ids = np.repeat(slots, table[rank, slots])
        owners = logical.reshape(ranks, -1)[:, home:].copy()
        physical, counts, copies = (
            _upload_route_tensor(torch.from_numpy(item), device) for item in (sorted_ids, table, owners)
        )
        loads = plan.destination_loads
        metadata = _host_count_metadata(table, spec, max(1, loads[rank]), device)
        placement = _LoweredPlacement(counts, copies, self.width, max(loads), metadata)
        return _RenderedPlacement(physical, placement, self)


@dataclass(frozen=True)
class _RenderedPlacement:
    """Immutable quota geometry. Source order can change while the counts repeat."""

    sorted_ids: torch.Tensor
    placement: _LoweredPlacement
    geometry: _HostGeometry

    def lower(
        self, hidden: torch.Tensor, ids: torch.Tensor, inverse: torch.Tensor | None = None,
    ) -> "_HostRoute":
        """Remap the current IDs even when all source quotas repeat."""
        virtual_ids = remap_expert_ids(hidden, ids, self.sorted_ids, inverse)
        return _HostRoute(virtual_ids, self.placement, self.geometry)


@dataclass(frozen=True)
class _HostRoute:
    """Only this invocation or its checkpoint replay can use the remapped IDs."""

    virtual_ids: torch.Tensor
    placement: _LoweredPlacement
    geometry: _HostGeometry


@dataclass(frozen=True)
class _HostDiagnostics:
    """Keep the original bounded.geometry inspection path on host-planned calls."""

    geometry: _HostGeometry | None = None


def _builtin_planner(policy):
    """Subclasses and proxies must still participate in the collective validation."""
    return type(policy) is HotReplicaPlanner  # pylint: disable=unidiomatic-typecheck


def _host_counts(ids, counts, spec, mask, policy):
    """Vote on inconsistent external counts without a second collective or an ID readback."""
    if counts is None or not _builtin_planner(policy):
        return counts
    mask = _route_counts_mask(counts, spec, ids.device, mask)
    if mask & _INVALID_ROUTE_INPUT_MASK or ids.shape[0] > spec.max_local_num_tokens:
        return counts
    actual = _resolve_counts(ids.reshape(-1), None, spec)
    return torch.where(actual == counts, actual, -1)


def _agree_placement(group, choose):
    """Converge malformed plans and mismatched dispatches before acquiring the bank."""
    result = signature = failure = None
    try:
        result, signature = choose()
    except Exception as error:  # pylint: disable=broad-exception-caught
        failure = error
    report = None if failure is None else _collective.failure_report(failure)
    reports = _collective.exchange((signature, report), group=group, failure_prefix="HotReplica planner agreement")
    signatures, failures = zip(*reports)
    if any(failures):
        details = _collective.format_collective_failures(failures)
        raise ValueError(f"HotReplica planner rejected input on {details}") from failure
    if any(candidate != signatures[0] for candidate in signatures):
        raise ValueError("HotReplica planner placement differs across EP ranks")
    return result


class HostBF16Placement(DeviceBF16Placement):
    """Reuse the current BF16 bank, transfer workers and gradient protocol for host quotas."""

    bounded = _HostDiagnostics()
    _last_geometry = None

    @cached_property
    def wire_cache(self) -> PlacementWireCache | None:
        """Own one bounded count readback area for this placement."""
        return PlacementWireCache.for_spec(self.route_spec)

    def close(self) -> None:
        """Release the cached geometry with the execution resources."""
        super().close()
        if self.wire_cache is not None:
            self.wire_cache.clear()
        self._last_geometry = None
        self.bounded = _HostDiagnostics()

    @property
    def rank_nodes(self) -> tuple[int, ...]:
        """Return the node assignment used for this host planner."""
        return tuple(self.nodes)

    def _snapshot(self, gathered, stream):
        """Check metadata on every count exchange, including replays and home-only decisions."""
        if self.wire_cache is not None:
            return self.wire_cache.read(gathered, self.route_spec, stream)
        wire = gathered.cpu().numpy()
        summary = _summarize_host_route(wire.tolist(), self.route_spec)
        return PlacementWire(wire, summary, wire[:, 3:].sum(1, dtype=np.int64).tolist(), stream)

    def _request(self, snapshot, mask):
        spec = self.route_spec
        workspace = self.parent.workspace
        checkpointing = is_checkpointing()
        return PlacementRequest(
            snapshot.counts_by_source, snapshot.summary.maximum, sum(snapshot.source_rows), spec.rank_id,
            spec.hidden_size, spec.intermediate_size, spec.num_cube_cores,
            checkpointing or bool(mask & 1 and mask & 30),
            checkpointing=checkpointing, apply_probs_before_fc2=spec.apply_probs_before_fc2,
            ordinary_receive_capacity=(workspace.capacity_floor or None) if spec.dispatch_mode == "push" else None,
            rank_nodes=self.nodes, dispatch_mode=spec.dispatch_mode, transport_engine=spec.transport_engine,
            device_route_receive_factor=None if self.receive_percent is None else self.receive_percent / 100,
        )

    def _render(self, request, plan, device, *, compact):
        """Apply the same hard bound to internal and externally supplied quotas."""
        spec = self.route_spec
        limit = receive_limit(self.receive_percent, request.total_rows, spec.ep_size)
        if plan is None:
            if limit is not None and request.maximum_received > limit:
                raise ValueError(f"No expert placement found within receive limit {limit} rows")
            return None
        if limit is not None and max(plan.destination_loads) > limit:
            raise ValueError(f"Expert placement exceeds receive limit {limit} rows")
        width = plan.compact_borrowed_width if compact else plan.config.replica_slots_per_rank
        return _HostGeometry(plan, spec, width).render(device)

    def _choose(self, request, policy, hidden, ids):
        """Validate custom quotas, lowered IDs and a rank-independent signature on every call."""
        result = policy.plan(request)
        plan = None if result is None else validate_quotas(result, request, slots=self.replica_slots_per_rank)
        rendered = self._render(request, plan, ids.device, compact=False)
        if rendered is None:
            return None, None
        route = rendered.lower(hidden, ids)
        validate_lowered_ids(ids, route.virtual_ids, plan, request.rank)
        return route, (plan.slot_to_logical, sha256(plan.dispatch_counts_bytes).digest())

    def _select(self, request, policy, hidden, ids):
        """Only the exact built-in type uses identical EP inputs and a fixed deterministic search."""
        if not _builtin_planner(policy):
            return _agree_placement(self.route_spec.ep_group, lambda: self._choose(request, policy, hidden, ids))
        stream = torch.npu.current_stream(ids.device) if ids.device.type == "npu" else None
        # Topology and bounds are fixed at bind. The home-only decision is cacheable too.
        key = (request.counts_by_source, request.training, policy, ids.device, stream,
               torch.is_inference_mode_enabled())
        if self._last_geometry is None or self._last_geometry[0] != key:
            plan = policy._execution_plan(request)  # pylint: disable=protected-access
            self._last_geometry = key, self._render(request, plan, ids.device, compact=True)
        rendered = self._last_geometry[1]
        return None if rendered is None else rendered.lower(hidden, ids)

    def _resolve_placement(self, request, policy, inputs, record, replay):
        """Agree before reusing a physical route. No leased permutation or weight is retained."""
        hidden, ids, probs, supplied_counts, mask = inputs
        if replay:
            if agree_replay(record, hidden, ids, probs, supplied_counts, self.route_spec, mask):
                self.statistics["route_replays"] = self.statistics.get("route_replays", 0) + 1
                return record.route[0], record
            self.statistics["route_replay_misses"] = self.statistics.get("route_replay_misses", 0) + 1
            record = None
        selected = self._select(request, policy, hidden, ids)
        self.statistics["invocations"] += 1
        if record is not None:
            self.statistics.setdefault("skipped_recomputes", 0)
            # The tuple distinguishes an ordinary (None) decision from an incomplete invocation.
            record.route = (selected,)
            record.ids = ids.detach().clone()
            record.supplied_counts = None if supplied_counts is None else supplied_counts.detach().clone()
            record.stream = torch.npu.current_stream(ids.device)
            record.autograd_mask = mask
        return selected, record

    def prepare_route(
        self, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
        supplied_counts: torch.Tensor | None, mask: int, prepare_workspace: Callable[[int, int], Any],
        policy: BasePlanner | None = None, *, overlap: Callable[[], None] | None = None, push_out: bool = False,
        joint_owner: DevicePlacement | None = None, receive_bound: int | None = None,
    ) -> PreparedTopKRoute:
        """Read logical counts once on the explicit host path. Device plans never enter this method."""
        if joint_owner is not None or receive_bound is not None:
            raise ValueError("Only device placement supports joint or bounded routing")
        if policy is None or overlap is not None or push_out:
            raise ValueError("Host placement requires its planner and an ordinary expert invocation")
        spec, workspace = self.route_spec, self.parent.workspace
        stream = torch.npu.current_stream(hidden.device)
        record, replay = route_record(self)
        # The host-only vote precedes conditional replay collectives, even on a missing record.
        phase = int(is_checkpointing()) | (int(replay) << 1)
        checked = _host_counts(ids, supplied_counts, spec, mask, policy)
        counts, gathered, _, _ = self._gather_route(
            hidden, ids, ids.reshape(-1), checked, mask | (phase << 23), stream, push_out=True)
        snapshot = self._snapshot(gathered, stream)
        summary = snapshot.summary
        request = self._request(snapshot, mask)
        selected, record = self._resolve_placement(
            request, policy, (hidden, ids, probs, supplied_counts, mask), record, replay)
        cap, binding = summary.maximum, None
        if selected is None:
            metadata = snapshot.ordinary_metadata(spec, hidden)
        else:
            ids, placement = selected.virtual_ids, selected.placement
            cap, metadata = placement.receive_capacity, placement.route_metadata
            self._ensure_pool(hidden, summary.plan_tokens, cap)
            binding = self.bind_device(placement, False, False)
        prepare_workspace(summary.plan_tokens, cap)
        active = selected is None and summary.all_experts_active
        metadata = metadata.with_active_experts(active, hidden.shape[0], summary.plan_tokens)
        if record is not None and record.allow_activation:
            permuted = None, record.activation[4]
        elif spec.dispatch_mode == "pull":
            permuted = self._publish_permutation(hidden, ids, workspace, None, False)
        else:
            permuted = _permute_topk_input(hidden, ids)
        self.bounded = _HostDiagnostics(None if selected is None else selected.geometry)
        return PreparedTopKRoute(*permuted, counts, metadata, maximum_received_slots=cap, weight_binding=binding,
                                 checkpoint_record=record)

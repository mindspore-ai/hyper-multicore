# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Lower logical routing and device placement to one physical exchange for BF16 and MXFP8."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import (
    PreparedTopKRoute, _RouteSummary, _INVALID_ROUTE_INPUT_MASK, _can_fuse_count, _upload_route_tensor,
    _dynamic_route_payload, _dynamic_summary, _indexed_records, _permute_and_count, _permute_dynamic_pull,
    _permute_topk_input, _permute_topk_input_out, _route_counts_mask, _start_dynamic_gather, _unpack_route_offsets,
)
from ..spec import MegaMoeSpec, _route_plan_tokens
from .pool import release_bank
from .placement import _LoweredPlacement
from .planner.hot_replica import HotReplicaPlanner
from .planner.moonep import MoonEPPlanner

_SOURCE_FP8_PACKET_MASK = 1 << 8
_SHARED_GRAD_MASK = 3 << 12
# The count header carries only the physical layout choice. All ranks run
# the same K64 planner, including the capacity repair pass.
HOME_PREFIX = 1 << 12


class DeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(
        self, spec: MegaMoeSpec, rank_nodes: Sequence[int], device: torch.device, *,
        mte_edges: Sequence[Sequence[int]] = (), receive_percent: int = 0, slots: int = 1,
        moon: bool = False, preserve_token_order: bool = False,
    ) -> None:
        """Upload the group's placement constraints once per route configuration."""
        self.preserve_token_order = preserve_token_order
        self.moon = moon
        self.slots = slots
        self.width = spec.local_experts + slots
        self.cap = spec.max_receive_rows
        self.receive_percent = receive_percent
        ub = device_ub_bytes(torch.device(device).index)
        if ub is None:
            raise RuntimeError("Device replica planning requires the NPU UB size")
        nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
        allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
        edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
        self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k

    def prepare(
        self, gathered: torch.Tensor, rank: int, hidden_size: int, prefix: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        return multicore_ops.capacity_replica_route(
            gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size,
            self.receive_percent, self.slots, prefix, moon=self.moon,
            preserve_token_order=self.preserve_token_order,
        )


def _exact_geometry(planner, gathered, spec, bands):
    """Validate the original EP headers in the existing exact-size readback."""
    # The bounded planner traps on inconsistent participation. Exact sizing
    # instead reports the same Python error on every rank before any expert
    # launch. Pass only geometry to the planner and keep the original votes.
    headers = gathered[:, :3].clone()
    gathered[:, 0].zero_()
    gathered[:, 2].fill_(HOME_PREFIX if bands else 0)
    outputs = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
    outputs[0][:, :3].copy_(headers)
    summary = _dynamic_summary(outputs[0], spec)
    if bands and summary.plan_tokens > spec.dispatch_split:
        # The first summary has already validated all votes.
        bands = False
        gathered[:, 2].zero_()
        outputs = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
        summary = _dynamic_summary(outputs[0], spec)
    return outputs, bands, summary


def _planning_limits(spec: MegaMoeSpec, width: int) -> MegaMoeSpec:
    """For exact routes only the wire has a ceiling. Do not reserve a workspace of this size."""
    if spec.route_mode != "exact":
        return spec
    maximum = 2**31 - 1
    width = max(width, spec.top_k * spec.ep_size)
    return replace(spec, max_local_num_tokens=maximum // width,
                   max_receive_rows=maximum // spec.hidden_size)


class DevicePlacement(ABC):
    """Prepare one immutable physical mapping per invocation, including empty plans."""

    def __init__(
        self, parent: Any, *, replica_slots_per_rank: int, dedicated_bank: bool, receive_percent: int,
        rank_nodes: Sequence[int], mte_edges: Sequence[Sequence[int]],
    ) -> None:
        """Keep the planner topology and bank ownership for this executor."""
        self.parent = parent
        self.route_spec = _planning_limits(parent.spec, self._packet_width(parent.spec))
        self.pool = None
        self.dedicated_bank = dedicated_bank
        self.replica_slots_per_rank = replica_slots_per_rank
        self.receive_percent = receive_percent
        self.nodes = rank_nodes
        self.mte_edges = mte_edges
        self._device_route = None
        self.statistics = {"invocations": 0, "placements": 0}

    @staticmethod
    @abstractmethod
    def initial_bank_bytes(parent: Any, tensor: torch.Tensor, specification: dict[str, Any]) -> int:
        """Include the mandatory symmetric bank in the first adaptive reservation."""

    @abstractmethod
    def _ensure_pool(self, hidden, plan_tokens, cap):
        """Acquire the storage associated with this route before publishing rows."""

    @abstractmethod
    def bind_device(self, placement: _LoweredPlacement, bands: bool, moon: bool) -> Any:
        """Bind a physical plan to the executor's weight and gradient protocol."""

    def can_close(self) -> bool:
        """Drain graphs before releasing either backend's symmetric bank."""
        return self.pool is None or self.pool.can_close()

    def close(self) -> None:
        """Release this placement's ownership after the last submission."""
        release_bank(self)
        self._device_route = None

    @staticmethod
    def _packet_width(spec):
        """Bound element offsets used by dense rows."""
        return spec.hidden_size

    @staticmethod
    def _packet_mask(spec, mask):
        """BF16 training and inference both send BF16 rows."""
        del spec
        return mask

    @staticmethod
    def _home_prefix(spec):
        """BF16 uses one contiguous message per source and physical expert."""
        del spec
        return False

    @staticmethod
    def _permute_input(hidden, ids, spec, mask):
        """Preserve the logical order shared by both projections."""
        del spec, mask
        return _permute_topk_input(hidden, ids)

    def reject_input(self, error: Exception) -> None:
        """Join peers' count exchange even if local shapes cannot produce counts.

        The first binding vote handles cold errors. Once bound, the rank owning
        a malformed input must still supply a failed header to the same gather.
        No weight publication or workspace lease is needed on this rank.
        """
        spec, device = self.route_spec, self.parent.heap_manager.device
        with torch.inference_mode(False), torch.no_grad():
            try:
                payload = torch.zeros(spec.num_experts + 3, dtype=torch.int32, device=device)
                payload[0] = 1
                gathered, work = _start_dynamic_gather(payload, spec)
                if work is not None:
                    work.wait()
                torch.npu.current_stream(gathered.device).synchronize()
            except RuntimeError as device_error:
                raise error from device_error

    def _count_push(self, hidden, ids, supplied_counts, mask):
        """Use a single permutation and histogram launch when local Push input allows it."""
        spec = self.route_spec
        valid = hidden.shape[0] <= spec.max_local_num_tokens and not mask & _INVALID_ROUTE_INPUT_MASK
        permuted = None
        if (valid and not spec.fuse_token_permute and not mask & _SOURCE_FP8_PACKET_MASK
                and _can_fuse_count(hidden, spec, supplied_counts)):
            permuted, supplied_counts = _permute_and_count(hidden, ids, spec)
        return permuted, supplied_counts

    def _gather_route(self, hidden, ids, flat_ids, supplied_counts, mask, stream, overlap=None, push_out=False):
        """Overlap the logical count exchange with the non-indexed Push permutation."""
        spec, workspace = self.route_spec, self.parent.workspace
        indexed = spec.fuse_token_permute
        if spec.route_mode == "exact":
            mask = _route_counts_mask(supplied_counts, spec, flat_ids.device, mask)
        # The destination cannot be leased until the bank and heap sizes are final.
        permuted = None
        if not push_out:
            permuted, supplied_counts = self._count_push(hidden, ids, supplied_counts, mask)
        counts, payload, invalid = _dynamic_route_payload(
            hidden, flat_ids, spec, supplied_counts, mask, workspace, stream=stream,
        )
        if invalid and spec.route_mode == "exact":
            # Invalid input already carries an all-zero histogram. Advertise
            # zero rows while retaining the error flag for the EP summary.
            payload[1].zero_()
        workspace.wait_for_reuse(stream=stream)
        gathered, work = _start_dynamic_gather(payload, spec)
        try:
            if overlap is not None and not invalid:
                overlap()
            # A logical source needs only local IDs, so its permutation can overlap the gather.
            if not indexed and spec.dispatch_mode == "push" and not invalid and permuted is None and not push_out:
                permuted = self._permute_input(hidden, ids, spec, mask)
        finally:
            if work is not None:
                work.wait()
        return counts, gathered, invalid, permuted

    def _planner(self, policy, device):
        """Upload immutable peer reachability once for the bound planner."""
        if self._device_route is None:
            self._device_route = DeviceReplicaRoute(
                self.route_spec, self.nodes, device, mte_edges=self.mte_edges,
                receive_percent=self.receive_percent, slots=self.replica_slots_per_rank,
                moon=isinstance(policy, MoonEPPlanner),
                preserve_token_order=isinstance(policy, HotReplicaPlanner) and policy.preserve_token_order,
            )
        return self._device_route

    def _plan_geometry(self, planner, gathered, bands, invalid, stream):
        """Resolve physical sizes on the device unless the caller requested exact sizing."""
        spec = self.route_spec
        active = self.parent.route_spec(spec.ep_size * planner.width)
        if spec.route_mode == "exact":
            outputs, bands, sizes = _exact_geometry(planner, gathered, active, bands)
        else:
            outputs = planner.prepare(gathered, spec.rank_id, spec.hidden_size, bands)
            if invalid:
                stream.synchronize()
                raise RuntimeError("Input exceeds device route limits or has invalid MegaMoe route participation")
            tokens = _route_plan_tokens(spec.device_route_token_bound)
            sizes = _RouteSummary(active.receive_capacity, tokens, spec.max_receive_rows)
        return active, outputs, bands, sizes

    def _publish_permutation(self, hidden, ids, workspace, permuted, push_out):
        """Both publication modes need the final leased workspace before expanding rows."""
        if push_out:
            return _permute_topk_input_out(hidden, ids, workspace.routed_buffer[:ids.numel()])
        if self.route_spec.dispatch_mode == "pull":
            return _permute_dynamic_pull(hidden, ids, self.route_spec, workspace)
        return permuted

    def prepare_route(
        self, hidden: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
        supplied_counts: torch.Tensor | None, mask: int, prepare_workspace: Callable[[int, int], Any],
        policy: HotReplicaPlanner | MoonEPPlanner | None = None, *,
        overlap: Callable[[], None] | None = None, push_out: bool = False,
        joint_owner: "DevicePlacement | None" = None,
    ) -> PreparedTopKRoute:
        """Gather logical counts once and materialize only the route selected for this invocation."""
        spec, workspace = self.route_spec, self.parent.workspace
        # MegaMoeExperts validates local input metadata before the binding vote.
        flat_ids = ids.reshape(-1)
        stream = torch.npu.current_stream(hidden.device)
        moon = isinstance(policy, MoonEPPlanner)
        indexed = spec.fuse_token_permute
        bands = not indexed and not moon and self._home_prefix(spec)
        # The common wire uses bits 12/13 for the shared roots. Replica bit 12 already
        # selects the home prefix, so preserve the two independent votes in bits 19/20.
        mask = (mask & ~_SHARED_GRAD_MASK) | ((mask & _SHARED_GRAD_MASK) << 7)
        if not indexed:
            mask = self._packet_mask(spec, mask) | (HOME_PREFIX if bands else 0)
        if joint_owner is not None:
            # ReplicaRouteValidation::frozen_bank keeps the second half at home.
            mask |= 1 << 21
        planner = self._planner(policy, hidden.device)
        tokens = hidden.shape[0]
        counts, gathered, invalid, permuted = self._gather_route(
            hidden, ids, flat_ids, supplied_counts, mask, stream, overlap=overlap, push_out=push_out)
        active_spec, outputs, bands, summary = self._plan_geometry(planner, gathered, bands, invalid, stream)
        plan_tokens, cap, capacity = summary.plan_tokens, summary.maximum, summary.capacity
        virtual_wire, copies, offsets, sizes = outputs
        owner = self if joint_owner is None else joint_owner
        owner._ensure_pool(hidden, plan_tokens, cap)  # pylint: disable=protected-access
        prepare_workspace(plan_tokens, cap)
        pull = spec.dispatch_mode == "pull"
        if not indexed:
            permuted = self._publish_permutation(hidden, ids, workspace, permuted, push_out)
        metadata = _unpack_route_offsets(
            offsets, sizes, active_spec, capacity, guest_bands=bands, home_prefix=bands)
        metadata = metadata.with_active_experts(False, tokens, plan_tokens)
        slots = copies.shape[1]
        placement = _LoweredPlacement(virtual_wire[:, 3:], copies, slots, cap, metadata)
        records = order = layout = None
        if indexed:
            routed = hidden if pull else None
            if pull and spec.forward_dispatch_dtype == "bf16":
                workspace.source_buffer[:tokens].copy_(hidden)
            mapping, records, order, layout = _indexed_records(
                flat_ids, probs, active_spec, planner.native_inputs[2], virtual_wire, workspace, plan_tokens, cap)
        else:
            routed, mapping = permuted
        self.statistics["invocations"] += 1
        start = 3 + spec.rank_id * planner.width
        # Prefix records add a transport band. Logical counts retain one column per expert.
        return PreparedTopKRoute(
            routed, mapping, counts, metadata,
            _band_counts=virtual_wire[:, start:start + planner.width] if bands else None,
            maximum_received_slots=cap, indexed_dispatch=indexed, dispatch_records=records,
            caller_stream=stream if indexed else None, reduction_mapping=order, indexed_layout_mapping=layout,
            weight_binding=owner.bind_device(placement, bands, moon),
        )

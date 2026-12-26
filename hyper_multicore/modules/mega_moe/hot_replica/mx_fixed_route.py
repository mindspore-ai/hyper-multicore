# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan MXFP8 source suffixes without splitting a 64-row reduction group."""

from dataclasses import dataclass

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import _upload_route_tensor
from .planner.hot_replica import replica_slot_budget
from .planner.receive import receive_limit, receive_percent

# The count header carries only the physical layout choice. All ranks run
# the same K64 planner, including the capacity repair pass.
HOME_PREFIX = 1 << 12


def use_home_prefix(spec):
    """Source-local exchange requires full Dispatch messages and a paired FIFO."""
    return (spec.dispatch_mode == "push" and spec.transport_engine == "udma"
            and spec.dispatch_split >= spec.local_num_tokens
            and not spec.ready_depth and spec.local_experts > 1
            and spec.schedule_policy in ("auto", "two_expert_pipeline"))


class MXDeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(self, spec, rank_nodes, device, *, mte_edges=(), receive_percent=0, slots=1,
                 moon=False, preserve_token_order=False):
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

    def prepare(self, gathered, rank, hidden_size, prefix):
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        return multicore_ops.capacity_replica_route(
            gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size,
            self.receive_percent, self.slots, prefix, moon=self.moon,
            preserve_token_order=self.preserve_token_order,
        )


@dataclass(frozen=True)
class DevicePlacement:
    """Source quotas in [destination, home | guest] order and logical guest IDs (-1 if empty)."""

    dispatch_counts: torch.Tensor
    copies_by_rank: torch.Tensor


@dataclass(frozen=True)
class _RouteGeometry:
    ep_size: int
    local_experts: int
    max_receive_rows: int
    max_local_num_tokens: int
    top_k: int


class K64DevicePlanner:
    """Reuse the standalone HotReplica K64 worker without the MegaMoE executor."""

    def __init__(self, peers, experts, top_k, hidden, bound, factor, slots, device, nodes, edges):
        if (any(type(x) is not int or x < 1 for x in (peers, experts, top_k, hidden, bound))
                or not 2 <= peers <= 4095 or experts % peers or top_k > experts
                or bound * max(hidden, top_k * peers) >= 2**31):
            raise ValueError("Invalid K64 placement geometry")
        percent = receive_percent(factor)
        if percent is None:
            raise ValueError("K64 placement requires an explicit receive_factor")
        cap = receive_limit(percent, bound * top_k, 1)
        if cap * hidden >= 2**31:
            raise ValueError("K64 receive offsets exceed INT32")
        nodes = tuple(nodes) or (0,) * peers
        if (len(nodes) != peers or any(type(n) is not int or not 0 <= n < 2**31 for n in nodes)
                or (edges and (len(edges) != peers or any(len(row) != peers for row in edges)
                               or any(v not in (0, 1) for row in edges for v in row)))):
            raise ValueError("Invalid K64 rank topology")
        self.geometry = _RouteGeometry(peers, experts // peers, cap, bound, top_k)
        self.hidden_size = hidden
        self.route = MXDeviceReplicaRoute(
            self.geometry, nodes, device, mte_edges=edges, receive_percent=percent,
            slots=replica_slot_budget(experts // peers, slots), preserve_token_order=True,
        )

    def plan(self, counts_by_source: torch.Tensor, rank: int) -> DevicePlacement:
        """Plan validated counts on the current stream. No host read or communication."""
        packet = self._packet(counts_by_source, rank)
        wire, copies, _, _ = self.route.prepare(packet, rank, self.hidden_size, False)
        return DevicePlacement(wire[:, 3:], copies)

    def _packet(self, counts, rank):
        spec = self.geometry
        if (type(rank) is not int or not 0 <= rank < spec.ep_size or counts.dtype != torch.int32
                or counts.device != self.route.native_inputs[0].device
                or counts.shape != (spec.ep_size, spec.ep_size * spec.local_experts)):
            raise ValueError("K64 requires a valid rank and INT32 [EP, experts] counts on the bound device")
        tokens = counts.sum(1, keepdim=True, dtype=torch.int32) // spec.top_k
        zeros = torch.zeros_like(tokens)
        return torch.cat((zeros, tokens, zeros, counts), dim=1)


@dataclass(frozen=True)
class MoonDevicePlacement(DevicePlacement):
    """The quotas are usable only when the scalar device status is zero."""

    def price_replicas(self, counts, *, home, percent, costs):
        """Prune independent transfers without increasing the predicted critical path.

        Costs are exposed row equivalents per forward read, backward reload
        and reverse gradient send. A rank drains its longest expert after
        processing its total rows. Charge both endpoints for each phase.
        Only isolated donor/receiver pairs can be undone independently:
        returning every source's original row preserves K64 and source order.
        """
        copies = self.copies_by_rank
        peers, slots = copies.shape
        width = home + slots
        original = counts.reshape(peers, peers, home)
        raw = original.sum(0, dtype=torch.int64)
        raw_load = raw.sum(1)
        cap = (raw_load.sum() * percent + 100 * peers - 1) // (100 * peers)
        raw_time = raw_load + raw.amax(1)

        live = copies >= 0
        owners = copies.clamp_min(0).long() // home
        sent = copies.new_zeros(peers)
        sent.scatter_add_(0, owners.flatten(), live.int().flatten())
        received = live.sum(1, dtype=torch.int32)
        degree = sent + received
        # With full-duplex links, sends and receives overlap within each
        # phase. Gradient senders are the original weight receivers.
        forward, reload, gradient = costs
        peak = torch.maximum(sent, received).long()
        table = self.dispatch_counts.reshape(peers, peers, width)
        rows = table.sum(0, dtype=torch.int64)
        compute = rows.sum(1) + rows.amax(1)
        critical = (compute + peak * (forward + reload + gradient)).amax()

        eligible = (degree == 1) & (raw_load <= cap) & (raw_time <= critical)
        donor = owners.flatten()
        remove = live & eligible[:, None] & eligible.index_select(0, donor).view_as(copies)
        restore = copies.new_zeros(peers)
        restore.scatter_add_(0, donor, remove.int().flatten())
        reset = (restore != 0) | remove.any(1)
        # A fully local placement can also retire a whole fan-out, but
        # only when all ranks fit and even the slowest rank wins.
        local = (raw_load.amax() <= cap) & (raw_time.amax() <= critical)
        reset = (reset | local) & (copies[0, 0] != -2)
        local_table = torch.nn.functional.pad(original, (0, slots))
        quotas = torch.where(reset[None, :, None], local_table, table)
        return MoonDevicePlacement(quotas.flatten(1), copies.masked_fill(reset[:, None], -1))

    @property
    def status(self):
        return (self.copies_by_rank[0, 0] == -2).int()

    @property
    def rank_loads(self):
        p = self.copies_by_rank.shape[0]
        return self.dispatch_counts.reshape(p, p, -1).sum((0, 2), dtype=torch.int32)


class ExternalMoonPlanner(K64DevicePlanner):
    """Independent home-first planning with bounded source-order MXFP8 intervals."""

    def __init__(self, peers, experts, top_k, hidden, bound, factor, slots, device, nodes, edges):
        super().__init__(peers, experts, top_k, hidden, bound, factor, slots, device, nodes, edges)
        self.full_access = not edges or all(all(row) for row in edges)

    def requires_status_check(self, local_rows):
        """Can a failed placement occur for any valid counts with this local extent?"""
        spec = self.geometry
        # Each receiving rank borrows from one donor. Rounding its <= home
        # intervals down at both ends adds at most 63 rows per interval.
        # Local rows alone lower-bound the global sum even with uneven inputs.
        return (not self.full_access or self.route.slots < spec.local_experts or
                local_rows * (self.route.receive_percent - 100) < 6300 * spec.local_experts * spec.ep_size)

    def plan(self, counts_by_source, rank):
        """Plan a validated, identical INT32 [EP, experts] histogram on each peer."""
        return self._launch(self._packet(counts_by_source, rank), rank)

    def plan_vote(self, vote, rank):
        """Consume [0, tokens, 0, histogram...] directly from an EP all-gather.

        The caller produces nonnegative histogram bins. A negative token count
        denotes a rejected source. Mask the complete vote on all ranks before
        launching the planner, without a host scalar or a second row reduction.
        """
        spec = self.geometry
        if (type(rank) is not int or not 0 <= rank < spec.ep_size or vote.dtype != torch.int32
                or vote.device != self.route.native_inputs[0].device
                or vote.shape != (spec.ep_size, 3 + spec.ep_size * spec.local_experts)):
            raise ValueError("MoonEP needs INT32 vote headers and source histograms on the bound device")
        tokens = vote[:, 1]
        valid = ((tokens >= 0) & (tokens <= spec.max_local_num_tokens)
                 & (vote[:, 3:].sum(1) == tokens.long() * spec.top_k)).all()
        return self._launch(vote.masked_fill(~valid, 0), rank), valid

    def _launch(self, packet, rank):
        nodes, edges, ub, bound, top_k = self.route.native_inputs
        wire, copies = multicore_ops.moonep_device_plan(
            packet, nodes, edges, rank, ub, self.route.cap, bound, top_k, self.hidden_size,
            self.route.receive_percent, self.route.slots,
        )
        return MoonDevicePlacement(wire[:, 3:], copies)

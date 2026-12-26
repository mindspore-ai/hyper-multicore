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
"""Rank-consistent ranking of capacity-safe MoonEP schedules."""

import torch

from ..mx_fixed_route import MoonDevicePlacement


class ReadinessSchedule:
    """Keep native slot legality and source intervals. Never inspect a device scalar."""

    def __init__(self, base, costs, gradient_overlap):
        self.base = base
        self.geometry = base.geometry
        self.route = base.route
        self.costs = costs
        self.gradient_overlap = gradient_overlap
        self._replay = None
        self.link_candidate = None

    def requires_status_check(self, local_rows):
        return self.base.requires_status_check(local_rows)

    def plan_vote(self, vote, rank):
        placement, valid = self.base.plan_vote(vote, rank)
        counts = vote[:, 3:].masked_fill(~valid, 0)
        return self._rank_vote(counts, placement), valid

    def _rank_vote(self, counts, placement):
        """Amortize the fixed integer DAG on the private weight stream.

        Only the score and choice are captured. No HCCL, votes, peer reads
        or weight pointers enter the graph. Clone outputs for the manifest.
        """
        if counts.device.type != "npu" or torch.npu.is_current_stream_capturing():
            return self.select(counts, placement)
        stream = torch.npu.current_stream(counts.device)
        if self._replay is None or (self._replay[1] is None and self._replay[0] != stream):
            self._replay = (stream, None)
            return self.select(counts, placement)
        owner, state = self._replay
        if owner != stream:
            return self.select(counts, placement)
        args = counts, placement.dispatch_counts, placement.copies_by_rank
        if state is None:
            static = tuple(x.contiguous().clone() for x in args)
            side = torch.npu.Stream(device=counts.device)
            graph = torch.npu.NPUGraph()
            side.wait_stream(stream)
            with torch.npu.stream(side):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    out = self.select(static[0], MoonDevicePlacement(*static[1:]))
                finally:
                    graph.capture_end()
            stream.wait_stream(side)
            self._replay = (stream, (static, graph, out, side))
        else:
            static, graph, out, _ = state
            for dest, src in zip(static, args):
                dest.copy_(src)
        graph.replay()
        return MoonDevicePlacement(out.dispatch_counts.clone(), out.copies_by_rank.clone())

    def plan(self, counts_by_source, rank):
        return self.select(counts_by_source, self.base.plan(counts_by_source, rank))

    def score(self, tables, degrees):
        """Estimate two makespans. Input axes are candidate, source, destination, slot.

        Each directed link drains its slots in order. A slot becomes available
        after its last source, then queues behind earlier GMM work. The reverse
        link must drain the remaining slots after each completion. Use the
        max-plus prefix/suffix form so no host loop or EP barrier is needed.
        One link row and one forward GMM row are normalized to one time unit.
        Backward accounts for dX and dW. These are estimates, not trace times.
        """
        rows = tables.sum(1, dtype=torch.int64)
        prefix = rows.cumsum(-1)
        # Local traffic consumes GMM rows but does not use a remote link.
        peers = tables.shape[1]
        index = torch.arange(peers, device=tables.device)
        remote = tables.masked_fill((index[:, None] == index)[None, :, :, None], 0)
        sent = remote.cumsum(-1, dtype=torch.int64)
        release = sent.amax(1)
        remaining = (sent[..., -1:] - sent + remote).amax(1)
        forward, reload, gradient = self.costs

        def finish(scale, read):
            # Dispatch waits for both producer and consumer weights.
            ready = degrees * read
            arrival = torch.maximum(release + ready[..., None],
                                    (sent + ready[:, :, None, None]).masked_fill(remote == 0, 0).amax(1))
            delay = (arrival - scale * (prefix - rows)).masked_fill(rows == 0, 0)
            done = scale * prefix + delay.cummax(-1).values
            return (done + remaining).amax(-1)

        fwd = finish(1, forward)
        bwd = finish(2, reload)
        exposed = (degrees * gradient - self.gradient_overlap).clamp_min(0)
        return fwd.amax(1) + (bwd + exposed).amax(1)

    def _remap(self, native, copies, sent, received, donor, limit):
        """Match large isolated guests with light receivers within each node.

        A donor with one outgoing edge cannot span multiple guest ranks.
        Only reorder isolated receivers, so the endpoint degrees, inter-node
        traffic and every per-source interval remain unchanged.
        """
        home = self.geometry.local_experts
        peers = copies.shape[0]
        work = native.sum(0, dtype=torch.int64)
        movable = (received == 1) & (sent == 0)
        single = sent.index_select(0, donor).view_as(copies) == 1
        movable &= ((copies < 0) | single).all(1)
        nodes = self.route.native_inputs[0].long()
        # Pairwise comparisons avoid integer ArgSort on AiCPU. Ranks only
        # compete with eligible receivers on their node, with EP order as tie-break.
        rank = torch.arange(peers, device=copies.device)
        group = torch.where(movable, nodes, -1 - rank)
        same = group[:, None] == group[None, :]

        def position(key):
            less = key[None, :] < key[:, None]
            tie = (key[None, :] == key[:, None]) & (rank[None, :] < rank[:, None])
            return (same & (less | tie)).sum(1, dtype=torch.int32)

        dst = position(work[:, :home].sum(1))
        src = position(-work[:, home:].sum(1))
        match = same & (dst[:, None] == src[None, :])
        permutation = torch.where(match, rank[None, :], 0).amax(1)
        shifted = torch.cat((native[:, :, :home], native[:, :, home:].index_select(1, permutation)), 2)
        valid = shifted.sum((0, 2), dtype=torch.int64).amax() <= limit
        return shifted, copies.index_select(0, permutation), valid

    def select(self, counts, placement):
        """Compare native, isolated pair rollback and local candidates as whole EP plans."""
        copies = placement.copies_by_rank
        peers, slots = copies.shape
        home = self.geometry.local_experts
        native = placement.dispatch_counts.reshape(peers, peers, home + slots)
        local = torch.nn.functional.pad(counts.reshape(peers, peers, home), (0, slots))
        loads = counts.reshape(peers, peers, home).sum((0, 2), dtype=torch.int64)
        limit = (loads.sum() * self.route.receive_percent + 100 * peers - 1) // (100 * peers)
        live = copies >= 0
        donor = copies.clamp_min(0).long().flatten() // home
        sent = copies.new_zeros(peers).scatter_add_(0, donor, live.int().flatten())
        received = live.sum(1, dtype=torch.int32)
        degree = torch.maximum(sent, received).long()
        isolated = ((sent + received) == 1) & (loads <= limit)
        drop = live & isolated[:, None] & isolated.index_select(0, donor).view_as(copies)
        restore = copies.new_zeros(peers).scatter_add_(0, donor, drop.int().flatten())
        reset = (restore != 0) | drop.any(1)
        partial = torch.where(reset[None, :, None], local, native)
        tables = [native, partial, local]
        degrees = [degree, degree.masked_fill(reset, 0), torch.zeros_like(degree)]
        if self.base.full_access:
            shifted, moved, feasible = self._remap(native, copies, sent, received, donor, limit)
            tables.append(shifted)
            degrees.append(degree)
        if self.link_candidate is not None:
            # A trusted topology policy may also permute whole guest columns.
            # Include its result in the comparison, never overwrite the winner.
            linked_ids, linked_wire = self.link_candidate(copies, placement.dispatch_counts)
            linked = linked_wire.view_as(native)
            tables.append(linked)
            degrees.append(torch.maximum(sent, (linked_ids >= 0).sum(1)))
        scores = self.score(torch.stack(tables), torch.stack(degrees))
        ok = copies[0, 0] != -2
        best = torch.minimum(scores[0], scores[1])
        use_local = (loads.amax() <= limit) & (scores[2] < best)
        reset = (use_local | (reset & (scores[1] < scores[0]))) & ok
        result = torch.where(reset[None, :, None], local, native)
        slots_out = copies.masked_fill(reset[:, None], -1)
        best = torch.where(use_local, scores[2], best)
        if self.base.full_access:
            move = ok & feasible & (scores[3] < best)
            result = torch.where(move, shifted, result)
            slots_out = torch.where(move, moved, slots_out)
            best = torch.where(move, scores[3], best)
        if self.link_candidate is not None:
            fits = linked.sum((0, 2), dtype=torch.int64).amax() <= limit
            use_link = ok & fits & (scores[-1] <= best)
            result = torch.where(use_link, linked, result)
            slots_out = torch.where(use_link, linked_ids, slots_out)
        return MoonDevicePlacement(result.flatten(1), slots_out)

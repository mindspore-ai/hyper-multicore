# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce peer dispatch and return for an ordered two-rank owner pipeline."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .distributed import MuonShardPlan


@dataclass
class _Ready:
    plan: MuonShardPlan
    inputs: list[torch.Tensor]
    compute: Callable
    apply: Callable


@dataclass
class _Computed:
    plan: MuonShardPlan
    updates: list[torch.Tensor]
    apply: Callable


class _PairedOwnerExchange:
    """Keep the last computed batch until the next dispatch can carry its return."""

    def __init__(self, group, buffer):
        self.group = group
        self.rank = dist.get_rank(group)
        self.peer = 1 - self.rank
        self._buffer = buffer
        self._ready = None
        self._prepared = None
        self._computed = None
        self._work = None

    def submit(self, plan, shards, compute, apply, during_first_gather):
        self._advance(plan, shards, compute, apply, during_first_gather)

    def submit_prepacked(self, plan, prepare, compute, apply, during_first_gather):
        self._advance(plan, None, compute, apply, during_first_gather, prepare=prepare)

    def finish(self):
        if self._ready is not None or self._prepared is not None or self._computed is not None:
            self._advance()
        if self._computed is not None:
            self._advance()

    def precompute_ready(self):
        if self._ready is None:
            return False
        self._prepared = self._compute(self._ready)
        self._ready = None
        return True

    @staticmethod
    def _compute(active):
        updates = active.compute(active.inputs) if active.plan.owned else []
        return _Computed(active.plan, updates, active.apply)

    def join(self):
        if self._work is not None:
            self._work.wait()
            self._work = None

    def _advance(self, plan=None, shards=None, compute=None, apply=None, during_first_gather=None, *, prepare=None):
        previous = self._computed
        inputs, returned, shards = self._exchange(plan, shards, previous, prepare)
        if self._prepared is not None:
            self._computed, self._prepared = self._prepared, None
        elif self._ready is not None:
            self._computed = self._compute(self._ready)
        else:
            self._computed = None
            if plan is not None and during_first_gather is not None:
                during_first_gather()
        self.join()
        if previous is not None:
            previous.apply(self._local_updates(previous, returned))
        self._ready = None if plan is None else _Ready(plan, self._owner_inputs(plan, shards, inputs), compute, apply)

    def _exchange(self, plan, shards, previous, prepare):
        if plan is None and previous is None:
            return None, None, shards
        return_plan = previous.plan if previous is not None else None
        dispatch_send = plan.widths[self.peer] if plan is not None else 0
        dispatch_recv = plan.owner_width if plan is not None else 0
        return_send = return_plan.owner_width if return_plan is not None else 0
        return_recv = return_plan.widths[self.peer] if return_plan is not None else 0

        # HCCL participates with a BF16 placeholder for the rank-local record.
        self_width = 256
        send_splits = [self_width, self_width]
        recv_splits = [self_width, self_width]
        send_splits[self.peer] = dispatch_send + return_send
        recv_splits[self.peer] = dispatch_recv + return_recv
        send = self._buffer("pair_send", sum(send_splits))
        recv = self._buffer("pair_recv", sum(recv_splits))
        send_parts = send.split(send_splits)
        peer_record = send_parts[self.peer]
        send_parts[self.rank].zero_()
        if plan is not None:
            dispatch = peer_record[:dispatch_send]
            if prepare is None:
                self._pack_dispatch(plan, shards, dispatch)
            else:
                shards = self._dispatch_views(plan, dispatch)
                prepare(shards)
        if previous is not None:
            self._pack_return(previous, peer_record[dispatch_send:])
        self._work = dist.all_to_all_single(recv, send, recv_splits, send_splits, group=self.group, async_op=True)
        from_peer = recv.split(recv_splits)[self.peer]
        return from_peer[:dispatch_recv], from_peer[dispatch_recv:], shards

    def _dispatch_views(self, plan, send):
        shards = [None] * len(plan.shapes)
        for owner, indices in enumerate(plan.by_owner):
            if not indices:
                if owner == self.peer:
                    send.zero_()
                continue
            storage = send if owner == self.peer else send.new_empty((plan.owner_width,))
            base = plan.offsets[indices[0]]
            for i in indices:
                shards[i] = storage.narrow(0, plan.offsets[i] - base, plan.lengths[i]).view(plan.local_shapes[i])
        return shards

    def _pack_dispatch(self, plan, shards, send):
        if len(shards) != len(plan.shapes):
            raise ValueError("Pass one local shard per matrix")
        for i, shard in enumerate(shards):
            plan._check_shard(i, shard, send)
        pieces = [shards[i].reshape(-1) for i in plan.by_owner[self.peer]]
        if len(pieces) > 1:
            torch.cat(pieces, out=send)
        elif pieces:
            send.copy_(pieces[0])
        else:
            send.zero_()

    def _pack_return(self, previous, send):
        plan = previous.plan
        if len(previous.updates) != len(plan.owned):
            raise ValueError("Owner compute must return one update per owned matrix")
        if not plan.owned:
            send.zero_()
            return
        offset = 0
        for i, update in zip(plan.owned, previous.updates):
            plan._check_update(i, update, send)
            shape = plan.local_shapes[i]
            dim = plan.dims[i]
            n = plan.lengths[i]
            source = update.narrow(dim, self.peer * shape[dim], shape[dim])
            send.narrow(0, offset, n).view(shape).copy_(source)
            offset += n

    def _owner_inputs(self, plan, shards, received):
        matrices = []
        offset = 0
        for i in plan.owned:
            n = plan.lengths[i]
            remote = received.narrow(0, offset, n).view(plan.local_shapes[i])
            parts = (shards[i], remote) if self.rank == 0 else (remote, shards[i])
            matrices.append(torch.cat(parts, dim=plan.dims[i]))
            offset += n
        return matrices

    def _local_updates(self, previous, received):
        plan = previous.plan
        updates = [None] * len(plan.shapes)
        for i, update in zip(plan.owned, previous.updates):
            dim = plan.dims[i]
            length = plan.local_shapes[i][dim]
            updates[i] = update.narrow(dim, self.rank * length, length).to(torch.bfloat16)
        offset = 0
        for i in plan.by_owner[self.peer]:
            n = plan.lengths[i]
            updates[i] = received.narrow(0, offset, n).view(plan.local_shapes[i])
            offset += n
        return updates

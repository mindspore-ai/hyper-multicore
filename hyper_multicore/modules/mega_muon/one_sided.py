# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""A symmetric inbox for owner-directed Muon payloads on a compatible SHMEM root."""
from contextlib import contextmanager

import torch
import torch.distributed as dist

from hyper_multicore import shmem
from hyper_multicore.shmem._api import _put_sdma


class _Completion:
    def __init__(self, event, device):
        self.event = event
        self.device = device

    def wait(self):
        torch.npu.current_stream(self.device).wait_event(self.event)


class _OwnerPut:
    def __init__(self, group, inbox, put):
        self.group = group
        self.inbox = inbox
        self.put = put
        self.slot = 0
        self.stream = torch.npu.Stream(device=inbox.device)
        self.arrival = torch.zeros(1, dtype=torch.int32, device=inbox.device)

    def exchange(self, plan, send, received, returning):
        if send.device != self.inbox.device or max(plan.widths) * plan.size > self.inbox.size(1):
            raise ValueError("Muon plan exceeds the prepared SHMEM inbox or uses a different device")
        caller = torch.npu.current_stream(send.device)
        self.stream.wait_stream(caller)
        with torch.npu.stream(self.stream):
            # Completion of exchange j-1 follows copy-out of j-2 on every peer.
            # This permits reuse of inbox j%2 without a second rendezvous per exchange.
            inbox = self.inbox[self.slot]
            self.slot ^= 1
            cursor = 0
            source_offset = sum(plan.widths[:plan.rank])
            for peer, width in enumerate(plan.widths):
                if returning:
                    count, src, dst = plan.owner_width, peer * plan.owner_width, source_offset
                    useful = bool(plan.owned)
                else:
                    count, src, dst = width, cursor, plan.rank * width
                    useful = bool(plan.by_owner[peer])
                cursor += width
                if not useful:
                    continue
                target = inbox.narrow(0, dst, count)
                local = send.narrow(0, src, count)
                if peer == plan.rank:
                    target.copy_(local)
                else:
                    self.put(target, local, peer)
            # The scalar rendezvous includes the preceding puts on every producer's stream.
            dist.all_reduce(self.arrival, group=self.group, async_op=True).wait()
            received.copy_(inbox[:received.numel()])
            event = torch.npu.Event()
            event.record(self.stream)
        return _Completion(event, send.device)


@contextmanager
def owner_put_workspace(plans, heap_size_bytes, data_engine):
    if not plans:
        raise ValueError("Pass the Muon plans used by this SHMEM group")
    group = plans[0].group
    if any(p.group is not group for p in plans):
        raise ValueError("A Muon SHMEM workspace uses one ordered group")
    capacity = max(max(p.widths) * p.size for p in plans)
    configurations = [None] * plans[0].size
    dist.all_gather_object(configurations, (capacity, data_engine), group=group)
    if len(set(configurations)) != 1 or data_engine not in ("mte", "sdma"):
        raise ValueError("SHMEM members must agree on the Muon inbox capacity and engine (mte or sdma)")
    shmem.acquire(group, heap_size_bytes=heap_size_bytes)
    try:
        inbox = shmem.empty(2, capacity, dtype=torch.bfloat16)
    except Exception:
        shmem.release()
        raise
    try:
        transport = _OwnerPut(group, inbox, shmem.put if data_engine == "mte" else _put_sdma)
        shmem.host_barrier()
        try:
            yield transport
        finally:
            transport.stream.synchronize()
    finally:
        shmem.host_barrier()
        shmem.free(inbox)
        shmem.release()

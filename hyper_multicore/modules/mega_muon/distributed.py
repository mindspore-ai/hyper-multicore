# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Owner-routed communication and lookahead for distributed Newton–Schulz."""
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from typing import Protocol

import torch
import torch.distributed as dist

from .paired import _PairedOwnerExchange


class MuonShardPlan:
    """Static group-local owners and equal contiguous slices along one axis per tensor."""

    # All ranks in a plan must use the same wire layout.
    contiguous_shards: bool = False

    def __init__(self, group: dist.ProcessGroup, shapes: Sequence[Sequence[int]],
                 owners: Sequence[int], shard_dims: Sequence[int], *, contiguous_shards: bool = False):
        self.contiguous_shards = contiguous_shards
        self.group = group
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.shapes = tuple(tuple(shape) for shape in shapes)
        if not self.shapes or len(owners) != len(self.shapes) or len(shard_dims) != len(self.shapes):
            raise ValueError("Pass one owner and shard axis per matrix")
        by_owner = [[] for _ in range(self.size)]
        self.dims = []
        self.local_shapes = []
        self.lengths = []
        for index, (shape, owner, dim) in enumerate(zip(self.shapes, owners, shard_dims)):
            if not 0 <= owner < self.size or not -len(shape) <= dim < len(shape) or len(shape) < 2:
                raise ValueError("Invalid owner, matrix shape or shard axis")
            dim %= len(shape)
            if any(n <= 0 for n in shape) or shape[dim] % self.size:
                raise ValueError("Distributed MegaMuon requires equal nonempty shards")
            local = list(shape)
            local[dim] //= self.size
            self.local_shapes.append(tuple(local))
            self.lengths.append(prod(local))
            self.dims.append(dim)
            by_owner[owner].append(index)

        self.owned = tuple(by_owner[self.rank])
        self.by_owner = tuple(tuple(indices) for indices in by_owner)
        self.offsets = [0] * len(owners)
        self.widths = []
        total = 0
        for indices in self.by_owner:
            width = 0
            for index in indices:
                self.offsets[index] = total + width
                width += self.lengths[index]
            # Empty owners participate with a 512-byte BF16 placeholder on HCCL.
            self.widths.append(width or 256)
            total += self.widths[-1]
        self.packed_size = total
        self.owner_width = self.widths[self.rank]
        self.owner_splits = [self.owner_width] * self.size

    def _check_shard(self, index, shard, buffer):
        if tuple(shard.shape) != self.local_shapes[index] or shard.dtype != torch.bfloat16 or shard.device != buffer.device:
            raise ValueError(f"Unexpected BF16 local shard at matrix {index}")

    def _check_update(self, index, update, buffer):
        if tuple(update.shape) != self.shapes[index] or update.device != buffer.device or not update.is_floating_point():
            raise ValueError(f"Unexpected owner update at matrix {index}")

    def pack_local(self, shards, send, padding):
        if len(shards) != len(self.shapes):
            raise ValueError("Pass one local shard per matrix")
        pieces = []
        for indices in self.by_owner:
            if not indices:
                pieces.append(padding)
            for i in indices:
                x = shards[i]
                self._check_shard(i, x, send)
                wire = x if self.contiguous_shards else x.movedim(self.dims[i], 0)
                pieces.append(wire.reshape(-1))
        torch.cat(pieces, out=send)

    def _dispatch_views(self, send):
        offset = 0
        for width, indices in zip(self.widths, self.by_owner):
            if not indices:
                send.narrow(0, offset, width).zero_()
            offset += width
        return [send.narrow(0, offset, length).view(shape) for offset, length, shape
                in zip(self.offsets, self.lengths, self.local_shapes)]

    def owner_inputs(self, received):
        row = received.view(self.size, self.owner_width)
        tensors = []
        offset = 0
        for i in self.owned:
            dim = self.dims[i]
            shape = self.shapes[i]
            part = row.narrow(1, offset, self.lengths[i])
            if self.contiguous_shards:
                peers = part.view(self.size, *self.local_shapes[i]).unbind(0)
                tensors.append(torch.cat(peers, dim=dim))
            else:
                dim_first = (shape[dim], *shape[:dim], *shape[dim+1:])
                tensors.append(part.reshape(dim_first).movedim(0, dim))
            offset += self.lengths[i]
        return tensors

    def pack_updates(self, updates, send):
        if len(updates) != len(self.owned):
            raise ValueError("Owner compute must return one update per owned matrix")
        pieces = []
        offset = 0
        for i, update in zip(self.owned, updates):
            self._check_update(i, update, send)
            dim = self.dims[i]
            if self.contiguous_shards:
                local_shape = self.local_shapes[i]
                # Write each peer's logical shard directly into the leased return buffer.
                dest = send.view(self.size, self.owner_width).narrow(1, offset, self.lengths[i])
                src = update.unflatten(dim, (self.size, local_shape[dim])).movedim(dim, 0)
                dest.view(self.size, *local_shape).copy_(src)
                offset += self.lengths[i]
            else:
                wire = update.movedim(dim, 0)
                if len(self.owned) == 1:
                    # The send buffer has exactly this matrix's elements. Copy its
                    # logical order directly, including transposed NS results.
                    send.view(wire.shape).copy_(wire)
                    return
                pieces.append(wire.reshape(self.size, -1))
        if not self.owned:
            send.zero_()
        elif self.contiguous_shards:
            return
        else:
            torch.cat(pieces, dim=1, out=send.view(self.size, self.owner_width))

    def local_updates(self, received):
        updates = []
        for shape, dim, offset, n in zip(self.local_shapes, self.dims, self.offsets, self.lengths):
            part = received.narrow(0, offset, n)
            if self.contiguous_shards:
                updates.append(part.view(shape))
            else:
                dim_first = (shape[dim], *shape[:dim], *shape[dim+1:])
                updates.append(part.view(dim_first).movedim(0, dim))
        return updates


@dataclass
class _OwnerBatch:
    plan: MuonShardPlan
    inputs: list
    compute: Callable
    apply: Callable


class _ExchangeWork(Protocol):
    def wait(self): ...


@dataclass
class _ReturnBatch:
    work: _ExchangeWork
    received: torch.Tensor
    plan: MuonShardPlan
    apply: Callable


class DistributedMegaMuon:
    """Pipeline owner dispatch, complete-matrix compute and local update return on one process group.

    All group members submit matching plans in the same order and finish on the same compute stream.
    Compute receives owned matrices in plan.owned order. Apply consumes the local updates before the
    next slot reuse. Both callbacks must enqueue their tensor work on the caller's stream.
    """

    def __init__(self, group: dist.ProcessGroup, *, paired_exchange: bool = False):
        self.group = group
        self._paired_exchange = paired_exchange
        self._paired = None
        self._active = None
        self._pending = None
        self._gather_work = None
        self._buffers = {}
        self._slot = 0
        self._device = None
        self._stream = None
        self._failed = False
        self._put = None

    @classmethod
    @contextmanager
    def one_sided(cls, plans: Sequence[MuonShardPlan], *, heap_size_bytes: int | None = None,
                  data_engine: str = "mte"):
        """Use SHMEM puts on one ordered root with the MTE data engine."""
        from .one_sided import owner_put_workspace

        with owner_put_workspace(plans, heap_size_bytes, data_engine) as transport:
            pipeline = cls(plans[0].group)
            pipeline._put = transport
            try:
                yield pipeline
                pipeline.finish()
            except Exception:
                pipeline.abort()
                raise
            finally:
                pipeline._put = None
                pipeline._failed = True

    def _exchange(self, plan, send, received, returning):
        if self._put is not None:
            return self._put.exchange(plan, send, received, returning)
        receive_sizes, send_sizes = (plan.widths, plan.owner_splits) if returning else (plan.owner_splits, plan.widths)
        return dist.all_to_all_single(received, send, receive_sizes, send_sizes, group=self.group, async_op=True)

    def _buffer(self, name, length):
        buf = self._buffers.get(name)
        if buf is None or buf.numel() < length:
            buf = torch.empty(length, dtype=torch.bfloat16, device=self._device)
            self._buffers[name] = buf
        return buf[:length]

    def _apply_pending(self):
        pending = self._pending
        if pending is not None:
            pending.work.wait()
            pending.apply(pending.plan.local_updates(pending.received))
            self._pending = None

    def _advance(self):
        active = self._active
        if active is None:
            return
        plan = active.plan
        with torch.profiler.record_function("hmc.muon.owner_compute"):
            updates = active.compute(active.inputs) if plan.owned else []
        self._apply_pending()
        send = self._buffer("return_send", plan.size * plan.owner_width)
        received = self._buffer("return_recv", plan.packed_size)
        with torch.profiler.record_function("hmc.muon.owner_return"):
            plan.pack_updates(updates, send)
            work = self._exchange(plan, send, received, returning=True)
        self._pending = _ReturnBatch(work, received, plan, active.apply)
        self._active = None

    def _bind_stream(self, device):
        stream = None if device.type == "cpu" else getattr(torch, device.type).current_stream(device)
        if self._device is None:
            self._device, self._stream = device, stream
        elif device != self._device or stream != self._stream:
            raise RuntimeError("Submit and finish DistributedMegaMuon on the same device and compute stream")

    def _pack_local(self, plan, shards, send):
        if "padding" not in self._buffers:
            self._buffers["padding"] = torch.zeros(256, dtype=send.dtype, device=send.device)
        plan.pack_local(shards, send, self._buffers["padding"])

    def _submit_dispatch(self, plan, fill, compute, apply, during_first_gather):
        with torch.profiler.record_function("hmc.muon.owner_dispatch"):
            send = self._buffer("dispatch_send", plan.packed_size)
            received = self._buffer(self._slot, plan.size * plan.owner_width)
            fill(send)
            self._gather_work = self._exchange(plan, send, received, returning=False)
        if self._active is None and during_first_gather is not None:
            during_first_gather()
        self._advance()
        self._gather_work.wait()
        self._gather_work = None
        self._active = _OwnerBatch(plan, plan.owner_inputs(received), compute, apply)
        self._slot ^= 1

    def _paired_transport(self, plan):
        if self._paired_exchange and plan.size == 2 and plan.contiguous_shards:
            if self._paired is None:
                self._advance()
                self._apply_pending()
                self._paired = _PairedOwnerExchange(self.group, self._buffer)
        elif self._paired is not None:
            self._paired.finish()
            self._paired = None
        return self._paired

    @torch.no_grad()
    def submit(self, plan: MuonShardPlan, shards: Sequence[torch.Tensor], *,
               compute: Callable, apply: Callable, during_first_gather: Callable | None = None) -> None:
        """Pack BF16 inputs, launch the next dispatch, then run the previous owner's work."""
        if self._failed or plan.group is not self.group or not shards:
            raise ValueError("Submit a nonempty batch on the pipeline's live group")
        self._bind_stream(shards[0].device)
        try:
            paired = self._paired_transport(plan)
            if paired is not None:
                paired.submit(plan, shards, compute, apply, during_first_gather)
            else:
                self._submit_dispatch(plan, lambda send: self._pack_local(plan, shards, send),
                                      compute, apply, during_first_gather)
        except Exception:
            self.abort()
            raise

    @torch.no_grad()
    def submit_prepacked(self, plan: MuonShardPlan, device: torch.device, *, prepare: Callable,
                         compute: Callable, apply: Callable, during_first_gather: Callable | None = None) -> None:
        """Produce the local BF16 shards directly in the dispatch storage.

        Prepare receives writable views in plan matrix order. Write each view
        on the bound stream before returning and release all views after the
        callback. With paired exchange, peer-owned shards occupy the peer record.
        Locally owned shards stay in a temporary until owner input assembly.
        """
        if self._failed or plan.group is not self.group or not plan.contiguous_shards:
            raise ValueError("Prepacked dispatch requires a live contiguous plan on the pipeline group")
        self._bind_stream(device)
        try:
            paired = self._paired_transport(plan)
            if paired is not None:
                paired.submit_prepacked(plan, prepare, compute, apply, during_first_gather)
            else:
                self._submit_dispatch(plan, lambda send: prepare(plan._dispatch_views(send)),
                                      compute, apply, during_first_gather)
        except Exception:
            self.abort()
            raise

    @torch.no_grad()
    def precompute_ready(self) -> bool:
        """Compute a gathered paired-owner batch before an independent wait.

        Use the bound compute stream. Return submission and apply callbacks
        keep their usual order, and the next submit or finish consumes the
        result. Return True when a paired batch was advanced.
        """
        if self._failed:
            raise RuntimeError("Cannot advance an aborted DistributedMegaMuon pipeline")
        if self._paired is None:
            return False
        self._bind_stream(self._device)
        try:
            return self._paired.precompute_ready()
        except Exception:
            self.abort()
            raise

    @torch.no_grad()
    def finish(self) -> None:
        """Submit the tail NS and return, then join both callbacks before reusing their buffers."""
        if self._failed:
            raise RuntimeError("Cannot finish an aborted DistributedMegaMuon pipeline")
        if self._device is not None:
            self._bind_stream(self._device)
        try:
            if self._paired is not None:
                self._paired.finish()
                self._paired = None
            else:
                self._advance()
                self._apply_pending()
        except Exception:
            self.abort()
            raise

    def abort(self) -> None:
        """Drain already-submitted exchanges before discarding their scratch after an exception."""
        self._failed = True
        if self._paired is not None:
            self._paired.join()
        for work in (self._gather_work, self._pending.work if self._pending is not None else None):
            if work is not None:
                work.wait()
        if self._device is not None and self._device.type != "cpu":
            getattr(torch, self._device.type).synchronize(self._device)
        self._active = self._pending = self._gather_work = self._paired = None
        self._buffers.clear()

# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Two-rank training example with operator-owned scheduling and gradient exchange."""
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist

from hyper_multicore import shmem
from hyper_multicore.runtime import PlanWriter, load_native, task_binding

Observer = Callable[[str, torch.Tensor], None]


@lru_cache(maxsize=8)
def _schedule(tiles, backward):
    """Map one producer and two consumers to each independent mixed block."""
    project = task_binding("SdkPeerLinear", "Projection")
    activate = task_binding("SdkPeerLinear", "ActivationGrad" if backward else "Activation")
    writer = PlanWriter({project[0]: tiles, activate[0]: 2 * tiles}, 3 * tiles, tiles)
    writer.emit(*project, tiles, 16, signals=range(tiles))
    writer.emit(*activate, 2 * tiles, 8, waits=[i // 2 for i in range(2 * tiles)])
    plan = writer.finalize()
    queues = dict(plan.queues)
    tasks = [(span.opcode, wait, signal) for span in plan.spans for wait, signal in zip(span.waits, span.signals)]
    rows = []
    for block, producer in enumerate(queues[project[0]]):
        consumers = queues[activate[0]][2 * block:2 * block + 2]
        if any(tasks[i][1] != tasks[producer][2] for i in consumers):
            raise ValueError("Cross-block dependencies cannot use a block-local flag")
        rows.append(tuple(tasks[i][0] for i in (producer, *consumers)))
    return tuple(rows)


def _exchange(src, rows, mailbox, mode, signal):
    """Reuse one symmetric allocation. Saved activations never alias it."""
    peer = 1 - dist.get_rank()
    dst = src.new_empty((rows, 16))
    if signal is not None:
        signal.zero_()
    if mode == "pull":
        mailbox[:len(src)].copy_(src)
    shmem.barrier()
    if mode == "push" and len(src):
        shmem.put(mailbox[:len(src)], src.contiguous(), peer)
    if signal is not None:
        # Both ranks publish, including senders with no rows. The closing barrier protects reuse.
        shmem.signal(signal, 1, peer)
        shmem.wait_signal(signal, 1)
    if mode == "pull" and rows:
        shmem.get(dst, mailbox[:rows], peer)
    shmem.barrier()
    if mode == "push":
        dst.copy_(mailbox[:rows])
    return dst


def _project(x, weights, sizes, *, backward=False):
    """Pack independent groups into one mixed launch. Never cache routing data."""
    if len(x) == 0:
        return x.float(), x.float()
    blocks = []
    for group, weight in zip(x.split(sizes), weights):
        if len(group) == 0:
            continue
        count = (len(group) + 15) // 16
        lhs = torch.nn.functional.pad(group, (0, 0, 0, count * 16 - len(group))).view(count, 16, 16)
        blocks.append(torch.stack((lhs, weight.T.expand_as(lhs)), dim=1).view(count, 512))
    packed = blocks[0] if len(blocks) == 1 else torch.cat(blocks)
    tiles = len(packed)
    queue = torch.tensor(_schedule(tiles, backward), dtype=torch.int32, device=x.device)
    load_native()
    both = torch.ops.hyper_multicore.sdk_peer_linear(packed, queue).view(tiles, 2, 16, 16)
    groups = both.split([(size + 15) // 16 for size in sizes])
    return tuple(torch.cat([part[:, side].reshape(-1, 16)[:size]
                            for part, size in zip(groups, sizes) if size]) for side in (0, 1))


class _PeerLinear(torch.autograd.Function):
    """Save only local storage and return input gradients to the original sender."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, mailbox: torch.Tensor,
                mode: str, sizes: tuple[int, ...], observe: Observer | None,
                signal: torch.Tensor | None) -> torch.Tensor:
        """Exchange the input and execute the selected tile plan."""
        rows = sum(sizes)
        remote = _exchange(x, rows, mailbox, mode, signal)
        z, y = _project(remote, weight, sizes)
        ctx.sizes, ctx.signal = sizes, signal
        # Keep at most one projected tile. Larger inputs recompute in backward.
        ctx.save_for_backward(remote, weight, z if rows <= 16 else None)
        ctx.mailbox, ctx.mode, ctx.rows, ctx.observe = mailbox, mode, len(x), observe
        if observe is not None:
            observe("projection", z)
            observe("activation", y)
        return y

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        """Recompute large projections and return input gradients to their owner."""
        x, weight, z = ctx.saved_tensors
        if z is None:
            _, derivative = _project(x, weight, ctx.sizes, backward=True)
        else:
            derivative = 2 * (z + 1)
        dz = derivative * grad
        inputs, gradients = [], []
        for group, w, delta in zip(x.split(ctx.sizes), weight, dz.split(ctx.sizes)):
            if len(group):
                inputs.append((delta @ w.float().T).half())
                gradients.append((group.float().T @ delta).half())
            else:
                gradients.append(torch.zeros_like(w))
        dx = torch.cat(inputs) if inputs else x
        dw = torch.stack(gradients)
        local = _exchange(dx, ctx.rows, ctx.mailbox, ctx.mode, ctx.signal)
        if ctx.observe is not None:
            ctx.observe("input_grad", local)
            ctx.observe("weight_grad", dw[0] if len(dw) == 1 else dw)
        return local, dw, None, None, None, None, None


def _valid_groups(sizes, rows):
    """Validate the fixed-width control message before exchange."""
    return (len(sizes) in (1, 2) and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in sizes)
            and sum(sizes) == rows)


def _valid_signal(signal, device):
    """Only a contiguous single-element symmetric signal can be used."""
    return signal is None or (signal.dtype == torch.int32 and signal.device == device
                              and signal.is_contiguous() and signal.numel() == 1)


def _valid_inputs(x, weight, mailbox, sizes, signal):
    """Check the local part of the collective contract before any remote access."""
    return (x.ndim == 2 and x.shape[1] == 16 and len(x) <= 64 and weight.shape == (len(sizes), 16, 16)
            and _valid_groups(sizes, len(x)) and _valid_signal(signal, x.device)
            and mailbox.shape == (64, 16) and mailbox.is_contiguous() and not mailbox.requires_grad
            and x.device.type == "npu" and x.device == weight.device == mailbox.device
            and x.dtype == weight.dtype == mailbox.dtype == torch.float16)


def peer_linear(x: torch.Tensor, weight: torch.Tensor, *, mailbox: torch.Tensor,
                mode: str = "push", observe: Observer | None = None,
                group_sizes: tuple[int, int] | None = None, signal: torch.Tensor | None = None) -> torch.Tensor:
    """Compute (peer_x @ weight + 1)^2. Both ranks must participate in backward.

    Use a dedicated symmetric [64, 16] half mailbox on one stream, allocated
    before the first call and released only after the last backward.
    For two contiguous groups pass two weights, local group sizes and an optional
    dedicated symmetric int32 signal with the same lifetime as the mailbox.
    """
    if dist.get_world_size() != 2:
        raise ValueError("peer_linear requires a two-rank world")
    if group_sizes is None:
        weight = weight.unsqueeze(0)
        group_sizes = (x.shape[0] if x.ndim else 0,)
    valid = _valid_inputs(x, weight, mailbox, group_sizes, signal) and mode in ("push", "pull")
    training = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    # Exchange only the contract here. Tensor payloads travel via SHMEM.
    spec = torch.tensor([len(x) if valid else -1, group_sizes[0] if valid else -1, len(group_sizes),
                         int(mode == "pull"), int(training), int(signal is not None)],
                        device="npu", dtype=torch.int32)
    specs = [torch.empty_like(spec) for _ in range(2)]
    dist.all_gather(specs, spec)
    first, second = torch.stack(specs).cpu().tolist()
    if min(first[0], second[0]) < 0 or first[2:] != second[2:]:
        raise ValueError("Invalid peer_linear inputs or inconsistent transfer mode or backward participation")
    rows, split, groups = (first, second)[1 - dist.get_rank()][:3]
    sizes = (rows,) if groups == 1 else (split, rows - split)
    return _PeerLinear.apply(x, weight, mailbox, mode, sizes, observe, signal)

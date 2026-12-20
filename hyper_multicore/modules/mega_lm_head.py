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
"""Training-only projection and summed cross entropy with optional symmetric scratch."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional

from hyper_multicore import _collective, shmem

__all__ = ["MegaLMHead"]


class _SharedProjection:
    """One symmetric projection per rank, restricted to the owning NPU stream."""

    def __init__(self, buffer: torch.Tensor, statistics: torch.Tensor, group: dist.ProcessGroup | None) -> None:
        self.buffer = buffer
        self.statistics = statistics
        self._group = group
        self.close_agreed = False
        self._in_flight = False
        self.stream = None
        self._phase = None
        _collective.collective_call(self._prepare, stage="MegaLMHead workspace setup", group=group)

    def _prepare(self) -> None:
        """Converge local allocation errors before peers enter the training loop."""
        self.stream = torch.npu.current_stream()
        self._phase = torch.empty((), device=self.buffer.device, dtype=torch.int32)

    def _agree_to_close(self, closing: bool) -> bool:
        # A rank unwinding before global_mean must not pair a teardown barrier
        # with a peer's gather barrier. An exit vote cancels that gather on all PEs.
        if self.statistics.size(0) > 1:
            self._phase.fill_(int(closing))
            dist.all_reduce(self._phase, group=self._group)
            closing = bool(self._phase.item())
        self.close_agreed = closing
        return closing

    def finish(self) -> None:
        """Never release addresses after a failed stream or communication fence."""
        if self._in_flight:
            raise RuntimeError("Unconfirmed SHMEM completion. Restart the worker group before reuse")
        self.stream.synchronize()
        if not self.close_agreed:
            self._agree_to_close(True)
        shmem.host_barrier()

    def _check_stream(self) -> None:
        if self.close_agreed or self._in_flight or _WORKSPACE.get() is not self:
            raise RuntimeError("MegaLMHead SHMEM workspace is not active")
        if self.stream != torch.npu.current_stream():
            raise RuntimeError("MegaLMHead SHMEM workspace belongs to another NPU stream")

    def project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Use the local slice. No peer reads the temporary projection."""
        self._check_stream()
        if (self.buffer.device != x.device or self.buffer.dtype != x.dtype
                or self.buffer.size(0) < x.size(0) or self.buffer.size(1) != weight.size(0)):
            raise ValueError("MegaLMHead SHMEM workspace does not match the projection")
        return torch.mm(x, weight.t(), out=self.buffer[:x.size(0)])

    @torch.no_grad()
    def global_mean(self, loss_sum: torch.Tensor, valid_count: torch.Tensor) -> torch.Tensor:
        """Gather detached DP statistics collectively. Never rescale the training gradient."""
        self._check_stream()
        local = torch.stack((loss_sum.reshape(()).float(), valid_count.reshape(()).float()))
        if local.device != self.buffer.device:
            raise ValueError("MegaLMHead statistics must be on the workspace device")
        self._in_flight = True
        if self._agree_to_close(False):
            self._in_flight = False
            raise RuntimeError("A peer exited before the MegaLMHead statistics gather")
        shmem.host_barrier()
        shmem.all_gather(self.statistics, local)
        shmem.host_barrier()
        self._in_flight = False
        totals = self.statistics.sum(dim=0)
        return totals[0] / totals[1].clamp_min(1)


_WORKSPACE: ContextVar[_SharedProjection | None] = ContextVar("mega_lm_head_workspace", default=None)


class _LinearCrossEntropy(torch.autograd.Function):
    """Keep per-call FP32 log probabilities independent of the reusable BF16 scratch."""

    @staticmethod
    def forward(ctx, x, weight, targets, ignore_index, workspace):
        logits = torch.mm(x, weight.t()) if workspace is None else workspace.project(x, weight)
        # Fused CE forward changes the reduction order for wide vocabularies.
        # Preserve the reference FP32 log probabilities and fuse only their VJP.
        log_prob = functional.log_softmax(logits.float(), dim=-1)
        loss = functional.nll_loss(log_prob, targets, reduction="sum", ignore_index=ignore_index)
        ctx.ignore_index = ignore_index
        ctx.save_for_backward(x, weight, targets, log_prob)
        return loss.reshape(())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        import torch_npu  # pylint: disable=import-outside-toplevel

        x, weight, targets, log_prob = ctx.saved_tensors
        grad = torch_npu.npu_cross_entropy_loss_backward(
            grad_loss.contiguous(), log_prob, targets, reduction="sum", ignore_index=ctx.ignore_index,
        ).to(x.dtype)
        dx = torch.mm(grad, weight) if ctx.needs_input_grad[0] else None
        dw = torch.mm(grad.t(), x) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None, None


class MegaLMHead(nn.Module):
    """Bias-free language modeling loss. The caller owns the unsharded weight and normalization."""

    def __init__(self, *, use_shmem: bool = False) -> None:
        super().__init__()
        if not isinstance(use_shmem, bool):
            raise TypeError("use_shmem must be a bool")
        self.use_shmem = use_shmem

    @staticmethod
    @contextmanager
    def shared_workspace(
        max_tokens: int,
        vocab_size: int,
        *,
        root_group: torch.distributed.ProcessGroup | None = None,
        heap_size_bytes: int | None = None,
    ) -> Iterator[_SharedProjection]:
        """Collectively reserve BF16 scratch and DP statistics for a training loop.

        All peers enter and leave in the same order on their current stream. The
        projection is consumed before that stream writes it again. Backward only
        reads tensors owned by its own autograd invocation.
        """
        if max_tokens <= 0 or vocab_size <= 0:
            raise ValueError("max_tokens and vocab_size must be positive")
        if _WORKSPACE.get() is not None:
            raise RuntimeError("MegaLMHead workspace is already active")
        peers = len(shmem.root_members(root_group))
        with ExitStack() as setup:
            shmem.acquire(root_group, heap_size_bytes=heap_size_bytes)
            setup.callback(shmem.release)
            buffer = shmem.empty(max_tokens, vocab_size, dtype=torch.bfloat16)
            setup.callback(shmem.free, buffer)
            stats = shmem.empty(peers, 2, dtype=torch.float32)
            setup.callback(shmem.free, stats)
            try:
                workspace = _SharedProjection(buffer, stats, root_group)
            except _collective.CollectiveConvergenceError:
                # Group state is unknown. No collective free is safe on this path.
                setup.pop_all()
                raise
            token = _WORKSPACE.set(workspace)
            reclaim = setup.pop_all()
        completed = False
        try:
            yield workspace
            completed = True
        finally:
            _WORKSPACE.reset(token)
            # Local errors can leave peers inside unrelated training collectives.
            # Propagate them to the launcher without a mismatched teardown vote.
            if completed or workspace.close_agreed:
                workspace.finish()
                reclaim.close()

    def forward(
        self, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, ignore_index: int = -100,
    ) -> torch.Tensor:
        """Compute a scalar FP32 CE sum over aligned targets, excluding ignored labels."""
        if hidden.ndim < 2 or weight.ndim != 2 or hidden.size(-1) != weight.size(1) or not weight.size(0):
            raise ValueError("expected hidden [..., H] and nonempty weight [V, H]")
        if targets.shape != hidden.shape[:-1] or not targets.numel():
            raise ValueError("targets must match the nonempty leading dimensions of hidden")
        if targets.dtype != torch.long or hidden.dtype != weight.dtype or hidden.dtype not in (
                torch.float32, torch.bfloat16):
            raise TypeError("expected int64 targets and matching BF16 or FP32 hidden and weight")
        if not hidden.device == weight.device == targets.device:
            raise ValueError("hidden, weight and targets must share a device")
        workspace = _WORKSPACE.get() if self.use_shmem else None
        if self.use_shmem and workspace is None:
            raise RuntimeError("use_shmem requires an active MegaLMHead.shared_workspace")
        x = hidden.reshape(-1, hidden.size(-1))
        labels = targets.reshape(-1).contiguous()
        if x.device.type == "npu":
            return _LinearCrossEntropy.apply(x, weight, labels, ignore_index, workspace)
        if workspace is not None:
            raise RuntimeError("MegaLMHead SHMEM requires NPU tensors")
        return functional.cross_entropy(
            functional.linear(x, weight).float(), labels, ignore_index=ignore_index, reduction="sum",
        )

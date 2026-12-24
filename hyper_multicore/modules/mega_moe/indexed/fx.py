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
"""Block FP8 joint graph with explicit per-invocation backward state."""

from typing import TYPE_CHECKING

import torch
import torch_npu
from torch import Tensor

from ..backends.graph import executor_handle, resolve_executor
from .execution import MXFP8Execution, _ExecutionMetadata, _column_buffers
from .weights import MXFP8ExpertWeightBinding


if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts


# As in the BF16 bridge, FX shares the executor's planner and workspace.
# pylint: disable=protected-access
def forward_fx(executor: "MegaMoeExperts", x: Tensor, ids: Tensor, probs: Tensor,
               weights: tuple[Tensor, Tensor]) -> Tensor:
    """Keep weight quantization inside the opaque op so FX only sees BF16 roots."""
    if not executor.apply_probs_before_fc2 or executor._planner is not None:
        raise ValueError("Block FP8 FX requires pre-FC2 probabilities and no expert placement")
    spec = executor._resource_group.specification
    recompute = spec["recompute"]
    output, _ = _forward(
        x, ids, probs, *weights, executor_handle(executor), executor.num_experts,
        recompute.permute, recompute.activation, spec["dispatch_mode"] == "pull",
        spec["token_reduction"] == "expert_order_fp32",
    )
    return output


def _quantize(weight):
    """Bind an invocation-local view without modifying caller-owned parameters."""
    root = weight.detach()
    data, root.scale1, root.scale2 = torch_npu.npu_dynamic_block_mx_quant(
        root.contiguous(), dst_type=torch_npu.float8_e4m3fn, scale_alg=0,
    )
    root.qdata = data.view(torch.float8_e4m3fn)
    return root


def _operands(weights, phase):
    return tuple(MXFP8ExpertWeightBinding(w, tuple(w.shape), block_fp8=True).resolve(phase) for w in weights)


@torch.library.custom_op("hyper_multicore::mega_moe_block_fp8_forward", mutates_args=())
def _forward(
    x: Tensor, ids: Tensor, probs: Tensor, w1: Tensor, w2: Tensor, handle: Tensor,
    experts: int, permute: bool, activation: bool, pull: bool, ordered: bool,
) -> tuple[Tensor, list[Tensor]]:
    """Export only retained activations and the route needed by this invocation."""
    del experts, ordered
    executor = resolve_executor(handle)
    weights = (_quantize(w1), _quantize(w2))
    with executor._prepare_invocation(x, ids, probs, None, weights) as (_, prepared, resources, route):
        state = MXFP8Execution(resources, nograd_no_clone=False).forward(
            x, route, probs, *prepared.physical, retain_backward=True,
        )
        x_col, xs, a_col, scales, up, _, _, mapping, *route_state = state.saved_tensors
        # Group counts and six offsets/sizes may alias a single packed allocation.
        descriptors = [tensor.clone() for tensor in route_state[:7]]
        origin, *records = route_state[7:]
        plan = state.metadata.plan.spec
        schedule = torch.tensor(
            (plan.local_num_tokens, plan.receive_capacity, state.metadata.source_rows),
            dtype=torch.int64, device="cpu",
        )
        saved = [up, mapping, *descriptors, schedule]
        if not permute:
            saved.extend((x_col, xs))
        if not activation:
            saved.extend((a_col, scales, origin))
        # Exact routing may fall back to non-indexed transport at resource binding.
        if not records:
            records = [ids.new_empty(0, dtype=torch.int32)]
            if pull:
                records.append(probs.new_empty(0, dtype=torch.float32))
        return state.output, [*saved, *records]


@_forward.register_fake
def _forward_fake(x, ids, probs, w1, w2, handle, experts, permute, activation, pull, ordered):
    """Describe activations and route state without executing device routing."""
    del handle, w1
    ctx = torch.library.get_ctx()
    capacity = ctx.new_dynamic_size(min=1, max=2**31 - 1)
    local, intermediate = w2.shape[:2]
    saved = [
        x.new_empty((capacity, 2 * intermediate)),
        ids.new_empty((ids.numel(),), dtype=torch.int32),
        ids.new_empty((local,), dtype=torch.int64),
        *(ids.new_empty((experts,), dtype=dtype) for dtype in (torch.int64, torch.int64, torch.int32) * 2),
        torch.empty((3,), dtype=torch.int64, device="cpu"),
    ]
    if not permute:
        saved.extend(_column_buffers(capacity, x.shape[-1], local, x.device))
    if not activation:
        saved.extend(_column_buffers(capacity, intermediate, local, x.device))
        saved.append(x.new_empty((capacity, intermediate)))
    if ordered:
        saved.append(ids.new_empty((ids.numel(),), dtype=torch.int32))
    words = ctx.new_dynamic_size()
    saved.append(ids.new_empty((words,), dtype=torch.int32))
    if pull:
        saved.append(probs.new_empty((words,), dtype=torch.float32))
    return torch.empty_like(x, memory_format=torch.contiguous_format), saved


@torch.library.custom_op("hyper_multicore::mega_moe_block_fp8_backward", mutates_args=())
def _backward(
    dy: Tensor, x: Tensor, probs: Tensor, w1: Tensor, w2: Tensor, handle: Tensor, state: list[Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Restore the forward plan without running route preparation or either projection."""
    resources = resolve_executor(handle)._get_execution_resources(dy.reshape(-1, dy.shape[-1]))
    up, mapping, *descriptors = state[:9]
    tokens, capacity, rows = state[9].tolist()
    plan = resources.plan_for_capacity(capacity, dy.device, tokens=tokens)
    spec = plan.spec
    metadata = _ExecutionMetadata(plan, tuple(dy.shape), rows, probs.dtype, spec.fuse_token_permute)
    retained = iter(state[10:])
    if spec.recompute.permute:
        x_col, xs = x, x.new_empty(0, dtype=torch.uint8)
    else:
        x_col, xs = next(retained), next(retained)
    if spec.recompute.activation:
        a_col = dy.new_empty(0, dtype=torch.float8_e4m3fn)
        scales, origin = dy.new_empty(0, dtype=torch.uint8), dy.new_empty(0)
    else:
        a_col, scales, origin = next(retained), next(retained), next(retained)
    records = tuple(retained) if spec.fuse_token_permute else ()
    scores = probs if spec.fuse_token_permute else probs.float().contiguous()
    saved = (x_col, xs, a_col, scales, up, dy.new_empty(0), scores, mapping, *descriptors, origin, *records)
    weights = (_quantize(w1), _quantize(w2))
    dx, dp, dw1, dw2, _ = MXFP8Execution(resources).backward(
        dy.contiguous(), saved, metadata, *_operands(weights, "backward"),
    )
    return dx, dp, dw1.to(w1.dtype), dw2.to(w2.dtype)


@_backward.register_fake
def _backward_fake(dy, x, probs, w1, w2, handle, state):
    """Return gradient metadata for the logical inputs."""
    del x, handle, state
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (dy, probs, w1, w2))


def _setup_context(ctx, inputs, output):
    x, _, probs, w1, w2, handle, _, permute, _, _, _ = inputs
    _, state = output
    ctx.mark_non_differentiable(*state)
    ctx.save_for_backward(x if permute else None, probs, w1, w2, handle, *state)


def _autograd_backward(ctx, dy, grad_state):
    del grad_state
    x, probs, w1, w2, handle, *state = ctx.saved_tensors
    dx, dp, dw1, dw2 = _backward(dy, x if x is not None else dy, probs, w1, w2, handle, state)
    return dx, None, dp, dw1, dw2, None, None, None, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)

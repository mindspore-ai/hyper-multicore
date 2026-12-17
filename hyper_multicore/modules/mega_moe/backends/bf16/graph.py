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
"""FX operators for BF16 push MegaMoE with explicit per-forward tensors."""

from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

import torch
from torch import Tensor

from .autograd import (
    _SavedBackwardState, _backward_with_state, _execute_mega_moe_without_autograd, _native_weight_operand,
)

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_moe.module import MegaMoeExperts

# The FX boundary shares the executor's validation, plan selection and workspace.
# pylint: disable=protected-access


_next_id = count()
_executors = WeakValueDictionary()


def register_executor(executor: "MegaMoeExperts") -> tuple[int, Tensor]:
    """Register an executor and return its ID and CPU tensor handle."""
    # A tensor input lets blocks share a compiled graph across different executors.
    executor_id = next(_next_id)
    _executors[executor_id] = executor
    return executor_id, torch.tensor(executor_id, dtype=torch.int64, device="cpu")


def forward_fx(executor: "MegaMoeExperts", x: Tensor, ids: Tensor, probs: Tensor,
               weights: tuple[Tensor, Tensor]) -> Tensor:
    """Return the model output, leaving all training state to autograd."""
    if torch.compiler.is_compiling():
        handle = executor._fx_handle
    else:
        # A symbolic make_fx trace creates its own fake tensor from the ID.
        handle = torch.scalar_tensor(executor._fx_id, dtype=torch.int64, device="cpu")
    output, _ = _forward(
        x, ids, probs, *weights, handle, executor.num_experts, executor.intermediate_size,
    )
    return output


@torch.library.custom_op("hyper_multicore::mega_moe_bf16_forward", mutates_args=())
def _forward(
    x: Tensor, ids: Tensor, probs: Tensor, w1: Tensor, w2: Tensor,
    handle: Tensor, experts: int, intermediate: int,
) -> tuple[Tensor, list[Tensor]]:
    """Run routed experts and return the output and saved backward state."""
    del experts, intermediate  # The fake implementation uses these shape hints.
    executor = _executors[handle.item()]
    if executor.precision != "bf16" or not executor.apply_probs_before_fc2 or executor._planner is not None:
        raise ValueError("MegaMoE FX requires BF16 without expert placement and with pre-FC2 router weights")

    activations = []

    def _save_activations(output, dispatch, up, activation, mapping):
        del output
        activations.extend((dispatch, up, activation, mapping))

    with executor._prepare_invocation(x, ids, probs, None, (w1, w2)) as (hidden, _, resources, route):
        plan = (route.forward_preparation[0] if route.forward_preparation is not None
                else resources.plan_for_tokens(route.metadata.plan_tokens, hidden.device))
        output = _execute_mega_moe_without_autograd(
            probs, w1, w2, route, plan, resources.workspace,
            workspace_claimed=resources.spec.dispatch_mode == "pull", save_activation=_save_activations,
        )
        metadata = route.metadata.for_kernel(plan.spec.hidden_size)
        # Packed route descriptors may share storage. Each custom-op result owns its storage.
        descriptors = [tensor.clone() for tensor in (
            metadata.group_list, metadata.dispatch_src_off, metadata.dispatch_target_off,
            metadata.dispatch_size, metadata.combine_src_off, metadata.combine_target_off,
            metadata.combine_size,
        )]
        schedule = torch.tensor((route.metadata.plan_tokens, metadata.all_experts_active), device="cpu")
    return output.reshape_as(x), [*activations, *descriptors, schedule]


@_forward.register_fake
def _forward_fake(x, ids, probs, w1, w2, handle, experts, intermediate):
    del probs, w2, handle
    capacity = torch.library.get_ctx().new_dynamic_size(min=1, max=2**31 - 1)
    return torch.empty_like(x, memory_format=torch.contiguous_format), [
        x.new_empty((capacity, x.shape[-1])),
        x.new_empty((capacity, 2 * intermediate)),
        x.new_empty((capacity, intermediate)),
        ids.new_empty((ids.numel(),), dtype=torch.int32),
        ids.new_empty((w1.shape[0],), dtype=torch.int64),
        ids.new_empty((experts,), dtype=torch.int64),
        ids.new_empty((experts,), dtype=torch.int64),
        ids.new_empty((experts,), dtype=torch.int32),
        ids.new_empty((experts,), dtype=torch.int64),
        ids.new_empty((experts,), dtype=torch.int64),
        ids.new_empty((experts,), dtype=torch.int32),
        torch.empty((2,), dtype=torch.int64, device="cpu"),
    ]


@torch.library.custom_op("hyper_multicore::mega_moe_bf16_backward", mutates_args=())
def _backward(
    dy: Tensor, probs: Tensor, w1: Tensor, w2: Tensor, state: list[Tensor], handle: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute gradients using activations and routing state from the forward op."""
    dispatch, up, activation, mapping, groups, *offsets, schedule = state
    plan_tokens = int(schedule[0])
    executor = _executors[handle.item()]
    hidden = dy.reshape(-1, executor.hidden_size)
    resources = executor._get_execution_resources(hidden)
    plan = resources.plan_for_tokens(plan_tokens, hidden.device)
    invocation = SimpleNamespace(
        plan=plan, workspace=resources.workspace, weight_binding=None,
        source_rows=mapping.numel(), token_rows=hidden.shape[0],
        has_permutation=True, has_unpermute=True,
        topk_dtype=probs.dtype, needs_input_grad=(True,) * 8,
    )
    saved = _SavedBackwardState(
        dispatch, up, activation, _native_weight_operand(w1, plan), _native_weight_operand(w2, plan),
        groups, schedule[1].bool(), *offsets,
    )
    dx, dw1, dw2, dp = _backward_with_state(invocation, hidden, saved, (mapping, probs.float().contiguous()))
    return dx.reshape_as(dy), dp, dw1.to(w1.dtype), dw2.to(w2.dtype)


@_backward.register_fake
def _backward_fake(dy, probs, w1, w2, state, handle):
    del state, handle
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (dy, probs, w1, w2))


def _setup_context(ctx, inputs, output):
    _, _, probs, w1, w2, handle, _, _ = inputs
    _, state = output
    ctx.mark_non_differentiable(*state)
    ctx.save_for_backward(probs, w1, w2, handle, *state)


def _autograd_backward(ctx, dy, grad_state):
    del grad_state
    probs, w1, w2, handle, *state = ctx.saved_tensors
    dx, dp, dw1, dw2 = _backward(dy, probs, w1, w2, state, handle)
    return dx, None, dp, dw1, dw2, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)

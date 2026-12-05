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
"""CPU tests for non-reentrant checkpoint first-forward copy elision."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.utils.checkpoint import (
    CheckpointPolicy,
    DefaultDeviceType,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from hyper_multicore.diagnostics import MegaKernelDiagnostics
from hyper_multicore.diagnostics.common import session as diagnostic_session
from hyper_multicore.diagnostics.common.call import DiagnosticCall
from hyper_multicore.modules.mega_moe import checkpoint_hooks
from hyper_multicore.modules.mega_moe.backends.bf16 import autograd as bf16_autograd
from hyper_multicore.modules.mega_moe.backends.mxfp8 import execution as mx_execution
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.route import PreparedTopKRoute, RouteMetadata


@pytest.fixture(autouse=True)
def _cpu_checkpoint_device():
    """Keep CPU checkpoint tests independent of accelerator autocast defaults."""
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type("cpu")
    try:
        yield
    finally:
        DefaultDeviceType.set_device_type(previous)


def _fake_unpermute(rows: torch.Tensor, mapping: torch.Tensor, *, probs: torch.Tensor) -> torch.Tensor:
    """Weighted unpermute on CPU producing freshly owned token storage."""
    tokens, top_k = probs.shape
    gathered = rows.index_select(0, mapping.long()).reshape(tokens, top_k, rows.shape[1])
    return (gathered.float() * probs.unsqueeze(-1)).sum(dim=1).to(rows.dtype)


def _fake_unpermute_grad(
    expert_output: torch.Tensor,
    grad_output: torch.Tensor,
    mapping: torch.Tensor,
    probs: torch.Tensor,
    grad_tokens: torch.Tensor,
    grad_probs: torch.Tensor,
) -> None:
    """Reference CPU backward matching aclnnMoeTokenUnpermuteGrad."""
    tokens, top_k = probs.shape
    hidden = grad_output.shape[1]
    expanded_grad = grad_output.unsqueeze(1).expand(tokens, top_k, hidden)
    gathered_out = expert_output.index_select(0, mapping.long()).reshape(tokens, top_k, hidden)
    grad_probs.copy_((expanded_grad.float() * gathered_out.float()).sum(dim=-1))
    weighted = (expanded_grad.float() * probs.unsqueeze(-1)).reshape(-1, hidden).to(grad_tokens.dtype)
    grad_tokens[mapping.long()] = weighted


def _make_bf16_fixtures(dispatch_mode: str = "push", *, before_fc2: bool = False):
    """Build lightweight BF16 plan, workspace, route, and sentinel trackers."""
    spec = SimpleNamespace(
        apply_probs_before_fc2=before_fc2,
        hidden_size=4,
        intermediate_size=2,
        rank_id=0,
        ep_size=2,
        num_experts=4,
        local_num_tokens=2,
        plan_tokens=2,
        top_k=2,
        dispatch_mode=dispatch_mode,
        expert_weight_layout="EIO",
        auto_tokens=False,
    )
    plan = SimpleNamespace(
        spec=spec, reuse_backward_dispatch=False, weight_grad_dtype=None, event_counter_bytes=None,
    )
    for name in ("up_proj", "swiglu", "down_proj", "act_grad", "gate_grad",
                 "w1_grad", "w2_grad", "swiglu_grad"):
        setattr(plan, f"{name}_tiling", None)
    runtime = SimpleNamespace(normal_tensor=None, kernel_name="mega_moe", rank=0, parameter_count=16)
    bwd_runtime = SimpleNamespace(normal_tensor=None, kernel_name="mega_moe_grad", rank=0, parameter_count=20)
    plan.fwd_diagnostics = MegaKernelDiagnostics(runtime)
    plan.bwd_diagnostics = MegaKernelDiagnostics(bwd_runtime)
    plan.fwd_runtime_config = plan.bwd_runtime_config = None
    workspace = Mock(
        in_use=(dispatch_mode == "pull"),
        expert_capacity=16,
        expert_buffer=torch.empty(16, 4),
        source_buffer=torch.empty(8, 4),
        routed_buffer=torch.empty(8, 4),
        forward_event_counters=torch.empty(16),
        backward_event_counters=torch.empty(16),
        gmm_workspace=torch.empty(1),
        swiglu_grad_workspace=torch.empty(1),
    )
    if before_fc2:
        workspace.probabilities.return_value = SimpleNamespace(
            raw=torch.zeros(4, 16),
            slice=lambda n, gradient=False: torch.zeros(n),
        )
    workspace.release.side_effect = lambda *, stream=None: (
        workspace.expert_buffer.fill_(float("nan")),
        workspace.routed_buffer.fill_(float("nan")),
    )
    return spec, plan, workspace


def _run_bf16_case(
    dispatch_mode: str,
    *,
    use_checkpoint: bool = True,
    before_fc2: bool = False,
    retain_graph: bool = False,
    tokens: int = 2,
    extra_context=None,
    context_fn=None,
):
    """Execute BF16 forward/backward and record copy elision observations."""
    spec, plan, workspace = _make_bf16_fixtures(dispatch_mode, before_fc2=before_fc2)
    hidden = torch.full((tokens, 4), 2.0, requires_grad=True)
    probs = torch.full((tokens, 2), 0.5, requires_grad=True)
    ids = torch.zeros((tokens, 2), dtype=torch.int32)
    w1 = torch.ones((2, 4, 4), requires_grad=True)
    w2 = torch.ones((2, 2, 4), requires_grad=True)
    mapping = torch.arange(tokens * 2, dtype=torch.int32)
    capacity = max(tokens * 2, 1)
    metadata = RouteMetadata(
        *(torch.zeros(4, dtype=torch.int64) for _ in range(6)),
        group_list=torch.tensor([0, capacity]),
        expert_capacity=capacity,
    )
    prepared = PreparedTopKRoute(
        routed_tokens=hidden.detach().repeat_interleave(2, dim=0),
        unpermute_mapping=mapping,
        tokens_per_expert=torch.zeros(4, dtype=torch.int64),
        received_counts=torch.zeros(2, dtype=torch.int64),
        metadata=metadata,
    )
    records = {
        "unpermute_aliased_combine": [],
        "down_proj_tensors": [],
        "backward_dispatch_finite": [],
        "backward_expert_output_aliased": [],
    }

    def _forward_kernel(*args):
        dispatch, up_proj, activation, down_proj, combine = args[0], args[7], args[8], args[11], args[12]
        dispatch.fill_(3.0)
        up_proj.fill_(4.0)
        activation.fill_(5.0)
        down_proj.fill_(7.0)
        combine.fill_(6.0)
        records["down_proj_tensors"].append(down_proj)

    def _backward_kernel(*args):
        saved_dispatch = args[17]
        expected_dispatch = torch.full_like(saved_dispatch, 3.0)
        records["backward_dispatch_finite"].append(bool(torch.equal(saved_dispatch, expected_dispatch)))
        args[13].fill_(1.0)
        args[6].fill_(1.0)
        args[18].fill_(1.0)

    def _tracked_unpermute(rows, idx, *, probs):
        records["unpermute_aliased_combine"].append(
            rows.untyped_storage().data_ptr() == workspace.routed_buffer.untyped_storage().data_ptr()
        )
        return _fake_unpermute(rows, idx, probs=probs)

    def _tracked_unpermute_grad(expert_output, grad_output, idx, weights, grad_tokens, grad_probs):
        records["backward_expert_output_aliased"].append(
            expert_output.untyped_storage().data_ptr() == workspace.routed_buffer.untyped_storage().data_ptr()
        )
        assert torch.isfinite(expert_output).all()
        _fake_unpermute_grad(expert_output, grad_output, idx, weights, grad_tokens, grad_probs)

    def _permute_grad(grad, mapping_tensor, token_rows, top_k):
        del mapping_tensor
        return grad.reshape(token_rows, top_k, 4).sum(dim=1)

    fake_npu = SimpleNamespace(
        npu_moe_token_unpermute=_tracked_unpermute,
        npu_scatter_nd_update_=lambda dst, idx, src: dst,
    )

    def _invoke(x, weight1, weight2, weights):
        ctx_mgr = extra_context() if extra_context is not None else None
        if ctx_mgr is not None:
            with ctx_mgr:
                return bf16_autograd.execute_mega_moe_with_permutation(
                    x, ids, weight1, weight2, prepared, plan, workspace,
                    topk_weights=weights, workspace_claimed=(dispatch_mode == "pull"),
                )
        return bf16_autograd.execute_mega_moe_with_permutation(
            x, ids, weight1, weight2, prepared, plan, workspace,
            topk_weights=weights, workspace_claimed=(dispatch_mode == "pull"),
        )

    with (
        patch.object(bf16_autograd, "load_torch_npu", return_value=fake_npu),
        patch.object(bf16_autograd.multicore_ops, "mega_moe", side_effect=_forward_kernel),
        patch.object(bf16_autograd.multicore_ops, "mega_moe_with_diagnostic_buffer", side_effect=_forward_kernel),
        patch.object(bf16_autograd.multicore_ops, "mega_moe_grad", side_effect=_backward_kernel),
        patch.object(bf16_autograd.multicore_ops, "mega_moe_grad_with_diagnostic_buffer", side_effect=_backward_kernel),
        patch.object(bf16_autograd.multicore_ops, "mega_moe_unpermute_grad_out", side_effect=_tracked_unpermute_grad),
        patch.object(bf16_autograd.multicore_ops, "moe_token_permute_grad", side_effect=_permute_grad),
        patch.object(bf16_autograd.multicore_ops, "moe_token_permute_from_mapping_out"),
        patch.object(bf16_autograd.multicore_ops, "zero_empty_expert_gradients"),
    ):
        if use_checkpoint:
            kwargs = {"use_reentrant": False}
            if context_fn is not None:
                kwargs["context_fn"] = context_fn
            output = checkpoint(_invoke, hidden, w1, w2, probs, **kwargs)
        else:
            output = _invoke(hidden, w1, w2, probs)
        first_down_copied = bool(torch.equal(records["down_proj_tensors"][0], torch.full((capacity, 4), 3.0)))
        records["first_down_copied"] = first_down_copied
        assert output.untyped_storage().data_ptr() != workspace.routed_buffer.untyped_storage().data_ptr()
        if tokens:
            assert torch.isfinite(output).all()
        if retain_graph:
            output.sum().backward(retain_graph=True)
            first_grads = (hidden.grad.clone(), probs.grad.clone(), w1.grad.clone(), w2.grad.clone())
            for leaf in (hidden, probs, w1, w2):
                leaf.grad = None
            output.sum().backward()
            second_grads = (hidden.grad.clone(), probs.grad.clone(), w1.grad.clone(), w2.grad.clone())
            for first, second in zip(first_grads, second_grads):
                torch.testing.assert_close(first, second)
        else:
            output.sum().backward()
        if len(records["down_proj_tensors"]) > 1:
            records["recompute_down_copied"] = bool(
                torch.equal(records["down_proj_tensors"][1], torch.full((capacity, 4), 3.0))
            )
    return records, (hidden, probs, w1, w2), spec


@pytest.mark.parametrize("dispatch_mode", ["push", "pull"])
def test_bf16_non_reentrant_checkpoint_elides_first_forward_copies(dispatch_mode):
    """Skip combine clone (and push dispatch copy) on first forward, keep them on recompute."""
    records, leaves, _ = _run_bf16_case(dispatch_mode, use_checkpoint=True)
    assert records["unpermute_aliased_combine"] == [True, False]
    assert records["first_down_copied"] is False
    if dispatch_mode == "push":
        assert records["recompute_down_copied"] is True
    assert records["backward_dispatch_finite"] == [True]
    assert records["backward_expert_output_aliased"] == [False]
    assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in leaves)


def test_bf16_push_pre_fc2_elides_first_forward_dispatch_copy():
    """Pre-FC2 push skips the dispatch copy on first forward and keeps it on recompute."""
    records, _, _ = _run_bf16_case("push", use_checkpoint=True, before_fc2=True)
    assert records["first_down_copied"] is False
    assert records["recompute_down_copied"] is True
    assert records["backward_dispatch_finite"] == [True]


def test_bf16_retain_graph_recomputes_owned_storage_for_both_backwards():
    """Retained checkpoint graphs still regenerate owned tensors on every backward."""
    records, _, _ = _run_bf16_case("push", use_checkpoint=True, retain_graph=True)
    assert records["unpermute_aliased_combine"] == [True, False, False]
    assert records["first_down_copied"] is False
    assert records["recompute_down_copied"] is True
    assert records["backward_dispatch_finite"] == [True, True]


def test_bf16_ordinary_and_guarded_contexts_keep_owned_copies():
    """Ordinary forwards, custom hooks, SAC, debug mode, and tensor dump never elide copies."""
    ordinary, _, _ = _run_bf16_case("push", use_checkpoint=False)
    assert ordinary["unpermute_aliased_combine"] == [False]
    assert ordinary["first_down_copied"] is True

    nested, _, _ = _run_bf16_case(
        "push", use_checkpoint=True,
        extra_context=lambda: saved_tensors_hooks(lambda x: x, lambda x: x),
    )
    # The inner hook preserves saved tensors directly, so backward unpacks them without recompute.
    assert nested["unpermute_aliased_combine"] == [False]
    assert nested["first_down_copied"] is True

    sac, _, _ = _run_bf16_case(
        "push", use_checkpoint=True,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda *_, **__: CheckpointPolicy.PREFER_RECOMPUTE),
    )
    assert sac["unpermute_aliased_combine"] == [False, False]
    assert sac["first_down_copied"] is True

    from torch.utils.checkpoint import _CheckpointFrame, _checkpoint_hook  # pylint: disable=import-outside-toplevel

    debug_frame = _CheckpointFrame(lambda *_: None, False, lambda _e: None, None)
    with _checkpoint_hook(debug_frame):
        assert checkpoint_hooks.can_elide_checkpoint_forward_copies() is False

    custom_meta_frame = _CheckpointFrame(lambda *_: None, False, None, lambda t: (t.shape,))
    with _checkpoint_hook(custom_meta_frame):
        assert checkpoint_hooks.can_elide_checkpoint_forward_copies() is False


def test_bf16_tensor_dump_disables_elision_while_profiler_preserves_it():
    """Tensor dump keeps owned copies; profiler observes real elided execution."""
    fake_session = SimpleNamespace(
        is_capture_enabled=lambda: True,
        prepare_call=lambda ctx: DiagnosticCall(ctx.ordinary_arguments()),
    )
    try:
        diagnostic_session._activate_session("tensor_dump", fake_session)  # pylint: disable=protected-access
        dumped, _, _ = _run_bf16_case("push", use_checkpoint=True)
        assert dumped["unpermute_aliased_combine"] == [False, False]
        assert dumped["first_down_copied"] is True
    finally:
        diagnostic_session._reset_active_session_for_test()  # pylint: disable=protected-access

    try:
        diagnostic_session._activate_session("profiler", fake_session)  # pylint: disable=protected-access
        profiled, _, _ = _run_bf16_case("push", use_checkpoint=True)
        assert profiled["unpermute_aliased_combine"] == [True, False]
        assert profiled["first_down_copied"] is False
    finally:
        diagnostic_session._reset_active_session_for_test()  # pylint: disable=protected-access


def test_bf16_empty_tokens_and_alias_guard():
    """Zero-token ranks return independent empty storage and alias violations raise."""
    records, _, _ = _run_bf16_case("push", use_checkpoint=True, tokens=0)
    assert not records["unpermute_aliased_combine"]

    rows = torch.ones((4, 4))
    mapping = torch.arange(4, dtype=torch.int32)
    probs = torch.full((2, 2), 0.5)
    fake_npu = SimpleNamespace(npu_moe_token_unpermute=lambda x, _m, *, probs: x[:2])
    with patch.object(bf16_autograd, "load_torch_npu", return_value=fake_npu):
        with pytest.raises(RuntimeError, match="must not alias shared routed storage"):
            bf16_autograd._restore_weighted_output(  # pylint: disable=protected-access
                rows, mapping, probs, borrowed=True, hidden_size=4,
            )


def test_native_pack_hook_probe_preserves_refcount():
    """Fallback C probe path transfers one owned reference without leaking or underflowing."""
    sentinel = object()
    ctypes.pythonapi.Py_IncRef.argtypes = [ctypes.py_object]
    ctypes.pythonapi.Py_IncRef.restype = None

    def _fake_probe() -> int:
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(sentinel))
        return id(sentinel)

    before = sys.getrefcount(sentinel)
    with (
        patch.object(torch._C._autograd, "_top_saved_tensors_default_hooks", None, create=True),  # pylint: disable=protected-access
        patch.object(checkpoint_hooks, "_native_pack_hook_probe", return_value=_fake_probe),
    ):
        ctypes.pythonapi.Py_DecRef.argtypes = [ctypes.py_object]
        ctypes.pythonapi.Py_DecRef.restype = None
        for _ in range(32):
            resolved = checkpoint_hooks._active_pack_hook()  # pylint: disable=protected-access
            assert resolved is sentinel
            del resolved
    assert sys.getrefcount(sentinel) == before


def _make_mxfp8_root(shape):
    """Create one logical MXFP8 root parameter with physical row and column views."""
    e, m, n = shape
    root = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.col_scale = torch.empty((e, m // 64, n, 2), dtype=torch.uint8)
    root.row_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((e, m, n // 64, 2), dtype=torch.uint8)
    return root


@pytest.mark.parametrize("dispatch_mode", ["push", "pull"])
@pytest.mark.parametrize("nograd_no_clone", [True, False])
def test_mxfp8_non_reentrant_checkpoint_elides_first_forward_combine_clone(dispatch_mode, nograd_no_clone):
    """A5 MXFP8 skips combine clone on checkpoint first forward and clones on recompute."""
    hidden_size, intermediate_size, local_experts, tokens, top_k = 64, 64, 1, 2, 2
    rows = tokens * top_k
    shapes = ((local_experts, hidden_size, 2 * intermediate_size),
              (local_experts, intermediate_size, hidden_size))
    root1, root2 = _make_mxfp8_root(shapes[0]), _make_mxfp8_root(shapes[1])
    hidden = torch.full((tokens, hidden_size), 1.5, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.full((tokens, top_k), 0.5, dtype=torch.float32, requires_grad=True)
    mapping = torch.arange(rows, dtype=torch.int32)
    metadata = RouteMetadata(
        *(torch.zeros(4, dtype=torch.int64) for _ in range(6)),
        group_list=torch.tensor([rows]),
        expert_capacity=rows,
        plan_tokens=tokens,
    )
    route = PreparedTopKRoute(
        routed_tokens=hidden.detach().repeat_interleave(top_k, dim=0),
        unpermute_mapping=mapping,
        tokens_per_expert=torch.tensor([rows]),
        received_counts=torch.tensor([rows]),
        metadata=metadata,
    )
    spec = SimpleNamespace(
        dispatch_mode=dispatch_mode,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        local_experts=local_experts,
        top_k=top_k,
        partial_weight_grad_dtype="bfloat16",
    )
    workspace = Mock(
        expert_capacity=rows,
        expert_buffer=torch.empty((rows, hidden_size), dtype=torch.bfloat16),
        source_buffer=torch.empty((rows, hidden_size), dtype=torch.bfloat16),
        routed_buffer=torch.empty((rows, hidden_size), dtype=torch.bfloat16),
    )
    workspace.prepare_event_counters.return_value = torch.zeros(16, dtype=torch.uint8)
    workspace.release.side_effect = lambda: workspace.routed_buffer.fill_(float("nan"))
    runtime = SimpleNamespace(gmm=torch.zeros(1), quant=torch.zeros(1), runtime=torch.zeros(1), event_capacity=1)
    plan = SimpleNamespace(spec=spec, forward=runtime, backward=runtime)
    resources = SimpleNamespace(spec=spec, workspace=workspace, plan_for_capacity=lambda *_a, **_kw: plan)
    execution = mx_execution.MXFP8Execution(resources, nograd_no_clone=nograd_no_clone)

    unpermute_aliased = []
    backward_aliased = []

    def _fake_launch(buffers, rt, ev, plan_obj, direction="forward"):
        del rt, ev, plan_obj
        if direction == "forward":
            buffers[12].fill_(4.0)
        else:
            buffers[13].fill_(1.0)
            buffers[6].fill_(1.0)
            buffers[18].fill_(1.0)

    def _tracked_unpermute(x, idx, *, probs):
        unpermute_aliased.append(x.untyped_storage().data_ptr() == workspace.routed_buffer.untyped_storage().data_ptr())
        return _fake_unpermute(x, idx, probs=probs)

    def _tracked_unpermute_grad(expert_output, grad_output, idx, weights, grad_tokens, grad_probs):
        backward_aliased.append(
            expert_output.untyped_storage().data_ptr() == workspace.routed_buffer.untyped_storage().data_ptr()
        )
        assert torch.isfinite(expert_output).all()
        _fake_unpermute_grad(expert_output, grad_output, idx, weights, grad_tokens, grad_probs)

    def _invoke(x, w1, w2, weights):
        return execute_mxfp8_experts(x, w1, w2, route, weights, shapes, execution)

    with (
        patch.object(execution, "_launch", side_effect=_fake_launch),
        patch.object(mx_execution.torch_npu, "npu_moe_token_unpermute", side_effect=_tracked_unpermute),
        patch.object(mx_execution.multicore_ops, "mega_moe_unpermute_grad_out", side_effect=_tracked_unpermute_grad),
        patch.object(mx_execution.multicore_ops, "moe_token_permute_grad",
                     side_effect=lambda g, _m, t, k: g.reshape(t, k, hidden_size).sum(dim=1)),
    ):
        output = checkpoint(_invoke, hidden, root1, root2, probs, use_reentrant=False)
        assert output.untyped_storage().data_ptr() != workspace.routed_buffer.untyped_storage().data_ptr()
        assert torch.isfinite(output).all()
        output.sum().backward()

    assert unpermute_aliased == ([True, False] if nograd_no_clone else [False, False])
    assert backward_aliased == [False]
    assert hidden.grad is not None and probs.grad is not None
    assert root1.grad is not None and root2.grad is not None

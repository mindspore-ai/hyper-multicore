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
"""CPU storage-lifetime tests for the MegaMoe autograd bridge."""

import unittest
import weakref
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, PropertyMock, patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_multicore import MegaMoeExperts, MegaMoeRecomputeOptions
from hyper_multicore.diagnostics import MegaKernelDiagnostics
from hyper_multicore.modules.mega_moe.backends.bf16 import autograd as function_module
from hyper_multicore.modules.mega_moe.backends.bf16 import graph as graph_module
from hyper_multicore.modules.mega_moe.backends.bf16.autograd import _MegaMoeFunction
from hyper_multicore.modules.mega_moe.backends.graph import register_executor
from hyper_multicore.modules.mega_moe.indexed import fx
from hyper_multicore.modules.mega_moe.numerics import SiTUGLUParameters
from tests.common.mark_utils import arg_mark


# The private autograd bridge and saved execution buffers are the contracts under test.
class TestMegaMoeFunction(unittest.TestCase):
    """Exercise real autograd contexts with mocked communication and kernels."""

    # pylint: disable=protected-access

    def test_backward_drops_combine_before_scratch(self) -> None:
        """The checkpoint's Combine copy must not overlap backward intermediates."""
        ctx = SimpleNamespace(workspace=Mock(), weight_binding=None, has_frozen_bank=True,
                              plan=SimpleNamespace(spec=SimpleNamespace(apply_probs_before_fc2=False)))
        ctx.saved_tensors = tuple(torch.ones(1) for _ in range(18))
        ctx.joint_replay_proof = [ctx.saved_tensors[i].data_ptr() for i in (0, -4)]
        ctx.maybe_clear_saved_tensors = partial(delattr, ctx, "saved_tensors")
        combine = weakref.ref(ctx.saved_tensors[-4])

        def _stage(context, gradient, inputs):
            self.assertIs(context, ctx)
            self.assertIs(inputs[1], combine())
            return gradient, None

        def _allocate(*args, **kwargs):
            del args, kwargs
            self.assertIsNone(combine())
            raise RuntimeError("reached scratch allocation")

        with (
            patch.object(function_module, "_stage_backward_source", _stage),
            patch.object(function_module, "_prepare_backward_execution", _allocate),
            self.assertRaisesRegex(RuntimeError, "reached scratch allocation"),
        ):
            _MegaMoeFunction.backward(ctx, torch.ones(1))
        ctx.workspace.release.assert_called_once()

    def test_joint_replay_push_uses_only_the_leased_rows(self) -> None:
        """Use the SHMEM prefix for owned replay, preserving the ordinary Push path."""
        workspace = SimpleNamespace(routed_buffer=torch.full((8, 4), -1.0))
        spec = SimpleNamespace(dispatch_mode="push", apply_probs_before_fc2=False, hidden_size=4)
        ctx = SimpleNamespace(plan=SimpleNamespace(spec=spec), workspace=workspace, has_unpermute=True,
                              source_rows=4, topk_dtype=torch.float32, needs_input_grad=(True,) * 8)
        inputs = torch.arange(4), torch.full((4, 4), 2.0), torch.ones(4)

        def _write_gradient(output, dy, mapping, probs, rows, grad):
            del mapping, probs
            rows.copy_(output * dy)
            grad.fill_(3)

        with patch.object(function_module.multicore_ops, "mega_moe_unpermute_grad_out", _write_gradient):
            stage = function_module._stage_backward_source
            original, _ = stage(ctx, torch.ones(4, 4), inputs)
            self.assertNotEqual(original.data_ptr(), workspace.routed_buffer.data_ptr())
            ctx.joint_replay_proof = []
            rows, grad = stage(ctx, torch.ones(4, 4), inputs)
            self.assertEqual(rows.data_ptr(), workspace.routed_buffer.data_ptr())
            self.assertTrue(torch.equal(rows, original))
            self.assertTrue(torch.all(grad == 3))
            self.assertTrue(torch.all(workspace.routed_buffer[4:] == -1))
            ctx.source_rows = 0
            self.assertEqual(tuple(stage(ctx, rows[:0], inputs)[0].shape), (0, 4))

    def test_replay_uses_disjoint_storage_for_tokens_and_gradients(self):
        """Keep both borrowed tensors unmodified through the unpermute gradient."""
        received = torch.arange(20).reshape(5, 4)
        combined = torch.full((4, 4), 2.0)
        down = torch.zeros_like(received)
        workspace = SimpleNamespace(input_replay_buffer=received, routed_buffer=combined)
        execution = SimpleNamespace(dispatch=received, combine=combined,
                                    intermediates=SimpleNamespace(down_proj=down))
        spec = SimpleNamespace(dispatch_mode="push", apply_probs_before_fc2=False, hidden_size=4)
        ctx = SimpleNamespace(plan=SimpleNamespace(spec=spec), workspace=workspace, has_unpermute=True,
                              source_rows=4, topk_dtype=torch.float32, needs_input_grad=(True,) * 8)
        ticket = SimpleNamespace(replay=False)
        snapshot = function_module._push_snapshots
        snapshot(ctx, execution, 5, combined, ticket, workspace)
        ticket.replay = True
        saved, output = snapshot(ctx, execution, 5, combined, ticket, workspace)
        self.assertEqual(saved.data_ptr(), received.data_ptr())
        self.assertEqual(output.data_ptr(), combined.data_ptr())
        self.assertFalse(down.any())
        function_module._verify_joint_replay(ctx, (saved, output, None, None, None))
        self.assertIs(workspace.pending_replay, ctx.joint_replay_proof)
        with patch.object(function_module.multicore_ops, "mega_moe_unpermute_grad_out"):
            src, _ = function_module._stage_backward_source(
                ctx, torch.ones_like(output), (torch.arange(4), output, torch.ones(4)))
        self.assertNotEqual(src.data_ptr(), combined.data_ptr())

    def test_joint_deferred_copies_require_owned_replay(self) -> None:
        """A placeholder, wrong output or second unpack must never reach backward."""
        ctx, ticket = SimpleNamespace(), SimpleNamespace(replay=False)
        data = torch.arange(12).reshape(4, 3)
        output = data.clone()
        execution = SimpleNamespace(dispatch=data, intermediates=SimpleNamespace(down_proj=torch.zeros_like(data)))
        snapshots = function_module._push_snapshots
        verify = function_module._verify_joint_replay
        stub, other = snapshots(ctx, execution, 4, output, ticket)
        with self.assertRaises(RuntimeError):
            verify(ctx, (stub, other, None, None, None))
        with self.assertRaises(RuntimeError):
            snapshots(ctx, execution, 4, output, ticket)
        ticket.replay = True
        saved, owned = snapshots(ctx, execution, 4, output, ticket)
        self.assertTrue(torch.equal(data, saved))
        with self.assertRaises(RuntimeError):
            verify(ctx, (saved, owned.clone(), None, None, None))
        verify(ctx, (saved, owned, None, None, None))
        with self.assertRaises(RuntimeError):
            verify(ctx, (saved, owned, None, None, None))

    def test_joint_up_reuse_requires_last_backward(self) -> None:
        """Keep an independent buffer for retained graphs, diagnostics and incompatible shapes."""
        spec = SimpleNamespace(architecture=2201, dispatch_mode="push", apply_probs_before_fc2=False,
                               route_mode="bounded_device", intermediate_size=32,
                               activation_parameters=function_module.SwiGLUParameters())
        ctx = SimpleNamespace(has_frozen_bank=True, plan=SimpleNamespace(spec=spec))
        single_ctx = SimpleNamespace(has_frozen_bank=False, plan=SimpleNamespace(spec=spec))
        up = torch.empty(7, 64, dtype=torch.bfloat16)
        check = function_module._can_reuse_up_proj
        with torch.no_grad(), patch.object(function_module, "_last_backward", return_value=True) as last:
            self.assertTrue(check(ctx, up, up))
            self.assertTrue(check(single_ctx, up, up))
            self.assertFalse(check(ctx, up[:, :32], up))
            self.assertFalse(check(ctx, up, up.float()))
            with torch.enable_grad():
                self.assertFalse(check(ctx, up, up))
                self.assertFalse(check(single_ctx, up, up))
            with patch.object(function_module, "is_tensor_dump_active", return_value=True):
                self.assertFalse(check(ctx, up, up))
            for field, value in (("apply_probs_before_fc2", True), ("architecture", 3510),
                                 ("route_mode", "exact"), ("dispatch_mode", "pull")):
                with patch.object(spec, field, value):
                    self.assertFalse(check(ctx, up, up))
                    self.assertFalse(check(single_ctx, up, up))
            last.return_value = False
            self.assertFalse(check(ctx, up, up))
            self.assertFalse(check(single_ctx, up, up))
            last.return_value = True
            situ_spec = SimpleNamespace(architecture=2201, dispatch_mode="push", apply_probs_before_fc2=False,
                                        route_mode="bounded_device", intermediate_size=1408,
                                        activation_parameters=SiTUGLUParameters(beta=4, linear_beta=25, piecewise=True))
            situ_up = torch.empty(2, 2816, dtype=torch.bfloat16)
            self.assertTrue(check(SimpleNamespace(has_frozen_bank=False, plan=SimpleNamespace(spec=situ_spec)),
                                  situ_up, situ_up))
            other = SiTUGLUParameters(beta=3, linear_beta=25, piecewise=True)
            with patch.object(situ_spec, "activation_parameters", other):
                self.assertFalse(check(SimpleNamespace(plan=SimpleNamespace(spec=situ_spec)), situ_up, situ_up))
            situ_spec.intermediate_size = 1024
            self.assertFalse(check(SimpleNamespace(has_frozen_bank=False, plan=SimpleNamespace(spec=situ_spec)),
                                   torch.empty(2, 2048, dtype=torch.bfloat16),
                                   torch.empty(2, 2048, dtype=torch.bfloat16)))

    def test_block_fp8_fx_joint_graph(self):
        """Trace BF16 logical roots with no device kernel or dynamic routing during capture."""
        executor = Mock(precision="block_fp8", apply_probs_before_fc2=True, _planner=None, num_experts=2)
        executor._resource_group.specification = {
            "dispatch_mode": "pull",
            "token_reduction": "expert_order_fp32",
        }
        executor._fx_id, executor._fx_handle = register_executor(executor)

        def _joint(x, ids, scores, up, down):
            y = MegaMoeExperts.forward_fx(executor, x, ids, scores, expert_weights=(up.mT, down.mT))
            return y, torch.autograd.grad(y.sum(), (x, scores, up, down))

        x, up, down = [torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)
                       for shape in ((4, 64), (2, 256, 64), (2, 64, 128))]
        for replay, count in ((True, 13), (False, 18)):
            with self.subTest(recompute=replay):
                executor._resource_group.specification["recompute"] = SimpleNamespace(
                    permute=replay, activation=replay,
                )
                graph = make_fx(_joint, tracing_mode="symbolic")(
                    x, torch.zeros(4, 1, dtype=torch.int32), torch.ones(4, 1, requires_grad=True), up, down,
                )
                ops = torch.ops.hyper_multicore
                forward, = [n for n in graph.graph.nodes if n.target == ops.mega_moe_block_fp8_forward.default]
                backward, = [n for n in graph.graph.nodes if n.target == ops.mega_moe_block_fp8_backward.default]
                self.assertEqual(len(backward.args[-1]), count)
                for tensor in backward.args[-1]:
                    self.assertIs(tensor.args[0].args[0], forward)

    def test_block_fp8_fx_reuses_route_and_up(self):
        """Backward must use the exact route and W13 produced by the single forward."""
        executor = Mock(precision="block_fp8", apply_probs_before_fc2=True, _planner=None, num_experts=2)
        for indexed in (True, False):
            with self.subTest(indexed=indexed):
                self._check_block_backward(executor, indexed)

    def _check_block_backward(self, executor: Mock, indexed: bool) -> None:
        """Check indexed replay and retained columns after transport fallback."""
        replay = SimpleNamespace(permute=indexed, activation=indexed)
        executor._resource_group.specification = {"recompute": replay, "dispatch_mode": "pull",
                                                  "token_reduction": "default"}
        executor._fx_id, executor._fx_handle = register_executor(executor)
        executor.reset_mock()
        resources = executor._get_execution_resources.return_value
        plan = resources.plan_for_capacity.return_value
        plan.spec = SimpleNamespace(recompute=replay, local_num_tokens=8, receive_capacity=16,
                                    fuse_token_permute=indexed)
        x, w1, w2 = [torch.ones(shape, requires_grad=True) for shape in ((4, 8), (2, 8, 8), (2, 4, 8))]
        probs = torch.ones(4, 1, requires_grad=True)
        ids = torch.zeros(4, 1, dtype=torch.int32)
        prepared = SimpleNamespace(physical=(None, None))
        executor._prepare_invocation.return_value = nullcontext((x, prepared, resources, Mock()))
        up = torch.randn(6, 8)
        packed = torch.arange(14).view(7, 2)
        records = (torch.arange(6, dtype=torch.int32), torch.randn(6))
        if not indexed:
            records = ()
        columns = (torch.randn(6, 8), torch.ones(2), torch.randn(6, 4), torch.ones(3))
        origin = torch.randn(6, 4)
        saved = (*columns, up, torch.empty(0), probs, torch.arange(4), *packed, origin, *records)
        with patch.object(fx, "_quantize", side_effect=lambda w: w), \
                patch.object(fx, "_operands", return_value=(None, None)), \
                patch.object(fx, "MXFP8Execution") as execution:
            kernel = execution.return_value
            kernel.forward.return_value = SimpleNamespace(
                output=x.detach().clone(), saved_tensors=saved, metadata=SimpleNamespace(plan=plan, source_rows=4),
            )
            kernel.backward.return_value = (*[torch.ones_like(t) for t in (x, probs, w1, w2)], None)
            y = fx.forward_fx(executor, x, ids, probs, (w1, w2))
            packed.fill_(-1)
            y.sum().backward()
        executor._prepare_invocation.assert_called_once()
        kernel.forward.assert_called_once()
        kernel.backward.assert_called_once()
        resources.plan_for_capacity.assert_called_once_with(16, x.device, tokens=8)
        restored = kernel.backward.call_args.args[1]
        self.assertEqual(restored[4].data_ptr(), up.data_ptr())
        torch.testing.assert_close(torch.stack(restored[8:15]), torch.arange(14).view(7, 2))
        self.assertEqual(len(restored), 16 + len(records))
        if indexed:
            torch.testing.assert_close(restored[-2:], records)
        else:
            torch.testing.assert_close(restored[:4], columns)
            torch.testing.assert_close(restored[15], origin)

    def test_fx_backward_consumes_forward_state(self) -> None:
        """The joint graph has one forward and its state flows into the native backward."""
        executor = Mock(precision="bf16", hidden_size=8, intermediate_size=4, num_experts=2, local_experts=2)
        executor._resource_group.specification = {
            "graph_kind": "classic",
            "recompute": SimpleNamespace(activation=False, permute=False),
        }
        executor._fx_id, executor._fx_handle = register_executor(executor)
        ids = torch.zeros(4, 1, dtype=torch.long)

        def _joint(hidden, ids, probs, w1, w2):
            output = MegaMoeExperts.forward_fx(executor, hidden, ids, probs, expert_weights=(w1, w2))
            return output, torch.autograd.grad(output.sum(), (hidden, probs, w1, w2))

        hidden, probs, w1, w2 = [
            torch.empty(shape, requires_grad=True) for shape in ((4, 8), (4, 1), (2, 8, 8), (2, 8, 4))
        ]
        traced = make_fx(_joint, tracing_mode="symbolic")(hidden, ids, probs, w1, w2)
        ops = torch.ops.hyper_multicore
        forward, = [node for node in traced.graph.nodes if node.target == ops.mega_moe_bf16_forward.default]
        backward, = [node for node in traced.graph.nodes if node.target == ops.mega_moe_bf16_backward.default]
        state = backward.args[4]
        self.assertEqual(len(state), 12)
        for tensor in state:
            self.assertIs(tensor.args[0].args[0], forward)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_fx_backward_restores_expert_activity_with_route_descriptors(self) -> None:
        """Pass the same backward state layout to the eager and FX kernel launch."""
        executor = Mock(hidden_size=8)
        _, handle = register_executor(executor)
        hidden = torch.empty(4, 8)
        probs = torch.empty(4, 1)
        weights = (torch.empty(2, 8, 8), torch.empty(2, 8, 4))
        dispatch, up, act = (torch.empty(4, width) for width in (8, 8, 4))
        mapping = torch.arange(4, dtype=torch.int32)
        groups = torch.tensor([2, 4], dtype=torch.int64)
        offsets = [torch.full((2,), idx, dtype=torch.int64) for idx in range(6)]
        gradients = tuple(torch.empty_like(x) for x in (hidden, *weights, probs))
        for is_active in (False, True):
            schedule = torch.tensor([4, int(is_active)], dtype=torch.int64)
            state = [dispatch, up, act, mapping, groups, *offsets, schedule]
            with (self.subTest(is_active=is_active),
                  patch.object(graph_module, "_native_weight_operand", side_effect=lambda weight, _: weight),
                  patch.object(graph_module, "_backward_with_state", return_value=gradients) as launch):
                graph_module._backward(hidden, probs, *weights, state, handle)
            saved = launch.call_args.args[2]
            self.assertIs(saved.group_list, groups)
            self.assertEqual(saved.all_experts_active.dtype, torch.bool)
            self.assertEqual(saved.all_experts_active.item(), is_active)
            self.assertIs(saved.dispatch_src_off, offsets[0])
            self.assertIs(saved.combine_size, offsets[-1])

    def test_plan_stream_identity_preserves_registration(self) -> None:
        """Register plan storage without requesting a queue-draining stream handle."""
        device = Mock(type="npu")
        forward, backward, tiling, diagnostic = [Mock(spec=torch.Tensor) for _ in range(4)]
        for tensor in (forward, backward, tiling, diagnostic):
            tensor.device = device
        plan = function_module.MegaMoePlan(
            spec=None, forward_graph=None, event_counter_bytes=4096,
            fwd_diagnostics=SimpleNamespace(runtime_config_tensor=forward),
            up_proj_tiling=tiling, swiglu_tiling=None, down_proj_tiling=None,
            backward_graph=None, bwd_diagnostics=SimpleNamespace(runtime_config_tensor=backward),
            act_grad_tiling=None, gate_grad_tiling=None, w1_grad_tiling=None,
            w2_grad_tiling=None, swiglu_grad_tiling=None,
        )
        first = SimpleNamespace(stream_id=10)
        same = SimpleNamespace(stream_id=10)
        other = SimpleNamespace(stream_id=20)
        plan.record_stream(forward, stream=first)
        plan.record_stream(backward, stream=same)
        plan.record_stream(diagnostic, stream=same)
        plan.record_stream(forward, stream=other)
        for tensor in (forward, backward, tiling):
            self.assertEqual([entry.args[0] for entry in tensor.record_stream.call_args_list], [first, other])
        diagnostic.record_stream.assert_called_once_with(same)


    def test_ragged_pull_uses_reserved_source_prefix(self) -> None:
        """Forward and backward retain SHMEM addresses while exposing only actual rows."""
        buffer = torch.full((256, 4), float("nan"))
        workspace = SimpleNamespace(source_buffer=buffer)
        spec = SimpleNamespace(apply_probs_before_fc2=False, dispatch_mode="pull", hidden_size=4)
        rows = torch.arange(12).reshape(3, 4).float()
        dispatch, source = function_module._dispatch_and_source(spec, workspace, rows, 7)
        self.assertEqual(tuple(dispatch.shape), (7, 4))
        self.assertEqual(source.data_ptr(), buffer.data_ptr())
        torch.testing.assert_close(source, rows)
        self.assertTrue(torch.isnan(buffer[3:]).all())
        context = SimpleNamespace(plan=SimpleNamespace(spec=spec), workspace=workspace,
                                  source_rows=3, has_unpermute=False)
        staged, probabilities = function_module._stage_backward_source(context, rows + 1, ())
        torch.testing.assert_close(staged, rows + 1)
        self.assertIsNone(probabilities)
        context.source_rows = 0
        context.has_unpermute = True
        context.needs_input_grad = (False,) * 7 + (True,)
        context.topk_dtype = torch.float32
        with patch.object(function_module.multicore_ops, "mega_moe_unpermute_grad_out") as unpermute:
            empty, gradient = function_module._stage_backward_source(
                context, rows[:0], (torch.empty(0, dtype=torch.int32), rows[:0], torch.empty(0, 2)))
        unpermute.assert_not_called()
        self.assertEqual(tuple(empty.shape), (0, 4))
        self.assertEqual(tuple(gradient.shape), (0, 2))
        self.assertEqual(function_module._native_source(empty).data_ptr(), buffer.data_ptr())

    def test_empty_native_source_preserves_symmetric_storage(self) -> None:
        """Empty pull ranks must retain the symmetric base used to address remote ranks."""
        storage = torch.arange(32).reshape(8, 4)
        empty_source = storage[:0]
        native_source = function_module._native_source(empty_source)
        self.assertEqual(native_source.data_ptr(), storage.data_ptr())
        torch.testing.assert_close(native_source, storage[:1])
        self.assertEqual(tuple(empty_source.shape), (0, 4))
        ordinary_empty = torch.empty(0, 4)
        placeholder = function_module._native_source(ordinary_empty)
        self.assertEqual(tuple(placeholder.shape), (1, 4))
        self.assertNotEqual(placeholder.data_ptr(), 0)

    def test_fp32_weight_views_preserve_shape_and_native_storage(self) -> None:
        """Both EIO transposed inputs and EOI roots reach GMM in contiguous BF16."""
        w = torch.randn(2, 6, 4)
        for layout, weight in [("EOI", w), ("EIO", w.transpose(1, 2))]:
            plan = SimpleNamespace(spec=SimpleNamespace(expert_weight_layout=layout))
            operand = function_module._native_weight_operand(weight, plan)
            self.assertTrue(operand.is_contiguous())
            torch.testing.assert_close(operand, weight.bfloat16(), atol=0, rtol=0)

    def test_fp32_conversion_runs_after_claim_and_releases_workspace_on_failure(self) -> None:
        """A failed conversion must not leave a Push workspace leased."""
        spec = SimpleNamespace(hidden_size=8, top_k=1, apply_probs_before_fc2=False, auto_tokens=True)
        plan, workspace = SimpleNamespace(spec=spec), Mock()
        weight = Mock(dtype=torch.float32)
        weight.bfloat16.side_effect = RuntimeError("failed to cast expert weights")
        with self.assertRaisesRegex(RuntimeError, "failed to cast"):
            _MegaMoeFunction.forward(Mock(), torch.empty(4, 8), weight, weight, Mock(), plan,
                                     workspace, None, None, False)
        workspace.claim.assert_called_once_with()
        workspace.release.assert_called_once_with(stream=workspace.lease_stream)

    def test_eoi_weight_operands_and_gradients_keep_contiguous_layout(self) -> None:
        """Native EOI operands and gradients already match the parameter storage layout."""
        spec = SimpleNamespace(
            expert_weight_layout="EOI",
            local_experts=2,
            hidden_size=4,
            intermediate_size=3,
        )
        plan = SimpleNamespace(spec=spec)
        gate_up = torch.empty(2, 6, 4, dtype=torch.bfloat16)
        down = torch.empty(2, 4, 3, dtype=torch.bfloat16)
        self.assertIs(function_module._native_weight_operand(gate_up, plan), gate_up)
        self.assertIs(function_module._native_weight_operand(down, plan), down)

        gradients = function_module._allocate_backward_intermediates(
            spec,
            8,
            torch.empty(8, 4),
            gate_up,
            down,
        )
        for weight, gradient in ((gate_up, gradients.grad_weight1), (down, gradients.grad_weight2)):
            self.assertEqual(gradient.shape, weight.shape,
                             msg=f"Gradient shape: expected={weight.shape}, actual={gradient.shape}")
            self.assertEqual(gradient.stride(), weight.stride(),
                             msg=f"Gradient stride: expected={weight.stride()}, actual={gradient.stride()}")
            self.assertEqual(torch.count_nonzero(gradient).item(), 0,
                             msg=f"Empty-expert gradients: expected=0, actual={gradient}")


    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_fp32_weight_gradients_preserve_activation_dtype(self) -> None:
        """Keep partial dW unquantized without promoting activation scratch."""
        spec = SimpleNamespace(hidden_size=4, intermediate_size=3)
        for shapes in (((2, 4, 6), (2, 3, 4)), ((2, 6, 4), (2, 4, 3))):
            with self.subTest(shapes=shapes):
                weights = tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in shapes)
                gradients = function_module._allocate_backward_intermediates(
                    spec, 8, torch.empty(8, 4, dtype=torch.bfloat16), *weights,
                    weight_grad_dtype=torch.float32)
                for weight, gradient in zip(weights, (gradients.grad_weight1, gradients.grad_weight2)):
                    self.assertEqual(gradient.shape, weight.shape)
                    self.assertEqual(gradient.dtype, torch.float32)
                    self.assertEqual(torch.count_nonzero(gradient).item(), 0)
                for value in (gradients.act_grad, gradients.swiglu_grad, gradients.gate_dx):
                    self.assertEqual(value.dtype, torch.bfloat16)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_backward_unpacks_saved_tensors_once(self) -> None:
        """Feature: MegaKernel diagnostics.
        Description: Checkpoint unpack hooks must only be consumed once per backward call.
        Expectation: Backward unpacks saved tensors once.
        """
        tensors = tuple(torch.ones(1) for _ in range(14))
        context = Mock(replay_capacity=None, joint_replay_proof=None)
        context.weight_binding = None
        context.has_unpermute = False
        context.needs_input_grad = (False,) * 9
        gradient = torch.ones(1)
        context.plan.spec.dispatch_mode = "push"
        context.plan.spec.apply_probs_before_fc2 = False
        execution = function_module._BackwardExecution(
            dispatch=torch.ones(1), grad_x=torch.ones(1), event_counters=Mock(),
            gmm_workspace=None, swiglu_workspace=None,
            intermediates=function_module._BackwardIntermediates(*(torch.ones(1) for _ in range(5))),
        )
        with (
            patch.object(type(context), "saved_tensors", create=True,
                         new_callable=PropertyMock, side_effect=[tensors, RuntimeError("duplicate unpack")]) as unpack,
            patch.object(function_module, "_prepare_backward_execution", return_value=execution),
            patch.object(function_module, "_launch_backward_kernel"),
            patch.object(function_module, "_restore_input_gradient", return_value=gradient) as restore,
            patch.object(function_module, "_release_completed_graph"),
        ):
            result = _MegaMoeFunction.backward(context, gradient)
        unpack.assert_called_once_with()
        restore.assert_called_once_with(context, execution.grad_x, tensors[13:])
        self.assertIs(result[0], gradient)
        self.assertIs(result[1], execution.intermediates.grad_weight1)
        self.assertIs(result[2], execution.intermediates.grad_weight2)
        context.workspace.release.assert_called_once_with(stream=context.workspace.lease_stream)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_deferred_backward_keeps_local_owned_storage_after_workspace_reuse(self) -> None:
        """Feature: Deferred backward storage.
        Description: Reuse the workspace between deferred forward and backward.
        Expectation: Backward retains its own local tensors.
        """
        self._check_deferred_backward(permuted=False)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_permutation_gradient_consumes_workspace_before_release(self) -> None:
        """Feature: Deferred backward storage.
        Description: Run the permutation gradient while tracking workspace release.
        Expectation: Consume the receive buffer before releasing its lease.
        """
        self._check_deferred_backward(permuted=True)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_frozen_tokens_do_not_launch_a_permutation_gradient(self) -> None:
        """Feature: Deferred backward storage.
        Description: Backpropagate with frozen token activations.
        Expectation: Skip the token permutation gradient.
        """
        self._check_deferred_backward(permuted=True, input_grad=False)

    def test_dynamic_tokens_restore_each_deferred_forward_length(self) -> None:
        """Use per-call token counts despite later forwards reusing a larger source buffer."""
        self._check_deferred_backward(permuted=True, vary_tokens=True)

    def test_non_reentrant_checkpoint_unpacks_saved_tensors_once(self) -> None:
        """Checkpoint recomputation must not fail when backward reads its permutation state."""
        # CPU-only inputs must not select an installed accelerator for autocast replay.
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        for permuted in (False, True):
            with self.subTest(permuted=permuted):
                self._check_deferred_backward(permuted=permuted, replay=True)

    def _check_deferred_forward(
        self, source: Any, weight1: Any, weight2: Any, route: Any, plan: Any, workspace: Any,
        down_pointers: list[int],
        *, permuted: bool, vary_tokens: bool, replay: bool,
    ) -> Any:
        """Run one forward and check that its autograd storage survives workspace reuse."""
        tokens = source.shape[0]
        if permuted:
            ids = torch.tensor([[0, 1]] * tokens, dtype=torch.int32)
            mapping = (torch.arange(tokens * 2, dtype=torch.int32) if vary_tokens
                       else torch.tensor([0, 2, 1, 3], dtype=torch.int32))

            def operation(values: Any, first: Any, second: Any, *, route: Any = route) -> Any:
                """Bind the test inputs to the current prepared route."""
                prepared = SimpleNamespace(
                    routed_tokens=values.detach().repeat_interleave(2, dim=0),
                    metadata=route, unpermute_mapping=mapping, forward_preparation=None,
                )
                return function_module.execute_mega_moe_with_permutation(
                    values, ids, first, second, prepared, plan, workspace,
                )
        else:
            operation = partial(function_module.execute_mega_moe, route=route, plan=plan, workspace=workspace)
        if replay:
            # Only the recomputed route has an empty expert; backward must use its activity.
            active = replace(route, all_experts_active=True,
                             group_list=route.group_list.new_tensor([1, route.expert_capacity]))
            routes = iter((active if route.expert_capacity > 1 else route, route))
            output = checkpoint(lambda *weights: operation(*weights, route=next(routes)),
                                source, weight1, weight2, use_reentrant=False)
        else:
            output = operation(source, weight1, weight2)
        if not replay:
            saved = output.grad_fn.saved_tensors
            self.assertEqual(len(saved), 14 if permuted and source.requires_grad else 13)
            self.assertEqual(saved[0].data_ptr(), down_pointers[-1])
            self.assertNotEqual(saved[0].data_ptr(), workspace.expert_buffer.data_ptr())
            self.assertEqual(saved[0].untyped_storage().nbytes(), route.expert_capacity * 4 * source.element_size())
        self.assertEqual(tuple(output.shape), (tokens * 2 if permuted else 4, 4))
        return output

    def _check_deferred_backward(self, *, permuted: bool, input_grad: bool = True,
                                vary_tokens: bool = False, replay: bool = False) -> None:
        """Exercise delayed backward with an optional input permutation boundary."""
        spec = SimpleNamespace(recompute=MegaMoeRecomputeOptions(), apply_probs_before_fc2=False,
                               hidden_size=4, intermediate_size=2, rank_id=0,
                               ep_size=2, num_experts=4, local_num_tokens=2, top_k=2,
                               dispatch_mode="push", expert_weight_layout="EIO", auto_tokens=False)
        plan = SimpleNamespace(
            spec=spec, reuse_backward_dispatch=False, weight_grad_dtype=None, event_counter_bytes=None,
        )
        for name in ("up_proj", "swiglu", "down_proj", "act_grad", "gate_grad",
                     "w1_grad", "w2_grad", "swiglu_grad"):
            setattr(plan, f"{name}_tiling", None)
        runtime = SimpleNamespace(runtime_config_tensor=None, kernel_name="mega_moe", rank=0)
        plan.fwd_diagnostics = MegaKernelDiagnostics(runtime)
        plan.bwd_diagnostics = MegaKernelDiagnostics(runtime)
        plan.fwd_runtime_config_tensor = plan.bwd_runtime_config_tensor = None
        workspace = Mock(
            expert_capacity=128,
            expert_buffer=torch.empty(128, 4),
            routed_buffer=torch.empty(8 if vary_tokens else 4, 4),
            forward_event_counters=torch.empty(16),
            backward_event_counters=torch.empty(16),
            gmm_workspace=torch.empty(1),
            swiglu_grad_workspace=torch.empty(1),
        )
        weight1 = torch.ones(2, 4, 4, requires_grad=True)
        weight2 = torch.ones(2, 2, 4, requires_grad=True)
        down_pointers = []
        backward_capacities = []

        def release_workspace(*, stream: Any = None) -> None:
            """Make accidental reads after the lease immediately observable."""
            self.assertIs(stream, workspace.lease_stream)
            workspace.expert_buffer.fill_(float("nan"))
            workspace.routed_buffer.fill_(float("nan"))

        workspace.release.side_effect = release_workspace

        def permutation_gradient(grad: Any, mapping: Any, token_rows: int, top_k: int) -> Any:
            """Require direct consumption of shared rows and return owned token rows."""
            self.assertEqual(grad.data_ptr(), workspace.routed_buffer.data_ptr())
            expected_rows = (1, 3, 2, 4)[int(grad[0, 0]) - 1] if vary_tokens else 2
            self.assertEqual((token_rows, top_k), (expected_rows, 2))
            self.assertEqual(grad.shape[0], token_rows * top_k)
            self.assertEqual(mapping.tolist(), list(range(token_rows * 2)) if vary_tokens else [0, 2, 1, 3])
            self.assertTrue(torch.isfinite(grad).all())
            return grad.reshape(token_rows, top_k, 4).sum(dim=1)

        def forward_kernel(*args: Any) -> None:
            """Fill every output with a call-specific sentinel."""
            dispatch, source = args[0], args[2]
            up_proj, activation, down_proj, combine = args[7], args[8], args[11], args[12]
            tag = source[0, 0].item()
            capacity = up_proj.shape[0]
            self.assertEqual(tuple(down_proj.shape), (capacity, 4))
            self.assertEqual(tuple(activation.shape), (capacity, 2))
            self.assertEqual(tuple(dispatch.shape), (128, 4))
            dispatch.fill_(tag)
            up_proj.fill_(tag + 10)
            activation.fill_(tag + 20)
            down_proj.fill_(tag + 30)
            combine.fill_(tag + 40)
            down_pointers.append(down_proj.data_ptr())

        def backward_kernel(*args: Any) -> None:
            """Check saved values before emulating the in-place gradient outputs."""
            saved_dispatch = args[17]
            capacity = saved_dispatch.shape[0]
            backward_capacities.append(capacity)
            tag = saved_dispatch[0, 0].item()
            self.assertTrue(torch.equal(saved_dispatch, torch.full_like(saved_dispatch, tag)))
            self.assertTrue(torch.equal(args[9], torch.full_like(args[9], tag + 10)))
            self.assertTrue(torch.equal(args[5], torch.full_like(args[5], tag + 20)))
            for tensor, width in ((args[8], 2), (args[10], 4), (args[12], 4)):
                self.assertEqual(tuple(tensor.shape), (capacity, width))
            self.assertEqual(tuple(args[13].shape), (8 if vary_tokens else 4, 4))
            self.assertEqual(torch.count_nonzero(args[6][0]).item(), 0)
            self.assertEqual(torch.count_nonzero(args[18][0]).item(), 0)
            args[13].fill_(tag)
            args[6].fill_(tag)
            args[18].fill_(tag)

        def zero_cold(first: torch.Tensor, second: torch.Tensor, groups: torch.Tensor) -> None:
            """Clear expert gradient slices whose cumulative token counts are unchanged."""
            previous = 0
            for expert, end in enumerate(groups.tolist()):
                if end == previous:
                    first[expert].zero_()
                    second[expert].zero_()
                previous = end

        capacities = (7, 2, 1, 5)
        outputs = []
        sources = []
        with (
            patch.object(function_module.multicore_ops, "zero_empty_expert_gradients", side_effect=zero_cold),
            patch.object(MegaKernelDiagnostics, "launch",
                         side_effect=AssertionError("ordinary path must bypass launch")),
            patch.object(
                function_module.multicore_ops,
                "mega_moe",
                side_effect=forward_kernel,
            ),
            patch.object(
                function_module.multicore_ops,
                "mega_moe_grad",
                side_effect=backward_kernel,
            ),
             patch.object(function_module.multicore_ops, "moe_token_permute_grad",
                          side_effect=permutation_gradient) as mock_permutation,
        ):
            for tag, capacity in enumerate(capacities, start=1):
                tokens = (1, 3, 2, 4)[tag - 1] if vary_tokens else 2
                source = torch.full((tokens if permuted else 4, 4), float(tag), requires_grad=input_grad)
                route = function_module.RouteMetadata(
                    *(torch.zeros(4, dtype=torch.int64) for _ in range(6)),
                    group_list=torch.tensor([0, capacity]), expert_capacity=capacity)
                output = self._check_deferred_forward(
                    source, weight1, weight2, route, plan, workspace, down_pointers,
                    permuted=permuted, vary_tokens=vary_tokens, replay=replay,
                )
                outputs.append(output)
                sources.append(source)
            for tag in range(len(outputs), 0, -1):
                self.assertTrue(torch.equal(outputs[tag - 1], torch.full_like(outputs[tag - 1], float(tag + 40))))
                outputs[tag - 1].sum().backward()
                source = sources[tag - 1]
                expected = torch.full_like(source, float(tag * (2 if permuted else 1)))
                if input_grad:
                    self.assertTrue(torch.equal(source.grad, expected))
                else:
                    self.assertIsNone(source.grad)
        self.assertTrue(torch.equal(weight1.grad, torch.full_like(weight1, 10.0)))
        self.assertTrue(torch.equal(weight2.grad, torch.full_like(weight2, 10.0)))
        self.assertEqual(mock_permutation.call_count, len(outputs) if permuted and input_grad else 0)
        self.assertEqual(backward_capacities, list(reversed(capacities)))
        self.assertEqual(workspace.claim.call_count, 12 if replay else 8)
        self.assertEqual(workspace.release.call_count, 12 if replay else 8)


if __name__ == "__main__":
    unittest.main()

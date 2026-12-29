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
"""Unit tests for MegaMoe route preparation."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, PropertyMock, patch

import torch

from hyper_multicore.modules.mega_moe import route as route_module
from hyper_multicore.modules.mega_moe.hot_replica.device_route import DevicePlacement
from hyper_multicore.modules.mega_moe.route import (
    _HOST_DESCRIPTOR_MAX_COUNTS,
    _HOST_ROUTE_CACHE_ENTRIES,
    _HostRouteCache,
    _INVALID_WEIGHT_MASK,
    _ROUTE_CACHE_REPROBE_STEPS,
    _RouteHeaderCache,
    _cache_host_route,
    _can_stage_pull,
    _compute_route_metadata,
    _dynamic_header,
    _dynamic_route_metadata,
    _dynamic_summary,
    _expert_capacity,
    _host_route_metadata,
    _prepare_dynamic_route,
    _publish_staged_pull,
    _read_cached_route,
    _read_dynamic_route,
    _resolve_counts,
    _upload_route_tensor,
    _validate_dynamic_rows,
    prepare_topk_route,
)
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from tests.common.mark_utils import arg_mark


class TestMegaMoeRoute(unittest.TestCase):
    """Validate trusted Router counts and bounded capacity without hardware."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_push_capacity_override(self) -> None:
        """Restrict only the current invocation and retain the physical workspace size."""
        spec = SimpleNamespace(ep_size=16, rank_id=0, hidden_size=128, route_mode="bounded",
                               device_route_token_bound=256, max_receive_rows=4096,
                               fuse_token_permute=False, dispatch_mode="push")
        placement = SimpleNamespace(route_spec=spec, parent=Mock())
        placement.parent.route_spec.return_value.receive_capacity = 4096
        planner = Mock(width=2)

        def geometry(limit: int | None = None) -> tuple:
            """Run the device-independent sizing phase without allocating a workspace."""
            # pylint: disable-next=protected-access
            return DevicePlacement._plan_geometry(placement, planner, None, False, False, None, limit=limit)[-1]

        sizes = geometry(2048)
        self.assertEqual((sizes.capacity, sizes.maximum), (2048, 4096))
        planner.prepare.assert_called_with(None, 0, 128, False, limit=2048)
        for bound, fused, mode in ((0, False, "push"), (4097, False, "push"),
                                   (2048, True, "push"), (2048, False, "pull")):
            spec.fuse_token_permute, spec.dispatch_mode = fused, mode
            with self.assertRaisesRegex(ValueError, "receive bound"):
                geometry(bound)
        spec.dispatch_mode = "push"
        self.assertEqual(geometry().capacity, 4096)
        planner.prepare.assert_called_with(None, 0, 128, False, limit=None)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_packed_route_requires_a_known_capacity_and_scratch_fit(self) -> None:
        """Keep the generic route available for unknown devices and preserve the scratch limit."""
        spec = replace(self._spec(ep_size=2), num_experts=16, hidden_size=1)
        wire = torch.arange(32, dtype=torch.int32).reshape(2, 16)
        counts, received = wire[0], wire[:, :8].contiguous()
        expected = _compute_route_metadata(counts, wire, received, spec, 128)
        packed = (torch.zeros(136, dtype=torch.int64), torch.zeros(64, dtype=torch.int32))
        for capacity in (None, 764, 768):
            with (
                self.subTest(capacity=capacity),
                patch.object(torch.Tensor, "device", new_callable=PropertyMock,
                             return_value=SimpleNamespace(type="npu", index=0)),
                patch.object(route_module, "device_ub_bytes", return_value=capacity),
                patch.object(route_module.multicore_ops, "route_offsets", return_value=packed) as native,
            ):
                actual = _compute_route_metadata(counts, wire, received, spec, 128)
            if capacity == 768:
                native.assert_called_once_with(wire, spec.rank_id, capacity, spec.hidden_size)
            else:
                native.assert_not_called()
                self.assertEqual(actual.expert_capacity, expected.expert_capacity)
                torch.testing.assert_close(actual.dispatch_src_off, expected.dispatch_src_off, rtol=0, atol=0)
                torch.testing.assert_close(actual.group_list, expected.group_list, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_weight_error_converges_through_existing_route_header(self) -> None:
        """Reject an invalid weight on one or every rank before route publication."""
        spec = replace(self._spec(ep_size=2), auto_tokens=True)
        valid = [0, 2, 15, 4, 0, 2, 4]
        invalid = [0, 2, _INVALID_WEIGHT_MASK, 4, 0, 2, 4]
        for rows in ((valid, invalid), (invalid, valid), (invalid, invalid)):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "expert weights"):
                _validate_dynamic_rows(list(rows), spec)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_automatic_route_grows_before_writing_pull_source(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: One count exchange establishes capacity before a pull view can reference SHMEM.
        Expectation: Count agreement precedes growth and every pull write uses the new source buffer.
        """
        for mode in ("push", "pull"):
            with self.subTest(mode=mode):
                self._automatic_route_grows_before_writing_source(mode)

    def _automatic_route_grows_before_writing_source(self, mode: str) -> None:
        """Check one transport with callbacks bound outside the test loop."""
        spec = replace(self._spec(ep_size=2), auto_tokens=True, dispatch_mode=mode)
        hidden = torch.randn(257, 4)
        ids = torch.tensor([[0, 1]] * 257, dtype=torch.int32)
        weights = torch.ones(257, 2)
        payload = torch.tensor([[0, 257, 15, 257, 257, 0, 0], [0, 0, 15, 0, 0, 0, 0]])
        workspace = Mock(in_use=False, source_buffer=None)
        order = []

        def gather(output: Any, _: Any, **_kwargs: Any) -> Mock:
            """Record completion before permitting the capacity callback."""
            output.copy_(payload.flatten())
            return Mock(wait=lambda: order.append("wait"))

        def grow(tokens: int, received: int) -> None:
            """Install the larger source allocation only after count agreement."""
            self.assertEqual(order, ["wait"] if mode == "pull" else ["permute", "wait"])
            self.assertEqual((tokens, received), (384, 514))
            workspace.source_buffer = torch.empty(tokens * 2, 4)
            workspace.in_use = True
            order.append("grow")

        def permute(*args: Any) -> tuple:
            """Observe the new allocation rather than an invalidated old view."""
            self.assertEqual(order, ["wait", "grow"] if mode == "pull" else [])
            order.append("permute")
            output = args[2] if mode == "pull" else hidden.repeat_interleave(2, dim=0)
            return output, torch.arange(514, dtype=torch.int32)

        with (
            patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather) as exchange,
            patch.object(route_module, "_permute_topk_input", side_effect=permute),
            patch.object(route_module, "_permute_topk_input_out", side_effect=permute),
        ):
            route = prepare_topk_route(hidden, ids, weights, spec, None, workspace,
                                       autograd_mask=15, prepare_workspace=grow)
        self.assertEqual(exchange.call_count, 1)
        self.assertEqual(order, ["wait", "grow", "permute"] if mode == "pull" else ["permute", "wait", "grow"])
        self.assertEqual(tuple(route.routed_tokens.shape), (514, 4))
        self.assertEqual(route.metadata.expert_capacity, 514)


    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_invalid_automatic_pull_route_never_allocates_or_writes_source(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: All ranks reject inconsistent participation before the allocation callback can run.
        Expectation: Invalid peers cannot trigger capacity allocation or a pull source write.
        """
        spec = replace(self._spec(ep_size=2), auto_tokens=True, dispatch_mode="pull")
        hidden, ids, weights = torch.ones(1, 4), torch.tensor([[0, 1]], dtype=torch.int32), torch.ones(1, 2)
        payload = torch.tensor([[0, 1, 15, 1, 1, 0, 0], [0, 1, 0, 1, 1, 0, 0]])

        def gather(output: Any, _: Any, **_kwargs: Any) -> Mock:
            """Inject a peer that chose incompatible autograd participation."""
            output.copy_(payload.flatten())
            return Mock()

        callback = Mock()
        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
              patch.object(route_module, "_permute_topk_input_out") as permute,
              self.assertRaisesRegex(RuntimeError, "autograd participation")):
            prepare_topk_route(hidden, ids, weights, spec, None, prepare_workspace=callback)
        callback.assert_not_called()
        permute.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_staged_pull_publishes_only_after_capacity_agreement(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: Ordinary permutation may overlap agreement while SHMEM writes use the committed allocation.
        Expectation: The old source stays untouched and publication uses the newly committed allocation.
        """
        spec = replace(self._spec(ep_size=2), auto_tokens=True, dispatch_mode="pull")
        hidden = torch.randn(257, 4)
        ids = torch.tensor([[0, 1]] * 257, dtype=torch.int32)
        wire = torch.tensor([[0, 257, 15, 257, 257, 0, 0], [0, 0, 15, 0, 0, 0, 0]])
        old_buffer = torch.zeros(1, 4)
        workspace = SimpleNamespace(in_use=False, source_buffer=old_buffer, route_cache=None,
                                    route_header_cache=None)
        order = []
        staged = hidden.repeat_interleave(2, dim=0)
        original_publish = _publish_staged_pull

        def gather(output: torch.Tensor, _: torch.Tensor, **_kwargs: object) -> Mock:
            """Complete agreement after ordinary-memory permutation was submitted."""
            output.copy_(wire.flatten())
            return Mock(wait=lambda: order.append("wait"))

        def stage(*_args: object) -> tuple:
            """Keep the old SHMEM allocation untouched before agreement."""
            self.assertEqual(order, [])
            self.assertFalse(workspace.in_use)
            order.append("stage")
            return staged, torch.arange(514, dtype=torch.int32)

        def grow(tokens: int, received: int) -> None:
            """Replace the undersized allocation after collective validation."""
            self.assertEqual(order, ["stage", "wait"])
            self.assertEqual((tokens, received), (384, 514))
            workspace.source_buffer = torch.empty(tokens * 2, 4)
            workspace.in_use = True
            order.append("grow")

        def publish(*args: object) -> tuple:
            """Copy into the newly committed source buffer with its lease held."""
            self.assertEqual(order, ["stage", "wait", "grow"])
            order.append("publish")
            return original_publish(*args)

        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
              patch.object(route_module, "_can_stage_pull", return_value=True),
              patch.object(route_module, "_permute_topk_input", side_effect=stage),
              patch.object(route_module, "_permute_topk_input_out") as direct,
              patch.object(route_module, "_publish_staged_pull", side_effect=publish)):
            prepared = prepare_topk_route(hidden, ids, torch.ones(257, 2), spec, None, workspace,
                                          autograd_mask=15, prepare_workspace=grow)
        self.assertEqual(order, ["stage", "wait", "grow", "publish"])
        direct.assert_not_called()
        self.assertEqual(prepared.routed_tokens.data_ptr(), workspace.source_buffer.data_ptr())
        torch.testing.assert_close(prepared.routed_tokens, staged, rtol=0, atol=0)
        torch.testing.assert_close(old_buffer, torch.zeros_like(old_buffer), rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_small_pull_staging_keeps_collective_rejection_ahead_of_publication(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: A failing peer may discard ordinary staging but must never publish to SHMEM.
        Expectation: A bad peer prevents capacity changes and every SHMEM publication.
        """
        spec = replace(self._spec(ep_size=2), auto_tokens=True, dispatch_mode="pull")
        hidden, ids = torch.ones(1, 4), torch.tensor([[0, 1]], dtype=torch.int32)
        wire = torch.tensor([[0, 1, 15, 1, 1, 0, 0], [0, 1, 0, 1, 1, 0, 0]])

        def gather(output: torch.Tensor, _: torch.Tensor, **_kwargs: object) -> Mock:
            """Inject an incompatible peer mask through the real wire-validation path."""
            output.copy_(wire.flatten())
            return Mock()

        grow = Mock()
        workspace = SimpleNamespace(in_use=False, source_buffer=None, route_header_cache=None)
        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
              patch.object(route_module, "_can_stage_pull", return_value=True),
              patch.object(route_module, "_permute_topk_input", return_value=(hidden, ids.flatten())) as stage,
              patch.object(route_module, "_publish_staged_pull") as publish,
              self.assertRaisesRegex(RuntimeError, "autograd participation")):
            prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                               autograd_mask=15, prepare_workspace=grow)
        stage.assert_called_once()
        grow.assert_not_called()
        publish.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_pull_staging_is_limited_by_actual_tensor_bytes(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: Limit temporary Top-K expansion by bytes across hidden sizes and token counts.
        Expectation: Only automatic NPU Pull inputs within the byte budget use staging.
        """
        spec = replace(self._spec(ep_size=2), auto_tokens=True, dispatch_mode="pull", top_k=8)
        for tokens, expected in ((256, True), (512, True), (1024, False), (4096, False)):
            tensor = SimpleNamespace(device=SimpleNamespace(type="npu"), numel=lambda tokens=tokens: tokens * 5120,
                                     element_size=lambda: 2)
            with self.subTest(tokens=tokens):
                self.assertEqual(_can_stage_pull(tensor, spec), expected)


    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_dynamic_ragged_counts_preserve_exact_round_trip_intervals(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Include an empty source receiving work and a source with an empty destination.
        Expectation: Source and destination intervals describe only the actual routed token rows.
        """
        counts = torch.tensor([[0, 0, 0, 0], [3, 1, 2, 0]], dtype=torch.int64)
        header = torch.tensor([[0, 0, 15], [0, 3, 15]], dtype=torch.int64)
        payload = torch.cat((header, counts), dim=1)
        for rank in range(2):
            spec = replace(self._spec(ep_size=2, rank_id=rank), max_local_num_tokens=257)
            summary = _dynamic_summary(payload, spec)
            self.assertEqual((summary.capacity, summary.plan_tokens), (4, 128) if rank == 0 else (2, 128))
            self.assertEqual(summary.maximum, 4)
            self.assertEqual(summary.all_experts_active, rank == 0)
            received = counts[:, rank * 2:rank * 2 + 2]
            meta = _compute_route_metadata(counts[rank], counts, received, spec, summary.capacity)
            self.assertEqual(meta.dispatch_src_off.tolist(), [0, 0, 0, 0] if rank == 0 else [0, 3, 4, 6])
            self.assertEqual(meta.group_list.tolist(), [3, 4] if rank == 0 else [2, 2])
            self.assertEqual(int(meta.dispatch_size.sum()), 0 if rank == 0 else 6)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_dynamic_invalid_calls_fail_on_every_rank(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Reject over-limit tokens, inconsistent gradients/counts, and receive overflow together.
        Expectation: Each rank rejects invalid source lengths, counts and participation.
        """
        valid = torch.tensor([[0, 1, 15, 1, 1, 0, 0], [0, 2, 15, 2, 2, 0, 0]], dtype=torch.int64)
        for column, value, message in ((0, 1, "token capacity"), (1, 258, "token capacity"),
                                       (2, 0, "autograd participation"), (3, 9, "counts")):
            invalid = valid.clone()
            invalid[1, column] = value
            for rank in range(2):
                spec = replace(self._spec(ep_size=2, rank_id=rank), max_local_num_tokens=257)
                with self.subTest(column=column, rank=rank), self.assertRaisesRegex(RuntimeError, message):
                    _dynamic_summary(invalid, spec)
        spec = replace(self._spec(ep_size=2), max_local_num_tokens=257, receive_capacity=4)
        self.assertEqual(_dynamic_summary(valid, spec)[2], 6)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_empty_dynamic_route_keeps_autograd_without_native_permute(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Zero logical rows remain empty, including router and expert gradient connections.
        Expectation: Empty outputs retain gradients while native permutation is skipped.
        """
        spec = replace(self._spec(), max_local_num_tokens=128)
        hidden = torch.empty(0, 4, requires_grad=True)
        ids = torch.empty(0, 2, dtype=torch.int32)
        weights = torch.empty(0, 2, requires_grad=True)
        with patch.object(route_module, "load_torch_npu") as backend:
            route = prepare_topk_route(hidden, ids, weights, spec, None, autograd_mask=15)
        backend.assert_not_called()
        self.assertEqual(route.routed_tokens.shape[0], 0)
        self.assertEqual(route.metadata.expert_capacity, 1)
        self.assertEqual(route.metadata.plan_tokens, 128)
        output = route_module.restore_topk_output(hidden, route.unpermute_mapping, weights)
        output.sum().backward()
        self.assertEqual(tuple(hidden.grad.shape), (0, 4))
        self.assertEqual(tuple(weights.grad.shape), (0, 2))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_dynamic_gather_keeps_variable_payload_without_token_padding(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: A rank with 129 tokens shares a 256 plan with an empty peer using one gather.
        Expectation: One count exchange preserves actual rows without padding source tensors.
        """
        spec = replace(self._spec(ep_size=2), max_local_num_tokens=257)
        hidden = torch.randn(129, 4)
        ids = torch.tensor([[0, 1]] * 129, dtype=torch.int32)
        weights = torch.ones(129, 2)
        spec = replace(spec, receive_capacity=512, local_num_tokens=384)
        payload = torch.tensor([[0, 129, 15, 129, 129, 0, 0], [0, 0, 15, 0, 0, 0, 0]])

        def gather(output: Any, value: Any, **kwargs: Any) -> Mock:
            """Emulate one asynchronous count exchange."""
            self.assertEqual(value[:3].tolist(), [0, 129, 15])
            self.assertTrue(kwargs["async_op"])
            output.copy_(payload.flatten())
            return Mock()

        with (
            patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
            patch.object(route_module, "_permute_topk_input",
                         return_value=(hidden.repeat_interleave(2, dim=0), torch.arange(258))) as permute,
        ):
            route = prepare_topk_route(hidden, ids, weights, spec, None, autograd_mask=15)
        self.assertIs(permute.call_args.args[0], hidden)
        self.assertEqual(tuple(route.routed_tokens.shape), (258, 4))
        self.assertEqual(route.metadata.plan_tokens, 256)
        self.assertEqual(route.metadata.local_num_tokens, 129)

    @staticmethod
    def _spec(
        *,
        ep_size: int = 1,
        rank_id: int = 0,
        initial_capacity_factor: float | None = None,
        receive_capacity: int = 128,
    ) -> MegaMoeSpec:
        """Build a small CPU-only route specification."""
        return MegaMoeSpec(
            local_num_tokens=2,
            hidden_size=4,
            intermediate_size=2,
            num_experts=4,
            top_k=2,
            initial_capacity_factor=initial_capacity_factor,
            receive_capacity=receive_capacity,
            ep_size=ep_size,
            ep_group=None,
            rank_id=rank_id,
            num_cube_cores=24,
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_router_counts_are_reused_or_computed_only_when_omitted(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Reuse supplied counts and compute a histogram only when omitted.
        Expectation: Trusted contiguous INT32 counts are reused and omitted counts are computed.
        """
        spec = self._spec()
        flat_ids = torch.tensor([0, 1, 1, 3], dtype=torch.int32)
        supplied_counts = torch.tensor([4, 0, 0, 0], dtype=torch.int32)

        with (patch.object(torch, "bincount") as mock_bincount,
              patch.object(torch, "histc") as mock_histc):
            supplied = _resolve_counts(flat_ids, supplied_counts, spec)

        mock_bincount.assert_not_called()
        mock_histc.assert_not_called()
        self.assertIs(supplied, supplied_counts)
        computed = _resolve_counts(flat_ids, None, spec)
        expected = torch.tensor([1, 2, 0, 1], dtype=torch.int32)
        self.assertTrue(
            torch.equal(computed, expected),
            f"computed counts mismatch: expected={expected}, got={computed}",
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_large_npu_histogram_accumulates_exact_integer_counts(self) -> None:
        """Drop the invalid bin and preserve the low bit of a large count."""
        spec = replace(self._spec(ep_size=1), auto_tokens=True)
        limit = 2**24
        flat_ids = Mock(device=SimpleNamespace(type="npu"))
        flat_ids.numel.return_value = limit + 2
        flat_ids.split.return_value = (Mock(), Mock())
        chunks = (torch.tensor([limit, 0, 0, 0, 0], dtype=torch.float32),
                  torch.tensor([1, 0, 0, 0, 1], dtype=torch.float32))
        with patch.object(torch, "histc", side_effect=chunks) as histc:
            counts = _resolve_counts(flat_ids, None, spec)

        flat_ids.split.assert_called_once_with(limit)
        self.assertEqual(histc.call_count, len(chunks))
        torch.testing.assert_close(counts, torch.tensor([limit + 1, 0, 0, 0], dtype=torch.int32))
        self.assertTrue(counts.is_contiguous())

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_async_count_gather_overlaps_permute_and_builds_metadata(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Wait after permutation and derive every native offset from counts.
        Expectation: Permutation overlaps the count exchange and pull mappings retain their own storage.
        """
        spec = self._spec(ep_size=2, rank_id=1)
        hidden_states = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        topk_weights = torch.full((2, 2), 0.5, dtype=torch.float32)
        supplied_counts = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
        global_counts = torch.tensor(
            [[1, 2, 3, 4], [5, 6, 7, 8]],
            dtype=torch.int32,
        )
        routed_tokens = hidden_states.repeat_interleave(2, dim=0)
        unpermute_mapping = torch.arange(4, dtype=torch.int32)
        events = []
        workspace = Mock()
        workspace.wait_for_reuse.side_effect = lambda: events.append("reuse")
        work = Mock()
        work.wait.side_effect = lambda: events.append("wait")

        def gather_counts(output: Any, input_tensor: Any, **kwargs: Any) -> Any:
            """Populate the mocked rank-major gather output."""
            self.assertIs(input_tensor, supplied_counts)
            self.assertTrue(kwargs["async_op"])
            events.append("gather")
            output.copy_(global_counts.reshape(-1))
            return work

        def permute_input(
            input_hidden_states: Any,
            input_topk_ids: Any,
        ) -> tuple[Any, Any]:
            """Record the mocked payload permutation launch."""
            self.assertIs(input_hidden_states, hidden_states)
            self.assertIs(input_topk_ids, topk_ids)
            events.append("permute")
            return routed_tokens, unpermute_mapping

        with (
            patch.object(
                route_module.dist,
                "all_gather_into_tensor",
                side_effect=gather_counts,
            ) as mock_gather,
            patch.object(
                route_module,
                "_permute_topk_input",
                side_effect=permute_input,
            ),
        ):
            route = prepare_topk_route(
                hidden_states,
                topk_ids,
                topk_weights,
                spec,
                supplied_counts,
                workspace=workspace,
            )

        self.assertEqual(events, ["reuse", "gather", "permute", "wait"])
        self.assertTrue(mock_gather.call_args.kwargs["async_op"])
        self.assertIs(route.routed_tokens, routed_tokens)
        self.assertIs(route.unpermute_mapping, unpermute_mapping)
        self.assertTrue(
            torch.equal(
                route.received_counts,
                torch.tensor([[3, 4], [7, 8]], dtype=torch.int32),
            )
        )
        metadata = route.metadata
        self.assertTrue(
            torch.equal(metadata.dispatch_src_off, torch.tensor([0, 5, 11, 18]))
        )
        self.assertTrue(
            torch.equal(metadata.dispatch_target_off, torch.tensor([1, 8, 3, 14]))
        )
        self.assertTrue(torch.equal(metadata.dispatch_size, supplied_counts))
        self.assertTrue(
            torch.equal(metadata.combine_src_off, torch.tensor([0, 10, 3, 14]))
        )
        self.assertTrue(
            torch.equal(metadata.combine_target_off, torch.tensor([3, 6, 11, 18]))
        )
        self.assertTrue(torch.equal(metadata.combine_size, torch.tensor([3, 4, 7, 8])))
        self.assertTrue(torch.equal(metadata.group_list, torch.tensor([10, 22])))
        self.assertEqual(metadata.expert_capacity, 22)
        self.assertEqual((spec.dispatch_split, spec.combine_split, spec.swiglu_split), (128, 128, 128))
        events.clear()
        workspace.in_use, workspace.source_buffer = True, torch.empty_like(routed_tokens)
        workspace.wait_for_reuse.reset_mock()
        pull_spec = replace(spec, dispatch_mode="pull")

        def _permute_out(tokens, indices, output, mapping):
            self.assertIs(tokens, hidden_states)
            self.assertIs(output, workspace.source_buffer)
            self.assertTrue(indices.is_contiguous())
            self.assertEqual(mapping.dtype, torch.int32)
            events.append("permute-out")
            output.copy_(routed_tokens)
            mapping.copy_(unpermute_mapping)

        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather_counts) as gather,
              patch.object(route_module.multicore_ops, "moe_token_permute_out", side_effect=_permute_out),
              patch.object(route_module, "_permute_topk_input") as allocating):
            first, pull = [prepare_topk_route(hidden_states, topk_ids.T.contiguous().T, topk_weights,
                                              pull_spec, supplied_counts, workspace) for _ in range(2)]
            self.assertIs(pull.routed_tokens, workspace.source_buffer)
            self.assertNotEqual(first.unpermute_mapping.data_ptr(), pull.unpermute_mapping.data_ptr())
            torch.testing.assert_close(first.unpermute_mapping, unpermute_mapping)
            for active, source in ((False, workspace.source_buffer), (True, None)):
                workspace.in_use, workspace.source_buffer = active, source
                gather.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "initialized, claimed workspace"):
                    prepare_topk_route(hidden_states, topk_ids, topk_weights, pull_spec, supplied_counts, workspace)
                gather.assert_not_called()
        allocating.assert_not_called()
        workspace.wait_for_reuse.assert_not_called()
        self.assertEqual(events, ["gather", "permute-out", "wait"] * 2)
        self.assertEqual(pull.metadata.dispatch_src_off.tolist(), [3, 6, 11, 18])
        self.assertEqual(pull.metadata.dispatch_target_off.tolist(), [0, 10, 3, 14])
        self.assertEqual(pull.metadata.dispatch_size.tolist(), [3, 4, 7, 8])
        self.assertEqual(pull.maximum_received_slots, 22)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_local_capacity_tracks_routes_below_source_size_and_empty_ranks(self) -> None:
        """Feature: MegaMoe route preparation.

        Description: Shrink destination intermediates independently of source or SHMEM size.
        Expectation: Each rank uses its actual destination load with non-null storage for empty destinations.
        """
        spec = self._spec(ep_size=2, receive_capacity=256)
        routes = (
            ([[1, 1, 1, 1], [1, 1, 1, 1]], (4, 4)),
            ([[2, 1, 1, 0], [2, 1, 1, 0]], (6, 2)),
            ([[2, 2, 0, 0], [2, 2, 0, 0]], (8, 1)),
            ([[0, 0, 2, 2], [0, 0, 2, 2]], (1, 8)),
        )
        for counts, capacities in routes:
            for rank, expected in enumerate(capacities):
                with self.subTest(counts=counts, rank=rank):
                    rank_spec = replace(spec, rank_id=rank)
                    actual = _expert_capacity(torch.tensor(counts, dtype=torch.int32), rank_spec)
                    self.assertEqual(actual, (expected, max(capacities)))
                    self.assertEqual(rank_spec.receive_capacity, 256)
                    self.assertEqual(rank_spec.routed_slots, 4)


class TestMegaMoeDynamicMetadata(unittest.TestCase):
    """Keep dynamic validation and the native count ABI independent of count-table policy."""

    @staticmethod
    def _spec(experts: int = 24, rank: int = 0, automatic: bool = True) -> MegaMoeSpec:
        """Construct a four-rank CPU specification without a process group."""
        return MegaMoeSpec(
            local_num_tokens=512,
            hidden_size=16,
            intermediate_size=8,
            num_experts=experts,
            top_k=2,
            initial_capacity_factor=None,
            receive_capacity=512,
            ep_size=4,
            ep_group=None,
            rank_id=rank,
            num_cube_cores=24,
            auto_tokens=automatic,
            max_local_num_tokens=None if automatic else 512,
        )

    @staticmethod
    def _payload(experts: int, dtype: torch.dtype) -> torch.Tensor:
        """Generate distinct Top-K histograms including an empty source."""
        rows = []
        for rank, tokens in enumerate((0, 1, 129, 257)):
            ids = (torch.arange(tokens * 2) + rank * 3) % experts
            counts = torch.bincount(ids, minlength=experts)
            rows.append([0, tokens, 31, *counts.tolist()])
        return torch.tensor(rows, dtype=dtype)

    @staticmethod
    def _reference(payload: torch.Tensor, spec: MegaMoeSpec) -> tuple[int, int, int, bool]:
        """Use tensor reductions to independently check the Host list implementation."""
        counts = payload[:, 3:]
        loads = counts.reshape(spec.ep_size, spec.ep_size, spec.local_experts).sum((0, 2))
        maximum_tokens = int(payload[:, 1].max())
        schedule = max(128, (maximum_tokens + 127) // 128 * 128)
        first = spec.rank_id * spec.local_experts
        incoming = counts[:, first:first + spec.local_experts].sum(0)
        return max(1, int(loads[spec.rank_id])), schedule, int(loads.max()), bool((incoming > 0).all())

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential"
    )
    def test_host_and_device_summary_policies_match_exact_route_counts(self) -> None:
        """Feature: dynamic count summary.

        Description: Cross table sizes, integer widths, transports and empty-source ranks.
        Expectation: Every policy preserves destination loads, aligned schedules and expert activity.
        """
        for experts in (24, 256, 260, 512, 1024, 2048):
            for dtype in (torch.int32, torch.int64):
                payload = self._payload(experts, dtype)
                for rank in range(4):
                    spec = self._spec(experts, rank)
                    with self.subTest(experts=experts, dtype=dtype, rank=rank):
                        self.assertEqual(
                            _read_dynamic_route(payload, spec)[0], self._reference(payload, spec)
                        )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential"
    )
    def test_large_summary_never_copies_the_complete_count_table_to_host(self) -> None:
        """Feature: bounded summary transfer.

        Description: Prohibit raw readback for a count matrix above the Host policy limit.
        Expectation: Device reduction reads back a compact summary with the same results.
        """
        payload = self._payload(2048, torch.int64)
        spec = self._spec(2048)
        expected = self._reference(payload, spec)
        original = torch.Tensor.tolist

        def tolist(tensor: torch.Tensor) -> list:
            """Distinguish a full-table transfer from the compact device summary."""
            if tensor is payload:
                raise AssertionError(f"large raw count table copied to Host: shape={tuple(tensor.shape)}")
            return original(tensor)

        with patch.object(torch.Tensor, "tolist", tolist):
            self.assertEqual(_read_dynamic_route(payload, spec)[0], expected)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential"
    )
    def test_summary_validation_remains_collective_for_both_table_policies(self) -> None:
        """Feature: distributed dynamic validation.

        Description: Inject native overflow, mixed gradients and invalid histogram values.
        Expectation: Small and large tables reject invalid metadata on every rank.
        """
        for experts in (24, 2048):
            valid = self._payload(experts, torch.int64)
            for column, value, message in ((0, 1, "INT32"), (2, 0, "autograd participation"), (3, -1, "counts")):
                invalid = valid.clone()
                invalid[1, column] = value
                for rank in range(4):
                    with self.subTest(experts=experts, column=column, rank=rank):
                        with self.assertRaisesRegex(RuntimeError, message):
                            _read_dynamic_route(invalid, self._spec(experts, rank))
            invalid = valid.clone()
            invalid[1, 1] = 2**31
            invalid[1, 3:] = 0
            invalid[1, 3:5] = 2**31
            with self.assertRaisesRegex(RuntimeError, "INT32"):
                _read_dynamic_route(invalid, self._spec(experts))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential"
    )
    def test_host_descriptors_match_independent_tensor_prefixes(self) -> None:
        """Feature: packed native route descriptors.

        Description: Compare every field across empty sources, uneven counts and both transports.
        Expectation: INT64 offsets, INT32 sizes and cumulative expert loads match tensor scans exactly.
        """
        for ep in (1, 2, 4, 8, 16):
            for dtype in (torch.int32, torch.int64):
                for local in (2, 6, 64):
                    experts = ep * local
                    generator = torch.Generator().manual_seed(experts)
                    counts = torch.randint(0, 1024, (ep, experts), dtype=dtype, generator=generator)
                    counts[0] = 0
                    raw = torch.cat((torch.zeros(ep, 3, dtype=torch.int32), counts), dim=1).tolist()
                    for rank in range(ep):
                        for mode in ("push", "pull"):
                            spec = replace(self._spec(experts), ep_size=ep, rank_id=rank, dispatch_mode=mode)
                            received = counts[:, rank * local : (rank + 1) * local].contiguous()
                            expected = _compute_route_metadata(counts[rank], counts, received, spec, 32768)
                            actual = _host_route_metadata(raw, spec, 32768, torch.device("cpu"))
                            with self.subTest(ep=ep, local=local, rank=rank, mode=mode):
                                for field, value in vars(expected).items():
                                    if field in ("_elements", "all_experts_active"):
                                        continue
                                    observed = getattr(actual, field)
                                    if isinstance(value, torch.Tensor):
                                        expected_dtype = torch.int32 if field.endswith("size") else torch.int64
                                        self.assertEqual(value.dtype, expected_dtype)
                                        torch.testing.assert_close(observed, value, rtol=0, atol=0)
                                        self.assertTrue(observed.is_contiguous())
                                        offset = observed.data_ptr() - observed.untyped_storage().data_ptr()
                                        self.assertEqual(offset % 512, 0)
                                    else:
                                        self.assertEqual(observed, value)

                            self.assertEqual(actual.all_experts_active, bool((received.sum(0) > 0).all()))
                            for field, value in vars(expected.for_kernel(spec.hidden_size)).items():
                                if isinstance(value, torch.Tensor):
                                    torch.testing.assert_close(
                                        getattr(actual.for_kernel(spec.hidden_size), field), value, rtol=0, atol=0)


    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_cached_routes_reuse_descriptors_but_permute_current_ids(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: Reuse metadata for unchanged histograms while consuming each call's token assignments.
        Expectation: Identical tables reuse descriptors, changed tables replace them, and token mappings stay
        current.
        """
        for mode in ("push", "pull"):
            for experts in (24, 384):
                with self.subTest(mode=mode, experts=experts):
                    self._check_cached_route_permutations(mode, experts)

    def _check_cached_route_permutations(self, mode: str, experts: int) -> None:
        """Exercise descriptor hits and replacement with an independent tensor-prefix oracle."""
        spec = replace(self._spec(experts, rank=1), dispatch_mode=mode)
        hidden = torch.ones(1, 16)
        ids = torch.tensor([[3, 4]], dtype=torch.int32)
        probabilities = torch.ones(1, 2)
        payload = self._payload(experts, torch.int32)
        workspace = SimpleNamespace(route_cache=None, in_use=True, source_buffer=torch.empty(1024, 16),
                                    wait_for_reuse=lambda *, stream=None: None)
        observed_ids = []

        def gather(output: torch.Tensor, _: torch.Tensor, **_kwargs: object) -> Mock:
            """Return all peers' current counts without a real process group."""
            output.copy_(payload.flatten())
            return Mock()

        def permute(hidden_states: torch.Tensor, current_ids: torch.Tensor, *_args: object) -> tuple:
            """Retain evidence that token order is never replaced by a cached permutation."""
            observed_ids.append(current_ids.clone())
            return hidden_states.repeat_interleave(2, dim=0), torch.arange(2, dtype=torch.int32)

        grow = Mock()
        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather) as exchange,
              patch.object(route_module, "_permute_topk_input", side_effect=permute),
              patch.object(route_module, "_permute_topk_input_out", side_effect=permute),
              patch.object(route_module, "_dynamic_route_metadata",
                           wraps=_dynamic_route_metadata) as build,
              patch.object(route_module, "_host_route_metadata", wraps=_host_route_metadata) as host_build,
              patch.object(route_module, "_compute_route_metadata", wraps=_compute_route_metadata)
              as device_build):
            first = prepare_topk_route(hidden, ids, probabilities, spec, None, workspace,
                                       autograd_mask=31, prepare_workspace=grow)
            first_fields = {key: value.clone() for key, value in vars(first.metadata).items()
                            if isinstance(value, torch.Tensor)}
            second = prepare_topk_route(hidden, ids.flip(1), probabilities, spec, None, workspace,
                                        autograd_mask=31, prepare_workspace=grow)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(first.metadata.dispatch_src_off.data_ptr(),
                                second.metadata.dispatch_src_off.data_ptr())
            again = prepare_topk_route(hidden, ids, probabilities, spec, None, workspace,
                                       autograd_mask=31, prepare_workspace=grow)
            self.assertEqual(build.call_count, 1)
            self.assertEqual(second.metadata.dispatch_src_off.data_ptr(),
                             again.metadata.dispatch_src_off.data_ptr())
            changed_ids = torch.tensor([[4, 5]], dtype=torch.int32)
            payload[1, 3:] = torch.bincount(changed_ids.flatten().long(), minlength=experts).to(torch.int32)
            third = prepare_topk_route(hidden, changed_ids, probabilities, spec, None, workspace,
                                       autograd_mask=31, prepare_workspace=grow)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(exchange.call_count, 4)
            self.assertEqual(grow.call_count, 4)
            host_policy = spec.ep_size * experts <= _HOST_DESCRIPTOR_MAX_COUNTS
            self.assertEqual(host_build.call_count, 2 if host_policy else 0)
            self.assertEqual(device_build.call_count, 0 if host_policy else 2)
        for observed, expected in zip(observed_ids, (ids, ids.flip(1), ids, changed_ids)):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        counts = payload[:, 3:]
        start = spec.rank_id * spec.local_experts
        received = counts[:, start:start + spec.local_experts].contiguous()
        expected = _compute_route_metadata(counts[1], counts, received, spec,
                                                        third.metadata.expert_capacity)
        for key, value in vars(expected).items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(getattr(third.metadata, key), value, rtol=0, atol=0)
                torch.testing.assert_close(getattr(first.metadata, key), first_fields[key], rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_cached_routes_reject_invalid_weights_before_workspace_growth(self) -> None:
        """Reject local, peer and all-rank weight errors after a descriptor cache hit."""
        for mode in ("push", "pull"):
            for invalid_ranks in ((0,), (1,), tuple(range(4))):
                with self.subTest(mode=mode, invalid_ranks=invalid_ranks):
                    self._check_cached_weight_error(mode, invalid_ranks)

    def _check_cached_weight_error(self, mode: str, invalid_ranks: tuple[int, ...]) -> None:
        """Warm the geometry cache and change only its validation flags."""
        spec = replace(self._spec(24, rank=1), dispatch_mode=mode)
        payload = self._payload(24, torch.int32)
        hidden, ids = torch.ones(1, 16), torch.tensor([[3, 4]], dtype=torch.int32)
        workspace = SimpleNamespace(route_cache=None, in_use=True, source_buffer=torch.empty(1024, 16),
                                    wait_for_reuse=lambda *, stream=None: None)
        grow = Mock()
        permute = Mock(return_value=(hidden.repeat_interleave(2, dim=0), torch.arange(2)))

        def gather(output: torch.Tensor, _: torch.Tensor, **_kwargs: object) -> Mock:
            """Return the current peer flags with unchanged counts and token geometry."""
            output.copy_(payload.flatten())
            return Mock()

        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
              patch.object(route_module, "_permute_topk_input", permute),
              patch.object(route_module, "_permute_topk_input_out", permute),
              patch.object(route_module, "_dynamic_route_metadata", wraps=_dynamic_route_metadata) as build):
            prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                               autograd_mask=31, prepare_workspace=grow)
            payload[:, 2] = 1
            prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                               autograd_mask=1, prepare_workspace=grow)
            self.assertEqual(build.call_count, 1)
            payload[list(invalid_ranks), 2] = _INVALID_WEIGHT_MASK
            grow.reset_mock()
            permute.reset_mock()
            with self.assertRaisesRegex(ValueError, "expert weights"):
                prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                                   autograd_mask=1, prepare_workspace=grow)
            grow.assert_not_called()
            self.assertEqual(build.call_count, 1)
            if mode == "pull":
                permute.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_cached_pull_still_rejects_changed_peer_before_workspace_write(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: A previous valid descriptor must not hide new peer participation failures.
        Expectation: A previously cached route cannot bypass fresh peer validation.
        """
        spec = replace(self._spec(24, rank=1), dispatch_mode="pull")
        payload = self._payload(24, torch.int32)
        hidden, ids = torch.ones(1, 16), torch.tensor([[3, 4]], dtype=torch.int32)
        workspace = SimpleNamespace(route_cache=None, in_use=True, source_buffer=torch.empty(1024, 16))
        grow, permute = Mock(), Mock(return_value=(hidden.repeat_interleave(2, dim=0), torch.arange(2)))

        def gather(output: torch.Tensor, _: torch.Tensor, **_kwargs: object) -> Mock:
            """Supply valid and invalid wire tables in consecutive calls."""
            output.copy_(payload.flatten())
            return Mock()

        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
              patch.object(route_module, "_permute_topk_input_out", permute)):
            prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                               autograd_mask=31, prepare_workspace=grow)
            previous = workspace.route_cache
            payload[2, 2] = 0
            grow.reset_mock()
            permute.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "autograd participation"):
                prepare_topk_route(hidden, ids, torch.ones(1, 2), spec, None, workspace,
                                   autograd_mask=31, prepare_workspace=grow)
            grow.assert_not_called()
            permute.assert_not_called()
            self.assertIs(workspace.route_cache, previous)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_cached_descriptors_wait_and_retain_storage_on_another_stream(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: A consumer stream must wait for upload and retain the shared descriptor allocation.
        Expectation: A different consumer waits for upload and retains both cached allocations.
        """
        order = []
        producer, consumer, ready = Mock(), Mock(), Mock()
        consumer.wait_event.side_effect = lambda _event: order.append("wait")
        tensors = [Mock(spec=torch.Tensor, record_stream=Mock(side_effect=lambda _stream: order.append("record")))
                   for _ in range(14)]
        native = route_module.RouteMetadata(*tensors[:7], expert_capacity=1)
        metadata = route_module.RouteMetadata(*tensors[7:], expert_capacity=1, _elements=(16, native))
        cached = _HostRouteCache((), [], (1, 128, 1), metadata, stream=producer, ready=ready)
        with patch.object(torch, "npu", create=True) as mock_npu:
            mock_npu.current_stream.return_value = consumer
            cached.wait("npu:0")
        expected_order = ["wait"] + ["record"] * len(tensors)
        self.assertEqual(order, expected_order)
        consumer.wait_event.assert_called_once_with(ready)
        for tensor in tensors:
            tensor.record_stream.assert_called_once_with(consumer)
        with patch.object(torch, "npu", create=True) as mock_npu:
            mock_npu.current_stream.return_value = producer
            cached.wait("npu:0")
        self.assertEqual(order, expected_order)
        tensor = tensors[0]
        header = _RouteHeaderCache((), tensor, producer, ready)
        order.clear()
        with patch.object(torch, "npu", create=True) as mock_npu:
            mock_npu.current_stream.return_value = consumer
            header.wait("npu:0")
        self.assertEqual(order, ["wait", "record"])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_dynamic_headers_reuse_immutable_storage_and_track_mask_changes(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: Control headers must update on shape or gradient-policy changes without mutating an in-flight
        header.
        Expectation: Identical keys reuse storage while token and mask changes allocate a new immutable header.
        """
        workspace = SimpleNamespace(route_header_cache=None)
        with patch.object(route_module, "_upload_route_tensor", wraps=_upload_route_tensor) as upload:
            first = _dynamic_header((0, 129, 31), torch.int32, "cpu", workspace)
            again = _dynamic_header((0, 129, 31), torch.int32, "cpu", workspace)
            self.assertIs(again, first)
            confirmed = _dynamic_header((0, 129, 31), torch.int32, "cpu", workspace)
            self.assertIs(confirmed, again)
            self.assertEqual(upload.call_count, 1)
            changed = _dynamic_header((0, 129, 15), torch.int32, "cpu", workspace)
            resized = _dynamic_header((0, 257, 15), torch.int32, "cpu", workspace)
            self.assertEqual(upload.call_count, 3)
        torch.testing.assert_close(first, torch.tensor([0, 129, 31], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(changed, torch.tensor([0, 129, 15], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(resized, torch.tensor([0, 257, 15], dtype=torch.int32), rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_route_cache_keeps_owned_descriptors_with_bounded_eviction(self) -> None:
        """Distinct immutable geometries retain their own descriptors up to the cache bound."""
        spec = self._spec(384, rank=1)
        workspace = SimpleNamespace(route_cache=None)
        first, expected_first = None, None
        for index in range(_HOST_ROUTE_CACHE_ENTRIES + 2):
            payload = self._payload(384, torch.int32)
            payload[1, 3:] = 0
            payload[1, 3 + 3] = 1
            payload[1, 3 + 5 + index] = 1
            summary, raw = _read_dynamic_route(payload, spec)
            metadata = _dynamic_route_metadata(payload[1, 3:], payload, raw, spec, summary[0])
            _cache_host_route(workspace, spec, raw, summary, metadata, "cpu")
            self.assertIs(next(reversed(workspace.route_cache.values())).metadata, metadata)
            self.assertEqual(len(workspace.route_cache), min(index + 1, _HOST_ROUTE_CACHE_ENTRIES))
            if first is None:
                first = metadata
                expected_first = payload[1, 3:].clone()
        self.assertIsNotNone(first)
        self.assertIsNotNone(expected_first)
        torch.testing.assert_close(first.dispatch_size, expected_first, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_header_cache_keeps_cross_stream_readiness(self) -> None:
        """Each exact control header owns one event, reused by later consumer streams."""
        workspace = SimpleNamespace(route_header_cache=None)
        producer, consumer, ready = Mock(), Mock(), Mock()
        header = Mock(spec=torch.Tensor)
        fake_device = Mock()
        fake_device.type = "npu"
        with (patch.object(route_module, "_upload_route_tensor", return_value=header) as upload,
              patch.object(torch, "device", return_value=fake_device),
              patch.object(torch, "npu", create=True) as mock_npu):
            mock_npu.current_stream.return_value = producer
            mock_npu.Event.return_value = ready
            first = _dynamic_header((0, 129, 31), torch.int32, "npu:0", workspace)
            repeated = _dynamic_header((0, 129, 31), torch.int32, "npu:0", workspace)
            self.assertIs(first, repeated)
            mock_npu.current_stream.return_value = consumer
            again = _dynamic_header((0, 129, 31), torch.int32, "npu:0", workspace)
            self.assertIs(first, again)
            upload.assert_called_once()
            mock_npu.Event.assert_called_once()
            consumer.wait_event.assert_called_once_with(ready)
            header.record_stream.assert_called_once_with(consumer)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_cached_device_dispatch_sizes_own_their_count_snapshot(self) -> None:
        """Feature: Automatic MegaMoe cached descriptor ownership.

        Description: A Router may reuse its count buffer after earlier invocations have completed.
        Expectation: Cached dispatch sizes remain equal to the gathered snapshot after caller mutation.
        """
        spec = self._spec(384, rank=1)
        payload = self._payload(384, torch.int32)
        summary, raw = _read_dynamic_route(payload, spec)
        supplied = payload[spec.rank_id, 3:].clone()
        workspace = SimpleNamespace(route_cache=None)
        for _ in range(2):
            metadata = _dynamic_route_metadata(supplied, payload, raw, spec, summary[0])
            _cache_host_route(workspace, spec, raw, summary, metadata, "cpu")
        self.assertIsNotNone(next(reversed(workspace.route_cache.values())).metadata)
        supplied.zero_()
        _, _, cached = _read_cached_route(payload, spec, workspace, "cpu")
        self.assertIsNotNone(cached)
        torch.testing.assert_close(cached.dispatch_size, payload[spec.rank_id, 3:], rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_changing_wide_tables_back_off_and_recover_on_repeated_counts(self) -> None:
        """Feature: Automatic MegaMoe route cache reprobing.

        Description: Changing wide tables temporarily use device summaries without reading the full Host table.
        Expectation: Eight fallback calls preserve validation, then repeated counts recover immutable descriptors.
        """
        experts = 384
        spec = self._spec(experts, rank=1)
        payload = self._payload(experts, torch.int32)
        workspace = SimpleNamespace(route_cache=None, route_cache_probe_after=0)

        def _prepare(wire):
            count = wire[spec.rank_id, 3:]
            summary, raw, metadata = _read_cached_route(wire, spec, workspace, "cpu")
            permuted = torch.empty(0, 16), torch.empty(0, dtype=torch.int32)
            return route_module._finalize_dynamic_route(  # pylint: disable=protected-access
                permuted, count, summary, raw, metadata, None, wire, spec, workspace, "cpu", int(wire[1, 1]),
            ).metadata

        _prepare(payload)
        payload[1, 3 + 3] -= 1
        payload[1, 3 + 5] += 1
        metadata = _prepare(payload)
        self.assertEqual(workspace.route_cache_probe_after, _ROUTE_CACHE_REPROBE_STEPS)
        empty = payload.clone()
        expert = spec.rank_id * spec.local_experts
        empty[:, 3 + expert - 1] += empty[:, 3 + expert]
        empty[:, 3 + expert] = 0
        with patch.object(route_module, "_dynamic_summary", wraps=_dynamic_summary) as device_summary:
            for remaining in range(_ROUTE_CACHE_REPROBE_STEPS - 1, -1, -1):
                wire = empty if remaining % 2 else payload
                with patch.object(wire, "tolist", side_effect=AssertionError("unexpected full Host table read")):
                    # A changing route must not inherit the previous route's activity.
                    observed = _prepare(wire)
                self.assertEqual(observed.all_experts_active, wire is payload)
                self.assertEqual(observed.for_kernel(spec.hidden_size).all_experts_active, wire is payload)
                self.assertEqual(workspace.route_cache_probe_after, remaining)
            self.assertEqual(device_summary.call_count, _ROUTE_CACHE_REPROBE_STEPS)
        self.assertIs(_prepare(payload), metadata)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_automatic_header_is_int32_and_bounded_header_remains_int64(self) -> None:
        """Feature: dynamic count wire format.

        Description: Exchange ragged source rows through both automatic and bounded routes.
        Expectation: Automatic metadata uses INT32 while the bounded format stays INT64.
        """
        for automatic in (False, True):
            spec = self._spec(automatic=automatic)
            hidden = torch.ones(129, 16)
            ids = torch.tensor([[0, 1]] * 129, dtype=torch.int32)
            counts = torch.tensor([129, 129] + [0] * 22, dtype=torch.int32)
            peer = torch.zeros(24, dtype=torch.int32)
            expected_dtype = torch.int32 if automatic else torch.int64
            header = torch.tensor(
                [[0, 129, 31, *counts.tolist()]] + [[0, 0, 31, *peer.tolist()]] * 3,
                dtype=expected_dtype).reshape(-1)

            def gather(output: torch.Tensor, value: torch.Tensor, payload: torch.Tensor = header,
                       **_kwargs: object) -> Mock:
                """Inspect the real locally packed header before providing peer counts."""
                self.assertEqual(value.dtype, payload.dtype)
                self.assertEqual(output.dtype, value.dtype)
                self.assertEqual(value[:3].tolist(), [0, 129, 31])
                output.copy_(payload)
                return Mock()

            with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather),
                  patch.object(route_module, "_permute_topk_input",
                               return_value=(hidden.repeat_interleave(2, dim=0), torch.arange(258)))):
                prepared = route_module.prepare_topk_route(hidden, ids, torch.ones(129, 2), spec, counts,
                                                          autograd_mask=31, prepare_workspace=Mock())
            self.assertEqual(prepared.metadata.local_num_tokens, 129)
            self.assertEqual(prepared.metadata.dispatch_size.dtype, torch.int32)
            self.assertEqual(prepared.metadata.combine_size.dtype, torch.int32)
            self.assertEqual(prepared.metadata.dispatch_src_off.dtype, torch.int64)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unrepresentable_automatic_source_still_joins_rejection_collective(self) -> None:
        """Feature: coordinated automatic overflow.

        Description: Submit a mocked source shape too large for an INT32 wire header.
        Expectation: Send an invalid flag with a representable sentinel before every rank rejects.
        """
        hidden = SimpleNamespace(shape=(2**31 + 128, 16), device=torch.device("cpu"))
        ids = torch.empty((0, 2), dtype=torch.int32)
        callback = Mock()

        def gather(output: torch.Tensor, value: torch.Tensor, **_kwargs: object) -> Mock:
            """Require overflow rejection to occur after the same collective on all ranks."""
            self.assertEqual(value.dtype, torch.int32)
            self.assertEqual(output.dtype, value.dtype)
            self.assertEqual(value[:3].tolist(), [1, 2**31 - 1, 31])
            output.copy_(value.repeat(4))
            return Mock()

        with (patch.object(route_module.dist, "all_gather_into_tensor", side_effect=gather) as exchange,
              patch.object(route_module, "_permute_topk_input") as permute,
              self.assertRaisesRegex(RuntimeError, "INT32")):
            _prepare_dynamic_route(hidden, ids, ids.reshape(-1), self._spec(), None, None, 31,
                                                prepare_workspace=callback)
        exchange.assert_called_once()
        callback.assert_not_called()
        permute.assert_not_called()

if __name__ == "__main__":
    unittest.main()

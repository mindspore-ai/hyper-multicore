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
"""Unit tests for MegaMoe workspace sizing and stream ordering."""

import math
import os
import unittest
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_multicore import _collective
from hyper_multicore.modules.mega_moe import workspace as workspace_module
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager, _workspace_layout
from hyper_multicore.modules.mega_moe.recompute import MegaMoeRecomputeOptions
from hyper_multicore.modules.mega_moe.spec import (
    MegaMoeSpec,
    _resolve_receive_capacity,
)
from hyper_multicore.modules.mega_moe.workspace import (
    _WORKSPACE_ALIGNMENT,
    _bound_workspace_allocations,
    MegaMoeWorkspace,
    _spec_workspace_bytes,
    _workspace_allocation_specs,
)
from hyper_multicore.scheduler.config import event_workspace_bytes
from tests.common.mark_utils import arg_mark


class TestMegaMoeWorkspaceSizing(unittest.TestCase):
    """Validate SHMEM planning without allocating accelerator memory."""

    def test_packed_pull_scales_follow_both_token_major_regions(self):
        """Check packed pull scales follow both token major regions."""
        for top_k, forward, backward in ((1, 'bf16', 'mxfp8'), (2, 'mxfp8', 'bf16'), (6, 'mxfp8', 'mxfp8'),
                                         (64, 'mxfp8', 'mxfp8')):
            spec = MegaMoeSpec(local_num_tokens=128, hidden_size=64, intermediate_size=128,
                               num_experts=512, top_k=top_k, initial_capacity_factor=1.0,
                               receive_capacity=128 * top_k, ep_size=64, ep_group=None, rank_id=0,
                               num_cube_cores=32, precision='mxfp8', dispatch_mode='pull',
                               fuse_token_permute=True, forward_dispatch_dtype=forward,
                               backward_dispatch_dtype=backward)
            allocations = dict(_bound_workspace_allocations(spec, torch.bfloat16, spec.receive_capacity))
            source = torch.empty(allocations['source_buffer'].shape, dtype=torch.bfloat16)
            workspace = MegaMoeWorkspace(shared=False, source_buffer=source)
            packed = workspace.packed_dispatch_scales(spec)
            assert packed.storage_offset() == 2 * 128 * 64 * 2
            assert packed.numel() == 128 * top_k * 2
            packed_x, packed_dy = workspace.replay_scales(spec)
            assert packed_x.storage_offset() + packed_x.numel() == packed_dy.storage_offset()
            last_byte = max(packed.storage_offset() + packed.numel(), packed_dy.storage_offset() + packed_dy.numel())
            assert source.numel() * source.element_size() == last_byte

    def test_indexed_push_reserves_only_live_receive_planes(self) -> None:
        """Match the 200B heap budget and physical buffers for mixed Dispatch and replay precision."""
        formats = (("bf16", None), ("bf16", "bf16"), ("mxfp8", None), ("mxfp8", "bf16"), ("mxfp8", "mxfp8"))
        for (forward, replay), backward in product(formats, ("bf16", "mxfp8")):
            spec = MegaMoeSpec(
                4096, 3584, 1792, 256, 8, 1.0, 32768, 32, None, 0, 32,
                precision="mxfp8", dispatch_mode="push", transport_engine="udma",
                fuse_token_permute=True, apply_probs_before_fc2=True,
                forward_dispatch_dtype=forward, backward_dispatch_dtype=backward,
                recompute=MegaMoeRecomputeOptions(permute=replay is not None, activation=True),
                input_replay_dtype=replay or "bf16",
            )
            workspace = MegaMoeWorkspace(shared=True)
            for rows in (spec.receive_capacity, 40960):
                with self.subTest(forward=forward, backward=backward, replay=replay, rows=rows):
                    allocations = _bound_workspace_allocations(spec, torch.bfloat16, rows)
                    tensors = tuple(torch.empty(buf.shape, dtype=buf.dtype, device="meta") for _, buf in allocations)
                    workspace.bind_restarted_allocations(spec, torch.bfloat16, torch.device("meta"), rows, tensors)
                    elements = rows * spec.hidden_size
                    expected = {"bf16": 2 * elements, "mxfp8": elements + elements // 32}
                    self.assertEqual(workspace.expert_buffer.nbytes, max(expected[forward], expected[backward]))
                    if replay is None:
                        self.assertIsNone(workspace.input_replay_buffer)
                    else:
                        self.assertEqual(workspace.input_replay_buffer.nbytes, expected[replay])
                    self.assertEqual(workspace.routed_buffer.nbytes, 2 * spec.routed_slots * spec.hidden_size)
                    self.assertEqual(
                        _spec_workspace_bytes(vars(spec), torch.bfloat16, receive_capacity=rows),
                        sum(t.nbytes + _WORKSPACE_ALIGNMENT - 1 for t in tensors),
                    )

    def test_separate_receive_has_one_extra_symmetric_plane(self) -> None:
        """Budget exactly the storage needed to preserve X when dY arrives."""
        spec = MegaMoeSpec(128, 256, 128, 32, 4, 1.0, 640, 2, None, 0, 24,
                           device_replica_planner=True, separate_replay_receive=True)
        dtype = torch.bfloat16
        slots = dict(_bound_workspace_allocations(spec, dtype, 640))
        self.assertEqual(slots["expert_buffer"], slots["input_replay_buffer"])
        config = vars(spec).copy()
        extra = _spec_workspace_bytes(config, dtype, receive_capacity=640)
        config["separate_replay_receive"] = False
        original = _spec_workspace_bytes(config, dtype, receive_capacity=640)
        self.assertEqual(extra - original, 640 * 256 * 2 + _WORKSPACE_ALIGNMENT - 1)
        with self.assertRaisesRegex(ValueError, "compact BF16"):
            _bound_workspace_allocations(spec, torch.float32, 640)

    def test_replay_is_valid_only_for_the_next_lease(self):
        """A stale snapshot or intervening user must be rejected before overwriting X."""
        workspace = MegaMoeWorkspace(shared=True, completion_event=Mock())
        stream, other, proof = Mock(), Mock(), []
        workspace.claim(stream=stream)
        workspace.pending_replay = proof
        workspace.release(stream=stream)
        with self.assertRaisesRegex(RuntimeError, "reused"):
            workspace.claim(stream=stream, replay=[])
        self.assertFalse(workspace.in_use)
        workspace.claim(stream=other, replay=proof)
        other.wait_event.assert_called_once_with(workspace.completion_event)
        self.assertIsNone(workspace.pending_replay)
        workspace.pending_replay = proof
        workspace.release(stream=other)
        workspace.claim(stream=stream)
        workspace.release(stream=stream)
        with self.assertRaisesRegex(RuntimeError, "reused"):
            workspace.claim(stream=stream, replay=proof)

    def test_ep1_does_not_allocate_packed_scales(self):
        allocations = dict(_workspace_allocation_specs(
            dispatch_mode='pull', routed_slots=128, receive_capacity=128, hidden_size=64,
            ep_size=1, num_experts=2, dtype=torch.bfloat16, fuse_token_permute=True,
            dispatch_dtypes=("mxfp8", "bf16"),
        ))
        assert allocations['source_buffer'].shape == (256, 64)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_pending_backward_prevents_close_without_changing_buffers(self) -> None:
        """Feature: Automatic MegaMoe route workspace reuse.

        Description: An outstanding graph must release its claim before symmetric memory teardown.
        Expectation: Pending ownership preserves caches and a successful close releases them.
        """
        workspace = workspace_module.MegaMoeWorkspace(shared=False)
        cached_route, cached_header = object(), object()
        workspace.route_cache = cached_route
        workspace.route_header_cache = cached_header
        workspace.route_cache_probe_after = 7
        context = Mock()
        workspace.track_graph(context)
        self.assertFalse(workspace.can_close())
        workspace.release_graph(context)
        self.assertTrue(workspace.can_close())
        with (
            patch.object(_collective, "exchange") as exchange,
            self.assertRaisesRegex(RuntimeError, "owning HeapManager"),
        ):
            workspace.close()
        exchange.assert_not_called()
        self.assertFalse(workspace.closing)
        self.assertIs(workspace.route_cache, cached_route)
        self.assertIs(workspace.route_header_cache, cached_header)
        self.assertEqual(workspace.route_cache_probe_after, 7)
        workspace.heap_manager = SimpleNamespace(root_group=None, access=nullcontext)
        with (
            patch.object(_collective.dist, "is_initialized", return_value=False),
            patch.object(_collective.dist, "all_gather_object") as gather,
        ):
            workspace.close()
        gather.assert_not_called()
        self.assertTrue(workspace.closing)
        self.assertIsNone(workspace.route_cache)
        self.assertIsNone(workspace.route_header_cache)
        self.assertEqual(workspace.route_cache_probe_after, 0)

    @staticmethod
    def _specification(initial_capacity_factor):
        """Build a fixed capacity-planning specification."""
        return {
            "graph_kind": "classic",
            "local_num_tokens": 128,
            "hidden_size": 16,
            "num_experts": 8,
            "top_k": 2,
            "initial_capacity_factor": 1.25 if initial_capacity_factor is None else initial_capacity_factor,
            "ep_size": 8,
        }

    def test_capacity_planning_defaults_aligns_and_caps_initial_factor(self) -> None:
        """Use one ordered Allocation specification for aligned capacity planning."""
        specification = self._specification(None)
        routed_slots = 256
        expected_capacity = 384
        allocations = _workspace_allocation_specs(
            dispatch_mode="push",
            routed_slots=routed_slots,
            receive_capacity=expected_capacity,
            hidden_size=specification["hidden_size"],
            ep_size=specification["ep_size"],
            num_experts=specification["num_experts"],
            dtype=torch.bfloat16,
        )
        expected_bytes = sum(
            spec.dtype.itemsize * math.prod(spec.shape) + spec.alignment_bytes - 1
            for _, spec in allocations
        )

        actual_capacity = _resolve_receive_capacity(
            specification["initial_capacity_factor"],
            routed_slots,
            specification["ep_size"],
        )
        actual_bytes = _spec_workspace_bytes(specification, torch.bfloat16)

        self.assertEqual(actual_capacity, expected_capacity)
        self.assertEqual(actual_bytes, expected_bytes)
        self.assertEqual(
            tuple(name for name, _ in allocations),
            ("expert_buffer", "routed_buffer", "forward_event_counters", "backward_event_counters"),
        )
        self.assertEqual(_resolve_receive_capacity(1e308, routed_slots, 8), 2048)
        self.assertEqual(
            _resolve_receive_capacity(
                1.5,
                routed_slots,
                specification["ep_size"],
            ),
            384,
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_explicit_heap_limit_is_aligned_and_fits_first_layout(self) -> None:
        """Feature: Explicit heap capacity limit.
        Description: Configure fitting, undersized, partial-page and zero limits.
        Expectation: Preserve fitting limits and reject insufficient or malformed limits.
        """
        spec = {"graph_kind": "classic", "local_num_tokens": 4096, "hidden_size": 5120,
                "top_k": 8, "num_experts": 48,
                "ep_size": 4, "initial_capacity_factor": 4.0}
        reference = torch.empty(0, dtype=torch.bfloat16)
        for mib, error in ((1602, None), (1664, None), (2, RuntimeError), (1603, ValueError), (0, ValueError)):
            with self.subTest(mib=mib), patch.dict(os.environ, {"HYPER_MULTICORE_SHMEM_HEAP_SIZE": str(mib * 1024**2)}):
                if error is None:
                    manager = _HeapManager(None, reference)
                    manager.reserve(((spec, _workspace_layout(spec, reference.dtype)),), allow_resize=True)
                    self.assertEqual(manager.heap_bytes, mib * 1024**2)
                else:
                    with self.assertRaises(error):
                        manager = _HeapManager(None, reference)
                        manager.reserve(((spec, _workspace_layout(spec, reference.dtype)),), allow_resize=True)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_allocation_covers_dynamic_events_and_ready_tail(self) -> None:
        """Feature: Dynamic event allocation.
        Description: Allocate and reuse event storage through the SHMEM API.
        Expectation: Preserve dynamic counters and ready tails without reallocating.
        """
        spec = MegaMoeSpec(local_num_tokens=128, hidden_size=16, intermediate_size=8, num_experts=1024, top_k=2,
                           initial_capacity_factor=None, receive_capacity=128, ep_size=64, ep_group=None,
                           rank_id=0, num_cube_cores=24)
        workspace = MegaMoeWorkspace(shared=True)
        with (
            patch.object(workspace_module.shmem, "empty", side_effect=lambda shape, **kw: torch.empty(
                shape, dtype=kw["dtype"],
            )) as allocate,
            patch.object(workspace_module.torch, "npu", create=True),
        ):
            workspace.ensure(spec, torch.float32, torch.device("cpu"))
            workspace.ensure(spec, torch.float32, torch.device("cpu"))
        self.assertEqual(allocate.call_count, 4)
        self.assertEqual(workspace.event_counter_bytes, 1104 * 4)
        for tensor in (workspace.forward_event_counters, workspace.backward_event_counters):
            self.assertEqual(tensor.numel(), event_workspace_bytes(spec.ep_size, 1104))
        for allocation in allocate.call_args_list:
            self.assertEqual(allocation.kwargs["alignment"], _WORKSPACE_ALIGNMENT)
        self.assertEqual(workspace.gmm_workspace.numel(), 512)
        self.assertEqual(workspace.swiglu_grad_workspace.numel(), 512)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_pre_fc2_swiglu_scratch_matches_backend(self) -> None:
        """Feature: Pre-FC2 probability gradients.
        Description: Allocate the workspace for each backend using CPU substitutes for SHMEM.
        Expectation: Only the classic backward operator needs the full global scratch area.
        """
        for precision, graph in (("bf16", "classic"), ("bf16", "staged"), ("mxfp8", "staged")):
            spec = MegaMoeSpec(local_num_tokens=128, hidden_size=128, intermediate_size=256, num_experts=16,
                               top_k=2, initial_capacity_factor=None, receive_capacity=256, ep_size=8,
                               ep_group=None, rank_id=0, num_cube_cores=32, architecture=3510,
                               precision=precision, graph_kind=graph, apply_probs_before_fc2=True)
            workspace = MegaMoeWorkspace(shared=True)
            with (
                patch.object(workspace_module.shmem, "empty", side_effect=lambda shape, **kw: torch.empty(
                    shape, dtype=kw["dtype"],
                )),
                patch.object(workspace_module.torch, "npu", create=True),
            ):
                workspace.ensure(spec, torch.bfloat16, torch.device("cpu"))
            size = 2 * spec.num_cube_cores * spec.swiglu_split * spec.intermediate_size * 2
            self.assertEqual(workspace.swiglu_grad_workspace.numel(), size if graph == "classic" else 512)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_reuse_waits_with_event_without_host_synchronize(self) -> None:
        """Feature: Cross-stream workspace reuse.
        Description: Claim and release a workspace with a pending completion event.
        Expectation: Wait and record on the current stream without synchronizing the host.
        """
        workspace = MegaMoeWorkspace(shared=True)
        completion_event = Mock()
        current_stream = Mock()
        workspace.completion_event = completion_event
        workspace.used = True

        with patch.object(workspace_module.torch, "npu", create=True) as mock_npu:
            mock_npu.current_stream.return_value = current_stream
            workspace.claim()
            workspace.release()

        current_stream.wait_event.assert_called_once_with(completion_event)
        completion_event.record.assert_called_once_with(current_stream)
        mock_npu.synchronize.assert_not_called()

        other = Mock()
        with patch.object(workspace_module.torch, "npu", create=True) as mock_npu:
            for stream in (current_stream, other):
                workspace.claim(stream=stream)
                self.assertIs(workspace.lease_stream, stream)
                workspace.release(stream=stream)
            mock_npu.current_stream.assert_not_called()
        current_stream.wait_event.assert_called_once_with(completion_event)
        other.wait_event.assert_called_once_with(completion_event)
        completion_event.record.assert_called_with(other)


class TestReadyEventWorkspace(unittest.TestCase):
    """Keep each direction's peer generations alive across per-call clears."""

    @patch.object(workspace_module.shmem, "free")
    @patch.object(workspace_module.shmem, "host_barrier")
    def test_initializes_once_and_preserves_ready_tail_per_direction(self, mock_barrier, mock_free) -> None:
        """Clear stale task counters without clearing a later peer signal."""
        event_capacity = 1104
        workspace = MegaMoeWorkspace(shared=True, event_counter_bytes=event_capacity * 4)
        events = [torch.full((event_workspace_bytes(64, event_capacity),), 123, dtype=torch.uint8) for _ in range(2)]
        workspace.forward_event_counters, workspace.backward_event_counters = events
        for forward, tensor in zip((True, False), events):
            with self.subTest(forward=forward):
                self.assertIs(workspace.prepare_event_counters(forward=forward), tensor)
                self.assertEqual(torch.count_nonzero(tensor).item(), 0)
                tensor[workspace.event_counter_bytes:].fill_(7)
                for logical in (4096, 4352, workspace.event_counter_bytes, 4096):
                    tensor[:workspace.event_counter_bytes].fill_(51)
                    view = workspace.prepare_event_counters(forward=forward, counter_bytes=logical)
                    self.assertEqual(view[logical].data_ptr(), tensor[workspace.event_counter_bytes].data_ptr())
                    self.assertEqual(torch.count_nonzero(view[:logical]).item(), 0)
                    self.assertTrue(torch.all(view[logical:] == 7))
        self.assertEqual(mock_barrier.call_count, 2)
        workspace._free_symmetric_tensors()  # pylint: disable=protected-access
        self.assertFalse(workspace.forward_ready_initialized)
        self.assertFalse(workspace.backward_ready_initialized)
        self.assertEqual(mock_free.call_count, 2)

    @patch.object(workspace_module.shmem, "host_barrier")
    def test_single_rank_needs_no_peer_initialization(self, mock_barrier) -> None:
        """Keep EP1 event storage and execution free of a peer-ready barrier."""
        workspace = MegaMoeWorkspace(shared=False)
        workspace.forward_event_counters = torch.ones(workspace.event_counter_bytes, dtype=torch.uint8)
        workspace.prepare_event_counters(forward=True)
        self.assertEqual(torch.count_nonzero(workspace.forward_event_counters).item(), 0)
        mock_barrier.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_reuse_wait_precedes_claim_without_consuming_lease(self) -> None:
        """Feature: Workspace lease ordering.
        Description: Wait before claiming a previously used workspace.
        Expectation: Preserve the release marker and wait again when claiming.
        """
        workspace = MegaMoeWorkspace(shared=True)
        workspace.completion_event = Mock()
        stream = Mock()
        with patch.object(workspace_module.torch, "npu", create=True) as mock_npu:
            mock_npu.current_stream.return_value = stream
            workspace.wait_for_reuse()
            stream.wait_event.assert_not_called()
            workspace.used = True
            workspace.wait_for_reuse()
            self.assertFalse(workspace.in_use)
            workspace.claim()
            workspace.release()
        self.assertEqual(stream.wait_event.call_count, 2)
        workspace.completion_event.record.assert_called_once_with(stream)


if __name__ == "__main__":
    unittest.main()


def test_inference_first_workspace_remains_mutable_for_training():
    """Ensure persistent workspace tensors permit training after inference."""
    spec = MegaMoeSpec(local_num_tokens=128, hidden_size=16, intermediate_size=8, num_experts=8, top_k=2,
                       initial_capacity_factor=None, receive_capacity=128, ep_size=2, ep_group=None,
                       rank_id=0, num_cube_cores=24)
    workspace = MegaMoeWorkspace(shared=True)
    with (patch.object(workspace_module.shmem, "empty", side_effect=lambda shape, **kw:
                       torch.empty(shape, dtype=kw["dtype"])),
          patch.object(workspace_module.torch, "npu", create=True)):
        with torch.inference_mode():
            workspace.ensure(spec, torch.bfloat16, torch.device("cpu"))
        for tensor in (workspace.forward_event_counters, workspace.backward_event_counters,
                       workspace.expert_buffer, workspace.gmm_workspace):
            assert not tensor.is_inference()
            tensor.zero_()

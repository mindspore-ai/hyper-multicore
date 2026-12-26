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
"""Unit tests for the standalone Torch MegaKernel profiler frontend."""

# The assertions verify internal ownership and the native ABI.
# pylint: disable=protected-access

from __future__ import annotations

import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Callable
import unittest
from unittest.mock import patch
import pytest

from hyper_multicore.diagnostics.common.session import _reset_active_session_for_test
from hyper_multicore.diagnostics import DiagnosticAction, MegaKernelDiagnostics, schedule
from hyper_multicore.runtime import execute_plan
from hyper_multicore.diagnostics.profiler import api as torch_profiler
from hyper_multicore.diagnostics.profiler.cycle_trace import _thread_metadata_events
from hyper_multicore.diagnostics.common.call import DiagnosticCall, LaunchArguments
from hyper_multicore.diagnostics.common.session import _get_active_session
from hyper_multicore.torch import ops as multicore_adapter
from tests.common.mark_utils import arg_mark


def _prepare_profile_call(runtime, *, direction, event_counters):
    """Test private profiler lifecycle with a synthetic prepared trace runtime."""
    session = _get_active_session("profiler")
    if session is None:
        return DiagnosticCall(LaunchArguments(
            runtime.runtime_config_tensor, event_counters, event_counters, event_counters,
        ))
    return session.acquire_call(runtime, event_counters, direction)


class _FakeStorage:
    """Track explicit release of a fake tensor storage."""

    def __init__(self) -> None:
        """Initialize isolated fake lifecycle state."""
        self.released = False
        self.resize_calls = 0

    def resize_(self, size: int) -> None:
        """Record whether the storage was resized to zero."""
        self.resize_calls += 1
        self.released = size == 0


class _FakeArray:
    """Array-like wrapper exposing a byte conversion."""

    def __init__(self, data: bytes) -> None:
        """Store synthetic device bytes for lifecycle assertions."""
        self._data = data

    def tobytes(self) -> bytes:
        """Return the synthetic Host payload."""
        return self._data


class _FakeProfileBuffer:
    """Small tensor-like profile buffer used by profiler lifecycle tests."""

    def __init__(self, data: bytes) -> None:
        """Store synthetic device bytes for lifecycle assertions."""
        self._data = data
        self.storage = _FakeStorage()
        self.cpu_calls = 0
        self.zero_calls = 0

    def cpu(self) -> _FakeProfileBuffer:
        """Record a simulated Device-to-Host transfer."""
        self.cpu_calls += 1
        return self

    def zero_(self) -> _FakeProfileBuffer:
        """Record buffer initialization and return the tensor-like object."""
        self.zero_calls += 1
        return self

    def numpy(self) -> _FakeArray:
        """Return an array-like wrapper for the synthetic payload."""
        return _FakeArray(self._data)

    def untyped_storage(self) -> _FakeStorage:
        """Return the storage object used to verify explicit release."""
        return self.storage


class _FakeBuffer:
    """Event-counter stand-in that records requested slices."""

    def __init__(self) -> None:
        """Initialize isolated fake lifecycle state."""
        self.device = "npu:0"
        self.requested_slices = []

    def __getitem__(self, key: Any) -> tuple[str, Any]:
        """Record unexpected slicing of the event buffer."""
        self.requested_slices.append(key)
        return ("view", key)


class _FakeRuntime:
    """Prepared-runtime stand-in that returns deterministic parsed traces."""

    rank = 2
    runtime_config_tensor = "disabled-config"
    profile_runtime_config_tensor = "enabled-config"
    device = "runtime-device"
    device_id = 0
    kernel_name = "FakeMegaKernel"
    buffer_size = 4

    def __init__(self) -> None:
        """Initialize isolated fake lifecycle state."""
        self.parse_calls = []

    def parse(self, data: bytes, *, detailed_task_names: bool) -> dict[str, Any]:
        """Return a deterministic trace for one fake invocation payload."""
        self.parse_calls.append((data, detailed_task_names))
        anchor = int(data.decode("ascii"))
        return {
            "traceEvents": [
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": 2,
                    "tid": 0,
                    "args": {"name": "FakeMegaKernel"},
                },
                {
                    "name": "Compute",
                    "cat": "MegaKernelInternal",
                    "ph": "X",
                    "pid": 2,
                    "tid": 1000,
                    "ts": 1.0,
                    "dur": 2.0,
                    "args": {},
                },
            ],
            "megaKernelCycleTrace": {
                "anchorCycle": anchor,
                "cycleFrequencyMHz": 50.0,
                "recordCount": 1,
                "droppedRecordCount": 0,
            },
        }


def test_invocation_tags_survive_trace_export():
    """Caller labels are copied per invocation and cannot replace reserved identity."""
    runtime = _FakeRuntime()
    invocation = torch_profiler._RawInvocation(
        runtime, b"1000", "backward", 3, 9,
        tags={"layer": "25", "phase": "backward", "direction": "invalid"},
    )
    trace = torch_profiler._TraceAccumulator(1000)
    trace.append(invocation, runtime.parse(b"1000", detailed_task_names=True))
    assert trace.invocation_metadata[0]["layer"] == "25"
    assert trace.invocation_metadata[0]["direction"] == "backward"
    event = next(event for event in trace.trace_events if event["ph"] == "X")
    assert event["args"]["phase"] == "backward"
    assert event["args"]["direction"] == "backward"


def test_warmup_reuses_all_pending_buffers_without_exporting_warmup():
    """Warm the full in-flight window before recording, not just one buffer."""
    forward, backward = _FakeRuntime(), _FakeRuntime()
    backward.buffer_size = 8
    buffers = [_FakeProfileBuffer(b"1000") for _ in range(4)]
    with (
        patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
        patch.object(torch_profiler.torch, "empty", side_effect=buffers) as allocate,
        torch_profiler.profile(
            schedule=schedule(wait=0, warmup=1, active=1, repeat=1),
            max_pending_calls=16,
        ) as profiler,
    ):
        for runtime, direction in ((forward, 'forward'), (backward, 'backward')) * 2:
            call = profiler.acquire_call(runtime, _FakeBuffer(), direction)
            call.complete()
        profiler.step()
        assert not profiler._raw_invocations
        assert all(buffer.cpu_calls == 0 for buffer in buffers)
        recorded = []
        for runtime, direction in ((forward, 'forward'), (backward, 'backward')) * 2:
            call = profiler.acquire_call(runtime, _FakeBuffer(), direction)
            recorded.append(call.diagnostic_buffer)
            call.complete()
        assert allocate.call_count == 4
        assert len({id(buffer) for buffer in recorded}) == 4
        assert {id(buffer) for buffer in recorded} == {id(buffer) for buffer in buffers}
        profiler.step()
        metadata = profiler._last_trace['megaKernelCycleTrace']
        assert metadata['invocationCount'] == 4
        assert [x['direction'] for x in metadata['invocations']] == ['forward', 'backward'] * 2
        assert [x['invocationId'] for x in metadata['invocations']] == [4, 5, 6, 7]
    assert all(buffer.cpu_calls == 1 and buffer.storage.released for buffer in buffers)


def test_annotation_failures_keep_base_trace_at_pending_limit():
    """Check annotation failures keep base trace at pending limit."""
    runtime = _FakeRuntime()
    profiler = torch_profiler.profile(detailed_task_names=True, max_pending_calls=1)

    def capture_failed(granularity: str) -> None:
        """Simulate missing invocation metadata."""
        del granularity
        raise ValueError("missing Wave metadata")

    def annotate_failed(granularity: str) -> Callable[[dict], None]:
        """Return an annotator which fails after a partial edit."""
        del granularity
        def annotate(trace: dict) -> None:
            """Fail after editing one event."""
            next(item for item in trace["traceEvents"] if item["ph"] == "X")["name"] = "Partial"
            raise ValueError("invalid Wave membership")

        return annotate

    def capture_succeeded(granularity: str) -> Callable[[dict], None]:
        """Return a valid trace annotator."""
        assert granularity == "task"

        def annotate(trace: dict) -> None:
            """Label the recorded tile."""
            event = next(item for item in trace["traceEvents"] if item["ph"] == "X")
            event["name"] += "_tile_6"

        return annotate

    with (
        patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
        patch.object(torch_profiler.torch, "empty", return_value=_FakeProfileBuffer(b"1000")),
        profiler,
    ):
        for capture in (capture_failed, annotate_failed, capture_succeeded):
            call = profiler.acquire_call(runtime, None, "forward")
            call.capture_trace_annotation = capture
            call.complete()
        assert not runtime.parse_calls

    trace = profiler._last_trace
    assert trace["megaKernelCycleTrace"]["warnings"] == [
        "Invocation 0 trace annotation unavailable: missing Wave metadata",
        "Invocation 1 trace annotation failed: invalid Wave membership",
    ]
    assert [(item["args"]["invocation_id"], item["name"]) for item in trace["traceEvents"] if item["ph"] == "X"] == [
        (0, "Compute"), (1, "Compute"), (2, "Compute_tile_6"),
    ]


def test_wave_window_skips_ordinary_calls_and_orders_varying_workers(tmp_path):
    """Check wave window skips ordinary calls and orders varying workers."""
    ordinary = LaunchArguments(object(), None, None, None)
    runtime = SimpleNamespace(spec=SimpleNamespace(profile_record_floors=None), kernel_name="WholeExpert",
                              rank=2, device_id=7)
    context = SimpleNamespace(runtime=runtime, direction="forward", ordinary_arguments=lambda: ordinary)
    with torch_profiler.profile(capture_mode="wave") as profiler:
        assert profiler.capture_mode == "wave"
        with profiler.prepare_call(context) as call:
            assert call.runtime_config_tensor is ordinary.runtime_config_tensor
        profiler.prepare_call(context).cancel()
    result = profiler.export_chrome_trace(tmp_path / "trace.json")
    assert result["megaKernelCycleTrace"]["unsupportedWaveCalls"] == {"WholeExpert": 1}
    assert result["megaKernelCycleTrace"]["skippedInvocations"] == [{
        "invocationId": 0, "step": 0, "direction": "forward", "kernelName": "WholeExpert", "rank": 2, "deviceId": 7,
    }]
    assert result["traceEvents"] == []

    accumulator = torch_profiler._TraceAccumulator(0)
    for workers in (((1, 0), (2, 5)), ((1, 1), (2, 0), (2, 1), (2, 5))):
        records = [{"core_type": core, "block_id": block} for core, block in workers]
        events = _thread_metadata_events(0, 0, "TokenWave", records)
        accumulator._append_events(events, None, 0)  # Metadata needs no invocation context.
    names = {event["tid"]: event["args"]["name"] for event in accumulator.trace_events
             if event["name"] == "thread_name"}
    order = {names[event["tid"]]: event["args"]["sort_index"] for event in accumulator.trace_events
             if event["name"] == "thread_sort_index"}
    assert len(set(order.values())) == len(order)
    assert sorted(order, key=order.get) == ["AIC/0", "AIC/1", "AIV/0", "AIV/1", "AIV/5"]


class _FakeNpu:
    """NPU runtime stand-in that records synchronization calls."""

    def __init__(self) -> None:
        """Initialize isolated fake lifecycle state."""
        self.synchronized_devices = []

    def synchronize(self, device_id: int) -> None:
        """Record a simulated NPU synchronization."""
        self.synchronized_devices.append(device_id)


class TestMegaKernelSchedule(unittest.TestCase):
    """Validate Torch-compatible schedule window semantics."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_schedule_actions(self):
        """Feature: MegaKernel diagnostics.
        Description: Map each configured schedule region to its expected action.
        Expectation: Schedule actions.
        """
        capture_schedule = schedule(
            skip_first=1,
            wait=1,
            warmup=1,
            active=2,
            repeat=1,
        )

        actions = [capture_schedule(step) for step in range(6)]

        self.assertEqual(
            actions,
            [
                DiagnosticAction.NONE,
                DiagnosticAction.NONE,
                DiagnosticAction.WARMUP,
                DiagnosticAction.RECORD,
                DiagnosticAction.RECORD_AND_SAVE,
                DiagnosticAction.NONE,
            ],
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_schedule_rejects_invalid_values(self):
        """Feature: MegaKernel diagnostics.
        Description: Reject schedule values that cannot form a valid capture cycle.
        Expectation: Schedule rejects invalid values.
        """
        with self.assertRaisesRegex(ValueError, "active must be positive"):
            schedule(wait=0, warmup=0, active=0)
        with self.assertRaisesRegex(ValueError, "wait must be"):
            schedule(wait=-1, warmup=0, active=1)


class TestTorchMegaKernelProfiler(unittest.TestCase):
    """Validate call selection, private Device buffers, D2H boundaries, and export."""

    def tearDown(self) -> None:
        """Reset the process-local diagnostic session after each test."""
        _reset_active_session_for_test()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_trace_callback_uses_ordinary_launch(self):
        """Feature: Reentrant execution during trace export.
        Description: Run a model from the callback at a step boundary and at context exit.
        Expectation: Both use ordinary arguments without consuming or recycling a pending buffer.
        """
        ordinary = LaunchArguments(None, None, object(), None)
        context = SimpleNamespace(ordinary_arguments=lambda: ordinary)
        actions = []

        def export(session: torch_profiler.ProfilerSession) -> None:
            """Record each callback's actual execution path."""
            with session.prepare_call(context) as nested:
                actions.append(nested.arguments is ordinary)
            with self.assertRaisesRegex(RuntimeError, "capture cleanup"):
                session.acquire_call(_FakeRuntime(), None, "forward")

        with patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True), \
                patch.object(torch_profiler.torch, "empty", return_value=_FakeProfileBuffer(b"1000")) as reserve, \
                torch_profiler.profile(schedule=schedule(wait=0, warmup=0, active=1), on_trace_ready=export) as session:
            session.acquire_call(_FakeRuntime(), None, "forward").complete()
            session.step()
            self.assertTrue(session.should_prepare_call())
            session.acquire_call(_FakeRuntime(), None, "backward").complete()
        self.assertEqual(actions, [True, True])
        self.assertEqual(reserve.call_count, 1)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_wait_failure_retains_buffer_until_verified_retry(self):
        """Feature: Profile storage lifetime.
        Description: Fail synchronization both on exit and when another session tries to recover.
        Expectation: No release or read until a successful wait, even across different sessions.
        """
        buffer = _FakeProfileBuffer(b"1000")
        npu = _FakeNpu()
        primary = ValueError("model failure")
        with patch.object(torch_profiler.torch, "npu", npu, create=True), \
                patch.object(torch_profiler.torch, "empty", return_value=buffer), \
                patch.object(npu, "synchronize", side_effect=[RuntimeError("wait"), RuntimeError("retry"), None]):
            with self.assertRaises(ValueError) as error:
                with torch_profiler.profile() as profiler:
                    profiler.acquire_call(_FakeRuntime(), None, "forward").complete()
                    raise primary
            self.assertIs(error.exception, primary)
            self.assertIsNone(_get_active_session())
            self.assertFalse(buffer.storage.released)
            with self.assertRaisesRegex(RuntimeError, "retry"):
                with torch_profiler.profile():
                    self.fail("unconfirmed device work must block another capture")
            self.assertIsNone(_get_active_session())
            self.assertEqual(buffer.storage.resize_calls, 0)
            with torch_profiler.profile():
                self.assertTrue(buffer.storage.released)
            self.assertEqual(buffer.storage.resize_calls, 1)
            self.assertEqual(buffer.cpu_calls, 0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_invalid_tags_rejected_before_reservation(self):
        """Feature: Profile input validation.
        Description: Provide invalid tags and a failing cleanup callback.
        Expectation: Preserve the tag error without allocating a buffer or cancelling a launch.
        """
        with torch_profiler.profile() as profiler, \
                patch.object(profiler, "acquire_call") as reserve:
            reserve.return_value.cancel.side_effect = RuntimeError("cleanup")
            for tags in ({"bad": 1}, {1: "bad"}, ["bad"]):
                with self.assertRaisesRegex(TypeError, "tags"):
                    profiler.prepare_call(SimpleNamespace(tags=tags))
            reserve.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_inactive_call_uses_disabled_runtime_without_profile_allocation(self):
        """Feature: MegaKernel diagnostics.
        Description: Keep inactive calls on the disabled RuntimeConfig and fallback buffer.
        Expectation: Inactive call uses disabled runtime without profile allocation.
        """
        runtime = _FakeRuntime()
        event_counters = _FakeBuffer()

        with patch.object(torch_profiler.torch, "empty") as mock_empty:
            call = _prepare_profile_call(
                runtime,
                direction="forward",
                event_counters=event_counters,
            )

        self.assertEqual(call.runtime_config_tensor, runtime.runtime_config_tensor)
        self.assertEqual(call.event_counters, event_counters)
        self.assertIs(call.diagnostic_buffer, event_counters)
        self.assertEqual(call.clear_event_counters, event_counters)
        self.assertEqual(event_counters.requested_slices, [])
        mock_empty.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_inactive_eventless_call_does_not_allocate_profile_storage(self):
        """Feature: MegaKernel diagnostics.
        Description: Keep MegaGate free of profile allocation when capture is off.
        Expectation: Inactive eventless call does not allocate profile storage.
        """
        runtime = _FakeRuntime()

        with patch.object(torch_profiler.torch, "empty") as mock_empty:
            call = _prepare_profile_call(runtime, direction="forward", event_counters=None)

        self.assertEqual(call.runtime_config_tensor, runtime.runtime_config_tensor)
        self.assertIsNone(call.event_counters)
        mock_empty.assert_not_called()

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_active_eventless_call_allocates_only_a_profile_buffer(self):
        """Feature: MegaKernel diagnostics.
        Description: Capture MegaGate without creating or clearing an event-counter tensor.
        Expectation: Active eventless call allocates only a profile buffer.
        """
        runtime = _FakeRuntime()
        profile_buffer = _FakeProfileBuffer(b"1000")
        profiler = torch_profiler.ProfilerSession(
            schedule=None,
            on_trace_ready=None,
            detailed_task_names=False,
            max_pending_calls=4,
        )

        with patch.object(torch_profiler.torch, "empty", return_value=profile_buffer) as mock_empty:
            with profiler:
                call = _prepare_profile_call(runtime, direction="forward", event_counters=None)
                self.assertEqual(call.runtime_config_tensor, runtime.profile_runtime_config_tensor)
                self.assertIsNone(call.event_counters)
                self.assertIsNone(call.clear_event_counters)
                self.assertIs(call.diagnostic_buffer, profile_buffer)
                self.assertEqual(mock_empty.call_args.kwargs["device"], runtime.device)
                call.cancel()
                call.cancel()

        self.assertEqual(profile_buffer.storage.resize_calls, 1)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_active_window_exports_internal_trace_at_step_boundary(self):
        """Feature: MegaKernel diagnostics.
        Description: Export retained active-window calls when the step closes the window.
        Expectation: Active window exports internal trace at step boundary.
        """
        runtime = _FakeRuntime()
        event_counters = _FakeBuffer()
        fake_npu = _FakeNpu()
        ready = []
        profile_buffer = _FakeProfileBuffer(b"1000")
        capture_schedule = schedule(
            wait=0,
            warmup=0,
            active=1,
            repeat=1,
        )
        profiler = torch_profiler.ProfilerSession(
            schedule=capture_schedule,
            on_trace_ready=ready.append,
            detailed_task_names=True,
            max_pending_calls=4,
        )

        with (
            patch.object(torch_profiler.torch, "npu", fake_npu, create=True),
            patch.object(torch_profiler.torch, "empty", return_value=profile_buffer),
        ):
            with profiler:
                call = _prepare_profile_call(
                    runtime,
                    direction="forward",
                    event_counters=event_counters,
                )
                self.assertEqual(call.runtime_config_tensor, runtime.profile_runtime_config_tensor)
                self.assertEqual(
                    call.clear_event_counters,
                    event_counters,
                )
                self.assertIs(call.diagnostic_buffer, profile_buffer)
                self.assertEqual(profile_buffer.zero_calls, 1)
                call.complete()
                self.assertEqual(runtime.parse_calls, [])
                profiler.step()

        self.assertEqual(fake_npu.synchronized_devices, [0])
        self.assertEqual(len(runtime.parse_calls), 1)
        self.assertEqual(profile_buffer.cpu_calls, 1)
        self.assertTrue(profile_buffer.storage.released)
        self.assertEqual(ready, [profiler])
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = Path(output_dir) / "mega_kernel_trace.json"
            trace = profiler.export_chrome_trace(output_path)
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                trace,
            )
        event = next(item for item in trace["traceEvents"] if item["ph"] == "X")
        self.assertEqual(event["args"]["direction"], "forward")
        self.assertEqual(event["args"]["step"], 0)
        self.assertEqual(event["args"]["invocation_id"], 0)
        self.assertEqual(
            trace["megaKernelCycleTrace"]["invocations"][0],
            {
                "invocationId": 0,
                "step": 0,
                "direction": "forward",
                "kernelName": "FakeMegaKernel",
                "rank": 2,
                "deviceId": 0,
                "anchorCycle": 1000,
                "recordCount": 1,
                "droppedRecordCount": 0,
            },
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_diagnostic_buffer_is_hidden_from_public_low_level_signatures(self):
        """Feature: MegaKernel diagnostics.
        Description: Keep the new native ABI input private to managed MegaMoe execution.
        Expectation: Diagnostic buffer is hidden from public low level signatures.
        """
        self.assertNotIn(
            "diagnostic_buffer",
            inspect.signature(multicore_adapter.mega_moe).parameters,
        )
        self.assertNotIn(
            "diagnostic_buffer",
            inspect.signature(multicore_adapter.mega_moe_grad).parameters,
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_context_exit_discards_host_data_on_parse_failure(self) -> None:
        """Feature: MegaKernel profiler exception cleanup.

        Description: Fail parsing after multiple calls have drained to Host.
        Expectation: Propagate the parser error and release all capture resources.
        """
        runtime = _FakeRuntime()
        profile_buffer = _FakeProfileBuffer(b"1000")
        profiler = torch_profiler.profile(max_pending_calls=1)
        parse_error = ValueError("invalid profile header")

        with (
            patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
            patch.object(torch_profiler.torch, "empty", return_value=profile_buffer),
            patch.object(runtime, "parse", side_effect=parse_error),
        ):
            with self.assertRaises(ValueError) as raised:
                with profiler:
                    for _ in range(3):
                        profiler.acquire_call(runtime, None, "forward").complete()
                    self.assertEqual(
                        len(profiler._raw_invocations), 2,
                        f"Expected 2 drained invocations, got {len(profiler._raw_invocations)}",
                    )

        self.assertIs(raised.exception, parse_error, f"Expected {parse_error!r}, got {raised.exception!r}")
        self.assertEqual(
            len(profiler._raw_invocations), 0,
            f"Expected 0 retained invocations, got {len(profiler._raw_invocations)}",
        )
        self.assertEqual(len(profiler._pending), 0, f"Expected 0 pending calls, got {len(profiler._pending)}")
        self.assertEqual(
            len(profiler._profile_buffer_pool), 0,
            f"Expected 0 pooled buffers, got {len(profiler._profile_buffer_pool)}",
        )
        self.assertTrue(
            profile_buffer.storage.released,
            f"Expected released=True, got {profile_buffer.storage.released}",
        )
        self.assertIsNone(_get_active_session())
        self.assertFalse(profiler._entered, f"Expected entered=False, got {profiler._entered}")

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_step_discards_host_data_immediately_on_parse_failure(self) -> None:
        """Feature: MegaKernel capture window failure.

        Description: Catch a parser exception at a scheduled step boundary.
        Expectation: Discard raw data immediately without reporting or retrying the window.
        """
        runtime = _FakeRuntime()
        profile_buffer = _FakeProfileBuffer(b"1000")
        ready = []
        profiler = torch_profiler.profile(
            schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=ready.append,
        )

        with (
            patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
            patch.object(torch_profiler.torch, "empty", return_value=profile_buffer),
            patch.object(runtime, "parse", side_effect=ValueError("invalid profile header")) as parse,
        ):
            with profiler:
                profiler.acquire_call(runtime, None, "forward").complete()
                with self.assertRaisesRegex(ValueError, "invalid profile header"):
                    profiler.step()
                self.assertEqual(
                    len(profiler._raw_invocations), 0,
                    f"Expected 0 retained invocations, got {len(profiler._raw_invocations)}",
                )
                self.assertIsNone(profiler._last_trace, f"Expected None, got {profiler._last_trace}")
                self.assertEqual(profiler._window_index, 0, f"Expected window index 0, got {profiler._window_index}")
                self.assertEqual(len(ready), 0, f"Expected 0 callbacks, got {len(ready)}")

        parse.assert_called_once()
        self.assertTrue(
            profile_buffer.storage.released,
            f"Expected released=True, got {profile_buffer.storage.released}",
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_context_exit_discards_host_data_when_drain_fails(self) -> None:
        """Feature: MegaKernel profiler final cleanup.

        Description: Exit with retained Host data and an unfinished pending launch.
        Expectation: Clear raw data even though drain fails before the parser runs.
        """
        runtime = _FakeRuntime()
        profile_buffer = _FakeProfileBuffer(b"1000")
        profiler = torch_profiler.profile(max_pending_calls=1)

        with (
            patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
            patch.object(torch_profiler.torch, "empty", return_value=profile_buffer),
        ):
            with self.assertRaisesRegex(RuntimeError, "before launches complete"):
                with profiler:
                    profiler.acquire_call(runtime, None, "forward").complete()
                    profiler.acquire_call(runtime, None, "forward")
                    self.assertEqual(
                        len(profiler._raw_invocations), 1,
                        f"Expected 1 drained invocation, got {len(profiler._raw_invocations)}",
                    )

        self.assertEqual(
            len(profiler._raw_invocations), 0,
            f"Expected 0 retained invocations, got {len(profiler._raw_invocations)}",
        )
        self.assertEqual(len(profiler._pending), 0, f"Expected 0 pending calls, got {len(profiler._pending)}")
        self.assertEqual(
            len(profiler._profile_buffer_pool), 0,
            f"Expected 0 pooled buffers, got {len(profiler._profile_buffer_pool)}",
        )
        self.assertTrue(
            profile_buffer.storage.released,
            f"Expected released=True, got {profile_buffer.storage.released}",
        )
        self.assertIsNone(_get_active_session())
        self.assertFalse(profiler._entered, f"Expected entered=False, got {profiler._entered}")

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_pending_invocations_use_distinct_private_buffers(self):
        """Feature: MegaKernel diagnostics.
        Description: Do not overwrite an earlier layer call before the window is drained.
        Expectation: Pending invocations use distinct private buffers.
        """
        runtime = _FakeRuntime()
        event_counters = _FakeBuffer()
        fake_npu = _FakeNpu()
        profile_buffers = [
            _FakeProfileBuffer(b"1000"),
            _FakeProfileBuffer(b"1100"),
        ]
        profiler = torch_profiler.ProfilerSession(
            schedule=None,
            on_trace_ready=None,
            detailed_task_names=False,
            max_pending_calls=4,
        )

        with (
            patch.object(torch_profiler.torch, "npu", fake_npu, create=True),
            patch.object(
                torch_profiler.torch,
                "empty",
                side_effect=profile_buffers,
            ) as mock_empty,
        ):
            with profiler:
                first = _prepare_profile_call(
                    runtime, direction="forward", event_counters=event_counters
                )
                second = _prepare_profile_call(
                    runtime, direction="forward", event_counters=event_counters
                )
                self.assertIsNot(first.diagnostic_buffer, second.diagnostic_buffer)
                first.complete()
                second.complete()

        self.assertEqual(mock_empty.call_count, 2)
        self.assertTrue(all(buffer.storage.released for buffer in profile_buffers))

    def test_nested_contexts_are_rejected(self):
        """Reject nested profiler contexts in the same process."""
        first = torch_profiler.ProfilerSession(
            schedule=None,
            on_trace_ready=None,
            detailed_task_names=False,
            max_pending_calls=1,
        )
        second = torch_profiler.ProfilerSession(
            schedule=None,
            on_trace_ready=None,
            detailed_task_names=False,
            max_pending_calls=1,
        )

        with first:
            with self.assertRaisesRegex(RuntimeError, "nested"):
                with second:
                    pass


if __name__ == "__main__":
    unittest.main()


def test_task_capture_mode_reaches_runtime_and_trace_metadata():
    """Select the device mode independently per session, including cached images."""
    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.diagnostics.common.call import LaunchContext
    for mode in ("task", "task_unfenced"):
        lightweight = mode == "task_unfenced"
        runtime = _FakeRuntime()
        context = LaunchContext(object(), (), "forward", _FakeBuffer())
        with (
            patch.object(torch_profiler.torch, "npu", _FakeNpu(), create=True),
            patch.object(torch_profiler.torch, "empty", return_value=_FakeProfileBuffer(b"1000")),
            patch.object(torch_profiler, "_PreparedProfileRuntime", return_value=runtime) as prepare,
            torch_profiler.profile(capture_mode=mode) as capture,
        ):
            for _ in range(2):
                capture.prepare_call(context).complete()
            prepare.assert_called_once_with(context.runtime, capture_mode=mode)
        assert capture.capture_mode == mode
        assert capture._last_trace["megaKernelCycleTrace"]["captureMode"] == mode
        assert capture._last_trace["megaKernelCycleTrace"]["lightweight"] is lightweight
        assert capture._last_trace["megaKernelCycleTrace"]["profilingFences"] is (not lightweight)


def test_invalid_capture_mode_is_rejected():
    """Reject invalid modes at the public entry before starting a session."""
    with pytest.raises(ValueError, match="capture_mode must be"):
        torch_profiler.profile(capture_mode="invalid")


@pytest.mark.parametrize("mode", ["task", "task_unfenced", "wave"])
def test_capture_mode_is_preserved_by_session(mode):
    """Keep the selected mode throughout the session."""
    assert torch_profiler.profile(capture_mode=mode).capture_mode == mode


def test_cpu_and_npu_profiles_with_same_id_have_separate_buffers():
    """A drained CPU call must neither fence NPU 0 nor supply its next buffer."""
    host, device = _FakeRuntime(), _FakeRuntime()
    host.device = torch_profiler.torch.device("cpu")
    npu = _FakeNpu()
    buffers = [_FakeProfileBuffer(b"1000"), _FakeProfileBuffer(b"2000")]
    with (patch.object(torch_profiler.torch, "npu", npu, create=True),
          patch.object(torch_profiler.torch, "empty", side_effect=buffers),
          torch_profiler.profile(max_pending_calls=1) as session):
        session.acquire_call(host, None, "forward").complete()
        with session.acquire_call(device, None, "forward") as call:
            assert not npu.synchronized_devices
            assert call.diagnostic_buffer is buffers[1]
            call.cancel()
        assert npu.synchronized_devices == [0]
    assert all(buffer.storage.resize_calls == 1 for buffer in buffers)


@pytest.mark.parametrize("wait_fails", [False, True])
def test_failed_submission_retains_active_buffer_until_completion(wait_fails):
    """A callback can enqueue a device writer before raising. Never recycle its storage early."""
    buffer = _FakeProfileBuffer(b"1000")
    npu = _FakeNpu()
    runtime = _FakeRuntime()
    runtime.parameter_count = 0
    primary = ValueError("after submit")
    order = []

    def submit(config: Any, events: Any, storage: Any) -> None:
        """Model a writer queued before a second operation fails."""
        del config, events
        assert storage is buffer
        order.append("submitted")
        raise primary

    def wait(device: int) -> None:
        """Observe the release order even when the device wait fails."""
        assert device == runtime.device_id
        assert not buffer.storage.released
        order.append("wait")
        if wait_fails and order.count("wait") < 3:
            raise RuntimeError("still writing")

    with (patch.object(torch_profiler.torch, "npu", npu, create=True),
          patch.object(torch_profiler.torch, "empty", return_value=buffer),
          patch.object(torch_profiler, "_PreparedProfileRuntime", return_value=runtime),
          patch.object(npu, "synchronize", side_effect=wait)):
        with pytest.raises(ValueError) as error, torch_profiler.profile():
            execute_plan(MegaKernelDiagnostics(runtime), submit, (), direction="forward")
        assert error.value is primary and _get_active_session() is None
        assert order == ["submitted", "wait"]
        if wait_fails:
            assert not buffer.storage.released
            with pytest.raises(RuntimeError, match="still writing"), torch_profiler.profile():
                pytest.fail("Must not reopen while the previous writer may still be running")
            assert not buffer.storage.released
            with torch_profiler.profile():
                assert buffer.storage.released
        assert buffer.storage.resize_calls == 1

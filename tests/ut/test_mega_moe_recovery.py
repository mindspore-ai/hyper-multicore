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
"""Exercise the public recovery contract without a device or an old-domain collective."""

# Tests inspect the private ownership and admission state after public API calls.
# pylint: disable=protected-access
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import hyper_multicore as hmc
from hyper_multicore.modules.mega_moe import recovery, workspace as buffers
from hyper_multicore.modules.mega_moe._submission import _SubmissionGate
from hyper_multicore.modules.mega_moe.backends.mxfp8 import autograd
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager
from tests.common.mark_utils import arg_mark


@pytest.fixture(name="root")
def _root(monkeypatch):
    """Exercise the real gate and heap with one materialized replica layer."""
    monkeypatch.delenv("HYPER_MULTICORE_DRAIN_TIMEOUT_SEC", raising=False)
    heap = _HeapManager(None, torch.empty(1))
    workspace = buffers.MegaMoeWorkspace(False, heap_manager=heap, completion_event=Mock())
    workspace.used = True
    workspace.reset_protocol = Mock()
    pool = Mock(spec=recovery.MXGradientPool, in_use=False, closed=False, used=True)
    pool.prefetch = Mock(leased=False, used=True)
    pool.completion_event = Mock()
    heap.entries = [SimpleNamespace(workspace=owner) for owner in (workspace, pool)]
    resource = Mock(spec=recovery.Resources, heap_manager=heap, workspace=workspace)
    resource.placement = SimpleNamespace(pool=pool)
    groups = [SimpleNamespace(resources=resource, binding_id=1)]
    heap.retire = Mock(return_value=(object(), (), ()))
    heap.rebind = Mock()
    gate = _SubmissionGate()
    with (patch.object(recovery, "active_heap", return_value=heap),
          patch.object(recovery, "submissions", gate),
          patch.object(autograd, "submissions", gate),
          patch.object(recovery._RESOURCE_MANAGER, "recovery_groups", return_value=groups),
          patch.object(recovery._automatic, "mark_process_terminating") as terminate,
          patch.multiple(recovery._lifecycle, _users=1, _root_uses_distributed=True, _runtime_invalidated=False),
          patch.object(recovery._lifecycle, "_reinitialize", side_effect=lambda *args: args[-1]((), {}))):
        yield SimpleNamespace(
            heap=heap, workspace=workspace, pool=pool, groups=groups, terminate=terminate,
        )


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_shared_recovery_and_stale_abort(root):
    """Each shared owner is rebound once, even with a duplicate retirement command."""
    second = Mock(spec=recovery.Resources, heap_manager=root.heap, workspace=root.workspace)
    second.placement = SimpleNamespace(pool=root.pool)
    root.groups.append(SimpleNamespace(resources=second, binding_id=2))
    hmc.drain_local(recovery_id=4)
    hmc.abort_local(recovery_id=4)
    hmc.abort_local(recovery_id=4)
    root.heap.retire.assert_called_once()
    for group in root.groups:
        group.resources.reset_execution.assert_called_once()
    with pytest.raises(RuntimeError, match="retired"), root.heap.access():
        pytest.fail("Suspended heap accepted an execution")
    hmc.reinitialize(recovery_id=4)
    root.heap.rebind.assert_called_once()
    root.workspace.reset_protocol.assert_called_once()
    root.pool.reset_protocol.assert_called_once_with({})
    with recovery.submissions, root.heap.access():
        assert root.heap.last_recovery_id == 4
    root.terminate.assert_not_called()
    with pytest.raises(RuntimeError, match="new recovery generation"):
        hmc.drain_local(recovery_id=4)
    root.workspace.completion_event.query.assert_called_once()
    root.terminate.assert_called_once()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_local_drain_before_device_stop(root, caplog):
    """Successful local drain keeps the heap frozen without synchronizing old streams."""
    caplog.set_level("INFO", logger="hyper_multicore.recovery")
    assert hmc.drain_local(recovery_id=2) is None

    events = [record.getMessage() for record in caplog.records if record.name == "hyper_multicore.recovery"]
    assert all("rid=2 " in event and "elapsed_us=" in event for event in events)
    assert [event.split("stage=")[1].split(" elapsed_us=")[0] for event in events] == [
        "DrainLocal event=begin", "FreezeHost event=begin", "FreezeHost event=ok",
        "HostIdle event=begin", "HostIdle event=ok",
        "HeapLock event=begin", "HeapLock event=ok", "CheckDrainReady event=begin", "CheckDrainReady event=ok",
        "WaitEvents event=begin", "WaitEvents event=ok", "DrainLocal event=ok",
    ]
    for event in (root.workspace.completion_event, root.pool.completion_event, root.pool.prefetch.consumed):
        event.query.assert_called_once_with()
        event.synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="frozen"), root.heap.access():
        pytest.fail("Accepted work before retirement")
    with pytest.raises(RuntimeError, match="successful drain"):
        hmc.abort_local(recovery_id=3)
    root.heap.retire.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("owner, field, value", [
    ("workspace", "in_use", True), ("workspace", "completion_event", None),
    ("pool", "in_use", True), ("pool", "completion_event", None),
    ("prefetch", "leased", True), ("prefetch", "consumed", None),
])
def test_busy_or_missing_completion_blocks_drain(root, owner, field, value):
    """Fail before issuing any device request if an owner cannot be retired."""
    target = root.pool.prefetch if owner == "prefetch" else getattr(root, owner)
    event = root.workspace.completion_event
    setattr(target, field, value)
    with pytest.raises(RuntimeError):
        hmc.drain_local(recovery_id=2)
    event.query.assert_not_called()
    root.heap.retire.assert_not_called()
    root.terminate.assert_called_once()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_changed_binding_never_reopens_admission(root):
    """Do not publish new storage if a binding changed during device restart."""
    hmc.drain_local(recovery_id=1)
    hmc.abort_local(recovery_id=1)
    root.groups[0].binding_id += 1
    with pytest.raises(RuntimeError, match="bindings changed"):
        hmc.reinitialize(recovery_id=1)
    root.heap.rebind.assert_not_called()
    with pytest.raises(RuntimeError, match="frozen"), recovery.submissions:
        pytest.fail("Reopened a partially rebuilt Root")
    root.terminate.assert_called_once()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("late_return", [False, True])
def test_failed_drain_does_not_authorize_retirement(root, caplog, late_return):
    """Both a poll error and a late success must leave the generation unconfirmed."""
    caplog.set_level("INFO", logger="hyper_multicore.recovery")
    clock = Mock(return_value=10.0)

    def _poll() -> bool:
        if not late_return:
            raise TimeoutError("poll expired")
        clock.return_value = 15.0
        return True

    root.workspace.completion_event.query.side_effect = _poll
    with (patch.object(recovery, "time", monotonic=clock),
          patch.object(recovery._lifecycle, "time", monotonic=clock),
          pytest.raises(TimeoutError)):
        hmc.drain_local(recovery_id=2)
    assert root.heap.drained_for is None and root.heap.state == "failed"
    assert "stage=WaitEvents event=failed" in caplog.text
    assert "stage=DrainLocal event=failed" in caplog.text
    assert "event=ok" not in caplog.text.split("stage=WaitEvents event=begin")[-1]
    root.heap.retire.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_invalid_id_never_freezes_or_retires(root):
    """Booleans compare equal to integers but cannot denote a recovery generation."""
    for rid in (True, -1, 1.0):
        with pytest.raises(ValueError, match="recovery_id"):
            hmc.drain_local(recovery_id=rid)
    root.workspace.completion_event.query.assert_not_called()
    with recovery.submissions:
        assert root.heap.drained_for is None
    with pytest.raises(RuntimeError, match="successful drain"):
        hmc.abort_local(recovery_id=1)
    root.heap.retire.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_root_orders_different_workspace_streams():
    """An outstanding producer owns the Root even if the next layer has a private workspace."""
    heap = _HeapManager(None, torch.empty(1))
    first, second = (buffers.MegaMoeWorkspace(False, heap_manager=heap, completion_event=Mock()) for _ in range(2))
    producer, consumer = Mock(), Mock()
    first.claim(stream=producer)
    with pytest.raises(RuntimeError, match="Overlapping"):
        second.claim(stream=consumer)
    assert not second.in_use
    first.release(stream=producer)
    second.claim(stream=consumer)
    consumer.wait_event.assert_called_once_with(first.completion_event)
    second.release(stream=consumer)
    first.claim(stream=producer)
    producer.wait_event.assert_called_once_with(second.completion_event)
    first.release(stream=producer)
    first.claim(stream=producer)
    producer.wait_event.assert_called_once()
    first.release(stream=producer)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_drain_waits_for_last_event_without_blocking_release(root):
    """A submitter must be able to reacquire the heap and publish its last event."""
    closing = Event()
    gate = recovery.submissions
    original = gate.wait_idle

    def _wait(deadline: float) -> None:
        closing.set()
        original(deadline)

    with patch.object(gate, "wait_idle", _wait), ThreadPoolExecutor(1) as executor:
        with gate:
            root.workspace.in_use = True
            future = executor.submit(hmc.drain_local, recovery_id=1)
            assert closing.wait(2)
            with pytest.raises(RuntimeError, match="frozen"), gate:
                pytest.fail("Accepted a new submission")
            root.workspace.completion_event.query.assert_not_called()
            stream = object()
            root.workspace.release(stream=stream)
            root.workspace.completion_event.record.assert_called_once_with(stream)
            root.workspace.completion_event.query.side_effect = [False, True]
        future.result(timeout=2)
    assert root.workspace.completion_event.query.call_count == 2
    assert root.heap.drained_for == 1


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("blocked", ["host", "heap", "prefetch"])
def test_drain_timeout_never_authorizes_stop(root, monkeypatch, blocked):
    """Late submissions, contention and missing peer progress all fail closed."""
    monkeypatch.setenv("HYPER_MULTICORE_DRAIN_TIMEOUT_SEC", "0.05")
    if blocked == "prefetch":
        root.pool.prefetch.consumed.query.return_value = False
        with pytest.raises(TimeoutError, match="prefetch"):
            hmc.drain_local(recovery_id=2)
    else:
        with ThreadPoolExecutor(1) as executor:
            with recovery.submissions if blocked == "host" else root.heap.access():
                result = executor.submit(hmc.drain_local, recovery_id=2)
                with pytest.raises(TimeoutError, match="host submissions" if blocked == "host" else "Heap lock"):
                    result.result(timeout=2)
        root.workspace.completion_event.query.assert_not_called()
    with pytest.raises(RuntimeError, match="frozen"), recovery.submissions:
        pytest.fail("Reopened admission after timeout")
    root.terminate.assert_called_once()
    assert root.heap.drained_for is None
    root.heap.retire.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("invalid", ["foreign", "untracked", "other_backend"])
def test_drain_rejects_unaccounted_resources(root, invalid):
    """An optional replica bank must never hide a foreign or untracked heap owner."""
    resource = root.groups[0].resources
    if invalid == "foreign":
        resource.heap_manager = object()
    elif invalid == "untracked":
        resource.placement = None
    else:
        root.groups[0].resources = object()
    with pytest.raises(RuntimeError, match="single Root|symmetric owners"):
        hmc.drain_local(recovery_id=1)
    root.workspace.completion_event.query.assert_not_called()
    root.heap.retire.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_forward_only_drain_waits_for_prefetch_without_gradient_return(root):
    """Before first backward only the weight lease has been used on the replica bank."""
    root.pool.used = False
    hmc.drain_local(recovery_id=1)
    root.workspace.completion_event.query.assert_called_once()
    root.pool.prefetch.consumed.query.assert_called_once()
    root.pool.completion_event.query.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_replica_rebind_advances_once_and_resets_both_signal_regions(root):
    """A repeated rebuild must discard old prefetch events and clear both sets of peer flags."""
    hidden = torch.empty(1, 64, dtype=torch.bfloat16)
    with (patch.object(torch.distributed, "get_rank", return_value=0),
          patch.object(torch.distributed, "get_world_size", return_value=2),
          patch.object(torch, "npu", create=True) as npu):
        npu.Event.side_effect = Mock
        pool = recovery.MXGradientPool(hidden, None, 2, 64, 32, "EIO", root=root.heap,
                                       access=root.heap.access, guest_slots=1)
        pool.chunk_elements = 32
        for generation in (1, 2):
            previous = pool.prefetch
            tensors = tuple(torch.ones(shape, dtype=hidden.dtype) for shape in pool._bank_shapes())
            pool.bind_restarted_allocations(None, hidden.dtype, hidden.device, 0, tensors)
            pool.reset_protocol({"data_engine": "mte_udma", "udma_qp_count": 8})
            assert pool.generation == pool.prefetch.generation == generation
            assert pool.prefetch is not previous and not pool.prefetch.used and not pool.used
            assert not tensors[-1].view(torch.uint8)[:pool.prefetch.flags_bytes].any()
            assert not tensors[2].view(torch.int32)[:3 * pool.flag_words + pool._completion_words].any()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_recovery_invalidates_old_graph_and_upload_event(root):
    """An ordinary MX layer replays a new graph without retaining old streams or events."""
    resource = object.__new__(recovery.Resources)
    resource.heap_manager, resource.workspace, resource.placement = root.heap, root.workspace, None
    resource.lifecycle_signature = Mock(return_value=("mxfp8",))
    resource.launch_cache = {"bounds": (torch.empty(1), Mock(), Mock())}
    resource._plans, resource._shared_templates = {}, {}  # pylint: disable=protected-access
    root.groups[0].resources = resource
    root.heap.entries.pop()

    hidden = torch.ones(1, requires_grad=True)
    weights = SimpleNamespace(bindings=(Mock(root=None), Mock(root=None)), physical=(None, None))
    execution = Mock()
    execution.forward.side_effect = lambda *args: autograd.MXFP8ForwardState(hidden.clone(), (), None, root.workspace)
    execution.backward.return_value = (torch.ones_like(hidden), None, None, None, None)

    def _forward():
        return autograd.execute_mxfp8_experts(hidden, None, None, weights, execution)

    old = _forward()
    hmc.drain_local(recovery_id=1)
    hmc.abort_local(recovery_id=1)
    assert not resource.launch_cache and not root.workspace.graphs
    hmc.reinitialize(recovery_id=1)
    with pytest.raises(RuntimeError, match="backward graph invalidated"):
        old.backward()
    execution.backward.assert_not_called()
    _forward().backward()
    assert torch.equal(hidden.grad, torch.ones_like(hidden))


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_recovery_preserves_result_when_logging_fails():
    """A failing application sink cannot turn a success into a failure or mask a device error."""
    lifecycle = recovery._lifecycle  # pylint: disable=protected-access
    original = RuntimeError("drain failed")
    with patch.object(lifecycle._RECOVERY_LOG, "log", side_effect=OSError("log closed")):
        with lifecycle._recovery_stage(3, "WaitEvents"):
            pass
        with pytest.raises(RuntimeError) as caught, lifecycle._recovery_stage(4, "WaitEvents"):
            raise original
        assert caught.value is original


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("fault", ["local", "exchange"])
def test_reinitialize_distinguishes_local_work_from_root_exchange(caplog, monkeypatch, fault):
    """The local outcome must be observable even when the ensuing exchange never succeeds."""
    lifecycle = recovery._lifecycle  # pylint: disable=protected-access
    caplog.set_level("INFO", logger="hyper_multicore.recovery")
    monkeypatch.setattr(lifecycle, "_runtime_invalidated", True)
    monkeypatch.setattr(lifecycle, "_users", 1)
    monkeypatch.setattr(lifecycle, "_load_native", Mock)
    torch_mock = Mock()
    torch_mock.npu.current_device.return_value = lifecycle._device_index
    torch_mock.npu.is_current_stream_capturing.return_value = fault == "local"
    monkeypatch.setattr(lifecycle, "_torch_modules", lambda: (torch_mock, None))
    monkeypatch.setattr(lifecycle, "_describe_root", lambda *_: (0, lifecycle._root_ranks))
    snapshot = lifecycle._RetiredHeap(0, {}, (), ())

    def _exchange(*_args, **_kwargs):
        outcome = "local_failed" if fault == "local" else "local_done"
        assert f"stage=Preflight event={outcome}" in caplog.text
        raise RuntimeError("exchange unavailable")

    monkeypatch.setattr(lifecycle._collective, "exchange", _exchange)
    with pytest.raises(RuntimeError, match="exchange unavailable"):
        lifecycle._reinitialize(snapshot, 2, (), Mock())
    assert "stage=Preflight event=failed" in caplog.text
    assert "stage=Preflight event=ok" not in caplog.text


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_invalid_drain_budget_preserves_admission(monkeypatch):
    """Reject invalid budgets before touching the active Root."""
    with patch.object(recovery, "active_heap") as lookup:
        for value in ("", "invalid", "0", "-1", "nan", "inf", "1.1e9"):
            monkeypatch.setenv("HYPER_MULTICORE_DRAIN_TIMEOUT_SEC", value)
            with pytest.raises(ValueError, match="HYPER_MULTICORE_DRAIN_TIMEOUT_SEC"):
                hmc.drain_local(recovery_id=1)
        lookup.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_lifecycle_lock_uses_remaining_budget():
    """Never exceed the remaining budget when entering the SHMEM critical section."""
    life = recovery._lifecycle
    with patch.object(life, "_lock") as lock, patch.object(life, "time") as clock:
        clock.monotonic.return_value = 10.0
        with pytest.raises(TimeoutError), life._drain_root(10.0):
            pytest.fail("Expired deadline")
        lock.acquire.assert_not_called()
        lock.acquire.return_value = False
        with pytest.raises(TimeoutError, match="lifecycle lock"), life._drain_root(10.25):
            pytest.fail("Contended lock")
        lock.acquire.assert_called_once_with(timeout=0.25)
        lock.release.assert_not_called()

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

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import hyper_multicore as hmc
from hyper_multicore import _automatic
from hyper_multicore.modules.mega_moe import recovery
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager
from tests.common.mark_utils import arg_mark

# pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("interrupt", [False, True])
def test_shared_recovery_and_stale_abort(interrupt: bool) -> None:
    """A duplicate exit cannot retire two heaps. Shared owners rebind once before replay."""
    heap = _HeapManager(None, torch.empty(1))
    workspace = Mock(in_use=False, closing=False)
    heap.entries.append(SimpleNamespace(workspace=workspace))
    heap.retire = Mock(return_value=(object(), (), ()))
    heap.rebind = Mock()
    groups = []
    for binding in range(2):
        resource = Mock(spec=recovery.Resources, heap_manager=heap, workspace=workspace)
        resource.spec = SimpleNamespace(device_replica_planner=True)
        resource.placement = SimpleNamespace(pool=None)
        groups.append(SimpleNamespace(resources=resource, binding_id=binding))

    def rebuild(snapshot: object, recovery_id: int, manifest: tuple, restore: Callable) -> None:
        """Check that reinitialization uses the exact frozen bindings."""
        assert snapshot is heap.retire.return_value[0]
        assert recovery_id == 4
        assert [item[0] for item in manifest[0]] == [0, 1]
        restore((), {})

    with (patch.object(_automatic, "_CLEANUP", _automatic._Cleanup()),
          patch.object(recovery, "active_heap", return_value=heap),
          patch.object(recovery._RESOURCE_MANAGER, "recovery_groups", return_value=groups),
          patch.object(recovery._lifecycle, "_reinitialize", side_effect=rebuild),
          patch.object(_automatic, "mark_process_terminating") as terminate):
        cleanup = _automatic._CLEANUP
        callback = Mock()
        cleanup.callback = callback
        hmc.abort_local(recovery_id=4)
        hmc.abort_local(recovery_id=4)
        heap.retire.assert_called_once()
        for group in groups:
            group.resources.reset_execution.assert_called_once()
        with pytest.raises(RuntimeError, match="retired"), heap.access():
            pytest.fail("Suspended heap accepted an execution")
        if interrupt:
            cleanup.close()
            callback.assert_not_called()
            with pytest.raises(RuntimeError, match="terminating"):
                hmc.reinitialize(recovery_id=4)
            heap.rebind.assert_not_called()
            return

        with patch.object(_automatic, "exchange") as exchange:
            with pytest.raises(RuntimeError, match="recovery"):
                recovery._RESOURCE_MANAGER.close_groups()
            exchange.assert_not_called()
        with pytest.raises(RuntimeError, match="recovery"):
            _automatic.require_running()
        hmc.reinitialize(recovery_id=4)
        _automatic.require_running()
        heap.rebind.assert_called_once()
        workspace.reset_protocol.assert_called_once()
        with heap.access():
            assert heap.last_recovery_id == 4
        terminate.assert_not_called()

        with pytest.raises(ValueError, match="new recovery_id"):
            hmc.abort_local(recovery_id=4)
        terminate.assert_called_once()
        heap.retire.assert_called_once()
        assert heap.state == "failed"


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("invalid_id", [True, -1, 1.5])
def test_invalid_recovery_id(invalid_id: object) -> None:
    """Invalid epochs cannot retire storage or allow subsequent training."""
    heap = _HeapManager(None, torch.empty(1))
    with (patch.object(_automatic, "_CLEANUP", _automatic._Cleanup()),
          patch.object(recovery, "active_heap", return_value=heap),
          patch.object(_automatic, "mark_process_terminating") as terminate,
          patch.object(heap, "retire") as retire):
        with pytest.raises(ValueError, match="recovery_id"):
            hmc.abort_local(recovery_id=invalid_id)
        retire.assert_not_called()
        terminate.assert_called_once()
        assert heap.state == "failed"


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_replica_protocol_rebind() -> None:
    """A new bank advances once, clearing protocol words without touching payloads."""
    pool = recovery.MXGradientPool.__new__(recovery.MXGradientPool)
    pool.ranks, pool.guest_slots = 2, 1
    pool.generation, pool.cache_generation = 3, 10
    pool.pipeline, pool.prefetch = None, Mock()
    banks = tuple(torch.full((16384,), -1, dtype=torch.int32) for _ in range(4))
    with (patch.object(torch, "npu", SimpleNamespace(Event=Mock()), create=True),
          patch.object(pool, "_bank_shapes", return_value=[()] * len(banks))):
        pool.bind_restarted_allocations(None, torch.bfloat16, None, 0, banks)
        pool.reset_protocol({"data_engine": "mte_udma", "udma_qp_count": 8})
    assert pool.prefetch.generation == pool.generation == 4
    assert pool.cache_generation == pool.prefetch.epoch == 0
    assert not pool.used and not pool.prefetch.leased
    flags = 3 * pool.flag_words + pool._completion_words
    for bank, words in ((banks[2], flags), (banks[-1], pool.prefetch.flags_bytes // 4)):
        assert torch.all(bank[:words] == 0)
        assert torch.all(bank[words:] == -1)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_controller_hold_spans_isolation_and_release() -> None:
    """A shutdown before local abort or after local rebind must never enter peer cleanup."""
    with patch.object(_automatic, "_CLEANUP", _automatic._Cleanup()):
        cleanup = _automatic._CLEANUP
        cleanup.callback = Mock()
        release = hmc.hold_for_recovery()
        with pytest.raises(RuntimeError, match="recovery"):
            _automatic.require_running()
        release()
        _automatic.require_running()

        retry = hmc.hold_for_recovery()
        with pytest.raises(RuntimeError, match="recovery"):
            release()
        _automatic.suspend_for_recovery()
        with pytest.raises(RuntimeError, match="recovery"):
            retry()
        _automatic.resume_after_recovery()
        with pytest.raises(RuntimeError, match="recovery"):
            _automatic.require_running()
        cleanup.close()
        cleanup.callback.assert_not_called()
        with pytest.raises(RuntimeError, match="terminating"):
            retry()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_shutdown_before_abort() -> None:
    """An unconfirmed isolation must not release old storage through process group shutdown."""
    with patch.object(_automatic, "_CLEANUP", _automatic._Cleanup()):
        cleanup = _automatic._CLEANUP
        cleanup.callback = Mock()
        hmc.hold_for_recovery()
        cleanup.close()
        cleanup.callback.assert_not_called()
        with pytest.raises(RuntimeError, match="terminating"):
            hmc.abort_local(recovery_id=1)

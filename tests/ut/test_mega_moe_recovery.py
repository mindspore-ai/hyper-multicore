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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import hyper_multicore as hmc
from hyper_multicore.modules.mega_moe import recovery
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_shared_recovery_and_stale_abort():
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

    def rebuild(_snapshot, _rid, _manifest, restore):
        restore((), {})

    # pylint: disable=protected-access
    with (patch.object(recovery, "active_heap", return_value=heap),
          patch.object(recovery._RESOURCE_MANAGER, "recovery_groups", return_value=groups),
          patch.object(recovery._lifecycle, "_reinitialize", side_effect=rebuild),
          patch.object(recovery._automatic, "mark_process_terminating") as terminate):
        hmc.abort_local(recovery_id=4)
        hmc.abort_local(recovery_id=4)
        heap.retire.assert_called_once()
        for group in groups:
            group.resources.reset_execution.assert_called_once()
        with pytest.raises(RuntimeError, match="retired"), heap.access():
            pytest.fail("Suspended heap accepted an execution")
        hmc.reinitialize(recovery_id=4)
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
@pytest.mark.parametrize("case", ["ok", "active", "missing", "leased", "pending", "failed", "wrong_id"])
def test_local_drain_before_device_stop(case):
    """Never release a heap on an event error or accept a stale recovery generation."""
    heap = _HeapManager(None, torch.empty(1))
    workspace = Mock(in_use=case == "active", closing=False, used=case != "missing")
    pool = Mock(spec=recovery.MXGradientPool, in_use=False, closed=False, graphs=(), used=True)
    pool.prefetch = Mock(leased=case == "leased", used=True, epoch=25)
    pool.completion_event = Mock()
    heap.entries = [SimpleNamespace(workspace=owner) for owner in (workspace, pool)]
    resource = Mock(spec=recovery.Resources, heap_manager=heap, workspace=workspace)
    resource.spec = SimpleNamespace(device_replica_planner=True)
    resource.placement = SimpleNamespace(pool=pool)
    group = SimpleNamespace(resources=resource, binding_id=1)
    if case == "pending":
        heap.pending_recovery = object()
    if case == "failed":
        pool.prefetch.consumed.synchronize.side_effect = RuntimeError("event failed")
    with (patch.object(recovery, "active_heap", return_value=heap),
          patch.object(recovery._RESOURCE_MANAGER, "recovery_groups", return_value=[group]),
          patch.object(recovery._automatic, "mark_process_terminating"),
          patch.object(heap, "retire", return_value=(object(), (), ())) as retire):
        if case in ("active", "missing", "leased", "pending", "failed"):
            with pytest.raises(RuntimeError):
                hmc.drain_local(recovery_id=2)
            if case == "failed":
                with pytest.raises(RuntimeError), heap.access():
                    pytest.fail("Reopened a failed heap")
            retire.assert_not_called()
            return
        assert hmc.drain_local(recovery_id=2) == (25,)
        for event in (workspace.completion_event, pool.completion_event, pool.prefetch.consumed):
            event.synchronize.assert_called_once()
        with pytest.raises(RuntimeError, match="frozen"), heap.access():
            pytest.fail("Accepted work while waiting for peer drains")
        if case == "wrong_id":
            with pytest.raises(RuntimeError):
                hmc.abort_local(recovery_id=3)
            retire.assert_not_called()
        else:
            hmc.abort_local(recovery_id=2)
            retire.assert_called_once()

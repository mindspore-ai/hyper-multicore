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

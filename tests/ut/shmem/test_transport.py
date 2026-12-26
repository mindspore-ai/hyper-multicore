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
"""Communication provider contracts without a device."""
from unittest.mock import Mock

import pytest

from hyper_multicore import shmem
from hyper_multicore.shmem._comm.lease import RuntimeLease
from hyper_multicore.shmem._transport import requested_transport, runtime_transport


def test_lease_preserves_binding_and_failed_transitions(monkeypatch):
    """Retry failed acquire or release, preserving exactly one reference."""
    monkeypatch.setattr(shmem, "root_members", tuple)
    acquire = Mock(side_effect=[RuntimeError("bootstrap"), None])
    release = Mock(side_effect=[RuntimeError("busy"), None])
    monkeypatch.setattr(shmem, "acquire", acquire)
    monkeypatch.setattr(shmem, "release", release)
    lease = RuntimeLease(shmem, (1, 3), "npu:1")
    with pytest.raises(RuntimeError, match="bootstrap"):
        lease.acquire(4096)
    lease.release()
    release.assert_not_called()
    assert lease.acquire(4096)
    assert not lease.acquire(4096)
    assert acquire.call_count == 2
    lease.check_binding([1, 3], "npu:1")
    for group, device in (((3, 1), "npu:1"), ((1, 3), "npu:0")):
        with pytest.raises(RuntimeError, match="ordered Root"):
            lease.check_binding(group, device)
    with pytest.raises(RuntimeError, match="busy"):
        lease.release()
    assert lease.attached
    lease.release()
    lease.release()
    assert not lease.attached
    assert release.call_count == 2


def test_transport_tracks_runtime_rebuild(monkeypatch):
    """Re-read capabilities at binding time and never probe for an explicit MTE task."""
    state = Mock(side_effect=[{"config": None}, {"config": {"data_engine": "mte_udma", "udma_qp_count": 4}},
                              {"config": {"data_engine": "mte"}}, {"config": {"data_engine": "mte"}}])
    monkeypatch.setattr(shmem, "debug_state", state)
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    assert requested_transport() == "udma"
    assert runtime_transport("mte") == ("mte", 0)
    state.assert_not_called()
    assert runtime_transport() == (None, 0)
    assert runtime_transport() == ("udma", 4)
    assert runtime_transport() == ("mte", 0)
    with pytest.raises(ValueError, match="UDMA tasks"):
        runtime_transport("udma")

# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Offline queue assignment without any device or SHMEM dependency."""
from unittest.mock import Mock

import pytest

from hmc_sdk.providers.comm.peers import PeerWorkers, rank_order, validate_channel_owners
from hmc_sdk.providers.comm.streams import PeerStreamBatch


def test_relative_order_and_noncontiguous_workers():
    """Rotate peers independent of worker numbering, including more peers than lanes."""
    assert rank_order(3, 5) == (3, 4, 0, 1, 2)
    owners = PeerWorkers(3, 5, (6, 8, 17))
    assert [owners.worker(peer, 0) for peer in (4, 0, 1, 2)] == [8, 17, 6, 8]
    assert owners.local_workers == (6, 8, 17)
    assert [owners.worker(3, tile) for tile in range(4)] == [6, 8, 17, 6]
    assert [owners.worker(4, tile, independent_read=True) for tile in range(3)] == [8] * 3


def test_striping_never_moves_an_exclusive_channel():
    """Only independent reads and self copies can use extra workers."""
    workers = PeerWorkers(1, 2, (10, 20, 30, 40, 50))
    assert [workers.worker(0, i) for i in range(4)] == [20] * 4
    assert [workers.worker(0, i, independent_read=True) for i in range(4)] == [20, 40, 20, 40]
    assert workers.local_workers == (10, 30, 40, 50)
    assert [workers.worker(1, i) for i in range(4)] == [10, 30, 40, 50]
    validate_channel_owners([(2, 0, 3), (2, 1, 5), (3, 1, 3), (2, 0, 3)])
    with pytest.raises(ValueError, match="peer 2/QP 1"):
        validate_channel_owners([(2, 1, 3), (2, 0, 3), (2, 1, 5)])


def test_invalid_peer_bindings():
    """Reject invalid groups, empty or duplicate lane sets and unknown peers."""
    with pytest.raises(ValueError):
        rank_order(2, 2)
    for workers in ((), (4, 4)):
        with pytest.raises(ValueError):
            PeerWorkers(0, 1, workers)
    with pytest.raises(ValueError):
        PeerWorkers(0, 1, (6,)).worker(-1, 0)


def test_peer_streams_only_fence_active_lanes():
    """A subsequent small transfer must not wait on unused lanes of a prior batch."""
    pool = []
    first = PeerStreamBatch(pool, 2, "ready", Mock)
    assert not first.record_completion(Mock)
    streams = [first.for_peer(peer) for peer in (3, 3, 1, 2)]
    assert streams == [pool[0], pool[0], pool[1], pool[0]]
    for event, lane in zip(first.record_completion(Mock), pool, strict=True):
        lane.wait_event.assert_called_once_with("ready")
        event.record.assert_called_once_with(lane)
    second = PeerStreamBatch(pool, 2, "again", Mock)
    assert second.for_peer(1) is pool[0]
    event, = second.record_completion(Mock)
    event.record.assert_called_once_with(pool[0])
    assert len(pool) == 2
    pool[1].wait_event.assert_called_once_with("ready")


@pytest.mark.parametrize("failure", ["create", "record"])
def test_partial_fence_drains_every_used_lane_and_retains_failed_wait(failure):
    """A later failed fence invalidates the whole tuple, including earlier and unvisited lanes."""
    lanes = [Mock() for _ in range(4)]
    batch = PeerStreamBatch(lanes, 4, Mock(), Mock())
    for peer in (1, 2, 3, 1):
        batch.for_peer(peer)
    error = ValueError("missing fence")
    second = Mock()
    second.record.side_effect = error
    factory = Mock(side_effect=[Mock(), error if failure == "create" else second])
    lanes[1].synchronize.side_effect = [RuntimeError("busy"), None]
    with pytest.raises(ValueError) as caught:
        batch.record_completion(factory)
    assert caught.value is error and "busy" in str(error.__cause__)
    batch.synchronize()
    batch.synchronize()
    assert [lane.synchronize.call_count for lane in lanes] == [1, 2, 1, 0]

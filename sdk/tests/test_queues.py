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
"""Standalone placement, queue bounds and wire layout without product runtime objects."""
import struct

import pytest

from hmc_sdk.core.queues import (
    EXPLICIT_QUEUE_LAYOUT, FIFO_CANDIDATE_QUEUE_LAYOUT, MAX_READY_LOOKAHEAD, SPLIT_QUEUE_LAYOUT,
    QueueView, encode_queues, place_queues, read_queue, strided_views,
)
from hmc_sdk.core.resources import CoreSpec


def test_strided_queues_allow_unequal_resources_and_empty_lanes():
    """The SDK uses the supplied counts without inferring a fixed hardware ratio."""
    cores = CoreSpec(2, 3)
    records = strided_views(1, 2, 0, 5) + strided_views(4, 3, MAX_READY_LOOKAHEAD, 5)
    image = encode_queues(cores, (1, 4), records, layout=EXPLICIT_QUEUE_LAYOUT)
    assert len(image) == 5 * 24
    assert struct.unpack_from("<6I", image, 24) == (1, 1, 0, 2, 0, 5)
    assert struct.unpack_from("<6I", image, 48) == (0, 4, 256, 3, 0, 5)
    with pytest.raises(ValueError, match="cover every original"):
        encode_queues(cores, (1, 4), records[:-1] + records[-2:-1], layout=EXPLICIT_QUEUE_LAYOUT)


def test_template_and_candidate_roles_keep_stable_order():
    """Exclude templates, then preserve ownership and each subqueue's order."""
    cores = CoreSpec(1, 1)
    before = ([1], [2, 3, 4, 5, 6])
    vectors = [[6, 3, 2, 5]]
    result = place_queues(cores, before, [[1]], vectors, poll_interval_us=10, candidate_tasks={2, 3},
                          template_tasks={4}, fifo_candidates={6}, candidate_depths=(1, 8))
    vectors[0].clear()
    assert result.cube_indices == (1,)
    assert result.vector_indices == (5, 3, 2, 6)
    assert result.splits == (1, 1)
    assert result.fifo_begins == (1, 3)
    image = encode_queues(cores, (1, 4), result.records, layout=FIFO_CANDIDATE_QUEUE_LAYOUT,
                          splits=result.splits, depths=result.candidate_depths, fifo_begins=result.fifo_begins)
    assert struct.unpack_from("<6I", image, 48) == (1, 1, 1, 8, 1, 3)


def test_queue_rejects_overlap_and_invalid_splits():
    """A task cannot simultaneously be a FIFO and a windowed candidate."""
    cores = CoreSpec(1, 1)
    with pytest.raises(ValueError, match="every candidate"):
        place_queues(cores, ([0], [1]), [[0]], [[1]], poll_interval_us=10, candidate_tasks={1}, fifo_candidates={1})
    with pytest.raises(ValueError, match="lookahead"):
        strided_views(1, 1, 257, 5)
    with pytest.raises(ValueError, match="rescan"):
        encode_queues(cores, (1, 1), strided_views(1, 1, 0, 5) * 2,
                      layout=SPLIT_QUEUE_LAYOUT, splits=(1, 0))


@pytest.mark.parametrize("invalid", [{"stride": -1}, {"poll_interval_us": 1 << 32}, {"ready_depth": False}])
def test_invalid_unsigned_wire_fields_fail_before_packing(invalid):
    """Integer conversions cannot mask malformed worker records."""
    record, = strided_views(1, 1, 0, 5)
    with pytest.raises(ValueError, match="Invalid worker queue view"):
        encode_queues(CoreSpec(1, 1), (1, 1), (record, record._replace(**invalid)), layout=EXPLICIT_QUEUE_LAYOUT)


def test_read_priority_regions_with_nonzero_origin():
    """Window and FIFO positions are absolute even after another worker's tasks."""
    view = QueueView(2, 7, 1, 1, 1, 3)
    assert read_queue(range(10), view, 3, 5) == ([2, 3, 4, 5, 6], [3, 4], [5, 6])
    for split, fifo in ((1, 2), (4, 3), (4, 8)):
        with pytest.raises(ValueError, match="bounds"):
            read_queue(range(10), view, split, fifo)


def test_read_strided_primary_and_empty_worker():
    """Strided owners cannot absorb a neighboring lane as a candidate."""
    view = QueueView(1, 8, 1, 3, 1, 3)
    assert read_queue(range(8), view, 8, 8) == ([1, 4, 7], [], [])
    assert read_queue(range(8), view._replace(begin=8), 8, 8) == ([], [], [])
    with pytest.raises(ValueError, match="contiguous"):
        read_queue(range(8), view, 4, 8)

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
"""External components can compile local static plans without product imports."""
from dataclasses import FrozenInstanceError
from enum import Enum

import pytest

from hmc_sdk.core.graph import ComputeGraph, OperatorNode, SplitSpec, TensorSpec, TilePartition
from hmc_sdk.core.layout import DenseLayout
from hmc_sdk.core.writer import PlanWriter, compile_plan


class _Stage(Enum):
    SCALE = "scale"


def _graph(partition):
    graph = ComputeGraph()
    output = TensorSpec("result", [partition.extent], 0)
    spec = SplitSpec(None, lambda part: part.count)
    node = OperatorNode("scale", _Stage.SCALE, [], [output], [], partition.tile, spec, 0, None)
    graph.add_op(node)
    graph.propagate_splits(partition)
    return graph


def _scale(node, writer):
    writer.emit(2, 101, node.task_num, node.split_value, signals=0)


def _reverse(node, writer):
    _scale(node, writer)
    writer.reorder(2, reversed(writer.spans[0].ids))


def test_program_local_builders_cover_same_tail():
    """Same name and inputs can use different policies with identical work."""
    graph = _graph(TilePartition(65, 32))
    programs = ({"default": _scale}, {"default": _reverse})
    first, second = (compile_plan(graph, program["default"], workers={2: 2}, event_capacity=1)
                     for program in programs)
    assert first.workers == second.workers == ((2, 2),)
    assert first.spans == second.spans
    assert first.thresholds == second.thresholds == ((0, 3),)
    assert first.queues == ((2, (0, 1, 2)),)
    assert second.queues == ((2, (2, 1, 0)),)
    assert graph.get_op("scale").outputs[0].split_num == 3
    with pytest.raises(FrozenInstanceError):
        first.spans[0].opcode = 12


def test_counted_event_releases_all_readers():
    """A late producer must supply the last credit before either reader runs."""
    writer = PlanWriter({1: 1, 2: 2}, 5, 2)
    writer.emit(2, 101, 2, 32, waits=0, signals=1)
    writer.emit(1, 201, 3, 64, signals=0)
    first = writer.finalize()
    assert dict(first.thresholds) == {0: 3, 1: 2}
    with pytest.raises(RuntimeError, match="already finalized"):
        writer.reorder(2, [1, 0])
    with pytest.raises(RuntimeError, match="already finalized"):
        writer.emit(2, 101, 1, 32)
    with pytest.raises(RuntimeError, match="already finalized"):
        writer.finalize()


@pytest.mark.parametrize("ids", [(0,), (0, 0), (1, 2), (0, 1, 1)])
def test_reject_incomplete_or_foreign_queue(ids):
    """Reordering cannot discard, duplicate or move tasks across core types."""
    writer = PlanWriter({1: 1, 2: 1}, 3, 2)
    writer.emit(1, 10, 2, 1)
    writer.emit(2, 11, 1, 1)
    with pytest.raises(ValueError, match="membership"):
        writer.reorder(1, ids)


@pytest.mark.parametrize("events", [(None, None), (0, 1)])
def test_missing_or_cyclic_dependency(events):
    """Reject nonexistent producers and interdependent first tasks."""
    writer = PlanWriter({1: 1, 2: 1}, 2, 2)
    writer.emit(1, 10, 1, 1, waits=1, signals=events[0])
    writer.emit(2, 11, 1, 1, waits=0, signals=events[1])
    with pytest.raises(ValueError, match="Missing producer|Unreachable"):
        writer.finalize()


def test_blocked_last_credit_in_same_lane():
    """A reader cannot run ahead of the last producer on its own FIFO lane."""
    writer = PlanWriter({2: 1}, 3, 1)
    writer.emit(2, 10, 3, 1, waits=(None, 0, None), signals=(0, None, 0))
    with pytest.raises(ValueError, match="Unreachable"):
        writer.finalize()
    writer = PlanWriter({2: 1}, 3, 1)
    writer.emit(2, 10, 3, 1, waits=(None, 0, None), signals=(0, None, 0))
    writer.reorder(2, [0, 2, 1])
    assert writer.finalize().thresholds == ((0, 2),)


@pytest.mark.parametrize("args,kwargs", [
    ((3, 10, 1, 1), {}), ((2, 10, 0, 1), {}), ((2, 10, 3, 1), {}),
    ((2, -1, 1, 1), {}), ((2, 10, 1, 1 << 32), {}), ((2, 10, 1, 1), {"signals": 2}),
    ((2, 10, 1, 1), {"waits": -1}), ((2, 10, 1, 1), {"signals": [1, 1]}),
    ((2, 10, 1, 1), {"poll_interval_us": -1}),
])
def test_invalid_batch_is_atomic(args, kwargs):
    """A rejected batch cannot leave partial descriptors or scheduled tasks."""
    writer = PlanWriter({2: 1}, 2, 2)
    with pytest.raises(ValueError):
        writer.emit(*args, **kwargs)
    assert writer.count == 0
    with pytest.raises(ValueError, match="coverage"):
        writer.finalize()


def test_wrong_component_count_and_invalid_dimensions():
    """Validate resource limits and enforce per-node coverage."""
    with pytest.raises(ValueError, match="Incorrect task count"):
        compile_plan(_graph(TilePartition(32, 32)), lambda *_: None, workers={2: 1}, event_capacity=0)
    with pytest.raises(ValueError, match="Worker"):
        PlanWriter({2: 0}, 1, 0)
    with pytest.raises(ValueError, match="positive"):
        TilePartition(1, 0)


def test_runtime_size_and_component_extension():
    """Cover zero extension, alignment, the last representable byte and overflow."""
    layout = DenseLayout(fixed_bytes=64, task_bytes=12, event_bytes=20, minimum_events=16)
    assert layout.size(0, 16) == 384
    assert layout.size(16, 16, extension_bytes=8) == 584
    assert layout.size(0, 16, extension_bytes=(1 << 32) - 385) == (1 << 32) - 1
    with pytest.raises(ValueError, match="uint32"):
        layout.size(0, 16, extension_bytes=(1 << 32) - 384)
    with pytest.raises(ValueError, match="event_capacity"):
        layout.size(0, 0)
    with pytest.raises(ValueError, match="task_capacity"):
        layout.size(1, 16)
    with pytest.raises(ValueError, match="extension_bytes"):
        layout.size(0, 16, extension_bytes=-1)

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
"""Check the FIFO contract for CP and the single process replay switch."""

from unittest.mock import Mock

import pytest
import torch

from hyper_multicore.modules.mega_kda.plan import check_prefix_group
from hyper_multicore.modules.mega_kda.resources import MegaKdaBuffers
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.tasks import mega_kda_plan as plan
from hyper_multicore.tasks.mega_kda_plan import build_schedule, replay_enabled
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, RuntimeConfigC, TaskType


def check_lanes(cfg: RuntimeConfigC, kind: int, expected: list[str]) -> None:
    """Check the phase order and descriptor fields in each worker lane."""
    width = 24 * (1 + kind)
    queue = (cfg.cube_task_indices, cfg.vector_task_indices)[kind]
    assert cfg.task_index_num[kind] == len(expected) * width
    for lane in range(width):
        stripe = queue[lane : cfg.task_index_num[kind] : width]
        for name, task_id in zip(expected, stripe):
            task = cfg.all_tasks[task_id]
            assert task.task_type == getattr(TaskType, "TASK_KDA_" + name)
            assert (task.task_index, task.task_split_num) == (lane, width)
            assert task.num_inputs == task.num_outputs == 0
            assert task.trigger_event == task.dependent_event == EVENT_INVALID_ID


@pytest.mark.parametrize("rank", [0, 1, 2, 15])
@pytest.mark.parametrize("replay", [False, True])
def test_prefix_lanes(rank, replay):
    cfg = build_schedule("forward", 24, cp=16, rank=rank, replay=replay)
    paired = ["PREPARE", "SCAN"]
    if replay and rank >= 2:
        paired.extend(["CONFIRM", "OUTPUT"])
    check_lanes(cfg, 0, paired)
    extra = ["CONFIRM"] if replay and rank == 1 else []
    check_lanes(cfg, 1, ["HALO", "CONV"] + paired + extra + ["COMPLETE"])


def test_backward_decode_lanes():
    bwd = build_schedule("backward", 24, cp=16, rank=15)
    dec = build_schedule("decode", 24)
    for kind in (0, 1):
        check_lanes(bwd, kind, ["NORM_GRAD", "RECOMPUTE", "STATE_GRAD", "WY_GRAD", "CONV_GRAD"])
        check_lanes(dec, kind, ["DECODE"])


def test_replay_is_process_scoped(monkeypatch):
    """Keep the selected replay policy stable across environment changes."""
    key = "HYPER_MEGA_KDA_PREFIX_REPLAY"
    replay_enabled.cache_clear()
    try:
        monkeypatch.delenv(key, raising=False)
        assert not replay_enabled()
        monkeypatch.setenv(key, "1")
        assert not replay_enabled()
        replay_enabled.cache_clear()
        assert replay_enabled()
        replay_enabled.cache_clear()
        monkeypatch.setenv(key, "invalid")
        with pytest.raises(ValueError):
            replay_enabled()
    finally:
        replay_enabled.cache_clear()


@pytest.mark.parametrize("flag,peer,error", [("1", 0, True), ("0", 1, True), ("bad", 0, True), ("1", 1, False)])
def test_replay_group(monkeypatch, flag, peer, error):
    """Reject inconsistent replay flags before the first cross-rank scan."""

    seen = []

    def reduce(flags: torch.Tensor, op: object, group: str) -> None:
        """Inject the peer replay setting into a simulated MAX reduction."""
        assert op == torch.distributed.ReduceOp.MAX
        seen.append(group)
        flags[peer] = 1

    monkeypatch.setenv("HYPER_MEGA_KDA_PREFIX_REPLAY", flag)
    monkeypatch.setattr("torch.distributed.all_reduce", reduce)
    replay_enabled.cache_clear()
    try:
        if error:
            with pytest.raises(ValueError, match="All PrefixSum ranks"):
                check_prefix_group("cp", "cpu")
        else:
            check_prefix_group("cp", "cpu")
        assert seen == ["cp"]
    finally:
        replay_enabled.cache_clear()


@pytest.mark.parametrize("direction", ["forward", "backward", "decode"])
def test_reused_layout_matches_serialized_graph(monkeypatch, direction):
    """Compare cached schedules to a freshly serialized graph on each rank."""

    def as_bytes(device: torch.device, direction: str, cubes: int, cp: int, rank: int, replay: bool) -> bytes:
        """Serialize the schedule without an accelerator transfer."""
        assert device.type == "cpu"
        return serialize_runtime_config(build_schedule(direction, cubes, cp, rank, replay))

    monkeypatch.setattr(plan, "_device_schedule", as_bytes)
    device = torch.device("cpu", 0)
    for cp, rank in [(1, 0), (2, 1), (4, 1), (4, 2), (16, 0), (16, 1), (16, 15)]:
        for replay in (False, True):
            actual = plan.schedule_for_layout(device, direction, 24, cp, rank, replay)
            assert actual == as_bytes(device, direction, 24, cp, rank, replay)


def test_buffer_handoff(monkeypatch):
    """Require a wait when consecutive users select different streams."""

    dev = torch.device("cpu")
    device = Mock(type="npu")
    a, b = Mock(device=dev, stream_id=1), Mock(device=dev, stream_id=2)
    event = Mock()
    npu = Mock()
    npu.Event.return_value = event
    npu.current_stream.side_effect = [a, a, b, a]
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    tensors = [Mock() for _ in range(4)]
    buffers = MegaKdaBuffers(*tensors)
    for stream in (a, a, b, a):
        active = buffers.prepare_stream(device)
        assert active is stream
        buffers.record_completion(active)
    assert event.record.call_count == 4
    a.wait_event.assert_called_once_with(event)
    b.wait_event.assert_called_once_with(event)
    assert all(t.record_stream.call_count == 3 for t in tensors)


def test_training_stream_cache_tracks_current_device_and_stream(monkeypatch):
    """Invalidate the cached stream on device and stream changes."""

    device = Mock(type="npu", index=0)
    other = Mock(type="npu", index=1)
    a, b, c = (Mock(device=dev, stream_id=idx) for dev, idx in ((device, 1), (device, 2), (other, 2)))
    npu = Mock()
    npu.current_stream.side_effect = [a, b, c, a]
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    accelerator = Mock()
    accelerator.current_stream.side_effect = [
        Mock(device=s.device, stream_id=s.stream_id) for s in (a, b, b, c, a)
    ]
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    tensors = [Mock() for _ in range(4)]
    pool = MegaKdaBuffers(*tensors)
    for stream in (a, a, b, b, c, a):
        active = pool.prepare_training_stream(stream.device)
        assert active is stream
        pool.record_completion(active)
    assert npu.current_stream.call_count == 4
    assert pool.completion_event.record.call_count == 6
    assert all(t.record_stream.call_count == 4 for t in tensors)
    for stream in (a, b, c):
        stream.wait_event.assert_called_once_with(pool.completion_event)


def test_training_stream_falls_back_without_accelerator(monkeypatch):
    """Exercise stream lookup without an available accelerator."""

    monkeypatch.setattr(torch, "accelerator", None, raising=False)
    pool = MegaKdaBuffers(Mock(), Mock(), Mock(), Mock())
    pool.last_stream = Mock()
    device = Mock(type="npu", index=1)
    monkeypatch.setattr(pool, "prepare_stream", Mock())
    assert pool.prepare_training_stream(device) is pool.prepare_stream.return_value
    pool.prepare_stream.assert_called_once_with(device)

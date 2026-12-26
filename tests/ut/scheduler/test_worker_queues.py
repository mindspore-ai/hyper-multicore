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
"""Exercise the real Python/C++ queue ABI, coverage and uneven per-worker schedules."""
from __future__ import annotations

from typing import TYPE_CHECKING
import ctypes
import struct

import pytest

from hyper_multicore.scheduler.runtime import allocate_runtime_config, serialize_runtime_config, copy_runtime_config
from hyper_multicore.scheduler.worker_queues import install_strided_worker_queues, install_worker_queues
from tests.ut.scheduler import test_runtime_serialization as abi

if TYPE_CHECKING:
    from hyper_multicore.scheduler import RuntimeConfigC


def configuration() -> RuntimeConfigC:
    """Build a mixed Cube and Vector runtime fixture."""
    cfg = allocate_runtime_config(16, num_workers=4)
    cfg.task_num = 6
    cfg.task_index_num[0] = 2
    cfg.task_index_num[1] = 4
    cfg.cube_task_indices[:2] = [0, 1]
    cfg.vector_task_indices[:4] = [2, 3, 4, 5]
    return cfg


def test_explicit_intervals_preserve_original_work():
    """Check that explicit queue intervals cover the original tasks exactly once."""
    cfg = configuration()
    result = install_worker_queues(cfg, [[0, 1], []], [[2], [], [3, 4, 5], []],
                                   cube_ready_depth=8, vector_ready_depths=[0, 0, 8, 0])
    assert cfg.queue_layout == 0
    assert [(q.begin, q.end, q.ready_depth) for q in result.worker_queues] == [
        (0, 2, 8), (2, 2, 8), (0, 1, 0), (1, 1, 0), (1, 4, 8), (4, 4, 0)]
    raw = serialize_runtime_config(result)
    clone = copy_runtime_config(result)
    assert serialize_runtime_config(clone) == raw
    offset = struct.unpack_from('<I', raw, 44)[0]
    assert len(raw) == offset + 6 * 24
    assert struct.unpack_from('<6I', raw, offset + 4 * 24) == (1, 4, 8, 1, 1, 10)


@pytest.mark.parametrize('cubes,vectors', [([[0], [0]], [[2], [3], [4], [5]]),
                                         ([[0], [1]], [[2], [3], [4], []])])
def test_missing_or_duplicate_tasks_rejected(cubes, vectors):
    """Reject explicit queues with incomplete or duplicate work."""
    with pytest.raises(ValueError, match='exactly once'):
        install_worker_queues(configuration(), cubes, vectors)


def test_extended_image_is_accepted_by_production_cpp_reader():
    """Pass the extended runtime image to the production C++ reader."""
    # Compile and run the same production header used by the independent ABI suite.
    abi.TestRuntimeCppReader.setUpClass()
    reader = abi.TestRuntimeCppReader.reader
    cfg = install_worker_queues(configuration(), [[0], [1]], [[2, 3], [], [4, 5], []])
    raw = serialize_runtime_config(cfg)
    assert reader.valid_runtime(ctypes.create_string_buffer(raw), len(raw), 4096)
    assert not reader.valid_runtime(ctypes.create_string_buffer(raw), len(raw) - 1, 4096)
    damaged = bytearray(raw)
    offset = struct.unpack_from('<I', damaged, 44)[0]
    struct.pack_into('<I', damaged, offset + 4, 99)
    assert not reader.valid_runtime(ctypes.create_string_buffer(bytes(damaged)), len(raw), 4096)


def test_queue_split_is_validated_by_host_and_native_reader():
    """Check queue split is validated by host and native reader."""
    cfg = install_worker_queues(
        configuration(), [[0, 1], []], [[2], [], [3, 4, 5], []], candidate_tasks=range(4, 5),
    )
    assert list(cfg.vector_task_indices[:4]) == [2, 3, 5, 4]
    assert cfg.worker_queue_splits == (2, 2, 1, 1, 3, 4)
    assert serialize_runtime_config(copy_runtime_config(cfg)) == serialize_runtime_config(cfg)
    raw = serialize_runtime_config(cfg)
    offset = struct.unpack_from('<I', raw, 44)[0]
    assert struct.unpack_from('<6I', raw, offset + 6 * 24) == cfg.worker_queue_splits

    abi.TestRuntimeCppReader.setUpClass()
    reader = abi.TestRuntimeCppReader.reader
    assert reader.valid_runtime(ctypes.create_string_buffer(raw), len(raw), 4096)
    assert not reader.valid_runtime(ctypes.create_string_buffer(raw), len(raw) - 1, 4096)
    damaged = bytearray(raw)
    struct.pack_into('<I', damaged, offset + 6 * 24 + 4 * 4, 0)
    assert not reader.valid_runtime(ctypes.create_string_buffer(bytes(damaged)), len(damaged), 4096)
    cfg.worker_queues[4].wait_mode = 0
    with pytest.raises(ValueError, match='periodic rescan'):
        serialize_runtime_config(cfg)


def test_strided_views_preserve_master_placement_and_wait_contract():
    """Check strided assignments and their wait policy."""
    cfg = configuration()
    install_strided_worker_queues(cfg)
    assert cfg.queue_layout == 2
    assert [(q.begin, q.end, q.stride, q.ready_depth, q.wait_mode, q.poll_interval_us)
            for q in cfg.worker_queues] == [
        (0, 2, 2, 0, 0, 5), (1, 2, 2, 0, 0, 5),
        (0, 4, 4, 256, 0, 5), (1, 4, 4, 256, 0, 5),
        (2, 4, 4, 256, 0, 5), (3, 4, 4, 256, 0, 5)]
    raw = serialize_runtime_config(cfg)
    abi.TestRuntimeCppReader.setUpClass()
    assert abi.TestRuntimeCppReader.reader.valid_runtime(ctypes.create_string_buffer(raw), len(raw), 4096)
    old = bytearray(raw)
    struct.pack_into('<I', old, 40, 1)
    assert not abi.TestRuntimeCppReader.reader.valid_runtime(ctypes.create_string_buffer(bytes(old)), len(raw), 4096)


def test_copy_keeps_queues_independent():
    """Give each runtime copy ownership of its queue table."""
    cfg = install_worker_queues(configuration(), [[0], [1]], [[2, 3], [], [4, 5], []])
    clone = copy_runtime_config(cfg)
    clone.worker_queues[0].ready_depth = 8
    assert cfg.worker_queues[0].ready_depth == 0
    assert clone.worker_queues[0].ready_depth == 8


def test_device_dispatch_recognizes_the_same_queue_abi_as_the_reader():
    """Verify that the dispatcher and reader share the worker queue ABI."""
    abi.TestRuntimeCppReader.setUpClass()
    select = abi.TestRuntimeCppReader.reader.uses_explicit_worker_queues
    select.argtypes = [ctypes.c_void_p]
    select.restype = ctypes.c_bool
    cfg = configuration()
    assert not select(ctypes.create_string_buffer(serialize_runtime_config(cfg)))
    cfg = install_worker_queues(cfg, [[0], [1]], [[2, 3], [], [4, 5], []])
    raw = serialize_runtime_config(cfg)
    assert select(ctypes.create_string_buffer(raw))
    legacy = bytearray(raw)
    struct.pack_into('<I', legacy, 40, 1)
    assert not select(ctypes.create_string_buffer(bytes(legacy)))

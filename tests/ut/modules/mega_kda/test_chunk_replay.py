# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for independently reusable decode slots."""
import pytest
import torch

from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayPool


def test_dirty_slots_are_independent():
    pool = KdaChunkReplayPool(2, 2, device="cpu")
    pool.mark_chunk_pos_dirty()
    pool.sync_chunk_pos_from_device([0], torch.tensor([65]))
    pool.assert_slots_clean([0])
    assert pool.get_chunk_pos(0) == 1
    with pytest.raises(RuntimeError, match="out of sync"):
        pool.assert_slots_clean([1])
    pool.chunk_cache[1].fill_(float("nan"))
    pool.reset_slot(1)
    assert not pool.chunk_pos_dirty
    assert pool.chunk_cache[1].count_nonzero() == 0
    assert pool.get_chunk_pos(0) == 1
    with pytest.raises(IndexError):
        pool.reset_slot(2)
    with pytest.raises(ValueError):
        pool.set_chunk_pos(0, -1)
    with pytest.raises(ValueError):
        pool.sync_chunk_pos_from_device([0, 1], [0])

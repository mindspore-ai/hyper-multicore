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
"""CPU unit tests for MegaKda scheduling, resource sizing, varlen packing, and API contracts."""

from __future__ import annotations

import pytest
import torch

from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayEngine, KdaChunkReplayPool
from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    resolve_cp_mode,
    resolve_schedule_spec,
)
from hyper_multicore.modules.mega_kda.module import MegaKda, build_varlen_meta, clear_varlen_meta_cache
from hyper_multicore.modules.mega_kda.resources import (
    MegaKdaResourcePool,
    compute_bwd_cache_bytes,
    compute_comm_buffer_bytes,
    compute_event_elements,
)
from tests.common.mark_utils import arg_mark


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
@pytest.mark.parametrize(
    "cp_size,seq_full,hidden_size,num_heads,cp_mode,expected_mode",
    [
        (1, 2048, 2048, 16, "auto", CP_MODE_ULYSSES),
        (2, 2048, 2048, 16, "ulysses", CP_MODE_ULYSSES),
        (4, 4096, 2048, 16, "ulysses", CP_MODE_ULYSSES),
        (2, 2048, 2048, 16, "allgather", CP_MODE_ALLGATHER),
        (4, 4096, 2048, 16, "auto", CP_MODE_ALLGATHER),
        (3, 3072, 2048, 16, "prefix_sum", CP_MODE_PREFIX_SUM),
        (8, 8192, 2048, 16, "auto", CP_MODE_PREFIX_SUM),
        (16, 16384, 2048, 16, "prefix_sum", CP_MODE_PREFIX_SUM),
        (32, 32768, 2048, 16, "auto", CP_MODE_PREFIX_SUM),
    ],
)
def test_schedule_spec_and_sizing(
    cp_size: int,
    seq_full: int,
    hidden_size: int,
    num_heads: int,
    cp_mode: str,
    expected_mode: int,
) -> None:
    """Verify schedule resolution, buffer sizing, and generalized wavefront event lines."""
    seq_local = seq_full // cp_size
    for cp_rank in (0, cp_size - 1):
        spec = resolve_schedule_spec(
            seq_local=seq_local,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=128,
            cp_size=cp_size,
            cp_rank=cp_rank,
            cp_mode=cp_mode,
        )
        assert spec.cp_mode == expected_mode
        assert spec.proj_m_tile == 0
        assert spec.num_chunks == spec.seq_eff // 64
        send_bytes, recv_bytes = compute_comm_buffer_bytes(spec)
        assert send_bytes >= 4096 and send_bytes % 512 == 0
        assert recv_bytes >= 4096 and recv_bytes % 512 == 0
        ev_elems = compute_event_elements(spec)
        assert ev_elems >= 256 and ev_elems % 16 == 0
        if cp_size > 1 and expected_mode == CP_MODE_PREFIX_SUM:
            rounds = (cp_size - 1).bit_length()
            min_lines = max(1536, 256 + 2 * num_heads * (rounds + 2)) + 2 * num_heads * rounds + 2 * (cp_size + 1)
            assert ev_elems >= 16 * min_lines


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_resolve_cp_mode_and_bwd_cache_validation() -> None:
    """Verify CP mode error handling and 512B-aligned backward cache size computation."""
    assert resolve_cp_mode("allgather", cp_size=3, num_heads=16, seq_local=64) == CP_MODE_ALLGATHER
    with pytest.raises(ValueError, match="divisible"):
        resolve_cp_mode("ulysses", cp_size=3, num_heads=16, seq_local=64)
    with pytest.raises(ValueError, match="even local heads"):
        resolve_cp_mode("ulysses", cp_size=8, num_heads=8, seq_local=64)
    with pytest.raises(ValueError, match="Unknown cp_mode"):
        resolve_cp_mode("ring", cp_size=2, num_heads=16, seq_local=64)

    cache_small = compute_bwd_cache_bytes(64, 2, 128, 64)
    cache_large = compute_bwd_cache_bytes(128, 4, 128, 64)
    assert cache_small >= 512 and cache_small % 512 == 0
    assert cache_large > cache_small and cache_large % 512 == 0


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_build_varlen_meta_bitfields() -> None:
    """Verify packed token-level and chunk-level varlen metadata across rank boundaries."""
    meta_r0 = build_varlen_meta((0, 30, 128), seq_local=64, cp_rank=0, cp_size=2, chunk_size=64,
                                device=torch.device("cpu"))
    meta_r1 = build_varlen_meta((0, 30, 128), seq_local=64, cp_rank=1, cp_size=2, chunk_size=64,
                                device=torch.device("cpu"))
    tok_r0 = meta_r0[:64].numpy().view("uint32")
    chk_r0 = meta_r0[64:65].numpy().view("uint32")
    tok_r1 = meta_r1[:64].numpy().view("uint32")
    chk_r1 = meta_r1[64:65].numpy().view("uint32")

    # Token 0 and token 30 are document starts; chunk 0 has internal boundary at token 30 (subblock 1).
    assert (tok_r0[0] & 0x3) == 0 and ((tok_r0[0] >> 6) & 1) == 1
    assert (tok_r0[30] & 0x3) == 0 and ((tok_r0[30] >> 6) & 1) == 1
    assert (tok_r0[29] >> 2) & 0x3 == 0  # bwd_valid == 0 at doc end
    assert (chk_r0[0] & 1) == 0          # carry_h == 0
    assert ((chk_r0[0] >> 1) & 1) == 1   # has_internal == 1
    assert ((chk_r0[0] >> 4) & 0xF) == (1 << 1)  # mixed 16-row diag block #1

    # Rank 1 continues doc 1 cleanly from rank 0: carry_h=1, rev_halo_valid=1 on first 3 tokens.
    assert (chk_r1[0] & 1) == 1
    assert ((chk_r1[0] >> 1) & 1) == 0
    assert all(((tok_r1[i] >> 7) & 1) == 1 for i in range(3))
    clear_varlen_meta_cache()


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_mega_kda_cpu_construction_fp32_and_validation() -> None:
    """Verify CPU construction, initialized conv weights, FP32 preservation, and input guards."""
    module = MegaKda(hidden_size=256, num_heads=6, cp_size=4, cp_rank=0, cp_mode="allgather")
    assert module.q_proj.weight.device.type == "cpu"
    for param in (module.q_conv1d_weight, module.k_conv1d_weight, module.v_conv1d_weight):
        assert torch.isfinite(param).all()
        assert param.abs().max().item() > 0.0

    # P1-6: A_log and dt_bias must remain FP32 under .bfloat16() / .half() conversions.
    module.bfloat16()
    assert module.A_log.dtype == torch.float32
    assert module.dt_bias.dtype == torch.float32
    module.half()
    assert module.A_log.dtype == torch.float32
    assert module.dt_bias.dtype == torch.float32
    module.bfloat16()

    # P0-7: g_b_proj.weight must trigger _needs_grad when only it requires grad.
    for param in module.parameters():
        param.requires_grad_(False)
    assert module.g_b_proj is not None
    module.g_b_proj.weight.requires_grad_(True)
    assert module._needs_grad(torch.zeros((1, 64, 256), dtype=torch.bfloat16))  # pylint: disable=protected-access

    # CPU input must be rejected cleanly with TypeError.
    with pytest.raises(TypeError, match="NPU hidden_states"):
        module(torch.zeros((1, 64, 256), dtype=torch.bfloat16))

    # Constructor validation: odd heads, invalid CP rank, non-BF16 dtype.
    with pytest.raises(ValueError, match="even num_heads"):
        MegaKda(hidden_size=256, num_heads=3)
    with pytest.raises(ValueError, match="Invalid CP config"):
        MegaKda(hidden_size=256, num_heads=4, cp_size=2, cp_rank=2)
    with pytest.raises(ValueError, match="bfloat16"):
        MegaKda(hidden_size=256, num_heads=4, dtype=torch.float32)
    module.close()


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_chunk_replay_validation_and_shared_pool() -> None:
    """Verify KdaChunkReplayEngine API compatibility, decode guards, and shared pool refcounting."""
    module = MegaKda(hidden_size=256, num_heads=2)
    eng = KdaChunkReplayEngine(module, max_slots=4, device="cpu")
    assert isinstance(eng.pool, KdaChunkReplayPool)
    assert eng.pool.max_slots == 4

    with pytest.raises(IndexError):
        eng.pool.reset_slot(4)
    with pytest.raises(IndexError):
        eng.pool.set_chunk_pos(-1, 0)
    with pytest.raises(ValueError, match="Duplicate slot_indices"):
        eng.decode_step(torch.zeros((2, 256), dtype=torch.bfloat16), [1, 1])
    with pytest.raises(IndexError):
        eng.decode_step(torch.zeros((1, 256), dtype=torch.bfloat16), [4])
    with pytest.raises(ValueError, match="m >= 1"):
        eng.decode_step(torch.zeros((2, 256), dtype=torch.bfloat16), [0, 1], token_offsets=[0, 2, 2])
    with pytest.raises(ValueError, match="not both"):
        eng.decode_step(torch.zeros((1, 256), dtype=torch.bfloat16), [0], slot_ids=[0])

    # Process-shared pool shares buffers across multiple layers on the same device.
    spec = resolve_schedule_spec(64, 256, 2, 128, cp_size=1, cp_rank=0)
    pool_a = MegaKdaResourcePool(torch.device("cpu"), cp_size=1)
    pool_b = MegaKdaResourcePool(torch.device("cpu"), cp_size=1)
    buf_a = pool_a.get(spec)
    buf_b = pool_b.get(spec)
    assert buf_a.comm_send_buf.data_ptr() == buf_b.comm_send_buf.data_ptr()
    assert buf_a.event_counters.data_ptr() == buf_b.event_counters.data_ptr()
    pool_a.release()
    assert pool_b.get(spec).comm_send_buf.data_ptr() == buf_a.comm_send_buf.data_ptr()
    pool_b.release()
    module.close()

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

from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayEngine, KdaChunkReplayPool
from hyper_multicore.modules.mega_kda.graph import (
    CP_MODE_ALLGATHER,
    CP_MODE_PREFIX_SUM,
    CP_MODE_ULYSSES,
    build_kda_config,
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
from hyper_multicore.scheduler.config import TaskAiCoreType, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from tests.common.mark_utils import arg_mark
from tests.common.native_sources import native_source


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
@pytest.mark.parametrize(
    "cp_size,seq_full,num_heads,cp_mode,expected_mode",
    [
        (1, 2048, 16, "auto", CP_MODE_ULYSSES),
        (2, 2048, 16, "ulysses", CP_MODE_ULYSSES),
        (4, 4096, 16, "ulysses", CP_MODE_ULYSSES),
        (2, 2048, 16, "allgather", CP_MODE_ALLGATHER),
        (4, 4096, 16, "auto", CP_MODE_ULYSSES),
        (4, 4096, 6, "auto", CP_MODE_ALLGATHER),
        (3, 3072, 16, "prefix_sum", CP_MODE_PREFIX_SUM),
        (8, 8192, 16, "auto", CP_MODE_ULYSSES),
        (8, 8192, 32, "prefix_sum", CP_MODE_PREFIX_SUM),
        (8, 16384, 32, "prefix_sum", CP_MODE_PREFIX_SUM),
        (16, 16384, 16, "prefix_sum", CP_MODE_PREFIX_SUM),
        (32, 32768, 16, "auto", CP_MODE_PREFIX_SUM),
    ],
)
@pytest.mark.parametrize("cores", [20, 24])
def test_schedule_spec_and_sizing(
    cores: int,
    cp_size: int,
    seq_full: int,
    num_heads: int,
    cp_mode: str,
    expected_mode: int,
) -> None:
    """Verify schedule resolution, buffer sizing, and generalized wavefront event lines."""
    seq_local = seq_full // cp_size
    for cp_rank in (0, cp_size - 1):
        spec = resolve_schedule_spec(
            seq_local=seq_local,
            num_heads=num_heads,
            head_dim=128,
            cp_size=cp_size,
            cp_rank=cp_rank,
            cp_mode=cp_mode,
            num_cube_cores=cores,
        )
        assert spec.num_cube_cores == cores
        assert spec.cp_mode == expected_mode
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
    assert compute_bwd_cache_bytes(1 << 20, 2, 128) > 0
    with pytest.raises(ValueError, match="local tokens"):
        compute_bwd_cache_bytes((1 << 20) + 64, 2, 128)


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
    module = MegaKda(num_heads=6, cp_size=4, cp_rank=0, cp_mode="allgather")
    assert module.q_conv1d_weight.device.type == "cpu"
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

    # Core parameter requires_grad must trigger _needs_grad even when inputs do not require grad.
    for param in module.parameters():
        param.requires_grad_(False)
    module.o_norm_weight.requires_grad_(True)
    qkv = torch.zeros((1, 64, 6 * 128), dtype=torch.bfloat16)
    beta = torch.zeros((1, 64, 6), dtype=torch.bfloat16)
    assert module._needs_grad(qkv, qkv, qkv, qkv, beta, qkv)  # pylint: disable=protected-access

    # CPU input must be rejected cleanly with TypeError.
    with pytest.raises(TypeError, match="NPU inputs"):
        module(qkv, qkv, qkv, qkv, beta, qkv)

    # Constructor validation: odd heads, invalid CP rank, non-BF16 dtype.
    with pytest.raises(ValueError, match="even num_heads"):
        MegaKda(num_heads=3)
    with pytest.raises(ValueError, match="Invalid CP config"):
        MegaKda(num_heads=4, cp_size=2, cp_rank=2)
    with pytest.raises(ValueError, match="bfloat16"):
        MegaKda(num_heads=4, dtype=torch.float32)
    module.close()


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_chunk_replay_validation_and_shared_pool() -> None:
    """Verify KdaChunkReplayEngine API compatibility, decode guards, and shared pool refcounting."""
    module = MegaKda(num_heads=2)
    eng = KdaChunkReplayEngine(module, max_slots=4, device="cpu")
    assert isinstance(eng.pool, KdaChunkReplayPool)
    assert eng.pool.max_slots == 4

    q2 = torch.zeros((2, 256), dtype=torch.bfloat16)
    b2 = torch.zeros((2, 2), dtype=torch.bfloat16)
    q1 = torch.zeros((1, 256), dtype=torch.bfloat16)
    b1 = torch.zeros((1, 2), dtype=torch.bfloat16)
    with pytest.raises(IndexError):
        eng.pool.reset_slot(4)
    with pytest.raises(IndexError):
        eng.pool.set_chunk_pos(-1, 0)
    with pytest.raises(ValueError, match="Duplicate slot_indices"):
        eng.decode_step(q2, q2, q2, q2, b2, q2, [1, 1])
    with pytest.raises(IndexError):
        eng.decode_step(q1, q1, q1, q1, b1, q1, [4])
    with pytest.raises(ValueError, match="m >= 1"):
        eng.decode_step(q2, q2, q2, q2, b2, q2, [0, 1], token_offsets=[0, 2, 2])
    with pytest.raises(ValueError, match="not both"):
        eng.decode_step(q1, q1, q1, q1, b1, q1, [0], slot_ids=[0])

    # Process-shared pool shares buffers across multiple layers on the same device.
    spec = resolve_schedule_spec(64, 2, 128, cp_size=1, cp_rank=0, num_cube_cores=24)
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


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_mega_kda_runtime_contracts() -> None:
    """Verify resource sizing, tensor layout, graph pinning, FP32 gradients, and decode guards."""
    from hyper_multicore.modules.mega_kda.module import (  # pylint: disable=import-outside-toplevel
        _ensure_zero_offset_contiguous,
    )

    # P3: Invalid cp_mode rejected even when cp_size == 1.
    with pytest.raises(ValueError, match="Unknown cp_mode"):
        resolve_cp_mode("bogus", cp_size=1, num_heads=16, seq_local=64)

    # P1-3: CP=1 and Ulysses allocate only minimal 4096B placeholder comm buffers.
    spec_cp1 = resolve_schedule_spec(4096, 32, 128, cp_size=1, cp_rank=0, cp_mode="auto", num_cube_cores=24)
    assert compute_comm_buffer_bytes(spec_cp1) == (4096, 4096)
    spec_uly = resolve_schedule_spec(1024, 32, 128, cp_size=4, cp_rank=0, cp_mode="ulysses", num_cube_cores=24)
    assert compute_comm_buffer_bytes(spec_uly) == (4096, 4096)
    spec_ag = resolve_schedule_spec(1024, 32, 128, cp_size=4, cp_rank=0, cp_mode="allgather", num_cube_cores=24)
    send_ag, recv_ag = compute_comm_buffer_bytes(spec_ag)
    assert send_ag > 4096 and recv_ag > 4096

    # P0-1: _ensure_zero_offset_contiguous clones non-zero storage_offset slices.
    base = torch.arange(32, dtype=torch.float32)
    z0 = _ensure_zero_offset_contiguous(base[:16])
    z1 = _ensure_zero_offset_contiguous(base[16:])
    assert z0.storage_offset() == 0 and z0.data_ptr() == base.data_ptr()
    assert z1.storage_offset() == 0 and torch.equal(z1, base[16:])

    # P0-5/P0-6: Active-graph pinning blocks eviction and release until released.
    pool = MegaKdaResourcePool(torch.device("cpu"), cp_size=1, share_pool=False)
    pinned = pool.get(spec_cp1)
    pool.track_graph(pinned)
    with pytest.raises(RuntimeError, match="backward graphs are pending"):
        pool.release()
    # Handle must stay alive and reusable after failed release.
    assert pool.get(spec_cp1) is pinned
    pool.release_graph(pinned)
    pool.release()

    # FP32 preservation keeps values and .grad across .bfloat16() conversions.
    mod = MegaKda(num_heads=4)
    with torch.no_grad():
        mod.A_log.fill_(-1.234567)
        mod.dt_bias.fill_(0.987654)
    mod.A_log.grad = torch.ones_like(mod.A_log) * 0.123456
    mod.dt_bias.grad = torch.ones_like(mod.dt_bias) * 0.654321
    mod.bfloat16()
    assert mod.A_log.dtype == torch.float32 and mod.dt_bias.dtype == torch.float32
    assert mod.A_log.grad is not None and mod.A_log.grad.dtype == torch.float32
    assert torch.allclose(mod.A_log, torch.full_like(mod.A_log, -1.234567), atol=1e-6)
    assert torch.allclose(mod.A_log.grad, torch.full_like(mod.A_log, 0.123456), atol=1e-6)

    # P0-8/P1-5: ChunkReplay rejects cp_size > 1, int64 metadata, and unsynced decode_step_device.
    mod_cp2 = MegaKda(num_heads=4, cp_size=2, cp_rank=0, cp_mode="allgather")
    with pytest.raises(ValueError, match="cp_size == 1"):
        KdaChunkReplayEngine(mod_cp2, max_slots=2, device="cpu")
    eng = KdaChunkReplayEngine(mod, max_slots=2, device="cpu")
    q_4 = torch.zeros((1, 512), dtype=torch.bfloat16)
    b_4 = torch.zeros((1, 4), dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="torch.int32"):
        eng.decode_step_device(
            q_4, q_4, q_4, q_4, b_4, q_4,
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
        )
    eng.pool.mark_chunk_pos_dirty()
    with pytest.raises(RuntimeError, match="out of sync"):
        eng.decode_step(q_4, q_4, q_4, q_4, b_4, q_4, [0])
    eng.pool.sync_chunk_pos_from_device([0], [5])
    assert not eng.pool.is_slot_dirty(0) and eng.pool.is_slot_dirty(1) and eng.pool.get_chunk_pos(0) == 5
    eng.pool.sync_chunk_pos_from_device([1], [0])
    assert not eng.pool.chunk_pos_dirty
    mod.close()
    mod_cp2.close()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("cores", [20, 24])
@pytest.mark.parametrize(
    "direction,distributed,jobs,stages",
    [
        ("forward", False, 0, "CONV PREPARE STATE"),
        ("forward", True, 0, "HALO CONV PREPARE STATE FINISH"),
        ("backward", False, 0, "GRAD_NORM GRAD_STATE GRAD_PREPARE GRAD_CONV"),
        ("backward", True, 0, "GRAD_BEGIN GRAD_NORM GRAD_STATE GRAD_PREPARE GRAD_CONV GRAD_END"),
        ("decode", False, 8, "DECODE"),
        ("decode", False, 53, "DECODE"),
    ],
)
def test_mixed_worker_queues(cores, direction, distributed, jobs, stages):
    """Every Cube and both of its lanes see the same ordered jobs, including idle and tail workers."""
    cfg = build_kda_config(direction, cores, distributed=distributed, decode_jobs=jobs)
    wire = serialize_runtime_config(cfg)
    assert wire.endswith(bytes(cfg.worker_queues))
    seen = []
    for worker, queue in enumerate(cfg.worker_queues):
        assert queue.ready_depth == 0
        cube = worker < cores
        core = worker if cube else (worker - cores) // 2
        indices = cfg.cube_task_indices if cube else cfg.vector_task_indices
        kind = TaskAiCoreType.TASK_AICORE_CUBE if cube else TaskAiCoreType.TASK_AICORE_VECTOR
        actual = []
        for pos in range(queue.begin, queue.end, queue.stride):
            seen.append(indices[pos])
            task = cfg.all_tasks[indices[pos]]
            assert task.task_aicore_type == kind
            actual.append((task.task_type, task.task_index))
        expected = [
            (TaskType["TASK_KDA_" + stage], job)
            for stage in stages.split() for job in range(core, jobs or cores, cores)
        ]
        assert actual == expected
    assert sorted(seen) == list(range(cfg.task_num))


def _stage_native_headers(tmp_path: Path, *headers: str) -> None:
    """Preserve production include paths in both checkouts and Jenkins test bundles."""
    for header in headers:
        relative = Path("hyper_multicore/ops") / header
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source = native_source(relative, target.parent)
        if source != target:
            shutil.copyfile(source, target)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_kda_head_schedule(tmp_path: Path) -> None:
    """Compile the actual Cube scheduling helpers and verify coverage without NPU hardware."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A C++ compiler is required for the KDA head schedule checks")
    _stage_native_headers(tmp_path, "common/mega_kda/head_schedule.h")
    (tmp_path / "kernel_operator.h").write_text("#include <cstdint>\n#define __aicore__\n", encoding="utf-8")
    source = Path(__file__).with_name("mega_kda_head_schedule_test.cpp")
    exe = tmp_path / "head_schedule"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path),
                    str(source), "-o", str(exe)], check=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=30)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_allgather_event_layout_independent_of_core_count() -> None:
    """Peers must use identical remote offsets even when local worker counts differ."""
    for cp in (8, 16, 64):
        specs = [resolve_schedule_spec(1024, 32, 128, cp_size=cp, cp_mode="allgather",
                                       num_cube_cores=c) for c in (20, 24)]
        assert compute_event_elements(specs[0]) == compute_event_elements(specs[1])
        assert compute_comm_buffer_bytes(specs[0]) == compute_comm_buffer_bytes(specs[1])


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mixed_pipeline_preflight(tmp_path: Path) -> None:
    """Run the device queue reader on serialized plans and reject invalid work before dispatch."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A C++ compiler is required for the mixed pipeline reader")
    _stage_native_headers(
        tmp_path, "common/mega_kda/state_stripe.h", "runtime/mixed_pipeline_worker.h",
        "runtime/runtime_config.hpp", "runtime/runtime_storage_bounds.h", "runtime/worker_ready_queue.h",
    )
    for name in ("kernel_operator.h", "shmem.h"):
        (tmp_path / name).touch()
    source = Path(__file__).with_name("mega_kda_pipeline_test.cpp")
    exe = tmp_path / "pipeline_test"
    subprocess.run([compiler, "-std=c++17", "-I", str(tmp_path), str(source), "-o", str(exe)],
                   check=True, timeout=60)
    for cores in (20, 24):
        for direction, distributed, jobs in (("forward", True, 0), ("backward", False, 0), ("decode", False, 53)):
            cfg = build_kda_config(direction, cores, distributed=distributed, decode_jobs=jobs)
            subprocess.run([str(exe), str(cores), direction], input=serialize_runtime_config(cfg),
                           check=True, timeout=30)

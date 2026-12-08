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
"""MegaKDA must plan for the queried NPU core count and propagate query errors."""

from types import SimpleNamespace
from unittest.mock import Mock
import warnings

import pytest
import torch

from hyper_multicore.modules.mega_kda import module as kda_module
from hyper_multicore.modules.mega_kda import resources as kda_resources
from hyper_multicore.modules.mega_kda.graph import CP_MODE_ULYSSES, resolve_schedule_spec
from hyper_multicore.modules.mega_kda.module import MegaKda, _MegaKdaCoreFunction, _detect_num_cube_cores
from hyper_multicore.modules.mega_kda.resources import (
    MegaKdaResourcePool,
    _KdaCleanupRegistry,
    probe_external_shmem_owner,
)
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_uses_actual_cube_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify explicit NPU device index is forwarded to get_device_limit without requiring torch_npu."""
    query = Mock(return_value={"cube_core_num": 24, "vector_core_num": 48})
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_limit=query, current_device=Mock(return_value=0)),
                        raising=False)
    assert _detect_num_cube_cores(SimpleNamespace(type="npu", index=3)) == 24
    query.assert_called_once_with(3)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_uses_current_device_when_index_is_unspecified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unspecified NPU index falls back to torch.npu.current_device without requiring torch_npu."""
    query = Mock(return_value={"cube_core_num": 16, "vector_core_num": 32})
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_limit=query, current_device=Mock(return_value=5)),
                        raising=False)
    assert _detect_num_cube_cores(SimpleNamespace(type="npu", index=None)) == 16
    query.assert_called_once_with(5)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_does_not_hide_failed_core_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify core query failures propagate unchanged without requiring torch_npu."""
    error = RuntimeError("core query failed")
    monkeypatch.setattr(
        torch, "npu",
        SimpleNamespace(get_device_limit=Mock(side_effect=error), current_device=Mock(return_value=0)),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="core query failed") as caught:
        _detect_num_cube_cores(SimpleNamespace(type="npu", index=0))
    assert caught.value is error


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_mega_kda_rejects_invalid_core_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero or non-positive cube_core_num is rejected without requiring torch_npu."""
    monkeypatch.setattr(
        torch, "npu",
        SimpleNamespace(
            get_device_limit=Mock(return_value={"cube_core_num": 0, "vector_core_num": 48}),
            current_device=Mock(return_value=0),
        ),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="invalid cube_core_num"):
        _detect_num_cube_cores(SimpleNamespace(type="npu", index=0))


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_resource_pool_share_pool_false_isolates_handles() -> None:
    """Feature: Optional isolated resource pool for multi-stream concurrency.
    Description: Allocate MegaKdaResourcePool handles with share_pool=True and share_pool=False.
    Expectation: share_pool=True shares one backing pool while share_pool=False creates distinct isolated pools.
    """
    shared_a = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=True)
    shared_b = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=True)
    private_c = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=False)
    private_d = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=1, share_pool=False)
    try:
        assert shared_a._shared is shared_b._shared  # pylint: disable=protected-access
        assert private_c._shared is not shared_a._shared  # pylint: disable=protected-access
        assert private_c._shared is not private_d._shared  # pylint: disable=protected-access
        assert shared_a._shared.refcount == 2  # pylint: disable=protected-access
        assert private_c._shared.refcount == 1  # pylint: disable=protected-access
        private_c.release()
        assert shared_a._shared.refcount == 2  # pylint: disable=protected-access
    finally:
        shared_a.release()
        shared_b.release()
        private_c.release()
        private_d.release()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_shmem_coexistence_uses_req_bytes_on_active_heap() -> None:
    """Feature: SHMEM coexistence with smaller active MegaMoeExperts heap.
    Description: Acquire SHMEM when an active 32 MiB heap already exists and MegaKda needs only ~6.5 MiB.
    Expectation: _ensure_shmem_acquired succeeds using req_bytes instead of rejecting with 64 MiB aligned init size.
    """
    acquired_calls: list[int] = []
    fake_shmem = SimpleNamespace(
        debug_state=lambda: {
            "reference_count": 1,
            "config": {"heap_size_bytes": 32 * 1024 * 1024},
            "remaining_bytes": 30 * 1024 * 1024,
        },
        acquire=lambda _grp, heap_size_bytes: acquired_calls.append(heap_size_bytes),
    )
    pool = MegaKdaResourcePool(torch.device("cpu"), cp_group=None, cp_size=2, share_pool=False)
    try:
        req = 6 * 1024 * 1024
        init_bytes = 64 * 1024 * 1024
        with pytest.warns(RuntimeWarning, match="shmem.restart"):
            assert pool._shared._ensure_shmem_acquired(fake_shmem, req, init_bytes) is True  # pylint: disable=protected-access
        assert acquired_calls == [req]
        assert pool._shared._shmem_heap_bytes == 32 * 1024 * 1024  # pylint: disable=protected-access
        with pytest.raises(RuntimeError, match="exceeding active SHMEM heap"):
            pool._shared._ensure_shmem_acquired(fake_shmem, 40 * 1024 * 1024, 128 * 1024 * 1024)  # pylint: disable=protected-access
    finally:
        pool._shared._shmem_acquired = False  # pylint: disable=protected-access
        pool.release()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_chunk_replay_pool_per_slot_dirty_tracking() -> None:
    """Feature: Per-slot chunk_pos dirty tracking in KdaChunkReplayPool.
    Description: Mark pool dirty after decode_step_device, reset slot 1, and sync only slot 0.
    Expectation: Resetting slot 1 clears only slot 1; syncing slot 0 clears slot 0 without clearing slot 2.
    """
    from hyper_multicore.modules.mega_kda.chunk_replay import KdaChunkReplayPool  # pylint: disable=import-outside-toplevel

    pool = KdaChunkReplayPool(max_slots=3, num_heads=2, head_dim=128, device=torch.device("cpu"))
    assert not pool.chunk_pos_dirty
    pool.mark_chunk_pos_dirty()
    assert pool.chunk_pos_dirty
    assert pool.is_slot_dirty(0) and pool.is_slot_dirty(1) and pool.is_slot_dirty(2)
    pool.reset_slot(1)
    assert not pool.is_slot_dirty(1)
    assert pool.is_slot_dirty(0) and pool.is_slot_dirty(2)
    pool.sync_chunk_pos_from_device([0], [7])
    assert not pool.is_slot_dirty(0)
    assert pool.get_chunk_pos(0) == 7
    assert pool.is_slot_dirty(2) and pool.chunk_pos_dirty
    pool.sync_chunk_pos_from_device([2], [3])
    assert not pool.chunk_pos_dirty


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_shmem_coexistence_auto_prefers_ulysses_and_checks_root_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feature: SHMEM coexistence with external owners such as MegaMoeExperts.
    Description: Probe active external SHMEM in cp_mode='auto' and validate mismatched root ranks.
    Expectation: cp_mode='auto' falls back to ulysses with a RuntimeWarning; mismatched root ranks raise clearly.
    """
    fake_shmem = SimpleNamespace(
        debug_state=lambda: {"reference_count": 1, "config": {"heap_size_bytes": 64 * 1024 * 1024}},
        _root_ranks=(0, 1, 2, 3),
        root_members=lambda _grp: (0, 1),
        acquire=lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(kda_resources.dist, "is_initialized", lambda: True)
    has_ext, same_root, active_heap = probe_external_shmem_owner(None, object(), shmem_mod=fake_shmem)
    assert has_ext is True and same_root is False and active_heap == 64 * 1024 * 1024

    pool = MegaKdaResourcePool(torch.device("cpu"), cp_group=object(), cp_size=2, share_pool=False)
    try:
        with pytest.raises(RuntimeError, match="use cp_mode='ulysses'"):
            pool._shared._ensure_shmem_acquired(fake_shmem, 1024, 64 * 1024 * 1024)  # pylint: disable=protected-access
    finally:
        pool.release()

    monkeypatch.setattr(kda_resources.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(kda_module, "probe_external_shmem_owner", lambda _p, _g: (True, True, 64 * 1024 * 1024))
    mod = MegaKda(hidden_size=512, num_heads=4, cp_size=2, cp_rank=0, cp_mode="auto")
    try:
        with pytest.warns(RuntimeWarning, match="selecting 'ulysses'"):
            mode_id, eff_mode = mod._resolve_effective_cp_mode(None, 256)  # pylint: disable=protected-access
        assert mode_id == CP_MODE_ULYSSES and eff_mode == "ulysses"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mode_id2, eff_mode2 = mod._resolve_effective_cp_mode(None, 256)  # pylint: disable=protected-access
        assert mode_id2 == CP_MODE_ULYSSES and eff_mode2 == "ulysses"
        assert not caught
    finally:
        mod.close()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_cleanup_registry_does_not_patch_c10d_and_isolates_pool_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feature: Safe atexit-only cleanup registry without ProcessGroup monkey-patching.
    Description: Register two pools where the first fails on close and invoke close_all().
    Expectation: c10d.ProcessGroup.shutdown is untouched and the second pool still closes cleanly.
    """
    import torch.distributed.distributed_c10d as c10d  # pylint: disable=import-outside-toplevel

    orig_shutdown = getattr(c10d.ProcessGroup, "shutdown", None)
    reg = _KdaCleanupRegistry()
    closed: list[str] = []

    class _FailingPool:
        def close(self) -> None:
            """Raise an error during cleanup to verify isolation."""
            raise RuntimeError("boom")

    class _GoodPool:
        def close(self) -> None:
            """Record successful cleanup."""
            closed.append("good")

    monkeypatch.setattr(kda_resources.atexit, "register", lambda _fn: None)
    bad = _FailingPool()
    good = _GoodPool()
    reg.register(bad)   # type: ignore[arg-type]
    reg.register(good)  # type: ignore[arg-type]
    assert getattr(c10d.ProcessGroup, "shutdown", None) is orig_shutdown

    reg.close_all()
    assert closed == ["good"]
    assert not reg.is_registered(good)  # type: ignore[arg-type]


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_retain_graph_backward_reacquires_buffers_and_rejects_released_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature: Safe retain_graph=True backward across LRU eviction and pool release.
    Description: Run _MegaKdaCoreFunction forward + two retain_graph backwards with cache eviction in between,
        then release the pool and attempt a third backward.
    Expectation: Second backward transparently re-acquires fresh buffers; third backward raises RuntimeError cleanly.
    """
    seq_len, num_heads, head_dim = 64, 2, 128
    dim = num_heads * head_dim
    spec = resolve_schedule_spec(seq_len, dim, num_heads, head_dim, cp_size=1, cp_rank=0, cp_mode="auto")
    pool = MegaKdaResourcePool(torch.device("cpu"), cp_size=1, share_pool=False)
    bufs = pool.get(spec)

    seen_bwd_ptrs: list[int] = []

    def _fake_fwd(*args: object, **kwargs: object) -> None:
        del kwargs
        o_pad = args[22]
        q_c = args[1]
        assert isinstance(o_pad, torch.Tensor) and isinstance(q_c, torch.Tensor)
        o_pad.copy_(q_c.unsqueeze(0))

    def _fake_grad(d_o: torch.Tensor, *args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
        del kwargs
        send_buf = args[13]
        assert isinstance(send_buf, torch.Tensor)
        seen_bwd_ptrs.append(send_buf.data_ptr())
        q_c, k_c, v_c, fb_c, beta_c, g_c = args[0], args[1], args[2], args[3], args[4], args[5]
        w_cq, a_log, dt_bias, o_norm = args[6], args[9], args[10], args[11]
        assert isinstance(q_c, torch.Tensor) and isinstance(k_c, torch.Tensor)
        assert isinstance(v_c, torch.Tensor) and isinstance(fb_c, torch.Tensor)
        assert isinstance(beta_c, torch.Tensor) and isinstance(g_c, torch.Tensor)
        assert isinstance(w_cq, torch.Tensor) and isinstance(a_log, torch.Tensor)
        assert isinstance(dt_bias, torch.Tensor) and isinstance(o_norm, torch.Tensor)
        d_w_conv = torch.zeros((3, w_cq.shape[0], w_cq.shape[1]), dtype=torch.float32)
        return (
            d_o.squeeze(0).clone(),
            torch.zeros_like(k_c),
            torch.zeros_like(v_c),
            torch.zeros_like(fb_c),
            torch.zeros_like(beta_c),
            torch.zeros_like(g_c),
            d_w_conv,
            torch.zeros_like(a_log),
            torch.zeros_like(dt_bias),
            torch.zeros_like(o_norm, dtype=torch.float32),
        )

    monkeypatch.setattr(kda_module, "_invoke_kda_fwd_kernel", _fake_fwd)
    monkeypatch.setattr(kda_module, "mega_kda_grad_op", _fake_grad)

    q_in = torch.randn((seq_len, dim), dtype=torch.bfloat16, requires_grad=True)
    k_in = torch.randn((seq_len, dim), dtype=torch.bfloat16, requires_grad=True)
    v_in = torch.randn((seq_len, dim), dtype=torch.bfloat16, requires_grad=True)
    fb_in = torch.randn((seq_len, dim), dtype=torch.bfloat16, requires_grad=True)
    beta_in = torch.randn((seq_len, num_heads), dtype=torch.bfloat16, requires_grad=True)
    g_in = torch.randn((seq_len, dim), dtype=torch.bfloat16, requires_grad=True)
    w_cq = torch.randn((dim, 1, 4), dtype=torch.bfloat16, requires_grad=True)
    w_ck = torch.randn((dim, 1, 4), dtype=torch.bfloat16, requires_grad=True)
    w_cv = torch.randn((dim, 1, 4), dtype=torch.bfloat16, requires_grad=True)
    a_log = torch.zeros((num_heads,), dtype=torch.float32, requires_grad=True)
    dt_bias = torch.zeros((dim,), dtype=torch.float32, requires_grad=True)
    o_norm = torch.ones((head_dim,), dtype=torch.bfloat16, requires_grad=True)
    dummy = torch.zeros((1,), dtype=torch.bfloat16)
    cfg = torch.zeros((16,), dtype=torch.uint8)
    vmeta = torch.zeros((16,), dtype=torch.int32)

    out = _MegaKdaCoreFunction.apply(
        q_in, k_in, v_in, fb_in, beta_in, g_in,
        w_cq, w_ck, w_cv, a_log, dt_bias, o_norm,
        dummy, dummy, dummy, dummy,
        pool, bufs, cfg, spec, -5.0, 1e-6, 1.0, vmeta, False, None, None,
    )
    out.sum().backward(retain_graph=True)
    assert len(seen_bwd_ptrs) == 1

    pool._shared._cache.clear()  # pylint: disable=protected-access
    out.sum().backward(retain_graph=True)
    assert len(seen_bwd_ptrs) == 2
    assert seen_bwd_ptrs[1] != seen_bwd_ptrs[0]

    pool.release()
    with pytest.raises(RuntimeError, match="already been released"):
        out.sum().backward()

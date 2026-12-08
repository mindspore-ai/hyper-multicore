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
"""CPU unit tests for MegaKda 64-chunk varlen alignment and 1-Hop CP boundary shift."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from hyper_multicore.modules.mega_kda.align import (
    ALIGN_VARLEN_ENV,
    build_chunk_align_plan,
    build_local_varlen_meta,
    clear_local_varlen_meta_cache,
    gather_unpad_grads,
    gather_unpad_output,
    resolve_align_varlen_flag,
    scatter_pad_grad,
    scatter_pad_inputs,
    shift_boundary_bwd,
    shift_boundary_fwd,
)
from hyper_multicore.modules.mega_kda.graph import CP_MODE_ULYSSES
from hyper_multicore.modules.mega_kda.module import MegaKda
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_align_flag_resolution_and_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HYPER_MEGA_KDA_ALIGN_VARLEN resolution and one-time K-shift warning."""
    monkeypatch.delenv(ALIGN_VARLEN_ENV, raising=False)
    monkeypatch.delenv("CLOSE_MATMUL_K_SHIFT", raising=False)
    assert not resolve_align_varlen_flag()

    monkeypatch.setenv(ALIGN_VARLEN_ENV, "1")
    assert resolve_align_varlen_flag()

    mod = MegaKda(hidden_size=256, num_heads=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert mod._resolve_align_flag()  # pylint: disable=protected-access
        assert mod._resolve_align_flag()  # pylint: disable=protected-access
    assert len(caught) == 1
    assert "CLOSE_MATMUL_K_SHIFT=1" in str(caught[0].message)
    mod.close()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_three_way_routing_and_scatter_gather_cp1() -> None:
    """Verify Branch 3 fast-path, Branch 2 SFT tail-pad, and Branch 1 RL scatter/gather."""
    dev = torch.device("cpu")

    # Branch 3: aligned SFT or aligned RL returns None (zero-copy fast path).
    assert build_chunk_align_plan((0, 37, 128), 128, 0, 1, 64, dev, align_varlen=False) is None
    assert build_chunk_align_plan((0, 64, 192), 192, 0, 1, 64, dev, align_varlen=True) is None

    # Branch 2: SFT with non-64 seq_local tail-pads only once at the end.
    plan_sft = build_chunk_align_plan((0, 37, 100), 100, 0, 1, 64, dev, align_varlen=False)
    assert plan_sft is not None
    assert not plan_sft.need_shift and plan_sft.is_tail_pad_only
    assert plan_sft.local_pad_len == 128
    assert plan_sft.cu_local_padded == (0, 37, 100, 128)
    meta_sft, has_v = build_local_varlen_meta(plan_sft, 64, dev)
    assert has_v and meta_sft.dtype == torch.int32

    # Branch 1: RL dense non-64 multi-doc pads each doc individually to 64.
    cu = (0, 37, 137, 489, 513)  # lengths: 37, 100, 352, 24 -> padded: 64, 128, 384, 64 (total 640)
    plan_rl = build_chunk_align_plan(cu, 513, 0, 1, 64, dev, align_varlen=True)
    assert plan_rl is not None
    assert not plan_rl.need_shift and not plan_rl.is_tail_pad_only
    assert plan_rl.local_pad_len == 640
    assert plan_rl.cu_local_padded == (0, 64, 192, 576, 640)
    assert plan_rl.valid_idx is not None and plan_rl.valid_idx.shape == (513,)

    # Scatter-Pad + Gather-Unpad roundtrip is bit-exact and zeros pad rows.
    xs = tuple(torch.randn((513, c), dtype=torch.bfloat16) for c in (16, 16, 16, 16, 2, 16))
    padded = scatter_pad_inputs(xs, plan_rl)
    assert all(p.shape[0] == 640 for p in padded)
    assert padded[0][37:64].abs().max().item() == 0.0
    assert padded[0][164:192].abs().max().item() == 0.0
    gathered_out = gather_unpad_output(padded[0], plan_rl)
    assert torch.equal(gathered_out, xs[0])
    d_pad = scatter_pad_grad(xs[0], plan_rl)
    assert d_pad[37:64].abs().max().item() == 0.0
    g_unpad = gather_unpad_grads(padded, plan_rl)
    for orig, rec in zip(xs, g_unpad):
        assert torch.equal(orig, rec)
    clear_local_varlen_meta_cache()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_cp_boundary_shift_math_and_varlen_meta() -> None:
    """Verify 1-Hop CP boundary shift across multi-rank docs, last-3-token doc starts, and non-64 S_local."""
    dev = torch.device("cpu")

    # Design doc Section 3.3 example: CP=4, S_local=2048, Doc0=3000, Doc1=5000, Doc2=192
    cu_example = (0, 3000, 8000, 8192)
    plans = [
        build_chunk_align_plan(cu_example, 2048, r, 4, 64, dev, align_varlen=True)
        for r in range(4)
    ]
    assert all(p is not None and p.need_shift for p in plans)
    # r=0: g_0=2048 -> shift=0; r=1: g_1=4096, doc1 start=3000 -> shift=8; r=2: g_2=6144 -> shift=8
    assert (plans[0].recv_left_tokens, plans[0].send_right_tokens) == (0, 0)
    assert (plans[1].recv_left_tokens, plans[1].send_right_tokens) == (0, 8)
    assert (plans[2].recv_left_tokens, plans[2].send_right_tokens) == (8, 8)
    assert (plans[3].recv_left_tokens, plans[3].send_right_tokens) == (8, 0)
    assert plans[1].local_raw_len == 2040 and plans[1].is_continuation_head and plans[1].is_continuation_tail
    assert plans[2].local_raw_len == 2048 and plans[2].local_pad_len == 2048
    assert plans[2].is_continuation_head and plans[2].is_continuation_tail
    assert plans[3].local_raw_len == 2056 and plans[3].is_continuation_head and not plans[3].is_continuation_tail

    clear_local_varlen_meta_cache()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_cp_boundary_shift_edge_cases_and_varlen_meta() -> None:
    """Verify last-3-token doc start transfer, non-64 S_local, varlen_meta flags, and Ulysses fallback."""
    dev = torch.device("cpu")
    # Edge case: doc starts in last 2 tokens of rank 0 (moved entirely to rank 1 -> no halo/carry!)
    cu_edge = (0, 98, 250, 400)  # CP=4, S_local=100 (non-64!)
    e_plans = [
        build_chunk_align_plan(cu_edge, 100, r, 4, 64, dev, align_varlen=True)
        for r in range(4)
    ]
    assert sum(p.local_raw_len for p in e_plans) == 400
    assert (e_plans[0].send_right_tokens, e_plans[1].recv_left_tokens) == (2, 2)
    assert not e_plans[0].is_continuation_tail and not e_plans[1].is_continuation_head
    assert e_plans[1].local_raw_len == 64 and e_plans[1].is_continuation_tail
    assert e_plans[2].is_continuation_head and not e_plans[2].is_continuation_tail

    # Verify varlen_meta rev_halo_valid & carry_h on rank 1 (new doc) vs rank 2 (continuation head)
    meta_r1, hv1 = build_local_varlen_meta(e_plans[1], 64, dev)
    meta_r2, hv2 = build_local_varlen_meta(e_plans[2], 64, dev)
    assert hv1 and hv2
    tok_r1 = meta_r1.numpy().view(np.uint32)[:64]
    tok_r2 = meta_r2.numpy().view(np.uint32)[:128]
    assert ((tok_r1[0] >> 6) & 1) == 1  # is_doc_start == 1 on rank 1
    assert ((tok_r1[0] >> 7) & 1) == 0  # rev_halo_valid == 0 on rank 1
    assert ((tok_r2[0] >> 6) & 1) == 0  # is_doc_start == 0 on rank 2
    assert all(((tok_r2[i] >> 7) & 1) == 1 for i in range(3))  # rev_halo_valid == 1 on rank 2

    # Edge case: CP>1 with S_local < 64 automatically falls back to ulysses when heads allow
    mod_u = MegaKda(hidden_size=256, num_heads=8, cp_size=4, cp_rank=0, cp_mode="prefix_sum")
    mode_id, mode_str = mod_u._resolve_effective_cp_mode(None, 32)  # pylint: disable=protected-access
    assert mode_id == CP_MODE_ULYSSES and mode_str == "ulysses"
    mod_u.close()
    clear_local_varlen_meta_cache()


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
          card_mark="allcards", essential_mark="essential")
def test_align_zero_offset_and_many_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feature: Zero-offset contiguous outputs and index_copy/index_select fallback for >8 segments.
    Description: Run shift_boundary_fwd/bwd and scatter_pad on non-zero storage_offset slices, and test >8 docs.
    Expectation: Returned tensors always have storage_offset() == 0, and >8-segment scatter/gather round-trips cleanly.
    """
    dev = torch.device("cpu")
    # Simulate P0-1 trigger: CP=2, S_local=100, rank 0 (send_right=36, recv_left=0, pad_rows=0)
    plan_r0 = build_chunk_align_plan(None, 100, 0, 2, 64, dev, align_varlen=True)
    assert plan_r0 is not None
    assert plan_r0.send_right_tokens == 36 and plan_r0.recv_left_tokens == 0
    assert plan_r0.local_raw_len == plan_r0.local_pad_len == 64

    monkeypatch.setattr("hyper_multicore.modules.mega_kda.align._exec_p2p", lambda *a, **kw: None)
    monkeypatch.setattr("hyper_multicore.modules.mega_kda.align._p2p_peer", lambda _g, r: r)

    batched = torch.randn(2, 100, 16, dtype=torch.bfloat16)
    non_zero_slice = batched[1]
    assert non_zero_slice.storage_offset() > 0

    (shifted_fwd,) = shift_boundary_fwd((non_zero_slice,), plan_r0, cp_group=None)
    assert shifted_fwd.is_contiguous() and shifted_fwd.storage_offset() == 0
    assert torch.equal(shifted_fwd, non_zero_slice[:64])

    shifted_bwd = shift_boundary_bwd(non_zero_slice, plan_r0, cp_group=None)
    assert shifted_bwd.is_contiguous() and shifted_bwd.storage_offset() == 0
    padded_bwd = scatter_pad_grad(shifted_bwd, plan_r0)
    assert padded_bwd.is_contiguous() and padded_bwd.storage_offset() == 0

    # Also test no-shift pass-through with non-zero storage_offset
    plan_noshift = build_chunk_align_plan((0, 64, 128), 128, 0, 1, 64, dev, align_varlen=True)
    assert plan_noshift is None
    plan_tail_only = build_chunk_align_plan((0, 100), 100, 0, 1, 64, dev, align_varlen=True)
    assert plan_tail_only is not None and not plan_tail_only.need_shift
    out_bwd_ns = shift_boundary_bwd(non_zero_slice, plan_tail_only, cp_group=None)
    assert out_bwd_ns.is_contiguous() and out_bwd_ns.storage_offset() == 0

    # > 8 segments (10 docs) exercises index_copy_ / index_select branch
    cu_many = tuple(i * 10 for i in range(11))  # 10 docs, total=100
    plan_many = build_chunk_align_plan(cu_many, 100, 0, 1, 64, dev, align_varlen=True)
    assert plan_many is not None and len(plan_many.copy_spans) == 10
    x_many = torch.arange(100 * 8, dtype=torch.bfloat16).reshape(100, 8)
    (pad_many,) = scatter_pad_inputs((x_many,), plan_many)
    assert pad_many.shape == (640, 8)
    assert torch.equal(gather_unpad_output(pad_many, plan_many), x_many)
    clear_local_varlen_meta_cache()

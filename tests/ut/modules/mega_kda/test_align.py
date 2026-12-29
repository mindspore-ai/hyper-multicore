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
"""Packing metadata can be initialized by inference and consumed by training."""
import torch

from hyper_multicore.modules.mega_kda import align
from hyper_multicore.modules.mega_kda.varlen import build_varlen_meta


def test_indexed_alignment_after_inference_and_eviction(monkeypatch):
    """Verify that evicted indices can be rebuilt and reused by autograd."""
    dev = torch.device("cpu")
    align.clear_local_varlen_meta_cache()
    monkeypatch.setattr(align, "_PLAN_CACHE_MAX", 1)
    monkeypatch.setattr(align, "_LOCAL_VARLEN_META_CACHE_MAX", 1)
    cu = tuple(range(0, 51, 5))
    with torch.inference_mode():
        plan = align.build_chunk_align_plan(cu, 50, 0, 1, 64, dev, align_varlen=True)
        meta, enabled = align.build_local_varlen_meta(plan, 64, dev)
    assert enabled and not meta.is_inference() and not plan.valid_idx.is_inference()
    other = align.build_chunk_align_plan((0, 13, 50), 50, 0, 1, 64, dev, align_varlen=True)
    align.build_local_varlen_meta(other, 64, dev)
    assert align.build_chunk_align_plan(cu, 50, 0, 1, 64, dev, align_varlen=True) is not plan
    fresh, _ = align.build_local_varlen_meta(plan, 64, dev)
    assert fresh is not meta and torch.equal(meta, fresh)
    x = torch.randn(50, 3, requires_grad=True)
    restored = align.gather_unpad_output(align.scatter_pad_grad(x, plan), plan)
    assert torch.equal(x, restored)
    assert torch.equal(torch.autograd.grad(restored.sum(), x)[0], torch.ones_like(x))
    align.clear_local_varlen_meta_cache()


def test_global_rank_offset_and_mixed_flags():
    """Check document ranges and boundary flags on a nonzero rank."""
    # Rank 1 starts inside a document and sees cuts at local rows 1 and 47.
    meta = build_varlen_meta((0, 65, 111, 128), 64, 1, 2, 64, torch.device("cpu"))
    for i, (start, end) in enumerate([(0, 0)] + [(1, 46)] * 46 + [(47, 63)] * 17):
        assert ((meta[i].item() >> 16) & 255, (meta[i].item() >> 24) & 255) == (start, end)
    assert (meta[64].item() >> 4) & 15 == 0b0101

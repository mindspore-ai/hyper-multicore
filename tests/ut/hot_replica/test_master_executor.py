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
"""Master binds the borrowed expert layout from the parent's current weights."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import resources as mega_moe_adapter
from hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline import (
    ReplicaPipeline, _band_layout,
)
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from hyper_multicore.modules.mega_moe.heap_manager import _HeapManager



def _builtin_placement(parent, *, replica_bank="shared"):
    parent.spec.route_mode = "bounded_device"
    return mega_moe_adapter.DeviceBF16Placement(
        parent, replica_slots_per_rank=2, dedicated_bank=replica_bank == "dedicated", receive_percent=200,
        rank_nodes=(0,) * parent.spec.ep_size, mte_edges=(),
    )


def _a3_push_spec(home, layout, hidden, intermediate, **options):
    """Build the A3 MTE shape and leave call-specific capabilities explicit."""
    return SimpleNamespace(
        architecture=2201, dispatch_mode="push", transport_engine="mte", local_experts=home,
        expert_weight_layout=layout, hidden_size=hidden, intermediate_size=intermediate, **options,
    )


def test_wide_replica_projection_fits_the_kernel_band_table():
    """Widen dW bands when a projection exceeds the normal 64-band span."""
    assert _band_layout((8192, 3584)) == (292, 29)
    assert _band_layout((8192, 9216)) == (128, 64)
    assert _band_layout((9216, 8192)) == (144, 64)


@pytest.mark.parametrize(("layout", "bands"), [("EIO", 41), ("EOI", 42)])
def test_replica_signal_extent_follows_the_physical_gradient_rows(layout, bands):
    """Budget each projection's actual row bands and keep over-width placement valid."""
    pool = SimpleNamespace(hidden=5248, intermediate=2688,
                           expert_weight_layout=layout, ranks=32, blocks=24, local_experts=6)
    expected_words = (3 * pool.ranks + 2 + bands * pool.blocks) * pool.local_experts * 16 + 32 * pool.blocks
    assert ReplicaPipeline(pool).signal_words == expected_words
    assert ReplicaPipeline(pool, shared_layouts=True).signal_words == (
        (3 * pool.ranks + 2 + 42 * pool.blocks) * pool.local_experts * 16 + 32 * pool.blocks
    )


def test_replica_banks_share_only_compatible_owners():
    """Reserve weights and flags with a compatible workspace, once per physical bank."""
    spec = SimpleNamespace(
        architecture=2201, batch_experts=False, dispatch_mode="push", transport_engine="mte",
        ep_group=None, ep_size=4, local_experts=6, num_experts=24, hidden_size=256,
        intermediate_size=128, num_cube_cores=24, expert_weight_layout="EIO",
        partial_weight_grad_dtype=None,
    )
    hidden = torch.empty((0, spec.hidden_size), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=spec.ep_size),
           patch.object(manager, "reserve") as reserve, patch.object(manager, "bind"),
          patch.object(SharedExpertPool, "allocate")):
        owners, pools = [], []
        for layout, partial_dtype, policy in [("EIO", None, "shared"), ("EOI", None, "shared"),
                                              ("EOI", "float32", "shared"), ("EOI", None, "dedicated")]:
            current = SimpleNamespace(**{**vars(spec), "expert_weight_layout": layout,
                                         "partial_weight_grad_dtype": partial_dtype})
            parent = SimpleNamespace(spec=current, heap_manager=manager, workspace=object())
            owners.append(_builtin_placement(parent, replica_bank=policy))
            owners[-1]._ensure_pool(hidden, 4096, 32768)  # pylint: disable=protected-access
            pools.append(owners[-1].pool)
    assert pools[0] is pools[1]
    assert [pool.bank_experts for pool in pools] == [12, 12, 18, 12]
    assert all(pools[3] is not pool for pool in pools[:3])
    assert pools[0].pipeline.shared_layouts
    assert reserve.call_count == 3
    for index, call in zip((0, 2, 3), reserve.call_args_list, strict=True):
        pool = pools[index]
        assert call.kwargs["workspace_growth"] == (owners[index].parent.workspace, 4096, 32768)
        ((_, layout),), = call.args
        weight_bytes = 3 * pool.bank_experts * spec.hidden_size * spec.intermediate_size * hidden.element_size()
        assert layout.required_bytes == weight_bytes + 1536 + 4 * pool.pipeline.signal_words


@pytest.mark.parametrize(("layout", "dtype", "mode", "extent"), [
    ("EIO", None, ReplicaExecutionMode.BF16_BAND, 16),
    ("EOI", "native", ReplicaExecutionMode.BF16_BAND, 16),
    ("EIO", "float32", ReplicaExecutionMode.FP32_BAND, 24),
    ("EOI", "float32", ReplicaExecutionMode.FP32_BAND, 24),
])
def test_partial_return_keeps_the_configured_dtype(layout, dtype, mode, extent):
    """A different guest count or padded stride cannot select another precision."""
    home = 8
    dims = (5113, 1793) if layout == "EIO" else (5120, 1792)
    spec = _a3_push_spec(home, layout, *dims, batch_experts=False, num_experts=2 * home,
                         ep_size=2, top_k=4, num_cube_cores=24, partial_weight_grad_dtype=dtype)
    spec.rank_id = 0
    owner = _builtin_placement(SimpleNamespace(spec=spec))
    assert owner.bank_extent == extent
    owner.pool = Mock()
    with patch.object(mega_moe_adapter, "load_bridge") as bridge:
        for width in (1, 5, home):
            placement = Mock(borrowed_capacity=width)
            binding = owner.bind_device(placement, False, False)
            assert binding.mode is mode and binding.pool is owner.pool
            assert binding.device_role is bridge.return_value.replica_role.return_value


@pytest.mark.parametrize(("hidden", "intermediate"), [(5120, 1800), (5120, 1793), (5112, 1792), (5112, 1793)])
def test_a3_eio_bf16_bands_preserve_unaligned_matrix_tails(hidden, intermediate):
    """Interior bands use aligned lengths and the last band ends at the true size."""
    for rows, columns in ((hidden, 2 * intermediate), (intermediate, hidden)):
        band_rows, bands = _band_layout((rows, columns))
        assert bands == 1 or band_rows * columns % 16 == 0
        assert 0 < rows - (bands - 1) * band_rows <= band_rows
        assert bands <= 64

@pytest.mark.parametrize(("home", "layout"), [(4, "EOI"), (6, "EIO"), (8, "EOI")])
def test_fused_bank_rebuilds_flags_and_restores_a_retained_binding(home, layout):
    """Restart gives the flags independent storage and the retained graph can republish weights."""
    hidden = torch.empty((0, 16), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=2)):
        pool = SharedExpertPool(hidden, None, home, 16, 2, layout, root=manager,
                                access=manager.access)
    pool.pipeline = ReplicaPipeline(pool)
    pool.bank_experts = 3 * home
    shapes = pool._bank_shapes()  # pylint: disable=protected-access
    pool.weights = tuple(torch.full(shape, 2, dtype=hidden.dtype) for shape in shapes)
    pool.pipeline.storage = torch.full((pool.pipeline.signal_words,), 5, dtype=torch.int32)
    placement = SimpleNamespace(
        borrowed_capacity=home, published_slots=home, copies_by_rank=((-1,) * home,) * 2,
    )
    binding = ExpertWeightBinding(pool, placement, layout, Mock(), ReplicaExecutionMode.FP32_BAND)
    with (patch("torch.npu.Event"), patch("torch.npu.current_stream"), patch.object(torch.Tensor, "record_stream"),
          patch("hyper_multicore.shmem.barrier") as barrier):
        old, specifications = pool._allocations(hidden.dtype)  # pylint: disable=protected-access
        assert old[-1] is pool.pipeline.storage
        assert len(old) == len(specifications) == 3
        replacement = tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specifications)
        pool.bind_restarted_allocations(None, hidden.dtype, hidden.device, 0, replacement)
        barrier.assert_called_once_with(blocking=False)
        assert pool.pipeline.epoch == 0
        assert pool.pipeline.storage is replacement[-1] and not torch.count_nonzero(replacement[-1])
        pool.leased_banks = pool.weights
        pool.pipeline.peer_bases = Mock()
        with patch.object(pool.pipeline, "_prepare_publication") as publish:
            pool.pipeline.begin(pool.weights, binding, backward=False)
            pool.pipeline.begin(pool.weights, binding, backward=True)
        publish.assert_called_once()

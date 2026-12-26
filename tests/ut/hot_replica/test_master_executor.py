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

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank as bank_module
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import pipeline as pipeline_module, resources as mega_moe_adapter
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import _get_mega_bank
from hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline import (
    ReplicaPipeline, _band_layout, supports_pipeline,
)
from hyper_multicore.modules.mega_moe.hot_replica.bf16.bank import ExpertWeightBinding, ReplicaExecutionMode, SharedExpertPool
from hyper_multicore.modules.mega_moe.heap_manager import _HeapCapacityError, _HeapManager


def _builtin_placement(parent, *, bf16_partials=False, replica_bank="shared"):
    planner = mega_moe_adapter.HotReplicaPlanner
    options = {"planner_key": (planner.__module__, planner.__qualname__), "replica_bank": replica_bank}
    return mega_moe_adapter.PlacementResources(parent, options, shared=False, bf16_partials=bf16_partials)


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
    expected_words = (3 * pool.ranks + 2 + bands * pool.blocks) * pool.local_experts * 16
    assert ReplicaPipeline(pool).signal_words == expected_words
    assert ReplicaPipeline(pool, shared_layouts=True).signal_words == (
        (3 * pool.ranks + 2 + 42 * pool.blocks) * pool.local_experts * 16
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
            owners.append(_builtin_placement(parent, bf16_partials=True, replica_bank=policy))
            pools.append(_get_mega_bank(hidden, owners[-1], tokens=4096, received=32768, pipeline=True))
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


@pytest.mark.parametrize(("layout", "dtype", "capability", "mode", "extent"), [
    ("EIO", None, True, ReplicaExecutionMode.BF16_BAND, 16),
    ("EOI", "native", True, ReplicaExecutionMode.BF16_BAND, 16),
    ("EIO", "float32", False, ReplicaExecutionMode.FP32_BAND, 24),
    ("EOI", "float32", False, ReplicaExecutionMode.FP32_BAND, 24),
    ("EOI", None, False, ReplicaExecutionMode.STAGED, 16),
])
def test_partial_return_keeps_the_configured_dtype(layout, dtype, capability, mode, extent):
    """A different guest count or padded stride cannot select another precision."""
    home = 8
    dims = (5113, 1793) if layout == "EIO" else (5120, 1792)
    spec = _a3_push_spec(home, layout, *dims, batch_experts=False, num_experts=2 * home,
                         ep_size=2, top_k=4, num_cube_cores=24, partial_weight_grad_dtype=dtype)
    owner = _builtin_placement(SimpleNamespace(spec=spec), bf16_partials=capability)
    assert owner.bank_extent == extent
    pool = SimpleNamespace(local_experts=home, rank=0, blocks=spec.num_cube_cores, bank_experts=extent)
    pool.pipeline = ReplicaPipeline(pool) if owner.pipeline_enabled else None
    owner.pool = pool
    hidden = torch.empty((0, spec.hidden_size), dtype=torch.bfloat16)
    for used, width in ((1, 1), (5, home), (6, 6), (home, home)):
        incoming = tuple(range(home, home + used)) + (-1,) * (width - used)
        placement = SimpleNamespace(borrowed_capacity=width, copies_by_rank=(incoming, (-1,) * width),
                                    counts_by_source=torch.empty((2, 2 * (home + width))))
        if mode is ReplicaExecutionMode.STAGED:
            assert owner.bind(hidden, placement, tokens=4096, training=True) is None
            with pytest.raises(RuntimeError, match="No fused dW band protocol with BF16 partials"):
                owner.bind(hidden, placement, tokens=4096, mandatory=True, training=True)
            assert owner.bind(hidden, placement, tokens=4096).mode is ReplicaExecutionMode.STAGED
        else:
            binding = owner.bind(hidden, placement, tokens=4096, mandatory=True, training=True)
            assert binding.mode is mode and binding.pool is pool


@pytest.mark.parametrize(("hidden", "intermediate"), [(5120, 1800), (5120, 1793), (5112, 1792), (5112, 1793)])
def test_a3_eio_bf16_bands_preserve_unaligned_matrix_tails(hidden, intermediate):
    """Interior bands use aligned lengths and the last band ends at the true size."""
    spec = _a3_push_spec(6, "EIO", hidden, intermediate, batch_experts=False)
    assert supports_pipeline(spec, 6, bf16_partials=True)
    for rows, columns in ((hidden, 2 * intermediate), (intermediate, hidden)):
        band_rows, bands = _band_layout((rows, columns))
        assert bands == 1 or band_rows * columns % 16 == 0
        assert 0 < rows - (bands - 1) * band_rows <= band_rows
        assert bands <= 64


def test_a3_eio_full_fp32_bank_aligns_its_suffix_for_odd_expert_strides():
    """The first FP32 partial begins past the last weight at a valid float address."""
    spec = _a3_push_spec(5, "EIO", 5113, 1793, batch_experts=False, num_experts=10,
                         ep_size=2, partial_weight_grad_dtype="float32")
    owner = _builtin_placement(SimpleNamespace(spec=spec))
    elems = spec.hidden_size * spec.intermediate_size
    assert owner.bank_extent == 16
    assert supports_pipeline(spec, spec.local_experts, bank_experts=owner.bank_extent)
    offset_bytes = elems * (2 * owner.bank_extent - 4 * spec.local_experts)
    assert offset_bytes % 4 == 0
    assert offset_bytes >= 2 * spec.local_experts * elems


@pytest.mark.parametrize(("home", "layout"), [(4, "EOI"), (6, "EIO"), (8, "EOI")])
def test_fused_bank_rebuilds_flags_and_restores_a_retained_binding(home, layout):
    """Restart gives the flags independent storage and the retained graph can republish weights."""
    hidden = torch.empty((0, 16), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=2)):
        pool = SharedExpertPool(hidden, None, home, 16, 2, layout, root=manager,
                                access=manager.access, pipeline=True)
    pool.bank_experts = 3 * home
    shapes = pool._bank_shapes()  # pylint: disable=protected-access
    pool.weights = tuple(torch.full(shape, 2, dtype=hidden.dtype) for shape in shapes)
    pool.pipeline.storage = torch.full((pool.pipeline.signal_words,), 5, dtype=torch.int32)
    placement = SimpleNamespace(
        borrowed_capacity=home, published_slots=home, copies_by_rank=((-1,) * home,) * 2,
    )
    binding = ExpertWeightBinding(pool, placement, layout, execution_mode=ReplicaExecutionMode.FP32_BAND)
    with (patch("torch.npu.Event"), patch("torch.npu.current_stream"), patch.object(torch.Tensor, "record_stream"),
          patch("hyper_multicore.shmem.barrier") as barrier):
        binding.save_snapshot(pool.weights)
        old, specifications = pool._allocations(hidden.dtype)  # pylint: disable=protected-access
        assert old[-1] is pool.pipeline.storage
        assert len(old) == len(specifications) == 3
        replacement = tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specifications)
        pool.bind_restarted_allocations(None, hidden.dtype, hidden.device, 0, replacement)
        barrier.assert_called_once_with(blocking=False)
        assert pool.pipeline.epoch == 0
        assert pool.pipeline.storage is replacement[-1] and not torch.count_nonzero(replacement[-1])
        pool.leased_banks = pool.weights
        with patch.object(pool.pipeline, "_publish_weights") as publish:
            pool.pipeline.begin(pool.weights, binding, backward=False)
            pool.pipeline.begin(pool.weights, binding, backward=True)
        publish.assert_not_called()
        assert all(torch.equal(tensor[:home], saved) for tensor, saved in zip(pool.weights, binding.snapshot[0]))
        assert binding.weight_epoch == 1 and binding.gradient_epoch == 2
        assert pool.statistics["fused_snapshot_restores"] == 1

@pytest.mark.parametrize(("receive_percent", "expected_rows"), ((None, 61440), (120, 59008)))
def test_first_shared_push_bank_respects_the_preferred_receive_limit(
    receive_percent: int | None, expected_rows: int,
) -> None:
    """Keep actual placed demand separate from bounded initial reservation."""
    spec = _a3_push_spec(8, "EOI", 4096, 1408, batch_experts=False, num_experts=64, ep_size=8, top_k=8,
                         num_cube_cores=20, initial_capacity_factor=1.25, partial_weight_grad_dtype=None)
    planner = mega_moe_adapter.HotReplicaPlanner
    options = {
        "planner_key": (planner.__module__, planner.__qualname__),
        "receive_percent": receive_percent,
    }
    parent = SimpleNamespace(spec=spec, workspace=object(), heap_manager=object())
    owner = mega_moe_adapter.PlacementResources(parent, options, shared=True, bf16_partials=True)
    placement = SimpleNamespace(
        borrowed_capacity=1, receive_capacity=58983, counts_by_source=torch.empty((8, 72)),
        copies_by_rank=((8,), (-1,), (-1,), (-1,), (-1,), (-1,), (-1,), (-1,)),
    )
    with patch.object(mega_moe_adapter, "_get_mega_bank") as get_bank:
        get_bank.return_value = SimpleNamespace(pipeline=Mock(), blocks=20)
        hidden = torch.empty(0, dtype=torch.bfloat16)
        assert owner.bind(hidden, placement, tokens=6144).pool is get_bank.return_value
    assert get_bank.call_args.kwargs["preferred_receive"] == expected_rows
    assert get_bank.call_args.kwargs["received"] == placement.receive_capacity
    assert owner.bank_extent == 16
    owner.pool = None
    with patch.object(mega_moe_adapter, "_get_mega_bank", side_effect=_HeapCapacityError("budget exceeded")):
        assert owner.bind(hidden, placement, tokens=6144) is None
        with pytest.raises(_HeapCapacityError, match="budget exceeded"):
            owner.bind(hidden, placement, tokens=6144, mandatory=True)
    assert owner.pool is None and owner.statistics["heap_rejections"] == 2


def test_replica_copy_streams_are_reused_across_rotating_peers() -> None:
    """Bound streams across calls and drain each active lane once per use."""
    lanes = [Mock(), Mock()]
    compute = Mock()
    npu = SimpleNamespace(
        Stream=Mock(side_effect=lanes), Event=Mock(side_effect=Mock),
        current_stream=Mock(return_value=compute), stream=Mock(side_effect=lambda _: nullcontext()),
    )
    bank = (torch.empty((2, 4)), torch.empty((2, 2)))
    pool = SimpleNamespace(local_experts=2, ranks=7, rank=0, device="cpu", leased_banks=bank)
    pipeline = ReplicaPipeline(pool)
    rank_lines = 7 * 2 * pipeline_module._LINE_WORDS  # pylint: disable=protected-access
    pipeline.storage = torch.zeros(rank_lines, dtype=torch.int32)
    ready = torch.zeros((2, 2, pipeline_module._LINE_WORDS), dtype=torch.int32)  # pylint: disable=protected-access
    weights = tuple(tensor.clone() for tensor in bank)

    with (
        patch.object(torch, "npu", npu, create=True),
        patch.object(torch.Tensor, "record_stream"),
        patch.object(pipeline_module.shmem, "wait_signal") as wait_credit,
        patch.object(pipeline_module, "_put_sdma") as put,
        patch.object(pipeline_module, "_words_tensor", return_value=torch.zeros(4, dtype=torch.uint8)),
    ):
        for peers in ((1, 2, 3), (4, 5, 6)):
            bindings = SimpleNamespace(edges=(1, (), tuple((peer, 0, 0) for peer in peers)))
            pipeline._publish_weights(weights, bindings, ready, rank_lines, backward=False)  # pylint: disable=protected-access
            for event, lane in zip(bindings.transfers, lanes, strict=True):
                event.record.assert_called_once_with(lane)
            pipeline.complete(bindings)
            assert bindings.transfers == ()
    assert npu.Stream.call_count == 2
    assert [lane.wait_event.call_count for lane in lanes] == [2, 2]
    assert compute.wait_event.call_count == 4
    assert wait_credit.call_count == 6
    assert [call.args[0] for call in npu.stream.call_args_list] == [lanes[0], lanes[1], lanes[0]] * 2
    assert [call.args[2] for call in put.call_args_list] == [peer for peer in range(1, 7) for _ in range(4)]


@pytest.mark.parametrize("failure", ["put", "create", "record", "publish"])
def test_publication_failure_quarantines_bank_until_all_lanes_drain(failure):
    """Drive the real lease and copy path, including failed claim and close retries."""
    hidden = torch.empty((0, 16), dtype=torch.bfloat16)
    manager = _HeapManager(None, hidden)
    with (patch("torch.distributed.get_rank", return_value=0),
          patch("torch.distributed.get_world_size", return_value=2)):
        pool = SharedExpertPool(hidden, None, 1, 16, 1, "EOI", root=manager, access=manager.access, pipeline=True)
    pool.weights = (torch.zeros((2, 4)), torch.zeros((2, 2)))
    pool.completion_event = Mock()
    pool.pipeline.storage = torch.zeros(pool.pipeline.signal_words, dtype=torch.int32)
    placement = SimpleNamespace(borrowed_capacity=1, copies_by_rank=((-1,), (0,)))
    binding = ExpertWeightBinding(pool, placement, "EOI", execution_mode=ReplicaExecutionMode.FP32_BAND)
    error = ValueError("interrupted")
    lane, compute, done = Mock(), Mock(), Mock()
    if failure == "record":
        done.record.side_effect = error
    deps = [Mock(), error if failure == "create" else done, error if failure == "publish" else Mock()]
    npu = SimpleNamespace(Stream=Mock(return_value=lane), Event=Mock(side_effect=deps),
                          current_stream=Mock(return_value=compute), stream=Mock(side_effect=lambda _: nullcontext()))
    waiter = done if failure == "publish" else lane
    waiter.synchronize.side_effect = RuntimeError("busy")
    with (patch.object(torch, "npu", npu, create=True), patch.object(torch.Tensor, "record_stream"),
          patch.object(pipeline_module.shmem, "wait_signal"),
          patch.object(pipeline_module, "_put_sdma", side_effect=[None, error] if failure == "put" else None) as put,
          patch.object(pipeline_module, "_words_tensor", return_value=torch.zeros(4, dtype=torch.uint8))):
        with pytest.raises(ValueError) as caught:
            binding.acquire(pool.weights)
        assert put.called and caught.value is error and "busy" in str(error.__cause__)
        assert pool.in_use and pool.leased_banks
        with pytest.raises(RuntimeError, match="busy"):
            pool.claim("EOI")
        with pytest.raises(RuntimeError, match="busy"):
            pool.release()
        with pytest.raises(RuntimeError, match="busy"):
            pool.close()
        other = SimpleNamespace(root=manager, access=manager.access)
        with (pytest.raises(RuntimeError, match="busy"),
              bank_module._ordered_transfers(other)):  # pylint: disable=protected-access
            pytest.fail("A second bank submitted before the failed transfer completed")
        pool.completion_event.record.assert_not_called()
        waiter.synchronize.side_effect = None
        assert pool.can_close()
        compute.synchronize.assert_called_once()
        pool.completion_event.record.assert_called_once_with(compute)
        assert not pool.in_use and not pool.leased_banks
        pool.claim("EOI")
        pool.release()

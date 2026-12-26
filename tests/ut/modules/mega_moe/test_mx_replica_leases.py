# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Host contract for transient MX commands. Only symmetric storage may be cached."""
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock
import weakref

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica import mx_prefetch as weight
from hyper_multicore.modules.mega_moe.hot_replica.mx_adapter import _indexed_records
from hyper_multicore.modules.mega_moe.hot_replica.mx_gradient import MXGradientPool, multicore_ops


def _banks():
    return (torch.empty(1024), torch.empty(512), torch.empty(4096), torch.empty(8192))


def _physical(size):
    return SimpleNamespace(
        row_data=torch.empty(2, 16, size, dtype=torch.uint8), row_scale=torch.empty(2, 16, 2, dtype=torch.uint8),
        col_data=torch.empty(2, size, 16, dtype=torch.uint8), col_scale=torch.empty(2, 2, 16, dtype=torch.uint8))


@pytest.fixture(name="pool")
def _pool(monkeypatch):
    """Use real CPU views with an explicit fake consumption stream."""
    device = MagicMock()
    device.current_stream.return_value = object_stream = MagicMock()
    monkeypatch.setattr(torch, 'npu', device, raising=False)
    monkeypatch.setattr(torch.Tensor, 'record_stream', MagicMock())
    monkeypatch.setattr(weight.shmem, 'host_barrier', MagicMock())
    bank = object.__new__(MXGradientPool)
    bank.local_experts, bank.guest_slots, bank.ranks, bank.rank = 2, 2, 4, 1
    bank.generation, bank.device, bank.weights = 0, torch.device('cpu'), _banks()
    bank.prefetch, bank._guests = weight.MXDeviceWeightPrefetch(bank), None
    bank.leased_banks = bank.weights
    bank.statistics, bank.cache_generation, bank._qp_count = {'gradient_returns': 0}, 0, 8
    bank.hidden, bank.intermediate, bank.bank_experts = 16, 16, 2
    bank.dtype, bank.pipeline, bank.expert_weight_layout = torch.bfloat16, None, 'transposed'
    bank.claim, bank.release = MagicMock(), MagicMock()
    monkeypatch.setattr(multicore_ops, 'zero_empty_replica_gradients', MagicMock())

    def _stage(packet, ids, weight_epoch, rank, epoch=0, grads=(), groups=None):
        assert rank == bank.rank
        words = packet.view(torch.int64)
        words[0], words[5] = weight_epoch, ids.data_ptr()
        if groups is not None:
            for j, offset in enumerate(words[9:11].tolist()):
                start = 8 + offset
                words[start + 3] = epoch + j
                words[start + 5] = grads[1 - j].data_ptr()
                words[start + 10] = ids.data_ptr()

    monkeypatch.setattr(multicore_ops, 'stage_mx_replica', _stage)
    return bank, object_stream


def _placement(slots):
    return SimpleNamespace(borrowed_capacity=slots, copies=torch.full((4, slots), -1, dtype=torch.int))


def test_mx_view_identity_and_lifetime(pool):
    """Banks track shape, slot count and generation, and fence only cross-stream reuse."""
    bank, original = pool
    current = _placement(2)
    p = bank.prefetch
    with torch.inference_mode(), p.lease((_physical(32), _physical(64)), current, backward=False) as (first, packet):
        assert not first[0].is_inference() and packet.numel() == 64
        with pytest.raises(RuntimeError):
            with p.lease((), current, backward=False):
                pass
    with p.lease((_physical(32), _physical(64)), current, backward=False) as (same, _):
        assert first is same
    original.wait_event.assert_not_called()
    other = torch.npu.current_stream.return_value = MagicMock()
    with p.lease((_physical(16), _physical(64)), _placement(1), backward=False) as (narrow, _):
        assert narrow[0].shape == (1, 16, 16)
    other.wait_event.assert_called_once_with(p.consumed)
    bank.bind_restarted_allocations(None, bank.dtype, bank.device, 0, _banks())
    with p.lease((_physical(16), _physical(64)), _placement(1), backward=False) as (replaced, _):
        assert replaced[0].data_ptr() != narrow[0].data_ptr()
    alias = weakref.ref(replaced[0])
    del replaced
    assert alias() is not None
    bank.bind_restarted_allocations(None, bank.dtype, bank.device, 0, _banks())
    assert alias() is None


@pytest.mark.parametrize("indexed", [False, True])
def test_gradient_commands_rebind_live_pointers_and_epochs(pool, indexed):
    """Each command carries current caller addresses and fresh W2 and W13 epochs."""
    bank, _ = pool
    runtime = SimpleNamespace(spec=SimpleNamespace(indexed_home_experts=2),
                              host=SimpleNamespace(gradient_ready_events=((1, 2, 3, 4), (5, 6, 7, 8))))
    groups = torch.tensor([8, 16, 20, 28])
    inputs = [(_placement(2), (torch.empty(2, 16, 32), torch.empty(2, 16, 16))) for _ in range(2)]
    first = None
    bank.prefetch.weight_template = MagicMock(wraps=bank.prefetch.weight_template)
    views = []
    for n, (p, owners) in enumerate(inputs):
        with bank.prefetch.lease((_physical(32), _physical(64)), p, backward=True, indexed=indexed) as (_, command):
            with bank.native_return(p, runtime, owners, command, device_groups=groups) as (ready, down, up, packet):
                views.append((ready, packet))
                desc = struct.unpack('<8Q', ready.numpy().tobytes())
                assert desc[0] == n + 1 and desc[5] == p.copies.data_ptr()
                assert packet.data_ptr() == ready.data_ptr() + 64
                words = struct.unpack(f'<{packet.numel() // 8}Q', packet.numpy().tobytes())
                for j, addr in enumerate(words[1:3]):
                    assert words[addr + 3] == 2 * n + 1 + j
                    assert words[addr + 5] == owners[1 - j].data_ptr()
                    assert words[addr + 6] == (down, up)[j].data_ptr()
                    assert words[addr + 10] == p.copies.data_ptr()
                if first is not None:
                    assert first[0] is down and first[1] is up
                first = down, up
    assert bank.prefetch.weight_template.call_count == (1 if indexed else 2)
    assert all(a is b for a, b in zip(*views))
    assert bank.release.call_count == 2
    multicore_ops.zero_empty_replica_gradients.reset_mock()
    alias = weakref.ref(down)
    del down, up, first
    assert alias() is not None
    bank.bind_restarted_allocations(None, bank.dtype, bank.device, 0, _banks())
    assert alias() is None


def test_indexed_forward_command_lifetime(pool):
    """Rebind live pointers and invalidate the reusable packet on shape and bank changes."""
    bank, first = pool
    prefetch = bank.prefetch
    packets = []
    placements = [_placement(s) for s in (2, 2, 1, 1)]
    other = MagicMock()
    for index, placement in enumerate(placements):
        if index == 1:
            torch.npu.current_stream.return_value = other
        if index == 3:
            bank.bind_restarted_allocations(None, bank.dtype, bank.device, 0, _banks())
        with prefetch.lease((_physical(32), _physical(64)), placement, backward=False, indexed=True) as (_, packet):
            words = struct.unpack('<8Q', packet.numpy().tobytes())
            assert words[0] == index + 1
            assert words[1] == bank.weights[-1].data_ptr()
            assert words[4] == placement.borrowed_capacity
            assert words[5] == placement.copies.data_ptr()
            assert words[-1] == 2
            packets.append(packet)
            assert other.wait_event.call_count == (0, 1, 1, 2)[index]
    first.wait_event.assert_not_called()
    other.wait_event.assert_called_with(prefetch.consumed)
    assert packets[0] is packets[1] and packets[2] is not packets[1] and packets[3] is not packets[2]
    alias = weakref.ref(packets[-1])
    del packet, packets
    assert alias() is not None
    bank.bind_restarted_allocations(None, bank.dtype, bank.device, 0, _banks())
    assert alias() is None


@pytest.mark.parametrize("cores", [0, 64])
def test_mx_replica_separate_route_order(cores, monkeypatch):
    """Keep the logical expert order when indexed routing runs outside the main kernel."""
    ids = torch.tensor([2, 0, 1, 0], dtype=torch.int32)
    order = torch.tensor([0, 3, 1, 2], dtype=torch.int32)
    op = MagicMock(return_value=[object(), order] if cores else [object()])
    monkeypatch.setattr(multicore_ops, "bounded_indexed_route", op)
    spec = SimpleNamespace(rank_id=1, ep_size=2, max_receive_rows=8, top_k=2, num_cube_cores=32,
                           max_local_num_tokens=2, hidden_size=512, compute_split=0, reduction_cores=cores,
                           indexed_moonep=False)
    planner = SimpleNamespace(native_inputs=(None, None, 256))
    wire = torch.ones((2, 9), dtype=torch.int32)
    _, records, actual = _indexed_records(ids, torch.ones(4), spec, planner, wire)
    assert op.call_args.kwargs["expert_order"] is bool(cores)
    assert actual is (order if cores else None)
    assert records.numel() == 8 and wire[:, 2].eq(1).all()


@pytest.mark.parametrize("body_fails", [False, True])
def test_prefetch_record_failure_fences_reuse_and_close(pool, body_fails):
    """Retain the consuming stream until a successful drain, preserving the launch error."""
    bank, stream = pool
    prefetch = bank.prefetch
    args = ((_physical(32), _physical(64)), _placement(2))
    failure = RuntimeError("record failed")
    prefetch.consumed.record.side_effect = failure
    with pytest.raises(ValueError if body_fails else RuntimeError, match="launch" if body_fails else "record") as error:
        with prefetch.lease(*args, backward=False):
            if body_fails:
                raise ValueError("launch failed")
    if body_fails:
        assert error.value.__cause__ is failure
    assert not prefetch.leased
    torch.npu.current_stream.return_value = MagicMock()
    stream.synchronize.side_effect = RuntimeError("drain failed")
    with pytest.raises(RuntimeError, match="drain failed"):
        with prefetch.lease(*args, backward=True):
            pytest.fail("unsafe reuse")
    with pytest.raises(RuntimeError, match="drain failed"):
        prefetch.wait_for_release()
    stream.synchronize.side_effect = None
    prefetch.wait_for_release()
    assert stream.synchronize.call_count == 3
    prefetch.consumed.synchronize.assert_not_called()
    prefetch.consumed.record.side_effect = None
    with prefetch.lease(*args, backward=True):
        pass
    prefetch.wait_for_release()
    prefetch.consumed.synchronize.assert_called_once_with()
    assert stream.synchronize.call_count == 3


def test_prefetch_staging_failure_keeps_readers_fenced(pool, monkeypatch):
    """A command can enqueue work before failing, even before the caller enters the body."""
    bank, stream = pool
    prefetch = bank.prefetch
    stage = MagicMock(side_effect=RuntimeError("staging failed"))
    monkeypatch.setattr(multicore_ops, "stage_mx_replica", stage)
    with pytest.raises(RuntimeError, match="staging failed"):
        with prefetch.lease((_physical(32), _physical(64)), _placement(2), backward=False, indexed=True):
            pytest.fail("staging should have failed")
    assert not prefetch.leased
    prefetch.consumed.record.assert_called_once_with(stream)
    prefetch.wait_for_release()
    prefetch.consumed.synchronize.assert_called_once_with()
    stream.synchronize.assert_not_called()

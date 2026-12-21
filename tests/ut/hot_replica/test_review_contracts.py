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
"""Exercise the placement and resource cleanup without starting a device runtime."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from hyper_multicore.modules.mega_moe.hot_replica.bf16 import bank
from hyper_multicore.modules.mega_moe import resources as resource_module
from hyper_multicore.modules.mega_moe.hot_replica import device_route, mx_adapter


# These regressions drive the private placement agreement and allocation boundaries.
# pylint: disable=protected-access


def test_retry_free_skips_an_already_released_symmetric_allocation(monkeypatch):
    pool = SimpleNamespace(weights=("first", "second"), pipeline=None)
    free = Mock(side_effect=[None, RuntimeError("busy"), None])
    monkeypatch.setattr("hyper_multicore.shmem.free", free)
    with pytest.raises(RuntimeError, match="busy"):
        bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert pool.weights == ("second",)
    bank.SharedExpertPool._free(pool)  # pylint: disable=protected-access
    assert [c.args for c in free.call_args_list] == [("first",), ("second",), ("second",)]
    assert not pool.weights
def test_bank_lease_covers_in_kernel_publication(monkeypatch):
    """The same bank must wait for its previous launch when ownership changes streams."""
    current, previous, done = Mock(), Mock(), Mock()
    current.device = previous.device
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: current), raising=False)
    pool = Mock(access=nullcontext, lock=nullcontext(), used=True, in_use=False, completion_event=done,
                completion_stream=previous, expert_weight_layout="EIO", weights=(Mock(), Mock()), closed=False)
    bank.SharedExpertPool.claim(pool, "EIO")
    current.wait_event.assert_called_once_with(done)
    assert pool.in_use and pool.leased_banks is pool.weights


@pytest.mark.parametrize("bands", [False, True])
@pytest.mark.parametrize("supply_counts", (False, True))
@pytest.mark.parametrize("shared_votes", range(4))
def test_mx_bounded_route_keeps_logical_counts_and_workspace_contract(monkeypatch, bands, supply_counts, shared_votes):
    """Exercise real resource signatures and result construction, with a padded token bound."""
    parent = create_autospec(resource_module._MegaMoeExecutionResources, instance=True)
    parent.spec = SimpleNamespace(ep_size=2, rank_id=1, local_num_tokens=128, max_local_num_tokens=64,
                                  hidden_size=64, fuse_token_permute=False, max_receive_rows=512,
                                  route_mode="bounded_device", device_route_token_bound=64,
                                  dispatch_mode="push", num_experts=4, auto_tokens=True, dynamic_tokens=True)
    parent.workspace = Mock()
    parent.route_spec.return_value = SimpleNamespace(receive_capacity=512, local_num_tokens=128)
    adapter = mx_adapter.MXPlacementResources(parent, replica_slots_per_rank=1, dedicated_bank=False,
                                              receive_percent=200, rank_nodes=None, mte_edges=None)
    adapter.pool = Mock()
    wire = torch.arange(18, dtype=torch.int32).view(2, 9)
    copies = torch.tensor([[-1], [1]], dtype=torch.int32)
    planner = adapter._device_route = Mock(width=3)
    planner.prepare.return_value = (wire, copies, None, None)
    meta = Mock(group_list=torch.zeros(3), combine_size=torch.arange(8 if bands else 6))
    meta.with_active_experts.return_value = meta
    hidden = torch.empty(32, 64)
    ids = torch.arange(4, dtype=torch.int32).reshape(2, 2).repeat(16, 1)
    counts = torch.full((4,), 16, dtype=torch.int32)
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    monkeypatch.setattr(adapter, "_home_prefix", lambda spec: bands)
    monkeypatch.setattr(adapter, "_permute_input", Mock(return_value=(hidden, ids)))
    monkeypatch.setattr(device_route, "_start_dynamic_gather", Mock(return_value=(wire, None)))
    monkeypatch.setattr(device_route, "_unpack_route_offsets", Mock(return_value=meta))

    payload = Mock(wraps=device_route._dynamic_route_payload)
    monkeypatch.setattr(device_route, "_dynamic_route_payload", payload)
    callbacks = 3 << 17
    mask = (shared_votes << 12) | callbacks
    prepared = adapter.prepare_route(hidden, ids, ids.float(), counts if supply_counts else None, mask,
                                     parent.prepare_auto_workspace)
    expected_mask = callbacks | (shared_votes << 19) | (1 << 8) | (device_route.HOME_PREFIX if bands else 0)
    assert payload.call_args.args[4] == expected_mask
    assert torch.equal(prepared.tokens_per_expert, counts)
    parent.prepare_auto_workspace.assert_called_once_with(128, 512)
    assert prepared.metadata is meta and prepared.maximum_received_slots == 512
    assert prepared.weight_binding.placement.copies is copies
    expected = wire[:, 6:] if bands else meta.combine_size.view(2, 3)
    assert torch.equal(prepared.received_counts, expected)

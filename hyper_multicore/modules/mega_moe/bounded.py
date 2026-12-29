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
"""Shape-only capacity agreement for a single BF16 Push invocation."""

import torch
import torch.distributed as dist

from .hot_replica.planner.moonep import moon_receive_rows
from .hot_replica.planner.receive import receive_limit
from .module import MegaMoeExperts


def _repair_rows(live: int, reserved: int, slots: int, percent: int) -> int:
    """Mirror ReplicaRepairLimit in replica_capacity.h, including its K64 rounding allowance."""
    if not live or live >= reserved or not slots or not percent:
        return live
    parts = slots + 1
    scale = slots * percent
    slack = scale - 100 * parts
    if slack <= 0:
        needed = ((100 * live + scale - 1) // scale + 63) * parts
    else:
        floor = 64 * parts + (6400 * parts * parts + slack - 1) // slack
        needed = max(live, floor)
    return min(reserved, needed)


def _receive_bound(spec, total):
    """Reserve enough rows for all legal repairs while retaining the symmetric workspace."""
    peers, reserved = spec["ep_size"], spec["max_receive_rows"]
    if spec["ordered_replica"]:
        need = moon_receive_rows((total + peers - 1) // peers, spec["num_experts"] // peers, None)
    else:
        percent = spec["receive_percent"]
        live = min(reserved, receive_limit(percent, total, peers))
        need = _repair_rows(live, reserved, spec["replica_slots_per_rank"], percent)
    # Align intermediate allocations and keep a nonempty plan for zero-token calls.
    return min(reserved, max(2048, ((need + 2047) // 2048) * 2048))


def _valid_policy(spec, peers, local_rows):
    """Check the local part of the vote without rejecting a single peer early."""
    indexed = spec["fuse_token_permute"]
    bound = spec["device_route_token_bound"] or 0
    return (spec["precision"] == "bf16" and spec["device_replica_planner"]
             and spec["dispatch_mode"] == "push" and spec["route_mode"] == "bounded_device"
             and not spec["indexed_joint"] and spec["shared_intermediate_size"] is None
             and (not indexed or (spec["fuse_route_metadata"] and spec["compute_split"] is None))
             and local_rows <= bound * spec["top_k"]
             and (not spec["ordered_replica"] or spec["device_route_receive_factor"] is None)
             and peers == spec["ep_size"])


def _agree_bound(spec, local_rows, group):
    """Reduce shape metadata and check the EP policy in the same CPU collective."""
    peers = dist.get_world_size(group)
    valid = (_valid_policy(spec, peers, local_rows)
             and dist.get_process_group_ranks(group) == dist.get_process_group_ranks(spec["ep_group"]))
    indexed = spec["fuse_token_permute"]
    bound = spec["device_route_token_bound"] or 0
    policy = [bound, spec["top_k"], spec["num_experts"], spec["max_receive_rows"] or 0,
              int(indexed), int(spec["ordered_replica"]), spec["receive_percent"] or 0,
              spec["replica_slots_per_rank"] or 0]
    # Each Gloo peer receives one fixed-size record per source. Comparing the
    # records directly avoids reducing an EP-wide sparse vector of row counts.
    record = [int(not valid), *policy, local_rows]
    outgoing = torch.tensor(record * peers, device="cpu", dtype=torch.int64)
    incoming = torch.empty_like(outgoing)
    dist.all_to_all_single(incoming, outgoing, group=group)
    votes = incoming.view(peers, len(record)).tolist()
    if any(row[0] or row[1:-1] != policy for row in votes):
        raise ValueError("Incompatible bounded BF16 Push shape, policy or EP group")
    return _receive_bound(spec, sum(row[-1] for row in votes))


def bounded_push(executor: MegaMoeExperts, hidden_states: torch.Tensor, topk_ids: torch.Tensor,
                 topk_weights: torch.Tensor, *, expert_weights: tuple[torch.Tensor, torch.Tensor],
                 shape_group: dist.ProcessGroup) -> torch.Tensor:
    """Run a single BF16 Push with a smaller local receive budget derived from CPU shapes.

    All EP peers must participate with a CPU group containing the same ordered
    ranks. The device planner owns routing and overflow checks. The budget applies
    only to this call, including its backward. Supports bounded single-bank
    HotReplica and automatic MoonEP. Indexed execution requires fused route
    metadata and whole-expert scheduling. The group must accept CPU tensors.
    """
    # pylint: disable=protected-access
    bound = _agree_bound(executor._resource_group.specification, topk_ids.numel(), shape_group)
    with executor._prepare_invocation(hidden_states, topk_ids, topk_weights, None, expert_weights,
                                      receive_bound=bound) as (flat, weights, resources, route):
        return executor._backend.forward(executor, hidden_states, flat, topk_ids, topk_weights,
                                         weights, resources, route)

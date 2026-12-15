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
"""Lower two logical banks to home slots and borrowed trainable slots."""

from dataclasses import replace

import numpy as np
import torch

from ...route import _EXPERT_WEIGHT_GRAD_MASK, _host_count_metadata, _upload_route_tensor
from ..checkpoint import is_checkpointing
from ..placement import _LoweredPlacement, remap_expert_ids


def _joint_host_route(wire, plan, rank):
    """Merge trainable quotas with home-only frozen in the order of the joint logical IDs."""
    config = plan.config
    ranks, home = config.ep_size, config.home_experts
    width = home + plan.compact_borrowed_width
    trainable = np.frombuffer(plan.dispatch_counts_bytes, dtype=np.int32).reshape(ranks, ranks, config.slots_per_rank)
    trainable = trainable[:, :, :width]
    frozen_counts = wire.reshape(ranks, ranks, 2 * home)[:, :, home:]
    counts = np.concatenate((trainable[:, :, :home], frozen_counts, trainable[:, :, home:]), axis=-1)
    counts = counts.reshape(ranks, -1)
    trainable_logical = np.asarray(plan.slot_to_logical, dtype=np.int32)[:, :width]
    trainable_logical = trainable_logical + (trainable_logical // home) * home
    frozen_logical = np.arange(ranks, dtype=np.int32)[:, None] * (2 * home) + home + np.arange(home, dtype=np.int32)
    logical = np.concatenate((trainable_logical[:, :home], frozen_logical, trainable_logical[:, home:]), axis=-1)
    # Stable ties preserve the physical destination order of each trainable expert's cuts.
    slots = np.argsort(logical.reshape(-1), kind="stable").astype(np.int32, copy=False)
    sorted_joint = np.repeat(slots, counts[rank, slots])
    owners = tuple(row[home:width] for row in plan.slot_to_logical)
    return sorted_joint, counts, trainable.reshape(ranks, -1), owners


def _select_joint_placement(resources, trainable_resources, planner, hidden, ids, gathered, summary,
                         source_rows, inverse, mask, *, snapshot=None, host_rows=None):
    """Use the trainable planner on the trainable columns of the joint count wire."""
    del gathered, source_rows, host_rows
    # pylint: disable=protected-access
    if planner is None:
        return None
    if snapshot is None:
        raise RuntimeError("Joint replica selection requires the single bounded placement wire")
    spec = resources.spec
    rank, ranks, home = spec.rank_id, spec.ep_size, spec.local_experts // 2
    wire = snapshot.wire[:, 3:]
    counts = wire.reshape(ranks, ranks, 2 * home)[:, :, :home].reshape(ranks, -1)
    peak = int(counts.reshape(ranks, ranks, home).sum(axis=(0, 2)).max())
    training = is_checkpointing() or bool(mask & 1 and mask & _EXPERT_WEIGHT_GRAD_MASK)
    prices, limit, keep_home = planner._policy(spec.hidden_size, spec.intermediate_size, spec.num_cube_cores,
                                              training, spec.transport_engine, peak, int(counts.sum()), ranks)
    if keep_home:
        return None
    placement = trainable_resources.placement
    bounded = placement.bounded
    plan = planner._search(counts, bounded.config, bounded.nodes, prices, limit)
    mandatory = limit is not None and peak > limit
    if plan is None:
        if mandatory:
            raise RuntimeError("No trainable placement fits the receive capacity")
        return None
    sorted_ids, joint_counts, trainable_counts, owners = _joint_host_route(wire, plan, rank)
    device = hidden.device
    raw_ids = _upload_route_tensor(torch.from_numpy(sorted_ids), device)
    virtual_ids = remap_expert_ids(hidden, ids, raw_ids, inverse)
    slots = plan.compact_borrowed_width
    distributed_load = joint_counts.reshape((ranks, ranks, 2 * home + slots)).sum(axis=(0, 2))
    local_load = int(distributed_load[rank])
    metadata = _host_count_metadata(joint_counts, spec, max(1, local_load), device)
    metadata = replace(metadata, plan_tokens=summary.plan_tokens, local_num_tokens=hidden.shape[0])
    replicas = torch.tensor(owners, dtype=torch.int32, device="cpu")
    published = max((index + 1 for index, owner in enumerate(owners[rank]) if owner >= 0), default=0)
    trainable_route = _LoweredPlacement(ids, torch.from_numpy(trainable_counts), replicas, slots,
                                  max(plan.destination_loads), plan.destination_loads[rank], published, owners,
                                  plan.destination_counts[rank][:home], None)
    binding = placement.bind(hidden, trainable_route, tokens=summary.plan_tokens, training=training,
                             mandatory=mandatory)
    if binding is None or not binding.fused:
        if mandatory:
            raise RuntimeError("Joint execution requires fused trainable replicas")
        return None
    binding.joint_route = _LoweredPlacement(
        virtual_ids, _upload_route_tensor(torch.from_numpy(joint_counts), device), replicas, slots,
        int(distributed_load.max()), local_load, published, owners, trainable_route.owner_rows, metadata,
    )
    return binding

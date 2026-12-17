# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bind module-specific CP settings to the KDA task schedule."""

import torch

from hyper_multicore.tasks.mega_kda_plan import replay_enabled, schedule_for_layout


def check_prefix_group(group, device):
    """Reject mixed or invalid replay settings before a rank starts waiting on its neighbor."""
    import torch.distributed as dist

    try:
        mode = int(replay_enabled())
    except ValueError:
        mode = 2
    # One check per module, outside the steady-state launch path. Even ranks with a
    # malformed setting must participate so peers do not get stuck in a collective.
    flags = torch.tensor([int(mode == i) for i in range(3)], dtype=torch.int32, device=device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    off, on, invalid = flags.tolist()
    if invalid or (off and on):
        raise ValueError("All PrefixSum ranks must agree on HYPER_MEGA_KDA_PREFIX_REPLAY (0 or 1)")


def forward_schedule(device, spec, *, gates=False, packed=False):
    """Bind the forward graph before entering the autograd function."""
    from .graph import CP_MODE_PREFIX_SUM
    replay = spec.cp_size > 2 and spec.cp_mode == CP_MODE_PREFIX_SUM and replay_enabled()
    # Only the uneven 32-to-24 layout has a second-head tail to advance.
    # With four heads per worker, keep the original single Prepare pass.
    heads = 32 if (packed and spec.num_heads == 32 and spec.cp_mode == CP_MODE_PREFIX_SUM
                   and spec.cp_size == 16 and spec.num_cube_cores == 24) else 0
    return schedule_for_layout(device, "gates" if gates else "forward", spec.num_cube_cores,
                               spec.cp_size, spec.cp_rank, replay, heads=heads)

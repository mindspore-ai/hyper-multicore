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
"""Unit tests for graph-derived transport completion credits."""
from types import SimpleNamespace

from hyper_multicore.modules.mega_moe.backends.mxfp8.adaptive_credits import (
    apply_adaptive_row_credits,
)


class _Graph:
    """Small graph double exposing the public builder protocol."""

    def __init__(self) -> None:
        """Initialize the emitted operation sequence."""
        self._ops = [
            SimpleNamespace(name="prelude", task_num=1),
            SimpleNamespace(name="dispatch", task_num=8),
            SimpleNamespace(name="combine", task_num=4),
        ]

    def topological_sort(self) -> list[SimpleNamespace]:
        """Return operations in builder order."""
        return self._ops


def _case(dispatch_mode: str = "push", non_uniform: bool = False) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build a minimal indexed-Push graph and runtime configuration."""
    tasks = [SimpleNamespace(trigger_event=0, task_index=0)]
    for expert in range(4):
        width = 2 if not non_uniform or expert != 3 else 1
        tasks.extend(SimpleNamespace(trigger_event=expert + 1, task_index=i)
                     for i in range(width))
    tasks.extend(SimpleNamespace(trigger_event=9, task_index=i) for i in range(4))
    cfg = SimpleNamespace(
        all_tasks=tasks,
        event_capacity=16,
        all_event_num_triggers=[0] + [2] * 4 + [0] * 4 + [4] + [0] * 6,
    )
    spec = SimpleNamespace(
        indexed_home_experts=True,
        dispatch_mode=dispatch_mode,
        forward_dispatch_dtype="mxfp8",
        device_route_token_bound=8,
        num_cube_cores=4,
        num_experts=4,
        top_k=2,
    )
    return cfg, spec


def test_credits_follow_graph_geometry():
    cfg, spec = _case()
    assert apply_adaptive_row_credits(cfg, _Graph(), spec, forward=True)
    assert cfg.all_event_num_triggers[1:5] == [32] * 4
    assert cfg.all_event_num_triggers[9] == 16


def test_unsupported_layout_is_a_noop():
    cfg, spec = _case(dispatch_mode="pull")
    before = list(cfg.all_event_num_triggers)
    assert not apply_adaptive_row_credits(cfg, _Graph(), spec, forward=True)
    assert cfg.all_event_num_triggers == before


def test_non_uniform_event_groups_are_a_noop():
    cfg, spec = _case(non_uniform=True)
    before = list(cfg.all_event_num_triggers)
    assert not apply_adaptive_row_credits(cfg, _Graph(), spec, forward=True)
    assert cfg.all_event_num_triggers == before


def test_second_pass_does_not_overwrite_existing_credits():
    cfg, spec = _case()
    assert apply_adaptive_row_credits(cfg, _Graph(), spec, forward=True)
    assert not apply_adaptive_row_credits(cfg, _Graph(), spec, forward=True)
    assert cfg.all_event_num_triggers[1:5] == [32] * 4

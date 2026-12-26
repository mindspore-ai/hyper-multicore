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
"""CPU contracts for planner count formats and optional execution dependencies."""

from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_multicore.experimental import HotReplicaPlanner, PlacementRequest
from hyper_multicore.modules.mega_moe.hot_replica.bf16.resources import render_geometry
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner import hot_replica, receive
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import receive_limit, select_replica_plan


class TestHotReplicaPlacement(unittest.TestCase):
    """Reject invalid metadata before any optional device kernel is called."""

    def test_receive_limit_is_exact_and_auto_has_no_limit(self) -> None:
        self.assertIsNone(receive_limit(None, 525, 4))
        self.assertEqual(receive_limit(102, 525, 4), 134)
        self.assertEqual(receive_limit(100, 525, 4), 132)

    def test_capacity_placement_preserves_source_quotas(self) -> None:
        """Conserve each source quota for both wire dtypes."""
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                counts = torch.tensor([[4, 0], [2, 0]], dtype=dtype)
                plan = select_replica_plan(counts.numpy(), ExpertReplicaConfig(2, 2, 1), soft_target=3)
                ids = torch.zeros(4, 1, dtype=torch.int32)
                geometry = render_geometry(plan, SimpleNamespace(rank_id=0), ids.device, 4, prepare_metadata=False)
                result = geometry.lower(torch.empty(4, 4), ids, torch.arange(4, dtype=torch.int32))
                torch.testing.assert_close(result.virtual_ids, torch.tensor([[0], [0], [0], [3]], dtype=torch.int32))
                torch.testing.assert_close(result.counts_by_source,
                                           torch.tensor([[3, 0, 0, 1], [0, 0, 0, 2]], dtype=torch.int32))
                torch.testing.assert_close(result.copies, torch.tensor([[-1], [0]], dtype=torch.int32))
                self.assertEqual((result.receive_capacity, result.published_slots), (3, 0))

    def test_full_guest_budget_can_balance_an_empty_home_rank(self) -> None:
        """An empty rank needs all eight guest slots to reach the exact EP mean."""
        experts, ranks, home = 128, 16, 8
        counts = tuple(tuple(1024 if source == expert // home and source else 0 for expert in range(experts))
                       for source in range(ranks))
        with self.assertRaisesRegex(ValueError, "receive limit"):
            select_replica_plan(counts, ExpertReplicaConfig(experts, ranks, home - 1), limit=7680)
        placement = select_replica_plan(counts, ExpertReplicaConfig(experts, ranks, home), limit=7680)
        self.assertEqual(placement.replica_slots_used[0], home)
        self.assertEqual(placement.destination_loads, (7680,) * ranks)

    def test_wide_counts_reject_overflow_before_allocator(self) -> None:
        """A large INT64 wire count must never wrap to a negative planner value."""
        request = PlacementRequest(((2**31, 0), (0, 0)), 2**31, 2**31, 0, 4, 4, 24, False)
        with self.assertRaisesRegex(ValueError, "INT32 planner limit"):
            HotReplicaPlanner().plan(request)

    def test_invalid_topologies_fail_before_allocator(self) -> None:
        """An invalid rank or expert extent cannot launch an asymmetric plan."""
        request = PlacementRequest(((0, 0), (0, 0)), 0, 0, 0, 4, 4, 24, False)
        for changes in ({"counts_by_source": ((0, 0, 0),) * 2}, {"rank": 2}, {"counts_by_source": ()}):
            with self.subTest(changes=changes):
                with (
                    patch.object(hot_replica, "select_replica_plan") as allocate,
                    self.assertRaises(ValueError),
                ):
                    HotReplicaPlanner().plan(replace(request, **changes))
                allocate.assert_not_called()


    def test_compiled_prefix_selector_matches_python(self) -> None:
        """Use the production extension and compare exact moves, including tie-breaking."""
        planner_dir = Path(receive.__file__).parents[1]
        rng = Random(64)
        config = ExpertReplicaConfig(12, 4, 2)
        with tempfile.TemporaryDirectory() as directory, patch.object(receive, "_backend", None):
            library = planner_dir.parents[2] / "host/_replica_host.so"
            if (planner_dir / "csrc/replica_planner.cpp").is_file():
                script = planner_dir.parents[3] / "build_replica.py"
                build = [sys.executable, str(script), "--phase", "planner", "--output-dir", directory]
                subprocess.run(build, check=True)
                library = Path(directory) / library.name
            elif not library.is_file():
                self.skipTest("Installed wheel has no optional A3 Host Planner")
            with patch.object(receive, "_PLANNER_ABI", -1), self.assertRaisesRegex(RuntimeError, "ABI mismatch"):
                receive.load_replica_planner(library)
            receive.load_replica_planner(library)
            for case in range(80):
                counts = tuple(tuple(rng.randrange(12) for _ in range(12)) for _ in range(4))
                totals = tuple(map(sum, zip(*counts)))
                loads = [sum(totals[start:start + 3]) for start in range(0, 12, 3)]
                target = (sum(loads) + 3) // 4
                levels = (target, (target + max(loads) + 1) // 2)
                nodes = (0, 0, 1, 1)
                costs = receive.ReplicaCost(2., ((1., 4.), (1.25, 1.)), search_single_slot=bool(case % 2))
                multiplier = 1.5 if case % 3 else 1.
                capacity = target if case % 4 == 0 else None
                # pylint: disable-next=protected-access
                expected = receive._select_python_prefixes(
                    totals, loads, config, levels, nodes, multiplier, costs, counts, capacity,
                )
                with self.subTest(case=case):
                    moves, peak = receive.select_prefix(
                        totals, counts, config, levels, nodes, multiplier, costs, capacity,
                    )
                    self.assertEqual((tuple(moves), peak), (tuple(expected[0]), expected[1]))
            self.assertIsNone(receive.select_prefix(
                totals, counts, config, (2**30 + 1,), nodes, multiplier, costs, None,
            ))

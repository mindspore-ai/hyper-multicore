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
"""Unit tests for Engram API validation and metadata."""
import unittest

import torch

from hyper_multicore.ops.engram.op_api.engram import engram_owner_plan, engram_unique_rows, hyper_mega_engram_fused
from tests.common.mark_utils import arg_mark


class TestEngramOps(unittest.TestCase):
    """Validate Engram metadata and public input checks."""
    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_counting_unique_matches_torch(self):
        ids = torch.tensor([7, 2, 7, 1, 2, 7, 3, 1], dtype=torch.int64)
        actual_ids, actual_inverse = engram_unique_rows(ids, 8)
        expected_ids, expected_inverse = torch.unique(ids, sorted=True, return_inverse=True)
        torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(actual_inverse, expected_inverse, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_sparse_table_uses_sorted_unique(self):
        ids = torch.tensor([7, 2, 7], dtype=torch.int64)
        actual_ids, actual_inverse = engram_unique_rows(ids, 100)
        expected_ids, expected_inverse = torch.unique(ids, sorted=True, return_inverse=True)
        torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(actual_inverse, expected_inverse, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_owner_plan_matches_ep_partition(self):
        """Return owner-major metadata for contiguous EP table partitions."""
        ids = torch.tensor([7, 2, 7, 1, 2, 7, 3, 1, 11, 10], dtype=torch.int64)
        unique_ids, inverse, owner, send_counts = engram_owner_plan(ids, 12, 4, 3)
        torch.testing.assert_close(unique_ids, torch.tensor([1, 2, 3, 7, 10, 11]))
        torch.testing.assert_close(inverse, torch.tensor([3, 1, 3, 0, 1, 3, 2, 0, 5, 4]))
        torch.testing.assert_close(owner, torch.tensor([0, 0, 0, 1, 2, 2]))
        torch.testing.assert_close(send_counts, torch.tensor([3, 1, 2]))
        with self.assertRaisesRegex(ValueError, "logical_rows"):
            engram_owner_plan(ids, 16, 4, 3)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_gate_rejects_non_npu_input(self):
        hidden = torch.zeros((1, 2, 4, 8), dtype=torch.bfloat16)
        key_value = torch.zeros((1, 2, 40), dtype=torch.bfloat16)
        weight = torch.ones((4, 8), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "requires an NPU"):
            hyper_mega_engram_fused(hidden, key_value, weight)


if __name__ == "__main__":
    unittest.main()

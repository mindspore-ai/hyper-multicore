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
"""Guard the static MHC runtime ABI while migrating Host scheduling."""
import hashlib

import pytest

from hyper_multicore.modules.mega_mhc.graph import build_mega_mhc_graph
from hyper_multicore.modules.mega_mhc.plan import build_mega_mhc_plan
from hyper_multicore.modules.mega_mhc_grad.graph import build_mega_mhc_grad_graph
from hyper_multicore.modules.mega_mhc_grad.plan import build_mega_mhc_grad_plan
from hyper_multicore.scheduler._core.graph import TilePartition


# CPU wire images from 34a628a. Include unused descriptors, events, queues
# and diagnostic fields, not just the live task list.
@pytest.mark.parametrize("tokens,hidden,cubes,expected", [
    (4097, 4096, 20, "807127d694f6c5225e525e937510e7fa2b8ca9986d500271c988a4ab00109db1"),
    (16385, 5120, 32, "e4eb6787adff0fa6a9ab4c13df5ba4a8f8e29c58ccd3af142032f73206938f3b"),
])
def test_forward_ring_and_resolved_tile(tokens, hidden, cubes, expected):
    """Preserve ring wrap, vector waves and automatic tile growth."""
    plan = build_mega_mhc_plan(tokens, hidden, "cpu", cubes, 32)
    graph, partition = build_mega_mhc_graph(tokens, hidden, cubes, 32)
    assert partition == TilePartition(tokens, plan.token_tile)
    assert all(node.task_num == partition.count for node in graph.topological_sort())
    assert hashlib.sha256(plan.runtime_config_tensor.numpy().tobytes()).hexdigest() == expected


@pytest.mark.parametrize("tokens,hidden,cubes,expected", [
    (129, 5120, 24, "be33975cf65b2097f18b36d41dc28eabbd4e90507df3ce5fd8be668f52b23226"),
    (65, 4096, 32, "cd01cf1ef3c41e0adab753b97896e6e5d3abffe93579d77cecfe08652cdbed3e"),
])
def test_backward_partial_macro(tokens, hidden, cubes, expected):
    """Preserve the final macro's producer count and polling intervals."""
    plan = build_mega_mhc_grad_plan(tokens, hidden, "cpu", cubes, 2 * cubes, 32)
    _, partition = build_mega_mhc_grad_graph(tokens, hidden, 32, num_vector_cores=2 * cubes)
    assert partition == TilePartition(tokens, plan.token_tile)
    assert hashlib.sha256(plan.runtime_config_tensor.numpy().tobytes()).hexdigest() == expected

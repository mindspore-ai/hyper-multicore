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
"""Launch the HotReplica device regressions."""
import json
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark

from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import prepare_multicore_test_environment, without_inherited_rank_environment
from tests.common.port_utils import allocate_port


def _run(monkeypatch, tmp_path, case, *, ranks=2, timeout=420, edge=False):
    prepare_multicore_test_environment()
    monkeypatch.setenv("EDGE_OUT" if edge else "HOT_REPLICA_TEST_RESULTS", str(tmp_path))
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT", f"tcp://127.0.0.1:{allocate_port()}")
    worker = "_test_hot_replica_edge_cases.py" if edge else "_test_hot_replica.py"
    with without_inherited_rank_environment():
        run_multicore_case(str(Path(__file__).with_name(worker)), case, num_proc=ranks, timeout=timeout)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_final_push_backward(monkeypatch, tmp_path):
    """Verify aliasing and gradient parity after a retained BF16 backward."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_final_push_backward")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_bounded_push(monkeypatch, tmp_path):
    """Validate per-call receive limits before, during and after reverse-order backward."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_bounded_push", ranks=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_piecewise_expert_gradients(monkeypatch, tmp_path):
    """Check in-range and saturated gate/up branches with aligned projections and tail rows."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_piecewise_expert_gradients")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_indexed_piecewise_expert_gradients(monkeypatch, tmp_path):
    """Check direct EOI weights and preweighted indexed BF16 gradients."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_indexed_piecewise_expert_gradients")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_host_replica_training(monkeypatch, tmp_path):
    """Verify public host-planner quotas and gradient return."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_host_replica_training")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_compact_replica_backward(monkeypatch, tmp_path):
    """Run the compact HotReplica backward regression on eight A3 devices."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    _run(monkeypatch, tmp_path, "test_compact_replica_backward", ranks=8, timeout=120)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize(("dispatch_mode", "layout", "selective"), [
    ("push", "EIO", False), ("push", "EOI", False), ("pull", "EIO", False), ("pull", "EOI", False),
    ("push", "EOI", True), ("pull", "EIO", True),
])
def test_placement_checkpoint_and_close(monkeypatch, tmp_path, dispatch_mode, layout, selective):
    """Run the checkpoint and bank cleanup regression for one transport and weight layout."""
    monkeypatch.setenv("HOT_REPLICA_DISPATCH_MODE", dispatch_mode)
    monkeypatch.setenv("HOT_REPLICA_WEIGHT_LAYOUT", layout)
    monkeypatch.setenv("HOT_REPLICA_SELECTIVE", str(int(selective)))
    _run(monkeypatch, tmp_path, "test_placement_checkpoint_and_close")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_nonreentrant_checkpoint_replay(monkeypatch, tmp_path):
    """Exercise non-reentrant replanning and all-rank input rejection on two A3 devices."""
    _run(monkeypatch, tmp_path, "test_nonreentrant_checkpoint_replay")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_frozen_expert_input_gradients(monkeypatch, tmp_path):
    """Compare full and input-only BF16 backward on two A3 devices."""
    _run(monkeypatch, tmp_path, "test_frozen_expert_input_gradients", timeout=600)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_wide_placement_and_hard_receive_limit(monkeypatch, tmp_path):
    """Exercise both transports with the same explicit limits and a wide fused placement."""
    _run(monkeypatch, tmp_path, "test_wide_placement_and_hard_receive_limit", timeout=360)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_placement_diagnostics(monkeypatch, tmp_path):
    """Validate the EP dump protocol and real fused replica trace events."""
    _run(monkeypatch, tmp_path, "test_placement_diagnostics", timeout=360)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("ranks", [2, 4])
def test_placement_edge_cases(monkeypatch, tmp_path, ranks):
    """Exercise both layouts, probability positions, splits and graph lifetimes."""
    _run(monkeypatch, tmp_path / "edge-results", "test_placement_edge_cases", ranks=ranks, timeout=600, edge=True)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
@pytest.mark.parametrize("dispatch", ["push", "pull"])
@pytest.mark.parametrize("case,ranks", [("test_device_replica_training", 4), ("test_bf16_variable_repair", 4),
                                         ("test_device_replica_checkpoint", 2), ("test_bf16_moon_roles", 4),
                                         ("test_bf16_replica_replay", 2), ("test_bf16_interleaved_replay", 4)])
def test_bf16_device_placement(monkeypatch, tmp_path, dispatch, case, ranks):
    """Verify backward mappings on real devices, including the empty-source case."""
    monkeypatch.setenv("HOT_REPLICA_DISPATCH_MODE", dispatch)
    _run(monkeypatch, tmp_path, case, ranks=ranks)
    receipts = [json.loads((tmp_path / f"rank{rank}.json").read_text(encoding="utf-8")) for rank in range(ranks)]
    assert [row["rank"] for row in receipts] == list(range(ranks))
    assert all(row["dispatch"] == dispatch for row in receipts)
    assert len({row["arch"] for row in receipts}) == 1


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_joint_expert_banks(monkeypatch, tmp_path):
    """Compare two ordinary calls with one routed joint call on two A3 devices."""
    _run(monkeypatch, tmp_path, "test_joint_expert_banks")

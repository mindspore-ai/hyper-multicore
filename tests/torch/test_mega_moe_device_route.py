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
"""Launch isolated bounded-route device checks."""
import json
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark
from tests.common.multicore._case_launcher import run_multicore_case
from tests.common.multicore._test_env import prepare_multicore_test_environment

_WORKER = str(Path(__file__).with_name('_test_mega_moe_device_route.py'))


@pytest.fixture(autouse=True)
def _activate_megamoe_opp():
    """Pass the native OPP paths to workers before importing Torch there."""
    prepare_multicore_test_environment()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_shared_metadata_entries(monkeypatch, tmp_path):
    monkeypatch.setenv('HP_MEGA_MOE_EVIDENCE_DIR', str(tmp_path))
    run_multicore_case(_WORKER, 'test_shared_metadata_entries', num_proc=1, timeout=240)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_bounded_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("HP_MEGA_MOE_EVIDENCE_DIR", str(tmp_path))
    run_multicore_case(_WORKER, 'test_bounded_metadata', num_proc=1, timeout=180)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_bounded_training(monkeypatch, tmp_path):
    monkeypatch.setenv("HP_MEGA_MOE_LEVEL1_RESULT", str(tmp_path / "result.json"))
    run_multicore_case(_WORKER, 'test_bounded_training', num_proc=2, timeout=360)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
@pytest.mark.parametrize('kind', ['capacity', 'negative', 'tokens', 'weights', 'participation',
                                 'remote_source', 'remote_capacity'])
def test_bounded_rejection(monkeypatch, tmp_path, kind):
    result = tmp_path / 'rejection.json'
    monkeypatch.setenv('HMC_BOUNDED_REJECTION', kind)
    monkeypatch.setenv('HMC_REJECTION_RESULT', str(result))
    run_multicore_case(_WORKER, 'test_bounded_rejection', num_proc=1, timeout=120)
    assert json.loads(result.read_text())['rejected']


def _run_mxfp8(monkeypatch, tmp_path, worker, case, *, cards, timeout):
    """Launch on supported devices and require a result from each worker."""
    result = tmp_path / "mxfp8.json"
    monkeypatch.setenv("HP_MEGA_MOE_LEVEL1_RESULT", str(result))
    run_multicore_case(worker, case, num_proc=cards, timeout=timeout)
    unsupported = [result.with_suffix(f".unsupported-{rank}").is_file() for rank in range(cards)]
    if all(unsupported):
        pytest.skip(f"No supported device for {case}")
    assert not any(unsupported), "All ranks must use the same supported architecture"
    assert len(json.loads(result.read_text(encoding="utf-8"))["ranks"]) == cards


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_bounded_training(monkeypatch, tmp_path):
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_bounded_training', cards=2, timeout=600)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
@pytest.mark.parametrize("qps", [None, "2", "4"], ids=["default", "qp2", "qp4"])
def test_mxfp8_replica_training(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, qps: str | None) -> None:
    """Exercise real replicas with the ordinary MXFP8 worker as a reference."""
    monkeypatch.delenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", raising=False)
    monkeypatch.delenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", raising=False)
    if qps is not None:
        monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", qps)
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_replica_training', cards=8, timeout=600)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_bf16_replica_indexed(monkeypatch, tmp_path):
    """Compare indexed BF16 replay with saved inputs on Atlas A3 and Ascend950."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_bf16_replica_indexed', cards=4, timeout=600)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_replica_indexed(monkeypatch, tmp_path):
    """Compare physical transfers on equally sized Push and Pull plans."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_replica_indexed', cards=4, timeout=600)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
@pytest.mark.parametrize("worker_case", ["test_shared_replica_replay", "test_shared_replica_wave"])
def test_shared_replica_replay(monkeypatch, tmp_path, worker_case):
    """Exercise the stable replica interface and shared experts on four devices."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_UDMA_QP_NUM", "8")
    worker = str(Path(__file__).with_name("_test_replica_routing.py"))
    _run_mxfp8(monkeypatch, tmp_path, worker, worker_case, cards=4, timeout=600)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_repeated_metadata_launches():
    run_multicore_case(_WORKER, 'test_repeated_metadata_launches', num_proc=1, timeout=240)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_selective_recompute(monkeypatch, tmp_path):
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_selective_recompute', cards=2, timeout=900)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_selective_oracle(monkeypatch, tmp_path):
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    worker = str(Path(__file__).with_name('_test_mega_moe_mxfp8_bitwise.py'))
    _run_mxfp8(monkeypatch, tmp_path, worker, 'test_mxfp8_selective_oracle', cards=1, timeout=900)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_permutation_fusion(monkeypatch, tmp_path):
    """Compare exact indexed routes and ordinary permutation across unequal EP input lengths."""
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_permutation_fusion', cards=2, timeout=900)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards",
          essential_mark="unessential")
def test_mxfp8_fused_route_metadata(monkeypatch, tmp_path):
    """Compare fused and standalone Pull and Push routing on the 200B VLM expert geometry."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte_udma")
    _run_mxfp8(monkeypatch, tmp_path, _WORKER, 'test_mxfp8_fused_route_metadata', cards=8, timeout=600)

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
"""Evidence must support a standalone replay without masking a missing EP group."""
import json
from unittest.mock import Mock

import pytest

from tests.common.multicore import _mega_moe_utils as evidence


@pytest.mark.parametrize('explicit_world', (False, True))
def test_standalone_evidence_needs_no_process_group(tmp_path, monkeypatch, explicit_world):
    """Check standalone evidence needs no process group."""
    path = tmp_path / 'standalone/report.json'
    monkeypatch.setenv('HP_MEGA_MOE_LEVEL1_RESULT', str(path))
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.delenv('RANK', raising=False)
    if explicit_world:
        monkeypatch.setenv('WORLD_SIZE', '1')
        monkeypatch.setenv('RANK', '0')
    monkeypatch.setattr(evidence.dist, 'is_initialized', lambda: False)
    for name in ('get_world_size', 'get_rank', 'all_gather_object'):
        monkeypatch.setattr(evidence.dist, name, Mock(side_effect=AssertionError('unexpected collective')))
    monkeypatch.setattr(evidence, 'environment_identity', lambda: {'fixture': 'no-device-execution'})
    result = {'cases': [{'numerical_passed': True}]}
    evidence.write_evidence(result)
    assert json.loads(path.read_text()) == {'environment': {'fixture': 'no-device-execution'}, 'ranks': [result]}


def test_missing_multi_rank_group_does_not_emit_passing_evidence(tmp_path, monkeypatch):
    path = tmp_path / 'report.json'
    monkeypatch.setenv('HP_MEGA_MOE_LEVEL1_RESULT', str(path))
    monkeypatch.setenv('WORLD_SIZE', '2')
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setattr(evidence.dist, 'is_initialized', lambda: False)
    with pytest.raises(RuntimeError, match='initialized process group'):
        evidence.write_evidence({'passed': True})
    assert not path.exists()


@pytest.mark.parametrize('rank', (0, 1))
def test_distributed_evidence_still_gathers_every_rank(tmp_path, monkeypatch, rank):
    """Check distributed evidence still gathers every rank."""
    path = tmp_path / 'report.json'
    monkeypatch.setenv('HP_MEGA_MOE_LEVEL1_RESULT', str(path))
    monkeypatch.setattr(evidence.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(evidence.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(evidence.dist, 'get_rank', lambda: rank)
    reports = [{'rank': 0, 'passed': True}, {'rank': 1, 'passed': True}]
    def _gather(values, value):
        assert value == reports[rank]
        values[:] = reports
    monkeypatch.setattr(evidence.dist, 'all_gather_object', _gather)
    monkeypatch.setattr(evidence, 'environment_identity', lambda: {'fixture': 'no-device-execution'})
    evidence.write_evidence(reports[rank])
    assert path.exists() == (rank == 0)
    if rank == 0:
        assert json.loads(path.read_text())['ranks'] == reports

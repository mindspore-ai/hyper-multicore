# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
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
"""Host-only contract checks for the indexed engine's architecture and format boundary."""
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from hyper_multicore.modules.mega_moe import transport
from hyper_multicore.modules.mega_moe.backends import get_backend
from hyper_multicore.modules.mega_moe.capabilities import require_indexed_features
from hyper_multicore.modules.mega_moe.execution import InputReplay, input_replay
from hyper_multicore.modules.mega_moe.formats import operands
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec, staged_event_layout
from hyper_multicore import MegaMoeRecomputeOptions
from tests.common.native_sources import native_source


def _spec(arch, engine, precision):
    return MegaMoeSpec(
        320, 512, 128, 36, 8, None, 4096, 4, None, 0, 24 if arch == 2201 else 32,
        architecture=arch, precision=precision, transport_engine=engine,
        dispatch_mode="pull", apply_probs_before_fc2=True, fuse_token_permute=True,
        fuse_token_unpermute=True, device_replica_planner=True, indexed_home_experts=8,
        partial_weight_grad_dtype="float32", recompute=MegaMoeRecomputeOptions(permute=True),
    )


def test_format_and_transport_are_independent():
    """Changing the wire provider preserves the replay owner and the stage layout."""
    mapped = _spec(2201, "mte", "bf16")
    queued = _spec(3510, "udma", "bf16")
    scaled = _spec(3510, "udma", "mxfp8")
    assert require_indexed_features(mapped).mapped
    assert not require_indexed_features(queued).mapped
    assert require_indexed_features(scaled).scaled_dispatch
    assert get_backend("staged") is get_backend("staged")
    assert len({get_backend(kind) for kind in ("classic", "staged", "packed_replica")}) == 3
    assert {input_replay(spec) for spec in (mapped, queued, scaled)} == {InputReplay.EXPERT}
    assert staged_event_layout(mapped) == staged_event_layout(queued) == staged_event_layout(scaled)
    assert operands(mapped) is operands(queued)
    assert operands(queued).replay_port == 17 and operands(scaled).replay_port == 0
    assert not operands(queued).uses_scales and operands(scaled).uses_scales


@pytest.mark.parametrize("mode", ["push", "pull"])
def test_mapped_plans_have_no_queue_probe(mode):
    """A mapped plan never inspects UDMA state or manufactures a queue count."""
    spec = replace(_spec(2201, "mte", "bf16"), dispatch_mode=mode)
    with patch.object(transport.shmem, "debug_state", side_effect=AssertionError):
        bound = transport.bind_runtime_transport(spec, dual_qp=None, paired_put=None)
        assert not bound.udma_dual_qp and not transport.replica_striping(bound)
        assert transport.transport_schedule(bound) == "auto/MTE"
        with pytest.raises(ValueError, match="Dual-QP"):
            transport.bind_runtime_transport(spec, dual_qp=True, paired_put=False)


@pytest.mark.parametrize("arch,engine,precision", [
    (2201, "mte", "mxfp8"), (2201, "udma", "bf16"), (3510, "mte", "bf16"), (3510, "mte", "mxfp8"),
])
def test_illegal_indexed_combination(arch, engine, precision):
    """Fail at the boundary, before any graph or device resource is allocated."""
    with pytest.raises(ValueError, match="requires"):
        require_indexed_features(_spec(arch, engine, precision))


@pytest.mark.parametrize("field", ["forward_dispatch_dtype", "backward_dispatch_dtype", "input_replay_dtype"])
def test_mapped_rejects_packed_operands(field):
    with pytest.raises(ValueError, match="BF16 Dispatch"):
        require_indexed_features(replace(_spec(2201, "mte", "bf16"), **{field: "mxfp8"}))


def test_gradient_teams_keep_expert_order(tmp_path):
    """Every occurrence of a repeated destination must have one common four-lane writer."""
    contracts = Path("hyper_multicore/ops/common/mega_moe/contracts")
    header = native_source(contracts / "mx_replica_edges.h", tmp_path)
    native_source(contracts / "moe_inline.h", tmp_path)
    source = tmp_path / "mapped.cpp"
    source.write_text('''
#include <cassert>
#include "mx_replica_edges.h"
using namespace MulticoreMx;
void check(unsigned workers, unsigned capacity, unsigned expected) {
  constexpr unsigned experts[] = {1, 3, 1, 5, 2, 4, 0, 4, 3, 1, 2, 5, 0, 63, 63};
  MxGradientTargets targets;
  for (auto expert : experts) targets.Add(expert);
  unsigned owner[64] = {};
  unsigned ordinal = 0;
  for (auto expert : experts) {
    unsigned lanes = 0;
    for (unsigned worker = 0; worker < workers; ++worker) {
      auto team = capacity ? MappedGradientWorker(worker, workers) : MxGradientWorker(worker);
      if (team.lane >= kMxReplicaHelpers) continue;
      if (capacity) targets.AssignMapped(team, workers, capacity);
      else targets.Assign(team, workers);
      assert(team.count == expected);
      if (team.id >= team.count) continue;
      assert(worker != 1);
      if (capacity && team.id == 0 && team.lane == 0) assert(worker == 3);
      if (!MxGradientAssigned(team, expert, ordinal)) continue;
      if (!owner[expert]) owner[expert] = team.id + 1;
      assert(owner[expert] == team.id + 1);
      assert(!(lanes & (1U << team.lane)));
      lanes |= 1U << team.lane;
    }
    assert(lanes == 15);
    ++ordinal;
  }
}

int main() {
  check(48, 0, 4);
  check(48, 4, 4);
  check(48, kMappedGradientTeams, 6);
  for (unsigned workers = 8; workers <= 64; workers += 2) {
    check(workers, kMappedGradientTeams, workers < 48 ? workers / 8 : 6);
  }
}
''', encoding="utf-8")
    binary = tmp_path / "mapped"
    subprocess.run(["g++", "-std=c++17", "-I", str(header.parent), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_row_fallback_preserves_selected_graph_and_independent_restore():
    """An exact dense MX transfer can fall back only without a dependent protocol."""
    spec = replace(_spec(3510, "udma", "mxfp8"), device_replica_planner=False, indexed_home_experts=0)
    fallback = transport.without_indexed_rows(spec)
    assert fallback.graph_kind == "staged"
    assert not fallback.fuse_token_permute and not fallback.fuse_token_unpermute
    independent = replace(spec, fuse_token_permute=False)
    assert transport.without_indexed_rows(independent) is independent
    for variant in (replace(spec, precision="bf16"), replace(spec, reduction_cores=1),
                    replace(spec, route_mode="bounded_device"), replace(spec, device_replica_planner=True),
                    replace(spec, forward_dispatch_dtype="mxfp8"), replace(spec, fuse_route_metadata=True)):
        with pytest.raises(ValueError, match="requires indexed Dispatch"):
            transport.without_indexed_rows(variant)


def test_contiguous_staged_bf16_fails_before_native_probe():
    """A BF16 graph cannot be made executable by dropping its record operands."""
    resources = get_backend("staged").Resources
    owner = resources.__new__(resources)
    owner.spec = replace(_spec(2201, "mte", "bf16"), fuse_token_permute=False)
    with pytest.raises(ValueError, match="BF16 worker requires indexed Dispatch"):
        owner._initial_plan(None)  # pylint: disable=protected-access


@pytest.mark.parametrize("arch,engine", [(2201, "mte"), (3510, "udma")])
def test_staged_replica_requires_indexed_bf16(arch, engine):
    """Missing staged math support must fail even when the row provider is available."""
    backend = get_backend("staged")
    owner = backend.Resources.__new__(backend.Resources)
    owner.spec = _spec(arch, engine, "bf16")

    def _probe(name: str) -> None:
        if name == "indexed_bf16":
            raise RuntimeError("missing indexed BF16 math")

    with patch.object(backend, "_require_mxfp8_capability", side_effect=_probe):
        with pytest.raises(RuntimeError, match="missing indexed BF16 math"):
            owner._initial_plan(None)  # pylint: disable=protected-access

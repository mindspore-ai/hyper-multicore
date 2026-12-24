# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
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
    assert get_backend("bf16", indexed=True) is get_backend("mxfp8", indexed=True)
    assert get_backend("bf16") is not get_backend("bf16", indexed=True)
    assert {input_replay(spec) for spec in (mapped, queued, scaled)} == {InputReplay.EXPERT}
    assert staged_event_layout(mapped) == staged_event_layout(queued) == staged_event_layout(scaled)
    assert operands(mapped) is operands(queued)
    assert operands(queued).replay_port == 17 and operands(scaled).replay_port == 0
    assert operands(queued).element_bytes == 2 and operands(scaled).element_bytes == 1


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


def test_mapped_gradient_teams_keep_expert_order(tmp_path):
    """Every occurrence of a repeated destination must have one common four-lane writer."""
    contracts = Path("hyper_multicore/ops/common/mega_moe/contracts")
    header = native_source(contracts / "mx_replica_edges.h", tmp_path)
    native_source(contracts / "moe_inline.h", tmp_path)
    source = tmp_path / "mapped.cpp"
    source.write_text('''
#include <cassert>
#include "mx_replica_edges.h"
using namespace MulticoreMx;
int main() {
  constexpr unsigned experts[] = {1, 3, 1, 5, 2, 4, 0, 4, 3, 1, 2, 5, 0, 63, 63};
  MxGradientTargets targets;
  for (auto expert : experts) targets.Add(expert);
  unsigned owner[64] = {};
  unsigned ordinal = 0;
  for (auto expert : experts) {
    unsigned lanes = 0;
    for (unsigned worker = 0; worker < 48; ++worker) {
      auto team = MxGradientWorker(worker);
      if (team.lane >= kMxReplicaHelpers || team.id >= kMxMaxGradientTeams) continue;
      targets.Assign(team, 48);
      assert(team.count == 4);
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
''', encoding="utf-8")
    binary = tmp_path / "mapped"
    subprocess.run(["g++", "-std=c++17", "-I", str(header.parent), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

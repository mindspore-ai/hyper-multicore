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
"""CPU tests for single-bank indexed BF16 with piecewise SiTU and EOI weights."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore import (
    MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, SiTUGLUParameters,
)
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions, MoonEPPlanner
from hyper_multicore.modules.mega_moe.indexed import backend as indexed_backend
from hyper_multicore.modules.mega_moe.indexed.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.spec import bind_mega_moe_spec
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_EOI_WEIGHTS
from hyper_multicore.tasks.quantization_mxfp8 import (
    MX_ACTIVATION_SITU_GLU_PIECEWISE, MX_SWIGLU_GRAD_TASK, MX_SWIGLU_TASK, MxQuantDescriptor,
)


def test_quant_descriptor_piecewise_situ_preweighted() -> None:
    """Validate piecewise SiTU descriptors with and without pre-FC2 probability operands."""
    plain = MxQuantDescriptor(
        columns=1408, expert_index=0, worker_index=0, worker_count=1,
        task_type=MX_SWIGLU_TASK, dense_swiglu_grad=MX_ACTIVATION_SITU_GLU_PIECEWISE,
    )
    assert len(plain.serialize()) == 64

    weighted = MxQuantDescriptor(
        columns=2816, expert_index=0, worker_index=0, worker_count=1,
        task_type=MX_SWIGLU_GRAD_TASK, dense_swiglu_grad=MX_ACTIVATION_SITU_GLU_PIECEWISE,
        probability_position=33, origin_position=34, probability_stride=128,
    )
    assert len(weighted.serialize()) == 64

    with pytest.raises(ValueError, match="clamped|unclamped|clamp"):
        MxQuantDescriptor(
            columns=1408, expert_index=0, task_type=MX_SWIGLU_TASK,
            clamp_limit_bits=0x3F800000, dense_swiglu_grad=MX_ACTIVATION_SITU_GLU_PIECEWISE,
        )
    with pytest.raises(ValueError, match="distinct bounded"):
        MxQuantDescriptor(
            columns=1408, expert_index=0, task_type=MX_SWIGLU_TASK,
            dense_swiglu_grad=MX_ACTIVATION_SITU_GLU_PIECEWISE,
            probability_position=33, origin_position=33, probability_stride=128,
        )


@pytest.mark.parametrize("planner", [HotReplicaPlanner(replica_slots_per_rank=2), MoonEPPlanner()])
def test_single_bank_indexed_bf16_piecewise_eoi_runtime(
    monkeypatch: pytest.MonkeyPatch, planner: HotReplicaPlanner | MoonEPPlanner,
) -> None:
    """Build forward and backward runtimes for single-bank EOI piecewise SiTU under both planners."""
    monkeypatch.setenv("HYPER_MULTICORE_SHMEM_DATA_ENGINE", "mte")
    monkeypatch.setenv("NPU_ARCH", "2201")
    fake_backend = {"capabilities": {
        "indexed_bf16": True, "indexed_mte": True, "indexed_moonep": True,
        "piecewise_situ_fp32": True, "indexed_piecewise_situ": True,
        "before_fc2": True, "replica_shared": True,
        "replica_column_replay": True,
    }}
    with (
        patch("hyper_multicore.modules.mega_moe.spec.select_shmem_backend",
              return_value=("arch22", fake_backend)),
        patch("hyper_multicore.modules.mega_moe.spec.validate_native_compatibility",
              return_value={"manifest": {}}),
        patch("hyper_multicore.modules.mega_moe.spec.query_npu_arch", return_value=2201),
        patch("hyper_multicore.modules.mega_moe.spec.get_device_core_spec") as core_spec,
        patch("hyper_multicore.modules.mega_moe.spec._bind_ep_rank", return_value=0),
        patch("hyper_multicore.modules.mega_moe.module.dist.is_initialized", return_value=True),
        patch("hyper_multicore.modules.mega_moe.module.dist.get_world_size", return_value=4),
        patch("hyper_multicore.modules.mega_moe.module.dist.get_rank", return_value=0),
        patch("hyper_multicore.modules.mega_moe.module.shmem.root_members", return_value=(0, 1, 2, 3)),
        patch("hyper_multicore.modules.mega_moe.configuration._resolve_ep_size", return_value=4, create=True),
        patch("hyper_multicore.modules.mega_moe.module._resolve_ep_size", return_value=4),
    ):
        core_spec.return_value = type("Core", (), {"num_cube_cores": 24, "num_vector_cores": 48})()
        factor = None if isinstance(planner, MoonEPPlanner) else 1.25
        module = MegaMoeExperts(
            hidden_size=1024, intermediate_size=1408, num_experts=32, top_k=8,
            ep_group=None, activation=SiTUGLUParameters(beta=4.0, linear_beta=25.0, piecewise=True),
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, partial_weight_grad_dtype="float32", token_reduction="default",
            ),
            recompute_options=MegaMoeRecomputeOptions(permute=False, activation=True),
            tuning_options=MegaMoeTuningOptions(
                dispatch_mode="push", route_mode="bounded_device", indexed_bf16=True,
                fuse_route_metadata=True, device_route_token_bound=512,
                dispatch_split=512, combine_split=512, device_route_receive_factor=factor,
                expert_placement=planner, compact_transport=True,
            ),
        )
        raw = dict(module._resource_group.specification)  # pylint: disable=protected-access
        raw["expert_weight_layout"] = "EOI"
        fake_input = type("FakeTensor", (), {"device": torch.device("npu", 0), "dtype": torch.bfloat16})()
        fake_backend["capabilities"].pop("indexed_piecewise_situ")
        with pytest.raises(RuntimeError, match="preweighted indexed SiTU"):
            bind_mega_moe_spec(raw, fake_input)
        fake_backend["capabilities"]["indexed_piecewise_situ"] = True
        with pytest.raises(ValueError, match="whole-expert"):
            bind_mega_moe_spec({**raw, "compute_split": 128}, fake_input)
        spec = bind_mega_moe_spec(raw, fake_input)
        assert spec.compact_transport
        spec = replace(
            spec,
            ep_size=4,
            rank_id=0,
            num_experts=32 + 16 * raw["replica_slots_per_rank"],
            indexed_home_experts=8,
            receive_capacity=spec.max_receive_rows,
        )

        fwd = build_mxfp8_runtime(spec, forward=True, compact_transport=spec.compact_transport)
        bwd = build_mxfp8_runtime(spec, forward=False, compact_transport=spec.compact_transport)
        for runtime in (fwd, bwd):
            # Every GMM descriptor must carry MX_GMM_EOI_WEIGHTS
            gmm_bytes = runtime.gmm_descriptors
            assert len(gmm_bytes) % 128 == 0 and len(gmm_bytes) > 0
            for offset in range(0, len(gmm_bytes), 128):
                flags = int.from_bytes(gmm_bytes[offset + 16:offset + 20], "little")
                assert flags & MX_GMM_EOI_WEIGHTS
            # Activation descriptors must select MX_ACTIVATION_SITU_GLU_PIECEWISE
            quant_bytes = runtime.quant_descriptors
            assert len(quant_bytes) % 64 == 0 and len(quant_bytes) > 0
            variants = {
                int.from_bytes(quant_bytes[offset + 44:offset + 48], "little")
                for offset in range(0, len(quant_bytes), 64)
            }
            assert MX_ACTIVATION_SITU_GLU_PIECEWISE in variants

        w1 = torch.empty((8, 2816, 1024), dtype=torch.bfloat16)
        w2 = torch.empty((8, 1024, 1408), dtype=torch.bfloat16)
        bound = indexed_backend.prepare_weights(
            module, (w1, w2), torch.empty((4, 1024), dtype=torch.bfloat16), layout="EOI")
        assert not bound.bindings[0].joint and bound.bindings[0].logical_shape == (8, 2816, 1024)
        assert not bound.bindings[1].joint and bound.bindings[1].logical_shape == (8, 1024, 1408)


@pytest.mark.parametrize("dispatch,indexed,replay,value,error", [
    ("push", False, False, True, ValueError),
    ("pull", True, False, True, ValueError),
    ("push", True, True, True, ValueError),
    ("push", True, False, 1, TypeError),
])
def test_compact_transport_rejects_incompatible_requests(dispatch, indexed, replay, value, error):
    """An explicit compact request cannot silently choose a different scheduler."""
    tuning = MegaMoeTuningOptions(dispatch_mode=dispatch, indexed_bf16=indexed, compact_transport=value)
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
    with pytest.raises(error, match="compact_transport"):
        MegaMoeExperts(hidden_size=512, intermediate_size=256, num_experts=8, top_k=2, tuning_options=tuning,
                       numerics_options=numerics, recompute_options=MegaMoeRecomputeOptions(permute=replay))

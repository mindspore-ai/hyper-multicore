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
"""Hardware checks for the public MXFP8 replica API with fused shared experts."""

import os
from contextlib import closing
from dataclasses import replace

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import

from hyper_multicore import (
    HotReplicaPlanner, MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, MegaMoeRoutingOptions,
    MoonEPPlanner,
)
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from tests.common.multicore._mega_moe_utils import (
    mxfp8_test_device_supported, start_shmem_lifetime, write_evidence,
)
from tests.torch._test_mega_moe_device_route import _balanced_ids, _compare_replay_gradients, _reject_route_readback
from tests.torch._test_mega_moe_mxfp8_bitwise import _outputs_and_grads, _weight_root


def _fixtures(device, rank, peers, local):
    """Produce balanced, borrowed, empty and uneven cases with one shared weight layout."""
    balanced = _balanced_ids(256, local, peers, peers * local, rank)
    hot = ((torch.arange(259 - rank)[:, None] + torch.arange(local)) % local + (peers - 1) * local).int()
    for ids in (balanced, hot, balanced[:0], balanced[:129 - rank]):
        hidden = torch.randn(len(ids), 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        probs = torch.randn(len(ids), local, device=device).softmax(-1).requires_grad_()
        counts = torch.bincount(ids.flatten(), minlength=local * peers).to(device)
        yield hidden, ids.to(device), probs, torch.randn_like(hidden) * .02, counts


def _check_replay(options, route, fixtures, weights, *, wave):
    """Require identical routed and shared results under matching wire precisions."""
    with closing(MegaMoeExperts(**options, routing_options=route)) as reference:
        saved = [_outputs_and_grads(reference, *batch, *weights) for batch in fixtures]
    if wave:
        scheduler = MegaMoeSchedulerOptions(policy="token_wave")
        options = dict(options, tuning_options=MegaMoeTuningOptions(scheduler=scheduler, compute_split=256))
    for mode in ("activation", "full"):
        replay = mode == "full"
        recompute = MegaMoeRecomputeOptions(activation=True, permute=replay, shared=mode)
        test = replace(route, dispatch_mode="push" if wave and not replay else "pull",
                       input_replay_dtype=route.forward_dispatch_dtype if replay else None)
        with closing(MegaMoeExperts(**options, routing_options=test, recompute_options=recompute)) as layer:
            _outputs_and_grads(layer, *fixtures[0], *weights)
            spec = layer._resource_group.resources.spec  # pylint: disable=protected-access
            assert spec.fuse_token_permute and spec.fuse_token_unpermute and spec.device_replica_planner
            assert spec.fuse_route_metadata is not wave
            assert (spec.compute_split == 256) == wave
            assert spec.forward_dispatch_dtype == route.forward_dispatch_dtype
            assert spec.backward_dispatch_dtype == route.backward_dispatch_dtype
            for batch, want in zip(fixtures, saved, strict=True):
                with _reject_route_readback():
                    found = _outputs_and_grads(layer, *batch, *weights)
                _compare_replay_gradients(found, want, bitwise=True)


def _shared_replica_replay(*, wave):
    """Compare receipt, activation and full replay through both public planners."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if not mxfp8_test_device_supported():
        return
    dist.init_process_group("hccl")
    start_shmem_lifetime()
    rank, peers = dist.get_rank(), dist.get_world_size()
    device = torch.device("npu", torch.npu.current_device())
    torch.manual_seed(45481 + rank)

    def weight(*shape: int) -> torch.nn.Parameter:
        """Quantize a shared expert weight with an FP32 root."""
        return _weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02, torch.float32)

    shared = weight(256, 512), weight(512, 128)
    cases = []
    for planner, local in ((HotReplicaPlanner(), 6), (MoonEPPlanner(), 8), (MoonEPPlanner(), 6)):
        if wave and local == 8:
            continue
        options = {
            "hidden_size": 512, "intermediate_size": 128, "shared_intermediate_size": 128,
            "num_experts": local * peers, "top_k": local, "precision": "mxfp8", "ep_group": dist.group.WORLD,
            "numerics_options": MegaMoeNumericsOptions(
                apply_probs_before_fc2=True, partial_weight_grad_dtype="float32", token_reduction="default"),
        }
        routed = weight(local, 512, 256), weight(local, 128, 512)
        batches = list(_fixtures(device, rank, peers, local))
        for x, dy in (("mxfp8", "bf16"), ("bf16", "mxfp8"), ("bf16", "bf16"), ("mxfp8", "mxfp8")):
            route = MegaMoeRoutingOptions(planner=planner, token_bound=320, dispatch_mode="push",
                                          forward_dispatch_dtype=x, backward_dispatch_dtype=dy)
            print("Replicated and shared", type(planner).__name__, x, dy, flush=True)
            _check_replay(options, route, batches, (routed, shared), wave=wave)
            cases.append((type(planner).__name__, local, x, dy))
    write_evidence({"shared_replica_replay": cases, "wave": wave})
    dist.destroy_process_group()


def test_shared_replica_replay():
    """Check shared replay against the saved whole-expert path."""
    _shared_replica_replay(wave=False)


def test_shared_replica_wave():
    """Cross-check Wave column retention and replay against the same whole-expert reference."""
    _shared_replica_replay(wave=True)

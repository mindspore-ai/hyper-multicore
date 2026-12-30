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
"""Small actual-device tests that force placement only to exercise edge geometries."""

from functools import partial
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from hyper_multicore import HotReplicaPlanner, MegaMoeNumericsOptions, SwiGLUParameters
from hyper_multicore.modules.mega_moe.hot_replica.bf16.pipeline import _band_layout, projection_shapes
from tests.torch._test_hot_replica import _capture_placements, _compare, _ep, _expert


def relative(got: torch.Tensor, expected: torch.Tensor) -> float:
    """Measure one entire tensor relative to the reference norm."""
    a, b = got.detach().float(), expected.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))



def _call_experts(op, ids, hidden, probs, weight1, weight2):
    """Execute one fixed owner parameter set and its selected route."""
    return op(hidden, ids, probs, expert_weights=(weight1, weight2))

def _execute_graph(call, leaves, local_dy, mode):
    """Cover inference-first reuse and backward submission on a different stream."""
    if mode == "inference_first":
        with torch.inference_mode():
            initial = call(*leaves)
        assert torch.isfinite(initial).all()
    output = call(*leaves)
    if mode == "cross_stream":
        main, stream = torch.npu.current_stream(), torch.npu.Stream()
        stream.wait_stream(main)
        with torch.npu.stream(stream):
            output.backward(local_dy)
        main.wait_stream(stream)
    else:
        output.backward(local_dy)
    return [output, *(leaf.grad for leaf in leaves)]


def _check_joint_result(op, placements, observed, reference, config):
    """Require real transfers and compare all differentiable tensor outputs."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    assert owner.statistics["placements"] > 0 and owner.pool is not None
    transfers = owner.pool.statistics
    assert transfers.get("fused_gradient_returns", 0) > 0
    if config[-1] == "multiple_guests":
        placement = placements[-1]
        assert max(sum(expert >= 0 for expert in row) for row in placement.copies.tolist()) >= 2
        spec = owner.parent.spec
        bands = [_band_layout(shape)[1]
                 for shape in projection_shapes(spec.hidden_size, spec.intermediate_size, spec.expert_weight_layout)]
        assert min(bands) > 1
    errors = [relative(a, b) for a, b in zip(observed, reference)]
    assert all(error < 0.025 for error in errors), (config, errors)
    return {"config": config, "relative_errors": errors}


def _check_shared_bank(device):
    """Share a bank across two independent executors that still hold backward graphs."""
    h, i, tokens, home = 256, 128, 128, 2
    ids = torch.tensor([0, 1], device=device, dtype=torch.int32).expand(tokens, -1).contiguous()
    probs = torch.rand(tokens, 2, dtype=torch.float32, device=device).softmax(-1)
    hidden = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
    w13 = torch.randn(home, h, 2 * i, dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn(home, i, h, dtype=torch.bfloat16, device=device) * 0.02
    dy = torch.randn_like(hidden) * 0.1
    main = torch.npu.current_stream()
    other = torch.npu.Stream(device=device)

    def _run(policy):
        numerics = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")
        experts = [_expert(h, i, home, 2, HotReplicaPlanner(), replica_bank=policy, numerics=numerics)
                   for _ in range(2)]
        layers = [
            tuple(v.detach().requires_grad_() for v in (hidden, probs, w13, w2)),
            tuple(v.detach().requires_grad_() for v in (
                hidden * 0.5, probs, w13.transpose(1, 2).contiguous() * 0.7,
                w2.transpose(1, 2).contiguous() * 1.4,
            )),
        ]
        first = _call_experts(experts[0], ids, *layers[0])
        other.wait_stream(main)
        with torch.npu.stream(other):
            second = _call_experts(experts[1], ids, *layers[1])
            second.backward(dy)
        main.wait_stream(other)
        first.backward(dy, retain_graph=True)
        retained = tuple(leaf.grad.detach().clone() for leaf in layers[0])
        for leaf in layers[0]:
            leaf.grad = None
        first.backward(dy)
        assert all(torch.equal(leaf.grad, saved) for leaf, saved in zip(layers[0], retained))

        observed = tuple((output.detach(), *(leaf.grad for leaf in layer))
                         for output, layer in zip((first, second), layers))
        pools = [expert._resource_group.resources.placement.pool for expert in experts]  # pylint: disable=protected-access
        assert all(pool is not None for pool in pools)
        assert (pools[0] is pools[1]) == (policy == "shared")
        unique = {id(pool): pool for pool in pools}
        del first, second
        gc.collect()
        experts[0].close()
        assert not pools[1].closed
        experts[1].close()
        assert all(pool.closed for pool in unique.values())
        return observed, {"pools": len(unique), "bank_bytes": sum(pool.allocation_bytes for pool in unique.values())}

    dedicated, dedicated_report = _run("dedicated")
    shared, shared_report = _run("shared")
    for actual, reference in zip(shared, dedicated, strict=True):
        _compare(actual, reference)
    assert shared_report["bank_bytes"] < dedicated_report["bank_bytes"]
    return {"shared": shared_report, "dedicated": dedicated_report, "bitwise": True}


def _configurations(ranks):
    """Allow one graph-lifecycle case to be rerun without changing its checks."""
    if ranks == 4:
        return [("EIO", True, "float32", 128, "multiple_guests")]
    configs = [
        ("EIO", False, "native", 128, "ordinary"),
        ("EOI", True, "native", 512, "ordinary"),
        ("EOI", False, "float32", 128, "ordinary"),
        ("EIO", True, "float32", 512, "ordinary"),
        *[("EIO", True, "float32", 128, mode) for mode in ("cross_stream", "inference_first", "empty_source")],
    ]
    mode = os.environ.get("EDGE_MODE")
    return [c for c in configs if c[4] == mode] if mode else configs


def _edge_leaves(values, layout, mode, rank):
    """Prepare leaf layout and the optional empty source edge case."""
    leaves = [v.detach().clone().requires_grad_() for v in values]
    if layout == "EOI":
        leaves[2:] = [v.transpose(1, 2).contiguous().detach().requires_grad_() for v in leaves[2:]]
    elif mode == "inference_first":
        leaves[2:] = [v.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_()
                      for v in leaves[2:]]
        assert all(not value.is_contiguous() for value in leaves[2:])
    if mode == "empty_source" and rank == 0:
        leaves[:2] = [v[:0].detach().requires_grad_() for v in leaves[:2]]
    return leaves


def test_placement_edge_cases() -> None:
    """Run every requested geometry and graph lifecycle on the assigned NPU ranks."""
    records = []
    with _ep() as (rank, device):
        torch.manual_seed(91 + rank)
        ranks = dist.get_world_size()
        tokens, h, i, local_experts, k = (257, 2048, 1024, 6, 2) if ranks == 4 else (257, 256, 128, 4, 2)
        values = (
            torch.randn(tokens, h, device=device, dtype=torch.bfloat16) * 0.2,
            torch.rand(tokens, k, device=device).softmax(-1),
            torch.randn(local_experts, h, 2 * i, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(local_experts, i, h, device=device, dtype=torch.bfloat16) * 0.02,
        )
        ids = torch.arange(k, device=device, dtype=torch.int32).expand(tokens, k).contiguous()
        if ranks == 4:
            ids = torch.arange(tokens*k, device=device, dtype=torch.int32).view(tokens, k) % local_experts
        dy = torch.randn_like(values[0]) * 0.1
        configs = _configurations(ranks)
        for number, config in enumerate(configs):
            layout, before, dw, split, mode = config
            reference = None
            for planner in (None, HotReplicaPlanner()):
                op = _expert(
                    h, i, local_experts, k, planner, dispatch_split=split, combine_split=split,
                    activation=SwiGLUParameters(clamp_limit=0.15, clamp_after_silu=number % 2 == 0),
                    numerics=MegaMoeNumericsOptions(apply_probs_before_fc2=before, partial_weight_grad_dtype=dw),
                )
                leaves = _edge_leaves(values, layout, mode, rank)
                rows = leaves[0].shape[0]
                with _capture_placements() as placements:
                    observed = _execute_graph(partial(_call_experts, op, ids[:rows]), leaves, dy[:rows], mode)
                if planner is not None:
                    records.append(_check_joint_result(op, placements, observed, reference, config))
                else:
                    reference = [a.detach().clone() for a in observed]
                del observed, leaves
                gc.collect()
                op.close()
                del op
            if rank == 0:
                print("EDGE_PASS", number, config, flush=True)
        output_dir = Path(os.environ["EDGE_OUT"])
        output_dir.mkdir(exist_ok=True, parents=True)
        if ranks == 2:
            shared_bank = _check_shared_bank(device)
            (output_dir / f"shared-banks-rank{rank}.json").write_text(json.dumps(shared_bank))
        (output_dir / f"rank{rank}.json").write_text(json.dumps(records))


if __name__ == "__main__":
    test_placement_edge_cases()

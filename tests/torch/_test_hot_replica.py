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
"""Ascend 910_93 HotReplica placement and checkpoint regression."""
from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext
from datetime import timedelta
from itertools import product
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.diagnostics import dumper, profiler
from hyper_multicore.experimental import (
    JointMegaMoeExperts,
    BasePlanner, ExpertPlacement, HotReplicaPlanner, MegaMoeSchedulerOptions, MegaMoeTuningOptions, PlacementRequest,
)
from hyper_multicore.modules.mega_moe.backends.bf16 import autograd
from hyper_multicore.modules.mega_moe.hot_replica.bf16.native import load_native_extension
from hyper_multicore.modules.mega_moe.hot_replica.checkpoint import ReplayCheckpoint, wrap_checkpoint
from hyper_multicore.modules.mega_moe.hot_replica.planner.plan import ExpertReplicaConfig
from hyper_multicore.modules.mega_moe.hot_replica.planner.hot_replica import as_placement
from hyper_multicore.modules.mega_moe.hot_replica.planner.receive import select_replica_plan
from tests.common.multicore._mega_moe_utils import capture_bf16_weight_grads


class SkewPlanner(BasePlanner):
    """Replicate when peak load reaches 125% of average load."""

    def plan(self, request: PlacementRequest) -> ExpertPlacement | None:
        """Choose a deterministic skew plan for the test routes."""
        counts = request.counts_by_source
        ranks, experts = len(counts), len(counts[0])
        if request.total_rows == 0 or 4 * ranks * request.maximum_received < 5 * request.total_rows:
            return None
        target = (request.total_rows + ranks - 1) // ranks
        plan = select_replica_plan(counts, ExpertReplicaConfig(experts, ranks, experts // ranks),
                                   soft_target=target)
        self.last_placement = None if plan is None else as_placement(plan)
        return self.last_placement


@contextmanager
def _ep():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        yield rank, torch.device("npu", rank)
    finally:
        dist.destroy_process_group()


def _expert(hidden, intermediate, home, top_k, planner=None, *, group=None, numerics=None, activation=None, **tuning):
    group = dist.group.WORLD if group is None else group
    return MegaMoeExperts(
        hidden_size=hidden, intermediate_size=intermediate, num_experts=home * dist.get_world_size(group),
        top_k=top_k, ep_group=group, activation=activation, numerics_options=numerics,
        tuning_options=MegaMoeTuningOptions(expert_placement=planner, **tuning),
    )


def _train(op, ids, inputs, upstream, *, counts=None):
    hidden, probs, *weights = inputs
    output = op(hidden, ids, probs, expert_weights=tuple(weights), tokens_per_expert=counts)
    return (output, *torch.autograd.grad(output, inputs, upstream))


def _compare(observed, reference, *, rtol=0, atol=0):
    for actual, expected in zip(observed, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _receipt(rank, **fields):
    if result_dir := os.environ.get("HOT_REPLICA_TEST_RESULTS"):
        (Path(result_dir) / f"rank{rank}.json").write_text(json.dumps({"rank": rank, **fields}))


def _check_guest_weight_waits(events, projection, gmm, home):
    waits = events["forward", f"ReplicaW{projection}WeightWait"]
    assert waits
    tasks = defaultdict(list)
    for task in events["forward", gmm]:
        tasks[task["block_id"], task["owner_id"]].append(task)
    for wait in waits:
        assert wait["rank"] == 0
        assert wait["owner_id"] == home + wait["stage_task_index"]
        assert any(task["start_cycle"] <= wait["start_cycle"] <= wait["end_cycle"] <= task["end_cycle"]
                   for task in tasks[wait["block_id"], wait["owner_id"]])


def _check_replica_trace(trace, rank, copies_by_rank, home):
    """Check the trace's stage coverage and physical owner identifiers."""
    metadata = trace["megaKernelCycleTrace"]
    assert metadata["invocationCount"] == 2 and metadata["droppedRecordCount"] == 0
    events = defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] == "X":
            args = event["args"]
            events[args["direction"], event["name"]].append(args)
    width = home + len(copies_by_rank[rank])
    physical_owners = {rank * width + expert % home for expert in copies_by_rank[0] if expert >= 0}
    for projection, gmm in (("13", "GMM1"), ("2", "GMM2")):
        if rank == 0:
            _check_guest_weight_waits(events, projection, gmm, home)
            assert events["backward", f"ReplicaDW{projection}GuestAckWait"]
        else:
            waiting = events["backward", f"ReplicaDW{projection}LongestBandReadyWait"]
            assert waiting and all(args["rank"] == rank and args["owner_id"] in physical_owners for args in waiting)
            assert events["backward", f"ReplicaDW{projection}AckPublish"]


def _check_replica_dump(op, inputs, ids, upstream, result_dir, rank, reference):
    """Reject active forward dumps, skip late captures, and retain ordinary capture."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    forward = dumper.DumpConfig(result_dir / "forward", ranks=0, directions="forward", roles="final_output")
    with (dumper.dump(forward) if rank == 0 else nullcontext()):
        with pytest.raises(RuntimeError, match="Tensor Dump mode differs across EP ranks"):
            _train(op, ids, inputs, upstream)
    with dumper.dump(forward) as capture:
        with pytest.raises(RuntimeError, match="Active HotReplica does not support Tensor Dump"):
            _train(op, ids, inputs, upstream)
    assert not capture.last_manifest_paths
    assert owner.statistics["placements"] == 1

    backward = dumper.DumpConfig(result_dir / "backward", directions="backward")
    for selected in (True, rank == 0):
        output = op(inputs[0], ids, inputs[1], expert_weights=inputs[2:])
        with (dumper.dump(backward) if selected else nullcontext()) as capture:
            gradients = torch.autograd.grad(output, inputs, upstream)
        if capture is not None:
            assert not capture.last_manifest_paths
        _compare((output, *gradients), reference)

    balanced = dumper.DumpConfig(result_dir / "balanced", ranks=0, roles="final_output")
    placements = owner.statistics["placements"]
    home_ids = ids - ids.shape[1] if rank == 0 else ids
    with dumper.dump(balanced) as capture:
        _train(op, home_ids, inputs, upstream)
    assert len(capture.last_manifest_paths) == (1 if rank == 0 else 0)
    if rank == 0:
        manifest = json.loads(capture.last_manifest_paths[0].read_text())
        assert {call["direction"] for call in manifest["invocations"]} == {"forward", "backward"}
    assert owner.statistics["placements"] == placements


def test_placement_diagnostics():
    """Check group dump agreement, ordinary capture, and both projections of the fused trace."""
    result_dir = Path(os.environ["HOT_REPLICA_TEST_RESULTS"])
    tokens, hidden, intermediate, home = 256, 512, 256, 2
    with _ep() as (rank, device):
        torch.manual_seed(519 + rank)
        ids = torch.arange(home, 2 * home, dtype=torch.int32, device=device).expand(tokens, -1).contiguous()
        probs = torch.full((tokens, home), .5, dtype=torch.float32, device=device, requires_grad=True)
        x, w13, w2 = ((torch.randn(shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_()
                      for shape in ((tokens, hidden), (home, hidden, 2 * intermediate), (home, intermediate, hidden)))
        inputs, upstream = (x, probs, w13, w2), torch.randn_like(x)
        numerics = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32")
        for mode in ("push", "pull"):
            planner = SkewPlanner()
            with closing(_expert(hidden, intermediate, home, home, planner, numerics=numerics,
                                 dispatch_mode=mode)) as op:
                reference = _train(op, ids, inputs, upstream)
                _check_replica_dump(op, inputs, ids, upstream, result_dir / f"{mode}-dump", rank, reference)
                with profiler.profile() as capture:
                    observed = _train(op, ids, inputs, upstream)
                _compare(observed, reference)
                trace = capture.export_chrome_trace(result_dir / f"{mode}-rank{rank}-trace.json")
                _check_replica_trace(trace, rank, planner.last_placement.copies_by_rank, home)
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["placements"] == owner.statistics["fp32_band_bindings"] == 4
        _receipt(rank)


def _check_checkpoint_placement(op, dispatch_mode, layout):
    """Check the active protocol and keep the bank for the close assertion."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    assert owner.statistics["route_replays"] == owner.statistics["skipped_recomputes"] == 1
    assert owner.pool is not None, "The hot route must admit a replica"
    assert owner.pool.statistics["fused_gradient_returns"] == 1
    spec = owner.parent.spec
    assert (spec.dispatch_mode, spec.transport_engine, spec.expert_weight_layout) == (dispatch_mode, "mte", layout)
    assert spec.compact_pull == (dispatch_mode == "pull")
    return owner.pool


def test_placement_checkpoint_and_close():
    """Verify default-cost placement, checkpoint gradients and resource cleanup."""
    dispatch_mode = os.environ.get("HOT_REPLICA_DISPATCH_MODE", "push")
    layout = os.environ.get("HOT_REPLICA_WEIGHT_LAYOUT", "EIO")
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)
        # This large hot route crosses the default cost gate without overriding policy.
        tokens, hidden, intermediate = 12288, 5120, 1792
        def sample(*dims: int) -> torch.Tensor:
            """Create deterministic BF16 samples on the local NPU."""
            return torch.randn(*dims, dtype=torch.bfloat16, device=device) * 0.02
        x = sample(tokens, hidden)
        probs = torch.rand(tokens, 2, device=device).softmax(-1)
        weights = (sample(4, hidden, 2 * intermediate), sample(4, intermediate, hidden))
        if layout == "EOI":
            weights = tuple(weight.transpose(1, 2).contiguous() for weight in weights)
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        upstream = sample(tokens, hidden)
        leaves = tuple(v.requires_grad_() for v in (x, probs, *weights))
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
        with closing(_expert(hidden, intermediate, 4, 2, numerics=numerics)) as ordinary:
            reference = tuple(t.detach().cpu() for t in _train(ordinary, ids, leaves, upstream))
        with closing(_expert(hidden, intermediate, 4, 2, HotReplicaPlanner(),
                             numerics=numerics, dispatch_mode=dispatch_mode)) as op:
            def _run(h, p, w13, w2):
                return op(h, ids, p, expert_weights=(w13, w2))

            wrapped = wrap_checkpoint(_run, lambda: 1, prepare_replay=True)
            out = checkpoint(wrapped, *leaves, use_reentrant=True)
            out.backward(upstream)
            observed = tuple(t.detach().cpu() for t in (out, *(value.grad for value in leaves)))
            _compare(observed, reference, rtol=.02, atol=.002)
            pool = _check_checkpoint_placement(op, dispatch_mode, layout)
            del out
        assert pool.closed
        _receipt(rank, dispatch_mode=dispatch_mode, layout=layout, route_replays=1, skipped_recomputes=1)


def test_nonreentrant_checkpoint_replay():
    """Compare non-reentrant replay with and without a supplied logical histogram."""
    with _ep() as (rank, device):
        torch.manual_seed(817 + rank)
        tokens, hidden, intermediate = 1024, 512, 256
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * .02
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        counts = torch.tensor([tokens, tokens] + [0] * 6, dtype=torch.int32, device=device)
        probs = torch.rand(tokens, 2, device=device).softmax(-1)
        weights = tuple(torch.randn(shape, dtype=torch.bfloat16, device=device) * .02
                        for shape in ((4, hidden, 2 * intermediate), (4, intermediate, hidden)))
        upstream = torch.randn_like(x)
        reference = None
        for supplied in (None, counts):
            with closing(_expert(hidden, intermediate, 4, 2, SkewPlanner())) as op:
                def _run(h, p, w1, w2, *, expert=op, histogram=supplied):
                    return expert(h, ids, p, expert_weights=(w1, w2), tokens_per_expert=histogram)

                leaves = tuple(t.detach().requires_grad_() for t in (x, probs, *weights))
                tape = ReplayCheckpoint(lambda: 1)
                out = checkpoint(_run, *leaves, use_reentrant=False, context_fn=tape.contexts)
                observed = tuple(t.detach().cpu() for t in (out, *torch.autograd.grad(out, leaves, upstream)))
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["route_replays"] == 1 and owner.statistics["skipped_recomputes"] == 0
                assert owner.statistics["placements"] >= 1 and owner.pool is not None
                del out
                if supplied is None:
                    reference = observed
                else:
                    _compare(observed, reference)
                    _check_checkpoint_count_rejections(op, (x, probs, *weights), ids, counts, rank)
        _receipt(rank, route_replays=2)


def test_frozen_expert_input_gradients():
    """Compare the live BF16 graph, including router and upstream attention gradients."""
    with _ep() as (rank, device):
        _compare_frozen_gradients(rank, device)


def _check_frozen_graph(observed, reference, full, frozen, candidate_trace):
    """Prove the zero-dW path and compare its gradients with the full graph."""
    _compare(observed, reference)
    assert full["weight_gradients"] and full["allocated_dw_bytes"] > 0
    assert full["tasks"]["w1_grad"] and full["tasks"]["w2_grad"]
    assert not frozen["weight_gradients"] and frozen["allocated_dw_bytes"] == 0
    assert "w1_grad" not in frozen["tasks"] and "w2_grad" not in frozen["tasks"]
    assert not any(name in ("W1Grad", "W2Grad") or name.startswith("ReplicaDW")
                   for name in candidate_trace)


def _compare_frozen_gradients(rank, device):
    """Use identical attention inputs for the full and input-only graphs."""
    output_dir = Path(os.environ["HOT_REPLICA_TEST_RESULTS"])
    torch.manual_seed(831 + rank)
    length, heads, width, intermediate, home = 256, 8, 64, 256, 2
    hidden = heads * width
    attention = tuple(
        torch.randn(1, heads, length, width, dtype=torch.bfloat16, device=device) * .2
        for _ in range(3)
    )
    weights = tuple(torch.randn(shape, dtype=torch.bfloat16, device=device) * .02
                    for shape in ((home, hidden, 2 * intermediate), (home, intermediate, hidden)))
    probability = torch.rand(length, 2, device=device).softmax(-1)
    upstream = torch.randn(length, hidden, dtype=torch.bfloat16, device=device)
    real_launch = autograd._launch_backward_kernel  # pylint: disable=protected-access

    def _case(replica, empty, before_fc2):
        tokens = 0 if empty and rank == 0 else length
        ids = torch.arange(2, dtype=torch.int32, device=device).expand(tokens, 2).contiguous()
        planner = SkewPlanner() if replica else None
        op = MegaMoeExperts(
            hidden_size=hidden, intermediate_size=intermediate, num_experts=2 * home, top_k=2,
            ep_group=dist.group.WORLD, tuning_options=MegaMoeTuningOptions(expert_placement=planner),
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2),
        )

        def _run(enabled, mixed=False):
            q, k, v = (value.detach().requires_grad_() for value in attention)
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)  # pylint: disable=not-callable
            x = x.transpose(1, 2).reshape(length, hidden)[:tokens]
            prob = probability[:tokens].detach().requires_grad_()
            w1 = weights[0].detach().requires_grad_(mixed or not enabled)
            w2 = weights[1].detach().requires_grad_(not enabled)
            launches = []

            def _recorded(plan, saved, source, execution, **options):
                stages = {node.name: node.task_num for node in plan.backward_graph.topological_sort()}
                partials = execution.intermediates
                launches.append({"weight_gradients": plan.weight_gradients, "tasks": stages,
                                     "allocated_dw_bytes": sum(
                                         t.nbytes for t in (partials.grad_weight1, partials.grad_weight2)
                                         if t is not None)})
                return real_launch(plan, saved, source, execution, **options)

            def _experts(rows, scores, gate, down):
                return op(rows, ids, scores, expert_weights=(gate, down))

            tape = ReplayCheckpoint(lambda: 1)
            leaves = (x, prob, q, k, v)
            label = f"rank{rank}-{replica}-{empty}-{before_fc2}-{enabled}-{mixed}"
            dist.barrier()
            print(f"Start {label}", flush=True)
            with (patch.object(autograd, "_launch_backward_kernel", side_effect=_recorded),
                  profiler.profile() as capture):
                out = checkpoint(_experts, x, prob, w1, w2, use_reentrant=False, context_fn=tape.contexts)
                grads = torch.autograd.grad(out, (*leaves, w1) if mixed else leaves, upstream[:tokens])
            print(f"Complete {label}", flush=True)
            dist.barrier()
            trace = capture.export_chrome_trace(output_dir / f"{label}.json")
            events = trace["traceEvents"]
            backward = [event["name"] for event in events
                        if event.get("args", {}).get("direction") == "backward"]
            assert len(launches) == 1
            return tuple(t.detach() for t in (out, *grads)), launches[0], backward

        try:
            reference, full, baseline_trace = _run(False)
            observed, frozen, candidate_trace = _run(True)
            _check_frozen_graph(observed, reference, full, frozen, candidate_trace)
            if replica:
                owner = op._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["route_replays"] == 2
                assert owner.pool is not None and planner.last_placement is not None
                assert any(expert >= 0 for row in planner.last_placement.copies_by_rank for expert in row)
            if not replica and not empty:
                _, mixed_plan, _ = _run(True, mixed=True)
                assert mixed_plan["weight_gradients"] and mixed_plan["allocated_dw_bytes"] > 0
            return {"replica": replica, "source_rows": tokens, "probabilities_before_fc2": before_fc2,
                    "full": full, "frozen": frozen, "baseline_trace": sorted(set(baseline_trace)),
                    "frozen_trace": sorted(set(candidate_trace)), "bitwise": True}
        finally:
            op.close()

    cases = ((False, False, False), (True, False, True), (True, True, False))
    reports = [_case(*case) for case in cases]
    (output_dir / f"rank{rank}-frozen-experts.json").write_text(json.dumps(reports, indent=2))


def _check_checkpoint_count_rejections(op, inputs, ids, counts, rank):
    """Reject rank-local counts errors before planning a replacement route."""
    placement = op._resource_group.resources.placement  # pylint: disable=protected-access
    calls, before = 0, placement.statistics["invocations"]
    leaves = tuple(value.detach().requires_grad_() for value in inputs)

    def _run(hidden, probs, w1, w2):
        nonlocal calls
        calls += 1
        local_counts = counts[:-1] if rank == 1 and calls == 2 else counts
        return op(hidden, ids, probs, expert_weights=(w1, w2), tokens_per_expert=local_counts)

    output = checkpoint(_run, *leaves, use_reentrant=False, context_fn=ReplayCheckpoint(lambda: 1).contexts)
    with pytest.raises(ValueError, match="tokens_per_expert"):
        torch.autograd.grad(output, leaves, torch.ones_like(output))
    assert calls == 2 and placement.statistics["invocations"] == before + 1


def _check_split_weight_gradients(geometry, rank, inputs, ids, upstream, dtype, observed):
    """Run the same physical expert partition without HotReplica, then merge the local partials."""
    hidden, probs, *weights = inputs
    ranks = len(geometry.owners)
    home = weights[0].shape[0]
    virtual_ids = geometry.lower(hidden, ids, None).virtual_ids
    copies = geometry.owners[rank]

    def gather(tensor: torch.Tensor) -> list[torch.Tensor]:
        """Gather matching physical slot tensors from each EP rank."""
        peers = [torch.empty_like(tensor) for _ in range(ranks)]
        dist.all_gather(peers, tensor.contiguous())
        return peers

    operands = []
    for weight in weights:
        roots = gather(weight.detach())
        guests = [roots[expert // home][expert % home] if expert >= 0 else torch.zeros_like(weight[0])
                  for expert in copies]
        operands.append(torch.cat((weight.detach(), torch.stack(guests))).requires_grad_())
    numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype=dtype)
    shadow = _expert(hidden.shape[1], weights[1].shape[1], home + geometry.width, ids.shape[1], numerics=numerics)
    try:
        with capture_bf16_weight_grads() as observations:
            out = shadow(hidden, virtual_ids, probs, expert_weights=tuple(operands))
            torch.autograd.grad(out, operands, upstream)
        (partials,) = observations
        for actual, partial in zip(observed, partials, strict=True):
            assert partial.dtype == (torch.bfloat16 if dtype is None else torch.float32)
            peers = gather(partial)
            merged = peers[rank][:home].float()
            for peer, row in zip(peers, geometry.owners, strict=True):
                for slot, expert in enumerate(row):
                    if expert >= 0 and expert // home == rank:
                        merged[expert % home].add_(peer[home + slot].float())
            torch.testing.assert_close(actual, merged.to(actual.dtype).cpu(), rtol=0, atol=0)
    finally:
        shadow.close()


def _wide_route_ids(tokens, home, top_k, rank, device):
    """Force eight guests and one split with rows on both owner and guest."""
    rows = torch.arange(tokens, dtype=torch.int32).unsqueeze(1)
    ids = (rows + torch.arange(top_k, dtype=torch.int32)) % home
    if rank == 1:
        for expert in range(1, home):
            start = home - top_k + expert if expert < top_k else 0
            ids[expert * home + start, -start % home] = expert
    return ids.to(device)


def _check_wide_binding(op, rank, home, peak, dtype):
    """Require both the forced token split and the configured physical return protocol."""
    owner = op._resource_group.resources.placement  # pylint: disable=protected-access
    geometry = owner.bounded.geometry
    assert geometry.width == 8 and geometry.peak == peak
    if rank == 0:
        assert any(geometry.owner_rows[expert] for expert in geometry.owners[1] if expert >= 0)
    protocol, records_per_expert = ("bf16_band", 2) if dtype is None else ("fp32_band", 3)
    assert owner.statistics["placements"] == owner.statistics[f"{protocol}_bindings"] == 1
    assert owner.pool.bank_experts == records_per_expert * home
    assert owner.pool.statistics["fused_gradient_returns"] == 1
    return geometry, protocol


def test_wide_placement_and_hard_receive_limit():
    """Force eight guest slots, then reject an impossible seven-slot plan."""
    tokens, hidden, intermediate, home, top_k = 2048, 512, 256, 16, 8
    receipts = []
    with _ep() as (rank, device):
        torch.manual_seed(713 + rank)
        ids = _wide_route_ids(tokens, home, top_k, rank, device)
        x = (torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) * .02).requires_grad_()
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        weights = tuple((torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()
                        for shape in ((home, hidden, 2 * intermediate), (home, intermediate, hidden)))
        upstream = torch.randn_like(x)
        inputs = x, probs, *weights
        references = {}
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True)
        with closing(_expert(hidden, intermediate, home, top_k, numerics=numerics)) as ordinary:
            home_reference = tuple(t.detach().cpu() for t in _train(ordinary, ids, inputs, upstream))
        for mode, (slots, dtype) in product(("push", "pull"), ((7, None), (8, None), (8, "float32"))):
            planner = HotReplicaPlanner(replica_slots_per_rank=slots, receive_capacity_percent=100, cross_node_cost=1.5)
            numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype=dtype)
            with closing(_expert(hidden, intermediate, home, top_k, planner, numerics=numerics,
                                 dispatch_mode=mode, capacity_growth_factor=1.0, initial_capacity_factor=2.5)) as op:
                if slots == 7:
                    with pytest.raises(ValueError, match="receive limit"):
                        op(x, ids, probs, expert_weights=weights)
                    continue
                received = tuple(t.detach().cpu() for t in _train(op, ids, inputs, upstream))
                _compare(received, home_reference, rtol=.02, atol=.002)
                geometry, protocol = _check_wide_binding(op, rank, home, tokens * top_k, dtype)
                if dtype not in references:
                    _check_split_weight_gradients(
                        geometry, rank, inputs, ids, upstream, dtype, received[-2:])
                    references[dtype] = received
                else:
                    _compare(received, references[dtype])
                receipts.append({"mode": mode, "protocol": protocol, "actual_slots": geometry.width,
                                 "peak_rows": geometry.peak, "fused_returns": 1})
        _receipt(rank, placements=receipts)


def test_compact_replica_backward():
    """Check that EP8 compact backward completes and matches dense execution without replicas."""
    tokens, hidden, intermediate, home, top_k = 8192, 2560, 768, 64, 8
    with _ep() as (rank, device):
        torch.manual_seed(437 + rank)

        # Start with one expert per rank. Redirect 3/4 of rank 0's routes to four hot
        # experts on rank 3. The offset keeps the two rank 3 choices distinct.
        rows = torch.arange(tokens) + rank
        ids = home * torch.arange(top_k) + rows[:, None] % home
        hot_rows = 3 * tokens // 4
        ids[:hot_rows, 0] = 3 * home + (rows[:hot_rows] + 1) % 4
        ids = ids.to(device, dtype=torch.int32)

        def _sample(*shape):
            return (torch.randn(shape, device=device, dtype=torch.bfloat16) * .02).requires_grad_()

        x = _sample(tokens, hidden)
        upstream = torch.randn_like(x) * .02
        w13 = _sample(home, hidden, 2 * intermediate)
        w2 = _sample(home, intermediate, hidden)
        probs = torch.rand(tokens, top_k, device=device).softmax(-1).requires_grad_()
        inputs = x, probs, w13, w2

        shape = hidden, intermediate, home, top_k
        numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=True, partial_weight_grad_dtype="float32")
        with closing(_expert(*shape, planner=HotReplicaPlanner(), numerics=numerics, dispatch_mode="push")) as op:
            output = op(x, ids, probs, expert_weights=(w13, w2))
            torch.npu.synchronize()
            placement = op._resource_group.resources.placement  # pylint: disable=protected-access
            assert placement.statistics["fp32_band_bindings"] == 1
            print(f"Rank {rank} completed HotReplica forward, starting backward", flush=True)
            gradients = torch.autograd.grad(output, inputs, upstream)
            torch.npu.synchronize()

            dense = MegaMoeSchedulerOptions(lowering="dense")
            with closing(_expert(*shape, numerics=numerics, dispatch_mode="push", scheduler=dense)) as reference:
                expected = _train(reference, ids, inputs, upstream)
                _compare((output, *gradients), expected, rtol=.02, atol=.002)


def test_multirank_weight_publication_and_gradient_return():
    """Compare home execution to repeated cross-rank replicated execution (supports SSH_STORE_PORT)."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    timeout = timedelta(seconds=300)
    if port := os.environ.get("SSH_STORE_PORT"):
        store = dist.TCPStore("127.0.0.1", int(port), world_size=None, is_master=False, timeout=timeout)
        dist.init_process_group("hccl", store=store, rank=int(os.environ["RANK"]),
                                world_size=int(os.environ["WORLD_SIZE"]), timeout=timeout)
    else:
        dist.init_process_group("hccl", timeout=timeout)
    device = torch.device("npu", local_rank)
    try:
        assert dist.get_world_size() == 2
        ep_group = dist.new_group(ranks=(1, 0))
        rank, global_rank = dist.get_rank(ep_group), dist.get_rank()
        planner = HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=100, cross_node_cost=1.5)
        options = {"group": ep_group, "capacity_growth_factor": 1.0, "initial_capacity_factor": 2.5,
                   "numerics": MegaMoeNumericsOptions(apply_probs_before_fc2=True)}
        results = []
        with (closing(_expert(512, 256, 2, 1, **options)) as home,
              closing(_expert(512, 256, 2, 1, planner, **options)) as replica):
            for round_index in range(3):
                gen = torch.Generator(device="cpu").manual_seed(519 + rank)
                x = (torch.randn((256, 512), generator=gen) * 0.02).to(device=device, dtype=torch.bfloat16)
                x.requires_grad_()
                weights = tuple(
                    (torch.randn(shape, generator=gen) * 0.02 + round_index * 0.001)
                    .to(device=device, dtype=torch.bfloat16).requires_grad_()
                    for shape in ((2, 512, 512), (2, 256, 512))
                )
                probs = torch.ones((256, 1), dtype=torch.float32, device=device, requires_grad=True)
                ids = torch.zeros((256, 1), dtype=torch.int32, device=device)
                upstream = torch.randn((256, 512), generator=gen).to(device=device, dtype=torch.bfloat16)
                inputs = (ids, (x, probs, *weights), upstream)
                _compare(_train(replica, *inputs), _train(home, *inputs), rtol=.02, atol=.002)
                placement = replica._resource_group.resources.placement  # pylint: disable=protected-access
                assert placement.pool is not None and placement.statistics["placements"]
                owners = placement.bounded.geometry.owners
                assert owners == ((-1,), (0,)) and placement.pool.statistics.get("fused_gradient_returns", 0) > 0
                shmem_rank, shmem_size = load_native_extension("_hot_replica_shared_bridge").runtime_state()
                assert (shmem_rank, shmem_size) == (rank, 2), (rank, shmem_rank, shmem_size)
                nodes = placement.rank_nodes
                results.append({
                    "ep_rank": rank, "global_rank": global_rank, "shmem_pe": shmem_rank, "world_size": shmem_size,
                    "rank_nodes": nodes, "guest_owners": owners, "remote_edge": nodes[0] != nodes[1],
                    "execution_modes": dict(placement.statistics), "bank_statistics": dict(placement.pool.statistics),
                })
            torch.npu.synchronize()
        result = {"ep_rank": rank, "global_rank": global_rank, "rounds": results}
        (Path(os.environ["HOT_REPLICA_TEST_RESULTS"]) / f"rank-{global_rank}.json").write_text(
            json.dumps(result, indent=2) + "\n")
        print("HOT_REPLICA_MULTIRANK_RESULT " + json.dumps(result), flush=True)
        dist.destroy_process_group(ep_group)
    finally:
        dist.destroy_process_group()


def test_joint_expert_banks():
    """Exercise both projection address sets, gradients, replica returns and replay."""

    with _ep() as (rank, device):
        torch.manual_seed(753 + rank)
        hidden, intermediate, home, k = 512, 256, 2, 2

        def _make_bank(rows, train):
            def _sample(*shape, grad=True):
                return (torch.randn(*shape, dtype=torch.bfloat16, device=device) * .02).requires_grad_(grad)

            weights = (_sample(home, 2 * intermediate, hidden, grad=train),
                       _sample(home, hidden, intermediate, grad=train))
            ids = torch.arange(k, device=device, dtype=torch.int32).expand(rows, k).contiguous()
            if not train:
                ids = ids + home
            probs = torch.rand(rows, k, device=device).softmax(-1).requires_grad_()
            return _sample(rows, hidden), ids, probs, weights

        cases = tuple(product((False, True), repeat=2))
        for replicated, before_fc2 in cases:
            numerics = MegaMoeNumericsOptions(apply_probs_before_fc2=before_fc2)
            x1, ids1, probs1, weights = _make_bank(512, True)
            x2, ids2, probs2, frozen = _make_bank(0 if before_fc2 and rank == 0 else 127 + rank, False)
            planner = HotReplicaPlanner(receive_capacity_percent=110) if replicated else None
            leaves = (x1, probs1, *weights, x2, probs2)
            grad = (torch.randn_like(x1), torch.randn_like(x2))
            with closing(_expert(hidden, intermediate, home, k, dispatch_mode="push", numerics=numerics)) as plain:
                expected = (plain(x1, ids1, probs1, expert_weights=weights),
                            plain(x2, ids2, probs2, expert_weights=frozen))
                gradients = torch.autograd.grad(expected, leaves, grad)
            primary = _expert(hidden, intermediate, home, k, planner, dispatch_mode="push", numerics=numerics)
            with closing(primary) as op, closing(JointMegaMoeExperts(op)) as combined:
                tape = ReplayCheckpoint(lambda: 1)
                with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                    actual = checkpoint(
                        combined, trainable=(x1, ids1, probs1, weights), frozen=(x2, ids2, probs2, frozen),
                        use_reentrant=False, context_fn=tape.contexts,
                    )
                observed = torch.autograd.grad(actual, leaves, grad)
                assert all(w.grad is None for w in frozen)
                owner = combined._resource_group.resources.placement  # pylint: disable=protected-access
                assert owner.statistics["route_replays"] == 1
                _compare(actual, expected)
                _compare(observed[:2] + observed[4:], gradients[:2] + gradients[4:])
                if replicated:
                    pool = op._resource_group.resources.placement.pool  # pylint: disable=protected-access
                    assert pool.statistics["fused_gradient_returns"] == 1
                    _compare(observed[2:4], gradients[2:4], atol=2e-4, rtol=2e-2)
                else:
                    _compare(observed[2:4], gradients[2:4])
        _receipt(rank, replica_preweight=cases, replay=True)


if __name__ == "__main__":
    test_placement_checkpoint_and_close()

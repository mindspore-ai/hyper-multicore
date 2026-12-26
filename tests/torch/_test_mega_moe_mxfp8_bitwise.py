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
"""MXFP8 MoE bitwise replay on NPU_ARCH=3510 using HyperMulticore and CANN."""

import argparse
import json
import os
from collections.abc import Callable
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore._loader import query_npu_arch
from hyper_multicore import (
    MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, SiTUGLUParameters, SwiGLUParameters,
)
from hyper_multicore.diagnostics.profiler import profile as mega_kernel_profile
from hyper_multicore.experimental import MegaMoePriorityOptions, MegaMoeSchedulerOptions, MegaMoeTuningOptions


_ROUTED_NAMES = ("output", "dx", "dprobs", "routed_dw1", "routed_dw2")
_SHARED_NAMES = ("shared_dw1", "shared_dw2")
_OUTPUT_NAMES = _ROUTED_NAMES + _SHARED_NAMES


@contextmanager
def _poison_routed_weight_gradients(enabled, roots):
    """Detect incomplete writes without relying on zeroed allocator pages."""
    if not enabled:
        yield []
        return
    allocate = torch.empty
    shapes = {tuple(root.shape) for root in roots}
    allocations = []
    def _poisoned(*args, **kwargs):
        value = allocate(*args, **kwargs)
        if tuple(value.shape) in shapes and value.dtype in (torch.float32, torch.bfloat16):
            value.fill_(float('nan'))
            allocations.append(tuple(value.shape))
        return value
    with patch('torch.empty', side_effect=_poisoned):
        yield allocations
    if len(allocations) != len(roots):
        raise AssertionError(f'Expected {len(roots)} poisoned routed gradients, got {allocations}')


def compare_bytes(name: str, actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Compare the byte representation of the tensors and record their error."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"tensor": name, "bitwise": False, "actual": [list(actual.shape), str(actual.dtype)],
                "expected": [list(expected.shape), str(expected.dtype)]}
    a = actual.detach().contiguous().view(torch.uint8).cpu().reshape(-1)
    b = expected.detach().contiguous().view(torch.uint8).cpu().reshape(-1)
    equal = torch.equal(a, b)
    result = {"tensor": name, "bitwise": equal}
    if not equal:
        different = a != b
        result["different_bytes"] = int(different.sum())
        result["first_different_byte"] = int(different.to(torch.int8).argmax())
    return result


def _quantize(x, group=None):
    fp8 = torch.float8_e4m3fn
    if group is None:
        result = torch_npu.npu_dynamic_mx_quant_with_dual_axis(x, dst_type=fp8, scale_alg=1)
    else:
        result = torch.ops.cann_ops_nn.grouped_dynamic_mx_quant_with_dual_axis(
            x, group, round_mode="rint", scale_alg=1, dst_type=fp8,
        )
    return _packed(result)


def _packed(result):
    row, row_scale, col, col_scale = result[:4]
    return row, row_scale.view(torch.uint8), col, col_scale.view(torch.uint8)


def _weight_root(value, dtype):
    root = torch.nn.Parameter(value.to(dtype))
    root.row_data, root.row_scale, root.col_data, root.col_scale = _quantize(value)
    return root


def _weight_data(root):
    return root.row_data, root.row_scale, root.col_data, root.col_scale


def _outputs_and_grads(layer, x, ids, probs, dy, counts, routed, shared=()):
    output = layer(x, ids, probs, expert_weights=routed, tokens_per_expert=counts, shared_expert_weights=shared or None)
    return output, *torch.autograd.grad(output, (x, probs, *routed, *shared), dy)


def _compare_outputs(actual, expected):
    return [compare_bytes(name, value, reference)
            for name, value, reference in zip(_OUTPUT_NAMES, actual, expected, strict=True)]


def _matmul(a, b, layout, dtype=torch.bfloat16, group=None):
    """Use the native matrix operation as the comparison reference."""
    scale_dtype = torch_npu.float8_e8m0fnu
    if layout[0] == "T":
        a_data, a_scale = a[2].transpose(-1, -2), a[3].transpose(-2, -3)
    else:
        a_data, a_scale = a[:2]
    if layout[1] == "T":
        b_data, b_scale = b[0].transpose(-1, -2), b[1].transpose(-2, -3)
    else:
        b_data, b_scale = b[2:]
    if group is None:
        return torch_npu.npu_quant_matmul(
            a_data, b_data, b_scale, pertoken_scale=a_scale, output_dtype=dtype,
            scale_dtype=scale_dtype, pertoken_scale_dtype=scale_dtype, group_sizes=[1, 1, 32],
        )
    return torch_npu.npu_grouped_matmul(
        [a_data], [b_data], bias=None, scale=[b_scale], per_token_scale=[a_scale],
        group_list=group, group_type=2 if layout == "TN" else 0,
        group_list_type=0, output_dtype=dtype, scale_dtype=scale_dtype,
        per_token_scale_dtype=scale_dtype, split_item=2,
    )[0]


def _swiglu(gate_up, group=None):
    return _packed(torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        gate_up, weight=None, group_index=group, dst_type=292,
        quant_mode=1, clamp_limit=-1.0, output_origin=False,
    ))


def _swiglu_grad(gate_up, da, group=None):
    return _packed(torch.ops.cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(
        da, gate_up, weight=None, y_origin=None, group_index=group,
        clamp_limit=-1.0, quant_mode=1, dst_type=36,
    ))


def _swiglu_row(gate_up):
    row, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant(
        gate_up, weight=None, dst_type=292, quant_mode=5, round_scale=True,
        clamp_limit=-1.0, output_origin=False,
    )
    return row, scale.view(torch.uint8)


@torch.no_grad()
def _native_shared(x, dy, shared, grad_dtype, *, include_no_grad=False):
    """Compute the shared expert reference using native operators."""
    w1, w2 = map(_weight_data, shared)
    x_mx = _quantize(x)
    gate_up = _matmul(x_mx, w1, "NT")
    activation = _swiglu(gate_up)
    output = _matmul(activation, w2, "NT")
    dy_mx = _quantize(dy)
    da = _matmul(dy_mx, w2, "NN")
    du = _swiglu_grad(gate_up, da)
    dx = _matmul(du, w1, "NN")
    dw1, dw2 = _matmul(du, x_mx, "TN", grad_dtype), _matmul(dy_mx, activation, "TN", grad_dtype)
    result = {"output": output, "dx": dx, "shared_dw1": dw1, "shared_dw2": dw2}
    if include_no_grad:
        result["no_grad_output"] = _matmul(_swiglu_row(gate_up), w2, "NT")
    return result


def _expert_order_sum(x, values, ids, order, *, backward):
    """Reproduce Native's deterministic scatter_add_ for Y and index_add_ for dX."""
    slots = ids.flatten().float().argsort(stable=True)
    rows = values.index_select(0, order.long().flatten()[slots])
    token_ids = slots // ids.size(1)
    if backward:
        return torch.zeros_like(x).index_add_(0, token_ids, rows)
    index = token_ids.unsqueeze(1).expand_as(rows)
    return torch.zeros_like(x, dtype=torch.float32).scatter_add_(0, index, rows.float()).bfloat16()


def _probability_grad(da, origin):
    """Reproduce CANN's FP32 AR reduction for the full-row widths in this replay."""
    # Older cann_ops_nn wheels still use the scalar reduction for dP.
    vectors = (da.float() * origin.float()).reshape(da.size(0), -1, 64)
    full_groups = 1 << (vectors.size(1).bit_length() - 1)
    tail = vectors.size(1) - full_groups
    if tail:
        vectors[:, :tail] += vectors[:, full_groups:]
        vectors = vectors[:, :full_groups]
    # Fold consecutive groups of up to 16 registers, then adjacent lanes of the final register.
    while vectors.size(1) > 1:
        group = min(16, vectors.size(1))
        vectors = vectors.reshape(da.size(0), -1, group, 64)
        while vectors.size(2) > 1:
            left, right = vectors.chunk(2, dim=2)
            vectors = left + right
        vectors = vectors.squeeze(2)
    sums = vectors.squeeze(1)
    while sums.size(1) > 1:
        sums = sums[:, ::2] + sums[:, 1::2]
    return sums.flatten()


def _native_routed(x, ids, probs, dy, counts, weights, grad_dtype, *,
                   include_no_grad=False, apply_probs_before_fc2=False, expert_order=False):
    # EP1 still exercises token permutation and probability-weighted combine.
    """Compute the routed expert reference from the explicit route."""
    group = counts.cumsum(0)
    w1, w2 = map(_weight_data, weights)
    dispatched, order = torch_npu.npu_moe_token_permute(x, ids)
    input_mx = _quantize(dispatched, group)
    up = _matmul(input_mx, w1, "NN", group=group)
    probability, origin = None, None
    if apply_probs_before_fc2:
        probability = torch.empty(probs.numel(), dtype=probs.dtype, device=x.device)
        probability.scatter_(0, order.long(), probs.reshape(-1))
        result = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
            up, weight=probability, group_index=group, dst_type=292,
            quant_mode=1, clamp_limit=-1.0, output_origin=True,
        )
        activation, origin = _packed(result), result[4]
    else:
        activation = _swiglu(up, group)
    down = _matmul(activation, w2, "NN", group=group)
    if apply_probs_before_fc2:
        # pylint: disable-next=import-outside-toplevel
        from hyper_multicore.torch import ops as utilities
        if expert_order:
            output = _expert_order_sum(x, down, ids, order, backward=False)
        else:
            output = utilities.moe_token_permute_grad(down, order, x.shape[0], probs.shape[1])
        dy_tokens = torch.empty_like(dispatched)
        scratch_probability = torch.empty_like(probability)
        utilities.moe_token_permute_from_mapping_out(dy, order, probs, dy_tokens, scratch_probability)
        dp = None
    else:
        output = torch_npu.npu_moe_token_unpermute(down, order, probs, False, x.shape)
        dy_tokens, dp = torch_npu.npu_moe_token_unpermute_grad(down, dy, order, probs, False, x.shape)
    dy_mx = _quantize(dy_tokens, group)
    da = _matmul(dy_mx, w2, "NT", group=group)
    if apply_probs_before_fc2:
        result = torch.ops.cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(
            da, up, weight=probability, y_origin=origin, group_index=group,
            clamp_limit=-1.0, quant_mode=1, dst_type=36,
        )
        du = _packed(result)
        dp = _probability_grad(da, origin).index_select(0, order.long()).reshape_as(probs)
    else:
        du = _swiglu_grad(up, da, group)
    dx_tokens = _matmul(du, w1, "NT", group=group)
    if expert_order:
        dx = _expert_order_sum(x, dx_tokens, ids, order, backward=True)
    else:
        dx = torch_npu.npu_moe_token_permute_grad(x, dx_tokens, ids, order, False)
    result = {
        "output": output,
        "dx": dx,
        "dprobs": dp,
        "routed_dw1": _matmul(input_mx, du, "TN", grad_dtype, group).float(),
        "routed_dw2": _matmul(activation, dy_mx, "TN", grad_dtype, group).float(),
    }
    if include_no_grad:
        down_no_grad = _matmul(_swiglu_row(up), w2, "NN", group=group)
        result["no_grad_output"] = torch_npu.npu_moe_token_unpermute(down_no_grad, order, probs, False, x.shape)
    return result


def _combine_paths(routed, shared):
    combined = {**routed, **shared}
    for name in ("output", "dx"):
        combined[name] = routed[name] + shared[name]
    if "no_grad_output" in routed:
        combined["no_grad_output"] = routed["no_grad_output"] + shared["no_grad_output"]
    return combined


def _run_megamoe(layer, x, ids, probs, dy, counts, routed, shared=(), *, include_no_grad=False):
    result = {}
    if include_no_grad:
        with torch.no_grad():
            result["no_grad_output"] = layer(x, ids, probs, expert_weights=routed, tokens_per_expert=counts,
                                             shared_expert_weights=shared or None)
    training = _outputs_and_grads(layer, x.detach().requires_grad_(), ids, probs.detach().requires_grad_(),
                                  dy, counts, routed, shared)
    names = _OUTPUT_NAMES if shared else _ROUTED_NAMES
    return {**result, **dict(zip(names, training, strict=True))}


def _streamk_stages(trace, path):
    """Read the stage assignments for shared expert Stream-K."""
    data = trace.export_chrome_trace(path)
    dropped = data["megaKernelCycleTrace"]["droppedRecordCount"]
    if dropped:
        raise RuntimeError(f"Stream-K trace dropped {dropped} records")
    stages = {(event["args"]["direction"], event["args"]["task_stage"])
              for event in data["traceEvents"] if event.get("ph") == "X"
              and event.get("args", {}).get("desc_id", 0) >= 0x20000}
    required = {("forward", "SharedUpPartial"), ("forward", "SharedUpReduce"),
                ("backward", "SharedDaPartial"), ("backward", "SharedDaReduce")}
    missing = required - stages
    if missing:
        raise RuntimeError(f"Stream-K trace is missing stages: {sorted(missing)}")
    return sorted(stages)


def _run(args):
    """Run the selected MegaMoE configuration and collect outputs and gradients."""
    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    if query_npu_arch(args.device) != 3510:
        raise RuntimeError(f"This replay requires NPU_ARCH=3510, found {device_name}.")
    import cann_ops_nn  # pylint: disable=import-outside-toplevel,unused-import

    device = torch.device("npu", args.device)
    bf16, fp32 = torch.bfloat16, torch.float32
    tokens, experts = args.tokens, 8 + args.cold_experts
    hidden, width, shared_width, top_k = {
        "routed-shared": (3584, 1280, 1280, 8),
        "shared-swiglu": (7168, 2560, 2560, 8),
        "shared-streamk": (11008, 1280, 2048, 2),
    }[args.case]
    swiglu_case = args.case == "shared-swiglu"
    streamk_case = args.case == "shared-streamk"
    grad_dtype = bf16 if args.partial_weight_grad_dtype == "native" else fp32
    rng = torch.Generator().manual_seed(5587)

    def sample(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        """Draw a scaled BF16 tensor from the replay generator."""
        return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=bf16)

    x = sample((tokens, hidden), 0.25)
    dy = sample((tokens, hidden), 0.125)
    probs = torch.randn((tokens, top_k), generator=rng).softmax(-1).to(device)
    if args.apply_probs_before_fc2:
        probs[::3, 0] = 0
    ids = (torch.arange(tokens)[:, None] + torch.arange(top_k)) % (experts - args.cold_experts)
    counts = torch.bincount(ids.flatten(), minlength=experts).to(device)
    ids = ids.to(device=device, dtype=torch.int32)

    routed_roots = tuple(_weight_root(sample(shape, 0.02), fp32)
                         for shape in ((experts, hidden, 2 * width), (experts, width, hidden)))
    shared = tuple(_weight_root(sample(shape, 0.02), fp32)
                   for shape in ((2 * shared_width, hidden), (hidden, shared_width)))
    native = split = None
    native_shared = _native_shared(x, dy, shared, grad_dtype, include_no_grad=swiglu_case)
    for name in _SHARED_NAMES:
        native_shared[name] = native_shared[name].float()
    if not streamk_case:
        routed_native = _native_routed(
            x, ids, probs, dy, counts, routed_roots, grad_dtype, include_no_grad=swiglu_case,
            apply_probs_before_fc2=args.apply_probs_before_fc2,
        )
        native = _combine_paths(routed_native, native_shared)
    priority = {
        "tail": None,
        "quant": {"forward": "quant_x", "backward": "quant_dy"},
        "prefix": {"forward": "up", "backward": "dw2"},
        "all": {"forward": "down", "backward": "dx"},
    }[args.schedule]
    options = {
        "preset": None,  # The native reference uses BF16 transport and slot order.
        "hidden_size": hidden, "intermediate_size": width, "num_experts": experts, "top_k": top_k,
        "precision": "mxfp8",
        "numerics_options": MegaMoeNumericsOptions(
            partial_weight_grad_dtype=args.partial_weight_grad_dtype,
            apply_probs_before_fc2=args.apply_probs_before_fc2,
        ),
        "recompute_options": MegaMoeRecomputeOptions(
            permute=args.recompute_permute, activation=args.recompute_activation,
            shared="full" if args.recompute_shared_full else "none",
        ),
    }
    transport = {"dispatch_mode": "pull", "dispatch_split": 4096, "combine_split": 4096}
    if args.case != "routed-shared":
        with closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(**transport))) as routed_layer:
            routed_output = _run_megamoe(routed_layer, x, ids, probs, dy, counts, routed_roots,
                                         include_no_grad=swiglu_case)
            split = _combine_paths(routed_output, native_shared)
    scheduler = MegaMoeSchedulerOptions(
        queue_ready_lookahead=args.lookahead, priority=MegaMoePriorityOptions(shared=priority),
    )
    fused_layer = MegaMoeExperts(**options, shared_intermediate_size=shared_width,
                                tuning_options=MegaMoeTuningOptions(**transport, scheduler=scheduler))
    with closing(fused_layer), (mega_kernel_profile() if streamk_case else nullcontext()) as trace:
        with _poison_routed_weight_gradients(args.poison_weight_gradients, routed_roots) as poisoned:
            fused = _run_megamoe(fused_layer, x, ids, probs, dy, counts, routed_roots, shared,
                                 include_no_grad=swiglu_case)

    report = {
        "poisoned_weight_gradients": len(poisoned), "cold_experts": args.cold_experts,
        "device": device_name, "seed": 5587, "ep": 1, "tokens": tokens,
        "hidden": hidden, "intermediate": width, "experts": experts, "top_k": top_k,
        "partial_weight_grad_dtype": args.partial_weight_grad_dtype, "schedule": args.schedule,
        "before_fc2": args.apply_probs_before_fc2, "permute_recompute": args.recompute_permute,
        "activation_recompute": args.recompute_activation, "shared_full_recompute": args.recompute_shared_full,
        **_compare_replay(args, fused, native, split),
    }
    if args.case != "routed-shared":
        report.update(case=args.case, shared_intermediate=shared_width)
    if trace is not None:
        with TemporaryDirectory() as directory:
            report["stages"] = _streamk_stages(trace, Path(directory) / "streamk.json")
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report["numerical_passed"] else 1


def _compare_replay(args, fused, native, split):
    """Use the independent reference when available and compare separate and fused shared experts."""
    pairs = {}
    if native is not None:
        pairs["megamoe_fused_shared_vs_native"] = (fused, native)
    if split is not None:
        pairs["megamoe_fused_shared_vs_split"] = (fused, split)
    if native is not None and split is not None:
        pairs["megamoe_routed_native_shared_vs_native"] = (split, native)
    comparisons = {
        name: [compare_bytes(tensor, actual[tensor], reference) for tensor, reference in expected.items()]
        for name, (actual, expected) in pairs.items()
    }
    verdict = "megamoe_fused_shared_vs_native" if args.case == "routed-shared" else "megamoe_fused_shared_vs_split"
    results = comparisons[verdict]
    bitwise = all(item["bitwise"] for item in results)
    if args.allow_fp32_reduction_roundoff:
        _check_roundoff(results, *pairs[verdict], args.apply_probs_before_fc2)
    report = {
        "numerical_passed": bitwise or args.allow_fp32_reduction_roundoff,
        "fp32_reduction_tolerance": [3e-5, 1e-5] if args.allow_fp32_reduction_roundoff else [0, 0],
        "bitwise": bitwise,
        "tensors": results,
    }
    if args.case != "routed-shared":
        report.update(verdict=verdict, comparisons=comparisons)
    return report


def _check_roundoff(results, actual, expected, preweighted):
    """Keep pre-FC2 dP bitwise even when the test allows FP32 reduction roundoff."""
    for check in results:
        name = check["tensor"]
        value = actual[name]
        if name == "dprobs" and preweighted:
            assert check["bitwise"] and value.isfinite().all(), check
            continue
        tolerance = 3e-5 if value.dtype == torch.float32 else 0
        torch.testing.assert_close(value, expected[name], rtol=tolerance, atol=1e-5 if tolerance else 0, msg=name)


def _streamk_routes(tokens, rank, device):
    ids = ((torch.arange(tokens * 2) + rank * 3) % 8).reshape(-1, 2)
    counts = torch.bincount(ids.flatten(), minlength=8)
    return (ids.to(device=device, dtype=torch.int32), counts.to(device=device, dtype=torch.int32))


def _streamk_token_case(tail, prioritized, roots, shared, tokens, *, trace_path=None, recover_tiler_failure=False):
    """Exercise shared expert Stream-K for the selected token count."""
    rank, device = dist.get_rank(), roots[0].device
    x = torch.randn((tokens, 11008), device=device, dtype=torch.bfloat16).mul_(0.1).requires_grad_()
    dy = torch.randn_like(x).mul_(0.1)
    probs = torch.randn((tokens, 2), device=device).softmax(-1).requires_grad_()
    ids, counts = _streamk_routes(tokens, rank, device)

    expected = _outputs_and_grads(tail, x, ids, probs, dy, counts, roots, shared)
    if recover_tiler_failure:
        _verify_tiler_failure(prioritized, roots, shared)
    with (mega_kernel_profile() if trace_path else nullcontext()) as trace:
        actual = _outputs_and_grads(prioritized, x, ids, probs, dy, counts, roots, shared)
    checks = _compare_outputs(actual, expected)
    assert all(check["bitwise"] for check in checks), (rank, tokens, checks)
    if not tokens:
        assert all(torch.count_nonzero(grad).item() == 0 for grad in actual[-2:])
    stages = _streamk_stages(trace, trace_path) if trace is not None else []
    return checks, stages


def _verify_tiler_failure(layer, roots, shared):
    """Check that a failed tiling bind can be recovered by a subsequent call."""
    # pylint: disable-next=import-outside-toplevel
    import pytest

    # pylint: disable-next=import-outside-toplevel
    from hyper_multicore.tasks import bmm_mxfp8

    rank, device = dist.get_rank(), roots[0].device
    hidden = torch.zeros((255, 11008), device=device, dtype=torch.bfloat16)
    ids, counts = _streamk_routes(255, rank, device)
    probs = torch.ones((255, 2), device=device)
    bmm_mxfp8.clear_mx_bmm_tiling_cache()
    # Inject before both typed tiling and the compile-time fallback.
    failure = patch("hyper_multicore.modules.mega_moe.backends.mxfp8.shared_expert.make_mx_bmm_tiling",
                    side_effect=RuntimeError("injected tiling failure"))
    with (failure if rank == 0 else nullcontext()):
        with pytest.raises(ValueError, match=r"Shared expert tiling failed on EP ranks \[0\]") as caught:
            layer(hidden, ids, probs, expert_weights=roots, shared_expert_weights=shared, tokens_per_expert=counts)
    assert ("injected tiling failure" in str(caught.value)) == (rank == 0)
    if rank == 0:
        assert "Shared expert up (NT, (255, 4096, 11008))" in str(caught.value)
    # Peers can finish local tiling before receiving the failure. Retry cold on every rank.
    bmm_mxfp8.clear_mx_bmm_tiling_cache()


def test_mxfp8_shared_streamk():
    """Run one dynamic EP2 layer through Stream-K, an empty rank and recovery."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import start_shmem_lifetime, write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=torch.device("npu", local_rank))
    try:
        rank, device = dist.get_rank(), torch.device("npu", local_rank)
        assert dist.get_world_size() == 2
        if query_npu_arch(local_rank) != 3510:
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        torch.npu.manual_seed(5587 + rank)
        dispatch = os.environ["HP_DYNAMIC_DISPATCH"]
        evidence = Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"]).parent

        def sample_weight(shape: tuple[int, ...]) -> torch.Tensor:
            """Sample one BF16 weight on the local rank."""
            return torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.02)

        roots = tuple(_weight_root(sample_weight(shape), torch.float32)
                      for shape in ((4, 11008, 2560), (4, 1280, 11008)))
        reports = []
        for precision in ("float32", "native"):
            start_shmem_lifetime()
            dtype = torch.float32 if precision == "float32" else torch.bfloat16
            shared = tuple(_weight_root(sample_weight(shape), dtype) for shape in ((4096, 11008), (11008, 2048)))
            options = {"hidden_size": 11008, "intermediate_size": 1280, "num_experts": 8, "top_k": 2,
                           "precision": "mxfp8", "ep_group": dist.group.WORLD, "shared_intermediate_size": 2048,
                           "numerics_options": MegaMoeNumericsOptions(partial_weight_grad_dtype=precision)}
            tail = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(
                dispatch_mode=dispatch, scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=1)))
            prioritized = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(
                dispatch_mode=dispatch, scheduler=MegaMoeSchedulerOptions(
                    queue_ready_lookahead=1,
                    priority=MegaMoePriorityOptions(shared={"forward": "up", "backward": "da"}))))
            try:
                cases = []
                for step, tokens in enumerate((255, 0 if rank == 1 else 255, 255)):
                    trace = evidence / f"{precision}-rank{rank}.json" if step == 0 else None
                    checks, stages = _streamk_token_case(tail, prioritized, roots, shared, tokens, trace_path=trace,
                                                         recover_tiler_failure=step == 2 and precision == "float32")
                    cases.append({"tokens": tokens, "checks": len(checks), "stages": stages})
                reports.append({"precision": precision, "cases": cases})
            finally:
                prioritized.close()
                tail.close()
        write_evidence({"rank": rank, "status": "passed", "schedules": reports})
    finally:
        dist.destroy_process_group()


def _check_expert_order(tokens, width, hidden=512, *, compare_native=True):
    """Check rounding-sensitive sums with shuffled expert IDs and variable row widths."""
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator().manual_seed(6019)
    experts = 8

    def sample(*shape: int) -> torch.Tensor:
        """Draw a reproducible BF16 input for the expert-order comparison."""
        return torch.randn(*shape, generator=rng).bfloat16().npu()

    ids = torch.rand(tokens, experts, generator=rng).argsort().int().npu()
    probs = torch.exp2(torch.randint(-22, 1, ids.shape, generator=rng).float()).npu()
    counts = torch.full((experts,), tokens, dtype=torch.int32, device="npu")
    routed = tuple(_weight_root(sample(*shape) * 0.02, torch.float32)
                   for shape in ((experts, hidden, 2 * width), (experts, width, hidden)))
    batch = sample(tokens, hidden), ids, probs, sample(tokens, hidden), counts, routed

    options = MegaMoeNumericsOptions(partial_weight_grad_dtype="float32", apply_probs_before_fc2=True,
                                     token_reduction="expert_order_fp32")
    with closing(MegaMoeExperts(hidden_size=hidden, intermediate_size=width, num_experts=experts,
                                top_k=experts, precision="mxfp8", preset=None, numerics_options=options)) as model:
        if compare_native:
            expected = _native_routed(*batch, torch.float32, apply_probs_before_fc2=True, expert_order=True)
        else:
            # Native can split wide rows across cores for small batches. Check repeatability instead.
            expected = _run_megamoe(model, *batch)
        actual = _run_megamoe(model, *batch)
    for name, value in actual.items():
        check = compare_bytes(name, value, expected[name])
        assert check["bitwise"] and value.isfinite().all(), check


def _decoded_mx_axes(value):
    """Decode RCEIL row/column scales independently, trimming the final partial token block."""
    data, scales, columns, col_scales = _quantize(value.contiguous().npu())
    rows, width = value.shape

    def _unpack(quantized, expanded):
        raw = quantized.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
        return torch.ldexp(raw, expanded.int() - 127)

    row_scale = scales.cpu().reshape(rows, -1).repeat_interleave(32, dim=1)
    column_scale = col_scales.cpu().transpose(1, 2).reshape(-1, width).repeat_interleave(32, dim=0)[:rows]
    return _unpack(data, row_scale), _unpack(columns, column_scale)


def _situ_reference(x, dy, beta, linear, weighted):
    """Identity FC1 exposes gate and up in dx. FC2 pads its input with zeros."""
    width = x.shape[-1] // 2
    x_row, x_col = _decoded_mx_axes(x)
    dy_row, dy_col = _decoded_mx_axes(dy)
    gate, up = x_row.requires_grad_().chunk(2, -1)
    if linear is None:
        activated = torch.nn.functional.silu(gate) * up
    else:
        bounded = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        # Some host FP32 tanh implementations round the entire near-zero fixture to zero.
        up_prime = (linear * torch.tanh(up.double() / linear)).float() if linear > 0 else up
        if linear == 1.e10:
            torch.testing.assert_close(up_prime, up, rtol=0.0, atol=0.0)
        activated = bounded * up_prime
    da = dy_row[:, :width]
    grads = torch.autograd.grad(activated, (gate, up), da * 0.5 if weighted else da)
    origin = activated.detach().bfloat16()
    a_row, a_col = _decoded_mx_axes(origin * 0.5 if weighted else origin)
    du_row, du_col = _decoded_mx_axes(torch.cat(grads, -1).bfloat16())
    dp = (da * (origin.float() if weighted else a_row)).sum(dim=-1, keepdim=True)
    return (torch.nn.functional.pad(a_row, (0, width)), du_row, dp,
            (x_col.T @ du_col).bfloat16().float(), (a_col.T @ dy_col).bfloat16().float())


def _check_situ_boundaries(width, linear, replay, weighted, tokens=65, beta=4.):
    """Cover saturation, small inputs, a partial tile and a cold expert."""
    gate = torch.tensor([8., -2., 1., -8., 0., 0.015625, 0.5, 4.]).repeat(tokens, width // 8)
    up = torch.tensor([24., -4., -24., 2., 1., -1., 6., 8.]).repeat(tokens, width // 8)
    if linear == 1.e-30:
        # Keep separate MX groups below and above saturation so dUp cannot be identically zero.
        up[:, :width // 2] *= linear / 8.
    x = torch.cat((gate, up), 1).bfloat16()
    dy = torch.ones_like(x)
    dy[:, 1::3] *= -0.5
    _check_situ_identity(x, dy, linear, replay, weighted, beta)


def _check_situ_identity(x, dy, linear, replay, weighted, beta=4.):
    """Compare identity projections and all routed gradients with autograd."""
    tokens, h = x.shape
    width = h // 2
    expected = _situ_reference(x, dy, beta, linear, weighted)
    if linear == 1.e-30:
        assert expected[1][:, width:].count_nonzero().item() > 0
    weights = tuple(_weight_root(torch.eye(h)[:size].repeat(2, 1, 1).bfloat16().npu(), torch.bfloat16)
                    for size in (h, width))
    ids = torch.zeros(tokens, 1, device="npu", dtype=torch.int32)
    probs = torch.full((tokens, 1), 0.5 if weighted else 1., device="npu", requires_grad=True)
    activation = None if linear is None else SiTUGLUParameters(beta=beta, linear_beta=linear)
    with closing(MegaMoeExperts(
            hidden_size=h, intermediate_size=width, num_experts=2, top_k=1, preset=None,
            precision="mxfp8", activation=activation,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=weighted),
            recompute_options=MegaMoeRecomputeOptions(activation=replay),
            tuning_options=MegaMoeTuningOptions(dispatch_mode="push"))) as layer:
        y, dx, dp, dw1, dw2 = _outputs_and_grads(
            layer, x.npu().requires_grad_(), ids, probs, dy.npu(), None, weights)
        assert not dw1[1].count_nonzero().item() and not dw2[1].count_nonzero().item()
        actual = (y, dx, dp, dw1[0], dw2[0])
        for name, value, target in zip(_ROUTED_NAMES, actual, expected, strict=True):
            # These fixed samples are exact except for reassociation in the dP reduction.
            tol = 1.e-5 if name == "dprobs" else 0.0
            torch.testing.assert_close(value.detach().float().cpu(), target, rtol=tol, atol=0.0,
                                       msg=lambda error, key=name: (
                                           f"{key}, I={width}, T={tokens}, beta={beta}, "
                                           f"linear_beta={linear} {error}"))


def test_mxfp8_swiglu_clamp_gradient():
    """Identity projections expose dGate and dUp at the end of a full 32-row group."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import mxfp8_test_device_supported, write_evidence

    torch.npu.set_device(0)
    if not mxfp8_test_device_supported():
        return
    tokens, width, limit = 33, 256, 3.0
    hidden = width * 2
    rng = torch.Generator().manual_seed(615 + tokens)
    x = (torch.randint(-16, 17, (tokens, hidden), generator=rng) / 2.).bfloat16()
    dy = (torch.randint(-4, 5, x.shape, generator=rng) / 4.).bfloat16()
    gate, up = x.chunk(2, dim=-1)
    # Use strict inequalities to avoid assuming a derivative at the clamp boundary.
    clipped = torch.cat((gate > limit, up.abs() > limit), dim=-1)
    ids = torch.zeros(tokens, 1, device="npu", dtype=torch.int32)
    probs = torch.ones(tokens, 1, device="npu", requires_grad=True)
    weights = tuple(_weight_root(torch.eye(hidden)[:size].repeat(2, 1, 1).bfloat16().npu(), torch.bfloat16)
                    for size in (hidden, width))
    with closing(MegaMoeExperts(
            hidden_size=hidden, intermediate_size=width, num_experts=2, top_k=1, preset=None,
            precision="mxfp8", activation=SwiGLUParameters(clamp_limit=limit),
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=False),
            tuning_options=MegaMoeTuningOptions(dispatch_mode="push"))) as layer:
        result = _outputs_and_grads(layer, x.npu().requires_grad_(), ids, probs, dy.npu(), None, weights)
    dx = result[1].detach().cpu()
    assert dx.isfinite().all() and dx[~clipped].count_nonzero()
    assert not dx[clipped].count_nonzero(), (dx.ne(0) & clipped).nonzero()[:8]
    write_evidence({"clipped_swiglu_gradient": True})


def test_mxfp8_situglu():
    """Compare the fused activation and both gradient axes against independent autograd."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import mxfp8_test_device_supported, write_evidence

    torch.npu.set_device(0)
    if not mxfp8_test_device_supported():
        return
    cases = [(128, 25., False, False), (128, 25., True, False), (128, 0., True, False),
             (192, 25., True, False), (384, 25., True, False), (256, 25., True, True),
             (128, None, True, False)]
    # A partial row tile with a full column tile previously zeroed row 47, columns 240:244.
    cases.append((256, 25., False, False, 63))
    # The bound is normal FP32, but squaring it before differentiating underflows.
    cases.append((128, 1.e-30, True, False))
    # At |up / linear_beta| < 1e-8, a naive exponential tanh would erase the up branch.
    cases.append((128, 1.e10, True, True))
    # Change only gate beta in the 128-wide routed replay case to catch a hard-coded Kimi bound.
    cases.append((128, 25., True, False, 65, 2.))
    for case in cases:
        _check_situ_boundaries(*case)

    # Cross both the 64-row and 256-column tile boundaries. Repeated rows can hide a wrong stride.
    tokens, width = 97, 320
    rng = torch.Generator().manual_seed(47320)
    x = torch.randint(1, 3, (tokens, 2 * width), generator=rng).bfloat16()
    dy = torch.randint(1, 3, x.shape, generator=rng).bfloat16()
    tails = []
    for replay in (False, True):
        _check_situ_identity(x, dy, linear=25., replay=replay, weighted=False)
        tails.append((tokens, width, replay))
    write_evidence({"mxfp8_situglu": cases, "tail_tiles": tails})


def test_mxfp8_selective_oracle():
    """Compare pre-FC2 and selective replay with independent CANN operation composition."""
    # pylint: disable-next=import-outside-toplevel
    from types import SimpleNamespace
    # Keep the distributed test helper out of the standalone replay entry point.
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import mxfp8_test_device_supported, write_evidence

    torch.npu.set_device(0)
    if not mxfp8_test_device_supported():
        return
    reports = []
    for weighted, permute, activation, shared in (
        (False, False, False, False), (True, False, False, False),
        (False, True, True, True), (True, True, True, True),
    ):
        args = SimpleNamespace(case="routed-shared", device=0, tokens=128, partial_weight_grad_dtype='float32',
                               schedule='all', lookahead=8, output=None,
                               apply_probs_before_fc2=weighted, recompute_permute=permute,
                               recompute_activation=activation, recompute_shared_full=shared,
                               allow_fp32_reduction_roundoff=True,
                               cold_experts=0, poison_weight_gradients=False)
        code = _run(args)
        if code:
            raise AssertionError(f'MX selective CANN oracle mismatch: {vars(args)}')
        reports.append({'before_fc2': weighted, 'permute': permute, 'activation': activation,
                        'shared_full': shared, 'passed': True})
    # Cover uneven tokens, a non-power-of-two vector count and a row wider than the input queue.
    for tokens, width in ((513, 128), (129, 1792), (65, 9216)):
        _check_expert_order(tokens, width)
    _check_expert_order(257, 128, hidden=12288)
    # Top-8 reaches four source routes per AIV at ceil(AIV count / 2) tokens.
    cores = torch.npu.get_device_limit(0)["vector_core_num"]
    _check_expert_order((cores + 1) // 2, 128, hidden=16384)
    _check_expert_order(19, 128, hidden=16384, compare_native=False)
    write_evidence({'mxfp8_selective_oracle': reports, 'expert_order_fp32': True})


def _check_token_wave_trace(trace, capture_mode, split, rank):
    """Verify all capture modes against the same bitwise training workload."""
    directory = Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"]).parent
    data = trace.export_chrome_trace(directory / f"{capture_mode}{split}-rank{rank}.json")
    info = data["megaKernelCycleTrace"]
    assert info["captureMode"] == capture_mode
    assert info["profilingFences"] == (capture_mode == "task")
    assert info["droppedRecordCount"] == 0
    events = [event["args"] for event in data["traceEvents"] if event["ph"] == "X"]
    for direction in ("forward", "backward"):
        phase = [args for args in events if args["direction"] == direction]
        if capture_mode == "wave":
            kinds = {"submit", "fix_observed"}
            if direction == "backward":
                kinds.add("complete")
            assert kinds <= {args.get("end_kind") for args in phase}
        else:
            assert {args["m_block_in_tile"] for args in phase if "m_block_in_tile" in args} == {0, 1}


def _run_wave_capture_cases(layer, inputs, roots, split, rank, expected):
    """Compare the configured Wave schedule with the unprofiled reference."""
    for step, args in enumerate(inputs):
        modes = {256: ("wave",), 512: ("task", "task_unfenced")}.get(split, ()) if step == 1 else ()
        for capture_mode in modes or (None,):
            capture = mega_kernel_profile(capture_mode=capture_mode) if capture_mode else nullcontext()
            with capture as trace:
                result = _outputs_and_grads(layer, *args, roots)
            if split is None:
                expected.append(tuple(tensor.detach().cpu() for tensor in result))
            else:
                checks = [compare_bytes(name, actual, baseline) for name, actual, baseline in
                          zip(_ROUTED_NAMES, result, expected[step], strict=True)]
                assert all(check["bitwise"] for check in checks), (rank, split, step, capture_mode, checks)
            if trace is not None:
                _check_token_wave_trace(trace, capture_mode, split, rank)


def test_mxfp8_token_wave():
    """Keep exact outputs and gradients across grow, shrink, and empty-source calls."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=device)
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        assert ep == 8
        if query_npu_arch(local_rank) != 3510:
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        torch.npu.manual_seed(5587 + rank)
        h, width = 7168, 3072
        roots = tuple(_weight_root(torch.randn(shape, dtype=torch.bfloat16, device=device).mul_(0.02), torch.float32)
                      for shape in ((2, h, 2 * width), (2, width, h)))
        inputs = []
        for step, tokens in enumerate((512, 896 - rank * 71, 0 if rank == ep - 1 else 129 + rank * 3)):
            x = torch.randn(tokens, h, dtype=torch.bfloat16, device=device).mul_(0.2).requires_grad_()
            dy = torch.randn_like(x).mul_(0.1)
            probs = torch.rand(tokens, 2, device=device).requires_grad_()
            sequence = torch.arange(tokens * 2) + rank
            # Balanced experts, two ragged experts, then an empty expert and source rank.
            if step == 0:
                ids = sequence % (2 * ep)
            else:
                ids = 2 * (sequence % ep)
                if step == 1:
                    ids += ((sequence // ep + rank) % 3 == 0).long()
            ids = ids.reshape(-1, 2)
            counts = torch.bincount(ids.flatten(), minlength=2 * ep)
            inputs.append((x, ids.to(device=device, dtype=torch.int32), probs, dy, counts.to(device)))

        expected = []
        for split in (None, 256, 512):
            scheduler = MegaMoeSchedulerOptions(policy="token_wave") if split is not None else None
            layer = MegaMoeExperts(
                hidden_size=h, intermediate_size=width, num_experts=2 * ep, top_k=2, precision="mxfp8",
                ep_group=dist.group.WORLD, tuning_options=MegaMoeTuningOptions(
                    dispatch_mode="pull", dispatch_split=128, combine_split=128,
                    scheduler=scheduler, compute_split=split),
            )
            try:
                _run_wave_capture_cases(layer, inputs, roots, split, rank, expected)
            finally:
                layer.close()
        write_evidence({"rank": rank, "status": "passed"})
    finally:
        dist.destroy_process_group()


def _roundtrip_input_rows(x):
    """Decode the CANN row representation independently of the replay kernel."""
    row, scale, _, _ = _quantize(x.detach())
    blocks = row.cpu().float().reshape(*x.shape[:-1], -1, 32)
    exponents = scale.cpu().float().reshape(*blocks.shape[:-1], 1) - 127
    return (blocks * torch.exp2(exponents)).reshape_as(x).to(x).requires_grad_()


def test_mxfp8_token_wave_indexed_push():
    """Compare the complete indexed Push combination against the expert policy."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import start_shmem_lifetime, write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=device)
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        assert ep == 8
        if query_npu_arch(local_rank) != 3510:
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        start_shmem_lifetime()
        tokens, hidden, width, shared_width, local_experts, top_k = 4096, 2304, 2560, 2304, 8, 6
        rng = torch.Generator().manual_seed(5587 + rank)

        def sample(shape: tuple[int, ...], scale: float) -> torch.Tensor:
            """Draw a scaled BF16 tensor from the replay generator."""
            return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=torch.bfloat16)

        x = sample((tokens, hidden), 0.25).requires_grad_()
        dy = sample(x.shape, 0.25)
        shapes = ((local_experts, hidden, 2 * width), (local_experts, width, hidden),
                  (2 * shared_width, hidden), (hidden, shared_width))
        weights = tuple(_weight_root(sample(shape, 0.02), torch.bfloat16) for shape in shapes)
        probs = sample((tokens, top_k), 0.5).float().softmax(-1).requires_grad_()
        num_experts = local_experts * ep
        ids = (torch.arange(tokens * top_k) + rank * local_experts) % num_experts
        counts = torch.bincount(ids, minlength=num_experts).to(device=device, dtype=torch.int32)
        ids = ids.view(tokens, top_k).to(device)
        cases = []
        for backward_dtype in ("bf16", "mxfp8"):
            reference_dw1 = None
            results = []
            for policy, split, replay in (("two_expert_pipeline", None, "bf16"), ("token_wave", 256, "bf16"),
                                          ("token_wave", 256, "mxfp8"), ("two_expert_pipeline", None, None)):
                scheduler = MegaMoeSchedulerOptions(
                    policy=policy, queue_ready_lookahead=8,
                    priority=MegaMoePriorityOptions(shared={"forward": "down", "backward": "dx"}, routed=True),
                )
                with closing(MegaMoeExperts(
                    hidden_size=hidden, intermediate_size=width, num_experts=num_experts, top_k=top_k,
                    precision="mxfp8", ep_group=dist.group.WORLD, shared_intermediate_size=shared_width,
                    numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32",
                                                          apply_probs_before_fc2=True, token_reduction="default"),
                    recompute_options=MegaMoeRecomputeOptions(permute=replay is not None, activation=True),
                    tuning_options=MegaMoeTuningOptions(
                        dispatch_mode="push", route_mode="bounded_device", dispatch_split=128,
                        combine_split=128, compute_split=split,
                        forward_dispatch_dtype="mxfp8", backward_dispatch_dtype=backward_dtype,
                        input_replay_dtype=replay or "bf16", scheduler=scheduler),
                )) as layer:
                    values = _outputs_and_grads(layer, x, ids, probs, dy, counts, weights[:2], weights[2:])
                    if policy == "two_expert_pipeline" and replay is not None:
                        rounded = _roundtrip_input_rows(x)
                        reference_dw1 = _outputs_and_grads(
                            layer, rounded, ids, probs, dy, counts, weights[:2], weights[2:])[3].cpu()
                    with torch.no_grad():
                        output = layer(x, ids, probs, tokens_per_expert=counts, expert_weights=weights[:2],
                                       shared_expert_weights=weights[2:])
                    results.append(tuple(value.detach().cpu() for value in (*values, output)))
            expected, actual, low, saved = results
            checks = _compare_outputs(actual[:-1], expected[:-1])
            checks.append(compare_bytes("no_grad", actual[-1], expected[-1]))
            assert reference_dw1 is not None
            reference = (*expected[:3], reference_dw1, *expected[4:])
            for mode, values in (("replay", low), ("saved", saved)):
                checks.extend(compare_bytes(mode + "_" + name, value, ref)
                              for name, value, ref in zip((*_OUTPUT_NAMES, "no_grad"), values, reference, strict=True))
            assert all(check["bitwise"] for check in checks), (rank, backward_dtype, checks)
            cases.append({"backward_dispatch_dtype": backward_dtype, "checks": checks})
        write_evidence({"rank": rank, "status": "passed", "cases": cases})
    finally:
        dist.destroy_process_group()


def _external_gradients_and_offload(device):
    """Track per-call gradient destinations and asynchronously round-trip the activation."""
    move_stream = torch.npu.Stream(device=device)
    publications = []
    restore_count = []

    def provide(roots: tuple[torch.Tensor, ...]) -> tuple[tuple[torch.Tensor, ...], int, Callable[[], None]]:
        """Return new FP32 destinations and publish their completion event."""
        destinations = tuple(torch.full_like(root, float("nan"), dtype=torch.float32) for root in roots)

        def commit() -> None:
            """Record completion after writing every destination."""
            completion = torch.npu.Event()
            completion.record()
            publications.append((completion, destinations))

        return destinations, 0, commit

    def offload(tensor: torch.Tensor) -> Callable[[], torch.Tensor]:
        """Copy the routed FC1 output to pinned host memory."""
        host = torch.empty_like(tensor, device="cpu", pin_memory=True)
        move_stream.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(move_stream):
            host.copy_(tensor, non_blocking=True)
            tensor.record_stream(move_stream)
            copied = torch.npu.Event()
            copied.record()

        def restore() -> torch.Tensor:
            """Reload the activation after the host copy completes."""
            torch.npu.current_stream(device).wait_event(copied)
            restore_count.append(True)
            return host.to(device=device, non_blocking=True)

        return restore

    return provide, offload, publications, restore_count


def test_mxfp8_framework_callbacks() -> None:
    """Check four external dW buffers across microbatches, streams, and repeated backward."""
    # pylint: disable-next=import-outside-toplevel
    from tests.common.multicore._mega_moe_utils import start_shmem_lifetime, write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=device)
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        assert ep == 2
        if query_npu_arch(local_rank) != 3510:
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        start_shmem_lifetime()
        torch.npu.manual_seed(5587 + rank)
        hidden, width, local_experts, top_k = 512, 128, 4, 2
        num_experts = local_experts * ep
        shapes = ((local_experts, hidden, width * 2), (local_experts, width, hidden),
                  (width * 2, hidden), (hidden, width))
        weights = tuple(_weight_root(torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.02),
                                     torch.float32) for shape in shapes)
        provide, offload, publications, restores = _external_gradients_and_offload(device)
        caller_stream = torch.npu.current_stream(device)
        forward_stream = torch.npu.Stream(device=device)
        backward_stream = torch.npu.Stream(device=device)
        with closing(MegaMoeExperts(
            hidden_size=hidden, intermediate_size=width, num_experts=num_experts, top_k=top_k,
            precision="mxfp8", ep_group=dist.group.WORLD, shared_intermediate_size=width,
            numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32"),
        )) as layer:
            inputs, references = [], []
            for tokens in (128, 257):
                x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device).mul_(0.1).requires_grad_()
                p = torch.rand((tokens, top_k), device=device).requires_grad_()
                dy = torch.randn_like(x).mul_(0.05)
                ids = (torch.arange(tokens * top_k, device=device) % num_experts).reshape(tokens, top_k)
                references.append(_outputs_and_grads(layer, x, ids, p, dy, None, weights[:2], weights[2:]))
                inputs.append((x, p, ids, dy))
            forward_stream.wait_stream(caller_stream)
            with torch.npu.stream(forward_stream):
                outputs = [layer(x, ids, p, expert_weights=weights[:2], shared_expert_weights=weights[2:],
                                 weight_grad_buffers=provide, routed_up_offload=offload) for x, p, ids, _ in inputs]
            backward_stream.wait_stream(forward_stream)
            for index, keep in ((1, True), (0, False), (1, False)):
                x, p, _, dy = inputs[index]
                with torch.npu.stream(backward_stream):
                    dx, dp, *dw = torch.autograd.grad(outputs[index], (x, p, *weights), dy,
                                                      allow_unused=True, retain_graph=keep)
                assert all(grad is None for grad in dw)
                event, destinations = publications[-1]
                caller_stream.wait_event(event)
                caller_stream.wait_stream(backward_stream)
                checks = _compare_outputs((outputs[index], dx, dp, *destinations), references[index])
                assert all(check["bitwise"] for check in checks), (index, keep, checks)
            assert len(publications) == 3 and len(restores) == 2
        write_evidence({"rank": rank, "status": "passed", "gradient_publications": len(publications),
                        "activation_restores": len(restores)})
    finally:
        dist.destroy_process_group()


def main() -> int:
    """Run the requested standalone replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poison-weight-gradients', action='store_true')
    parser.add_argument('--cold-experts', type=int, choices=(0, 8), default=0)
    parser.add_argument("--case", choices=("routed-shared", "shared-swiglu", "shared-streamk"), default="routed-shared")
    parser.add_argument('--allow-fp32-reduction-roundoff', action='store_true')
    parser.add_argument('--apply-probs-before-fc2', action='store_true')
    parser.add_argument('--recompute-permute', action='store_true')
    parser.add_argument('--recompute-activation', action='store_true')
    parser.add_argument('--recompute-shared-full', action='store_true')
    parser.add_argument("--device", type=int, default=0, help="Visible device index on NPU_ARCH=3510.")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--partial-weight-grad-dtype", choices=("native", "float32"), default="float32")
    parser.add_argument("--schedule", choices=("tail", "quant", "prefix", "all"))
    parser.add_argument("--lookahead", type=int)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    args = parser.parse_args()
    if args.case != "routed-shared" and any((args.cold_experts, args.poison_weight_gradients)):
        parser.error("cold/poison regression uses --case routed-shared")
    if args.case != "routed-shared" and any((args.apply_probs_before_fc2, args.recompute_permute,
                                     args.recompute_activation, args.recompute_shared_full)):
        parser.error("probability migration and selective replay use --case routed-shared")
    if args.case != "routed-shared" and (args.tokens is not None or args.partial_weight_grad_dtype != "float32"):
        parser.error("shared regression cases use fixed token counts and FP32 partial weight gradients")
    if args.tokens is None:
        args.tokens = 255 if args.case == "shared-streamk" else 4096
    if args.schedule is None:
        args.schedule = "all" if args.case == "shared-swiglu" else "tail"
    if args.lookahead is None:
        args.lookahead = 8 if args.case == "shared-swiglu" else 1
    if args.tokens <= 0:
        parser.error("--tokens must be positive")
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend950 MXFP8 PanGu MoE bitwise replay using only HyperMulticore and CANN."""

import argparse
import json
import os
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions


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


def compare_bytes(name, actual, expected):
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


def _native_routed(x, ids, probs, dy, counts, weights, grad_dtype, *,
                   include_no_grad=False, apply_probs_before_fc2=False):
    # EP1 still exercises PanGu's token permutation and probability-weighted combine.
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
        from hyper_multicore.torch import ops as utilities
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
        dp = result[4].index_select(0, order.long()).reshape_as(probs)
    else:
        du = _swiglu_grad(up, da, group)
    dx_tokens = _matmul(du, w1, "NT", group=group)
    result = {
        "output": output,
        "dx": torch_npu.npu_moe_token_permute_grad(x, dx_tokens, ids, order, False),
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
    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    if not device_name.startswith("Ascend950"):
        raise RuntimeError(f"This replay requires Ascend950, found {device_name}.")
    import cann_ops_nn  # pylint: disable=unused-import
    from hyper_multicore.diagnostics.profiler import mega_kernel_profile

    device = torch.device("npu", args.device)
    bf16, fp32 = torch.bfloat16, torch.float32
    tokens, experts = args.tokens, 8 + args.cold_experts
    hidden, width, shared_width, top_k = {
        "pangu": (3584, 1280, 1280, 8),
        "shared-swiglu": (7168, 2560, 2560, 8),
        "shared-streamk": (11008, 1280, 2048, 2),
    }[args.case]
    swiglu_case = args.case == "shared-swiglu"
    streamk_case = args.case == "shared-streamk"
    grad_dtype = bf16 if args.partial_weight_grad_dtype == "native" else fp32
    rng = torch.Generator().manual_seed(5587)

    def sample(shape, scale):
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
    options = dict(
        hidden_size=hidden, intermediate_size=width, num_experts=experts, top_k=top_k,
        precision="mxfp8",
        numerics_options=MegaMoeNumericsOptions(
            partial_weight_grad_dtype=args.partial_weight_grad_dtype,
            apply_probs_before_fc2=args.apply_probs_before_fc2,
        ),
        recompute_options=MegaMoeRecomputeOptions(
            permute=args.recompute_permute, activation=args.recompute_activation,
            shared_full=args.recompute_shared_full,
        ),
    )
    transport = dict(dispatch_mode="pull", dispatch_split=4096, combine_split=4096)
    if args.case != "pangu":
        with closing(MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(**transport))) as routed_layer:
            routed_output = _run_megamoe(routed_layer, x, ids, probs, dy, counts, routed_roots,
                                         include_no_grad=swiglu_case)
            split = _combine_paths(routed_output, native_shared)
    scheduler = MegaMoeSchedulerOptions(queue_ready_lookahead=args.lookahead, prioritize_shared=priority)
    fused_layer = MegaMoeExperts(**options, shared_intermediate_size=shared_width,
                                tuning_options=MegaMoeTuningOptions(**transport, scheduler=scheduler))
    with closing(fused_layer), (mega_kernel_profile() if streamk_case else nullcontext()) as trace:
        with _poison_routed_weight_gradients(args.poison_weight_gradients, routed_roots) as poisoned:
            fused = _run_megamoe(fused_layer, x, ids, probs, dy, counts, routed_roots, shared,
                                 include_no_grad=swiglu_case)

    pairs = {}
    if not streamk_case:
        pairs["megamoe_fused_shared_vs_native"] = (fused, native)
    if args.case != "pangu":
        pairs["megamoe_fused_shared_vs_split"] = (fused, split)
    if swiglu_case:
        pairs["megamoe_routed_native_shared_vs_native"] = (split, native)
    comparisons = {
        name: [compare_bytes(tensor, actual[tensor], reference) for tensor, reference in expected.items()]
        for name, (actual, expected) in pairs.items()
    }
    verdict = "megamoe_fused_shared_vs_native" if args.case == "pangu" else "megamoe_fused_shared_vs_split"
    results = comparisons[verdict]
    numerical_passed = all(item["bitwise"] for item in results)
    if args.allow_fp32_reduction_roundoff:
        actual, expected = pairs[verdict]
        for name, reference in expected.items():
            value = actual[name]
            tolerance = 3e-5 if value.dtype == torch.float32 else 0
            torch.testing.assert_close(value, reference, rtol=tolerance,
                                       atol=1e-5 if tolerance else 0, msg=name)
        numerical_passed = True

    report = {
        "poisoned_weight_gradients": len(poisoned), "cold_experts": args.cold_experts,
        "device": device_name, "seed": 5587, "ep": 1, "tokens": tokens,
        "hidden": hidden, "intermediate": width, "experts": experts, "top_k": top_k,
        "partial_weight_grad_dtype": args.partial_weight_grad_dtype, "schedule": args.schedule,
        "before_fc2": args.apply_probs_before_fc2, "permute_recompute": args.recompute_permute,
        "activation_recompute": args.recompute_activation, "shared_full_recompute": args.recompute_shared_full,
        "numerical_passed": numerical_passed,
        "fp32_reduction_tolerance": [3e-5, 1e-5] if args.allow_fp32_reduction_roundoff else [0, 0],
        "bitwise": all(item["bitwise"] for item in results),
        "tensors": results,
    }
    if args.case != "pangu":
        report.update(case=args.case, shared_intermediate=shared_width, verdict=verdict, comparisons=comparisons)
    if trace is not None:
        with TemporaryDirectory() as directory:
            report["stages"] = _streamk_stages(trace, Path(directory) / "streamk.json")
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report["numerical_passed"] else 1


def _streamk_routes(tokens, rank, device):
    ids = ((torch.arange(tokens * 2) + rank * 3) % 8).reshape(-1, 2)
    counts = torch.bincount(ids.flatten(), minlength=8)
    return (ids.to(device=device, dtype=torch.int32), counts.to(device=device, dtype=torch.int32))


def _streamk_token_case(tail, prioritized, roots, shared, tokens, *, trace_path=None, recover_tiler_failure=False):
    rank, device = dist.get_rank(), roots[0].device
    x = torch.randn((tokens, 11008), device=device, dtype=torch.bfloat16).mul_(0.1).requires_grad_()
    dy = torch.randn_like(x).mul_(0.1)
    probs = torch.randn((tokens, 2), device=device).softmax(-1).requires_grad_()
    ids, counts = _streamk_routes(tokens, rank, device)
    from hyper_multicore.diagnostics.profiler import mega_kernel_profile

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
    import pytest

    from hyper_multicore.tasks import bmm_mxfp8

    rank, device = dist.get_rank(), roots[0].device
    hidden = torch.zeros((255, 11008), device=device, dtype=torch.bfloat16)
    ids, counts = _streamk_routes(255, rank, device)
    probs = torch.ones((255, 2), device=device)
    bmm_mxfp8.make_mx_bmm_tiling.cache_clear()
    failure = patch.object(bmm_mxfp8, "_native_tiling", side_effect=AttributeError("missing DoOpTilingForCompile"))
    with (failure if rank == 0 else nullcontext()):
        with pytest.raises(ValueError, match=r"Shared expert tiling failed on EP ranks \[0\]") as caught:
            layer(hidden, ids, probs, expert_weights=roots, shared_expert_weights=shared, tokens_per_expert=counts)
    assert ("missing DoOpTilingForCompile" in str(caught.value)) == (rank == 0)
    if rank == 0:
        assert "Shared expert up (NT, (255, 4096, 11008))" in str(caught.value)
    # Peers can finish local tiling before receiving the failure. Retry cold on every rank.
    bmm_mxfp8.make_mx_bmm_tiling.cache_clear()


def test_mxfp8_shared_streamk():
    """Run one dynamic EP2 layer through Stream-K, an empty rank and recovery."""
    from tests.common.multicore._mega_moe_utils import start_shmem_lifetime, write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=torch.device("npu", local_rank))
    try:
        rank, device = dist.get_rank(), torch.device("npu", local_rank)
        assert dist.get_world_size() == 2
        if not torch.npu.get_device_name(local_rank).startswith("Ascend950"):
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        torch.npu.manual_seed(5587 + rank)
        dispatch = os.environ["HP_DYNAMIC_DISPATCH"]
        evidence = Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"]).parent

        def sample_weight(shape):
            return torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.02)

        roots = tuple(_weight_root(sample_weight(shape), torch.float32)
                      for shape in ((4, 11008, 2560), (4, 1280, 11008)))
        reports = []
        for precision in ("float32", "native"):
            start_shmem_lifetime()
            dtype = torch.float32 if precision == "float32" else torch.bfloat16
            shared = tuple(_weight_root(sample_weight(shape), dtype) for shape in ((4096, 11008), (11008, 2048)))
            options = dict(hidden_size=11008, intermediate_size=1280, num_experts=8, top_k=2,
                           precision="mxfp8", ep_group=dist.group.WORLD, shared_intermediate_size=2048,
                           numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype=precision))
            tail = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(
                dispatch_mode=dispatch, scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=0)))
            prioritized = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(
                dispatch_mode=dispatch, scheduler=MegaMoeSchedulerOptions(
                    queue_ready_lookahead=0, prioritize_shared={"forward": "up", "backward": "da"})))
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


def test_mxfp8_selective_oracle():
    """Compare pre-FC2 and selective replay with independent CANN operation composition."""
    from types import SimpleNamespace
    from tests.common.multicore._mega_moe_utils import write_evidence
    reports = []
    for weighted, permute, activation, shared in (
        (False, False, False, False), (True, False, False, False),
        (False, True, True, True), (True, True, True, True),
    ):
        args = SimpleNamespace(case="pangu", device=0, tokens=128, partial_weight_grad_dtype='float32',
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
    write_evidence({'mxfp8_selective_oracle': reports})


def test_mxfp8_token_wave():
    """Keep exact outputs and gradients across grow, shrink, and empty-source calls."""
    from hyper_multicore.diagnostics.profiler import mega_kernel_profile
    from tests.common.multicore._mega_moe_utils import write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=device)
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        assert ep == 8
        if not torch.npu.get_device_name(local_rank).startswith("Ascend950"):
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        torch.npu.manual_seed(5587 + rank)
        h, width = 7168, 3072
        dual_qp = int(os.environ["HYPER_MULTICORE_SHMEM_UDMA_QP_NUM"]) > 1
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
        for split in ((None, 256, 512) if dual_qp else (None, 512)):
            scheduler = MegaMoeSchedulerOptions(policy="token_wave") if split is not None else None
            layer = MegaMoeExperts(
                hidden_size=h, intermediate_size=width, num_experts=2 * ep, top_k=2, precision="mxfp8",
                ep_group=dist.group.WORLD, tuning_options=MegaMoeTuningOptions(
                    dispatch_mode="pull", scheduler=scheduler, compute_split=split, udma_dual_qp=dual_qp),
            )
            try:
                for step, args in enumerate(inputs):
                    granularity = "wave" if dual_qp else "task"
                    capture = mega_kernel_profile(granularity=granularity) if split and step == 1 else nullcontext()
                    with capture as trace:
                        result = _outputs_and_grads(layer, *args, roots)
                    if split is None:
                        expected.append(tuple(tensor.detach().cpu() for tensor in result))
                    else:
                        checks = [compare_bytes(name, actual, baseline) for name, actual, baseline in
                                  zip(_OUTPUT_NAMES[:5], result, expected[step], strict=True)]
                        assert all(check["bitwise"] for check in checks), (rank, split, step, checks)
                    if trace is not None:
                        trace_path = (Path(os.environ["HP_MEGA_MOE_LEVEL1_RESULT"]).parent /
                                      f"{granularity}{split}-rank{rank}.json")
                        data = trace.export_chrome_trace(trace_path)
                        assert data["megaKernelCycleTrace"]["droppedRecordCount"] == 0
                        events = [event["args"] for event in data["traceEvents"] if event["ph"] == "X"]
                        for direction in ("forward", "backward"):
                            phase = [args for args in events if args["direction"] == direction]
                            if dual_qp:
                                kinds = {"submit", "fix_observed"}
                                if direction == "backward":
                                    kinds.add("complete")
                                assert kinds <= {args.get("end_kind") for args in phase}
                            else:
                                assert {args["m_block_in_tile"] for args in phase if "m_block_in_tile" in args} == {0, 1}
            finally:
                layer.close()
        write_evidence({"rank": rank, "status": "passed"})
    finally:
        dist.destroy_process_group()


def test_mxfp8_token_wave_indexed_push():
    """Compare the complete indexed Push combination against the expert policy."""
    from tests.common.multicore._mega_moe_utils import start_shmem_lifetime, write_evidence

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=device)
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        assert ep == 8
        if not torch.npu.get_device_name(local_rank).startswith("Ascend950"):
            write_evidence({"rank": rank, "status": "unsupported"})
            return
        start_shmem_lifetime()
        tokens, hidden, width, shared_width, local_experts, top_k = 4096, 2304, 2560, 2304, 8, 6
        rng = torch.Generator().manual_seed(5587 + rank)

        def sample(shape, scale):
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
        results = []
        for policy, split, lookahead in (("two_expert_pipeline", None, 8), ("token_wave", 256, None)):
            scheduler = MegaMoeSchedulerOptions(policy=policy, queue_ready_lookahead=lookahead, prioritize_routed=True,
                                                prioritize_shared={"forward": "down", "backward": "dx"})
            with closing(MegaMoeExperts(
                hidden_size=hidden, intermediate_size=width, num_experts=num_experts, top_k=top_k,
                precision="mxfp8", ep_group=dist.group.WORLD, shared_intermediate_size=shared_width,
                numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32",
                                                      apply_probs_before_fc2=True),
                recompute_options=MegaMoeRecomputeOptions(permute=True, activation=True),
                tuning_options=MegaMoeTuningOptions(
                    dispatch_mode="push", dispatch_split=128, combine_split=128, compute_split=split,
                    udma_dual_qp=True, pair_peer_puts=False, forward_dispatch_dtype="mxfp8",
                    fuse_token_permute=True, fuse_token_unpermute=True, fuse_backward_epilogue=True,
                    scheduler=scheduler),
            )) as layer:
                values = _outputs_and_grads(layer, x, ids, probs, dy, counts, weights[:2], weights[2:])
                with torch.no_grad():
                    output = layer(x, ids, probs, tokens_per_expert=counts, expert_weights=weights[:2],
                                   shared_expert_weights=weights[2:])
                results.append(tuple(value.detach().cpu() for value in (*values, output)))

        expected, actual = results
        checks = _compare_outputs(actual[:-1], expected[:-1])
        checks.append(compare_bytes("no_grad", actual[-1], expected[-1]))
        assert all(check["bitwise"] for check in checks), (rank, checks)
        write_evidence({"rank": rank, "status": "passed", "checks": checks})
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poison-weight-gradients', action='store_true')
    parser.add_argument('--cold-experts', type=int, choices=(0, 8), default=0)
    parser.add_argument("--case", choices=("pangu", "shared-swiglu", "shared-streamk"), default="pangu")
    parser.add_argument('--allow-fp32-reduction-roundoff', action='store_true')
    parser.add_argument('--apply-probs-before-fc2', action='store_true')
    parser.add_argument('--recompute-permute', action='store_true')
    parser.add_argument('--recompute-activation', action='store_true')
    parser.add_argument('--recompute-shared-full', action='store_true')
    parser.add_argument("--device", type=int, default=0, help="Visible Ascend950 device index.")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--partial-weight-grad-dtype", choices=("native", "float32"), default="float32")
    parser.add_argument("--schedule", choices=("tail", "quant", "prefix", "all"))
    parser.add_argument("--lookahead", type=int)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    args = parser.parse_args()
    if args.case != "pangu" and any((args.cold_experts, args.poison_weight_gradients)):
        parser.error("cold/poison regression uses --case pangu")
    if args.case != "pangu" and any((args.apply_probs_before_fc2, args.recompute_permute,
                                     args.recompute_activation, args.recompute_shared_full)):
        parser.error("probability migration and selective replay use --case pangu")
    if args.case != "pangu" and (args.tokens is not None or args.partial_weight_grad_dtype != "float32"):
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

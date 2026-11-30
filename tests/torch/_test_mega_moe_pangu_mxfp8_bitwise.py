# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend950 MXFP8 PanGu MoE bitwise replay using only HyperMulticore and CANN."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions


_OUTPUT_NAMES = ("output", "dx", "dprobs", "routed_dw1", "routed_dw2", "shared_dw1", "shared_dw2")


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


def _native_shared(x, dy, shared, grad_dtype):
    w1, w2 = map(_weight_data, shared)
    x_mx = _quantize(x)
    gate_up = _matmul(x_mx, w1, "NT")
    activation = _packed(torch_npu.npu_swiglu_mx_quant_with_dual_axis(gate_up, scale_alg=1))
    output = _matmul(activation, w2, "NT")
    dy_mx = _quantize(dy)
    da = _matmul(dy_mx, w2, "NN")
    du = _packed(torch_npu._npu_swiglu_backward_mx_quant_with_dual_axis(gate_up, da, scale_alg=1))
    dx = _matmul(du, w1, "NN")
    dw1, dw2 = _matmul(du, x_mx, "TN", grad_dtype), _matmul(dy_mx, activation, "TN", grad_dtype)
    return output, dx, dw1, dw2


def _run(args):
    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    if not device_name.startswith("Ascend950"):
        raise RuntimeError(f"This replay requires Ascend950, found {device_name}.")
    import cann_ops_nn  # pylint: disable=unused-import

    device = torch.device("npu", args.device)
    bf16, fp32 = torch.bfloat16, torch.float32
    tokens, hidden, width, experts, top_k = args.tokens, 3584, 1280, 8, 8
    grad_dtype = bf16 if args.partial_weight_grad_dtype == "native" else fp32
    rng = torch.Generator().manual_seed(5587)

    def sample(shape, scale):
        return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=bf16)

    def swiglu(gate_up, group):
        return _packed(torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
            gate_up, weight=None, group_index=group, dst_type=292,
            quant_mode=1, clamp_limit=-1.0, output_origin=False,
        ))

    def swiglu_grad(da, gate_up, group):
        return _packed(torch.ops.cann_ops_nn.swiglu_backward_group_quant_with_dual_axis(
            da, gate_up, weight=None, y_origin=None, group_index=group,
            clamp_limit=-1.0, quant_mode=1, dst_type=36,
        ))

    x = sample((tokens, hidden), 0.25)
    dy = sample((tokens, hidden), 0.125)
    probs = torch.randn((tokens, top_k), generator=rng).softmax(-1).to(device)
    ids = ((torch.arange(tokens)[:, None] + torch.arange(top_k)) % experts).to(device=device, dtype=torch.int32)
    counts = torch.full((experts,), tokens * top_k // experts, device=device, dtype=torch.int64)

    routed_roots = tuple(_weight_root(sample(shape, 0.02), fp32)
                         for shape in ((experts, hidden, 2 * width), (experts, width, hidden)))
    shared = tuple(_weight_root(sample(shape, 0.02), fp32) for shape in ((2 * width, hidden), (hidden, width)))
    routed = tuple(map(_weight_data, routed_roots))

    # EP=1 still exercises PanGu's fused token permutation, grouped MXFP8
    # quantization, split-M/split-K GMM and probability-weighted combine.
    def native_routed():
        group = counts.cumsum(0)
        dispatched, order = torch_npu.npu_moe_token_permute(x, ids)
        input_mx = _quantize(dispatched, group)
        up = _matmul(input_mx, routed[0], "NN", group=group)
        activation = swiglu(up, group)
        down = _matmul(activation, routed[1], "NN", group=group)
        output = torch_npu.npu_moe_token_unpermute(down, order, probs, False, x.shape)
        dy_tokens, dp = torch_npu.npu_moe_token_unpermute_grad(down, dy, order, probs, False, x.shape)
        dy_mx = _quantize(dy_tokens, group)
        da = _matmul(dy_mx, routed[1], "NT", group=group)
        dw2 = _matmul(activation, dy_mx, "TN", grad_dtype, group)
        du = swiglu_grad(da, up, group)
        dx_tokens = _matmul(du, routed[0], "NT", group=group)
        dw1 = _matmul(input_mx, du, "TN", grad_dtype, group)
        dx = torch_npu.npu_moe_token_permute_grad(x, dx_tokens, ids, order, False)
        return output, dx, dp, dw1, dw2

    native_output, native_dx, native_dw1, native_dw2 = _native_shared(x, dy, shared, grad_dtype)
    routed_output, routed_dx, dp, dw1, dw2 = native_routed()
    expected = (routed_output + native_output, routed_dx + native_dx, dp, dw1.float(), dw2.float(),
                native_dw1.float(), native_dw2.float())
    priority = {
        "tail": None,
        "quant": {"forward": "quant_x", "backward": "quant_dy"},
        "prefix": {"forward": "up", "backward": "dw2"},
        "all": {"forward": "down", "backward": "dx"},
    }[args.schedule]
    layer = MegaMoeExperts(
        hidden_size=hidden, intermediate_size=width, num_experts=experts, top_k=top_k,
        precision="mxfp8", shared_intermediate_size=width,
        numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype=args.partial_weight_grad_dtype),
        tuning_options=MegaMoeTuningOptions(
            dispatch_mode="pull", dispatch_split=4096, combine_split=4096,
            scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=args.lookahead, prioritize_shared=priority),
        ),
    )
    try:
        actual = _outputs_and_grads(layer, x.requires_grad_(), ids, probs.requires_grad_(), dy, counts,
                                    routed_roots, shared)
        torch.npu.synchronize()
        results = _compare_outputs(actual, expected)
    finally:
        layer.close()

    report = {
        "device": device_name, "seed": 5587, "ep": 1, "tokens": tokens,
        "hidden": hidden, "intermediate": width, "experts": experts, "top_k": top_k,
        "partial_weight_grad_dtype": args.partial_weight_grad_dtype, "schedule": args.schedule,
        "bitwise": all(item["bitwise"] for item in results),
        "tensors": results,
    }
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report["bitwise"] else 1


def _streamk_routes(tokens, rank, device):
    ids = ((torch.arange(tokens * 2) + rank * 3) % 8).reshape(-1, 2)
    counts = torch.bincount(ids.flatten(), minlength=8)
    return (ids.to(device=device, dtype=torch.int32), counts.to(device=device, dtype=torch.int32))


def _streamk_token_case(fused, routed, roots, shared, tokens, *, trace_path=None):
    rank, device = dist.get_rank(), roots[0].device
    x = torch.randn((tokens, 11008), device=device, dtype=torch.bfloat16).mul_(0.1).requires_grad_()
    dy = torch.randn_like(x).mul_(0.1)
    probs = torch.randn((tokens, 2), device=device).softmax(-1).requires_grad_()
    ids, counts = _streamk_routes(tokens, rank, device)
    routed_output, routed_dx, dp, dw1, dw2 = _outputs_and_grads(routed, x, ids, probs, dy, counts, roots)
    if tokens:
        output, dx, shared_dw1, shared_dw2 = _native_shared(x, dy, shared, shared[0].dtype)
    else:
        output, dx = torch.empty_like(x), torch.empty_like(x)
        shared_dw1, shared_dw2 = (torch.zeros_like(w) for w in shared)
    expected = (routed_output + output, routed_dx + dx, dp, dw1, dw2, shared_dw1, shared_dw2)

    from hyper_multicore.diagnostics.profiler import mega_kernel_profile

    with (mega_kernel_profile() if trace_path else nullcontext()) as trace:
        actual = _outputs_and_grads(fused, x, ids, probs, dy, counts, roots, shared)
    checks = _compare_outputs(actual, expected)
    assert all(check["bitwise"] for check in checks), (rank, tokens, checks)

    stages = []
    if trace is not None:
        data = trace.export_chrome_trace(trace_path)
        assert not data["megaKernelCycleTrace"]["droppedRecordCount"]
        stages = sorted({(event["args"]["direction"], event["args"]["task_stage"])
                         for event in data["traceEvents"] if event.get("ph") == "X"
                         and event.get("args", {}).get("desc_id", 0) >= 0x20000})
        for direction, name in (("forward", "SharedUp"), ("backward", "SharedDa")):
            assert (direction, name + "Partial") in stages and (direction, name + "Reduce") in stages, stages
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
        for priority, precision in ((None, "float32"), ({"forward": "up", "backward": "da"}, "native")):
            start_shmem_lifetime()
            dtype = torch.float32 if precision == "float32" else torch.bfloat16
            shared = tuple(_weight_root(sample_weight(shape), dtype) for shape in ((4096, 11008), (11008, 2048)))
            options = dict(hidden_size=11008, intermediate_size=1280, num_experts=8, top_k=2,
                           precision="mxfp8", ep_group=dist.group.WORLD,
                           numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype=precision))
            routed = MegaMoeExperts(**options, tuning_options=MegaMoeTuningOptions(dispatch_mode=dispatch))
            fused = MegaMoeExperts(**options, shared_intermediate_size=2048,
                                   tuning_options=MegaMoeTuningOptions(
                                       dispatch_mode=dispatch, scheduler=MegaMoeSchedulerOptions(
                                           queue_ready_lookahead=0, prioritize_shared=priority)))
            try:
                cases = []
                for step, tokens in enumerate((255, 0 if rank == 1 else 255, 255)):
                    if step == 2 and priority is None:
                        _verify_tiler_failure(fused, roots, shared)
                    trace = evidence / f"{precision}-rank{rank}.json" if step == 0 else None
                    checks, stages = _streamk_token_case(fused, routed, roots, shared, tokens, trace_path=trace)
                    cases.append({"tokens": tokens, "checks": len(checks), "stages": stages})
                reports.append({"precision": precision, "cases": cases})
            finally:
                fused.close()
                routed.close()
        write_evidence({"rank": rank, "status": "passed", "schedules": reports})
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Visible Ascend950 device index.")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--partial-weight-grad-dtype", choices=("native", "float32"), default="float32")
    parser.add_argument("--schedule", choices=("tail", "quant", "prefix", "all"), default="tail")
    parser.add_argument("--lookahead", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    args = parser.parse_args()
    if args.tokens <= 0:
        parser.error("--tokens must be positive")
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

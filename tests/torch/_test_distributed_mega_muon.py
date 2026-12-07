# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Device coverage for owner routing, symmetric slot reuse and SHMEM lifetime."""
from contextlib import nullcontext
from math import prod
import os

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from hyper_multicore import newton_schulz, shmem
from hyper_multicore.experimental import (
    DistributedMegaMuon, MuonShardPlan, apply_muon_update_, muon_nesterov_step,
)


def test_distributed_mega_muon_peer_puts() -> None:
    """Compare six asynchronous batches to full matrices assembled independently on CPU."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        shapes, dims = ((4 * size, 9), (7, 3 * size), (size, 6, 3)), (0, 1, 0)
        plans = [MuonShardPlan(group, shapes, [(step + i // 2) % size for i in range(3)], dims)
                 for step in range(6)]
        matrices = [[((torch.arange(prod(shape)).view(shape) + step * 13) % 79).bfloat16()
                     for shape in shapes] for step in range(len(plans))]

        def update(x):
            return x + x.reshape(-1)[-1]

        def compute_owned(xs):
            # Keep an input alias alive through a subsequent dispatch.
            return [x if x.dim() == 3 else update(x) for x in xs]

        with pytest.raises(ValueError, match="engine"):
            with DistributedMegaMuon.one_sided(plans, data_engine="invalid"):
                pass
        for engine in ("hccl", "paired", "mte"):
            result = []
            if engine == "paired":
                plans = [MuonShardPlan(group, shapes, [(step + i // 2) % size for i in range(3)],
                                       dims, contiguous_shards=True) for step in range(6)]
            if engine in ("hccl", "paired"):
                workspace = nullcontext(DistributedMegaMuon(group, paired_exchange=engine == "paired"))
            else:
                workspace = DistributedMegaMuon.one_sided(plans, heap_size_bytes=64 << 20, data_engine=engine)
            with workspace as pipeline:
                for plan, xs in zip(plans, matrices):
                    shards = [x.chunk(size, dim)[rank].contiguous().npu() for x, dim in zip(xs, dims)]
                    def apply(updates):
                        result.append([y.clone() for y in updates])

                    if engine == "paired":
                        def prepare(views):
                            for view, shard in zip(views, shards):
                                view.copy_(shard)

                        pipeline.submit_prepacked(plan, shards[0].device, prepare=prepare, compute=compute_owned,
                                                  apply=apply)
                    else:
                        pipeline.submit(plan, shards, compute=compute_owned, apply=apply)
                if engine in ("hccl", "paired"):
                    pipeline.finish()
            assert len(result) == len(matrices)
            for local, xs in zip(result, matrices):
                for y, x, dim in zip(local, xs, dims):
                    expected = x if x.dim() == 3 else update(x)
                    assert torch.equal(y.cpu(), expected.chunk(size, dim)[rank])
            assert shmem.debug_state()["reference_count"] == 0
    finally:
        dist.destroy_process_group()


def _reference_ns(inputs, coefficients, epsilon):
    source = inputs.mT if inputs.size(-2) > inputs.size(-1) else inputs
    x = (source / (source.norm(dim=(-2, -1), keepdim=True) + epsilon)).contiguous()
    for a, b, c in coefficients:
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if inputs.size(-2) > inputs.size(-1) else x


def _check_muon_nesterov_grad_scale():
    """Compare fused scaling with a separate FP32 pass on the same vector kernel."""
    for size, use_output in ((16, False), (3 * 4096 + 16, True)):
        grad = torch.randn(size, device="npu")
        original = grad.clone()
        state = torch.randn_like(grad)
        expected_state = state.clone()
        grad_scale = 0.137
        expected = muon_nesterov_step(grad * grad_scale, expected_state, .92, .83)
        out = torch.empty_like(grad, dtype=torch.bfloat16) if use_output else None
        actual = muon_nesterov_step(grad, state, .92, .83, out=out, grad_scale=grad_scale)
        if out is not None:
            assert actual is out
        torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(grad, original, atol=0, rtol=0)


def _check_muon_update_stream_lifetime():
    """Release external updates after queuing work and recycle current-stream scratch."""
    from hyper_multicore.experimental import apply_muon_update_

    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    checks = []
    for transpose, owned, expert_rows in (
        (False, False, False), (True, False, False), (False, True, False), (False, True, True),
    ):
        source = consumer if owned else producer
        storage_shape = (12, 256, 512) if expert_rows else (512, 512)
        with torch.npu.stream(source):
            update = torch.randn(storage_shape, dtype=torch.bfloat16, device="npu")
            if transpose:
                update = update.mT
            if expert_rows:
                # Exercise repeated vector buffer reuse across padded expert rows.
                update = update.narrow(1, 128, 128)
            snapshot = update.clone()
            ready = torch.npu.Event()
            ready.record(source)
        with torch.npu.stream(consumer):
            consumer.wait_event(ready)
            weight = torch.ones(update.shape, device="npu")
            expected = weight.clone().mul_(.999)
            torch._foreach_add_([expected], [snapshot * 12.8], alpha=-.003)
            apply_muon_update_(weight, update, 12.8, .999, -.003, update_on_current_stream=owned,
                               allow_strided_update=expert_rows)
            checks.append((weight, expected, snapshot))
        del update
        with torch.npu.stream(source):
            torch.empty(storage_shape, dtype=torch.bfloat16, device="npu").fill_(0)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    for value, expected, _ in checks:
        torch.testing.assert_close(value, expected, atol=0, rtol=0)


@torch.no_grad()
def test_mega_muon_a3_kernels():
    """Compare the HY106 tile shapes, owned scratch and writeback with Torch."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.npu.get_device_name().lower() != "ascend910_9382":
        pytest.skip("HY106 tuned shapes and vector kernels require Ascend910_9382")
    torch.manual_seed(34)
    _check_muon_update_stream_lifetime()
    _check_muon_nesterov_grad_scale()
    coefficients = (
        (4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012),
    )
    for shape in ((8, 2816, 4096), (4, 4096, 1408), (8, 4096, 1408)):
        inputs = torch.randn(shape, device="npu", dtype=torch.bfloat16)
        expected = _reference_ns(inputs, coefficients, 1e-7)
        actual = newton_schulz(inputs, coefficients=coefficients, epsilon=1e-7, reuse_input=True)
        assert (actual.data_ptr() == inputs.data_ptr()) == (shape[-2] < shape[-1])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    shape = (2, 64, 128)
    grad, state, weight = (torch.randn(shape, device="npu") for _ in range(3))
    first, second, scale, decay, alpha = 0.92, 0.83, 12.8, 0.99999, -0.003
    expected_state = state.clone().mul_(second).add_(grad)
    expected, = torch._foreach_add([grad], [state], alpha=first)
    expected = expected.mul_(first).add_(grad).bfloat16()
    output = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    update = muon_nesterov_step(grad, state, first, second, out=output)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
    torch.testing.assert_close(update, expected, atol=0, rtol=0)
    expected_weight = weight.clone().mul_(decay)
    torch._foreach_add_([expected_weight], [expected * scale], alpha=alpha)
    strided = torch.empty((2, 2, 64, 128), dtype=torch.bfloat16, device="npu")[:, 1]
    strided.copy_(update)
    apply_muon_update_(weight, strided, scale, decay, alpha,
                       update_on_current_stream=True, allow_strided_update=True)
    torch.testing.assert_close(weight, expected_weight, atol=0, rtol=0)

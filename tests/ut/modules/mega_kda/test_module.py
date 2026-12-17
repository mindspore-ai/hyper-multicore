# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU autograd tests with only the device kernels replaced."""
import gc

import pytest
import torch

from hyper_multicore.modules.mega_kda import module
from hyper_multicore.modules.mega_kda.graph import resolve_schedule_spec
from hyper_multicore.modules.mega_kda.resources import MegaKdaResourcePool


def run_core(pool, batch, heads=2, plan=None):
    width = heads * 128
    spec = resolve_schedule_spec(plan.local_pad_len if plan else 64, heads, 128)
    q = torch.ones(batch * 64, width, requires_grad=True)
    args = [q, q, q, q, torch.ones(batch * 64, heads), q, *[torch.ones(width, 1, 4)] * 3,
            torch.ones(heads), torch.ones(width), torch.ones(128), pool, pool.get(spec, heads * 256), torch.empty(0), spec]
    fn = module._MegaKdaCoreFunction
    if batch > 1:
        args.append(batch)
        fn = module._MegaKdaBatchedStatePassingCoreFunction
    return fn.apply(*args, -5., 1e-5, 0.1, torch.empty(0, dtype=torch.int32), False, plan, None)


def grad_kernel(_grad, *args, **kwargs):
    return (*[torch.ones_like(x) for x in args[:6]], torch.ones(3, args[0].shape[-1], 4),
            *[torch.ones_like(x) for x in args[9:12]])


def fail(*args, **kwargs):
    raise RuntimeError("injected kernel failure")


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(module, "_invoke_kda_fwd_kernel", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "mega_kda_grad_op", grad_kernel)
    owner = MegaKdaResourcePool(torch.device("cpu"))
    yield owner
    owner.release()


@pytest.mark.parametrize("batch", [1, 2])
def test_shared_handle_kept_until_last_backward(pool, batch):
    sibling = MegaKdaResourcePool(torch.device("cpu"))
    try:
        y = run_core(pool, batch)
        with pytest.raises(RuntimeError, match="pending"):
            pool.release()
        y.sum().backward(retain_graph=True)
        with pytest.raises(RuntimeError, match="pending"):
            pool.release()
        y.sum().backward()
        pool.release()
    finally:
        sibling.release()


def test_multiple_shapes_reverse_backward(pool):
    outputs = [run_core(pool, 1, heads) for heads in (2, 4, 6, 8, 10)]
    assert len(pool._shared._cache) == 4
    for y in reversed(outputs):
        y.sum().backward()
    pool.release()


@pytest.mark.parametrize("batch", [1, 2])
def test_abandoned_graph(pool, batch):
    y = run_core(pool, batch)
    del y
    gc.collect()
    pool.release()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("stage", ["forward", "backward"])
def test_launch_failure(pool, batch, stage, monkeypatch):
    monkeypatch.setattr(module, "_invoke_kda_fwd_kernel" if stage == "forward" else "mega_kda_grad_op", fail)
    with pytest.raises(RuntimeError, match="injected"):
        y = run_core(pool, batch)
        y.sum().backward()
    pool.release()


def test_padded_batch_drops_original_activations(pool):
    from hyper_multicore.modules.mega_kda.align import build_chunk_align_plan

    plan = build_chunk_align_plan((0, 17, 64), 64, 0, 1, 64, torch.device("cpu"), align_varlen=True)
    y = run_core(pool, 2, plan=plan)
    assert all(t is None for t in y.grad_fn.saved_tensors[:6])
    assert y.shape == (2, 64, 256)
    y.sum().backward()
    pool.release()


@pytest.mark.parametrize("bound", [-5.5, -5., -6., 0., None])
def test_inference_construction_preserves_placeholder(bound):
    with torch.inference_mode():
        model = module.MegaKda(num_heads=2, gate_lower_bound=bound, device="cpu")
    assert not model._dummy_varlen_meta.is_inference()


@pytest.mark.parametrize("bound", [0.01, float("nan"), float("inf")])
def test_invalid_gate_lower_bound(bound):
    with pytest.raises(ValueError, match="gate_lower_bound"):
        module.MegaKda(num_heads=2, gate_lower_bound=bound, device="cpu")


def test_missing_retention_api_defers_release_until_context_dies(pool, monkeypatch):
    monkeypatch.delattr(torch._C._autograd, "_get_current_graph_task_keep_graph", raising=False)
    y = run_core(pool, 1)
    y.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="pending"):
        pool.release()
    y.sum().backward()
    del y
    gc.collect()
    pool.release()


def test_gate_backward_uses_original_pack_after_padding(pool, monkeypatch):
    """The padded hidden rows feed the kernel, but never the gate weight gradients."""
    size, heads, width = 129, 2, 256
    plan = module.build_chunk_align_plan((0, 63, size), size, 0, 1, 64, torch.device("cpu"), align_varlen=True)
    rows = plan.local_pad_len
    spec = resolve_schedule_spec(rows, heads, 128)
    gen = torch.Generator().manual_seed(85)
    operands = [torch.randn(shape, generator=gen, requires_grad=True)
                for shape in ((size, 8), (4, 8), (width, 4), (heads, 8), (width, 8))]
    hidden, wa, wb, beta, gate = operands
    qkv = [torch.ones(size, width, requires_grad=True) for _ in range(3)]

    def capture(*args, projection, **kwargs):
        assert kwargs["has_varlen"] and projection[0].shape == (rows, 8)
        torch.testing.assert_close(module.gather_unpad_output(projection[0], plan), hidden)
        for t in args[:6]:
            assert t.shape[0] == rows
        for t in args[3:6]:
            t.zero_()
        args[18].fill_(1)

    monkeypatch.setattr(module, "_invoke_kda_fwd_kernel", capture)
    out = module._MegaKdaCoreFunction.apply(
        *qkv, torch.empty(rows, width), torch.empty(rows, heads), torch.empty(rows, width),
        *[torch.ones(width, 1, 4) for _ in range(3)], torch.ones(heads), torch.ones(width), torch.ones(128),
        pool, pool.get(spec), torch.empty(0), spec, -5., 1e-5, 0.1, torch.empty(0, dtype=torch.int32),
        True, plan, None, *operands,
    )
    assert out.shape == (1, size, width)
    grads = torch.autograd.grad(out.sum(), (*qkv, *operands))
    for dx in grads[:3]:
        torch.testing.assert_close(dx, torch.ones_like(dx))
    gates = (hidden @ wa.t() @ wb.t(), hidden @ beta.t(), hidden @ gate.t())
    expected = torch.autograd.grad(sum(g.sum() for g in gates), operands)
    torch.testing.assert_close(grads[3:], expected)

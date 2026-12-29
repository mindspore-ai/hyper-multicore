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
"""CPU autograd tests with only the device kernels replaced."""
from __future__ import annotations

import gc
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from torch._C import _autograd

from hyper_multicore.modules.mega_kda.align import ChunkAlignPlan, build_chunk_align_plan
from hyper_multicore.modules.mega_kda import fla, module
from hyper_multicore.modules.mega_kda.module import _MegaKdaCoreFunction, _MegaKdaBatchedStatePassingCoreFunction
from hyper_multicore.modules.mega_kda.graph import resolve_schedule_spec
from hyper_multicore.modules.mega_kda.resources import MegaKdaResourcePool


def run_core(pool: MegaKdaResourcePool, batch: int, heads: int = 2,
             plan: ChunkAlignPlan | None = None, norm: torch.Tensor | None = None) -> torch.Tensor:
    """Create a graph with a real pool handle and mocked kernels."""
    width = heads * 128
    spec = resolve_schedule_spec(plan.local_pad_len if plan else 64, heads, 128)
    q = torch.ones(batch * 64, width, requires_grad=True)
    args = [q, q, q, q, torch.ones(batch * 64, heads), q, *[torch.ones(width, 1, 4)] * 3,
            torch.ones(heads), torch.ones(width), norm if norm is not None else torch.ones(128),
            pool, pool.get(spec, heads * 256),
            torch.empty(0), spec]
    fn = _MegaKdaCoreFunction
    if batch > 1:
        args.append(batch)
        fn = _MegaKdaBatchedStatePassingCoreFunction
    return fn.apply(*args, -5., 1e-5, 0.1, torch.empty(0, dtype=torch.int32), False, plan, None)


def grad_kernel(grad: torch.Tensor, *args: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, ...]:
    """Return gradients matching the native output layout."""
    del grad, kwargs
    return (*[torch.ones_like(x) for x in args[:6]], torch.ones(3, args[0].shape[-1], 4),
            *[torch.ones_like(x) for x in args[9:12]])


def fail(*args: object, **kwargs: object) -> None:
    """Inject a launch error before the caller releases its graph pin."""
    raise RuntimeError("injected kernel failure")


@pytest.fixture(name="pool")
def buffer_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[MegaKdaResourcePool]:
    """Provide a CPU pool with native launches replaced by test doubles."""
    monkeypatch.setattr(module, "_invoke_kda_fwd_kernel", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "mega_kda_grad_op", grad_kernel)
    owner = MegaKdaResourcePool(torch.device("cpu"))
    yield owner
    owner.release()


@pytest.mark.parametrize("batch", [1, 2])
def test_shared_handle_kept_until_last_backward(pool, batch):
    """Prevent release while a retained graph can run again."""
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
    assert len(pool.cached_buffers) == 4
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
    """Allow the pool to be released after a failed forward or backward launch."""
    monkeypatch.setattr(module, "_invoke_kda_fwd_kernel" if stage == "forward" else "mega_kda_grad_op", fail)
    with pytest.raises(RuntimeError, match="injected"):
        y = run_core(pool, batch)
        y.sum().backward()
    pool.release()


def test_padded_batch_drops_original_activations(pool):
    """Release unpadded inputs once the padded batch is saved for backward."""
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
    assert not model.get_buffer("_dummy_varlen_meta").is_inference()


@pytest.mark.parametrize("bound", [0.01, float("nan"), float("inf")])
def test_invalid_gate_lower_bound(bound):
    with pytest.raises(ValueError, match="gate_lower_bound"):
        module.MegaKda(num_heads=2, gate_lower_bound=bound, device="cpu")


def test_missing_retention_api_defers_release_until_context_dies(pool, monkeypatch):
    monkeypatch.delattr(_autograd, "_get_current_graph_task_keep_graph", raising=False)
    y = run_core(pool, 1)
    y.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="pending"):
        pool.release()
    y.sum().backward()
    del y
    gc.collect()
    pool.release()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_norm_gradient_keeps_master_precision(pool, monkeypatch, batch, dtype):
    """Only round at the native weight input and the final parameter boundary."""
    norm = torch.full((128,), 1.001, dtype=dtype, requires_grad=True)

    def backward(grad: torch.Tensor, *args: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, ...]:
        """Inject a gradient with bits that BF16 would drop before summation."""
        assert args[11].dtype == torch.bfloat16
        torch.testing.assert_close(args[11], norm.bfloat16(), rtol=0, atol=0)
        return (*grad_kernel(grad, *args, **kwargs)[:-1], torch.full((128,), 1.001))

    monkeypatch.setattr(module, "mega_kda_grad_op", backward)
    output = run_core(pool, batch, norm=norm)
    actual, = torch.autograd.grad(output.sum(), norm)
    torch.testing.assert_close(actual, torch.full((128,), 1.001 * batch).to(dtype), rtol=0, atol=0)


def test_norm_weight_survives_bfloat16_conversion():
    """Keep the master parameter and its accumulated gradient in FP32."""
    model = module.MegaKda(num_heads=2)
    with torch.no_grad():
        model.o_norm_weight.fill_(1.001)
        model.o_norm_weight.grad = torch.full((128,), 0.999)
    model.bfloat16()
    torch.testing.assert_close(model.o_norm_weight, torch.full((128,), 1.001), rtol=0, atol=0)
    torch.testing.assert_close(model.o_norm_weight.grad, torch.full((128,), 0.999), rtol=0, atol=0)
    assert model.q_conv1d_weight.dtype == torch.bfloat16


def test_backend_selection():
    """Reject incompatible precision choices before allocating any NPU resources."""
    assert module.MegaKda(num_heads=2).backend == "native"
    with pytest.raises(ValueError, match="gate_lower_bound"):
        module.MegaKda(num_heads=2, backend="fla")
    with pytest.raises(ValueError, match="Unsupported"):
        module.MegaKda(num_heads=2, backend="unknown")


@pytest.mark.parametrize("lead", [(5,), (1, 5)])
def test_fla_packed_shapes_and_gradient(monkeypatch, lead):
    """Exercise document boundaries, FP32 gate, normalization and autograd without a Triton runtime."""
    model = module.MegaKda(num_heads=2, backend="fla", gate_lower_bound=None, rms_norm_eps=1e-5)
    monkeypatch.setattr(model, "_validate_input_tensors", lambda *args: torch.device("cpu"))
    sizes = []

    def project(x: torch.Tensor, *, weight: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        """Track the lengths submitted to each convolution."""
        assert kwargs == {"activation": None, "backend": "triton"}
        sizes.append(x.shape[1])
        return x * weight[:, 0], None

    def recurrent(*, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                  cu_seqlens: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        """Connect every projected input to the output and check the decay contract."""
        assert kwargs["use_qk_l2norm_in_kernel"] and not kwargs["use_gate_in_kernel"]
        assert cu_seqlens.tolist() == [0, 2, 5]
        assert g.dtype == beta.dtype == torch.float32
        return ((q + k + v).float() * beta.unsqueeze(-1) + g).bfloat16(), None

    ops = SimpleNamespace(causal_conv1d=project, chunk_kda=recurrent)
    monkeypatch.setattr(fla, "import_module", lambda name: ops)
    xs = [torch.randn(*lead, size, dtype=torch.bfloat16, requires_grad=True)
          for size in (256, 256, 256, 256, 2, 256)]
    output = model(*xs, cu_seqlens_cpu=(0, 2, 2, 5))
    assert sizes == [2, 3]
    assert output.shape == xs[0].shape and output.dtype == torch.bfloat16
    grads = torch.autograd.grad(output.sum(), (*xs, *model.parameters()))
    assert len(grads) == 12 and all(torch.isfinite(grad).all() for grad in grads)
    assert grads[-1].dtype == torch.float32
    with pytest.raises(ValueError, match="stateless"):
        model(*xs, return_final_state=True)


def test_fla_dependency_error(monkeypatch):
    """A missing optional runtime should fail before any collective."""
    model = module.MegaKda(num_heads=2, gate_lower_bound=None, backend="fla")
    monkeypatch.setattr(model, "_validate_input_tensors", lambda *args: torch.device("cpu"))

    def missing(name: str) -> None:
        """Simulate an environment with only native KDA installed."""
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(fla, "import_module", missing)
    x = torch.ones(5, 256, dtype=torch.bfloat16)
    with pytest.raises(ImportError, match="requires the Ascend FLA"):
        model(x, x, x, x, x[:, :2], x)

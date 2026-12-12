"""Backward must resolve freshly gathered physical storage on the original root."""
import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding


def physical(root, shape):
    """Attach packed row and column weights to the logical root."""
    e, m, n = shape
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.col_scale = torch.empty((e, m // 64, n, 2), dtype=torch.uint8)
    root.row_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((e, m, n // 64, 2), dtype=torch.uint8)


def test_missing_backward_storage_reports_required_axis():
    """Report the missing row axis when resolving backward weights."""
    shape = (1, 64, 128)
    root = torch.empty(shape, dtype=torch.bfloat16)
    physical(root, shape)
    del root.row_data
    binding = MXFP8ExpertWeightBinding(root, shape)
    binding.resolve('forward')
    with pytest.raises(ValueError, match='missing required row data/scale'):
        binding.resolve('backward')


@pytest.mark.parametrize("row_only", [True, False])
def test_fresh_physical_root_in_backward_and_no_grad_retention(row_only):
    """Verify phase-local physical weights and inference lifetime."""
    shapes = ((1, 64, 128), (1, 64, 64))
    roots = [torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16)) for shape in shapes]
    for root, shape in zip(roots, shapes):
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)

    class Execution:
        """Record which physical parameters each phase consumes."""
        def forward(self, hidden, route, probabilities, w1, w2, retained, shared):
            """Record the forward weight and retain the requested state."""
            del route, probabilities, w2
            assert shared is None
            self.retained = retained
            assert w1.col_data.data_ptr() == roots[0].col_data.data_ptr()
            assert w1.row_data is None
            return MXFP8ForwardState(hidden.clone(), (), None)

        def backward(self, grad, saved, metadata, w1, w2, shared):
            """Check that backward consumes the newly materialized weights."""
            del saved, metadata
            assert shared is None
            for weight, root in zip((w1, w2), roots):
                assert weight.row_data.data_ptr() == root.row_data.data_ptr()
                assert weight.row_scale.data_ptr() == root.row_scale.data_ptr()
                assert weight.col_data is None and weight.col_scale is None
            return grad, torch.zeros_like(probs), *(torch.zeros_like(root) for root in roots), None

    execution = Execution()
    y = execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
    assert execution.retained
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        if row_only:
            root.col_data = root.col_scale = None
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert all(torch.equal(root.grad, torch.zeros_like(root)) for root in roots)
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        root.row_data = root.row_scale = None
    with torch.no_grad():
        execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
    assert not execution.retained


def test_routed_up_offload_restores_only_the_saved_gmm1_output():
    """Restore up before execution and keep other autograd saves on their normal path."""
    shapes = ((1, 64, 128), (1, 64, 64))
    roots = tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in shapes)
    for root, shape in zip(roots, shapes):
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)
    up = torch.full((4, 128), 3, dtype=torch.bfloat16)
    neighbor = torch.full_like(up, 4)
    restored = up.clone()
    offloaded = []
    restores = []

    def offload(tensor):
        offloaded.append(tensor)

        def restore():
            restores.append(True)
            return restored

        return restore

    class Execution:
        """Emit enough saved state to distinguish up from another equal-shaped activation."""

        def forward(self, hidden, *args):
            """Save two distinct activations with identical layouts."""
            return MXFP8ForwardState(hidden.clone(), (neighbor, up), None, routed_up=up)

        def backward(self, grad, saved, *args):
            """Consume only the restored copy of up."""
            assert saved[0] is neighbor
            assert saved[1] is restored
            return grad, torch.zeros_like(probs), None, None, None

    execution = Execution()
    y = execute_mxfp8_experts(x, *roots, None, probs, shapes, execution, routed_up_offload=offload)
    assert len(offloaded) == 1 and offloaded[0] is up
    assert y.grad_fn.saved_tensors[1] is None
    y.sum().backward(retain_graph=True)
    y.sum().backward()
    assert restores == [True]
    assert torch.equal(x.grad, torch.full_like(x, 2))
    with torch.no_grad():
        execute_mxfp8_experts(x, *roots, None, probs, shapes, execution, routed_up_offload=offload)
    assert len(offloaded) == 1


def test_framework_preflight_rejects_a_peer_before_device_backward(monkeypatch):
    """A local success follows a peer failure before entering device execution."""
    from hyper_multicore.modules.mega_moe.backends.mxfp8 import autograd

    shape = (1, 64, 64)
    roots = tuple(torch.zeros(shape, dtype=torch.bfloat16) for _ in range(2))
    for root in roots:
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)

    class Execution:
        def forward(self, hidden, *_):
            return MXFP8ForwardState(hidden.clone(), (), None)

        def backward(self, *_):
            pytest.fail("a peer callback failure must stop before native backward")

    calls = []
    group = object()

    def report_peer_error(status, *, op, group):
        assert int(status.item()) == 0 and op == autograd.dist.ReduceOp.MAX
        calls.append(group)
        status.fill_(1)

    monkeypatch.setattr(autograd.dist, "all_reduce", report_peer_error)
    result = execute_mxfp8_experts(x, *roots, None, probs, (shape, shape), Execution(),
                                  weight_grad_buffers=lambda _: None, callback_group=group)
    with pytest.raises(RuntimeError, match="backward callback preparation failed on another EP rank"):
        result.sum().backward()
    assert calls == [group]
